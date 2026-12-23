"""The detector process: the only owner of it, which starts, stops and
restarts it one step at a time.

While monitoring is switched on every unexpected exit is retried, after 2, 4,
8, 16 and then 30 seconds, without a limit; ten minutes of running resets the
delay; pause and quit cancel it. A watchdog restarts a detector whose cameras
deliver pictures while nothing is processed for two minutes, and one that says
nothing at all for a minute, with grace after the computer wakes. Looking at
the status never starts or restarts anything.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from aidetector.contract.messages import (
    Command,
    LiveCameras,
    LiveFrame,
    LivePicture,
    StatusRecord,
    Stop,
)
from aidetector.server.jsonfiles import read_json
from aidetector.server.logs import Transcript
from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.progress import Progress
from aidetector.server.settings.form import Json, check, normalized
from aidetector.server.status import Phase, RuntimeStatus, Trouble

logger = logging.getLogger(__name__)

FIRST_DELAY = 2.0
LAST_DELAY = 30.0
STABLE_RUN = 600.0
STOP_WITHIN = 30.0

type Message = StatusRecord | LiveCameras | LivePicture | LiveFrame
MESSAGES: TypeAdapter[Message] = TypeAdapter(Message)
type Tell = Callable[[Command], None]


@dataclass(frozen=True)
class DetectorCommand:
    program: str
    arguments: tuple[str, ...] = ()
    environment: dict[str, str] | None = None


def own_detector() -> DetectorCommand:
    """The detector beside this server: the same program when it is packaged."""
    if chosen := os.environ.get("AIDETECTOR_EXECUTABLE"):
        return DetectorCommand(chosen)
    if getattr(sys, "frozen", False):
        return DetectorCommand(sys.executable)
    return DetectorCommand(sys.executable, ("-m", "aidetector"))


def message(line: str) -> Message | None:
    """What the detector says in a line of its output; None when that is no message."""
    try:
        value = json.loads(line)
        if not isinstance(value, dict) or value.get("type") not in {
            "status",
            "cameras",
            "picture",
            "frame",
        }:
            return None
        return MESSAGES.validate_python(value)
    except (json.JSONDecodeError, ValidationError):
        return None


class Hooks:
    """Who else hears of a running detector."""

    def __init__(self) -> None:
        self.message: Callable[[LiveCameras | LivePicture | LiveFrame], None] = (
            lambda _: None
        )
        self.started: list[Callable[[Json, Tell], Awaitable[None] | None]] = []
        """Each is told the settings and how to tell the detector; a coroutine is cancelled when it stops."""
        self.ended: list[Callable[[], None]] = []
        self.words: Callable[[Json], Command | None] = lambda _: None
        self.prepare: (
            Callable[
                [Json, DetectorCommand, Callable[[str], None]],
                Awaitable[DetectorCommand],
            ]
            | None
        ) = None
        """Makes the command ready, such as by preparing NVIDIA's runtime; it
        reports each step by a code."""


class Supervisor:
    def __init__(
        self,
        data: Path,
        notes: Notes,
        command: DetectorCommand | None = None,
        pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        """`pause` waits before a restart."""
        self.data = data
        self.pause = pause
        self.notes = notes
        self.command = command or own_detector()
        self.transcript = Transcript(data / "logs" / "application.log")
        self.hooks = Hooks()
        self._lock = asyncio.Lock()
        self._process: asyncio.subprocess.Process | None = None
        self._stopping = False
        self._finished: asyncio.Future[int] | None = None
        self._tasks: list[asyncio.Task] = []
        self._restart: asyncio.Task | None = None
        self._delay = FIRST_DELAY
        self._enabled = False
        self._quitting = False
        self._phase: Phase = "stopped"
        self._trouble: Trouble | None = None
        self._failing = False
        self._restart_at: datetime | None = None
        self.progress = Progress()
        self._tell: Tell | None = None
        self._getting_ready: str | None = None

    # ---- what is seen --------------------------------------------------------------------

    @property
    def monitoring(self) -> bool:
        """Switched on: from the moment someone starts it, through a first
        preparation that can take half an hour, while it restarts or cannot start."""
        return self._enabled or self._phase == "checking"

    @property
    def running(self) -> bool:
        return self._process is not None

    def status(self, now: float | None = None) -> RuntimeStatus:
        cameras, readiness = self.progress.snapshot(now or time.time())
        if self._phase == "failed":
            readiness = "failed"
        elif self._phase in {"stopped", "stopping"}:
            readiness = "idle"
        if readiness == "failed":
            cameras = [
                camera.model_copy(update={"state": "failed"}) for camera in cameras
            ]
        elif readiness == "idle":
            cameras = [
                camera.model_copy(update={"state": "paused"}) for camera in cameras
            ]
        trouble = self._trouble
        if readiness == "failed" and (failure := self.progress.preparation_failure):
            trouble = Trouble(
                code=f"model:{failure.reason}",
                params={"detail": failure.detail} if failure.detail else {},
            )
        return RuntimeStatus(
            phase=self._phase,
            readiness=readiness,
            monitoring=self.monitoring,
            trouble=trouble,
            failing=self._enabled and self._failing,
            restart_at=self._restart_at,
            cameras=cameras,
            preparation=self.progress.preparation if readiness == "preparing" else None,
            getting_ready=self._getting_ready if self._phase == "checking" else None,
            notice=self.progress.notice.reason if self.progress.notice else None,
            issues=self.progress.issues(),
            engines=self.progress.engine_list(),
        )

    def saved(self, settings: Json) -> None:
        """Names or the language can change while the detector runs on."""
        if self._tell and (words := self.hooks.words(settings)):
            self._tell(words)

    def fail(self, error: BaseException) -> None:
        self._phase = "failed"
        if isinstance(error, Problem):
            self._trouble = Trouble(
                code=error.code,
                params={k: v for k, v in error.params.items() if v is not None},
            )
        else:
            self._trouble = Trouble(
                code="detector_failed", params={"detail": type(error).__name__}
            )
        self.transcript.note(f"ERROR {self._trouble.code} {self._trouble.params}")

    # ---- commands ------------------------------------------------------------------------

    async def initialize(self) -> None:
        """Resumes monitoring when it was on as the server last ran."""
        async with self._lock:
            self._enabled = self.notes.monitoring
            if self._enabled:
                self.transcript.begin(resumed=True)
                await self._start(resumed=True)

    async def start(self) -> None:
        async with self._lock:
            if self._process is None:
                self._delay = FIRST_DELAY
                self._failing = False
            self._cancel_restart()
            await self._start()

    async def stop(self, disable: bool = True, reason: str | None = None) -> None:
        """Pause; with `disable` off, as the server quits: nothing starts it again."""
        self._cancel_restart()
        if not disable:
            self._quitting = True
        async with self._lock:
            self.transcript.note(
                f"Stop requested: {reason or ('Monitoring disabled' if disable else 'Server shutdown')}"
            )
            if disable:
                self._enabled = False
                self.notes.set_monitoring(False)
            try:
                await self._stop_process()
            finally:
                if self._phase not in {"failed"}:
                    self._phase = "stopped"
                self.transcript.flush()

    async def apply(self) -> None:
        """New settings: start again with them."""
        async with self._lock:
            await self._restart_process("detector settings changed")

    async def while_stopped[T](self, operation: Callable[[], Awaitable[T]]) -> T:
        async with self._lock:
            if self._enabled or self._process:
                raise Problem("pause_first", status=409)
            return await operation()

    # ---- the process ---------------------------------------------------------------------

    def _settings(self) -> Json:
        saved = read_json(self.data / "config.json")
        if not saved or not saved.get("detectors"):
            raise Problem("nothing_to_monitor", status=409)
        check(saved)
        return normalized(saved)

    async def _start(self, resumed: bool = False) -> None:
        if self._process is not None or self._quitting:
            return
        if not resumed:
            self.transcript.begin()
        self.progress = Progress()
        self._phase, self._trouble, self._restart_at = "checking", None, None
        try:
            settings = self._settings()
            self.progress = Progress(settings)
            command = self.command
            if self.hooks.prepare:
                command = await self.hooks.prepare(settings, command, self._report)
            self._enabled = True
            self.notes.set_monitoring(True)
            await self._launch(settings, command)
        except asyncio.CancelledError:
            self._phase = "stopped"
            raise
        except Exception as error:
            self.fail(error)
            if not isinstance(error, Problem):
                logger.exception("The detector could not start")
            if self._enabled:
                self._schedule_restart()

    def _report(self, step: str) -> None:
        self._getting_ready = step
        self.transcript.note(f"Getting ready: {step}")

    async def _launch(self, settings: Json, command: DetectorCommand) -> None:
        started = time.monotonic()
        self._phase = "starting"
        arguments = [
            *command.arguments,
            "--config",
            str(self.data / "config.json"),
            "--data-dir",
            str(self.data),
            "--managed",
        ]
        process = await asyncio.create_subprocess_exec(
            command.program,
            *arguments,
            cwd=self.data,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, **(command.environment or {}), "PYTHONUNBUFFERED": "1"},
            limit=16 * 1024 * 1024,
            **({"creationflags": 0x08000000} if sys.platform == "win32" else {}),
        )
        self._process, self._stopping = process, False
        self._phase = "running"
        finished: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self._finished = finished

        def tell(command: Command) -> None:
            if process.stdin and not process.stdin.is_closing():
                process.stdin.write(command.model_dump_json().encode() + b"\n")

        self._tell = tell
        if words := self.hooks.words(settings):
            tell(words)
        tasks = [
            asyncio.create_task(self._read_output(process)),
            asyncio.create_task(self._read_errors(process)),
            asyncio.create_task(self._watchdog(process)),
        ]
        for listener in self.hooks.started:
            if asyncio.iscoroutine(running := listener(settings, tell)):
                tasks.append(asyncio.create_task(running))
        self._tasks = tasks
        asyncio.create_task(self._wait(process, started, finished))

    async def _read_output(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdout
        async for raw in process.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            said = message(line)
            if said is None:
                self.transcript.append(line + "\n")
            elif isinstance(said, StatusRecord):
                self.progress.take(said)
                if said.event == "ready":
                    self._failing = False
                elif said.event == "models_ready":
                    asyncio.create_task(
                        self._restart_for(process, "Optimized models are ready")
                    )
            else:
                self.hooks.message(said)

    async def _read_errors(self, process: asyncio.subprocess.Process) -> None:
        assert process.stderr
        async for raw in process.stderr:
            self.transcript.append(raw.decode("utf-8", "replace"))

    async def _restart_for(
        self, process: asyncio.subprocess.Process, reason: str
    ) -> None:
        async with self._lock:
            # A request from a process that is being replaced already.
            if self._process is process and not self._stopping:
                await self._restart_process(reason)

    async def _watchdog(self, process: asyncio.subprocess.Process) -> None:
        last = time.monotonic()
        grace_until = 0.0
        while self._process is process:
            await asyncio.sleep(5)
            now = time.monotonic()
            # Cameras and drivers take time to recover after sleep or a pause.
            if now - last > 30:
                grace_until = now + 120
            last = now
            if self._stopping or now < grace_until:
                continue
            wall = time.time()
            reason = (
                "the detector reported nothing for a minute"
                if self.progress.silent(wall)
                else (
                    f"{stalled} stopped processing fresh camera frames"
                    if (stalled := self.progress.stalled(wall))
                    else None
                )
            )
            if reason:
                # Apart from this watchdog, which ends with the process it restarts.
                asyncio.create_task(self._restart_for(process, reason))
                return

    async def _wait(
        self,
        process: asyncio.subprocess.Process,
        started: float,
        finished: asyncio.Future[int],
    ) -> None:
        code = await process.wait()
        for task in self._tasks:
            if task is not asyncio.current_task():
                task.cancel()
        self._tasks = []
        self._tell = None
        for listener in self.hooks.ended:
            listener()
        self.transcript.note(f"Detector exited: {code}")
        self._process = None
        # A good run however it ended: a restart for new settings is no stop in a row.
        if time.monotonic() - started >= STABLE_RUN:
            self._delay = FIRST_DELAY
        if self._enabled and not self._stopping and not self._quitting:
            if self._phase != "failed":
                failure = self.progress.preparation_failure
                if failure:
                    self.fail(Problem(f"model:{failure.reason}", detail=failure.detail))
                else:
                    self.fail(
                        Problem(
                            "detector_stopped", exit=code, repeated=int(self._repeated)
                        )
                    )
            self._schedule_restart()
        elif code != 0 and self._phase != "failed" and not self._stopping:
            self.fail(Problem("detector_stopped", exit=code))
        elif self._phase != "failed":
            self._phase = "stopped"
        self.transcript.flush()
        finished.set_result(code)

    @property
    def _repeated(self) -> bool:
        """From the fifth failure in a row: none has been ready since."""
        return self._failing or self._delay == LAST_DELAY

    def _cancel_restart(self) -> None:
        if self._restart:
            self._restart.cancel()
            self._restart = None
        self._restart_at = None

    def _schedule_restart(self) -> None:
        if self._repeated:
            self._failing = True
        wait = self._delay
        self._delay = min(wait * 2, LAST_DELAY)
        self._restart_at = datetime.now(UTC) + timedelta(seconds=wait)
        self.transcript.note(f"Restarting the detector in {wait:g} seconds.")

        async def later() -> None:
            await self.pause(wait)
            async with self._lock:
                self._restart = None
                await self._start(resumed=True)

        self._restart = asyncio.create_task(later())

    async def _stop_process(self) -> None:
        process, finished = self._process, self._finished
        if process is None or finished is None:
            return
        self._stopping = True
        self._phase = "stopping"
        if self._tell:
            self._tell(Stop())
        if process.stdin:
            with contextlib.suppress(OSError):
                process.stdin.close()
        try:
            code = await asyncio.wait_for(asyncio.shield(finished), STOP_WITHIN)
        except TimeoutError:
            process.kill()
            await finished
            raise Problem("detector_stop_forced") from None
        if code != 0:
            raise Problem("detector_stop_failed", exit=code)

    async def _restart_process(self, reason: str) -> None:
        if not self._enabled or self._quitting:
            return
        self.transcript.note(f"Restart requested: {reason}")
        try:
            await self._stop_process()
        except Problem as problem:
            self.fail(problem)
        await self._start(resumed=True)
