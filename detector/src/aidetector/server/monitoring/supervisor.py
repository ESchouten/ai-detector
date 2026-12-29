"""The detector's process, of which one task is the owner.

People and the server only say what they want: that monitoring is on or off,
or that it starts again. The task brings that about, one step at a time. While
monitoring is on, a detector that ends by itself is started again after 2, 4,
8, 16 and then every 30 seconds; ten good minutes make that 2 again. One that
is stuck is started again too, but not right after the computer slept, when
cameras and drivers need time to come back.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import TypeAdapter, ValidationError

from aidetector.contract.messages import (
    Alert,
    AlertClip,
    Command,
    LiveCameras,
    LiveFrame,
    LivePicture,
    StatusRecord,
    Stop,
)
from aidetector.server.logs import Transcript
from aidetector.server.monitoring.progress import Progress
from aidetector.server.monitoring.status import (
    Notice,
    Preparing,
    State,
    Status,
    Trouble,
)
from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings.model import Settings

logger = logging.getLogger(__name__)

WAITS = (2.0, 4.0, 8.0, 16.0, 30.0)
"""Seconds before it starts again after the first failure, the second, ..."""
GOOD_RUN = 600.0
STOPS_WITHIN = 30.0
LOOKS_EVERY = 5.0
AFTER_SLEEP = 120.0

type Told = LiveCameras | LivePicture | LiveFrame | Alert | AlertClip
type Tell = Callable[[Command], None]
type Report = Callable[[str], None]
MESSAGES: TypeAdapter[StatusRecord | Told] = TypeAdapter(StatusRecord | Told)
TYPES = {"status", "cameras", "picture", "frame", "alert", "alert_clip"}


@dataclass(frozen=True)
class DetectorCommand:
    program: str
    arguments: tuple[str, ...] = ()
    environment: dict[str, str] | None = None
    advice: Notice | None = None
    """What a person can do for faster detection, such as a newer driver."""
    later: Callable[[], Awaitable[bool]] | None = field(default=None, compare=False)
    """Installs what only makes detection faster, while the detector runs.
    True when it has that from its next start on."""

    async def start(
        self, *arguments: str, **options: Any
    ) -> asyncio.subprocess.Process:
        return await asyncio.create_subprocess_exec(
            self.program,
            *self.arguments,
            *arguments,
            env={**os.environ, **(self.environment or {}), "PYTHONUNBUFFERED": "1"},
            # Without a console window of its own on Windows.
            creationflags=0x08000000 if sys.platform == "win32" else 0,
            **options,
        )


def own_detector() -> DetectorCommand:
    """The detector of this same program."""
    if chosen := os.environ.get("AIDETECTOR_EXECUTABLE"):
        return DetectorCommand(chosen)
    if getattr(sys, "frozen", False):
        return DetectorCommand(sys.executable)
    return DetectorCommand(sys.executable, ("-m", "aidetector"))


def message(line: str) -> StatusRecord | Told | None:
    """What a line of the detector's output says; None for any other output."""
    try:
        said = json.loads(line)
        if isinstance(said, dict) and said.get("type") in TYPES:
            return MESSAGES.validate_python(said)
    except (json.JSONDecodeError, ValidationError):
        pass
    return None


class Around:
    """What the rest of the server does around the detector."""

    async def begin(self) -> Settings:
        """The detector is about to start, with these settings, read anew."""
        raise NotImplementedError

    async def prepare(
        self, settings: Settings, command: DetectorCommand, report: Report
    ) -> DetectorCommand:
        """Makes the computer ready, and gives the command to start with."""
        return command

    async def beside(self, settings: Settings, tell: Tell) -> None:
        """Runs while the detector does, and is cancelled as it ends."""

    def heard(self, message: Told) -> None:
        """What the detector shows of its cameras, and of what happens there."""


@asynccontextmanager
async def while_running(*work: Coroutine[Any, Any, None]) -> AsyncGenerator[None]:
    """Runs this work beside the body, and ends it with the body."""
    tasks = [asyncio.create_task(job) for job in work]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        for ended in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(ended, Exception):
                logger.error("Work beside the detector failed", exc_info=ended)


class _Asked(Exception):
    """Something else is wanted than what goes on."""


class Supervisor:
    def __init__(
        self,
        data: Path,
        notes: Notes,
        around: Around,
        command: DetectorCommand | None = None,
        pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        """`pause` waits before it starts again after a failure."""
        self.data = data
        self.notes = notes
        self.around = around
        self.command = command or own_detector()
        self.transcript = Transcript(data / "logs" / "application.log")
        self.progress = Progress()
        self._pause = pause
        self._wanted: Literal["on", "off", "quit"] = "off"
        self._asked = asyncio.Event()
        """What is wanted changed since the task last looked."""
        self._busy = asyncio.Lock()
        """Held while the detector runs or is made ready."""
        self._state: State = "paused"
        self._step: str | None = None
        self._trouble: Trouble | None = None
        self._failures = 0
        self._again_at: datetime | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._installing: asyncio.Task[None] | None = None
        """What is installed while the detector runs."""

    # ---- what is wanted ------------------------------------------------------------------

    @property
    def on(self) -> bool:
        return self._wanted == "on"

    def start(self) -> None:
        """Switches monitoring on; at once when it waits to start again."""
        if self.on and not self._again_at:
            return
        self._wanted, self._failures = "on", 0
        self.notes.note(monitoring=True)
        self.transcript.begin()
        self._begin()
        self._asked.set()

    def stop(self) -> None:
        """Switches monitoring off."""
        if not self.on:
            return
        self._wanted = "off"
        self.notes.note(monitoring=False)
        self.transcript.note("Monitoring was switched off")
        self._state = "stopping" if self._busy.locked() else "paused"
        self._again_at = self._trouble = None
        self._asked.set()

    def restart(self, reason: str) -> None:
        """Starts the detector again, when monitoring is on."""
        if self.on:
            self.transcript.note(f"Starting again: {reason}")
            self._asked.set()

    async def while_off[T](self, work: Awaitable[T]) -> T:
        """Does something that a running detector would not survive."""
        if self.on or self._busy.locked():
            raise Problem("pause_first", status=409)
        async with self._busy:
            return await work

    def tell(self, command: Command) -> None:
        """Tells the detector something, if one runs."""
        if self._process and (stdin := self._process.stdin) and not stdin.is_closing():
            stdin.write(command.model_dump_json().encode() + b"\n")

    # ---- how it goes ---------------------------------------------------------------------

    def status(self) -> Status:
        cameras = self.progress.cameras(time.time())
        state = self._state
        if state == "watching":
            state = self.progress.state(cameras)
        if state in {"paused", "stopping", "failed"}:
            cameras = [
                camera.model_copy(
                    update={"state": "unwatched", "offline": None, "behind": None}
                )
                for camera in cameras
            ]
        preparing = None
        if state == "preparing":
            own = Preparing(step=self._step) if self._step else None
            preparing = own or self.progress.preparing
        return Status(
            state=state,
            on=self.on,
            trouble=self._trouble or (self._not_ready() if self.on else None),
            failing=self._failures >= len(WAITS)
            and (state == "failed" or not self.progress.ready),
            again_at=self._again_at,
            preparing=preparing,
            notice=self.progress.advice or self.progress.notice,
            cameras=cameras,
            undelivered=self.progress.undelivered,
            engines=self.progress.engines,
        )

    def _not_ready(self) -> Trouble | None:
        failure = self.progress.failure
        if not failure:
            return None
        detail: dict[str, str | int | float] = (
            {"detail": failure.detail} if failure.detail else {}
        )
        match failure.reason:
            case (
                "model_missing"
                | "model_refused"
                | "model_unreachable"
                | "model_untrusted"
            ) as code:
                return Trouble(code=code, params=detail)
            case _:
                return Trouble(code="detector_not_ready", params=detail)

    # ---- the task ------------------------------------------------------------------------

    async def run(self) -> None:
        """Keeps the detector as it is wanted, until `quit`."""
        if self.notes.read().monitoring and self._wanted == "off":
            self._wanted = "on"
            self.transcript.resume()
        while self._wanted != "quit":
            self._asked.clear()
            if not self.on:
                async with self._busy:
                    await self._end_installing()
                await self._asked.wait()
                continue
            began = time.monotonic()
            try:
                async with self._busy:
                    await self._monitor()
            except _Asked:
                self._state, self._failures = "paused", 0
            except Problem as problem:
                self._failed(Trouble(code=problem.code, params=problem.params))
            except Exception as error:
                logger.exception("The detector could not be started")
                name = type(error).__name__
                self._failed(Trouble(code="detector_failed", params={"detail": name}))
            if self.on and self._state == "failed":
                await self._back_off(time.monotonic() - began)
        await self._end_installing()
        self.transcript.flush()

    def quit(self) -> None:
        """Stops the detector for good, though monitoring goes on when the
        server starts again."""
        self._wanted = "quit"
        self._asked.set()

    def _begin(self) -> None:
        self.progress = Progress()
        self._state = "preparing"
        self._trouble = self._step = self._again_at = None

    def _failed(self, trouble: Trouble) -> None:
        self._trouble = trouble
        self._state = "failed" if self.on else "paused"
        self.transcript.note(f"Failed: {trouble.code} {trouble.params or ''}")
        self.transcript.flush()

    async def _back_off(self, ran: float) -> None:
        self._failures = 1 if ran >= GOOD_RUN else self._failures + 1
        wait = WAITS[min(self._failures, len(WAITS)) - 1]
        self._again_at = datetime.now(UTC) + timedelta(seconds=wait)
        self.transcript.note(f"Starting again in {wait:g} seconds")
        with contextlib.suppress(_Asked):
            await self._unless_asked(self._pause(wait))
        self._again_at = None

    async def _unless_asked[T](self, work: Awaitable[T]) -> T:
        """The outcome of this work, which is left as soon as something else is
        wanted."""
        doing = asyncio.ensure_future(work)
        asked = asyncio.create_task(self._asked.wait())
        try:
            await asyncio.wait({doing, asked}, return_when=asyncio.FIRST_COMPLETED)
            if self._asked.is_set():
                raise _Asked
            return doing.result()
        finally:
            asked.cancel()
            if not doing.done():
                doing.cancel()
                await asyncio.gather(doing, return_exceptions=True)

    async def _monitor(self) -> None:
        """Runs the detector until it ends or something else is wanted."""
        self._begin()
        settings = await self.around.begin()
        if not settings.detectors:
            raise Problem("nothing_to_monitor", status=409)
        self.progress = Progress(settings)
        command = await self._unless_asked(
            self.around.prepare(settings, self.command, self._report)
        )
        self._step = None
        self.progress.advice = command.advice
        process = await command.start(
            "--config",
            str(self.data / "config.json"),
            "--data-dir",
            str(self.data),
            "--managed",
            cwd=self.data,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=16 * 1024 * 1024,
        )
        self._process, self._state = process, "watching"
        if command.later:
            self._install(command.later)
        reading = asyncio.gather(self._listen(process), self._copy(process))
        try:
            async with while_running(
                self.around.beside(settings, self.tell), self._look_after()
            ):
                try:
                    code = await self._unless_asked(process.wait())
                except _Asked:
                    await self._stop(process)
                    raise
        finally:
            self._process = None
            # What it started may hold its output open.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(reading, 5)
        self.transcript.note(f"The detector ended: {code}")
        if trouble := self._not_ready():
            raise Problem(trouble.code, **{"detail": trouble.params.get("detail")})
        raise Problem("detector_stopped", exit=code)

    def _install(self, later: Callable[[], Awaitable[bool]]) -> None:
        """One at a time. It goes on when the detector starts again, and ends
        when monitoring is switched off."""
        if self._installing and not self._installing.done():
            return

        async def install() -> None:
            if await later():
                self.restart("faster detection is installed")

        self._installing = asyncio.create_task(install())

    async def _end_installing(self) -> None:
        if self._installing:
            self._installing.cancel()
            await asyncio.gather(self._installing, return_exceptions=True)
            self._installing = None

    def _report(self, step: str) -> None:
        self._step = step
        self.transcript.note(f"Getting ready: {step}")

    async def _listen(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdout
        async for raw in process.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            match message(line):
                case None:
                    self.transcript.append(f"{line}\n")
                case StatusRecord(event="models_ready"):
                    self.restart("faster models are ready")
                case StatusRecord() as record:
                    self.progress.take(record)
                case told:
                    self.around.heard(told)

    async def _copy(self, process: asyncio.subprocess.Process) -> None:
        assert process.stderr
        async for raw in process.stderr:
            self.transcript.append(raw.decode("utf-8", "replace"))

    async def _look_after(self) -> None:
        """Starts a detector again that is stuck."""
        looked, patient_until = time.monotonic(), 0.0
        while True:
            await asyncio.sleep(LOOKS_EVERY)
            now = time.monotonic()
            if now - looked > 6 * LOOKS_EVERY:
                patient_until = now + AFTER_SLEEP
            looked = now
            if now > patient_until and (reason := self.progress.stuck(time.time())):
                self.restart(reason)
                return

    async def _stop(self, process: asyncio.subprocess.Process) -> None:
        """Has it finish what it saw, and says so when that did not go well."""
        self.tell(Stop())
        if process.stdin:
            with contextlib.suppress(OSError):
                process.stdin.close()
        try:
            code = await asyncio.wait_for(process.wait(), STOPS_WITHIN)
        except TimeoutError:
            process.kill()
            await process.wait()
            code = None
        if code is None:
            self._trouble = Trouble(code="detector_stop_forced")
        elif code != 0:
            self._trouble = Trouble(code="detector_stop_failed", params={"exit": code})
        self.transcript.note(f"The detector stopped: {code}")
        self.transcript.flush()
