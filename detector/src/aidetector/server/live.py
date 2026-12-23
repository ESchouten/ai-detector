"""What the cameras show now, passed on to whoever looks.

While the detector reads a camera, its pictures come from there: some cameras
allow no second connection, and each decodes the whole stream again. A camera
the detector does not read gets one FFmpeg capture for all viewers, which stays
for twenty seconds after its last viewer left, because a new one waits for the
camera's next keyframe. Nothing is kept: a viewer that falls behind gets the
newest picture and the newest boxes of each camera, and misses what was between.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from imageio_ffmpeg import get_ffmpeg_exe

from aidetector.contract.messages import LiveCameras, LiveFrame, LivePicture, Watch
from aidetector.server.logs import redact

logger = logging.getLogger(__name__)

FIRST_PICTURE = 20.0
NEXT_PICTURE = 8.0
LINGER = 20.0
BOUNDARY = b"--frame"


def camera_input(source: str) -> list[str]:
    """What to read a camera with, which must answer within ten seconds."""
    if not re.match(r"^rtsps?://", source.strip(), re.IGNORECASE):
        return ["-rw_timeout", "10000000", "-i", source]
    return [
        "-rtsp_transport",
        "tcp",
        "-timeout",
        "10000000",
        "-threads",
        "1",
        "-analyzeduration",
        "1000000",
        "-probesize",
        "1000000",
        "-i",
        source,
    ]


def ffmpeg() -> str:
    """The FFmpeg that comes with the detector, or `IMAGEIO_FFMPEG_EXE`."""
    return get_ffmpeg_exe()


@dataclass(frozen=True)
class Picture:
    camera: str
    jpeg: bytes | None
    """None while the camera shows nothing."""


@dataclass(frozen=True)
class Cleared:
    """The boxes of a camera no longer hold."""

    camera: str


type Sent = Picture | LiveFrame | Cleared


@dataclass(eq=False)
class Viewer:
    """One app that looks: its newest unsent picture and boxes per camera;
    each is itself, as it is kept in a set."""

    pictures: set[str] = field(default_factory=set)
    frames: set[str] = field(default_factory=set)
    waiting: dict[str, Sent] = field(default_factory=dict)
    ready: asyncio.Event = field(default_factory=asyncio.Event)

    def offer(self, key: str, sent: Sent) -> None:
        self.waiting[key] = sent
        self.ready.set()

    async def next(self) -> list[Sent]:
        await self.ready.wait()
        self.ready.clear()
        sent, self.waiting = list(self.waiting.values()), {}
        return sent


class Capture:
    """One FFmpeg reading a camera for everyone who looks at it."""

    def __init__(
        self, source: str, program: str, given: Callable[[bytes | None], None]
    ):
        self.source = source
        self.program = program
        self.given = given
        self.ended = False
        self.idle: asyncio.TimerHandle | None = None
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        arguments = [
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-filter_threads",
            "1",
            *camera_input(self.source),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-c:v",
            "mjpeg",
            "-threads",
            "1",
            # Real pictures; fps would encode duplicates across a sleep or a network gap.
            "-vf",
            "select='isnan(prev_selected_t)+gte(abs(t-prev_selected_t),1/8)',scale=960:-1:flags=lanczos",
            "-fps_mode",
            "passthrough",
            "-q:v",
            "7",
            "-f",
            "mpjpeg",
            "-boundary_tag",
            "frame",
            "pipe:1",
        ]
        try:
            process = await asyncio.create_subprocess_exec(
                self.program,
                *arguments,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError:
            logger.warning("Could not start FFmpeg for a camera picture")
            self.ended = True
            self.given(None)
            return
        errors = asyncio.create_task(process.stderr.read()) if process.stderr else None
        try:
            await self._pictures(process)
        finally:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 2)
            except TimeoutError:
                process.kill()
            said = (
                (await errors).decode("utf-8", "replace").strip()
                if errors and errors.done()
                else ""
            )
            if said:
                logger.warning(
                    "FFmpeg picture of %s ended: %s", redact(self.source), said[-2000:]
                )
            self.ended = True
            self.given(None)

    async def _pictures(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdout
        pending = b""
        wait = FIRST_PICTURE
        while True:
            try:
                chunk = await asyncio.wait_for(process.stdout.read(256 * 1024), wait)
            except TimeoutError:
                return
            if not chunk:
                return
            pending += chunk
            while True:
                start = pending.find(b"\r\n\r\n")
                end = pending.find(BOUNDARY, start + 4) if start >= 0 else -1
                if end < 0:
                    break
                body = pending[start + 4 : end].rstrip(b"\r\n")
                pending = pending[end:]
                if body:
                    wait = NEXT_PICTURE
                    self.given(body)
            if len(pending) > 16 * 1024 * 1024:
                return

    def close(self) -> None:
        self.task.cancel()


class LiveHub:
    def __init__(
        self, sources: Callable[[], dict[str, str]], program: Callable[[], str] = ffmpeg
    ):
        self._sources = sources
        """The address of each camera, by ID, from the settings."""
        self._program = program
        self.viewers: set[Viewer] = set()
        self._given: set[str] = set()
        self._tell: Callable[[Watch], None] | None = None
        self._captures: dict[str, Capture] = {}
        self._timers: dict[str, asyncio.TimerHandle] = {}

    # ---- the detector --------------------------------------------------------------------

    def begin(self, tell: Callable[[Watch], None]) -> None:
        self._tell = tell
        self._ask()

    def end(self) -> None:
        """It stopped: nobody knows what is on its cameras now."""
        self._tell = None
        self._given.clear()
        self._changed()

    def take(self, message: LiveCameras | LivePicture | LiveFrame) -> None:
        match message:
            case LiveCameras(cameras=cameras):
                self._given = set(cameras)
                self._changed()
            case LivePicture(camera=camera, jpeg=jpeg):
                self._picture(camera, base64.b64decode(jpeg))
            case LiveFrame(camera=camera, detector=detector):
                for viewer in self.viewers:
                    if camera in viewer.frames:
                        viewer.offer(f"frame {camera} {detector}", message)

    def _ask(self) -> None:
        if self._tell:
            self._tell(
                Watch(
                    pictures=sorted({c for v in self.viewers for c in v.pictures}),
                    frames=sorted({c for v in self.viewers for c in v.frames}),
                )
            )

    # ---- who looks -----------------------------------------------------------------------

    def watch(self, viewer: Viewer, pictures: set[str], frames: set[str]) -> None:
        known = self._sources()
        viewer.pictures = pictures & known.keys()
        viewer.frames = frames & known.keys()
        self.viewers.add(viewer)
        self._ask()
        self._open()

    def leave(self, viewer: Viewer) -> None:
        self.viewers.discard(viewer)
        self._ask()
        self._open()

    def _changed(self) -> None:
        for viewer in self.viewers:
            viewer.waiting = {
                k: v for k, v in viewer.waiting.items() if not isinstance(v, LiveFrame)
            }
            for camera in viewer.frames:
                viewer.offer(f"frame {camera}", Cleared(camera))
        self._open()

    def _picture(self, camera: str, jpeg: bytes | None) -> None:
        if camera in self._given:
            self._expect(camera, NEXT_PICTURE)
        for viewer in self.viewers:
            if camera in viewer.pictures:
                viewer.offer(f"picture {camera}", Picture(camera, jpeg))

    def _expect(self, camera: str, within: float) -> None:
        if timer := self._timers.pop(camera, None):
            timer.cancel()
        self._timers[camera] = asyncio.get_running_loop().call_later(
            within, self._picture, camera, None
        )

    def _open(self) -> None:
        """A capture for each looked-at camera that the detector does not read."""
        sources = self._sources()
        looked = {camera for viewer in self.viewers for camera in viewer.pictures}
        for camera in looked:
            if camera in self._given:
                self._from_detector(camera)
                continue
            capture = self._captures.get(camera)
            if capture and capture.source != sources.get(camera):
                capture.close()
                capture = None
            if capture is None and camera in sources:
                if timer := self._timers.pop(camera, None):
                    timer.cancel()
                self._captures[camera] = Capture(
                    sources[camera],
                    self._program(),
                    lambda jpeg, c=camera: self._captured(c, jpeg),
                )
            elif capture and capture.idle:
                capture.idle.cancel()
                capture.idle = None
        for camera, capture in list(self._captures.items()):
            if camera not in looked and capture.idle is None:
                capture.idle = asyncio.get_running_loop().call_later(
                    LINGER, self._close, camera, capture
                )

    def _from_detector(self, camera: str) -> None:
        """The detector shows a camera it reads; a capture of it stops."""
        if capture := self._captures.pop(camera, None):
            capture.close()
        if camera not in self._timers:
            self._expect(camera, FIRST_PICTURE)

    def _captured(self, camera: str, jpeg: bytes | None) -> None:
        capture = self._captures.get(camera)
        if jpeg is None and capture is not None and capture.ended:
            # Looked at again, it is tried again.
            del self._captures[camera]
        self._picture(camera, jpeg)

    def _close(self, camera: str, capture: Capture) -> None:
        if self._captures.get(camera) is capture:
            del self._captures[camera]
        capture.close()

    def close(self) -> None:
        for capture in self._captures.values():
            capture.close()
        self._captures.clear()
        for timer in self._timers.values():
            timer.cancel()
        self._timers.clear()
