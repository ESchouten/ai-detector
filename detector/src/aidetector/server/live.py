"""What the cameras show now, for every app that looks.

The detector passes on the pictures of the cameras it reads, since some allow
no second connection and each costs decoding the stream again. Any other
camera is read once for everyone who looks, and a little longer than anyone
does: a new connection waits for the camera's next whole picture. Nothing is
kept. An app that cannot keep up gets the newest of each camera and misses
what came before.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from aidetector.contract.messages import LiveCameras, LiveFrame, LivePicture, Watch
from aidetector.server.cameras.stream import FIRST_PICTURE, NEXT_PICTURE, pictures
from aidetector.server.problems import Problem

LINGER = 20.0
AGAIN = 5.0
AGAIN_AT_MOST = 60.0
"""Seconds after which a camera that shows nothing is asked again: longer every
time, since some lock out whoever keeps asking."""


@dataclass(frozen=True)
class Picture:
    camera: str
    jpeg: bytes | None
    """None when the camera shows nothing."""


class Cleared(BaseModel):
    """What was seen on a camera no longer holds."""

    type: Literal["cleared"] = "cleared"
    camera: str


type Sent = Picture | LiveFrame | Cleared


class Viewer:
    """An app that looks, and the newest of what it was not sent yet."""

    def __init__(self) -> None:
        self.pictures: frozenset[str] = frozenset()
        self.frames: frozenset[str] = frozenset()
        self._unsent: dict[tuple[str, ...], Sent] = {}
        self._something = asyncio.Event()

    def offer(self, sent: Sent) -> None:
        match sent:
            case Picture(camera=camera):
                self._unsent["picture", camera] = sent
            case LiveFrame(camera=camera, detector=detector):
                self._unsent["frame", camera, detector] = sent
            case Cleared(camera=camera):
                for key in [k for k in self._unsent if k[:2] == ("frame", camera)]:
                    del self._unsent[key]
                self._unsent["frame", camera] = sent
        self._something.set()

    async def next(self) -> list[Sent]:
        await self._something.wait()
        self._something.clear()
        sent, self._unsent = list(self._unsent.values()), {}
        return sent


@dataclass
class _Reading:
    """A camera that the server reads itself."""

    source: str
    task: asyncio.Task[None]
    end: asyncio.TimerHandle | None = None
    """When it stops, after the last viewer left."""
    dark: bool = False
    """It shows nothing, and is asked again later."""


class Live:
    def __init__(
        self,
        sources: Callable[[], Mapping[str, str]],
        read: Callable[[str], AsyncGenerator[bytes]] = pictures,
    ):
        """`sources` gives the address of each camera, and `read` its pictures."""
        self._sources = sources
        self._read = read
        self._viewers: set[Viewer] = set()
        self._tell: Callable[[Watch], None] | None = None
        self._by_detector: frozenset[str] = frozenset()
        self._readings: dict[str, _Reading] = {}
        self._dark: dict[str, asyncio.TimerHandle] = {}
        """When a camera of the detector shows nothing, unless a picture comes."""

    # ---- who looks -----------------------------------------------------------------------

    def look(self, viewer: Viewer, pictures: set[str], frames: set[str]) -> None:
        """What a viewer looks at from now on."""
        there = self._sources().keys()
        viewer.pictures = frozenset(pictures & there)
        viewer.frames = frozenset(frames & there)
        self._viewers.add(viewer)
        for camera in viewer.pictures & self._readings.keys():
            if self._readings[camera].dark:
                viewer.offer(Picture(camera, None))
        self._arrange()

    def leave(self, viewer: Viewer) -> None:
        self._viewers.discard(viewer)
        self._arrange()

    def _looked_at(self) -> set[str]:
        return {camera for viewer in self._viewers for camera in viewer.pictures}

    # ---- the detector --------------------------------------------------------------------

    @contextmanager
    def detector(self, tell: Callable[[Watch], None]) -> Generator[None]:
        """While the detector runs, it is told what is looked at."""
        self._tell = tell
        self._arrange()
        try:
            yield
        finally:
            self._tell = None
            self._read_by_detector(frozenset())

    def heard(self, message: LiveCameras | LivePicture | LiveFrame) -> None:
        match message:
            case LiveCameras(cameras=cameras):
                self._read_by_detector(frozenset(cameras))
            case LivePicture(camera=camera, jpeg=jpeg):
                if camera in self._by_detector:
                    self._expect(camera, NEXT_PICTURE)
                self._show(camera, base64.b64decode(jpeg))
            case LiveFrame(camera=camera):
                for viewer in self._viewers:
                    if camera in viewer.frames:
                        viewer.offer(message)

    def _read_by_detector(self, cameras: frozenset[str]) -> None:
        self._by_detector = cameras
        for viewer in self._viewers:
            for camera in viewer.frames:
                viewer.offer(Cleared(camera=camera))
        self._arrange()

    # ---- pictures ------------------------------------------------------------------------

    def _show(self, camera: str, jpeg: bytes | None) -> None:
        for viewer in self._viewers:
            if camera in viewer.pictures:
                viewer.offer(Picture(camera, jpeg))

    def _arrange(self) -> None:
        """Has every camera that is looked at read, by the detector or here."""
        looked, sources = self._looked_at(), self._sources()
        if self._tell:
            frames = {camera for viewer in self._viewers for camera in viewer.frames}
            self._tell(Watch(pictures=sorted(looked), frames=sorted(frames)))
        self._await_detector(looked & self._by_detector)
        own = {
            camera: sources[camera]
            for camera in looked - self._by_detector
            if camera in sources
        }
        for camera, reading in list(self._readings.items()):
            if camera in self._by_detector or reading.source != sources.get(camera):
                self._stop(camera)
            else:
                self._keep(camera, reading, camera in own)
        for camera in own.keys() - self._readings.keys():
            task = asyncio.create_task(self._pass_on(camera, own[camera]))
            self._readings[camera] = _Reading(own[camera], task)

    def _await_detector(self, cameras: frozenset[str] | set[str]) -> None:
        """Of these cameras the detector gives pictures."""
        for camera in self._dark.keys() - cameras:
            self._dark.pop(camera).cancel()
        for camera in cameras - self._dark.keys():
            self._expect(camera, FIRST_PICTURE)

    def _keep(self, camera: str, reading: _Reading, looked_at: bool) -> None:
        """Stops reading a camera some time after nobody looks."""
        if looked_at and reading.end:
            reading.end.cancel()
            reading.end = None
        elif not looked_at and not reading.end:
            loop = asyncio.get_running_loop()
            reading.end = loop.call_later(LINGER, self._stop, camera)

    def _expect(self, camera: str, within: float) -> None:
        if timer := self._dark.pop(camera, None):
            timer.cancel()
        loop = asyncio.get_running_loop()
        self._dark[camera] = loop.call_later(within, self._show, camera, None)

    async def _pass_on(self, camera: str, source: str) -> None:
        pause = AGAIN
        while True:
            with contextlib.suppress(Problem):
                async with contextlib.aclosing(self._read(source)) as given:
                    async for jpeg in given:
                        pause, self._readings[camera].dark = AGAIN, False
                        self._show(camera, jpeg)
            self._readings[camera].dark = True
            self._show(camera, None)
            await asyncio.sleep(pause)
            pause = min(2 * pause, AGAIN_AT_MOST)

    def _stop(self, camera: str) -> None:
        reading = self._readings.pop(camera)
        reading.task.cancel()
        if reading.end:
            reading.end.cancel()

    async def close(self) -> None:
        reading = [reading.task for reading in self._readings.values()]
        for camera in list(self._readings):
            self._stop(camera)
        for timer in self._dark.values():
            timer.cancel()
        self._dark.clear()
        await asyncio.gather(*reading, return_exceptions=True)
