"""Cameras that got another address, as when a router gives them out by itself.

A camera that is watched is asked once what tells it apart from others: the
MAC address this computer sees it at, and its serial number. One that gives no
pictures for two minutes is then looked for on the networks, and when it is at
exactly one other address, its settings follow it there.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Protocol
from urllib.parse import urlsplit

from aidetector.configuration.settings import CameraConfig, DeviceConfig
from aidetector.server.cameras import network
from aidetector.server.cameras.onvif import login_of
from aidetector.server.monitoring.status import CameraState
from aidetector.server.settings.cameras import Move, at_host
from aidetector.server.settings.model import Settings, called
from aidetector.server.texts import text

logger = logging.getLogger(__name__)

LOST = 2 * 60.0
SEARCH_EVERY = 5 * 60.0
ASK_AGAIN = 60 * 60.0
LOOK_EVERY = 10.0

type Cameras = Mapping[str, CameraConfig]


def stream_port(source: str) -> int:
    parts = urlsplit(source)
    known = {"rtsp": 554, "rtsps": 322, "https": 443}
    return parts.port or known.get(parts.scheme, 80)


async def recognise(camera: CameraConfig) -> DeviceConfig | None:
    """What tells a camera apart; None when nothing does."""
    host = urlsplit(camera.source).hostname
    if not host:
        return None
    device = DeviceConfig()
    if camera.onvif:
        from aidetector.server.cameras.asking import identity

        device = await identity(camera.onvif.address, login_of(camera.source))
    if host in network.everyone():
        await network.is_open(host, stream_port(camera.source))
        # What the computer sees at the address is the camera itself.
        if mac := (await network.devices()).get(host):
            device = DeviceConfig(mac=mac, serial=device.serial)
    return device if device.mac or device.serial else None


async def find(cameras: Cameras) -> list[Move]:
    """Where these cameras are now, of those at exactly one other address."""
    ports = {stream_port(camera.source) for camera in cameras.values()}
    # Speaking to every address also makes the computer look up each device.
    streaming = await network.answering(network.everyone(), ports)
    devices = await network.devices()

    async def now_at(id: str, camera: CameraConfig) -> Move | None:
        old, known = urlsplit(camera.source).hostname or "", camera.device
        found = [host for host, mac in devices.items() if known and mac == known.mac]
        if not found and known and known.serial and camera.onvif:
            found = await _with_serial(camera, known.serial, streaming - {old})
        # Where it was can stay in the computer's table for a while.
        elsewhere = [host for host in found if host != old]
        return Move(id, camera.source, elsewhere[0]) if len(elsewhere) == 1 else None

    moves = await asyncio.gather(*(now_at(*each) for each in cameras.items()))
    return [move for move in moves if move]


async def _with_serial(camera: CameraConfig, serial: str, hosts: set[str]) -> list[str]:
    from aidetector.server.cameras.asking import identity

    assert camera.onvif
    address, login = camera.onvif.address, login_of(camera.source)

    async def there(host: str) -> bool:
        return (await identity(at_host(address, host), login)).serial == serial

    answers = await asyncio.gather(*map(there, asked := list(hosts)))
    return [host for host, answer in zip(asked, answers, strict=True) if answer]


class Installation(Protocol):
    """What following the cameras needs of the rest of the server."""

    @property
    def settings(self) -> Settings: ...

    def camera_states(self) -> Mapping[str, CameraState] | None:
        """None while monitoring is off."""
        ...

    async def remember_device(
        self, camera: str, source: str, device: DeviceConfig
    ) -> None: ...

    async def cameras_moved(self, moves: list[Move]) -> list[Move]:
        """Has the settings follow, and gives the moves that were made."""
        ...


class Following:
    def __init__(
        self,
        installation: Installation,
        now: Callable[[], float] = time.monotonic,
        recognise: Callable[[CameraConfig], Awaitable[DeviceConfig | None]] = recognise,
        find: Callable[[Cameras], Awaitable[list[Move]]] = find,
    ):
        self.installation = installation
        self.now = now
        self._recognise = recognise
        self._find = find
        self._lost: dict[str, float] = {}
        """Since when a camera gives no pictures."""
        self._asked: dict[str, float] = {}
        """When a camera was last asked what tells it apart."""
        self._searched: float | None = None

    async def run(self) -> None:
        while True:
            try:
                await self.look()
            except Exception:
                logger.exception("Could not look for cameras that moved")
            await asyncio.sleep(LOOK_EVERY)

    async def look(self) -> None:
        states, now = self.installation.camera_states() or {}, self.now()
        cameras = self.installation.settings.cameras
        for id in list(self._lost):
            if states.get(id) not in {"offline", "connecting"}:
                del self._lost[id]
        for id, state in states.items():
            if state in {"offline", "connecting"}:
                self._lost.setdefault(id, now)
        await self._recognise_new(
            {
                id: camera
                for id, camera in cameras.items()
                if states.get(id) == "watched" and not camera.device
            }
        )
        lost = {
            id: cameras[id]
            for id, since in self._lost.items()
            if now - since >= LOST and id in cameras and cameras[id].device
        }
        if lost and (self._searched is None or now - self._searched >= SEARCH_EVERY):
            self._searched = now
            if found := await self._find(lost):
                for move in await self.installation.cameras_moved(found):
                    self._lost.pop(move.camera, None)
                    logger.info("Camera %s is now at %s", move.camera, move.host)

    async def _recognise_new(self, cameras: Cameras) -> None:
        for id, camera in cameras.items():
            asked = self._asked.get(id)
            if asked is not None and self.now() - asked < ASK_AGAIN:
                continue
            self._asked[id] = self.now()
            if device := await self._recognise(camera):
                await self.installation.remember_device(id, camera.source, device)


def notice(settings: Settings, moves: list[Move]) -> str:
    """What the phone alarm tells of cameras that moved."""
    told = [
        text(
            settings.language,
            "relocation.moved",
            camera=called(settings.cameras[move.camera]),
            host=move.host,
        )
        for move in moves
    ]
    tip = text(settings.language, "relocation.tip")
    return "\n".join([*(f"📍 {line}" for line in told), tip])
