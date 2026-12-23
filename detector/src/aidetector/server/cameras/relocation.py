"""Follows cameras whose network address changed, as when a router hands
out addresses by itself.

While a camera is watched it is asked once what tells it apart: the MAC
address the computer sees it at, and the serial number it gives over ONVIF.
When it has had no pictures for two minutes, the networks are searched for
it, and once it is found at exactly one other address its settings follow.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from aidetector.server.cameras import onvif
from aidetector.server.cameras.network import (
    is_open,
    local_addresses,
    nearby,
    neighbours,
    read_neighbours,
)
from aidetector.server.settings.edits import moved_source
from aidetector.server.status import CameraState
from aidetector.server.texts import text

logger = logging.getLogger(__name__)

LOST = 2 * 60.0
SEARCH_EVERY = 5 * 60.0
ASK_AGAIN = 60 * 60.0


def stream_port(source: str) -> int:
    parts = urlsplit(source)
    return parts.port or {"rtsp": 554, "rtsps": 322, "https": 443}.get(parts.scheme, 80)


async def learn(camera: dict[str, Any]) -> dict[str, str] | None:
    """What tells a camera apart, or None when nothing does."""
    source = camera["source"]
    host = urlsplit(source).hostname
    if not host:
        return None
    username, password = onvif.login_of(source)
    device = (
        await onvif.identity(camera["onvif"]["address"], username, password)
        if camera.get("onvif")
        else {}
    )
    if nearby(host):
        await is_open(host, stream_port(source))
        if seen := (await read_neighbours()).get(host):
            # What the computer sees at the address is the camera itself.
            device["mac"] = seen
    return device if device.get("mac") or device.get("serial") else None


@dataclass(frozen=True)
class Move:
    id: str
    source: str
    host: str


async def locate(lost: dict[str, dict[str, Any]]) -> list[Move]:
    """The lost cameras found at exactly one other address."""
    hosts = list(
        dict.fromkeys(
            h for _, address in local_addresses() for h in neighbours(address)
        )
    )
    ports = {stream_port(camera["source"]) for camera in lost.values()}
    answered = set()

    async def ask(host: str, port: int) -> None:
        if await is_open(host, port):
            answered.add(host)

    # Speaking to every address fills the neighbour table, and tells which stream at all.
    await asyncio.gather(*(ask(host, port) for host in hosts for port in ports))
    table = await read_neighbours()

    async def find(id: str, camera: dict[str, Any]) -> Move | None:
        device, source = camera["device"], camera["source"]
        old = urlsplit(source).hostname
        found = (
            [host for host, mac in table.items() if mac == device.get("mac")]
            if device.get("mac")
            else []
        )
        if not found and device.get("serial") and camera.get("onvif"):
            username, password = onvif.login_of(source)
            candidates = [host for host in answered if host != old]
            serials = await asyncio.gather(
                *(
                    onvif.identity(
                        moved_source(camera["onvif"]["address"], host),
                        username,
                        password,
                    )
                    for host in candidates
                )
            )
            found = [
                h
                for h, s in zip(candidates, serials, strict=True)
                if s.get("serial") == device["serial"]
            ]
        # The old address can keep the camera's entry a while after it moved.
        elsewhere = [host for host in found if host != old]
        return Move(id, source, elsewhere[0]) if len(elsewhere) == 1 else None

    moves = await asyncio.gather(*(find(id, camera) for id, camera in lost.items()))
    return [move for move in moves if move]


class Relocation:
    def __init__(
        self,
        settings: Callable[[], dict[str, Any]],
        states: Callable[[], dict[str, CameraState] | None],
        remember: Callable[[str, str, dict[str, str]], Awaitable[None]],
        relocate: Callable[[list[Move]], Awaitable[list[Move]]],
        moved: Callable[[list[Move]], Awaitable[None]],
        clock: Callable[[], float],
        learn: Callable[[dict[str, Any]], Awaitable[dict[str, str] | None]] = learn,
        locate: Callable[[dict[str, dict[str, Any]]], Awaitable[list[Move]]] = locate,
    ):
        """`states` is None while monitoring is switched off; `learn` and
        `locate` ask the network."""
        self.learn = learn
        self.locate = locate
        self.settings = settings
        self.states = states
        self.remember = remember
        self.relocate = relocate
        self.moved = moved
        self.clock = clock
        self._lost: dict[str, float] = {}
        self._asked: dict[str, float] = {}
        self._searched = float("-inf")

    def _sort(self, states: dict[str, CameraState], now: float) -> tuple[dict, dict]:
        """Cameras that answer but whose device is not known yet, and known
        devices lost long enough to look for."""
        unknown, lost = {}, {}
        for id, camera in self.settings().get("cameras", {}).items():
            state = states.get(id)
            if state in ("monitoring", "receiving"):
                self._lost.pop(id, None)
                if (
                    not camera.get("device")
                    and now - self._asked.get(id, float("-inf")) >= ASK_AGAIN
                ):
                    unknown[id] = camera
            elif state in ("offline", "failed", "connecting"):
                since = self._lost.setdefault(id, now)
                if camera.get("device") and now - since >= LOST:
                    lost[id] = camera
            else:
                # Paused, or watched by no detector: nothing to follow.
                self._lost.pop(id, None)
        return unknown, lost

    async def look(self) -> None:
        states, now = self.states(), self.clock()
        if states is None:
            self._lost.clear()
            return
        unknown, lost = self._sort(states, now)
        for id, camera in unknown.items():
            self._asked[id] = now
            if device := await self.learn(camera):
                await self.remember(id, camera["source"], device)
        if not lost or now - self._searched < SEARCH_EVERY:
            return
        self._searched = now
        found = await self.locate(lost)
        made = await self.relocate(found) if found else []
        for move in made:
            self._lost.pop(move.id, None)
            logger.info(
                "Camera %s moved from %s to %s",
                move.id,
                urlsplit(move.source).hostname,
                move.host,
            )
        if made:
            await self.moved(made)

    async def run(self) -> None:
        while True:
            try:
                await self.look()
            except Exception:
                logger.exception("Looking for cameras that moved failed")
            await asyncio.sleep(10)


def notice(settings: dict[str, Any], moves: list[Move]) -> str | None:
    """What the phone alarm tells of cameras that moved, for those who asked
    for outage notices."""
    alarm = settings.get("alarm") or {}
    language = settings.get("language")
    cameras = settings.get("cameras", {})
    lines = [
        "📍 "
        + text(
            language,
            "relocation.moved",
            camera=cameras[move.id].get("name", move.id),
            host=move.host,
        )
        for move in moves
        if move.id in cameras
    ]
    if not (alarm.get("topic") and alarm.get("outages") and lines):
        return None
    return "\n".join([*lines, text(language, "relocation.tip")])
