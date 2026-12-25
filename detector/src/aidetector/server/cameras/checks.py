"""The picture of a camera that is being added: people see that it is the right
one, and an address is saved only after it showed one."""

from __future__ import annotations

import asyncio
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from aidetector.server.cameras.stream import take_picture
from aidetector.server.problems import Problem

VALID_FOR = 15 * 60.0
KEPT = 16


@dataclass(frozen=True)
class _Check:
    source: str
    at: float
    picture: Path


class CameraChecks:
    def __init__(
        self,
        directory: Path,
        now: Callable[[], float] = time.time,
        take: Callable[[str, Path], Awaitable[None]] = take_picture,
    ):
        self.directory = directory
        self.now = now
        self._take = take
        self._checks: dict[str, _Check] = {}
        self._one_at_a_time = asyncio.Lock()
        """Several cameras are added at once, and decoding all would take the computer."""

    async def check(self, source: str) -> str:
        """The ID of the check, once the camera showed a picture."""
        async with self._one_at_a_time:
            self._make_room()
            id = str(uuid.uuid4())
            picture = self.directory / f"{id}.jpg"
            try:
                await self._take(source, picture)
            except BaseException:
                picture.unlink(missing_ok=True)
                raise
            self._checks[id] = _Check(source, self.now(), picture)
            return id

    def _valid(self, id: str | None) -> _Check | None:
        check = self._checks.get(id or "")
        return check if check and self.now() - check.at < VALID_FOR else None

    def confirm(self, id: str | None, source: str) -> None:
        """Refuses an address that did not just show a picture."""
        check = self._valid(id)
        if not check or check.source != source:
            raise Problem("camera_check_again", status=409)

    def picture(self, id: str) -> Path | None:
        check = self._valid(id)
        return check.picture if check else None

    def _make_room(self) -> None:
        if not self._checks:
            # What an earlier run left.
            shutil.rmtree(self.directory, ignore_errors=True)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        for id in list(self._checks):
            if not self._valid(id) or len(self._checks) >= KEPT:
                self._checks.pop(id).picture.unlink(missing_ok=True)
