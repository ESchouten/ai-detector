"""A picture of a camera that is being added, which it must show before its
address is saved. Checks run one at a time: set-up connects several cameras
at once, and the others wait."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from aidetector.server.live import camera_input, ffmpeg
from aidetector.server.logs import redact
from aidetector.server.problems import Problem

logger = logging.getLogger(__name__)

CHECK_FOR = 15 * 60
KEPT = 16
PICTURE = "picture.jpg"


def failure(said: str) -> Problem:
    """What a person can do about what FFmpeg said."""
    if re.search(r"No space left on device|Disk quota exceeded", said, re.I):
        return Problem("camera_check_no_space")
    if re.search(
        r"\b(401|403)\b|unauthori[sz]ed|not ?authori[sz]ed|authentication failed|authorization failed",
        said,
        re.I,
    ):
        return Problem("camera_login_refused")
    if re.search(
        r"refused|not known|unreachable|timed? ?out|timeout|No route", said, re.I
    ):
        return Problem("camera_no_answer")
    if re.search(
        r"Invalid data found|does not contain any stream|matches no streams|unsupported codec"
        r"|decoder.*not found|Could not find codec parameters",
        said,
        re.I,
    ):
        return Problem("camera_stream_unsupported")
    return Problem("camera_not_connected")


@dataclass
class _Check:
    source: str
    at: float
    folder: Path


class CameraChecks:
    def __init__(
        self, directory: Path, clock: Callable[[], float] = time.time, program=ffmpeg
    ):
        self.directory = directory
        self.clock = clock
        self.program = program
        self._checks: dict[str, _Check] = {}
        self._lock = asyncio.Lock()

    async def check(self, source: str) -> str:
        """The check's ID, once the camera showed a picture."""
        async with self._lock:
            self._prune()
            id = str(uuid.uuid4())
            folder = self.directory / id
            folder.mkdir(parents=True, mode=0o700)
            try:
                await self._picture(source, folder / PICTURE)
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            self._checks[id] = _Check(source, self.clock(), folder)
            return id

    async def _picture(self, source: str, picture: Path) -> None:
        """Two seconds into the stream, by when it shows what the camera sees."""
        try:
            process = await asyncio.create_subprocess_exec(
                self.program(),
                "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                *camera_input(source),
                "-map", "0:v:0", "-an", "-vf", "fps=12,scale=640:-2",
                # A live stream may start between keyframes: count decoded pictures.
                "-frames:v", "24", "-update", "1", str(picture),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )  # fmt: skip
        except FileNotFoundError as error:
            raise Problem("camera_software_missing", status=503) from error
        try:
            _, said = await asyncio.wait_for(process.communicate(), 25)
        except TimeoutError:
            process.kill()
            await process.wait()
            logger.warning("Camera check of %s gave no picture in time", redact(source))
            raise Problem("camera_check_slow") from None
        if process.returncode != 0 or not picture.exists():
            text = redact(said.decode("utf-8", "replace").strip())
            logger.warning(
                "Camera check of %s failed: %s", redact(source), text[-2000:]
            )
            raise failure(text)

    def confirm(self, id: str | None, source: str) -> None:
        """Refuses to save an address that has not just shown a picture."""
        check = self._checks.get(id or "")
        if not check or check.source != source or self.clock() - check.at >= CHECK_FOR:
            raise Problem("camera_check_again", status=409)

    def picture(self, id: str) -> Path | None:
        check = self._checks.get(id)
        if not check or self.clock() - check.at >= CHECK_FOR:
            return None
        return check.folder / PICTURE

    def _prune(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        cutoff = self.clock() - CHECK_FOR
        for id, check in list(self._checks.items()):
            if check.at <= cutoff or len(self._checks) >= KEPT:
                shutil.rmtree(check.folder, ignore_errors=True)
                del self._checks[id]
        # Also those an earlier run left.
        for folder in self.directory.iterdir():
            if folder.name not in self._checks and folder.is_dir():
                if folder.stat().st_mtime <= cutoff:
                    shutil.rmtree(folder, ignore_errors=True)
