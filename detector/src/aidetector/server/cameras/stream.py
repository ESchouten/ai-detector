"""Pictures of a camera, by an FFmpeg of our own: for a camera that the
detector does not read, or before it is saved."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import AsyncGenerator
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from aidetector.server.logs import redact
from aidetector.server.problems import Code, Problem

logger = logging.getLogger(__name__)

FIRST_PICTURE = 20.0
NEXT_PICTURE = 8.0
"""Seconds after which a camera that shows nothing more is given up."""
CHECK_WITHIN = 25.0
QUIET = ("-hide_banner", "-loglevel", "error", "-nostdin")
FAILURES: dict[Code, str] = {
    "camera_check_no_space": r"No space left on device|Disk quota exceeded",
    "camera_login_refused": r"\b(401|403)\b|unauthori[sz]ed|not ?authori[sz]ed"
    r"|(authentication|authorization) failed",
    "camera_no_answer": r"refused|not known|unreachable|timed? ?out|timeout|No route"
    r"|Host is down",
    "camera_stream_unsupported": r"Invalid data found|does not contain any stream"
    r"|matches no streams|unsupported codec|decoder.*not found"
    r"|Could not find codec parameters",
}


def _input(source: str) -> tuple[str, ...]:
    """What reads a camera, which has to answer within ten seconds."""
    if not re.match(r"rtsps?://", source, re.IGNORECASE):
        return ("-rw_timeout", "10000000", "-i", source)
    quick = ("-threads", "1", "-analyzeduration", "1000000", "-probesize", "1000000")
    return ("-rtsp_transport", "tcp", "-timeout", "10000000", *quick, "-i", source)


async def _ffmpeg(*arguments: str, stdout: int) -> asyncio.subprocess.Process:
    try:
        return await asyncio.create_subprocess_exec(
            # The one that comes with the detector, or IMAGEIO_FFMPEG_EXE.
            get_ffmpeg_exe(),
            *QUIET,
            *arguments,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=stdout,
            stderr=asyncio.subprocess.PIPE,
        )
    except (OSError, RuntimeError) as error:
        raise Problem("camera_software_missing", status=503) from error


async def _end(process: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), 2)
    except TimeoutError:
        process.kill()


async def pictures(source: str) -> AsyncGenerator[bytes]:
    """The camera's pictures as JPEGs, at most eight a second, until it stops
    giving them."""
    process = await _ffmpeg(
        *_input(source),
        *("-map", "0:v:0", "-c:v", "mjpeg", "-q:v", "7", "-threads", "1"),
        # Pictures as they come: a fixed rate repeats them after a gap.
        *("-fps_mode", "passthrough", "-filter_threads", "1", "-vf"),
        "select='isnan(prev_selected_t)+gte(abs(t-prev_selected_t),1/8)',"
        "scale=960:-1:flags=lanczos",
        *("-f", "mpjpeg", "pipe:1"),
        stdout=asyncio.subprocess.PIPE,
    )
    assert process.stdout and process.stderr
    said = asyncio.create_task(process.stderr.read())
    wait = FIRST_PICTURE
    try:
        while True:
            async with asyncio.timeout(wait):
                header = await process.stdout.readuntil(b"\r\n\r\n")
                length = re.search(rb"Content-length: (\d+)", header, re.IGNORECASE)
                jpeg = await process.stdout.readexactly(int(length[1]) if length else 0)
            wait = NEXT_PICTURE
            yield jpeg
    except (TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        pass
    finally:
        await _end(process)
        if words := (await said).decode("utf-8", "replace").strip():
            logger.warning(
                "Pictures of %s ended: %s", redact(source), redact(words)[-2000:]
            )


async def take_picture(source: str, picture: Path) -> None:
    """Saves what the camera sees, two seconds into its stream: a stream can
    begin between two whole pictures."""
    process = await _ffmpeg(
        *_input(source),
        *("-map", "0:v:0", "-vf", "fps=12,scale=640:-2", "-frames:v", "24"),
        *("-update", "1", "-y", str(picture)),
        stdout=asyncio.subprocess.DEVNULL,
    )
    try:
        _, said = await asyncio.wait_for(process.communicate(), CHECK_WITHIN)
    except TimeoutError:
        process.kill()
        await process.wait()
        logger.warning("%s gave no picture in time", redact(source))
        raise Problem("camera_check_slow") from None
    if process.returncode == 0 and picture.exists():
        return
    words = redact(said.decode("utf-8", "replace").strip())
    logger.warning("%s gave no picture: %s", redact(source), words[-2000:])
    raise Problem(
        next(
            (code for code, said in FAILURES.items() if re.search(said, words, re.I)),
            "camera_not_connected",
        )
    )
