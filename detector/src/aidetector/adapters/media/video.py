"""Prepare event frames and encode bounded MP4 attachments through FFmpeg."""

import math
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import replace
from itertools import chain
from pathlib import Path
from threading import Event, Timer
from typing import IO, cast

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from aidetector.adapters.media import MediaError
from aidetector.adapters.media.annotation import Sides
from aidetector.adapters.media.images import (
    crop_observation,
    draw_boxes,
    even_width,
    observation_image,
)
from aidetector.domain.models import BoundingBox, Individual, Observation, Pixels

ENCODING_TIMEOUT = 120.0

# Seconds without a finding that a video bridges when the object was found in
# the same place before and after: its score dipped under the limit, it did not
# leave, and a box that blinks off and on is hard to watch.
BRIDGED = 1.5


def _center(box: BoundingBox) -> tuple[float, float]:
    return (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2


def _moved(
    earlier: Sequence[BoundingBox], later: Sequence[BoundingBox], share: float
) -> tuple[BoundingBox, ...]:
    """Move each later box this share of the way from the nearest earlier one."""
    moved = []
    for box in later:
        same = [origin for origin in earlier if origin.label == box.label]
        if not same:
            moved.append(box)
            continue
        origin = min(same, key=lambda item: math.dist(_center(item), _center(box)))
        moved.append(
            replace(
                box,
                x1=round(origin.x1 + (box.x1 - origin.x1) * share),
                y1=round(origin.y1 + (box.y1 - origin.y1) * share),
                x2=round(origin.x2 + (box.x2 - origin.x2) * share),
                y2=round(origin.y2 + (box.y2 - origin.y2) * share),
            )
        )
    return tuple(moved)


def _overlap(first: BoundingBox, second: BoundingBox) -> bool:
    return (
        first.x1 < second.x2
        and second.x1 < first.x2
        and first.y1 < second.y2
        and second.y1 < first.y2
    )


def _bridged(
    earlier: Sequence[BoundingBox], later: Sequence[BoundingBox], share: float
) -> tuple[BoundingBox, ...]:
    """The boxes found in the same place on both sides of a short gap, moving
    from one to the other without a score: none above the limit was measured."""
    kept = [
        box
        for box in later
        if any(
            box.label == origin.label and _overlap(box, origin) for origin in earlier
        )
    ]
    return tuple(replace(box, confidence=None) for box in _moved(earlier, kept, share))


def _frame_boxes(
    observations: Sequence[Observation],
) -> Iterator[Sequence[BoundingBox]]:
    """Boxes per frame. Only scored frames were evaluated; frames between two of
    them show the boxes moving from one to the next. A frame whose evaluation
    found nothing shows no box, so a missed detection is not drawn over, unless
    it lies in a gap of at most `BRIDGED` seconds with the object in the same
    place on both sides."""
    scored = [item for item in observations if item.confidence]
    dates = [item.date for item in scored]
    for item in observations:
        index = bisect_left(dates, item.date)
        if index == len(scored):
            yield ()
        elif index == 0 or dates[index] == item.date:
            yield scored[index].boxes if item.boxes else ()
        else:
            earlier, later = scored[index - 1], scored[index]
            gap = (later.date - earlier.date).total_seconds()
            share = (item.date - earlier.date) / (later.date - earlier.date)
            if item.boxes:
                yield _moved(earlier.boxes, later.boxes, share)
            elif gap <= BRIDGED:
                yield _bridged(earlier.boxes, later.boxes, share)
            else:
                yield ()


def _video_frames(
    observations: Sequence[Observation],
    plot: bool,
    padding: float,
    individuals: Sequence[Individual],
) -> Iterator[Pixels]:
    boxes = [box for observation in observations for box in observation.boxes]
    region = BoundingBox.enclosing(boxes)
    sides: Sides = {}
    if region is None:
        for item in observations:
            yield (
                draw_boxes(item, individuals=individuals, sides=sides)
                if plot
                else observation_image(item)
            )
        return
    for observation, plot_boxes in zip(
        observations, _frame_boxes(observations), strict=True
    ):
        raw = observation_image(observation)
        source = (
            observation
            if observation.image is not None
            else replace(observation, image=raw, encoded_image=None)
        )
        frame = crop_observation(
            source,
            region=region,
            padding=padding,
            plot=plot,
            plot_boxes=plot_boxes,
            individuals=individuals,
            sides=sides,
        )
        yield frame if frame is not None else raw


def _encode(
    executable: str,
    frames: Iterator[Pixels],
    size: tuple[int, int],
    fps: float,
    output: Path,
    *,
    width: int,
    crf: int,
) -> bytes:
    """Hand FFmpeg each frame as it is prepared: no raw clip is held or stored."""
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-vf",
        f"scale={width}:-2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output),
    ]
    expired = Event()
    # A file, not a pipe: FFmpeg never waits on its diagnostics while it is fed.
    with output.with_suffix(".log").open("w+b") as diagnostics:
        try:
            with subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=diagnostics,
                creationflags=subprocess.CREATE_NO_WINDOW
                if sys.platform == "win32"
                else 0,
            ) as process:

                def expire() -> None:
                    expired.set()
                    process.kill()

                watchdog = Timer(ENCODING_TIMEOUT, expire)
                watchdog.start()
                try:
                    # The annotation covers every choice of input; this one is a pipe.
                    _feed(cast(IO[bytes], process.stdin), frames, size)
                    process.wait()
                finally:
                    watchdog.cancel()
                    process.kill()
        except OSError as error:
            raise MediaError("FFmpeg could not finish encoding the event") from error
        if process.returncode:
            if expired.is_set():
                raise MediaError("FFmpeg could not finish encoding the event")
            diagnostics.seek(0)
            diagnostic = diagnostics.read().decode("utf-8", errors="replace").strip()
            raise MediaError(f"FFmpeg encoding failed: {diagnostic}")
    return output.read_bytes()


def _feed(stdin: IO[bytes], frames: Iterator[Pixels], size: tuple[int, int]) -> None:
    try:
        with stdin:
            for frame in frames:
                if frame.shape[1::-1] != size:
                    frame = cv2.resize(frame, size)
                stdin.write(memoryview(np.ascontiguousarray(frame)))
    except OSError:
        # FFmpeg stopped reading, and reads to the end unless it fails or is
        # stopped: its exit status tells.
        pass


def _encoding_attempts(width: int, crf: int) -> Iterator[tuple[int, int]]:
    yield width, crf
    max_crf = max(crf, 36)
    for candidate_crf in range(crf + 4, max_crf + 4, 4):
        yield width, candidate_crf
    while width > 160:
        width = max(160, even_width(int(width * 0.8)))
        yield width, max_crf


def encode_video(
    observations: Sequence[Observation],
    width: int | None,
    crf: int,
    padding: float,
    data_max: int | None = None,
    plot: bool = True,
    individuals: Sequence[Individual] = (),
) -> bytes:
    """The event as an MP4 around its boxes; drawn on, it shows the boxes and
    each individual's name where it was."""
    try:
        executable = get_ffmpeg_exe()
    except RuntimeError as error:
        raise MediaError(
            "FFmpeg is unavailable; install it or set IMAGEIO_FFMPEG_EXE"
        ) from error
    duration = (observations[-1].date - observations[0].date).total_seconds()
    fps = (len(observations) - 1) / duration if duration > 0 else 1.0
    frames = _video_frames(observations, plot, padding, individuals)
    first = next(frames)
    height, source_width = first.shape[:2]
    try:
        with tempfile.TemporaryDirectory(prefix="aidetector-media-") as directory:
            output = Path(directory) / "video.mp4"
            target_width = even_width(min(width or source_width, source_width))
            for candidate_width, candidate_crf in _encoding_attempts(target_width, crf):
                encoded = _encode(
                    executable,
                    chain((first,), frames),
                    (source_width, height),
                    fps,
                    output,
                    width=candidate_width,
                    crf=candidate_crf,
                )
                if data_max is None or len(encoded) <= data_max:
                    return encoded
                # Another attempt prepares the frames again: no clip is kept for it.
                frames = _video_frames(observations, plot, padding, individuals)
                first = next(frames)
    except OSError as error:
        raise MediaError("Cannot prepare or read video data") from error
    raise MediaError("MP4 cannot fit the configured size limit")
