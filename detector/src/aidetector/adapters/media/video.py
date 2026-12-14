"""Prepare event frames and encode bounded MP4 attachments through FFmpeg."""

import math
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path

import cv2
from imageio_ffmpeg import get_ffmpeg_exe

from aidetector.adapters.media import MediaError
from aidetector.adapters.media.images import (
    Image,
    crop_observation,
    draw_boxes,
    even_width,
    observation_image,
)
from aidetector.domain.models import BoundingBox, Observation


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


def _frame_boxes(
    observations: Sequence[Observation],
) -> Iterator[Sequence[BoundingBox]]:
    """Boxes per frame. Only scored frames were evaluated; frames between two of
    them show the boxes moving from one to the next. A frame whose evaluation
    found nothing shows no box, so a missed detection is not drawn over."""
    scored = [item for item in observations if item.confidence]
    dates = [item.date for item in scored]
    for item in observations:
        index = bisect_left(dates, item.date)
        if not item.boxes or index == len(scored):
            yield ()
        elif index == 0 or dates[index] == item.date:
            yield scored[index].boxes
        else:
            earlier, later = scored[index - 1], scored[index]
            share = (item.date - earlier.date) / (later.date - earlier.date)
            yield _moved(earlier.boxes, later.boxes, share)


def _video_frames(
    observations: Sequence[Observation], plot: bool, padding: float
) -> Iterator[Image]:
    boxes = [box for observation in observations for box in observation.boxes]
    region = BoundingBox.enclosing(boxes)
    if region is None:
        for item in observations:
            yield draw_boxes(item) if plot else observation_image(item)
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
        )
        yield frame if frame is not None else raw


@dataclass(frozen=True)
class _RawVideo:
    path: Path
    width: int
    height: int
    fps: float

    @classmethod
    def from_frames(
        cls, path: Path, frames: Iterator[Image], fps: float
    ) -> "_RawVideo":
        first = next(frames)
        height, width = first.shape[:2]
        # Spool once so every encoding attempt can stream the same input without
        # retaining another full clip of transformed arrays in memory.
        with path.open("wb") as raw:
            for frame in chain((first,), frames):
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height))
                raw.write(frame.tobytes())
        return cls(path, width, height, fps)

    def encode(self, executable: str, output: Path, *, width: int, crf: int) -> bytes:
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
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "fast",
            "-vf",
            f"scale={width}:-2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(output),
        ]
        try:
            with self.path.open("rb") as raw:
                process = subprocess.run(
                    command,
                    stdin=raw,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=120,
                    check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW
                    if sys.platform == "win32"
                    else 0,
                )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise MediaError("FFmpeg could not finish encoding the event") from error
        if process.returncode:
            diagnostic = process.stderr.decode("utf-8", errors="replace").strip()
            raise MediaError(f"FFmpeg encoding failed: {diagnostic}")
        return output.read_bytes()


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
) -> bytes:
    try:
        executable = get_ffmpeg_exe()
    except RuntimeError as error:
        raise MediaError(
            "FFmpeg is unavailable; install it or set IMAGEIO_FFMPEG_EXE"
        ) from error
    duration = (observations[-1].date - observations[0].date).total_seconds()
    fps = (len(observations) - 1) / duration if duration > 0 else 1.0
    frames = _video_frames(observations, plot, padding)
    try:
        with tempfile.TemporaryDirectory(prefix="aidetector-media-") as directory:
            raw = _RawVideo.from_frames(Path(directory) / "frames.bgr", frames, fps)
            output = Path(directory) / "video.mp4"
            target_width = even_width(min(width or raw.width, raw.width))
            for candidate_width, candidate_crf in _encoding_attempts(target_width, crf):
                encoded = raw.encode(
                    executable, output, width=candidate_width, crf=candidate_crf
                )
                if data_max is None or len(encoded) <= data_max:
                    return encoded
    except OSError as error:
        raise MediaError("Cannot prepare or read video data") from error
    raise MediaError("MP4 cannot fit the configured size limit")
