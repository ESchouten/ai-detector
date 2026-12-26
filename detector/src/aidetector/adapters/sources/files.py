import logging
import math
from collections.abc import Collection, Generator, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

import cv2

from aidetector.adapters.diagnostics import resource_label
from aidetector.adapters.media.images import read_image, shrink_image
from aidetector.adapters.sources.fisheye import FromAbove
from aidetector.application.ports import (
    ReportStatus,
    SourceBatch,
    SourceError,
    StatusEvent,
    ignore_status,
)
from aidetector.configuration.common import source_kind
from aidetector.domain.models import Frame

logger = logging.getLogger(__name__)


class FileSource:
    def __init__(
        self,
        cameras: Mapping[str, str],
        width: int,
        interval: float,
        started_at: datetime | None = None,
        report_status: ReportStatus = ignore_status,
        whole: Collection[str] = (),
    ):
        """`cameras` says the file of each, by its ID. Those in `whole` also give
        each picture as it is in the file."""
        self.cameras = cameras
        self.width = width
        self.interval = interval
        self.whole = frozenset(whole)
        self.started_at = started_at
        self.report_status = report_status
        self._stop = Event()

    def batches(self) -> Generator[SourceBatch, None, None]:
        for index, (camera, source) in enumerate(self.cameras.items()):
            if self._stop.is_set():
                return
            logger.info(
                "Reading file source %d/%d [%s]: %s",
                index + 1,
                len(self.cameras),
                camera,
                resource_label(source),
            )
            started_at = self.started_at or datetime.now()
            if source_kind(source) == "image":
                image = read_image(Path(source))
                if image is None:
                    raise SourceError(f"Cannot read image source {index + 1}")
                self.report_status(StatusEvent("frame", camera))
                yield self._batch(camera, FromAbove(camera)(Frame(started_at, image)))
            else:
                yield from self._video(camera, source, index, started_at)
            logger.info("Finished file source %d/%d", index + 1, len(self.cameras))
            yield SourceBatch({}, finished=(camera,))

    def _batch(self, camera: str, frame: Frame) -> SourceBatch:
        shrunk = Frame(frame.date, shrink_image(frame.image, self.width))
        return SourceBatch(
            {camera: (shrunk,)},
            originals={camera: frame.image} if camera in self.whole else {},
        )

    def _video(
        self, camera: str, source: str, index: int, started_at: datetime
    ) -> Generator[SourceBatch, None, None]:
        capture = (
            cv2.VideoCapture(
                source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    5000,
                ],
            )
            if urlsplit(source).scheme in {"http", "https"}
            else cv2.VideoCapture(source)
        )
        try:
            if not capture.isOpened():
                raise SourceError(f"Cannot open video source {index + 1}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise SourceError(f"Video source {index + 1} has no valid frame rate")
            from_above = FromAbove(camera)
            frame_index = 0
            next_sample = timedelta(0)
            while not self._stop.is_set():
                available, image = capture.read()
                if not available:
                    return
                elapsed = timedelta(seconds=frame_index / fps)
                frame_index += 1
                if elapsed < next_sample:
                    continue
                next_sample = elapsed + timedelta(seconds=self.interval)
                self.report_status(StatusEvent("frame", camera))
                yield self._batch(
                    camera, from_above(Frame(started_at + elapsed, image))
                )
        finally:
            capture.release()

    def close(self) -> None:
        self._stop.set()
