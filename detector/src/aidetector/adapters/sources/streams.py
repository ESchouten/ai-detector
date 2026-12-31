import logging
import math
from collections import deque
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from datetime import datetime
from threading import Condition, Event, Thread
from time import monotonic
from typing import Protocol

import cv2

from aidetector.adapters.diagnostics import resource_label
from aidetector.adapters.media.images import even_width, shrink_image
from aidetector.adapters.sources.fisheye import WIDTH_MAX as FISHEYE_WIDTH_MAX
from aidetector.adapters.sources.fisheye import FromAbove
from aidetector.application.ports import (
    ReportStatus,
    SourceBatch,
    SourceError,
    StatusEvent,
    ignore_status,
)
from aidetector.domain.models import Frame, Pixels

logger = logging.getLogger(__name__)
_CAPTURE_TIMEOUT_MS = 10000
# Longest a detector waits, after the first of its cameras delivers a sample,
# for the others that are due at the same moment, so one inference batch takes
# them together. Never more than half the sampling interval.
GATHER_SECONDS = 0.1


def next_moment(instant: float, step: float) -> float:
    """The first multiple of `step` after `instant`.

    Sampling at multiples of the interval, instead of an interval after each
    camera's own last sample, makes a detector's cameras due at the same
    moments, so their samples reach inference together.
    """
    if step <= 0:
        return instant
    # The small allowance keeps a sample taken at a multiple, such as 0.3 for
    # 0.1, from naming that same moment as its next.
    return (math.floor(instant / step + 1e-9) + 1) * step


class CapturedFrame:
    """Lazily resize one decoded frame for its subscribers, once per width.

    Only the camera's capture thread accesses this cache. Subscribers retain
    immutable frames, not the cache, so variants live only as long as needed.
    """

    def __init__(self, frame: Frame):
        frame.image.setflags(write=False)
        self.original = frame
        self._sizes: dict[int, Frame] = {}

    def at_width(self, width: int) -> Frame:
        width = even_width(width)
        if self.original.image.shape[1] <= width:
            return self.original
        if width not in self._sizes:
            image = shrink_image(self.original.image, width)
            image.setflags(write=False)
            self._sizes[width] = Frame(self.original.date, image)
        return self._sizes[width]


class Viewer(Protocol):
    """Shows people a camera's pictures, apart from what detection keeps."""

    def wants(self, camera: str, sampled_at: float) -> bool: ...

    def show(self, camera: str, frame: CapturedFrame, sampled_at: float) -> None: ...


class StreamSource:
    """One detector's bounded subscription to shared live captures."""

    def __init__(
        self,
        cameras: Collection[str],
        width: int,
        retention: int,
        interval: float,
        whole: Collection[str] = (),
    ):
        """The cameras in `whole` also give each sample's picture as the
        camera gave it."""
        self.cameras = cameras
        self.width = width
        self.retention = retention
        self.interval = interval
        self.whole = frozenset(whole)
        self._condition = Condition()
        self._frames: dict[str, deque[Frame]] = {}
        self._originals: dict[str, Pixels] = {}
        self._between: dict[str, deque[Frame]] = {}
        self._next_keep = dict.fromkeys(cameras, 0.0)
        self._next_sample = dict.fromkeys(cameras, 0.0)
        # How many seconds the last batch took.
        self._busy = 0.0
        self._closed = False
        self._error: Exception | None = None

    def wants(self, camera: str, sampled_at: float) -> bool:
        """Whether publish() would keep a frame of this camera sampled now."""
        with self._condition:
            return not self._closed and sampled_at >= self._next_keep[camera]

    def publish(self, camera: str, frame: CapturedFrame, sampled_at: float) -> None:
        with self._condition:
            if self._closed or sampled_at < self._next_keep[camera]:
                return
            # Frames between samples are kept, evenly spread up to the retention,
            # so an event video stays smooth when an interval is set or a batch
            # takes long. More than that would be converted for nothing. A single
            # frame is not spread: it has to be the newest when the batch is done.
            busy = self._busy if self.retention > 1 else 0.0
            self._next_keep[camera] = next_moment(
                sampled_at, max(self.interval, busy) / self.retention
            )
        # Shrunk outside the lock: the detector's other cameras do not wait for it.
        kept = frame.at_width(self.width)
        with self._condition:
            between = self._between.setdefault(camera, deque(maxlen=self.retention))
            between.append(kept)
            if sampled_at < self._next_sample[camera]:
                return
            self._next_sample[camera] = next_moment(sampled_at, self.interval)
            self._frames.setdefault(camera, deque(maxlen=self.retention)).extend(
                between
            )
            between.clear()
            if camera in self.whole:
                self._originals[camera] = frame.original.image
            self._condition.notify()

    def fail(self, error: Exception) -> None:
        with self._condition:
            if self._error is None:
                self._error = error
            self._condition.notify_all()

    def batches(self) -> Generator[SourceBatch, None, None]:
        try:
            while (batch := self._next_batch()) is not None:
                handed = monotonic()
                yield batch
                # At most ten seconds: it can also have waited for delivery.
                self._busy = min(monotonic() - handed, 10.0)
        finally:
            self.close()

    def _next_batch(self) -> SourceBatch | None:
        """What came since the one before, which can be nothing; None at the end."""
        with self._condition:
            self._condition.wait_for(
                lambda: bool(self._frames) or self._ended, timeout=0.5
            )
            self._gather()
            if self._error is not None:
                raise self._error
            if self._closed:
                return None
            snapshot = {
                camera: tuple(frames) for camera, frames in self._frames.items()
            }
            self._frames.clear()
            originals, self._originals = self._originals, {}
        advance_to = max(
            (frames[-1].date for frames in snapshot.values()), default=datetime.now()
        )
        return SourceBatch(snapshot, advance_to, originals=originals)

    @property
    def _ended(self) -> bool:
        return self._closed or self._error is not None

    def _awaited(self) -> list[str]:
        """Cameras whose sample for the moment the delivered ones were taken
        at is still to come. A camera that also missed the moment before is
        left out, so one that is offline does not hold the others up."""
        latest = max(self._next_sample[camera] for camera in self._frames)
        return [
            camera
            for camera in self.cameras
            if camera not in self._frames
            and latest - 2 * self.interval < self._next_sample[camera] < latest
        ]

    def _gather(self) -> None:
        """With the lock held and a sample delivered, wait briefly for the
        detector's other cameras due at the same moment."""
        # Waiting for a sample can also end on its timeout with none delivered.
        if self.interval <= 0 or len(self.cameras) < 2 or not self._frames:
            return
        self._condition.wait_for(
            lambda: self._ended or not self._awaited(),
            timeout=min(GATHER_SECONDS, self.interval / 2),
        )

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._frames.clear()
            self._between.clear()
            self._originals.clear()
            self._condition.notify_all()


class StreamPool:
    """Own one capture per camera. Register subscriptions before opening the pool."""

    def __init__(
        self, report_status: ReportStatus = ignore_status, viewer: Viewer | None = None
    ):
        self.report_status = report_status
        self.viewer = viewer
        self._addresses: dict[str, str] = {}
        self._subscribers: dict[str, list[StreamSource]] = {}
        self._stop = Event()
        self._threads: list[Thread] = []

    def subscribe(
        self,
        cameras: Mapping[str, str],
        width: int,
        retention: int,
        interval: float,
        whole: Collection[str] = (),
    ) -> StreamSource:
        """`cameras` says the address of each, by its ID."""
        self._addresses.update(cameras)
        subscription = StreamSource(cameras, width, retention, interval, whole)
        for camera in cameras:
            self._subscribers.setdefault(camera, []).append(subscription)
        return subscription

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(self._subscribers)

    @contextmanager
    def open(self) -> Generator[None]:
        try:
            for index, camera in enumerate(self._subscribers):
                thread = Thread(
                    target=self._supervise_capture,
                    args=(index, camera),
                    name=f"capture-{index}",
                    daemon=True,
                )
                thread.start()
                self._threads.append(thread)
            yield
        finally:
            self.close()

    def _supervise_capture(self, index: int, camera: str) -> None:
        try:
            self._capture(index, camera)
        except Exception as error:
            logger.exception("Stream %d capture worker failed", index + 1)
            for subscriber in self._subscribers[camera]:
                subscriber.fail(error)

    def _capture(self, index: int, camera: str) -> None:
        source = self._addresses[camera]
        subscribers = self._subscribers[camera]
        if any(camera in subscriber.whole for subscriber in subscribers):
            fisheye_width = FISHEYE_WIDTH_MAX
        else:
            needed = max(even_width(subscriber.width) for subscriber in subscribers)
            if self.viewer is not None:
                needed = max(needed, 960)
            fisheye_width = min(FISHEYE_WIDTH_MAX, needed)
        from_above = FromAbove(camera, width_max=fisheye_width)
        attempt = 0
        while not self._stop.is_set():
            capture = None
            started = monotonic()
            attempt += 1
            try:
                logger.info(
                    "Stream %d [%s]: opening %s for %d detector(s); attempt=%d; open/read timeout=%s",
                    index + 1,
                    camera,
                    resource_label(source),
                    len(self._subscribers[camera]),
                    attempt,
                    "backend default"
                    if source.isdecimal()
                    else f"{_CAPTURE_TIMEOUT_MS}ms",
                )
                capture = (
                    cv2.VideoCapture(int(source))
                    if source.isdecimal()
                    else cv2.VideoCapture(
                        source,
                        cv2.CAP_FFMPEG,
                        [
                            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                            _CAPTURE_TIMEOUT_MS,
                            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                            _CAPTURE_TIMEOUT_MS,
                            # Frame-threaded decoding buffers frames before returning
                            # them. Live cameras need low latency over batch throughput.
                            cv2.CAP_PROP_N_THREADS,
                            1,
                        ],
                    )
                )
                if not capture.isOpened():
                    self.report_status(StatusEvent("offline", camera, "unreachable"))
                    logger.warning(
                        "Stream %d [%s] could not be opened after %.2fs; reconnecting",
                        index + 1,
                        camera,
                        monotonic() - started,
                    )
                else:
                    self._read(index, camera, capture, from_above, started)
            except cv2.error as error:
                self.report_status(StatusEvent("offline", camera, "disconnected"))
                logger.warning(
                    "Stream %d [%s] capture failed: OpenCV code=%s, function=%s, reason=%s; reconnecting",
                    index + 1,
                    camera,
                    error.code,
                    error.func,
                    error.err,
                )
            finally:
                if capture is not None:
                    capture.release()
            self._stop.wait(1)
        logger.info("Stream %d [%s] stopped", index + 1, camera)

    def _read(
        self,
        index: int,
        camera: str,
        capture: cv2.VideoCapture,
        from_above: FromAbove,
        started: float,
    ) -> None:
        """Decode every frame, but convert only the frames a subscription keeps.

        grab() decodes, which later frames of the stream depend on. retrieve()
        converts the decoded picture to BGR, which at camera resolutions costs
        more than decoding; it is skipped when no subscription would keep it.
        """
        subscribers = self._subscribers[camera]
        viewer = self.viewer
        first_frame = True
        size = None
        measured_at = monotonic()
        reads = converted = 0
        read_seconds = publish_seconds = 0.0
        while not self._stop.is_set():
            read_started = monotonic()
            available = capture.grab()
            sampled_at = monotonic()
            image = None
            if available and (
                first_frame
                or any(
                    subscriber.wants(camera, sampled_at) for subscriber in subscribers
                )
                or (viewer is not None and viewer.wants(camera, sampled_at))
            ):
                available, image = capture.retrieve()
            if not available:
                self.report_status(StatusEvent("offline", camera, "disconnected"))
                logger.warning(
                    "Stream %d [%s] disconnected after %.2fs; reconnecting",
                    index + 1,
                    camera,
                    monotonic() - started,
                )
                return
            reads += 1
            read_seconds += sampled_at - read_started
            self.report_status(StatusEvent("frame", camera, detail=size))
            if image is None:
                continue
            if first_frame:
                logger.info(
                    "Stream %d [%s] connected in %.2fs: receiving %dx%d frames; dtype=%s",
                    index + 1,
                    camera,
                    monotonic() - started,
                    image.shape[1],
                    image.shape[0],
                    image.dtype,
                )
                first_frame = False
                size = f"{image.shape[1]} × {image.shape[0]}"
            frame = CapturedFrame(from_above(Frame(datetime.now(), image)))
            for subscriber in subscribers:
                subscriber.publish(camera, frame, sampled_at)
            if viewer is not None:
                viewer.show(camera, frame, sampled_at)
            published_at = monotonic()
            converted += 1
            publish_seconds += published_at - sampled_at
            if published_at - measured_at >= 30:
                logger.info(
                    "Stream %d [%s]: %.1f decoded frames/s, %.1f converted; "
                    "decode (including camera wait)=%.1fms/frame; "
                    "convert/resize/publish=%.1fms/converted frame",
                    index + 1,
                    camera,
                    reads / (published_at - measured_at),
                    converted / (published_at - measured_at),
                    read_seconds * 1000 / reads,
                    publish_seconds * 1000 / converted,
                )
                measured_at = published_at
                reads = converted = 0
                read_seconds = publish_seconds = 0.0

    def close(self) -> None:
        self._stop.set()
        for subscribers in self._subscribers.values():
            for subscriber in subscribers:
                subscriber.close()
        deadline = monotonic() + _CAPTURE_TIMEOUT_MS / 1000 + 2
        for index, thread in enumerate(self._threads):
            thread.join(timeout=max(0, deadline - monotonic()))
            if thread.is_alive():
                raise SourceError(
                    f"Stream {index + 1} did not stop within the capture timeout"
                )
