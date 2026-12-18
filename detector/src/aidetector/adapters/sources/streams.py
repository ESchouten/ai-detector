import logging
import math
import os
from collections import deque
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import datetime
from threading import Condition, Event, Thread
from time import monotonic

import cv2

from aidetector.adapters.diagnostics import resource_label
from aidetector.adapters.media.images import even_width, shrink_image
from aidetector.application.ports import (
    ReportStatus,
    SourceBatch,
    SourceError,
    StatusEvent,
    camera_id,
    ignore_status,
)
from aidetector.domain.models import Frame

logger = logging.getLogger(__name__)
_CAPTURE_TIMEOUT_MS = 10000
# Longest a detector waits, after the first of its cameras delivers a sample,
# for the others that are due at the same moment, so one inference batch takes
# them together. Never more than half the sampling interval.
GATHER_SECONDS = 0.1


def _hw_decode_params() -> list[int]:
    """Return OpenCV FFmpeg hardware-acceleration params when explicitly opted in.

    Benchmarked on 11x 4MP RTSP streams: software decode with lazy retrieve() uses
    less CPU/RAM/VRAM and avoids GPU readback stalls, while AIDETECTOR_HW_DECODE=1
    remains available for CPU-constrained setups with fewer streams.
    """
    if os.environ.get("AIDETECTOR_HW_DECODE", "0").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return []
    prop = getattr(cv2, "CAP_PROP_HW_ACCELERATION", None)
    accel = getattr(cv2, "VIDEO_ACCELERATION_ANY", None)
    if prop is None or accel is None:
        return []
    return [prop, accel]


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


class StreamSource:
    """One detector's bounded subscription to shared live captures."""

    def __init__(
        self,
        sources: tuple[str, ...],
        width: int,
        retention: int,
        interval: float,
        source_intervals: Mapping[str, float] | None = None,
    ):
        self.sources = sources
        self.width = width
        self.retention = retention
        self.interval = interval
        self._source_intervals: dict[str, float] = {
            source: float(source_intervals[source])
            if source_intervals is not None and source in source_intervals
            else float(interval)
            for source in sources
        }
        self._condition = Condition()
        self._frames: dict[str, deque[Frame]] = {}
        self._between: dict[str, deque[Frame]] = {}
        self._next_keep = dict.fromkeys(sources, 0.0)
        self._next_sample = dict.fromkeys(sources, 0.0)
        self._closed = False
        self._error: Exception | None = None

    def wants(self, source: str, sampled_at: float) -> bool:
        """Whether publish() would keep a frame of this source sampled now."""
        with self._condition:
            return not self._closed and sampled_at >= self._next_keep[source]

    def publish(self, source: str, frame: CapturedFrame, sampled_at: float) -> None:
        src_interval = self._source_intervals[source]
        with self._condition:
            if self._closed or sampled_at < self._next_keep[source]:
                return
            # Frames between samples are kept, evenly spread up to the retention,
            # so an event video stays smooth when an interval is set.
            self._next_keep[source] = next_moment(
                sampled_at, src_interval / self.retention
            )
        # Shrunk outside the lock: the detector's other cameras do not wait for it.
        kept = frame.at_width(self.width)
        with self._condition:
            between = self._between.setdefault(source, deque(maxlen=self.retention))
            between.append(kept)
            if sampled_at < self._next_sample[source]:
                return
            self._next_sample[source] = next_moment(sampled_at, src_interval)
            self._frames.setdefault(source, deque(maxlen=self.retention)).extend(
                between
            )
            between.clear()
            self._condition.notify()

    def fail(self, error: Exception) -> None:
        with self._condition:
            if self._error is None:
                self._error = error
            self._condition.notify_all()

    def batches(self) -> Generator[SourceBatch, None, None]:
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: (
                            bool(self._frames)
                            or self._closed
                            or self._error is not None
                        ),
                        timeout=0.5,
                    )
                    if self._error is not None:
                        raise self._error
                    if self._closed:
                        return
                    self._gather()
                    if self._error is not None:
                        raise self._error
                    if self._closed:
                        return
                    snapshot = {
                        source: tuple(frames) for source, frames in self._frames.items()
                    }
                    self._frames.clear()
                advance_to = max(
                    (frames[-1].date for frames in snapshot.values()),
                    default=datetime.now(),
                )
                yield SourceBatch(snapshot, advance_to)
        finally:
            self.close()

    def _awaited(self) -> list[str]:
        """Cameras whose sample for the moment the delivered ones were taken
        at is still to come. A camera that also missed the moment before is
        left out, so one that is offline does not hold the others up."""
        latest = max(self._next_sample[source] for source in self._frames)
        return [
            source
            for source in self.sources
            if source not in self._frames
            and latest - 2 * self.interval < self._next_sample[source] < latest
        ]

    def _gather(self) -> None:
        """With the lock held and a sample delivered, wait briefly for the
        detector's other cameras due at the same moment."""
        # Waiting for a sample can also end on its timeout with none delivered.
        if self.interval <= 0 or len(self.sources) < 2 or not self._frames:
            return
        self._condition.wait_for(
            lambda: self._closed or self._error is not None or not self._awaited(),
            timeout=min(GATHER_SECONDS, self.interval / 2),
        )

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._frames.clear()
            self._between.clear()
            self._condition.notify_all()


class StreamPool:
    """Own one capture per source. Register subscriptions before opening the pool."""

    def __init__(self, report_status: ReportStatus = ignore_status):
        self.report_status = report_status
        self._subscribers: dict[str, list[StreamSource]] = {}
        self._stop = Event()
        self._threads: list[Thread] = []

    def subscribe(
        self,
        sources: tuple[str, ...],
        width: int,
        retention: int,
        interval: float,
        source_intervals: Mapping[str, float] | None = None,
    ) -> StreamSource:
        subscription = StreamSource(
            sources, width, retention, interval, source_intervals=source_intervals
        )
        for source in sources:
            self._subscribers.setdefault(source, []).append(subscription)
        return subscription

    @contextmanager
    def open(self) -> Generator[None]:
        try:
            for index, source in enumerate(self._subscribers):
                thread = Thread(
                    target=self._supervise_capture,
                    args=(index, source),
                    name=f"capture-{index}",
                    daemon=True,
                )
                thread.start()
                self._threads.append(thread)
            yield
        finally:
            self.close()

    def _supervise_capture(self, index: int, source: str) -> None:
        try:
            self._capture(index, source)
        except Exception as error:
            logger.exception("Stream %d capture worker failed", index + 1)
            for subscriber in self._subscribers[source]:
                subscriber.fail(error)

    def _capture(self, index: int, source: str) -> None:
        identity = camera_id(source)
        attempt = 0
        while not self._stop.is_set():
            capture = None
            started = monotonic()
            attempt += 1
            try:
                logger.info(
                    "Stream %d [%s]: opening %s for %d detector(s); attempt=%d; open/read timeout=%s",
                    index + 1,
                    identity,
                    resource_label(source),
                    len(self._subscribers[source]),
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
                            *_hw_decode_params(),
                        ],
                    )
                )
                if not capture.isOpened():
                    self.report_status(
                        StatusEvent(
                            "offline",
                            source,
                            "Camera could not be reached. Reconnecting…",
                        )
                    )
                    logger.warning(
                        "Stream %d [%s] could not be opened after %.2fs; reconnecting",
                        index + 1,
                        identity,
                        monotonic() - started,
                    )
                else:
                    self._read(index, identity, source, capture, started)
            except cv2.error as error:
                self.report_status(
                    StatusEvent(
                        "offline", source, "Camera could not be read. Reconnecting…"
                    )
                )
                logger.warning(
                    "Stream %d [%s] capture failed: OpenCV code=%s, function=%s, reason=%s; reconnecting",
                    index + 1,
                    identity,
                    error.code,
                    error.func,
                    error.err,
                )
            finally:
                if capture is not None:
                    capture.release()
            self._stop.wait(1)
        logger.info("Stream %d [%s] stopped", index + 1, identity)

    def _read(
        self,
        index: int,
        identity: str,
        source: str,
        capture: cv2.VideoCapture,
        started: float,
    ) -> None:
        """Decode every frame, but convert only the frames a subscription keeps.

        grab() decodes, which later frames of the stream depend on. retrieve()
        converts the decoded picture to BGR, which at camera resolutions costs
        more than decoding; it is skipped when no subscription would keep it.
        """
        subscribers = self._subscribers[source]
        first_frame = True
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
                    subscriber.wants(source, sampled_at) for subscriber in subscribers
                )
            ):
                available, image = capture.retrieve()
            if not available:
                self.report_status(
                    StatusEvent(
                        "offline", source, "Camera connection was lost. Reconnecting…"
                    )
                )
                logger.warning(
                    "Stream %d [%s] disconnected after %.2fs; reconnecting",
                    index + 1,
                    identity,
                    monotonic() - started,
                )
                return
            reads += 1
            read_seconds += sampled_at - read_started
            self.report_status(StatusEvent("frame", source))
            if image is None:
                continue
            if first_frame:
                hw_prop = getattr(cv2, "CAP_PROP_HW_ACCELERATION", None)
                get_prop = getattr(capture, "get", None)
                hw_code = int(get_prop(hw_prop)) if (hw_prop is not None and callable(get_prop)) else 0
                logger.info(
                    "Stream %d [%s] connected in %.2fs: receiving %dx%d frames; dtype=%s; hwaccel=%d",
                    index + 1,
                    identity,
                    monotonic() - started,
                    image.shape[1],
                    image.shape[0],
                    image.dtype,
                    hw_code,
                )
                first_frame = False
            frame = CapturedFrame(Frame(datetime.now(), image))
            for subscriber in subscribers:
                subscriber.publish(source, frame, sampled_at)
            published_at = monotonic()
            converted += 1
            publish_seconds += published_at - sampled_at
            if published_at - measured_at >= 30:
                logger.info(
                    "Stream %d [%s]: %.1f decoded frames/s, %.1f converted; "
                    "decode (including camera wait)=%.1fms/frame; "
                    "convert/resize/publish=%.1fms/converted frame",
                    index + 1,
                    identity,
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
