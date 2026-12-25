"""Detect and track objects with an Ultralytics model."""

import logging
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from copy import copy
from datetime import datetime
from time import perf_counter
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
from ultralytics import YOLO
from ultralytics.data.loaders import LoadStreams, SourceTypes
from ultralytics.engine.results import Boxes, Results
from ultralytics.trackers.ultralytics_tracker import UltralyticsTracker
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml

from aidetector.adapters.diagnostics import memory_in_use
from aidetector.adapters.inference.conversion import MAX_DETECTIONS
from aidetector.adapters.inference.loading import TRACKER, LoadedModel, open_model
from aidetector.adapters.inference.runtime import Runtime
from aidetector.application.ports import Frames, ReportStatus, ignore_status
from aidetector.configuration.detectors import YoloConfig
from aidetector.domain.models import (
    Area,
    BoundingBox,
    Frame,
    Observation,
    Pixels,
    inside,
)

logger = logging.getLogger(__name__)


class InMemoryStreamBatch(LoadStreams):
    """Ultralytics loader adapter that gives every tracker its camera and the
    rate that runs at, in frames a second."""

    def __init__(self, cameras: list[str], images: list[Pixels], fps: list[float]):
        self.sources = cameras
        self.images = images
        self.fps = fps
        self.bs = len(images)
        self.mode = "stream"
        self.source_type = SourceTypes(stream=True)
        self.count = 0

    def __iter__(self):
        self.count = 0
        return self

    def __next__(self):
        if self.count:
            raise StopIteration
        self.count += 1
        return self.sources, self.images, [""] * self.bs

    def __len__(self) -> int:
        return self.bs

    def close(self) -> None:
        # The batch borrows arrays; it owns no video captures or threads.
        pass


class ClassTracker:
    """Follows some classes on one camera. The SDK's own way to track keeps only what
    it follows, so here the detections stay as they are and get their track IDs."""

    def __init__(self, class_ids: list[int]):
        self.class_ids = class_ids
        self.tracker = UltralyticsTracker(
            SimpleNamespace(**YAML.load(check_yaml(TRACKER)))
        )

    def ids(self, boxes: Boxes, seconds: float) -> dict[int, int]:
        """Track IDs by position in `boxes`, found `seconds` after those before."""
        tracks = self.tracker.update(boxes, dt=seconds, classes=self.class_ids)
        # It returns xyxy, track ID, score, class and position.
        return {int(row[-1]): int(row[4]) for row in tracks}


def map_observations(
    result: Results,
    frames: tuple[Frame, ...],
    classes: dict[int, tuple[str, float]],
    area: Area | None = None,
    outlined: frozenset[str] = frozenset(),
    ids: Mapping[int, int] | None = None,
) -> tuple[Observation, ...]:
    """Map the boxes that count: of a watched class, and centred in the area if any.

    Tracked boxes of `outlined` classes carry the outline a segmentation model found.
    `ids` are the track IDs by position, when the result has none itself.
    """
    height, width = frames[-1].image.shape[:2]
    boxes: list[BoundingBox] = []
    confidences: dict[str, float] = {}
    # Tracing every mask costs time on each frame, so only when asked.
    outlines = result.masks.xy if outlined and result.masks is not None else None
    # Detect and segment results always have boxes; the SDK annotation spans all tasks.
    # Transfer once: reading individual GPU scalars repeatedly synchronizes MPS/CUDA.
    detections = cast(Boxes, result.boxes).cpu()
    for index, box in enumerate(detections):
        class_id = int(box.cls.item())
        configured = classes.get(class_id)
        if configured is None:
            continue
        name, threshold = configured
        score = float(box.conf.item())
        if score < threshold:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if area is not None and not inside(
            area, (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        ):
            continue
        track_id = int(box.id.item()) if box.id is not None else (ids or {}).get(index)
        outline: tuple[tuple[int, int], ...] = ()
        if outlines is not None and track_id is not None and name in outlined:
            points = np.rint(outlines[index]).astype(int).tolist()
            outline = tuple((x, y) for x, y in points)
        boxes.append(BoundingBox(x1, y1, x2, y2, name, score, track_id, outline))
        confidences[name] = max(confidences.get(name, 0), score)
    detected_boxes = tuple(boxes)
    context = tuple(
        Observation(frame.date, frame.image, {}, boxes=detected_boxes)
        for frame in frames[:-1]
    )
    latest = frames[-1]
    return (
        *context,
        Observation(latest.date, latest.image, confidences, boxes=detected_boxes),
    )


SUMMARY_SECONDS = 30

# The rate of a camera whose frame is given again: next to no time has passed.
# The SDK takes rates below 1000 frames a second.
REPEATED = 999.0

# Named, so an Ultralytics upgrade cannot change them unnoticed: what the confidence thresholds were chosen with and
# what the speed was measured at. Newer SDKs suppress more of two overlapping
# boxes, allow more boxes and return outlines at the picture's size instead of the
# model's, which takes more time on every frame.
SDK_SETTINGS = {"iou": 0.7, "max_det": MAX_DETECTIONS, "retina_masks": False}


class YoloDetector:
    def __init__(
        self,
        model: LoadedModel,
        config: YoloConfig,
        cameras: tuple[str, ...],
        areas: Mapping[str, Area] | None = None,
        outlined: frozenset[str] = frozenset(),
    ):
        self.model = model
        self.tracking = bool(config.tracking)
        # Individuals are named per track, so only tracked boxes need outlines.
        self.outlined = outlined if config.tracking else frozenset()
        self.cameras = cameras
        self.areas = areas or {}
        self.classes = resolve_classes(model.names, config.confidence)
        self.labels = frozenset(name for name, _ in self.classes.values())
        per_class = (config.frames_min, config.time_max, config.timeout)
        _check_known(
            config.followed.union(
                *(value for value in per_class if isinstance(value, dict))
            ),
            self.labels,
        )
        followed = [
            index
            for index, (name, _) in self.classes.items()
            if name in config.followed
        ]
        self.class_trackers = (
            {camera: ClassTracker(followed) for camera in cameras} if followed else {}
        )
        self._arguments: dict[str, Any] = {
            "conf": min(threshold for _, threshold in self.classes.values()),
            "classes": list(self.classes),
            "imgsz": config.imgsz,
            "rect": True,
            "verbose": logger.isEnabledFor(logging.DEBUG),
            **SDK_SETTINGS,
        }
        self._trackers: dict[tuple[int, str], Any] = {}
        self._last_dates: dict[str, datetime] = {}
        # One line per batch would push everything else out of the log within a
        # day, so routine timing is summarised.
        self._summarised_at = perf_counter()
        self._batches = 0
        self._frames = 0
        self._busy_ms = 0.0
        self._slowest_ms = 0.0

    def _rates(self, frames: Frames) -> dict[str, float]:
        """The frames a second of each camera, by the time since its last one."""
        rates: dict[str, float] = {}
        for camera, (*_, latest) in frames.items():
            previous = self._last_dates.get(camera, latest.date)
            self._last_dates[camera] = latest.date
            rates[camera] = (
                min(1 / (latest.date - previous).total_seconds(), REPEATED)
                if latest.date > previous
                else REPEATED
            )
        return rates

    def _ids(
        self, camera: str, result: Results, rates: Mapping[str, float]
    ) -> dict[int, int]:
        """The track IDs that a result does not have itself, by position."""
        tracker = self.class_trackers.get(camera)
        if not tracker:
            return {}
        return tracker.ids(cast(Boxes, result.boxes).cpu(), 1 / rates[camera])

    def _track(
        self,
        model: YOLO,
        cameras: tuple[str, ...],
        images: list[Pixels],
        rates: list[float],
    ) -> list[Results]:
        batch = InMemoryStreamBatch(list(cameras), images, rates)
        model_id = id(model)
        predictor: Any = getattr(model, "predictor", None)
        initialized = bool(getattr(predictor, "trackers", None))
        if predictor is not None and initialized:
            template = predictor.trackers[0]
            for camera in cameras:
                key = (model_id, camera)
                if key not in self._trackers:
                    self._trackers[key] = type(template)(args=copy(template.args))
            predictor.trackers = [self._trackers[(model_id, s)] for s in cameras]
            predictor.vid_path = [None] * len(cameras)
        results = list(
            model.track(
                # The SDK annotation omits LoadStreams instances, which its
                # loader dispatch accepts. Keep the mismatch at this boundary.
                source=cast(Any, batch),
                persist=True,
                stream=True,
                batch=len(cameras),
                **self._arguments,
            )
        )
        predictor = getattr(model, "predictor", None)
        if predictor is not None and not initialized:
            trackers = getattr(predictor, "trackers", None) or ()
            if len(trackers) == len(cameras):
                for camera, tracker in zip(cameras, trackers, strict=True):
                    self._trackers[(model_id, camera)] = tracker
        return results

    def _infer(
        self,
        model: YOLO,
        frames: Frames,
        cameras: tuple[str, ...],
        rates: Mapping[str, float],
    ) -> list[Results]:
        images = [frames[camera][-1].image for camera in cameras]
        if self.tracking and not self.class_trackers:
            return self._track(
                model, cameras, images, [rates[camera] for camera in cameras]
            )
        # Only a request for embeddings returns tensors instead of results.
        return cast(
            list[Results],
            list(model.predict(source=images, batch=len(images), **self._arguments)),
        )

    def detect(self, frames: Frames) -> dict[str, tuple[Observation, ...]]:
        started = perf_counter()
        cameras = tuple(frames)
        images = [frames[camera][-1].image for camera in cameras]
        rates = self._rates(frames)
        by_camera: dict[str, Results] = {}
        for model, indices in self.model.by_shape(images):
            group = tuple(cameras[index] for index in indices)
            found = self._infer(model, frames, group, rates)
            by_camera.update(zip(group, found, strict=True))
        predicted = perf_counter()
        mapped = {
            camera: map_observations(
                by_camera[camera],
                frames[camera],
                self.classes,
                self.areas.get(camera),
                self.outlined,
                self._ids(camera, by_camera[camera], rates),
            )
            for camera in cameras
        }
        mapping_ms = (perf_counter() - predicted) * 1000
        elapsed_ms = (perf_counter() - started) * 1000
        logger.debug(
            "%s time: %.1fms for %d frame(s), %.1fms/frame (%d active camera(s)); "
            "SDK ms/frame=%s; result mapping=%.1fms; input shapes=%s",
            "Track" if self.tracking else "Predict",
            elapsed_ms,
            len(images),
            elapsed_ms / len(images),
            len(mapped),
            {
                stage: round(duration, 1)
                for stage, duration in by_camera[cameras[0]].speed.items()
                if duration is not None
            },
            mapping_ms,
            sorted({image.shape[:2] for image in images}),
        )
        self._batches += 1
        self._frames += len(images)
        self._busy_ms += elapsed_ms
        self._slowest_ms = max(self._slowest_ms, elapsed_ms)
        if perf_counter() - self._summarised_at >= SUMMARY_SECONDS:
            logger.info(
                "%s: %d frame(s) in %d batch(es) over %.0fs; %.1fms/frame on "
                "average, slowest batch %.1fms; %s",
                "Tracking" if self.tracking else "Inference",
                self._frames,
                self._batches,
                perf_counter() - self._summarised_at,
                self._busy_ms / self._frames,
                self._slowest_ms,
                memory_in_use(),
            )
            self._summarised_at = perf_counter()
            self._batches = self._frames = 0
            self._busy_ms = self._slowest_ms = 0.0
        return mapped


def _check_known(named: Iterable[str], available: Iterable[str]) -> None:
    if unknown := set(named).difference(available):
        raise ValueError(
            f"Unknown YOLO classes: {', '.join(sorted(unknown))}. "
            f"Available classes: {', '.join(sorted(available))}"
        )


def resolve_classes(
    names: dict[int, str], confidence: float | dict[str, float]
) -> dict[int, tuple[str, float]]:
    if not isinstance(confidence, dict):
        return {index: (name, confidence) for index, name in names.items()}
    identifiers = {name: index for index, name in names.items()}
    _check_known(confidence, identifiers)
    return {
        identifiers[name]: (name, threshold) for name, threshold in confidence.items()
    }


@contextmanager
def open_detector(
    config: YoloConfig,
    cameras: tuple[str, ...],
    runtime: Runtime,
    report_status: ReportStatus = ignore_status,
    areas: Mapping[str, Area] | None = None,
    outlined: frozenset[str] = frozenset(),
) -> Generator[YoloDetector]:
    """Prepare inference and own its model and tracking state until shutdown.

    Tracked boxes of `outlined` classes carry their outline when the model
    segments.
    """
    with open_model(config, len(cameras), runtime, report_status) as model:
        yield YoloDetector(model, config, cameras, areas, outlined)
