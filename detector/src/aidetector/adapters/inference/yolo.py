"""Detect and track objects with an Ultralytics model."""

import logging
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from datetime import datetime
from itertools import chain
from time import perf_counter
from types import SimpleNamespace
from typing import Any, cast

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.loaders import LoadStreams, SourceTypes
from ultralytics.engine.results import Boxes, Results
from ultralytics.trackers.ultralytics_tracker import UltralyticsTracker
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.metrics import box_iou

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


# Pixels a tracked box's outline may stray from the segmentation mask, as in
# crops.OUTLINE_TOLERANCE, so that what uses it has fewer corners to go through.
OUTLINE_TOLERANCE = 1.0


# How much two boxes overlap to be one object that was found as two classes.
SAME_OBJECT = 0.7


class OneClass:
    """Gives the classes of one kind of individual one class, before the tracker sees
    them: a model takes a cow that is close by for a dog now and then, and to the
    tracker another class is another animal. `one` is the class that each other one
    counts as, and `sure` how sure the model must be of that other one."""

    def __init__(self, one: Mapping[int, int], sure: Mapping[int, float]):
        self.one = one
        self.sure = sure

    def __call__(self, predictor: Any) -> None:
        predictor.results = [self.merged(result) for result in predictor.results]

    def merged(self, result: Results) -> Results:
        boxes = cast(Boxes, result.boxes)
        found = [int(label) for label in boxes.cls.tolist()]
        if self.one.keys().isdisjoint(found):
            return result
        classes = [self.one.get(label, label) for label in found]
        confidences = boxes.conf.tolist()
        places = cast(Any, boxes.xyxy)
        overlaps = box_iou(places, places).tolist()
        kept: list[int] = []
        # The surest first: of an object found as two of the classes, that one stays.
        for index in sorted(range(len(found)), key=lambda i: -confidences[i]):
            twice = any(
                classes[other] == classes[index]
                and found[other] != found[index]
                and overlaps[index][other] > SAME_OBJECT
                for other in kept
            )
            if not twice and confidences[index] >= self.sure.get(found[index], 0):
                kept.append(index)
        kept.sort()
        merged = result[kept]
        data = cast(Any, merged.boxes).data.clone()
        data[:, -1] = data.new_tensor([classes[index] for index in kept])
        merged.update(boxes=data)
        # What the tracker tells neighbours apart by, which the SDK leaves out here.
        if (looks := vars(result).get("feats")) is not None:
            vars(merged)["feats"] = looks[kept]
        return merged


def _simplify_outline(segment: np.ndarray) -> tuple[tuple[int, int], ...]:
    if len(segment) == 0:
        return ()
    points = np.rint(segment).astype(np.int32)
    if len(points) > 4:
        points = cv2.approxPolyDP(points, OUTLINE_TOLERANCE, closed=True).reshape(-1, 2)
    return tuple((int(x), int(y)) for x, y in points.tolist())


def _extract_outlines(
    masks: Any, indices: list[int]
) -> dict[int, tuple[tuple[int, int], ...]]:
    # Index only qualifying outlined boxes so filtered detections skip GPU->CPU
    # transfer and contour extraction.
    segments = masks[indices].xy
    return {
        index: _simplify_outline(segment)
        for index, segment in zip(indices, segments, strict=True)
    }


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
    confidences: dict[str, float] = {}
    # Detect and segment results always have boxes; the SDK annotation spans all tasks.
    # Transfer once and unpack to Python lists to avoid per-box Boxes wrapper slicing.
    detections = cast(Boxes, result.boxes).cpu()
    xyxy = detections.xyxy.tolist()
    cls_ids = detections.cls.tolist()
    confs = detections.conf.tolist()
    track_ids = detections.id.tolist() if detections.id is not None else None
    has_masks = bool(outlined) and result.masks is not None

    kept: list[tuple[int, int, int, int, int, str, float, int | None, bool]] = []
    outline_indices: list[int] = []
    for index, (coords, raw_cls, raw_conf) in enumerate(
        zip(xyxy, cls_ids, confs, strict=True)
    ):
        configured = classes.get(int(raw_cls))
        if configured is None:
            continue
        name, threshold = configured
        score = float(raw_conf)
        if score < threshold:
            continue
        x1, y1, x2, y2 = (
            int(coords[0]),
            int(coords[1]),
            int(coords[2]),
            int(coords[3]),
        )
        if area is not None and not inside(
            area, (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        ):
            continue
        track_id = (
            int(track_ids[index]) if track_ids is not None else (ids or {}).get(index)
        )
        need_outline = has_masks and track_id is not None and name in outlined
        if need_outline:
            outline_indices.append(index)
        kept.append((index, x1, y1, x2, y2, name, score, track_id, need_outline))
        if score > confidences.get(name, -1.0):
            confidences[name] = score

    outlines = (
        _extract_outlines(result.masks, outline_indices) if outline_indices else {}
    )
    detected_boxes = tuple(
        BoundingBox(
            x1,
            y1,
            x2,
            y2,
            name,
            score,
            track_id,
            outlines[index] if need_outline else (),
        )
        for index, x1, y1, x2, y2, name, score, track_id, need_outline in kept
    )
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

# When a model has found what is in the pictures, and the SDK's tracker follows it.
FOUND = "on_predict_postprocess_end"


class YoloDetector:
    def __init__(
        self,
        model: LoadedModel,
        config: YoloConfig,
        cameras: tuple[str, ...],
        areas: Mapping[str, Area] | None = None,
        kinds: Collection[Sequence[str]] = (),
        off: Collection[str] = (),
    ):
        self.model = model
        self.tracking = bool(config.tracking)
        self.areas = areas or {}
        selected = resolve_classes(model.names, config.confidence)
        per_class = (
            config.frames_min,
            config.frames_interval,
            config.time_max,
            config.timeout,
        )
        _check_known(
            config.followed.union(
                *(value for value in per_class if isinstance(value, dict)),
                *(
                    config.individual_cooldown.steps
                    if config.individual_cooldown
                    else ()
                ),
            ),
            [name for name, _ in selected.values()],
        )
        self.classes = {
            index: (name, threshold)
            for index, (name, threshold) in selected.items()
            if name not in off or name in config.followed
        }
        if not self.classes:
            raise ValueError("Every class that it can look for is off")
        self.labels = frozenset(name for name, _ in self.classes.values())
        followed = [
            index
            for index, (name, _) in self.classes.items()
            if name in config.followed
        ]
        # Individuals are named per track, so only tracked boxes need outlines.
        tracked = config.followed or (self.labels if self.tracking else frozenset())
        self.outlined = tracked.intersection(chain.from_iterable(kinds))
        self.one_class = _one_class(self.classes, tracked, kinds)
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
        if self.one_class and self.one_class not in model.callbacks[FOUND]:
            # Before the SDK adds its tracker, which then comes after it.
            model.add_callback(FOUND, self.one_class)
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


def _one_class(
    classes: Mapping[int, tuple[str, float]],
    tracked: Collection[str],
    kinds: Iterable[Sequence[str]],
) -> OneClass | None:
    """Makes the tracked classes of each kind its first, if any has several."""
    known = {name: index for index, (name, _) in classes.items() if name in tracked}
    one: dict[int, int] = {}
    for labels in kinds:
        own = [known[label] for label in labels if label in known]
        one |= dict.fromkeys(own[1:], own[0]) if own else {}
    return OneClass(one, {index: classes[index][1] for index in one}) if one else None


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
    kinds: Collection[Sequence[str]] = (),
    off: Collection[str] = (),
) -> Generator[YoloDetector]:
    """Prepare inference and own its model and tracking state until shutdown.

    `kinds` has the classes of each kind of individual. Tracked boxes of those
    carry their outline when the model segments, and have the first class of
    their kind. A class that is `off` is not looked for, unless it is followed.
    """
    with open_model(config, len(cameras), runtime, report_status) as model:
        yield YoloDetector(model, config, cameras, areas, kinds, off)
