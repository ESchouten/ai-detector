from __future__ import annotations

import logging
import pathlib
from argparse import Namespace
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import datetime
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.data.loaders import LoadStreams, SourceTypes
from ultralytics.engine.results import Boxes, Results

from aidetector.adapters.inference.export_settings import MAX_DETECTIONS, Checkpoint
from aidetector.adapters.inference.model_assets import (
    MODEL_DOWNLOAD_HELP,
    ultralytics_path,
)
from aidetector.adapters.inference.onnx import InferenceOptions
from aidetector.application.ports import (
    Frames,
    ReportStatus,
    StatusEvent,
    ignore_status,
)
from aidetector.configuration import OnnxConfig, YoloConfig
from aidetector.domain.models import Area, BoundingBox, Frame, Observation, inside

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ultralytics.trackers.byte_tracker import BYTETracker

    from aidetector.adapters.inference.prepared_engines import EnginePreparation


class InMemoryStreamBatch(LoadStreams):
    """Ultralytics loader adapter that gives every tracker a stable source slot
    and the rate its source runs at, in frames a second."""

    def __init__(
        self, paths: list[str], images: list[NDArray[np.uint8]], fps: list[float]
    ):
        self.sources = paths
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
    """Keep the original detection order and masks while tracking some classes."""

    def __init__(self, class_ids: list[int], settings: Namespace):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.class_ids = class_ids
        self.tracker: BYTETracker = BYTETracker(settings)

    def ids(self, boxes: Boxes) -> dict[int, int]:
        data = boxes.numpy()
        indices = np.flatnonzero(np.isin(data.cls, self.class_ids))
        # An empty selection still advances this camera's lost-track lifetime.
        tracks = self.tracker.update(data[indices])
        # ByteTrack returns xyxy, track id, score, class and index in its input.
        return {int(indices[int(row[-1])]): int(row[4]) for row in tracks}


def _class_trackers(
    classes: dict[int, tuple[str, float]],
    labels: frozenset[str],
    sources: tuple[str, ...],
) -> dict[str, ClassTracker]:
    """One ByteTrack per source for the classes a tracking map follows."""
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    ids = {name: index for index, (name, _) in classes.items()}
    if unknown := labels - set(ids):
        raise ValueError(
            f"Unknown YOLO classes: {', '.join(sorted(unknown))}. "
            f"Available classes: {', '.join(sorted(ids))}"
        )
    followed = [ids[label] for label in labels]
    settings = Namespace(**YAML.load(check_yaml("bytetrack.yaml")))
    return {source: ClassTracker(followed, settings) for source in sources}


def map_observations(
    result: Results,
    frames: tuple[Frame, ...],
    classes: dict[int, tuple[str, float]],
    area: Area | None = None,
    outlined: frozenset[str] = frozenset(),
    *,
    tracker: ClassTracker | None = None,
) -> tuple[Observation, ...]:
    """Map the boxes that count: of a watched class, and centred in the area if any.

    Tracked boxes of `outlined` classes carry the outline a segmentation model found.
    """
    height, width = frames[-1].image.shape[:2]
    boxes: list[BoundingBox] = []
    confidences: dict[str, float] = {}
    # Tracing every mask costs time on each frame, so only when asked.
    outlines = result.masks.xy if outlined and result.masks is not None else None
    # Detect and segment results always have boxes; the SDK annotation spans all tasks.
    # Transfer once: reading individual GPU scalars repeatedly synchronizes MPS/CUDA.
    detections = cast(Boxes, result.boxes).cpu()
    ids = tracker.ids(detections) if tracker else {}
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
        track_id = int(box.id.item()) if box.id is not None else ids.get(index)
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

# Named, so an Ultralytics upgrade cannot change it unnoticed: individuals are
# recognised per track. Ultralytics Tracker tells neighbours apart by what the
# detection model itself sees of them, and reckons in seconds, so the batch
# tells it the rate of each source.
TRACKER = "ultralytics-tracker.yaml"

# The rate of a source whose frame is given again: next to no time has passed.
# The SDK takes rates below 1000 frames a second.
REPEATED = 999.0

# Named for the same reason: what the confidence thresholds were chosen with and
# what the speed was measured at. Newer SDKs suppress more of two overlapping
# boxes, allow more boxes and return outlines at the picture's size instead of the
# model's, which takes more time on every frame.
SDK_SETTINGS = {"iou": 0.7, "max_det": MAX_DETECTIONS, "retina_masks": False}


class YoloDetector:
    def __init__(
        self,
        model: YOLO,
        config: YoloConfig,
        sources: tuple[str, ...],
        options: InferenceOptions,
        areas: Mapping[str, Area] | None = None,
        outlined: frozenset[str] = frozenset(),
    ):
        self.model = model
        self.tracking = bool(config.tracking)
        # Individuals are named per track, so only tracked boxes need outlines.
        self.outlined = outlined if config.tracking else frozenset()
        self.sources = sources
        self.areas = areas or {}
        self.classes = resolve_classes(model.names, config.confidence)
        self.class_trackers = (
            _class_trackers(self.classes, config.followed, sources)
            if config.followed
            else {}
        )
        self._arguments: dict[str, Any] = {
            "conf": min(threshold for _, threshold in self.classes.values()),
            "classes": list(self.classes),
            "imgsz": config.imgsz,
            "rect": options.rectangular,
            "verbose": logger.isEnabledFor(logging.DEBUG),
            **SDK_SETTINGS,
        }
        self._last_frames: dict[str, NDArray[np.uint8]] = {}
        self._last_dates: dict[str, datetime] = {}
        # One line per batch would push everything else out of the log within a
        # day, so routine timing is summarised.
        self._summarised_at = perf_counter()
        self._batches = 0
        self._frames = 0
        self._busy_ms = 0.0
        self._slowest_ms = 0.0

    def detect(self, frames: Frames) -> dict[str, tuple[Observation, ...]]:
        started = perf_counter()
        if self.tracking and not self.class_trackers:
            sources = self.sources
            placeholder = np.zeros_like(next(iter(frames.values()))[-1].image)
            rates = [REPEATED] * len(sources)
            for source, batch in frames.items():
                self._last_frames[source] = batch[-1].image
                date = batch[-1].date
                previous = self._last_dates.get(source, date)
                self._last_dates[source] = date
                if date > previous:
                    rates[sources.index(source)] = min(
                        1 / (date - previous).total_seconds(), REPEATED
                    )
            images = [self._last_frames.get(source, placeholder) for source in sources]
            source_batch = InMemoryStreamBatch(
                [f"source-{index}" for index in range(len(sources))], images, rates
            )
            results = list(
                self.model.track(
                    # The SDK annotation omits LoadStreams instances, which its
                    # loader dispatch accepts. Keep the mismatch at this boundary.
                    source=cast(Any, source_batch),
                    persist=True,
                    stream=True,
                    batch=len(sources),
                    **self._arguments,
                )
            )
        else:
            sources = tuple(frames)
            images = [frames[source][-1].image for source in sources]
            # Only a request for embeddings returns tensors instead of results.
            results = cast(
                list[Results],
                list(
                    self.model.predict(
                        source=images, batch=len(images), **self._arguments
                    )
                ),
            )
        predicted = perf_counter()
        mapped = {
            source: map_observations(
                result,
                frames[source],
                self.classes,
                self.areas.get(source),
                self.outlined,
                tracker=self.class_trackers.get(source),
            )
            for source, result in zip(sources, results, strict=True)
            if source in frames
        }
        mapping_ms = (perf_counter() - predicted) * 1000
        elapsed_ms = (perf_counter() - started) * 1000
        logger.debug(
            "%s time: %.1fms for %d frame(s), %.1fms/frame (%d active source(s)); "
            "SDK ms/frame=%s; result mapping=%.1fms; input shapes=%s",
            "Track" if self.tracking else "Predict",
            elapsed_ms,
            len(images),
            elapsed_ms / len(images),
            len(mapped),
            {
                stage: round(duration, 1)
                for stage, duration in results[0].speed.items()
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
                "average, slowest batch %.1fms",
                "Tracking" if self.tracking else "Inference",
                self._frames,
                self._batches,
                perf_counter() - self._summarised_at,
                self._busy_ms / self._frames,
                self._slowest_ms,
            )
            self._summarised_at = perf_counter()
            self._batches = self._frames = 0
            self._busy_ms = self._slowest_ms = 0.0
        return mapped


def resolve_classes(
    names: dict[int, str], confidence: float | dict[str, float]
) -> dict[int, tuple[str, float]]:
    if not isinstance(confidence, dict):
        return {index: (name, confidence) for index, name in names.items()}
    identifiers = {name: index for index, name in names.items()}
    unknown = set(confidence) - set(identifiers)
    if unknown:
        raise ValueError(
            f"Unknown YOLO classes: {', '.join(sorted(unknown))}. "
            f"Available classes: {', '.join(sorted(identifiers))}"
        )
    return {
        identifiers[name]: (name, threshold) for name, threshold in confidence.items()
    }


@contextmanager
def _restore_path_classes() -> Generator[None]:
    # Ultralytics converts cross-platform checkpoint paths but leaves pathlib
    # mutated afterwards. Restore both platform classes after model preparation.
    windows, posix = pathlib.WindowsPath, pathlib.PosixPath
    try:
        yield
    finally:
        pathlib.WindowsPath, pathlib.PosixPath = windows, posix


@contextmanager
def open_model(
    config: Checkpoint,
    onnx: OnnxConfig,
    batch: int,
    build_type: str,
    options: InferenceOptions,
    cache_directory: pathlib.Path,
    report_status: ReportStatus = ignore_status,
    engines: EnginePreparation | None = None,
) -> Generator[YOLO]:
    """Prepare a model for this installation's accelerator and own its backend
    until shutdown: a checkpoint is converted for it first, unless PyTorch
    runs it on an NVIDIA graphics card, where `engines` may hold a TensorRT
    engine of it."""
    loaded: YOLO | None = None
    try:
        with _restore_path_classes():
            model_path = config.model
            if engines is not None and model_path.endswith(".pt"):
                engine = engines.prepare(config, onnx, batch, options)
                if engine is not None:
                    loaded = _load_prepared_engine(
                        engine, config.task, options, report_status
                    )
            if build_type != "cuda" and model_path.endswith(".pt"):
                from aidetector.adapters.inference.prepared_models import (
                    prepare_core_ml,
                    prepare_onnx,
                )

                prepared = (
                    prepare_core_ml(config, cache_directory, report_status)
                    if options.core_ml
                    else prepare_onnx(
                        config, onnx, batch, options, cache_directory, report_status
                    )
                )
                model_path = str(prepared)
            if loaded is None:
                loaded = _load_model(model_path, config.task, report_status)
            if loaded.predictor is None:
                initialize_predictor(loaded, options, report_status)
        yield loaded
    finally:
        if loaded is not None:
            loaded.predictor = None


@contextmanager
def open_detector(
    config: YoloConfig,
    onnx: OnnxConfig,
    sources: tuple[str, ...],
    build_type: str,
    options: InferenceOptions,
    cache_directory: pathlib.Path,
    report_status: ReportStatus = ignore_status,
    engines: EnginePreparation | None = None,
    areas: Mapping[str, Area] | None = None,
    outlined: frozenset[str] = frozenset(),
) -> Generator[YoloDetector]:
    """Prepare inference and own its model and tracking frames until shutdown.

    Tracked boxes of `outlined` classes carry their outline when the model
    segments.
    """
    with open_model(
        config,
        onnx,
        len(sources),
        build_type,
        options,
        cache_directory,
        report_status,
        engines,
    ) as loaded:
        detector = YoloDetector(loaded, config, sources, options, areas, outlined)
        try:
            yield detector
        finally:
            detector._last_frames.clear()


def _load_prepared_engine(
    path: pathlib.Path,
    task: str,
    options: InferenceOptions,
    report_status: ReportStatus,
) -> YOLO | None:
    from aidetector.adapters.inference.prepared_engines import reject_engine

    model = _load_model(str(path), task, report_status)
    try:
        initialize_predictor(model, options, report_status)
        return model
    except (RuntimeError, ImportError, OSError) as error:
        model.predictor = None
        logger.warning(
            "Prepared TensorRT engine could not be loaded; using PyTorch/CUDA: %s",
            error,
        )
        try:
            reject_engine(path, str(error))
        except OSError:
            logger.exception("Could not record the rejected TensorRT engine")
        return None


def _load_model(path: str, task: str, report_status: ReportStatus) -> YOLO:
    logger.info("Loading detection model: %s (task: %s)", pathlib.Path(path).name, task)
    report_status(
        StatusEvent(
            "preparing", message="Loading the detection model on this computer…"
        )
    )
    try:
        return YOLO(ultralytics_path(path), task=task)
    except ConnectionError:
        report_status(StatusEvent("preparation_failed", message=MODEL_DOWNLOAD_HELP))
        raise


def initialize_predictor(
    model: YOLO, options: InferenceOptions, report_status: ReportStatus
) -> None:
    """Initialize the SDK backend once."""
    # Ultralytics' .names property otherwise creates a temporary second backend.
    # Keep SDK-specific predictor setup here; open_detector owns its cleanup.
    # Every prediction repeats the model's overrides, and one that names another
    # precision or device makes the SDK build a second backend. The SDK annotates
    # them as strings and keeps numbers there itself.
    overrides = cast(dict[str, Any], model.overrides)
    overrides["quantize"] = 16 if options.half else None
    # The head without suppression, where a model has one: what its confidence
    # thresholds were chosen with. The SDK does not pick it by itself.
    overrides["nms"] = False
    # The tracker's settings are among what the backend is built with, so they
    # are named here and not with each prediction.
    overrides["tracker"] = TRACKER
    model.predictor = model._smart_load("predictor")(
        overrides=overrides, _callbacks=model.callbacks
    )
    model.predictor.setup_model(
        model=model.model, verbose=logger.isEnabledFor(logging.DEBUG)
    )
    backend = model.predictor.model
    if backend.format == "onnx":
        logger.info(
            "ONNX model providers: %s; image tensor processing: %s; I/O binding: %s",
            backend.session.get_providers(),
            backend.device,
            backend.use_io_binding,
        )
    logger.info(
        "Inference backend ready: %s; image tensor device=%s; precision=%s",
        backend.format,
        backend.device,
        "FP16" if backend.fp16 else "FP32",
    )

    if backend.format == "onnx":
        engine = ", ".join(backend.session.get_providers())
    elif backend.format == "coreml":
        # The SDK runs it on the processor and the Neural Engine; its tensors
        # stay on the processor.
        engine = "Core ML"
    else:
        engine = f"{backend.format.upper()} on {backend.device}"
    report_status(StatusEvent("backend", message=engine))
