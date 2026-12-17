from __future__ import annotations

import logging
import pathlib
from collections.abc import Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.data.loaders import LoadStreams, SourceTypes
from ultralytics.engine.results import Boxes, Results

from aidetector.adapters.inference.export_settings import MAX_DETECTIONS
from aidetector.adapters.inference.fast_tracker import FastByteTracker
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


def _to_numpy(arr: Any) -> NDArray[Any]:
    if hasattr(arr, "cpu"):
        return cast(NDArray[Any], arr.cpu().numpy())
    return np.asarray(arr)


def _contours_from_u8_masks(
    small: NDArray[np.uint8],
    orig_shape: tuple[int, int],
    scale_x: float,
    scale_y: float,
) -> list[tuple[tuple[int, int], ...]]:
    """Pure-CPU contour + polygon extraction from already-transferred uint8 masks."""
    oh, ow = orig_shape
    mh, mw = small.shape[1], small.shape[2]
    gain = min(mh / oh, mw / ow)
    pad_x = (mw - ow * gain) / 2.0
    pad_y = (mh - oh * gain) / 2.0
    inv_x = scale_x / gain
    inv_y = scale_y / gain
    simplify = oh >= 128
    outlines: list[tuple[tuple[int, int], ...]] = []
    for mask in small:
        cnts = cv2.findContours(
            np.ascontiguousarray(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        if not cnts:
            outlines.append(())
            continue
        best = max(cnts, key=len)
        if simplify and len(best) > 8:
            best = cv2.approxPolyDP(best, 1.0, closed=True)
        pts = best.reshape(-1, 2)
        xs = np.rint((pts[:, 0] - pad_x) * inv_x).astype(int)
        ys = np.rint((pts[:, 1] - pad_y) * inv_y).astype(int)
        outlines.append(tuple(zip(xs.tolist(), ys.tolist(), strict=True)))
    return outlines


def _extract_outlines_fast(
    result: Results, scale_x: float, scale_y: float
) -> list[tuple[tuple[int, int], ...]] | None:
    """Extract full-res outlines from `result.masks.data` (stride-2 for >=256px)."""
    masks = result.masks
    if masks is None or len(masks.data) == 0:
        return None
    data = masks.data
    if data.shape[1] >= 256:
        small = data[:, ::2, ::2].byte().cpu().numpy()
    else:
        small = data.byte().cpu().numpy()
    return _contours_from_u8_masks(small, result.orig_shape, scale_x, scale_y)


def map_observations(
    result: Results,
    frames: tuple[Frame, ...],
    classes: dict[int, tuple[str, float]],
    area: Area | None = None,
    outlined: frozenset[str] = frozenset(),
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    track_ids: NDArray[np.int64] | None = None,
    box_arrays: tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]] | None = None,
    precomputed_outlines: list[tuple[tuple[int, int], ...]] | None = None,
) -> tuple[Observation, ...]:
    """Map the boxes that count: of a watched class, and centred in the area if any.

    Tracked boxes of `outlined` classes carry the outline a segmentation model found.
    When Stage 1 ran on a pre-shrunk frame, `scale_x`/`scale_y` map coordinates cleanly
    back to the full original `frames[-1].image` resolution.
    """
    height, width = frames[-1].image.shape[:2]
    boxes: list[BoundingBox] = []
    confidences: dict[str, float] = {}
    raw_boxes = cast(Boxes, result.boxes)
    if len(raw_boxes) > 0:
        if box_arrays is not None:
            xyxy_np, conf_np, cls_np = box_arrays
        else:
            xyxy_np = _to_numpy(raw_boxes.xyxy).astype(np.float32, copy=False)
            conf_np = _to_numpy(raw_boxes.conf).astype(np.float32, copy=False)
            cls_np = _to_numpy(raw_boxes.cls).astype(np.int64, copy=False)
        id_np = (
            track_ids
            if track_ids is not None
            else (
                _to_numpy(raw_boxes.id).astype(np.int64, copy=False)
                if raw_boxes.id is not None
                else None
            )
        )
        # Fast stride-2 contour extraction when `result.masks.data` is a tensor,
        # falling back to `result.masks.xy` for mocks/non-tensor masks.
        fast_outlines = precomputed_outlines
        fallback_outlines = None
        if fast_outlines is None and outlined and result.masks is not None:
            if hasattr(result.masks, "data") and hasattr(result.masks.data, "byte"):
                fast_outlines = _extract_outlines_fast(result, scale_x, scale_y)
            else:
                fallback_outlines = result.masks.xy
        for index in range(len(cls_np)):
            class_id = int(cls_np[index])
            configured = classes.get(class_id)
            if configured is None:
                continue
            name, threshold = configured
            score = float(conf_np[index])
            if score < threshold:
                continue
            rx1, ry1, rx2, ry2 = xyxy_np[index]
            x1 = max(0, min(width - 1, int(round(float(rx1) * scale_x))))
            y1 = max(0, min(height - 1, int(round(float(ry1) * scale_y))))
            x2 = max(0, min(width, int(round(float(rx2) * scale_x))))
            y2 = max(0, min(height, int(round(float(ry2) * scale_y))))
            if area is not None and not inside(
                area, (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
            ):
                continue
            raw_tid = int(id_np[index]) if id_np is not None else -1
            track_id = raw_tid if raw_tid >= 0 else None
            outline: tuple[tuple[int, int], ...] = ()
            if track_id is not None and name in outlined:
                if fast_outlines is not None:
                    outline = fast_outlines[index]
                elif fallback_outlines is not None:
                    pts = fallback_outlines[index]
                    if len(pts):
                        if scale_x != 1.0 or scale_y != 1.0:
                            scaled = np.empty_like(pts)
                            scaled[:, 0] = pts[:, 0] * scale_x
                            scaled[:, 1] = pts[:, 1] * scale_y
                            points = np.rint(scaled).astype(int).tolist()
                        else:
                            points = np.rint(pts).astype(int).tolist()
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
        self.tracking = config.tracking
        self.fast_tracker = bool(config.tracking and config.fast_tracker)
        # Individuals are named per track, so only tracked boxes need outlines.
        self.outlined = outlined if config.tracking else frozenset()
        self.sources = sources
        self.areas = areas or {}
        self.classes = resolve_classes(model.names, config.confidence)
        self._arguments: dict[str, Any] = {
            "conf": min(threshold for _, threshold in self.classes.values()),
            "classes": list(self.classes),
            "imgsz": config.imgsz,
            "rect": options.rectangular,
            "verbose": logger.isEnabledFor(logging.DEBUG),
            **SDK_SETTINGS,
        }
        self._last_frames: dict[str, NDArray[np.uint8]] = {}
        self._last_scales: dict[str, tuple[float, float]] = {}
        self._last_dates: dict[str, datetime] = {}
        self._imgsz = int(config.imgsz)
        self._min_conf = float(self._arguments["conf"])
        self._trackers: dict[str, FastByteTracker] = (
            {
                src: FastByteTracker(
                    high_thresh=max(0.45, self._min_conf),
                    low_thresh=min(0.10, self._min_conf),
                    new_track_thresh=max(0.45, self._min_conf),
                    fuse_score=False,
                )
                for src in sources
            }
            if self.fast_tracker
            else {}
        )
        self._resize_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=4, thread_name_prefix="stage1-resize")
            if self.fast_tracker and len(sources) >= 3
            else None
        )
        # One line per batch would push everything else out of the log within a
        # day, so routine timing is summarised.
        self._summarised_at = perf_counter()
        self._batches = 0
        self._frames = 0
        self._busy_ms = 0.0
        self._slowest_ms = 0.0

    def close(self) -> None:
        self._last_frames.clear()
        if self._resize_pool is not None:
            self._resize_pool.shutdown(wait=False)
            self._resize_pool = None

    def _shrink_for_stage1(
        self, image: NDArray[np.uint8]
    ) -> tuple[NDArray[np.uint8], float, float]:
        h, w = image.shape[:2]
        max_side = max(h, w)
        if max_side <= self._imgsz:
            return image, 1.0, 1.0
        scale = self._imgsz / max_side
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return np.asarray(small, dtype=np.uint8), w / nw, h / nh

    def _precompute_outlines(
        self,
        results: list[Results],
        scales: list[tuple[float, float]],
    ) -> list[list[tuple[tuple[int, int], ...]] | None]:
        precomputed_all: list[list[tuple[tuple[int, int], ...]] | None] = [
            None
        ] * len(results)
        if not (self.outlined and len(results) >= 3 and self._resize_pool is not None):
            return precomputed_all
        contour_jobs: list[
            tuple[int, NDArray[np.uint8], tuple[int, int], float, float]
        ] = []
        for idx, (result, (sx, sy)) in enumerate(zip(results, scales, strict=True)):
            masks = result.masks
            if (
                masks is not None
                and len(cast(Boxes, result.boxes)) > 0
                and hasattr(masks, "data")
                and hasattr(masks.data, "byte")
                and len(masks.data) > 0
            ):
                data = masks.data
                small_u8 = (
                    data[:, ::2, ::2].byte().cpu().numpy()
                    if data.shape[1] >= 256
                    else data.byte().cpu().numpy()
                )
                contour_jobs.append((idx, small_u8, result.orig_shape, sx, sy))
        if contour_jobs:
            extracted = list(
                self._resize_pool.map(
                    lambda job: _contours_from_u8_masks(job[1], job[2], job[3], job[4]),
                    contour_jobs,
                )
            )
            for (idx, *_), outlines in zip(contour_jobs, extracted, strict=True):
                precomputed_all[idx] = outlines
        return precomputed_all

    def _detect_fast(
        self, frames: Frames
    ) -> tuple[
        dict[str, tuple[Observation, ...]],
        list[NDArray[np.uint8]],
        list[Results],
        float,
    ]:
        sources = tuple(frames)
        raw_images = [frames[source][-1].image for source in sources]
        if self._resize_pool is not None and len(raw_images) >= 3:
            shrunk = list(self._resize_pool.map(self._shrink_for_stage1, raw_images))
        else:
            shrunk = [self._shrink_for_stage1(im) for im in raw_images]
        images = [item[0] for item in shrunk]
        scales = [(item[1], item[2]) for item in shrunk]
        # Direct batched `predict()` runs ONLY the active sources (no dummy-frame
        # padding for slower/reconnecting cameras) and skips Ultralytics' slow
        # Python `STrack` loop (~250 ms/batch -> ~2 ms/batch via FastByteTracker).
        results = cast(
            list[Results],
            list(
                self.model.predict(
                    source=images, batch=len(images), **self._arguments
                )
            ),
        )
        predicted = perf_counter()
        precomputed_all = self._precompute_outlines(results, scales)
        mapped: dict[str, tuple[Observation, ...]] = {}
        for source, result, (sx, sy), pre_outlines in zip(
            sources, results, scales, precomputed_all, strict=True
        ):
            raw_boxes = cast(Boxes, result.boxes)
            box_arrays = None
            if len(raw_boxes) > 0:
                box_arrays = (
                    _to_numpy(raw_boxes.xyxy).astype(np.float32, copy=False),
                    _to_numpy(raw_boxes.conf).astype(np.float32, copy=False),
                    _to_numpy(raw_boxes.cls).astype(np.int64, copy=False),
                )
            trk = self._trackers.get(source)
            if trk is None:
                trk = self._trackers[source] = FastByteTracker(
                    high_thresh=max(0.45, self._min_conf),
                    low_thresh=min(0.10, self._min_conf),
                    new_track_thresh=max(0.45, self._min_conf),
                    fuse_score=False,
                )
            date = frames[source][-1].date
            prev_date = self._last_dates.get(source)
            self._last_dates[source] = date
            dt = (
                max(0.0, (date - prev_date).total_seconds())
                if prev_date is not None
                else 0.2
            )
            if box_arrays is not None:
                tids = trk.update(box_arrays[0], box_arrays[1], box_arrays[2], dt=dt)
            else:
                trk.update(
                    np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                    dt=dt,
                )
                tids = np.empty((0,), dtype=np.int64)
            mapped[source] = map_observations(
                result,
                frames[source],
                self.classes,
                self.areas.get(source),
                self.outlined,
                scale_x=sx,
                scale_y=sy,
                track_ids=tids,
                box_arrays=box_arrays,
                precomputed_outlines=pre_outlines,
            )
        return mapped, images, results, predicted

    def _detect_standard(
        self, frames: Frames
    ) -> tuple[
        dict[str, tuple[Observation, ...]],
        list[NDArray[np.uint8]],
        list[Results],
        float,
    ]:
        if self.tracking:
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
                    source=cast(Any, source_batch),
                    persist=True,
                    stream=True,
                    batch=len(sources),
                    tracker=TRACKER,
                    **self._arguments,
                )
            )
        else:
            sources = tuple(frames)
            images = [frames[source][-1].image for source in sources]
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
            )
            for source, result in zip(sources, results, strict=True)
            if source in frames
        }
        return mapped, images, results, predicted

    def detect(self, frames: Frames) -> dict[str, tuple[Observation, ...]]:
        started = perf_counter()
        if self.fast_tracker:
            mapped, images, results, predicted = self._detect_fast(frames)
        else:
            mapped, images, results, predicted = self._detect_standard(frames)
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
    loaded: YOLO | None = None
    detector: YoloDetector | None = None
    try:
        with _restore_path_classes():
            model_path = config.model
            if engines is not None and model_path.endswith(".pt"):
                engine = engines.prepare(config, onnx, len(sources), options)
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
                        config,
                        onnx,
                        len(sources),
                        options,
                        cache_directory,
                        report_status,
                    )
                )
                model_path = str(prepared)
            if loaded is None:
                loaded = _load_model(model_path, config.task, report_status)
            if loaded.predictor is None:
                initialize_predictor(loaded, options, report_status)
        detector = YoloDetector(loaded, config, sources, options, areas, outlined)
        yield detector
    finally:
        if detector is not None:
            detector.close()
        if loaded is not None:
            loaded.predictor = None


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
