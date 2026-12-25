"""Open an Ultralytics model on what runs models here, whatever it finds."""

import logging
import pathlib
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from ultralytics import YOLO

from aidetector.adapters.diagnostics import memory_in_use
from aidetector.adapters.inference.conversion import (
    Checkpoint,
    Shape,
    checkpoint_names,
    core_ml_shape,
    to_core_ml,
    to_onnx,
)
from aidetector.adapters.inference.model_assets import ultralytics_path
from aidetector.adapters.inference.runtime import Runtime
from aidetector.application.ports import ReportStatus, StatusEvent, ignore_status
from aidetector.domain.models import Pixels

logger = logging.getLogger(__name__)

# Named, so an Ultralytics upgrade cannot change it unnoticed: individuals are
# recognised per track. Ultralytics Tracker tells neighbours apart by what the
# detection model itself sees of them, and reckons in seconds, so the batch
# tells it the rate of each camera.
TRACKER = "ultralytics-tracker.yaml"


class LoadedModel:
    """An opened model. Core ML takes pictures of one shape, so there it opens
    only the shape each camera gives on its first frame via `open_shape`."""

    def __init__(
        self,
        model: YOLO | None = None,
        size: int = 0,
        open_shape: Callable[[Shape], YOLO] | None = None,
        *,
        names: dict[int, str] | None = None,
    ):
        self._size = size
        self._open_shape = open_shape
        if model is not None:
            self.names = model.names
            self._used = False
            self.models: dict[Shape | None, YOLO] = {self._shape((size, size)): model}
        else:
            self.names = {} if names is None else dict(names)
            self._used = True
            self.models = {}

    def _shape(self, picture: Shape) -> Shape | None:
        return None if self._open_shape is None else core_ml_shape(picture, self._size)

    def by_shape(self, pictures: Sequence[Pixels]) -> list[tuple[YOLO, list[int]]]:
        """Which model looks at which of the pictures, by their index."""
        groups: dict[Shape | None, list[int]] = {}
        for index, picture in enumerate(pictures):
            shape = self._shape((picture.shape[0], picture.shape[1]))
            groups.setdefault(shape, []).append(index)
        if not self._used:
            # The one opened at the start is square; most cameras are not.
            for shape in self.models.keys() - groups.keys():
                self.models.pop(shape).predictor = None
            self._used = True
        for shape in groups.keys() - self.models.keys():
            assert self._open_shape is not None and shape is not None
            self.models[shape] = self._open_shape(shape)
        return [(self.models[shape], indices) for shape, indices in groups.items()]

    def close(self) -> None:
        for model in self.models.values():
            predictor = getattr(model, "predictor", None)
            backend = getattr(getattr(predictor, "model", None), "backend", None)
            if (release := getattr(backend, "_aidetector_release", None)) is not None:
                release()
            model.predictor = None


@contextmanager
def open_model(
    checkpoint: Checkpoint,
    batch: int,
    runtime: Runtime,
    report_status: ReportStatus = ignore_status,
    *,
    need_names: bool = True,
) -> Generator[LoadedModel]:
    """Convert a checkpoint for what runs it here, once, and own the opened
    model until shutdown. Other models are opened as they are."""

    def open_shape(shape: Shape) -> YOLO:
        path = to_core_ml(checkpoint, shape, runtime.models, ignore_status)
        return _open(path, checkpoint.task, False, ignore_status)

    path, task = Path(checkpoint.model), checkpoint.task
    if path.suffix == ".pt" and runtime.checkpoints == "core-ml":
        # Avoid compiling and loading a throwaway square Core ML package at
        # startup: inspect class names from the checkpoint once (in a helper)
        # and compile only the exact shape each camera sends on its first frame.
        names = checkpoint_names(path, task, runtime.models) if need_names else {}
        report_status(StatusEvent("backend", detail="Core ML"))
        loaded = LoadedModel(None, checkpoint.imgsz, open_shape, names=names)
    else:
        if path.suffix == ".pt" and runtime.checkpoints == "onnx":
            path = to_onnx(
                checkpoint,
                batch,
                runtime.half,
                runtime.opset,
                runtime.models,
                report_status,
            )
        engine = None
        if path.suffix == ".pt" and runtime.tensorrt:
            engine = _open_engine(checkpoint, batch, runtime, report_status)
        loaded = LoadedModel(engine or _open(path, task, runtime.half, report_status))
    try:
        yield loaded
    finally:
        loaded.close()


def _open_engine(
    checkpoint: Checkpoint, batch: int, runtime: Runtime, report_status: ReportStatus
) -> YOLO | None:
    from aidetector.adapters.inference.tensorrt import ENGINE, prepare_engine

    folder = prepare_engine(checkpoint, batch, runtime, report_status)
    if folder is None:
        return None
    try:
        return _open(folder / ENGINE, checkpoint.task, runtime.half, report_status)
    except (RuntimeError, ImportError, OSError) as error:
        runtime.models.reject(folder, str(error))
        return None


def _open(path: Path, task: str, half: bool, report_status: ReportStatus) -> YOLO:
    logger.info("Loading detection model: %s (task: %s)", path.name, task)
    report_status(StatusEvent("preparing", reason="opening_model"))
    with _restored_path_classes():
        model = YOLO(ultralytics_path(path), task=task)
        # Every prediction repeats the model's overrides, and one that names another
        # precision or device makes the SDK build a second backend. The SDK annotates
        # them as strings and keeps numbers there itself.
        overrides = cast(dict[str, Any], model.overrides)
        overrides["quantize"] = 16 if half else None
        # The head without suppression, where a model has one: what its confidence
        # thresholds were chosen with. The SDK does not pick it by itself.
        overrides["nms"] = False
        # The tracker's settings are among what the backend is built with, so they
        # are named here and not with each prediction.
        overrides["tracker"] = TRACKER
        # Without a predictor, asking for the model's names builds a second backend.
        model.predictor = model._smart_load("predictor")(
            overrides=overrides, _callbacks=model.callbacks
        )
        try:
            if path.suffix == ".engine":
                from aidetector.adapters.inference.tensorrt import (
                    shared_tensorrt_loading,
                    wrap_tensorrt_backend,
                )

                with shared_tensorrt_loading() as shared_contexts:
                    model.predictor.setup_model(
                        model=model.model, verbose=logger.isEnabledFor(logging.DEBUG)
                    )
                if (
                    backend := getattr(model.predictor.model, "backend", None)
                ) is not None and model.predictor.model.format == "engine":
                    wrap_tensorrt_backend(backend, shared_contexts=shared_contexts)
            else:
                model.predictor.setup_model(
                    model=model.model, verbose=logger.isEnabledFor(logging.DEBUG)
                )
        except BaseException:
            model.predictor = None
            raise
    report_status(StatusEvent("backend", detail=_backend(model.predictor.model)))
    return model


def _backend(backend: Any) -> str:
    logger.info(
        "Inference backend ready: %s; image tensor device=%s; precision=%s; %s",
        backend.format,
        backend.device,
        "FP16" if backend.fp16 else "FP32",
        memory_in_use(),
    )
    if backend.format == "onnx":
        providers = backend.session.get_providers()
        logger.info(
            "ONNX model providers: %s; image tensor processing: %s; I/O binding: %s",
            providers,
            backend.device,
            backend.use_io_binding,
        )
        return ", ".join(providers)
    if backend.format == "coreml":
        # The SDK runs it on the processor and the Neural Engine; its tensors
        # stay on the processor.
        return "Core ML"
    return f"{backend.format.upper()} on {backend.device}"


@contextmanager
def _restored_path_classes() -> Generator[None]:
    # Ultralytics converts cross-platform checkpoint paths but leaves pathlib
    # mutated afterwards.
    windows, posix = pathlib.WindowsPath, pathlib.PosixPath
    try:
        yield
    finally:
        pathlib.WindowsPath, pathlib.PosixPath = windows, posix
