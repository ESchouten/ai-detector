"""Find the words in a picture with a text detector of Ultralytics.

Such a model, like yolo26m-text.pt, finds each word as a box turned the way
the word is. It is a checkpoint as a detector's model is, and is prepared and
run as one: on this installation's accelerator.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO

from aidetector.adapters.inference.export_settings import core_ml_shape
from aidetector.adapters.inference.onnx import InferenceOptions
from aidetector.adapters.inference.yolo import open_core_ml_shape, open_model
from aidetector.application.ports import ReportStatus, ignore_status
from aidetector.configuration.settings import OnnxConfig

if TYPE_CHECKING:
    from aidetector.adapters.inference.prepared_engines import EnginePreparation


@dataclass(frozen=True)
class _TextCheckpoint:
    model: str
    imgsz: int
    task: str = "obb"
    tracking: bool = False


class TextFinder:
    """The corners of the words in a BGR picture, N×4×2, each word's in order
    around it. `size` is the longer side the picture is shown at."""

    def __init__(
        self,
        model: YOLO,
        size: int,
        confidence: float,
        options: InferenceOptions,
        prepare_shape: Callable[[tuple[int, int]], YOLO] | None = None,
    ):
        self._model = model
        self._size = size
        self._square_shape = core_ml_shape((size, size), size)
        self._prepare_shape = prepare_shape
        self._shape_models: dict[tuple[int, int], YOLO] = (
            {self._square_shape: model} if prepare_shape is not None else {}
        )
        self._used_shapes: set[tuple[int, int]] = set()
        self._arguments: dict[str, Any] = {
            "imgsz": size,
            "conf": confidence,
            "rect": options.rectangular,
            "verbose": False,
        }

    def close(self) -> None:
        for model in self._shape_models.values():
            model.predictor = None
        self._shape_models.clear()

    def _model_for_shape(self, shape: tuple[int, int]) -> YOLO:
        assert self._prepare_shape is not None
        model = self._shape_models.get(shape)
        if model is None:
            model = self._prepare_shape(shape)
            self._shape_models[shape] = model
            if (
                self._square_shape not in self._used_shapes
                and self._square_shape in self._shape_models
            ):
                unused = self._shape_models.pop(self._square_shape)
                unused.predictor = None
                self._model = model
        self._used_shapes.add(shape)
        return model

    def __call__(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        model = (
            self._model_for_shape(core_ml_shape(image.shape[:2], self._size))
            if self._prepare_shape is not None
            else self._model
        )
        # A text detector's results hold turned boxes; the SDK annotation
        # spans every task and what a request for embeddings returns.
        [result] = cast(Any, model.predict(image, **self._arguments))
        return result.obb.xyxyxyxy.cpu().numpy().astype(np.float32)


@contextmanager
def open_finder(
    model: str,
    size: int,
    confidence: float,
    onnx: OnnxConfig,
    build_type: str,
    options: InferenceOptions,
    cache_directory: Path,
    report_status: ReportStatus = ignore_status,
    engines: EnginePreparation | None = None,
) -> Generator[TextFinder]:
    """Prepare a text detector and own its model until shutdown. It looks at
    one picture at a time."""
    checkpoint = _TextCheckpoint(model, size)
    prepare_shape = (
        partial(open_core_ml_shape, checkpoint, options, cache_directory)
        if (
            build_type != "cuda"
            and model.endswith(".pt")
            and options.core_ml
            and options.rectangular
        )
        else None
    )
    with open_model(
        checkpoint,
        onnx,
        1,
        build_type,
        options,
        cache_directory,
        report_status,
        engines,
    ) as loaded:
        finder = TextFinder(loaded, size, confidence, options, prepare_shape)
        try:
            yield finder
        finally:
            finder.close()
