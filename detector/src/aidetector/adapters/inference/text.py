"""Find the words in a picture with a text detector of Ultralytics.

Such a model, like yolo26m-text.pt, finds each word as a box turned the way
the word is. It is a checkpoint as a detector's model is, and is prepared and
run as one: on this installation's accelerator.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO

from aidetector.adapters.inference.onnx import InferenceOptions
from aidetector.adapters.inference.yolo import open_model
from aidetector.application.ports import ReportStatus, ignore_status
from aidetector.configuration import OnnxConfig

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
        self, model: YOLO, size: int, confidence: float, options: InferenceOptions
    ):
        self._model = model
        self._arguments: dict[str, Any] = {
            "imgsz": size,
            "conf": confidence,
            "rect": options.rectangular,
            "verbose": False,
        }

    def __call__(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        # A text detector's results hold turned boxes; the SDK annotation
        # spans every task and what a request for embeddings returns.
        [result] = cast(Any, self._model.predict(image, **self._arguments))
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
    with open_model(
        _TextCheckpoint(model, size),
        onnx,
        1,
        build_type,
        options,
        cache_directory,
        report_status,
        engines,
    ) as loaded:
        yield TextFinder(loaded, size, confidence, options)
