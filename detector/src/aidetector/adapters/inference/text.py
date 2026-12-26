"""Find the words in a picture with a text detector of Ultralytics.

Such a model, like yolo26m-text.pt, finds each word as a box turned the way
the word is. It is a checkpoint as a detector's model is, and is prepared and
run as one: on this installation's accelerator.
"""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.inference.loading import LoadedModel, open_model
from aidetector.adapters.inference.runtime import Runtime
from aidetector.application.ports import ReportStatus, ignore_status
from aidetector.domain.models import Pixels


@dataclass(frozen=True)
class TextCheckpoint:
    model: str
    imgsz: int
    task: str = "obb"
    tracking: bool = False


class TextFinder:
    """The corners of the words in a BGR picture, N×4×2, each word's in order
    around it. `size` is the longer side the picture is shown at."""

    def __init__(self, model: LoadedModel, size: int, confidence: float):
        self.model = model
        self._arguments: dict[str, Any] = {
            "imgsz": size,
            "conf": confidence,
            "rect": True,
            "verbose": False,
        }

    def __call__(self, image: Pixels) -> NDArray[np.float32]:
        [(model, _)] = self.model.by_shape([image])
        # A text detector's results hold turned boxes; the SDK annotation
        # spans every task and what a request for embeddings returns.
        [result] = cast(Any, model.predict(image, **self._arguments))
        return result.obb.xyxyxyxy.cpu().numpy().astype(np.float32)


@contextmanager
def open_finder(
    model: str,
    size: int,
    confidence: float,
    runtime: Runtime,
    report_status: ReportStatus = ignore_status,
) -> Generator[TextFinder]:
    """Prepare a text detector and own its model until shutdown. It looks at
    one picture at a time."""
    with open_model(
        TextCheckpoint(model, size), 1, runtime, report_status, need_names=False
    ) as loaded:
        yield TextFinder(loaded, size, confidence)
