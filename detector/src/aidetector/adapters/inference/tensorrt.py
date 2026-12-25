"""Build a TensorRT engine of a checkpoint for this graphics card.

The engine takes minutes to build and is a good deal faster than PyTorch, which
runs the checkpoint meanwhile.
"""

import logging
import os
import platform
import shutil
import sys
from collections.abc import Callable
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results

from aidetector.adapters.inference.conversion import Checkpoint, onnx_arguments
from aidetector.adapters.inference.helper import run_helper
from aidetector.adapters.inference.model_assets import ultralytics_path
from aidetector.adapters.inference.prepared_models import content_key
from aidetector.adapters.inference.runtime import Runtime, cuda_libraries
from aidetector.application.ports import ReportStatus, StatusEvent

logger = logging.getLogger(__name__)
BUILD_TIMEOUT = 1800.0
ENGINE = "model.engine"
# The wheels for Windows carry their CUDA version, unlike JetPack's package.
PACKAGE = "tensorrt-cu13" if sys.platform == "win32" else "tensorrt"


def prepare_engine(
    checkpoint: Checkpoint, batch: int, runtime: Runtime, report_status: ReportStatus
) -> Path | None:
    """The folder of the engine, or None while PyTorch runs the checkpoint."""
    models, source = runtime.models, Path(checkpoint.model)
    arguments = {
        **onnx_arguments(checkpoint, batch, runtime.half, runtime.opset, "engine"),
        "device": 0,
        # GiB of scratch space: the detectors that run meanwhile need the rest.
        "workspace": 2,
    }
    gpu = torch.cuda.get_device_properties(0)
    try:
        key = content_key(_identity(checkpoint.task, arguments, gpu), source)
    except PackageNotFoundError as error:
        logger.warning("Without TensorRT, PyTorch runs %s: %s", source.name, error)
        return None

    def make(folder: Path) -> None:
        if gpu.is_integrated:
            report_status(StatusEvent("preparing", reason="building_engine"))
        # The SDK writes what it makes on the way there beside the checkpoint.
        work = folder / "work"
        work.mkdir()
        copy = work / "model.pt"
        shutil.copyfile(source, copy)
        run_helper(
            build_and_test,
            ultralytics_path(copy),
            checkpoint.task,
            arguments,
            timeout=BUILD_TIMEOUT,
            stop=models.stop,
        )
        (work / ENGINE).rename(folder / ENGINE)
        shutil.rmtree(work)

    # A Jetson's graphics card shares the computer's memory with the running
    # detectors, which leave too little to build beside them.
    return models.faster(key, make, now=gpu.is_integrated)


def _identity(task: str, arguments: dict[str, Any], gpu: Any) -> dict[str, Any]:
    return {
        "task": task,
        "export": arguments,
        # Engines from before `_no_larger` hold memory for larger pictures.
        "largest": arguments["imgsz"],
        "platform": [platform.system(), platform.machine()],
        "gpu": [gpu.name, gpu.major, gpu.minor, gpu.total_memory],
        "driver": os.environ.get("AI_DETECTOR_NVIDIA_DRIVER", ""),
        "cuda": torch.version.cuda,
        "libraries": {
            name: version(name)
            for name in (PACKAGE, "torch", "ultralytics", "onnx", "onnxslim")
        },
    }


def _no_larger(build: Callable[..., str]) -> Callable[..., str]:
    """The SDK has an engine also take pictures twice as wide and high as was
    asked, and TensorRT holds memory for the largest: four times what is needed."""

    def onnx2engine(*arguments: Any, **settings: Any) -> str:
        # As in the SDK, only once the ONNX model is written.
        profile = import_module("tensorrt").IOptimizationProfile
        set_shape = profile.set_shape
        profile.set_shape = lambda self, name, min, opt, max: set_shape(
            self, name, min, opt, opt
        )
        return build(*arguments, **settings)

    return onnx2engine


def build_and_test(checkpoint: str, task: str, arguments: dict[str, Any]) -> None:
    """Runs in a helper. The engine appears beside the checkpoint."""
    with cuda_libraries():
        logger.info("Building an engine of %s; settings=%s", checkpoint, arguments)
        sdk: Any = import_module("ultralytics.utils.export.engine")
        sdk.onnx2engine = _no_larger(sdk.onnx2engine)
        engine = YOLO(checkpoint, task=task).export(**arguments)
        model = YOLO(str(engine), task=task)
        size, batch = arguments["imgsz"], arguments["batch"]
        for count in sorted({1, batch}):
            for height in sorted({size, max(32, size // 2 // 32 * 32)}):
                logger.info("Testing %d picture(s) of %dx%d", count, height, size)
                _test(model, [np.zeros((height, size, 3), np.uint8)] * count, size)


def _test(model: YOLO, pictures: list[np.ndarray], size: int) -> None:
    # Only a request for embeddings returns tensors instead of results.
    results = cast(
        list[Results],
        model.predict(
            pictures, device=0, imgsz=size, batch=len(pictures), verbose=False
        ),
    )
    # A model that finds turned boxes, as a text detector does, returns those
    # and no upright ones.
    found = [one.boxes if one.obb is None else one.obb for one in results]
    if len(found) != len(pictures) or any(
        boxes is None or not np.isfinite(boxes.cpu().numpy().data).all()
        for boxes in found
    ):
        raise RuntimeError("The engine returned invalid results")
