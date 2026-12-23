"""What runs the models on this computer: PyTorch on an NVIDIA graphics card,
Core ML on a Mac, ONNX Runtime everywhere else."""

import logging
import os
import sys
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib import util
from pathlib import Path
from typing import Literal

from aidetector.adapters.inference.onnx import ModelRequirements, onnx_sessions
from aidetector.adapters.inference.prepared_models import PreparedModels
from aidetector.application.ports import ReportStatus, ignore_status
from aidetector.configuration.settings import OnnxConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Runtime:
    """How models are opened."""

    # What runs a PyTorch checkpoint, converted for it where needed.
    checkpoints: Literal["torch", "onnx", "core-ml"]
    half: bool
    opset: int
    models: PreparedModels
    # Whether PyTorch is only used until there is a TensorRT engine.
    tensorrt: bool = False


@contextmanager
def inference_runtime(
    config: OnnxConfig,
    required: tuple[ModelRequirements, ...],
    build_type: str,
    models: PreparedModels,
    report_status: ReportStatus = ignore_status,
    prefer_tensorrt: bool = False,
) -> Generator[Runtime]:
    """Load the libraries that run these models, until the runtime closes."""
    if build_type == "cuda" and required and not nvidia_gpu():
        # As a container that was started without the graphics card. ONNX Runtime
        # is faster on the processor than PyTorch.
        logger.warning(
            "No NVIDIA GPU is available to this process; detection runs on the CPU "
            "through ONNX Runtime"
        )
        build_type = "default"
        if config.provider is None:
            config = config.model_copy(update={"provider": "CPUExecutionProvider"})
    checkpoints: Literal["torch", "onnx", "core-ml"] = "onnx"
    if build_type == "cuda":
        checkpoints = "torch"
    elif sys.platform == "darwin" and config.provider is None:
        # On the processor and the Neural Engine.
        checkpoints = "core-ml"
    onnx_models = tuple(
        model
        for model in required
        if checkpoints == "onnx" or Path(model.path).suffix == ".onnx"
    )
    half = checkpoints == "torch"
    with ExitStack() as resources:
        if build_type == "cuda":
            resources.enter_context(cuda_libraries())
        if onnx_models:
            half = resources.enter_context(
                onnx_sessions(config, onnx_models, build_type, models, report_status)
            )
        yield Runtime(
            checkpoints,
            half,
            config.opset,
            models,
            tensorrt=prefer_tensorrt and checkpoints == "torch",
        )


def nvidia_gpu() -> bool:
    import torch

    return torch.cuda.is_available()


@contextmanager
def cuda_libraries() -> Generator[None]:
    """Let Windows find the CUDA libraries inside the Python packages."""
    if sys.platform != "win32":
        yield
        return
    directories: set[str] = set()
    for package in (
        "nvidia.cuda_nvrtc",
        "nvidia.cuda_runtime",
        "nvidia.cufft",
        "nvidia.curand",
        "nvidia.cudnn",
        "tensorrt",
        "tensorrt_bindings",
        "tensorrt_libs",
    ):
        try:
            spec = util.find_spec(package)
        except ModuleNotFoundError:
            continue
        for location in (spec and spec.submodule_search_locations) or ():
            directories.update(
                str(library.parent) for library in Path(location).glob("**/*.dll")
            )
    path = os.environ.get("PATH", "")
    with ExitStack() as resources:
        for directory in sorted(directories):
            resources.enter_context(os.add_dll_directory(directory))
        # What these libraries load themselves is looked up here.
        os.environ["PATH"] = os.pathsep.join([*sorted(directories), path])
        resources.callback(os.environ.__setitem__, "PATH", path)
        yield
