"""Convert a PyTorch checkpoint to ONNX or Core ML in a helper process."""

import json
import logging
import shutil
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal, Protocol

from aidetector.adapters.inference.helper import run_helper
from aidetector.adapters.inference.model_assets import ultralytics_path
from aidetector.adapters.inference.prepared_models import PreparedModels, content_key
from aidetector.application.ports import ReportStatus, StatusEvent

logger = logging.getLogger(__name__)

# How many objects a picture can hold. Named, as `SDK_SETTINGS` in `yolo` are, so
# an Ultralytics upgrade cannot change it unnoticed: a model without suppression
# is converted with this number built in.
MAX_DETECTIONS = 300
CONVERSION_TIMEOUT = 1800.0
NAMES_TIMEOUT = 120.0

# Height and width.
type Shape = tuple[int, int]


class Checkpoint(Protocol):
    """What a checkpoint is converted and opened by: a detector's `yolo`
    settings, or a model that does other work, such as finding words."""

    @property
    def model(self) -> str: ...

    @property
    def task(self) -> str: ...

    @property
    def imgsz(self) -> int: ...

    @property
    def tracking(self) -> bool | Mapping[str, bool]: ...


def _arguments(checkpoint: Checkpoint) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "imgsz": checkpoint.imgsz,
        # The head without suppression, where a model has one: what its confidence
        # thresholds were chosen with. The SDK does not pick it by itself.
        "nms": False,
        "max_det": MAX_DETECTIONS,
    }
    if checkpoint.tracking is True:
        # The tracker tells neighbours apart by the model's finest feature map,
        # which a converted model only returns when it was converted to.
        # A tracking map follows its classes with a tracker that goes by boxes alone.
        arguments["embed"] = 1
    return arguments


def onnx_arguments(
    checkpoint: Checkpoint,
    batch: int,
    half: bool,
    opset: int,
    model_format: Literal["onnx", "engine"] = "onnx",
) -> dict[str, Any]:
    """How the SDK exports to ONNX, or through that to a TensorRT engine."""
    return {
        **_arguments(checkpoint),
        "format": model_format,
        "batch": batch,
        "dynamic": True,
        "quantize": 16 if half else None,
        "simplify": True,
        "opset": opset,
    }


def export_checkpoint(
    source: str,
    folder: str,
    task: str,
    arguments: dict[str, Any],
    verify_onnx: bool = False,
    half: bool = False,
) -> None:
    """Runs in a helper process so PyTorch, coremltools and ONNX exporter
    allocations are reclaimed completely when conversion ends."""
    from ultralytics import YOLO

    target = Path(folder)
    copy = target / "model.pt"
    shutil.copyfile(source, copy)
    try:
        exported = Path(YOLO(ultralytics_path(copy), task=task).export(**arguments))
        if verify_onnx:
            import onnx

            if half:
                from onnxruntime.transformers.onnx_model import OnnxModel

                # The conversion to FP16 on a processor appends input casts after
                # their consumers. Its tensors may be in files beside the graph.
                graph = onnx.load(exported, load_external_data=False)
                OnnxModel(graph).topological_sort()
                onnx.save(graph, exported)
            onnx.checker.check_model(str(exported))
    finally:
        copy.unlink(missing_ok=True)


def read_checkpoint_names(source: str, task: str) -> dict[str, str]:
    """Runs in a helper process to inspect class names of a `.pt` checkpoint
    without keeping PyTorch weights in the monitoring process."""
    from ultralytics import YOLO

    names = YOLO(ultralytics_path(Path(source)), task=task).names
    return {str(int(index)): str(label) for index, label in names.items()}


def checkpoint_names(source: Path, task: str, models: PreparedModels) -> dict[int, str]:
    """Cached class names of a PyTorch checkpoint, extracted in a helper."""

    def make(folder: Path) -> None:
        names = run_helper(
            read_checkpoint_names,
            str(source),
            task,
            timeout=NAMES_TIMEOUT,
            stop=models.stop,
        )
        (folder / "names.json").write_text(json.dumps(names), encoding="utf-8")

    identity = {
        "kind": "checkpoint-names",
        "task": task,
        "ultralytics": version("ultralytics"),
    }
    path = models.needed(content_key(identity, source), make) / "names.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(index): str(label) for index, label in raw.items()}


def to_onnx(
    checkpoint: Checkpoint,
    half: bool,
    opset: int,
    models: PreparedModels,
    report_status: ReportStatus,
) -> Path:
    return _convert(
        checkpoint,
        # Its batch is left open, so the same file serves any number of cameras.
        onnx_arguments(checkpoint, 1, half, opset),
        {"onnx": version("onnx"), "onnxslim": version("onnxslim")},
        "model.onnx",
        models,
        report_status,
        verify_onnx=True,
        half=half,
    )


def core_ml_shape(picture: Shape, size: int, stride: int = 32) -> Shape:
    """The shape the SDK gives a picture to a model of this size."""
    height, width = picture
    side = -(-size // stride) * stride
    scale = min(side / height, side / width)
    used = max(round(height * scale), 1), max(round(width * scale), 1)
    return (
        used[0] + (side - used[0]) % stride,
        used[1] + (side - used[1]) % stride,
    )


def to_core_ml(
    checkpoint: Checkpoint,
    shape: Shape,
    models: PreparedModels,
    report_status: ReportStatus,
) -> Path:
    """For pictures of one shape, which the SDK then gives it one at a time."""
    return _convert(
        checkpoint,
        {
            **_arguments(checkpoint),
            "format": "coreml",
            "batch": 1,
            "quantize": 16,
            "imgsz": list(shape),
        },
        {"coremltools": version("coremltools")},
        "model.mlpackage",
        models,
        report_status,
    )


def _convert(
    checkpoint: Checkpoint,
    arguments: dict[str, Any],
    tools: dict[str, str],
    name: str,
    models: PreparedModels,
    report_status: ReportStatus,
    *,
    verify_onnx: bool = False,
    half: bool = False,
) -> Path:
    source = Path(checkpoint.model)

    def make(folder: Path) -> None:
        report_status(StatusEvent("preparing", reason="converting_model"))
        logger.info("Converting %s; settings=%s", source.name, arguments)
        run_helper(
            export_checkpoint,
            str(source),
            str(folder),
            checkpoint.task,
            arguments,
            verify_onnx,
            half,
            timeout=CONVERSION_TIMEOUT,
            stop=models.stop,
        )

    identity = {
        "task": checkpoint.task,
        "export": arguments,
        "libraries": {
            "ultralytics": version("ultralytics"),
            "torch": version("torch"),
            **tools,
        },
    }
    return models.needed(content_key(identity, source), make) / name
