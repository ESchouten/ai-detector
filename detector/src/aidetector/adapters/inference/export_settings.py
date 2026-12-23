"""The SDK conversion contract shared by prepared models and TensorRT engines."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Protocol

from aidetector.adapters.inference.onnx import InferenceOptions
from aidetector.configuration.settings import OnnxConfig

# How many objects a picture can hold. Named, as the settings in `yolo` are, so an
# Ultralytics upgrade cannot change it unnoticed: a model without suppression is
# converted with this number built in.
MAX_DETECTIONS = 300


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


def export_arguments(
    config: Checkpoint,
    onnx: OnnxConfig,
    batch: int,
    options: InferenceOptions,
    model_format: Literal["onnx", "engine"] = "onnx",
) -> dict[str, Any]:
    return {
        "format": model_format,
        "batch": batch,
        "dynamic": True,
        "quantize": 16 if options.half else None,
        "imgsz": config.imgsz,
        "simplify": True,
        "opset": onnx.opset,
        # The head without suppression, where a model has one: what its confidence
        # thresholds were chosen with. The SDK does not pick it by itself.
        "nms": False,
        "max_det": MAX_DETECTIONS,
        **_tracker_features(config),
    }


def _tracker_features(config: Checkpoint) -> dict[str, Any]:
    # The tracker tells neighbours apart by the model's finest feature map,
    # which a converted model only returns when it was converted to.
    # A tracking map follows its classes with a tracker that goes by boxes alone.
    return {"embed": 1} if config.tracking is True else {}


def core_ml_shape(
    frame_shape: tuple[int, int], imgsz: int, stride: int = 32
) -> tuple[int, int]:
    """Stride-aligned (height, width) matching Ultralytics rectangular letterboxing."""
    height, width = frame_shape
    aligned = ((imgsz + stride - 1) // stride) * stride
    scale = min(aligned / height, aligned / width)
    unpad_h = max(round(height * scale), 1)
    unpad_w = max(round(width * scale), 1)
    return (
        unpad_h + (aligned - unpad_h) % stride,
        unpad_w + (aligned - unpad_w) % stride,
    )


def core_ml_arguments(
    config: Checkpoint, imgsz: int | tuple[int, int] | None = None
) -> dict[str, Any]:
    size: int | list[int]
    if imgsz is None or imgsz == (config.imgsz, config.imgsz):
        size = config.imgsz
    elif isinstance(imgsz, tuple):
        size = list(imgsz)
    else:
        size = imgsz
    return {
        "format": "coreml",
        # Fixed input shape per export: the SDK hands Core ML a batch one picture at a time.
        "batch": 1,
        "quantize": 16,
        "imgsz": size,
        "nms": False,
        "max_det": MAX_DETECTIONS,
        **_tracker_features(config),
    }


def content_key(identity: dict[str, Any], source: Path) -> str:
    """Name a prepared model after what produced it and the checkpoint's bytes."""
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    with source.open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, lambda: digest).hexdigest()
