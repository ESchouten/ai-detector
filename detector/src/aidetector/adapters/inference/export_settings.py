"""The SDK conversion contract shared by prepared models and TensorRT engines."""

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from aidetector.adapters.inference.onnx import InferenceOptions
from aidetector.configuration import OnnxConfig, YoloConfig

# How many objects a picture can hold. Named, as the settings in `yolo` are, so an
# Ultralytics upgrade cannot change it unnoticed: a model without suppression is
# converted with this number built in.
MAX_DETECTIONS = 300


def export_arguments(
    config: YoloConfig,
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


def _tracker_features(config: YoloConfig) -> dict[str, Any]:
    # Ultralytics Tracker tells neighbours apart by the model's finest feature
    # map, whereas FastByteTracker associates directly on detection boxes so
    # TensorRT can skip exporting and transferring the heavy `embed=1` tensor.
    return {"embed": 1} if config.tracking and not config.fast_tracker else {}


def core_ml_arguments(config: YoloConfig) -> dict[str, Any]:
    return {
        "format": "coreml",
        # A fixed square picture: the SDK hands Core ML a batch as several of them.
        "batch": 1,
        "quantize": 16,
        "imgsz": config.imgsz,
        "nms": False,
        "max_det": MAX_DETECTIONS,
        **_tracker_features(config),
    }


def content_key(identity: dict[str, Any], source: Path) -> str:
    """Name a prepared model after what produced it and the checkpoint's bytes."""
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    with source.open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, lambda: digest).hexdigest()
