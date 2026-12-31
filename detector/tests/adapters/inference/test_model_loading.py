import os
import pathlib
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.segment import SegmentationPredictor

from aidetector.adapters.inference.loading import BoxMasks
from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.adapters.inference.runtime import Runtime, inference_runtime
from aidetector.adapters.inference.yolo import open_detector
from aidetector.configuration.detectors import YoloConfig
from aidetector.configuration.settings import OnnxConfig
from aidetector.domain.models import Frame


def opened(detector):
    [model] = detector.model.models.values()
    return model


@pytest.fixture
def model_sdk(monkeypatch):
    created = []

    class Predictor:
        def __init__(self, overrides, _callbacks):
            self.args = get_cfg(overrides=overrides)

        def setup_model(self, model, verbose):
            self.model = SimpleNamespace(
                format=pathlib.Path(model).suffix.lstrip("."),
                device=self.args.device or "cpu",
                fp16=self.args.quantize == 16,
                session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
                use_io_binding=False,
            )

    class Model:
        def __init__(self, path, task):
            self.model = path
            self.names = {0: "cow"}
            self.overrides = {}
            self.callbacks = {}
            self.predictor = None
            created.append(path)

        def _smart_load(self, name):
            assert name == "predictor"
            return Predictor

    monkeypatch.setattr("aidetector.adapters.inference.loading.YOLO", Model)
    return SimpleNamespace(created=created)


def test_core_ml_model_is_loaded_instead_of_the_checkpoint(
    model_sdk, monkeypatch, prepared
):
    converted = []

    def to_core_ml(checkpoint, shape, models, report_status):
        converted.append((checkpoint.model, shape))
        return models.folder / "model.mlpackage"

    monkeypatch.setattr("aidetector.adapters.inference.loading.to_core_ml", to_core_ml)
    monkeypatch.setattr(
        "aidetector.adapters.inference.loading.checkpoint_names",
        lambda path, task, models: {0: "cow"},
    )
    runtime = Runtime("core-ml", True, 20, prepared)
    cameras = ("camera-1", "camera-2")
    with open_detector(YoloConfig(model="weights.pt"), cameras, runtime) as detector:
        # No throwaway square package is compiled or loaded before the first frame.
        assert converted == []
        assert model_sdk.created == []
        assert detector.labels == frozenset({"cow"})
        detector.model.by_shape([np.zeros((720, 1280, 3), dtype=np.uint8)])
        assert converted == [("weights.pt", (384, 640))]
        assert model_sdk.created == [str(prepared.folder / "model.mlpackage")]
        # The model itself is half precision; the SDK picks Core ML's processors.
        assert opened(detector).predictor.args.device is None
        assert opened(detector).predictor.args.quantize is None


@pytest.mark.parametrize("suffix", ["onnx", "engine"])
def test_exported_model_is_not_converted(model_sdk, prepared, suffix):
    settings = YoloConfig(model=f"weights.{suffix}")
    runtime = Runtime("core-ml", False, 20, prepared)
    with open_detector(settings, ("0",), runtime) as detector:
        assert opened(detector).model == f"weights.{suffix}"
        assert opened(detector).predictor.args.quantize is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML runs on a Mac")
@pytest.mark.parametrize("tracking", [False, True])
def test_real_checkpoint_runs_on_core_ml_on_a_mac(tmp_path, tracking, prepared):
    checkpoint = tmp_path / "fixture.pt"
    YOLO("yolo26n.yaml").save(checkpoint)
    settings = YoloConfig(model=str(checkpoint), imgsz=64, tracking=tracking)
    onnx = OnnxConfig()
    models = (ModelRequirements(str(checkpoint), image_size=64, batch_size=1),)
    with (
        inference_runtime(onnx, models, "default", prepared) as runtime,
        open_detector(settings, ("0",), runtime) as detector,
    ):
        assert runtime.checkpoints == "core-ml"
        assert detector.model.models == {}
        frame = Frame(datetime(2026, 1, 1), np.zeros((64, 64, 3), dtype=np.uint8))
        [observation] = detector.detect({"0": (frame,)})["0"]
        predictor = opened(detector).predictor
        assert predictor.model.format == "coreml"
        assert observation.date == frame.date
        assert observation.image is frame.image
        detector.detect({"0": (frame,)})
        assert opened(detector).predictor is predictor
        assert sorted(path.name for path in prepared.folder.glob("*/*")) == [
            "model.mlpackage",
            "names.json",
        ]
    assert opened(detector).predictor is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML runs on a Mac")
@pytest.mark.parametrize("tracking", [False, True])
def test_real_checkpoint_switches_to_rectangular_core_ml_for_widescreen_frames(
    tmp_path, tracking, prepared
):
    checkpoint = tmp_path / "fixture.pt"
    YOLO("yolo26n.yaml").save(checkpoint)
    settings = YoloConfig(model=str(checkpoint), imgsz=128, tracking=tracking)
    onnx = OnnxConfig()
    models = (ModelRequirements(str(checkpoint), image_size=128, batch_size=1),)
    wide_frame = Frame(datetime(2026, 1, 1), np.zeros((72, 128, 3), dtype=np.uint8))
    with (
        inference_runtime(onnx, models, "default", prepared) as runtime,
        open_detector(settings, ("0",), runtime) as detector,
    ):
        assert detector.model.models == {}
        [observation] = detector.detect({"0": (wide_frame,)})["0"]
        assert observation.date == wide_frame.date
        assert opened(detector).predictor.model.format == "coreml"
        assert opened(detector).predictor.model.imgsz == [96, 128]
        # Only the widescreen package was compiled; no throwaway square package.
        assert len(list(prepared.folder.glob("*/model.mlpackage"))) == 1
    assert opened(detector).predictor is None


@pytest.mark.parametrize("half", [False, True])
def test_real_native_model_uses_the_requested_precision_without_downloading_weights(
    tmp_path, half, prepared
):
    checkpoint = tmp_path / "fixture.pt"
    YOLO("yolo11n.yaml").save(checkpoint)
    with open_detector(
        YoloConfig(model=str(checkpoint), imgsz=64),
        ("0",),
        Runtime("torch", half, 20, prepared),
    ) as detector:
        model = opened(detector)
        assert model.predictor.args.quantize == (16 if half else None)
        # The SDK keeps full precision on a processor, whatever was asked.
        fp16 = half and torch.cuda.is_available()
        assert model.predictor.model.fp16 is fp16
        assert next(model.model.parameters()).dtype is (
            torch.float16 if fp16 else torch.float32
        )
    assert model.predictor is None


def test_real_model_with_a_head_without_suppression_keeps_using_it(tmp_path, prepared):
    checkpoint = tmp_path / "fixture.pt"
    YOLO("yolo26n.yaml").save(checkpoint)
    with open_detector(
        YoloConfig(model=str(checkpoint), imgsz=64),
        ("0",),
        Runtime("torch", False, 20, prepared),
    ) as detector:
        predictor = opened(detector).predictor
        assert predictor.model.end2end is True
        frame = Frame(datetime(2026, 1, 1), np.zeros((64, 64, 3), dtype=np.uint8))
        detector.detect({"0": (frame,)})
        # Left to itself the SDK builds a second backend with the other head, whose
        # confidences differ from the ones a model's thresholds were chosen with.
        assert opened(detector).predictor is predictor
        assert opened(detector).predictor.model.end2end is True


def test_sdk_loads_a_foreign_checkpoint_path_and_pathlib_is_restored(
    tmp_path, prepared
):
    windows, posix = pathlib.WindowsPath, pathlib.PosixPath
    foreign_path = posix if os.name == "nt" else windows

    class TrainingPath:
        def __reduce__(self):
            return foreign_path, ("training/weights.pt",)

    checkpoint = tmp_path / "foreign.pt"
    torch.save(
        {"model": YOLO("yolo11n.yaml").model, "training_path": TrainingPath()},
        checkpoint,
    )
    with pytest.raises(NotImplementedError):
        torch.load(checkpoint, weights_only=False)

    with open_detector(
        YoloConfig(model=str(checkpoint), imgsz=64),
        ("0",),
        Runtime("torch", False, 20, prepared),
    ) as detector:
        assert isinstance(opened(detector).ckpt["training_path"], pathlib.Path)
        assert pathlib.WindowsPath is windows
        assert pathlib.PosixPath is posix
    assert opened(detector).predictor is None


def test_failed_checkpoint_load_restores_both_path_classes(
    monkeypatch, tmp_path, prepared
):
    windows, posix = pathlib.WindowsPath, pathlib.PosixPath

    def failed_load(*args, **kwargs):
        # Both platform branches of the SDK alter a pathlib class.
        pathlib.WindowsPath, pathlib.PosixPath = posix, windows
        raise OSError("Unreadable checkpoint")

    monkeypatch.setattr("aidetector.adapters.inference.loading.YOLO", failed_load)
    with (
        pytest.raises(OSError, match="Unreadable checkpoint"),
        open_detector(
            YoloConfig(model="broken.pt"),
            ("0",),
            Runtime("torch", False, 20, prepared),
        ),
    ):
        pytest.fail("The broken checkpoint must fail startup")
    assert pathlib.WindowsPath is windows
    assert pathlib.PosixPath is posix


def test_masks_made_within_their_boxes_have_the_outlines_of_whole_ones():
    rows, columns = torch.meshgrid(
        torch.arange(16.0), torch.arange(16.0), indexing="ij"
    )
    # Two round individuals, of which the second one's box cuts a part off.
    proto = torch.stack(
        [
            5 - torch.hypot(columns - 5, rows - 6),
            4 - torch.hypot(columns - 11, rows - 10),
        ]
    )
    found = torch.tensor([[0, 4, 40, 46, 0.9, 0, 1, 0], [34, 26, 58, 56, 0.8, 0, 0, 1]])
    nowhere = torch.tensor([[50, 0, 60, 8, 0.7, 0, 1.0, 0]])
    image, picture = torch.zeros((1, 3, 64, 64)), np.zeros((128, 128, 3), np.uint8)

    def results(predictor, found):
        predictor = predictor(overrides={"retina_masks": False})
        predictor.model = SimpleNamespace(names={0: "cow"})
        return predictor.construct_result(
            found.clone(), image, picture, "frame.jpg", proto
        )

    boxed, whole = (results(one, found) for one in (BoxMasks, SegmentationPredictor))
    assert (hasattr(boxed.masks, "local"), hasattr(whole.masks, "local")) == (
        True,
        False,
    )
    assert boxed.boxes.data.tolist() == whole.boxes.data.tolist()
    for within, outline in zip(boxed.masks.xy, whole.masks.xy, strict=True):
        assert len(outline) > 4
        np.testing.assert_array_equal(within, outline)
    # What has no pixels is left out, and nothing found stays nothing.
    assert len(results(BoxMasks, torch.cat([found, nowhere]))) == 2
    assert len(results(BoxMasks, found[:0])) == 0
