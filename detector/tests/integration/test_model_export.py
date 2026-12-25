"""Real SDK exports: topology and the prepared model cache."""

import sys
from datetime import datetime

import numpy as np
import onnx
import onnxruntime
import pytest
from ultralytics import YOLO

from aidetector.adapters.inference import conversion
from aidetector.adapters.inference.conversion import to_onnx
from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.adapters.inference.runtime import inference_runtime
from aidetector.adapters.inference.yolo import open_detector
from aidetector.application.ports import ignore_status
from aidetector.configuration.detectors import YoloConfig
from aidetector.configuration.settings import OnnxConfig
from aidetector.domain.models import Frame


def test_real_yolo26_fp16_cpu_export_is_valid_and_runs_dynamic_batches(
    tmp_path, prepared
):
    checkpoint = tmp_path / "fixture.pt"
    YOLO("yolo26n.yaml").save(checkpoint)
    config = YoloConfig(model=str(checkpoint), imgsz=64)
    exported = to_onnx(config, 1, True, 20, prepared, ignore_status)
    onnx.checker.check_model(str(exported))
    graph = onnx.load(exported)
    assert any(
        tensor.data_type == onnx.TensorProto.FLOAT16
        for tensor in graph.graph.initializer
    )
    assert graph.metadata_props
    session = onnxruntime.InferenceSession(
        str(exported), providers=["CPUExecutionProvider"]
    )
    for batch in (1, 2):
        result = session.run(
            None, {"images": np.zeros((batch, 3, 64, 64), dtype=np.float32)}
        )
        assert result[0].shape[0] == batch
        assert np.isfinite(result[0]).all()


def test_real_torch_checkpoint_is_exported_once_and_cached_onnx_runs_on_reopen(
    tmp_path, monkeypatch, prepared
):
    checkpoint = tmp_path / "fixture.pt"
    YOLO("yolo11n.yaml").save(checkpoint)
    config = YoloConfig(model=str(checkpoint), imgsz=64)
    onnx = OnnxConfig(provider="CPUExecutionProvider")
    requirements = (ModelRequirements(str(checkpoint), image_size=64, batch_size=1),)
    frame = Frame(datetime(2026, 1, 1), np.zeros((64, 64, 3), dtype=np.uint8))
    exports = []
    real_helper = conversion.run_helper

    def spy_helper(task, *arguments, **limits):
        if task is conversion.export_checkpoint:
            exports.append(arguments[3])
        return real_helper(task, *arguments, **limits)

    monkeypatch.setattr(conversion, "run_helper", spy_helper)
    for _ in range(2):
        with inference_runtime(onnx, requirements, "default", prepared) as runtime:
            with open_detector(config, ("camera",), runtime) as detector:
                observations = detector.detect({"camera": (frame,)})
                assert observations["camera"][0].date == frame.date
                [model] = detector.model.models.values()
                assert model.model.endswith(".onnx")
    assert len(exports) == 1
    assert not checkpoint.with_suffix(".onnx").exists()


def test_checkpoint_under_a_folder_with_an_apostrophe_is_exported_and_runs(
    tmp_path, monkeypatch, prepared
):
    # A Windows profile such as C:\Users\O'Brien; the detector runs in its data directory.
    data = tmp_path / "O'Brien"
    (data / "models").mkdir(parents=True)
    monkeypatch.chdir(data)
    checkpoint = data / "models" / "fixture.pt"
    YOLO("yolo11n.yaml").save(checkpoint)
    config = YoloConfig(model=str(checkpoint), imgsz=64)
    onnx = OnnxConfig(provider="CPUExecutionProvider")
    requirements = (ModelRequirements(str(checkpoint), image_size=64, batch_size=1),)
    frame = Frame(datetime(2026, 1, 1), np.zeros((64, 64, 3), dtype=np.uint8))
    with (
        inference_runtime(onnx, requirements, "default", prepared) as runtime,
        open_detector(config, ("camera",), runtime) as detector,
    ):
        assert detector.detect({"camera": (frame,)})["camera"][0].date == frame.date


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML runs on a Mac")
def test_real_yolo26_checkpoint_is_exported_once_and_runs_on_core_ml(
    tmp_path, monkeypatch, prepared
):
    checkpoint = tmp_path / "fixture.pt"
    YOLO("yolo26n.yaml").save(checkpoint)
    config = YoloConfig(model=str(checkpoint), imgsz=64)
    onnx = OnnxConfig()
    requirements = (ModelRequirements(str(checkpoint), image_size=64, batch_size=2),)
    frame = Frame(datetime(2026, 1, 1), np.zeros((64, 64, 3), dtype=np.uint8))
    exports, engines = [], []
    real_helper = conversion.run_helper

    def spy_helper(task, *arguments, **limits):
        if task is conversion.export_checkpoint:
            exports.append(arguments[3]["format"])
        return real_helper(task, *arguments, **limits)

    monkeypatch.setattr(conversion, "run_helper", spy_helper)
    for _ in range(2):
        with (
            inference_runtime(onnx, requirements, "default", prepared) as runtime,
            open_detector(
                config,
                ("camera-1", "camera-2"),
                runtime,
                lambda event: (
                    engines.append(event.detail) if event.kind == "backend" else None
                ),
            ) as detector,
        ):
            assert runtime.checkpoints == "core-ml"
            # Two cameras pass through a model that takes one picture at a time.
            observations = detector.detect({"camera-1": (frame,), "camera-2": (frame,)})
            assert observations["camera-2"][0].date == frame.date
            [model] = detector.model.models.values()
            assert model.predictor.model.format == "coreml"
    assert exports == ["coreml"]
    assert engines == ["Core ML", "Core ML"]
    assert not checkpoint.with_suffix(".mlpackage").exists()
