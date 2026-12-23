from pathlib import Path

import onnx
import pytest

from aidetector.adapters.inference import prepared_models
from aidetector.adapters.inference.export_settings import core_ml_shape
from aidetector.adapters.inference.onnx import InferenceOptions
from aidetector.adapters.inference.prepared_models import prepare_core_ml, prepare_onnx
from aidetector.configuration.detectors import YoloConfig
from aidetector.configuration.settings import OnnxConfig
from tests.support.onnx_model import write_detection_model


@pytest.fixture
def prepared_checkpoint(tmp_path, monkeypatch):
    source = tmp_path / "input.pt"
    source.write_bytes(b"checkpoint-one")
    calls = []

    class Model:
        def __init__(self, checkpoint, task):
            self.path = Path(checkpoint)
            assert self.path.read_bytes().startswith(b"checkpoint-")

        def export(self, **arguments):
            calls.append(arguments)
            if arguments["format"] == "coreml":
                # A Core ML package is a directory.
                output = self.path.with_suffix(".mlpackage")
                output.mkdir()
                (output / "Manifest.json").write_bytes(b"{}")
                return str(output)
            output = self.path.with_suffix(".onnx")
            write_detection_model(output)
            return str(output)

    monkeypatch.setattr("aidetector.adapters.inference.prepared_models.YOLO", Model)
    return source, calls


def test_identical_checkpoint_reuses_prepared_model_without_export_or_source_mutation(
    tmp_path, prepared_checkpoint
):
    source, calls = prepared_checkpoint
    original = source.read_bytes()
    config = YoloConfig(model=str(source), imgsz=64)
    progress = []
    first = prepare_onnx(
        config, OnnxConfig(), 1, InferenceOptions(), tmp_path / "cache", progress.append
    )
    assert len(progress) == 1
    assert "Preparing the model" in progress[0].message
    progress.clear()
    second = prepare_onnx(
        config, OnnxConfig(), 1, InferenceOptions(), tmp_path / "cache", progress.append
    )
    assert progress == []
    assert first == second
    assert len(calls) == 1
    assert first.is_file()
    assert source.read_bytes() == original
    assert not source.with_suffix(".onnx").exists()
    assert not list((tmp_path / "cache").glob("preparing-*"))
    assert not first.with_suffix(".pt").exists()


def test_conversion_passes_the_onnx_format_and_settings_to_the_sdk(
    tmp_path, prepared_checkpoint
):
    source, calls = prepared_checkpoint
    prepare_onnx(
        YoloConfig(model=str(source), imgsz=128),
        OnnxConfig(opset=19),
        2,
        InferenceOptions(half=True),
        tmp_path / "cache",
    )
    assert calls == [
        {
            "format": "onnx",
            "batch": 2,
            "dynamic": True,
            "quantize": 16,
            "imgsz": 128,
            "simplify": True,
            "opset": 19,
            "nms": False,
            "max_det": 300,
        }
    ]


def test_stock_download_failure_is_reported_and_not_misclassified_as_ready(
    tmp_path, monkeypatch
):
    def unavailable(_model):
        raise ConnectionError("Offline")

    monkeypatch.setattr(
        "aidetector.adapters.inference.prepared_models.attempt_download_asset",
        unavailable,
    )
    progress = []
    with pytest.raises(ConnectionError):
        prepare_onnx(
            YoloConfig(model="yolo11n.pt"),
            OnnxConfig(),
            1,
            InferenceOptions(),
            tmp_path / "cache",
            progress.append,
        )
    assert [event.kind for event in progress] == ["preparing", "preparation_failed"]
    assert "internet" in progress[-1].message
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "change", ["weights", "size", "batch", "precision", "opset", "task", "sdk"]
)
def test_changed_model_or_conversion_contract_never_reuses_an_incompatible_export(
    tmp_path, prepared_checkpoint, monkeypatch, change
):
    source, calls = prepared_checkpoint
    config = YoloConfig(model=str(source), imgsz=64)
    onnx = OnnxConfig()
    options = InferenceOptions()
    cache = tmp_path / "cache"
    first = prepare_onnx(config, onnx, 1, options, cache)
    batch = 1
    if change == "weights":
        source.write_bytes(b"checkpoint-two")
    elif change == "size":
        config = config.model_copy(update={"imgsz": 128})
    elif change == "batch":
        batch = 2
    elif change == "precision":
        options = InferenceOptions(half=True)
    elif change == "opset":
        onnx = OnnxConfig(opset=19)
    elif change == "task":
        config = config.model_copy(update={"task": "segment"})
    else:
        monkeypatch.setattr(
            "aidetector.adapters.inference.prepared_models.ultralytics.__version__",
            "future-version",
        )
    second = prepare_onnx(config, onnx, batch, options, cache)
    assert first != second
    assert first.is_file() and second.is_file()
    assert len(calls) == 2


def test_interrupted_export_is_not_published_and_can_be_retried(
    tmp_path, prepared_checkpoint, monkeypatch
):
    source, calls = prepared_checkpoint
    export = prepared_models.YOLO.export

    def fail(self, **arguments):
        self.path.with_suffix(".onnx").write_bytes(b"partial")
        raise OSError("Disk write interrupted")

    monkeypatch.setattr(prepared_models.YOLO, "export", fail)
    cache = tmp_path / "cache"
    config = YoloConfig(model=str(source))
    with pytest.raises(OSError, match="interrupted"):
        prepare_onnx(config, OnnxConfig(), 1, InferenceOptions(), cache)
    assert list(cache.iterdir()) == []
    monkeypatch.setattr(prepared_models.YOLO, "export", export)
    assert prepare_onnx(config, OnnxConfig(), 1, InferenceOptions(), cache).is_file()
    assert len(calls) == 1


@pytest.mark.parametrize("half", [False, True])
def test_export_with_missing_input_is_rejected_without_publishing_cache(
    tmp_path, prepared_checkpoint, monkeypatch, half
):
    source, _ = prepared_checkpoint
    export = prepared_models.YOLO.export

    def broken_export(self, **arguments):
        output = export(self, **arguments)
        graph = onnx.load(output)
        graph.graph.node.append(
            onnx.helper.make_node("Identity", ["missing_input"], ["broken_output"])
        )
        onnx.save(graph, output)
        return output

    monkeypatch.setattr(prepared_models.YOLO, "export", broken_export)
    cache = tmp_path / "cache"
    with pytest.raises((onnx.checker.ValidationError, RuntimeError)):
        prepare_onnx(
            YoloConfig(model=str(source)),
            OnnxConfig(),
            1,
            InferenceOptions(half=half),
            cache,
        )
    assert list(cache.iterdir()) == []


def test_core_ml_package_is_reused_and_kept_apart_from_onnx_and_other_converters(
    tmp_path, prepared_checkpoint, monkeypatch
):
    source, calls = prepared_checkpoint
    monkeypatch.setattr(prepared_models, "version", lambda _name: "9.0")
    config = YoloConfig(model=str(source), imgsz=64)
    cache = tmp_path / "cache"
    first = prepare_core_ml(config, cache)
    assert prepare_core_ml(config, cache) == first
    assert first.name == "model.mlpackage"
    assert (first / "Manifest.json").is_file()
    assert not first.with_suffix(".pt").exists()
    assert calls == [
        {
            "format": "coreml",
            "batch": 1,
            "quantize": 16,
            "imgsz": 64,
            "nms": False,
            "max_det": 300,
        }
    ]
    assert prepare_onnx(config, OnnxConfig(), 1, InferenceOptions(), cache).parent != (
        first.parent
    )
    monkeypatch.setattr(prepared_models, "version", lambda _name: "9.1")
    assert prepare_core_ml(config, cache) != first
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("frame_shape", "imgsz", "expected"),
    [
        ((720, 1280), 640, (384, 640)),
        ((608, 1080), 640, (384, 640)),
        ((480, 640), 640, (480, 640)),
        ((640, 640), 640, (640, 640)),
        ((1280, 720), 640, (640, 384)),
        ((1080, 2560), 640, (288, 640)),
        ((1080, 1920), 1600, (928, 1600)),
        ((48, 64), 64, (64, 64)),
    ],
)
def test_core_ml_shape_matches_stride_aligned_letterbox_dimensions(
    frame_shape, imgsz, expected
):
    assert core_ml_shape(frame_shape, imgsz) == expected


def test_core_ml_rectangular_export_uses_distinct_cache_and_reuses_square_cache(
    tmp_path, prepared_checkpoint, monkeypatch
):
    source, calls = prepared_checkpoint
    monkeypatch.setattr(prepared_models, "version", lambda _name: "9.0")
    config = YoloConfig(model=str(source), imgsz=640)
    cache = tmp_path / "cache"
    square = prepare_core_ml(config, cache)
    assert prepare_core_ml(config, cache, imgsz=(640, 640)) == square
    wide = prepare_core_ml(config, cache, imgsz=(384, 640))
    assert wide != square
    assert prepare_core_ml(config, cache, imgsz=(384, 640)) == wide
    assert [call["imgsz"] for call in calls] == [640, [384, 640]]
