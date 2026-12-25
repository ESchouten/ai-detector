from pathlib import Path

import onnx
import pytest
import ultralytics

from aidetector.adapters.inference import conversion
from aidetector.adapters.inference.conversion import (
    checkpoint_names,
    core_ml_shape,
    to_core_ml,
    to_onnx,
)
from aidetector.application.ports import ignore_status
from aidetector.configuration.detectors import YoloConfig
from tests.support.onnx_model import write_detection_model


def as_onnx(
    config, models, *, batch=1, half=False, opset=20, report_status=ignore_status
):
    return to_onnx(config, batch, half, opset, models, report_status)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    source = tmp_path / "input.pt"
    source.write_bytes(b"checkpoint-one")
    calls = []

    class Model:
        names = {0: "cow"}

        def __init__(self, path, task):
            self.path = Path(path)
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

    monkeypatch.setattr(ultralytics, "YOLO", Model)
    monkeypatch.setattr(
        conversion,
        "run_helper",
        lambda task, *arguments, **_limits: task(*arguments),
    )
    return source, calls


def test_a_checkpoint_is_converted_once_and_left_as_it_is(
    checkpoint, prepared, tmp_path
):
    source, calls = checkpoint
    config = YoloConfig(model=str(source), imgsz=64)
    progress = []
    first = as_onnx(config, prepared, report_status=progress.append)
    assert [event.reason for event in progress] == ["converting_model"]
    assert as_onnx(config, prepared, report_status=progress.append) == first
    assert len(progress) == len(calls) == 1
    # Only the model itself is kept, and nothing appears beside the checkpoint.
    assert list(prepared.folder.glob("*")) == [first.parent]
    assert [path.name for path in first.parent.iterdir()] == ["model.onnx"]
    assert source.read_bytes() == b"checkpoint-one"
    assert not source.with_suffix(".onnx").exists()


def test_conversion_passes_the_onnx_format_and_settings_to_the_sdk(
    checkpoint, prepared
):
    source, calls = checkpoint
    config = YoloConfig(model=str(source), imgsz=128)
    as_onnx(config, prepared, batch=2, half=True, opset=19)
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


@pytest.mark.parametrize(
    "change", ["weights", "size", "batch", "precision", "opset", "task", "sdk"]
)
def test_changed_model_or_conversion_contract_never_reuses_an_incompatible_export(
    checkpoint, prepared, monkeypatch, change
):
    source, calls = checkpoint
    config = YoloConfig(model=str(source), imgsz=64)
    first = as_onnx(config, prepared)
    settings = {}
    if change == "weights":
        source.write_bytes(b"checkpoint-two")
    elif change == "size":
        config = config.model_copy(update={"imgsz": 128})
    elif change == "batch":
        settings["batch"] = 2
    elif change == "precision":
        settings["half"] = True
    elif change == "opset":
        settings["opset"] = 19
    elif change == "task":
        config = config.model_copy(update={"task": "segment"})
    else:
        real_version = conversion.version
        monkeypatch.setattr(
            conversion,
            "version",
            lambda name: (
                "future-version" if name == "ultralytics" else real_version(name)
            ),
        )
    second = as_onnx(config, prepared, **settings)
    assert first != second
    assert first.is_file() and second.is_file()
    assert len(calls) == 2


def test_interrupted_export_is_not_published_and_can_be_retried(
    checkpoint, prepared, monkeypatch
):
    source, calls = checkpoint
    export = ultralytics.YOLO.export

    def fail(self, **arguments):
        self.path.with_suffix(".onnx").write_bytes(b"partial")
        raise OSError("Disk write interrupted")

    monkeypatch.setattr(ultralytics.YOLO, "export", fail)
    config = YoloConfig(model=str(source))
    with pytest.raises(OSError, match="interrupted"):
        as_onnx(config, prepared)
    assert list(prepared.folder.iterdir()) == []
    monkeypatch.setattr(ultralytics.YOLO, "export", export)
    assert as_onnx(config, prepared).is_file()
    assert len(calls) == 1


@pytest.mark.parametrize("half", [False, True])
def test_export_with_missing_input_is_rejected_without_publishing_cache(
    checkpoint, prepared, monkeypatch, half
):
    source, _ = checkpoint
    export = ultralytics.YOLO.export

    def broken_export(self, **arguments):
        output = export(self, **arguments)
        graph = onnx.load(output)
        graph.graph.node.append(
            onnx.helper.make_node("Identity", ["missing_input"], ["broken_output"])
        )
        onnx.save(graph, output)
        return output

    monkeypatch.setattr(ultralytics.YOLO, "export", broken_export)
    with pytest.raises((onnx.checker.ValidationError, RuntimeError)):
        as_onnx(YoloConfig(model=str(source)), prepared, half=half)
    assert list(prepared.folder.iterdir()) == []


def test_core_ml_packages_are_kept_per_shape_and_converter(
    checkpoint, prepared, monkeypatch
):
    source, calls = checkpoint
    monkeypatch.setattr(conversion, "version", lambda _name: "9.0")
    config = YoloConfig(model=str(source), imgsz=64)

    def convert(shape):
        return to_core_ml(config, shape, prepared, ignore_status)

    first = convert((64, 64))
    assert convert((64, 64)) == first
    assert first.name == "model.mlpackage"
    assert (first / "Manifest.json").is_file()
    assert not first.with_suffix(".pt").exists()
    assert calls == [
        {
            "format": "coreml",
            "batch": 1,
            "quantize": 16,
            "imgsz": [64, 64],
            "nms": False,
            "max_det": 300,
        }
    ]
    assert convert((32, 64)) != first
    assert as_onnx(config, prepared).parent != first.parent
    monkeypatch.setattr(conversion, "version", lambda _name: "9.1")
    assert convert((64, 64)) != first
    assert len(calls) == 4


def test_checkpoint_names_are_cached_without_exporting(
    checkpoint, prepared, monkeypatch
):
    source, calls = checkpoint
    reads = []
    real_read = conversion.read_checkpoint_names

    def spy_helper(task, *arguments, **limits):
        if task is real_read:
            reads.append(arguments)
        return task(*arguments)

    monkeypatch.setattr(conversion, "run_helper", spy_helper)
    assert checkpoint_names(source, "detect", prepared) == {0: "cow"}
    assert checkpoint_names(source, "detect", prepared) == {0: "cow"}
    assert len(reads) == 1
    assert calls == []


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
