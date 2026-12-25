import importlib.util
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch
from ultralytics import YOLO
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils.export import engine as sdk

from aidetector import bootstrap
from aidetector.adapters.inference import runtime, tensorrt
from aidetector.adapters.inference.prepared_models import PreparedModels
from aidetector.adapters.inference.runtime import Runtime
from aidetector.adapters.inference.tensorrt import (
    ENGINE,
    build_and_test,
    prepare_engine,
)
from aidetector.adapters.inference.yolo import open_detector
from aidetector.application.ports import ignore_status
from aidetector.configuration.detectors import YoloConfig
from aidetector.configuration.settings import Config
from tests.support.individuals import READER_RULES, cow
from tests.support.onnx_model import write_embedding_model


@pytest.fixture
def builder(tmp_path, monkeypatch):
    """A computer with an NVIDIA card, whose helper builds an engine at once."""
    source = tmp_path / "input.pt"
    source.write_bytes(b"checkpoint")
    gpu = SimpleNamespace(
        name="RTX fixture", major=8, minor=6, total_memory=8 << 30, is_integrated=False
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _index: gpu)
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(tensorrt, "version", lambda _name: "1.0")
    monkeypatch.setenv("AI_DETECTOR_NVIDIA_DRIVER", "580.88")
    state = SimpleNamespace(source=source, gpu=gpu, built=[], started=Event())

    def build(task, checkpoint, *arguments, timeout, stop):
        assert task is build_and_test
        state.built.append(arguments)
        state.started.set()
        copy = Path(checkpoint)
        # The SDK exports to ONNX on the way.
        copy.with_suffix(".onnx").write_bytes(b"graph")
        copy.with_suffix(".engine").write_bytes(b"engine-from-" + copy.read_bytes())

    monkeypatch.setattr(tensorrt, "run_helper", build)
    return state


def on_cuda(models, *, half=False):
    return Runtime("torch", half, 20, models, tensorrt=True)


def test_an_engine_is_built_from_a_copy_and_kept_alone(builder, prepared):
    builder.gpu.is_integrated = True
    config = YoloConfig(model=str(builder.source), imgsz=64)
    progress = []
    for _ in range(2):
        folder = prepare_engine(
            config, 3, on_cuda(prepared, half=True), progress.append
        )
        assert [path.name for path in folder.iterdir()] == [ENGINE]
        assert (folder / ENGINE).read_bytes() == b"engine-from-checkpoint"
    [(task, arguments)] = builder.built
    assert task == "detect"
    assert (
        arguments.items()
        >= {
            "format": "engine",
            "batch": 3,
            "imgsz": 64,
            "quantize": 16,
            "device": 0,
        }.items()
    )
    assert builder.source.read_bytes() == b"checkpoint"
    # A shared-memory GPU builds before monitoring, which takes minutes once.
    assert [event.reason for event in progress] == ["building_engine"]


def test_another_graphics_card_builds_beside_monitoring_without_saying_so(
    builder, prepared
):
    config = YoloConfig(model=str(builder.source))
    assert prepare_engine(config, 1, on_cuda(prepared), pytest.fail) is None
    assert builder.built == []
    prepared.start()
    assert builder.started.wait(10)
    prepared.close()
    assert prepare_engine(config, 1, on_cuda(prepared), pytest.fail) is not None


@pytest.mark.parametrize(
    "change", ["weights", "size", "batch", "precision", "gpu", "driver", "runtime"]
)
def test_an_engine_is_only_for_its_weights_settings_card_and_libraries(
    builder, prepared, monkeypatch, change
):
    builder.gpu.is_integrated = True
    config, batch, half = YoloConfig(model=str(builder.source), imgsz=64), 1, True
    first = prepare_engine(config, batch, on_cuda(prepared, half=half), ignore_status)
    if change == "weights":
        builder.source.write_bytes(b"new checkpoint")
    elif change == "size":
        config = config.model_copy(update={"imgsz": 128})
    elif change == "batch":
        batch = 2
    elif change == "precision":
        half = False
    elif change == "gpu":
        builder.gpu.name = "another GPU"
    elif change == "driver":
        monkeypatch.setenv("AI_DETECTOR_NVIDIA_DRIVER", "581.00")
    else:
        monkeypatch.setattr(tensorrt, "version", lambda _name: "2.0")
    second = prepare_engine(config, batch, on_cuda(prepared, half=half), ignore_status)
    assert second != first
    assert len(builder.built) == 2


def test_pytorch_runs_the_checkpoint_where_tensorrt_is_not_installed(
    builder, prepared, monkeypatch
):
    monkeypatch.undo()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _index: builder.gpu)
    assert importlib.util.find_spec("tensorrt") is None
    config = YoloConfig(model=str(builder.source))
    assert prepare_engine(config, 1, on_cuda(prepared), pytest.fail) is None


def test_an_engine_that_does_not_open_leaves_the_checkpoint_to_pytorch(
    builder, prepared, monkeypatch, caplog
):
    builder.gpu.is_integrated = True
    YOLO("yolo26n.yaml").save(builder.source)
    setup_model = BasePredictor.setup_model

    def setup(self, model=None, verbose=True):
        if isinstance(model, str) and model.endswith(".engine"):
            raise RuntimeError("TensorRT could not deserialize this engine")
        return setup_model(self, model, verbose)

    monkeypatch.setattr(BasePredictor, "setup_model", setup)
    config = YoloConfig(model=str(builder.source), imgsz=64)
    for _ in range(2):
        with open_detector(config, ("camera",), on_cuda(prepared)) as detector:
            [model] = detector.model.models.values()
            assert model.predictor.model.format == "pt"
    assert "could not deserialize" in caplog.text
    assert len(builder.built) == 1


def monitoring(tmp_path, monkeypatch, builder, sizes, gpu):
    monkeypatch.setattr(bootstrap, "TYPE", "cuda")
    monkeypatch.setattr(runtime, "nvidia_gpu", lambda: gpu)
    YOLO("yolo26n.yaml").save(builder.source)
    assert cv2.imwrite(str(tmp_path / "input.png"), np.zeros((64, 64, 3), np.uint8))
    return Config.model_validate(
        {
            "cameras": {"barn": {"source": "input.png"}},
            "detectors": {
                f"detector-{size}": {
                    "cameras": {"barn": {}},
                    "yolo": {"model": str(builder.source), "imgsz": size},
                }
                for size in sizes
            },
        }
    )


def test_monitoring_opens_every_detector_before_it_prepares_faster_models(
    tmp_path, builder, monkeypatch
):
    config = monitoring(tmp_path, monkeypatch, builder, sizes=(64, 96), gpu=True)
    kinds, completed = [], Event()

    def report(event):
        if event.kind == "ready":
            assert builder.built == []
        if event.kind == "models_ready":
            completed.set()
        if event.kind == "frame":
            assert completed.wait(10)
        kinds.append((event.kind, event.detector))

    results = bootstrap.run_application(
        config, tmp_path, tmp_path, report_status=report, prefer_tensorrt=True
    )
    assert len(results) == 2
    assert {("inference", "detector-64"), ("inference", "detector-96")} <= set(kinds)
    ready = kinds.index(("ready", None))
    assert not [kind for kind, _ in kinds[ready:] if kind == "preparing"]
    assert len(builder.built) == 2
    assert len(list((tmp_path / "models" / "prepared").glob(f"*/{ENGINE}"))) == 2


def test_on_a_jetson_every_engine_is_built_before_the_first_model_opens(
    tmp_path, builder, monkeypatch
):
    builder.gpu.is_integrated = True
    config = monitoring(tmp_path, monkeypatch, builder, sizes=(64, 96), gpu=True)
    write_embedding_model(tmp_path / "likeness.onnx")
    reader = READER_RULES | {"finder": str(builder.source), "reader": "read.onnx"}
    (tmp_path / "read.onnx").touch()
    settings = config.model_dump(exclude_unset=True)
    settings["cameras"]["barn"]["readers"] = ["ear-tag"]
    settings["detectors"]["detector-64"]["yolo"] |= {
        "tracking": True,
        "task": "segment",
    }
    settings["individuals"] = {
        "cow": cow(
            model=None,
            pictures={"model": "likeness.onnx"},
            readers={"ear-tag": reader},
        )
    }

    def report(event):
        if event.reason == "opening_model":
            raise LookupError

    with pytest.raises(LookupError):
        bootstrap.run_application(
            Config.model_validate(settings),
            tmp_path,
            tmp_path,
            report_status=report,
            prefer_tensorrt=True,
        )
    assert [(task, arguments["imgsz"]) for task, arguments in builder.built] == [
        ("segment", 64),
        ("detect", 96),
        ("obb", 1600),
    ]


def test_a_tensorrt_preference_without_a_gpu_detects_through_onnx_runtime(
    tmp_path, builder, monkeypatch, caplog
):
    config = monitoring(tmp_path, monkeypatch, builder, sizes=(64,), gpu=False)
    [_] = bootstrap.run_application(config, tmp_path, tmp_path, prefer_tensorrt=True)
    assert builder.built == []
    assert "No NVIDIA GPU is available" in caplog.text
    assert list((tmp_path / "models" / "prepared").glob("*/model.onnx"))


def test_an_engine_takes_pictures_no_larger_than_was_asked(tmp_path, monkeypatch):
    class Profile:
        def set_shape(self, name, min, opt, max):
            shapes.append((name, min, opt, max))

    # The SDK builds with a TensorRT that needs no graphics card.
    shapes, trt = [], MagicMock(__version__="10.16.1", IOptimizationProfile=Profile)
    trt.Builder().create_optimization_profile.return_value = Profile()
    trt.Builder().build_serialized_network.return_value = b"engine"
    network = trt.Builder().create_network()
    network.num_inputs, network.num_outputs, network.num_layers = 1, 0, 0
    network.get_input.return_value.name = "images"
    network.get_input.return_value.shape = (-1, 3, -1, -1)
    write_embedding_model(tmp_path / "model.onnx")

    class Model:
        def __init__(self, path, task):
            pass

        def export(self, imgsz, batch):
            monkeypatch.setitem(sys.modules, "tensorrt", trt)
            return sdk.onnx2engine(
                str(tmp_path / "model.onnx"), dynamic=True, shape=(batch, 3, 640, 640)
            )

    monkeypatch.setattr(tensorrt, "YOLO", Model)
    monkeypatch.setattr(tensorrt, "_test", lambda *_: None)
    monkeypatch.setattr(sdk, "onnx2engine", sdk.onnx2engine)
    build_and_test("model.pt", "detect", {"imgsz": 640, "batch": 3})

    largest = (3, 3, 640, 640)
    assert shapes == [("images", (1, 3, 32, 32), largest, largest)]


@pytest.mark.parametrize("task", ["detect", "obb"])
@pytest.mark.parametrize("invalid", [False, True])
def test_a_built_engine_is_tested_with_every_shape_and_must_give_real_numbers(
    tmp_path, monkeypatch, invalid, task
):
    predictions, exports = [], []

    class Model:
        def __init__(self, path, task):
            self.path = Path(path)

        def export(self, **arguments):
            exports.append(arguments)
            return self.path.with_suffix(".engine")

        def predict(self, images, **arguments):
            predictions.append((len(images), images[0].shape, arguments["device"]))
            score = float("nan") if invalid else 0.5
            # A text detector's boxes are turned: a middle, a size and an angle.
            found = (
                {"boxes": torch.tensor([[0, 0, 1, 1, score, 0]])}
                if task == "detect"
                else {"obb": torch.tensor([[1, 1, 2, 1, 0.3, score, 0]])}
            )
            return [
                Results(image, path=str(self.path), names={0: "cow"}, **found)
                for image in images
            ]

    monkeypatch.setattr(tensorrt, "YOLO", Model)
    monkeypatch.setattr(sdk, "onnx2engine", sdk.onnx2engine)
    arguments = {"imgsz": 64, "batch": 3, "format": "engine", "device": 0}
    if invalid:
        with pytest.raises(RuntimeError, match="invalid results"):
            build_and_test(str(tmp_path / "model.pt"), task, arguments)
    else:
        build_and_test(str(tmp_path / "model.pt"), task, arguments)
        assert exports == [arguments]
        assert predictions == [
            (1, (32, 64, 3), 0),
            (1, (64, 64, 3), 0),
            (3, (32, 64, 3), 0),
            (3, (64, 64, 3), 0),
        ]


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("tensorrt") is None,
    reason="Requires CUDA and the downloaded TensorRT runtime",
)
def test_real_sdk_builds_and_runs_a_dynamic_engine_in_a_helper(tmp_path):
    checkpoint = tmp_path / "fixture.pt"
    YOLO("yolo26n.yaml").save(checkpoint)
    built = Event()
    models = PreparedModels(tmp_path / "prepared", lambda event: built.set())
    config = YoloConfig(model=str(checkpoint), imgsz=64)
    prepare_engine(config, 2, on_cuda(models, half=True), ignore_status)
    models.start()
    assert built.wait(600)
    folder = prepare_engine(config, 2, on_cuda(models, half=True), ignore_status)
    model = YOLO(str(folder / ENGINE))
    for shape in ((32, 64), (64, 32), (64, 64)):
        pictures = [np.zeros((*shape, 3), np.uint8)] * 2
        results = model.predict(pictures, imgsz=64, device=0, verbose=False)
        assert len(results) == 2
        assert all(
            np.isfinite(result.boxes.cpu().numpy().data).all() for result in results
        )
