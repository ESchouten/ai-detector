import importlib.util
import json
import sys
from collections import OrderedDict, namedtuple
from contextlib import nullcontext
from importlib.machinery import ModuleSpec
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from threading import Event
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch
from ultralytics import YOLO
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.nn.backends.tensorrt import TensorRTBackend
from ultralytics.utils.export import engine as sdk

from aidetector import bootstrap
from aidetector.adapters.inference import runtime, tensorrt
from aidetector.adapters.inference.prepared_models import PreparedModels
from aidetector.adapters.inference.runtime import Runtime
from aidetector.adapters.inference.tensorrt import (
    ENGINE,
    INTEGRATED_BATCH_MAX,
    WORKSPACE,
    TensorRTSession,
    TensorRTWorkspace,
    build_and_test,
    build_and_test_onnx_engine,
    open_onnx_engine,
    prepare_engine,
    prepare_onnx_engine,
    shared_tensorrt_loading,
    wrap_tensorrt_backend,
)
from aidetector.adapters.inference.yolo import open_detector
from aidetector.application.ports import ignore_status
from aidetector.configuration.detectors import YoloConfig
from aidetector.configuration.settings import Config
from tests.support.individuals import READER_RULES, cow
from tests.support.onnx_model import write_embedding_model


def write_engine(path, height, width, max_batch, payload):
    """An engine of an ONNX model, behind what the session has to know of it."""
    header = json.dumps(
        {
            "input": {"name": "images", "shape": ["batch", 3, height, width]},
            "outputs": [{"name": "embedding", "shape": [-1, 3]}],
            "metadata": {"mean": "0.5,0.5,0.5", "std": "0.5,0.5,0.5"},
            "height": height,
            "width": width,
            "max_batch": max_batch,
        }
    ).encode("utf-8")
    path.write_bytes(
        len(header).to_bytes(4, byteorder="little", signed=True) + header + payload
    )


class FakeContext:
    """TensorRT's context of an engine that takes batches up to this shape and
    gives `outputs` numbers for each picture. It computes nothing."""

    def __init__(self, shape=(1, 3, 8, 8), outputs=0):
        self.shape = shape
        self.largest = shape[0]
        self.outputs = outputs
        self.bound = []

    # TensorRT 10+ Python bindings expose `set_device_memory(ptr, size)`
    # (dropping the C++ `_v2` suffix) and return None.
    def set_device_memory(self, ptr, size):
        self.bound.append((ptr, size))

    def set_input_shape(self, _name, shape):
        self.shape = tuple(shape)
        return shape[0] <= self.largest

    def get_tensor_shape(self, name):
        return self.shape if name == "images" else (self.shape[0], self.outputs)

    def execute_v2(self, _ptrs):
        return True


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
    state = SimpleNamespace(
        source=source, gpu=gpu, built=[], built_onnx=[], started=Event()
    )

    def build(task, checkpoint, *arguments, timeout, stop):
        if task is build_and_test:
            state.built.append(arguments)
            state.started.set()
            copy = Path(checkpoint)
            # The SDK exports to ONNX on the way.
            copy.with_suffix(".onnx").write_bytes(b"graph")
            copy.with_suffix(".engine").write_bytes(b"engine-from-" + copy.read_bytes())
        elif task is build_and_test_onnx_engine:
            output, height, width, max_batch, half = arguments
            state.built_onnx.append(
                (Path(checkpoint).name, height, width, max_batch, half)
            )
            state.started.set()
            write_engine(Path(output), height, width, max_batch, b"onnx-engine")
        else:
            raise AssertionError(f"unexpected helper task {task}")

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
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(tensorrt, "version", missing)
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

    onnx_started = []
    monkeypatch.setattr(
        "aidetector.adapters.inference.runtime.onnx_sessions",
        lambda *a, **kw: onnx_started.append(True),
    )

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
    assert builder.built_onnx == [("likeness.onnx", 32, 32, 1, True)]
    # All accelerator ONNX models now have prepared TensorRT engines, so
    # onnxruntime's CUDA provider never needs to load alongside TensorRT.
    assert onnx_started == []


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

    builder_config = MagicMock(max_aux_streams=4)

    class Builder:
        def __init__(self, _logger=None):
            pass

        def create_builder_config(self):
            return builder_config

        def create_optimization_profile(self):
            return Profile()

        def build_serialized_network(self, *_args):
            return b"engine"

        def create_network(self, *_args):
            return network

    # The SDK builds with a TensorRT that needs no graphics card.
    shapes, trt = (
        [],
        MagicMock(
            __spec__=ModuleSpec("tensorrt", None),
            __version__="10.16.1",
            IOptimizationProfile=Profile,
            Builder=Builder,
        ),
    )
    network = MagicMock(num_inputs=1, num_outputs=0, num_layers=0)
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

    assert shapes == [("images", (1, 3, 32, 32), (3, 3, 384, 640), (3, 3, 640, 640))]
    assert builder_config.max_aux_streams == 0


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


def test_shared_tensorrt_workspace_reuses_buffer_and_grows_on_demand(monkeypatch):
    class FakeEngine:
        def __init__(self, mem_size):
            self.device_memory_size_v2 = mem_size

        def create_execution_context(self):
            raise AssertionError(
                "should use create_execution_context_without_device_memory"
            )

        def create_execution_context_without_device_memory(self):
            return FakeContext()

    fake_trt = SimpleNamespace(ICudaEngine=FakeEngine)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    WORKSPACE.release()
    try:
        with shared_tensorrt_loading() as shared_contexts:
            first = FakeEngine(4096).create_execution_context()
            second = FakeEngine(2048).create_execution_context()
            third = FakeEngine(16384).create_execution_context()
        # First and second share the exact same activation pointer and allocation.
        assert first.bound == second.bound
        assert first.bound[0][1] == 4096
        # Third needs more scratch and grows the shared buffer.
        assert third.bound[0][1] == 16384
        assert shared_contexts[id(first)][0] == 4096
        assert shared_contexts[id(second)][0] == 2048
        assert shared_contexts[id(third)][0] == 16384
        assert shared_contexts[id(third)][1] > shared_contexts[id(first)][1]
    finally:
        WORKSPACE.release()


def test_bind_device_memory_supports_all_tensorrt_api_shapes():
    class Trt10Context:
        def __init__(self):
            self.args = None

        def set_device_memory(self, ptr, size):
            self.args = (ptr, size)

    class TrtLegacyMethodContext:
        def __init__(self):
            self.ptr = None

        def set_device_memory(self, ptr):
            self.ptr = ptr

    class TrtV2Context:
        def __init__(self):
            self.args = None

        def set_device_memory_v2(self, ptr, size):
            self.args = (ptr, size)

    class WriteOnlyPropertyContext:
        def __init__(self):
            self.stored = None

        def _set_device_memory(self, ptr):
            self.stored = ptr

        # Matches pybind11 write-only `IExecutionContext.device_memory`, where
        # `hasattr(ctx, "device_memory")` is False.
        device_memory = property(None, _set_device_memory)

    class UnsupportedContext:
        pass

    trt10 = Trt10Context()
    assert tensorrt._bind_device_memory(trt10, 111, 4096) is True
    assert trt10.args == (111, 4096)

    legacy = TrtLegacyMethodContext()
    assert tensorrt._bind_device_memory(legacy, 222, 4096) is True
    assert legacy.ptr == 222

    v2 = TrtV2Context()
    assert tensorrt._bind_device_memory(v2, 333, 4096) is True
    assert v2.args == (333, 4096)

    write_only = WriteOnlyPropertyContext()
    assert hasattr(write_only, "device_memory") is False
    assert tensorrt._bind_device_memory(write_only, 444, 4096) is True
    assert write_only.stored == 444

    unsupported = UnsupportedContext()
    assert tensorrt._bind_device_memory(unsupported, 555, 4096) is False
    assert not hasattr(unsupported, "device_memory")


def test_shared_tensorrt_loading_falls_back_without_recursion_and_skips_rebind(
    monkeypatch, caplog
):
    fallback_calls = []

    class PrivateContext:
        def __init__(self):
            self.executed = 0

        def execute_v2(self, _ptrs):
            self.executed += 1
            return True

    class UnsupportedUserManagedContext:
        pass

    class FakeEngine:
        device_memory_size_v2 = 4096

        def create_execution_context(self):
            fallback_calls.append(self)
            return PrivateContext()

        def create_execution_context_without_device_memory(self):
            return UnsupportedUserManagedContext()

    fake_trt = SimpleNamespace(ICudaEngine=FakeEngine)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    WORKSPACE.release()
    try:
        with shared_tensorrt_loading() as shared_contexts:
            engine = FakeEngine()
            ctx = engine.create_execution_context()
        assert len(fallback_calls) == 1
        assert isinstance(ctx, PrivateContext)
        assert shared_contexts[id(ctx)] == (0, -1)
        assert "falling back to private activation scratch" in caplog.text

        Binding = namedtuple("Binding", ("name", "dtype", "shape", "data"))
        bindings = OrderedDict(
            [
                (
                    "images",
                    Binding(
                        "images",
                        np.float32,
                        (1, 3, 4, 4),
                        torch.empty((1, 3, 4, 4), dtype=torch.float32),
                    ),
                ),
                (
                    "output0",
                    Binding(
                        "output0",
                        np.float32,
                        (1, 2),
                        torch.empty((1, 2), dtype=torch.float32),
                    ),
                ),
            ]
        )
        backend = SimpleNamespace(
            model=engine,
            context=ctx,
            device=torch.device("cpu"),
            is_trt10=True,
            dynamic=False,
            graph=None,
            input="images",
            input_names=["images"],
            output_names=["output0"],
            bindings=bindings,
            metadata={},
        )
        bind_calls = []
        monkeypatch.setattr(
            tensorrt,
            "_bind_device_memory",
            lambda *args: bind_calls.append(args) or True,
        )
        backend.forward = MethodType(TensorRTBackend.forward, backend)
        wrap_tensorrt_backend(backend, shared_contexts=shared_contexts)
        backend.forward(torch.zeros((1, 3, 4, 4), dtype=torch.float32))
        assert ctx.executed == 1
        assert bind_calls == []
    finally:
        WORKSPACE.release()


def test_shared_tensorrt_loading_supports_user_managed_strategy_and_none_error(
    monkeypatch,
):
    strategy = SimpleNamespace(USER_MANAGED="user-managed")

    class FakeContext:
        def __init__(self):
            self.bound = None

        def set_device_memory(self, ptr, size):
            self.bound = (ptr, size)

    class StrategyEngine:
        device_memory_size_v2 = 8192

        def __init__(self, *, fail=False):
            self._fail = fail
            self.calls = []

        def create_execution_context(self, alloc_strategy=None):
            self.calls.append(alloc_strategy)
            if self._fail:
                return None
            return FakeContext()

    fake_trt = SimpleNamespace(
        ICudaEngine=StrategyEngine,
        ExecutionContextAllocationStrategy=strategy,
    )
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    WORKSPACE.release()
    try:
        with shared_tensorrt_loading() as shared_contexts:
            engine = StrategyEngine()
            ctx = engine.create_execution_context()
            assert engine.calls == ["user-managed"]
            assert ctx.bound is not None and ctx.bound[1] == 8192
            assert shared_contexts[id(ctx)][0] == 8192

            broken = StrategyEngine(fail=True)
            with pytest.raises(
                RuntimeError, match="could not create an execution context"
            ):
                broken.create_execution_context()
    finally:
        WORKSPACE.release()


def test_integrated_gpu_caps_engine_batch_and_runner_chunks_larger_batches(
    builder, prepared
):
    builder.gpu.is_integrated = True
    config = YoloConfig(model=str(builder.source), imgsz=64)
    folder = prepare_engine(config, 7, on_cuda(prepared, half=True), ignore_status)
    assert folder is not None
    [(_, arguments)] = builder.built
    assert arguments["batch"] == INTEGRATED_BATCH_MAX

    Binding = namedtuple("Binding", ("name", "dtype", "shape", "data"))
    executed_batches = []
    bindings = OrderedDict(
        [
            (
                "images",
                Binding(
                    "images",
                    np.float32,
                    (4, 3, 8, 8),
                    torch.empty((4, 3, 8, 8), dtype=torch.float32),
                ),
            ),
            (
                "output0",
                Binding(
                    "output0",
                    np.float32,
                    (4, 2),
                    torch.empty((4, 2), dtype=torch.float32),
                ),
            ),
        ]
    )

    context = FakeContext((4, 3, 8, 8), 2)

    def execute(_ptrs):
        executed_batches.append(context.shape[0])
        # Output each image's mean value twice.
        vals = bindings["images"].data.mean(dim=(1, 2, 3))
        bindings["output0"].data.copy_(vals[:, None].expand(-1, 2))
        return True

    context.execute_v2 = execute
    backend = SimpleNamespace(
        model=SimpleNamespace(device_memory_size_v2=1024),
        context=context,
        device=torch.device("cpu"),
        is_trt10=True,
        dynamic=True,
        graph=None,
        input="images",
        input_names=["images"],
        output_names=["output0"],
        bindings=bindings,
        metadata={},
    )
    WORKSPACE.release()
    try:
        backend.forward = MethodType(TensorRTBackend.forward, backend)
        wrap_tensorrt_backend(backend)
        batch = torch.arange(7, dtype=torch.float32).view(7, 1, 1, 1).expand(7, 3, 8, 8)
        [out] = backend.forward(batch)
        assert executed_batches == [4, 3]
        assert out.shape == (7, 2)
        assert torch.allclose(out[:, 0], torch.arange(7, dtype=torch.float32))
        assert context.bound
        backend._aidetector_release()
        assert backend.context is None
    finally:
        WORKSPACE.release()


@pytest.mark.parametrize("batches", [(2, 1, 2), (1, 2, 1)])
def test_an_engine_of_the_sdk_takes_the_shape_it_was_tuned_for_and_others(
    monkeypatch, batches
):
    """Whichever comes first: the SDK opens an engine in the shape it was tuned for."""
    tuned = (2, 3, 384, 640)
    context = FakeContext(tuned, 4)
    ran = []
    context.execute_v2 = lambda _addresses: ran.append(context.shape) or True
    engine = SimpleNamespace(
        device_memory_size_v2=1024,
        num_io_tensors=2,
        get_tensor_name=("images", "output0").__getitem__,
        get_tensor_dtype=lambda _name: np.float16,
        get_tensor_mode=lambda name: "input" if name == "images" else "output",
        get_tensor_shape=lambda _name: (-1, 3, -1, -1),
        get_tensor_profile_shape=lambda *_: [(1, 3, 32, 32), tuned, (2, 3, 640, 640)],
        create_execution_context=lambda: context,
    )
    trt = SimpleNamespace(
        __spec__=ModuleSpec("tensorrt", None),
        __version__="10.16.1",
        Runtime=lambda _logger: SimpleNamespace(
            deserialize_cuda_engine=lambda _content: engine
        ),
        TensorIOMode=SimpleNamespace(INPUT="input"),
        nptype=lambda dtype: dtype,
    )
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setattr(sdk, "get_tensorrt_logger", lambda: None)
    # The SDK takes no processor for it. Tensors on "meta" have a shape alone.
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    backend = TensorRTBackend(b"engine", torch.device("meta"), fp16=True)
    WORKSPACE.release()
    try:
        wrap_tensorrt_backend(backend)
        for count in batches:
            pictures = torch.empty(
                (count, *tuned[1:]), dtype=torch.half, device=backend.device
            )
            [found] = backend.forward(pictures)
            assert found.shape == (count, 4)
        assert ran == [(count, *tuned[1:]) for count in batches]
    finally:
        WORKSPACE.release()


class _FakeTensorIOMode:
    INPUT = 1
    OUTPUT = 2


class _FakeTrtEngine:
    device_memory_size_v2 = 2048
    num_io_tensors = 2

    def get_tensor_name(self, i):
        return ("images", "embedding")[i]

    def get_tensor_dtype(self, _name):
        return np.float32

    def get_tensor_mode(self, name):
        return _FakeTensorIOMode.INPUT if name == "images" else _FakeTensorIOMode.OUTPUT

    def get_tensor_shape(self, name):
        return (-1, 3, 224, 224) if name == "images" else (-1, 3)

    def create_execution_context_without_device_memory(self):
        return FakeContext((2, 3, 224, 224), 3)


class _FakeTrtLogger:
    WARNING = 0

    def __init__(self, _level):
        pass


def _fake_tensorrt_module():
    class FakeRuntime:
        def __init__(self, _logger):
            pass

        def deserialize_cuda_engine(self, payload):
            return _FakeTrtEngine() if payload == b"serialized" else None

    return SimpleNamespace(
        Logger=_FakeTrtLogger,
        Runtime=FakeRuntime,
        TensorIOMode=_FakeTensorIOMode,
        nptype=lambda dt: dt,
    )


def test_onnx_embedding_tensorrt_session_runs_uint8_and_chunks_batches(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "tensorrt", _fake_tensorrt_module())

    engine_file = tmp_path / ENGINE
    write_engine(engine_file, 224, 224, 2, b"serialized")
    pool = TensorRTWorkspace()
    session = TensorRTSession(engine_file, pool)
    seen_inputs = []

    def capture_execute(_ptrs):
        inp = session._bindings["images"]
        seen_inputs.append(inp.clone())
        # Channel means as the 3-dim embedding.
        session._bindings["embedding"].copy_(inp.mean(dim=(2, 3)))
        return True

    session._context.execute_v2 = capture_execute
    try:
        assert session._needed_mem == 2048
        assert [size for _, size in session._context.bound] == [2048]
        assert session.get_providers() == ["TensorRT"]
        assert session.get_modelmeta().custom_metadata_map["mean"] == "0.5,0.5,0.5"
        # 3 BGR pictures chunked into max_batch=2 (2 + 1), BGR -> RGB normalised on device.
        bgr = np.stack(
            [
                np.full((224, 224, 3), (0, 128, 255), np.uint8),
                np.full((224, 224, 3), (255, 0, 0), np.uint8),
                np.full((224, 224, 3), (0, 255, 0), np.uint8),
            ]
        )
        mean = np.array([0.5, 0.5, 0.5], np.float32)
        std = np.array([0.5, 0.5, 0.5], np.float32)
        [out] = session.run_uint8(["embedding"], bgr, mean, std)
        assert [t.shape[0] for t in seen_inputs] == [2, 1]
        expected = np.array(
            [
                [(255 / 255 - 0.5) / 0.5, (128 / 255 - 0.5) / 0.5, (0 - 0.5) / 0.5],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, -1.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(out, expected, atol=1e-5)
    finally:
        session.close()
        pool.release()


def test_a_damaged_onnx_model_gets_no_engine_and_does_not_stop_the_detector(
    tmp_path, builder, prepared, caplog
):
    model_path = tmp_path / "embed.onnx"
    model_path.write_bytes(b"cut short")
    assert (
        prepare_onnx_engine(
            str(model_path), 224, 4, on_cuda(prepared, half=True), ignore_status
        )
        is None
    )
    assert "The file is not an ONNX model" in caplog.text


def test_open_onnx_engine_rejects_broken_engine(
    tmp_path, builder, prepared, monkeypatch
):
    builder.gpu.is_integrated = True
    model_path = tmp_path / "embed.onnx"
    write_embedding_model(model_path)
    assert prepare_onnx_engine(
        str(model_path), 224, 4, on_cuda(prepared, half=True), ignore_status
    )
    # Without a working TensorRT runtime, open_onnx_engine rejects the folder and returns None.
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    assert (
        open_onnx_engine(
            str(model_path), 224, 4, on_cuda(prepared, half=True), ignore_status
        )
        is None
    )
