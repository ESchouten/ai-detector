"""Build and run TensorRT engines of checkpoints and ONNX models for this GPU.

Engines take minutes to build and are much faster than PyTorch or ONNX Runtime.
All TensorRT engines in one process share a single GPU activation scratch pool
and replay per-shape CUDA graphs to minimise unified-memory footprint and CPU
kernel-launch overhead on Jetsons.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.engine.results import Results

from aidetector.adapters.inference.compiled_models import picture_heights
from aidetector.adapters.inference.conversion import Checkpoint, onnx_arguments
from aidetector.adapters.inference.half_precision import convert as to_half_precision
from aidetector.adapters.inference.helper import run_helper
from aidetector.adapters.inference.model_assets import ultralytics_path
from aidetector.adapters.inference.prepared_models import content_key
from aidetector.adapters.inference.runtime import Runtime, cuda_libraries
from aidetector.application.ports import ReportStatus, StatusEvent

logger = logging.getLogger(__name__)
BUILD_TIMEOUT = 1800.0
ENGINE = "model.engine"
# The wheels for Windows carry their CUDA version, unlike JetPack's package.
PACKAGE = "tensorrt-cu13" if sys.platform == "win32" else "tensorrt"
# Integrated GPUs (Jetsons) share unified RAM and have few SMs: capping engine
# batch cuts activation and I/O binding memory nearly in half while larger
# camera counts split into chunks transparently.
INTEGRATED_BATCH_MAX = 4
# Hot input shapes kept as captured CUDA graphs per dynamic engine (e.g. a
# 7-camera integrated detector chunked into batch 4 and batch 3).
GRAPH_SHAPES_MAX = 2


class TensorRTWorkspace:
    """One shared CUDA activation scratch buffer and stream for every TensorRT
    engine in this process.

    TensorRT's execution context memory is only used during a forward pass, not
    by I/O tensors. Sharing one buffer of ``max(device_memory_size_v2)`` across
    all engines avoids duplicating hundreds of megabytes per model on unified
    memory devices such as Jetsons.
    """

    def __init__(self) -> None:
        self.lock = Lock()
        self._buffer: torch.Tensor | None = None
        self._device: torch.device | None = None
        self._stream: Any = None
        self._generation = 0

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def stream(self) -> Any:
        return self._stream

    def reserve(self, size: int, device: torch.device) -> tuple[int, int, int]:
        """Ensure the shared buffer holds at least `size` bytes on `device`."""
        with self.lock:
            return self._reserve_locked(size, device)

    def _reserve_locked(self, size: int, device: torch.device) -> tuple[int, int, int]:
        needed = max(size, 1)
        if (
            self._buffer is None
            or self._buffer.numel() < needed
            or self._device != device
        ):
            if self._buffer is not None:
                self._buffer = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            self._buffer = torch.empty(needed, dtype=torch.uint8, device=device)
            self._device = device
            self._generation += 1
        if self._stream is None and device.type == "cuda":
            self._stream = torch.cuda.Stream(device)
        return (
            int(self._buffer.data_ptr()),
            int(self._buffer.numel()),
            self._generation,
        )

    def pointer_and_size(self, size: int, device: torch.device) -> tuple[int, int, int]:
        """Must be called with `self.lock` held."""
        return self._reserve_locked(size, device)

    def release(self) -> None:
        with self.lock:
            self._buffer = None
            self._device = None
            self._stream = None
            self._generation += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_WORKSPACE = TensorRTWorkspace()


def workspace() -> TensorRTWorkspace:
    return _WORKSPACE


def reset_workspace() -> None:
    _WORKSPACE.release()


def _engine_device_memory_size(engine: Any) -> int:
    size = getattr(engine, "device_memory_size_v2", None)
    if size is None:
        size = getattr(engine, "device_memory_size", 0)
    return int(size or 0)


def _bind_device_memory(context: Any, ptr: int, size: int) -> bool:
    if hasattr(context, "set_device_memory"):
        try:
            result = context.set_device_memory(ptr, size)
        except TypeError:
            result = context.set_device_memory(ptr)
        return result is not False
    if hasattr(context, "set_device_memory_v2"):
        result = context.set_device_memory_v2(ptr, size)
        return result is not False
    if hasattr(type(context), "device_memory"):
        try:
            context.device_memory = ptr
        except AttributeError:
            return False
        return True
    return False


def _create_user_managed_context(
    engine: Any,
    trt: Any | None = None,
    fallback: Callable[..., Any] | None = None,
) -> Any | None:
    if hasattr(engine, "create_execution_context_without_device_memory"):
        return engine.create_execution_context_without_device_memory()
    strategy_enum = getattr(trt, "ExecutionContextAllocationStrategy", None)
    user_managed = getattr(strategy_enum, "USER_MANAGED", None)
    if user_managed is not None:
        if fallback is not None:
            return fallback(engine, user_managed)
        return engine.create_execution_context(user_managed)
    return None


def _create_shared_context(
    engine: Any,
    device: torch.device,
    pool: TensorRTWorkspace,
    *,
    trt: Any | None = None,
    fallback: Callable[..., Any] | None = None,
) -> tuple[Any, int, int]:
    """Create a TensorRT execution context backed by the shared workspace."""
    needed = _engine_device_memory_size(engine)
    context = _create_user_managed_context(engine, trt=trt, fallback=fallback)
    if context is not None:
        ptr, allocated, generation = pool.reserve(needed, device)
        if _bind_device_memory(context, ptr, allocated):
            logger.debug(
                "TensorRT context bound to shared workspace (%.1f MiB needed, %.1f MiB allocated)",
                needed / (1024 * 1024),
                allocated / (1024 * 1024),
            )
            return context, needed, generation
        logger.warning(
            "TensorRT execution context does not accept shared device memory; "
            "falling back to private activation scratch"
        )
    context = (
        fallback(engine) if fallback is not None else engine.create_execution_context()
    )
    if context is None:
        raise RuntimeError("TensorRT could not create an execution context")
    return context, 0, -1


_LOADING_LOCK = Lock()


@contextmanager
def shared_tensorrt_loading() -> Generator[dict[int, tuple[int, int]]]:
    """Have Ultralytics' TensorRT backend create execution contexts against the
    shared activation workspace instead of allocating private scratch per engine."""
    shared_contexts: dict[int, tuple[int, int]] = {}
    try:
        trt: Any = import_module("tensorrt")
    except ImportError:
        yield shared_contexts
        return
    engine_cls = getattr(trt, "ICudaEngine", None)
    has_user_managed = engine_cls is not None and (
        hasattr(engine_cls, "create_execution_context_without_device_memory")
        or hasattr(
            getattr(trt, "ExecutionContextAllocationStrategy", None), "USER_MANAGED"
        )
    )
    if engine_cls is None or not has_user_managed:
        yield shared_contexts
        return
    with _LOADING_LOCK:
        original = engine_cls.create_execution_context
        pool = workspace()
        device = (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )

        def create(self: Any, *args: Any, **kwargs: Any) -> Any:
            if args or kwargs:
                return original(self, *args, **kwargs)
            context, needed, generation = _create_shared_context(
                self, device, pool, trt=trt, fallback=original
            )
            shared_contexts[id(context)] = (needed, generation)
            return context

        engine_cls.create_execution_context = create
        try:
            yield shared_contexts
        finally:
            engine_cls.create_execution_context = original


class _CapturedGraph:
    __slots__ = ("graph", "generation", "ptrs")

    def __init__(self, graph: Any, generation: int, ptrs: tuple[int, ...]):
        self.graph = graph
        self.generation = generation
        self.ptrs = ptrs


class _TensorRTRunner:
    """Executes an Ultralytics `TensorRTBackend` using the shared activation
    workspace, transparent chunking above max profile batch, and per-shape CUDA
    graph replay."""

    def __init__(
        self,
        backend: Any,
        pool: TensorRTWorkspace,
        *,
        needed_mem: int | None = None,
        bound_generation: int = -1,
    ):
        self._backend = backend
        self._pool = pool
        self._engine: Any = backend.model
        self._context: Any = backend.context
        self._device = backend.device
        self._is_trt10 = bool(getattr(backend, "is_trt10", False))
        self._dynamic = bool(getattr(backend, "dynamic", False))
        self._input_name = backend.input
        self._output_names = list(backend.output_names)
        self._sorted_outputs = sorted(self._output_names)
        self._needed_mem = (
            _engine_device_memory_size(self._engine)
            if needed_mem is None
            else needed_mem
        )
        self._bound_generation = bound_generation
        # Fixed-capacity input buffer at the profile maximum so input data_ptr
        # stays stable across CUDA graph replays.
        max_input = backend.bindings[self._input_name]
        self._max_batch = int(max_input.shape[0])
        self._input_buf = max_input.data
        self._graphs: dict[tuple[int, ...], _CapturedGraph | None] = {}
        self._seen: dict[tuple[int, ...], int] = {}
        self._aux_streams: list[Any] = []
        if hasattr(backend, "graph"):
            backend.graph = None
        if (
            self._is_trt10
            and self._device.type == "cuda"
            and (aux_count := int(getattr(self._engine, "num_aux_streams", 0) or 0)) > 0
            and hasattr(self._context, "set_aux_streams")
        ):
            self._aux_streams = [
                torch.cuda.Stream(self._device) for _ in range(aux_count)
            ]
            self._context.set_aux_streams([s.cuda_stream for s in self._aux_streams])
        self._can_graph = (
            self._is_trt10
            and self._device.type == "cuda"
            and hasattr(torch.cuda, "CUDAGraph")
            and hasattr(self._context, "execute_async_v3")
            and not backend.metadata.get("args", {}).get("nms", False)
            and backend.metadata.get("dla") is None
        )

    def _ensure_memory(self) -> int:
        if self._needed_mem <= 0:
            return self._pool.generation
        ptr, size, generation = self._pool.pointer_and_size(
            self._needed_mem, self._device
        )
        if generation != self._bound_generation:
            _bind_device_memory(self._context, ptr, size)
            self._bound_generation = generation
            self._graphs.clear()
        return generation

    def _prepare_shapes(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        bindings = self._backend.bindings
        if self._dynamic and shape != bindings[self._input_name].shape:
            if self._is_trt10:
                ok = self._context.set_input_shape(self._input_name, shape)
            else:
                ok = self._context.set_binding_shape(
                    self._engine.get_binding_index(self._input_name), shape
                )
            if not ok:
                raise ValueError(
                    f"input size {shape} is outside the TensorRT optimization profile"
                )
            self._input_buf.resize_(shape)
            bindings[self._input_name] = bindings[self._input_name]._replace(
                shape=shape, data=self._input_buf
            )
            for name in self._output_names:
                out_shape = (
                    tuple(self._context.get_tensor_shape(name))
                    if self._is_trt10
                    else tuple(
                        self._context.get_binding_shape(
                            self._engine.get_binding_index(name)
                        )
                    )
                )
                bindings[name].data.resize_(out_shape)
        if self._is_trt10:
            for name, binding in bindings.items():
                self._context.set_tensor_address(name, int(binding.data.data_ptr()))
        return tuple(int(binding.data.data_ptr()) for binding in bindings.values())

    def _run_one(self, im: torch.Tensor) -> list[torch.Tensor]:
        shape = tuple(im.shape)
        bindings = self._backend.bindings
        with self._pool.lock:
            generation = self._ensure_memory()
            ptrs = self._prepare_shapes(shape)
            stream = self._pool.stream
            captured = self._graphs.get(shape) if self._can_graph else None
            if (
                captured is not None
                and captured.generation == generation
                and captured.ptrs == ptrs
                and stream is not None
            ):
                stream.wait_stream(torch.cuda.current_stream(self._device))
                with torch.cuda.stream(stream):
                    self._input_buf.copy_(im)
                    captured.graph.replay()
                stream.synchronize()
                return [bindings[name].data for name in self._sorted_outputs]

            if (
                self._is_trt10
                and stream is not None
                and hasattr(self._context, "execute_async_v3")
            ):
                count = self._seen.get(shape, 0) + 1
                self._seen[shape] = count
                stream.wait_stream(torch.cuda.current_stream(self._device))
                with torch.cuda.stream(stream):
                    self._input_buf.copy_(im)
                    ok = self._context.execute_async_v3(stream.cuda_stream)
                stream.synchronize()
                if not ok:
                    raise RuntimeError("TensorRT inference execution failed")
                if self._can_graph and shape not in self._graphs and count >= 2:
                    self._capture(shape, generation, ptrs, stream)
            else:
                self._input_buf.copy_(im)
                if not self._context.execute_v2(list(ptrs)):
                    raise RuntimeError("TensorRT inference execution failed")
            return [bindings[name].data for name in self._sorted_outputs]

    def _capture(
        self,
        shape: tuple[int, ...],
        generation: int,
        ptrs: tuple[int, ...],
        stream: Any,
    ) -> None:
        if len(self._graphs) >= GRAPH_SHAPES_MAX:
            self._graphs.pop(next(iter(self._graphs)))
        try:
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(stream),
                torch.cuda.graph(
                    graph, stream=stream, capture_error_mode="thread_local"
                ),
            ):
                ok = self._context.execute_async_v3(stream.cuda_stream)
            if ok:
                self._graphs[shape] = _CapturedGraph(graph, generation, ptrs)
            else:
                self._graphs[shape] = None
        except RuntimeError:
            logger.debug(
                "Skipping CUDA graph capture for shape %s", shape, exc_info=True
            )
            self._graphs[shape] = None

    def forward(self, im: torch.Tensor) -> list[torch.Tensor]:
        if im.shape[0] <= self._max_batch:
            return self._run_one(im)
        chunks: list[list[torch.Tensor]] = []
        for part in im.split(self._max_batch):
            chunks.append([tensor.clone() for tensor in self._run_one(part)])
        return [torch.cat(tensors, dim=0) for tensors in zip(*chunks, strict=True)]

    def release(self) -> None:
        self._graphs.clear()
        self._aux_streams.clear()
        self._backend.bindings.clear()
        self._backend.context = None
        self._backend.model = None
        self._context = None
        self._engine = None


def wrap_tensorrt_backend(
    backend: Any,
    *,
    shared_contexts: dict[int, tuple[int, int]] | None = None,
) -> None:
    """Attach the shared activation workspace, chunked batching and per-shape
    CUDA graph replay to an opened Ultralytics `TensorRTBackend`."""
    if getattr(backend, "context", None) is None or not hasattr(backend, "bindings"):
        return
    needed_mem: int | None = None
    bound_generation = -1
    if shared_contexts is not None and id(backend.context) in shared_contexts:
        needed_mem, bound_generation = shared_contexts[id(backend.context)]
    runner = _TensorRTRunner(
        backend,
        workspace(),
        needed_mem=needed_mem,
        bound_generation=bound_generation,
    )
    backend.forward = runner.forward
    backend._aidetector_release = runner.release


def _engine_batch(batch: int, gpu: Any) -> int:
    return min(batch, INTEGRATED_BATCH_MAX) if gpu.is_integrated else batch


def prepare_engine(
    checkpoint: Checkpoint, batch: int, runtime: Runtime, report_status: ReportStatus
) -> Path | None:
    """The folder of the engine, or None while PyTorch runs the checkpoint."""
    models, source = runtime.models, Path(checkpoint.model)
    gpu = torch.cuda.get_device_properties(0)
    built_batch = _engine_batch(batch, gpu)
    opt_height = min(checkpoint.imgsz, min(picture_heights(checkpoint.imgsz)))
    arguments = {
        **onnx_arguments(
            checkpoint, built_batch, runtime.half, runtime.opset, "engine"
        ),
        "device": 0,
        # GiB of scratch space: the detectors that run meanwhile need the rest.
        "workspace": 2,
    }
    try:
        key = content_key(
            _identity(checkpoint.task, arguments, gpu, opt_height), source
        )
    except PackageNotFoundError as error:
        logger.warning("Without TensorRT, PyTorch runs %s: %s", source.name, error)
        return None

    def make(folder: Path) -> None:
        if gpu.is_integrated:
            report_status(StatusEvent("preparing", reason="building_engine"))
        # The SDK writes what it makes on the way there beside the checkpoint.
        work = folder / "work"
        work.mkdir()
        copy = work / "model.pt"
        shutil.copyfile(source, copy)
        run_helper(
            build_and_test,
            ultralytics_path(copy),
            checkpoint.task,
            arguments,
            timeout=BUILD_TIMEOUT,
            stop=models.stop,
        )
        (work / ENGINE).rename(folder / ENGINE)
        shutil.rmtree(work)

    # A Jetson's graphics card shares the computer's memory with the running
    # detectors, which leave too little to build beside them.
    return models.faster(key, make, now=gpu.is_integrated)


def _identity(
    task: str, arguments: dict[str, Any], gpu: Any, opt_height: int
) -> dict[str, Any]:
    return {
        "task": task,
        "export": arguments,
        # Engines from before `_configure_builder` held memory for 2x pictures
        # and parallel auxiliary streams.
        "largest": arguments["imgsz"],
        "opt_height": opt_height,
        "max_aux_streams": 0,
        "platform": [platform.system(), platform.machine()],
        "gpu": [gpu.name, gpu.major, gpu.minor, gpu.total_memory],
        "driver": os.environ.get("AI_DETECTOR_NVIDIA_DRIVER", ""),
        "cuda": torch.version.cuda,
        "libraries": {
            name: version(name)
            for name in (PACKAGE, "torch", "ultralytics", "onnx", "onnxslim")
        },
    }


def _configure_builder(
    build: Callable[..., str], opt_height: int
) -> Callable[..., str]:
    """Bound an engine's max shape to what was asked, tune its opt shape for
    widescreen cameras, and disable extra auxiliary stream scratch buffers."""

    def onnx2engine(*arguments: Any, **settings: Any) -> str:
        # As in the SDK, only once the ONNX model is written.
        trt: Any = import_module("tensorrt")
        profile = trt.IOptimizationProfile
        set_shape = profile.set_shape

        def bounded(self: Any, name: str, min: Any, opt: Any, max: Any) -> Any:
            opt_shape = (opt[0], opt[1], min_dim(opt[2], opt_height), opt[3])
            return set_shape(self, name, min, opt_shape, opt)

        profile.set_shape = bounded
        builder_cls = trt.Builder
        create_config = getattr(builder_cls, "create_builder_config", None)
        if create_config is not None:

            def make_config(self: Any) -> Any:
                config = create_config(self)
                if hasattr(config, "max_aux_streams"):
                    config.max_aux_streams = 0
                return config

            builder_cls.create_builder_config = make_config
        try:
            return build(*arguments, **settings)
        finally:
            profile.set_shape = set_shape
            if create_config is not None:
                builder_cls.create_builder_config = create_config

    return onnx2engine


def min_dim(value: int, target: int) -> int:
    return min(value, target) if target > 0 else value


def build_and_test(checkpoint: str, task: str, arguments: dict[str, Any]) -> None:
    """Runs in a helper. The engine appears beside the checkpoint."""
    with cuda_libraries():
        logger.info("Building an engine of %s; settings=%s", checkpoint, arguments)
        sdk: Any = import_module("ultralytics.utils.export.engine")
        size = arguments["imgsz"]
        opt_height = min(size, min(picture_heights(size)))
        sdk.onnx2engine = _configure_builder(sdk.onnx2engine, opt_height)
        engine = YOLO(checkpoint, task=task).export(**arguments)
        model = YOLO(str(engine), task=task)
        batch = arguments["batch"]
        for count in sorted({1, batch}):
            for height in sorted({size, max(32, size // 2 // 32 * 32)}):
                logger.info("Testing %d picture(s) of %dx%d", count, height, size)
                _test(model, [np.zeros((height, size, 3), np.uint8)] * count, size)


def _test(model: YOLO, pictures: list[np.ndarray], size: int) -> None:
    # Only a request for embeddings returns tensors instead of results.
    results = cast(
        list[Results],
        model.predict(
            pictures, device=0, imgsz=size, batch=len(pictures), verbose=False
        ),
    )
    # A model that finds turned boxes, as a text detector does, returns those
    # and no upright ones.
    found = [one.boxes if one.obb is None else one.obb for one in results]
    if len(found) != len(pictures) or any(
        boxes is None or not np.isfinite(boxes.cpu().numpy().data).all()
        for boxes in found
    ):
        raise RuntimeError("The engine returned invalid results")


# --- TensorRT engines for ONNX image embedding models ---


@dataclass(frozen=True)
class _TensorInfo:
    name: str
    shape: tuple[int | str, ...]


@dataclass(frozen=True)
class _ModelMeta:
    custom_metadata_map: dict[str, str]


def _onnx_input_spec(
    source: str, size: int | None, max_batch: int
) -> tuple[int, int, int]:
    """The (height, width, max_batch) to build an ONNX embedding engine for."""
    import onnx

    graph = onnx.load(source, load_external_data=False).graph
    dims = graph.input[0].type.tensor_type.shape.dim
    if len(dims) != 4:
        raise ValueError("An embedding model needs an N×3×H×W input")
    batch_dim = dims[0].dim_value if dims[0].HasField("dim_value") else 0
    h_dim = dims[2].dim_value if dims[2].HasField("dim_value") else 0
    w_dim = dims[3].dim_value if dims[3].HasField("dim_value") else 0
    if h_dim and w_dim:
        height, width = int(h_dim), int(w_dim)
    elif size is not None:
        height = width = int(size)
    else:
        raise ValueError(
            "The model takes pictures of any size and needs to be told which"
        )
    batch = int(batch_dim) if batch_dim > 0 else max(1, int(max_batch))
    return height, width, batch


def _onnx_identity(
    height: int, width: int, batch: int, half: bool, gpu: Any
) -> dict[str, Any]:
    return {
        "kind": "onnx-embedding",
        "height": height,
        "width": width,
        "batch": batch,
        "half": half,
        "max_aux_streams": 0,
        "platform": [platform.system(), platform.machine()],
        "gpu": [gpu.name, gpu.major, gpu.minor, gpu.total_memory],
        "driver": os.environ.get("AI_DETECTOR_NVIDIA_DRIVER", ""),
        "cuda": torch.version.cuda,
        "libraries": {name: version(name) for name in (PACKAGE, "torch", "onnx")},
    }


def prepare_onnx_engine(
    source: str,
    size: int | None,
    max_batch: int,
    runtime: Runtime,
    report_status: ReportStatus,
) -> Path | None:
    """Build or locate a cached TensorRT engine for an ONNX embedding model."""
    models, path = runtime.models, Path(source)
    if path.suffix != ".onnx":
        return None
    gpu = torch.cuda.get_device_properties(0)
    effective_batch = (
        min(max_batch, INTEGRATED_BATCH_MAX) if gpu.is_integrated else max_batch
    )
    try:
        height, width, built_batch = _onnx_input_spec(source, size, effective_batch)
        key = content_key(
            _onnx_identity(height, width, built_batch, runtime.half, gpu), path
        )
    except (PackageNotFoundError, OSError, ValueError) as error:
        logger.warning("Without TensorRT, ONNX Runtime runs %s: %s", path.name, error)
        return None

    def make(folder: Path) -> None:
        if gpu.is_integrated:
            report_status(StatusEvent("preparing", reason="building_engine"))
        run_helper(
            build_and_test_onnx_engine,
            str(path),
            str(folder / ENGINE),
            height,
            width,
            built_batch,
            runtime.half,
            timeout=BUILD_TIMEOUT,
            stop=models.stop,
        )

    return models.faster(key, make, now=gpu.is_integrated)


def _read_onnx_header(
    source: str, max_batch: int
) -> tuple[dict[str, str], list[int | str]]:
    import onnx

    onnx_model = onnx.load(source, load_external_data=False)
    metadata_map = {prop.key: prop.value for prop in onnx_model.metadata_props}
    orig_in = onnx_model.graph.input[0]
    orig_dims: list[int | str] = [
        int(dim.dim_value)
        if dim.HasField("dim_value") and dim.dim_value > 0
        else dim.dim_param or "dynamic"
        for dim in orig_in.type.tensor_type.shape.dim
    ]
    if len(orig_dims) == 4 and max_batch == 1 and not isinstance(orig_dims[0], int):
        orig_dims[0] = 1
    return metadata_map, orig_dims


def _build_onnx_plan(
    parse_path: str, height: int, width: int, max_batch: int, half: bool
) -> tuple[bytes, str, list[dict[str, Any]]]:
    trt: Any = import_module("tensorrt")

    trt_major = int(trt.__version__.split(".", 1)[0])
    is_trt10 = trt_major >= 10
    is_trt11 = trt_major >= 11
    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    config = builder.create_builder_config()
    workspace_bytes = 2 << 30
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    else:
        config.max_workspace_size = workspace_bytes
    if hasattr(config, "max_aux_streams"):
        config.max_aux_streams = 0
    if half and not is_trt11:
        config.set_flag(trt.BuilderFlag.FP16)

    flag = (
        0 if is_trt10 else (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    )
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, trt_logger)
    if not parser.parse_from_file(parse_path):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(
            f"Failed to parse ONNX model for TensorRT: {'; '.join(errors)}"
        )

    inp = network.get_input(0)
    if any(dim == -1 for dim in tuple(inp.shape)):
        profile = builder.create_optimization_profile()
        profile.set_shape(
            inp.name,
            min=(1, 3, height, width),
            opt=(1, 3, height, width),
            max=(max_batch, 3, height, width),
        )
        config.add_optimization_profile(profile)

    serialized = (
        builder.build_serialized_network(network, config)
        if hasattr(builder, "build_serialized_network")
        else builder.build_engine(network, config).serialize()
    )
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    out_specs = [
        {
            "name": network.get_output(i).name,
            "shape": [int(d) for d in network.get_output(i).shape],
        }
        for i in range(network.num_outputs)
    ]
    return bytes(serialized), inp.name, out_specs


def _verify_onnx_engine(
    output: str,
    input_name: str,
    out_names: list[str],
    height: int,
    width: int,
    max_batch: int,
) -> None:
    session = TensorRTSession(Path(output), workspace())
    try:
        for count in sorted({1, max_batch}):
            sample = np.zeros((count, 3, height, width), dtype=np.float32)
            outputs = session.run(out_names, {input_name: sample})
            if len(outputs) != len(out_names) or any(
                not np.isfinite(arr).all() for arr in outputs
            ):
                raise RuntimeError(
                    "The TensorRT embedding engine returned invalid results"
                )
    finally:
        session.close()


def build_and_test_onnx_engine(
    source: str,
    output: str,
    height: int,
    width: int,
    max_batch: int,
    half: bool,
) -> None:
    """Runs in a helper. Builds a serialized TensorRT engine with ONNX metadata
    header and verifies it produces finite outputs."""
    with cuda_libraries():
        trt: Any = import_module("tensorrt")

        logger.info(
            "Building a TensorRT engine of %s (%dx%d, max_batch=%d, half=%s)",
            source,
            width,
            height,
            max_batch,
            half,
        )
        metadata_map, orig_dims = _read_onnx_header(source, max_batch)
        is_trt11 = int(trt.__version__.split(".", 1)[0]) >= 11
        parse_path = source
        temp_fp16: Path | None = None
        if half and is_trt11:
            temp_fp16 = Path(output).with_suffix(".fp16.onnx")
            to_half_precision(source, str(temp_fp16))
            parse_path = str(temp_fp16)
        try:
            serialized, input_name, out_specs = _build_onnx_plan(
                parse_path, height, width, max_batch, half
            )
        finally:
            if temp_fp16 is not None:
                temp_fp16.unlink(missing_ok=True)
        header = json.dumps(
            {
                "input": {"name": input_name, "shape": orig_dims},
                "outputs": out_specs,
                "metadata": metadata_map,
                "height": height,
                "width": width,
                "max_batch": max_batch,
            }
        ).encode("utf-8")
        with open(output, "wb") as handle:
            handle.write(len(header).to_bytes(4, byteorder="little", signed=True))
            handle.write(header)
            handle.write(serialized)
        _verify_onnx_engine(
            output,
            input_name,
            [spec["name"] for spec in out_specs],
            height,
            width,
            max_batch,
        )


class TensorRTSession:
    """ONNX Runtime-compatible TensorRT session for image embedding models,
    sharing the process-wide activation workspace and capturing CUDA graphs."""

    def __init__(self, path: Path, pool: TensorRTWorkspace | None = None):
        trt: Any = import_module("tensorrt")

        self._pool = pool or workspace()
        self._device = (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        with path.open("rb") as handle:
            meta_len = int.from_bytes(handle.read(4), byteorder="little", signed=True)
            header = json.loads(handle.read(meta_len).decode("utf-8"))
            engine_bytes = handle.read()

        self._header = header
        self._input_name: str = header["input"]["name"]
        self._input_info = _TensorInfo(
            self._input_name, tuple(header["input"]["shape"])
        )
        self._output_infos = [
            _TensorInfo(spec["name"], tuple(spec["shape"]))
            for spec in header["outputs"]
        ]
        self._meta = _ModelMeta(dict(header["metadata"]))
        self._height = int(header["height"])
        self._width = int(header["width"])
        self._max_batch = int(header["max_batch"])

        trt_logger = trt.Logger(trt.Logger.WARNING)
        self._runtime: Any = trt.Runtime(trt_logger)
        self._engine: Any = self._runtime.deserialize_cuda_engine(engine_bytes)
        if self._engine is None:
            raise RuntimeError(f"Could not deserialize TensorRT engine {path.name}")
        self._is_trt10 = not hasattr(self._engine, "num_bindings")
        context, self._needed_mem, self._bound_generation = _create_shared_context(
            self._engine, self._device, self._pool, trt=trt
        )
        self._context: Any = context

        self._bindings: dict[str, torch.Tensor] = {}
        self._dtypes: dict[str, Any] = {}
        self._dynamic = self._allocate_bindings(trt)
        self._input_dtype = self._bindings[self._input_name].dtype
        self._mean_gpu: torch.Tensor | None = None
        self._std_gpu: torch.Tensor | None = None
        self._graphs: dict[int, _CapturedGraph | None] = {}
        self._seen: dict[int, int] = {}
        self._aux_streams: list[Any] = []
        if (
            self._is_trt10
            and self._device.type == "cuda"
            and (aux_count := int(getattr(self._engine, "num_aux_streams", 0) or 0)) > 0
            and hasattr(self._context, "set_aux_streams")
        ):
            self._aux_streams = [
                torch.cuda.Stream(self._device) for _ in range(aux_count)
            ]
            self._context.set_aux_streams([s.cuda_stream for s in self._aux_streams])
        self._can_graph = (
            self._is_trt10
            and self._device.type == "cuda"
            and hasattr(torch.cuda, "CUDAGraph")
            and hasattr(self._context, "execute_async_v3")
        )

    def _allocate_bindings(self, trt: Any) -> bool:
        """Pre-allocate fixed-address I/O tensors at max batch, resolving
        dynamic inputs before reading output shapes."""
        names = (
            [
                self._engine.get_tensor_name(i)
                for i in range(self._engine.num_io_tensors)
            ]
            if self._is_trt10
            else [
                self._engine.get_binding_name(i)
                for i in range(self._engine.num_bindings)
            ]
        )
        dynamic = False
        entries = []
        for index, name in enumerate(names):
            dtype = (
                trt.nptype(self._engine.get_tensor_dtype(name))
                if self._is_trt10
                else trt.nptype(self._engine.get_binding_dtype(index))
            )
            self._dtypes[name] = dtype
            is_input = (
                self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                if self._is_trt10
                else self._engine.binding_is_input(index)
            )
            shape = (
                tuple(self._engine.get_tensor_shape(name))
                if self._is_trt10
                else tuple(self._engine.get_binding_shape(index))
            )
            if is_input and -1 in shape:
                dynamic = True
                max_shape = (self._max_batch, 3, self._height, self._width)
                if self._is_trt10:
                    self._context.set_input_shape(name, max_shape)
                else:
                    self._context.set_binding_shape(index, max_shape)
                shape = max_shape
            entries.append((index, name, dtype, is_input, shape))
        for index, name, dtype, is_input, shape in entries:
            if not is_input and -1 in shape:
                shape = (
                    tuple(self._context.get_tensor_shape(name))
                    if self._is_trt10
                    else tuple(self._context.get_binding_shape(index))
                )
            torch_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            self._bindings[name] = torch.empty(
                shape, dtype=torch_dtype, device=self._device
            )
        return dynamic

    def get_providers(self) -> list[str]:
        return ["TensorRT"]

    def get_inputs(self) -> list[_TensorInfo]:
        return [self._input_info]

    def get_outputs(self) -> list[_TensorInfo]:
        return list(self._output_infos)

    def get_modelmeta(self) -> _ModelMeta:
        return self._meta

    def _ensure_memory(self) -> int:
        if self._needed_mem <= 0:
            return self._pool.generation
        ptr, size, generation = self._pool.pointer_and_size(
            self._needed_mem, self._device
        )
        if generation != self._bound_generation:
            _bind_device_memory(self._context, ptr, size)
            self._bound_generation = generation
            self._graphs.clear()
        return generation

    def _prepare_batch(self, batch: int) -> tuple[int, ...]:
        shape = (batch, 3, self._height, self._width)
        if self._dynamic and tuple(self._bindings[self._input_name].shape) != shape:
            if self._is_trt10:
                self._context.set_input_shape(self._input_name, shape)
            else:
                self._context.set_binding_shape(
                    self._engine.get_binding_index(self._input_name), shape
                )
            self._bindings[self._input_name].resize_(shape)
            for info in self._output_infos:
                out_shape = (
                    tuple(self._context.get_tensor_shape(info.name))
                    if self._is_trt10
                    else tuple(
                        self._context.get_binding_shape(
                            self._engine.get_binding_index(info.name)
                        )
                    )
                )
                self._bindings[info.name].resize_(out_shape)
        if self._is_trt10:
            for name, tensor in self._bindings.items():
                self._context.set_tensor_address(name, int(tensor.data_ptr()))
        return tuple(int(tensor.data_ptr()) for tensor in self._bindings.values())

    def _execute_tensor(
        self, output_names: list[str] | None, tensor: torch.Tensor
    ) -> list[NDArray[np.float32]]:
        wanted = (
            [info.name for info in self._output_infos]
            if output_names is None
            else output_names
        )
        batch = int(tensor.shape[0])
        with self._pool.lock:
            generation = self._ensure_memory()
            ptrs = self._prepare_batch(batch)
            stream = self._pool.stream
            inp_buf = self._bindings[self._input_name]
            captured = self._graphs.get(batch) if self._can_graph else None
            if (
                captured is not None
                and captured.generation == generation
                and captured.ptrs == ptrs
                and stream is not None
            ):
                stream.wait_stream(torch.cuda.current_stream(self._device))
                with torch.cuda.stream(stream):
                    inp_buf.copy_(tensor)
                    captured.graph.replay()
                stream.synchronize()
            else:
                if (
                    self._is_trt10
                    and stream is not None
                    and hasattr(self._context, "execute_async_v3")
                ):
                    count = self._seen.get(batch, 0) + 1
                    self._seen[batch] = count
                    stream.wait_stream(torch.cuda.current_stream(self._device))
                    with torch.cuda.stream(stream):
                        inp_buf.copy_(tensor)
                        ok = self._context.execute_async_v3(stream.cuda_stream)
                    stream.synchronize()
                    if not ok:
                        raise RuntimeError("TensorRT embedding inference failed")
                    if self._can_graph and batch not in self._graphs and count >= 2:
                        self._capture(batch, generation, ptrs, stream)
                else:
                    inp_buf.copy_(tensor)
                    if not self._context.execute_v2(list(ptrs)):
                        raise RuntimeError("TensorRT embedding inference failed")
            return [
                self._bindings[name].detach().float().cpu().numpy().copy()
                for name in wanted
            ]

    def _capture(
        self, batch: int, generation: int, ptrs: tuple[int, ...], stream: Any
    ) -> None:
        if len(self._graphs) >= GRAPH_SHAPES_MAX:
            self._graphs.pop(next(iter(self._graphs)))
        try:
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(stream),
                torch.cuda.graph(
                    graph, stream=stream, capture_error_mode="thread_local"
                ),
            ):
                ok = self._context.execute_async_v3(stream.cuda_stream)
            self._graphs[batch] = (
                _CapturedGraph(graph, generation, ptrs) if ok else None
            )
        except RuntimeError:
            self._graphs[batch] = None

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]
    ) -> list[NDArray[np.float32]]:
        array = np.ascontiguousarray(input_feed[self._input_name])
        total = array.shape[0]
        with torch.inference_mode():
            if total <= self._max_batch:
                tensor = torch.from_numpy(array).to(
                    self._device, dtype=self._input_dtype
                )
                return self._execute_tensor(output_names, tensor)
            chunks = [
                self._execute_tensor(
                    output_names,
                    torch.from_numpy(array[start : start + self._max_batch]).to(
                        self._device, dtype=self._input_dtype
                    ),
                )
                for start in range(0, total, self._max_batch)
            ]
        return [np.concatenate(parts, axis=0) for parts in zip(*chunks, strict=True)]

    def run_uint8(
        self,
        output_names: list[str] | None,
        images_bhwc: NDArray[np.uint8],
        mean: NDArray[np.float32],
        std: NDArray[np.float32],
    ) -> list[NDArray[np.float32]]:
        """Upload uint8 BGR crops to GPU and normalise to RGB NCHW on device."""
        with torch.inference_mode():
            if self._mean_gpu is None:
                self._mean_gpu = torch.as_tensor(
                    mean, dtype=torch.float32, device=self._device
                ).view(1, 3, 1, 1)
                self._std_gpu = torch.as_tensor(
                    std, dtype=torch.float32, device=self._device
                ).view(1, 3, 1, 1)
            assert self._std_gpu is not None
            total = images_bhwc.shape[0]
            results = []
            for start in range(0, total, self._max_batch):
                chunk = np.ascontiguousarray(
                    images_bhwc[start : start + self._max_batch]
                )
                # Upload uint8 (4x smaller than float32), swap BGR->RGB and normalise on GPU.
                gpu_u8 = torch.from_numpy(chunk).to(self._device)
                rgb = gpu_u8.permute(0, 3, 1, 2).flip(1).to(torch.float32).div_(255.0)
                norm = (
                    rgb.sub_(self._mean_gpu).div_(self._std_gpu).to(self._input_dtype)
                )
                results.append(self._execute_tensor(output_names, norm))
        if len(results) == 1:
            return results[0]
        return [np.concatenate(parts, axis=0) for parts in zip(*results, strict=True)]

    def close(self) -> None:
        self._graphs.clear()
        self._aux_streams.clear()
        self._bindings.clear()
        self._mean_gpu = None
        self._std_gpu = None
        self._context = None
        self._engine = None
        self._runtime = None


def open_onnx_engine(
    source: str,
    size: int | None,
    max_batch: int,
    runtime: Runtime,
    report_status: ReportStatus,
) -> TensorRTSession | None:
    """Open a prepared TensorRT engine for an ONNX embedding model, or None."""
    folder = prepare_onnx_engine(source, size, max_batch, runtime, report_status)
    if folder is None:
        return None
    try:
        return TensorRTSession(folder / ENGINE, workspace())
    except (RuntimeError, ImportError, OSError, KeyError, ValueError) as error:
        runtime.models.reject(folder, str(error))
        return None
