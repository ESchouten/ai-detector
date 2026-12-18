"""Second-stage ONNX / TensorRT FP16 multi-label classifier adapter (DINOv2-B on padded YOLO cow crops).

Supports:
  - Automatic ONNX metadata parsing (`classes_json`, `input_size`, `letterbox`, `mean`, `std`).
  - Automatic FP16 TensorRT `.engine` compilation & caching via TensorRT 10 + PyTorch CUDA buffers
    (4-5x faster and ~50% less VRAM than ONNX Runtime CUDA), with graceful fallback to ONNX Runtime.
  - Multiple classifiers inside one shared Stage-1 YOLO detector, routed per camera (`sources`).
  - Optional `on_stage1` hook so `TrackIdentifier` (Koe-ID) receives raw tracked `"cow"` outlines from Stage 1.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.application.ports import Frames, ObjectDetector
from aidetector.configuration import ClassifierConfig
from aidetector.domain.models import BoundingBox, Observation

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MONOCHROME_DIFF = 2
IR_PERCENTILE = 95
IR_DARK_MAX = 180.0
IR_TARGET = 210.0
IR_FLOOR = 30.0
IR_GAIN_MAX = 3.0
SUMMARY_SECONDS = 30.0


def expand_box(
    x1: int, y1: int, x2: int, y2: int, pad: float, img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    nx1 = max(0, int(round(x1 - pad * bw)))
    ny1 = max(0, int(round(y1 - pad * bh)))
    nx2 = min(img_w, int(round(x2 + pad * bw)))
    ny2 = min(img_h, int(round(y2 + pad * bh)))
    if nx2 <= nx1:
        nx2 = min(img_w, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(img_h, ny1 + 1)
    return nx1, ny1, nx2, ny2


def is_monochrome(bgr: NDArray[np.uint8]) -> bool:
    if bgr.size == 0 or bgr.ndim != 3:
        return True
    sample = bgr[::4, ::4] if min(bgr.shape[:2]) >= 16 else bgr
    b, g, r = cv2.split(sample)
    return (
        int(cv2.absdiff(b, g).max()) <= MONOCHROME_DIFF
        and int(cv2.absdiff(g, r).max()) <= MONOCHROME_DIFF
    )


def ir_gain(bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    p95 = float(np.percentile(gray, IR_PERCENTILE))
    if p95 >= IR_DARK_MAX:
        return bgr
    gain = min(IR_GAIN_MAX, IR_TARGET / max(p95, IR_FLOOR))
    lifted = np.clip(gray.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return np.asarray(cv2.cvtColor(lifted, cv2.COLOR_GRAY2BGR), np.uint8)


def letterbox(bgr: NDArray[np.uint8], size: int, pad_val: int) -> NDArray[np.uint8]:
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    nw = min(size, max(1, int(round(w * scale))))
    nh = min(size, max(1, int(round(h * scale))))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    out = np.full((size, size, 3), pad_val, dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


@dataclass(frozen=True)
class ClassifierMeta:
    classes: tuple[str, ...]
    input_name: str
    output_name: str
    img_size: int
    pad_val: int
    mean: NDArray[np.float32]
    std: NDArray[np.float32]


def read_onnx_metadata(model_path: str) -> ClassifierMeta:
    import onnx

    m = onnx.load(model_path, load_external_data=False)
    meta = {p.key: p.value for p in m.metadata_props}
    if "classes_json" in meta:
        classes = tuple(json.loads(meta["classes_json"]))
    elif "classes" in meta:
        classes = tuple(c.strip() for c in meta["classes"].split(",") if c.strip())
    else:
        raise ValueError(f"Classifier ONNX model {model_path} has no 'classes' metadata")

    inp = m.graph.input[0]
    outp = m.graph.output[0]
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    img_size = (
        int(json.loads(meta["input_size"])[0])
        if "input_size" in meta
        else int(dims[2])
    )
    pad_val = int(meta.get("letterbox", "127"))
    mean = (
        np.asarray([float(v) for v in meta["mean"].split(",")], dtype=np.float32).reshape(1, 1, 3)
        if "mean" in meta
        else np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    )
    std = (
        np.asarray([float(v) for v in meta["std"].split(",")], dtype=np.float32).reshape(1, 1, 3)
        if "std" in meta
        else np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    )
    return ClassifierMeta(
        classes=classes,
        input_name=inp.name,
        output_name=outp.name,
        img_size=img_size,
        pad_val=pad_val,
        mean=mean,
        std=std,
    )


def _preprocess_crop(crop_bgr: NDArray[np.uint8], meta: ClassifierMeta) -> NDArray[np.float32]:
    if is_monochrome(crop_bgr):
        crop_bgr = ir_gain(crop_bgr)
    lb = letterbox(crop_bgr, meta.img_size, meta.pad_val)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = ((rgb - meta.mean) / meta.std).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(norm, dtype=np.float32)


def _letterbox_batch_u8(
    crops_bgr: Sequence[NDArray[np.uint8]],
    meta: ClassifierMeta,
    is_mono_flags: Sequence[bool] | None = None,
) -> NDArray[np.uint8]:
    """Pack crops into one contiguous `(N, size, size, 3)` uint8 BGR tensor for GPU normalization."""
    size = meta.img_size
    out = np.full((len(crops_bgr), size, size, 3), meta.pad_val, dtype=np.uint8)
    for idx, crop in enumerate(crops_bgr):
        mono = is_mono_flags[idx] if is_mono_flags is not None else is_monochrome(crop)
        if mono:
            crop = ir_gain(crop)
        h, w = crop.shape[:2]
        scale = size / max(h, w)
        nw = min(size, max(1, int(round(w * scale))))
        nh = min(size, max(1, int(round(h * scale))))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        y0 = (size - nh) // 2
        x0 = (size - nw) // 2
        out[idx, y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


def _file_sha12(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:12]


MAX_CLASSIFIER_BATCH = 32


def _l2_normalize(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > 1e-12 else flat


def _find_embedding_tensor_name(onnx_model) -> str | None:
    """Locate the penultimate 768-D CLS LayerNorm output inside a DINOv2 classifier ONNX graph."""
    for node in onnx_model.graph.node:
        if node.op_type == "LayerNormalization":
            for out in node.output:
                if out.endswith("cls_norm/LayerNormalization_output_0"):
                    return str(out)
    return None


def _prepare_classifier_onnx(
    onnx_path: Path, *, dynamic_batch: bool = True, include_embedding: bool = True
) -> tuple[bytes, str | None]:
    """Return in-memory ONNX bytes with dynamic batch dimension and optional 768-D CLS embedding output.

    Original `.onnx` files on disk are never modified.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(onnx_path))
    emb_name = _find_embedding_tensor_name(model) if include_embedding else None

    if dynamic_batch:
        for inp in model.graph.input:
            if len(inp.type.tensor_type.shape.dim) >= 1:
                inp.type.tensor_type.shape.dim[0].ClearField("dim_value")
                inp.type.tensor_type.shape.dim[0].dim_param = "batch"
        for out in model.graph.output:
            if len(out.type.tensor_type.shape.dim) >= 1:
                out.type.tensor_type.shape.dim[0].ClearField("dim_value")
                out.type.tensor_type.shape.dim[0].dim_param = "batch"

        # Patch attention Reshape constants [1, N, ...] -> [0, N, ...] (0 copies input batch dim)
        const_nodes = {n.output[0]: n for n in model.graph.node if n.op_type == "Constant"}
        init_map = {init.name: init for init in model.graph.initializer}
        for node in model.graph.node:
            if node.op_type == "Reshape" and len(node.input) >= 2:
                sname = node.input[1]
                if sname in const_nodes:
                    for attr in const_nodes[sname].attribute:
                        if attr.name == "value":
                            arr = numpy_helper.to_array(attr.t).copy()
                            if arr.ndim == 1 and len(arr) >= 2 and arr[0] == 1:
                                arr[0] = 0
                                attr.t.CopyFrom(numpy_helper.from_array(arr, name=attr.t.name))
                elif sname in init_map:
                    arr = numpy_helper.to_array(init_map[sname]).copy()
                    if arr.ndim == 1 and len(arr) >= 2 and arr[0] == 1:
                        arr[0] = 0
                        init_map[sname].CopyFrom(numpy_helper.from_array(arr, name=sname))

        # Patch cls_token Expand shape to derive batch dynamically from Shape(images)[0]
        inp_name = model.graph.input[0].name
        new_nodes = []
        batch_shape_added = False
        for node in model.graph.node:
            if node.op_type == "Expand" and len(node.input) >= 2 and "cls_token" in node.input[0]:
                if not batch_shape_added:
                    new_nodes.extend(
                        [
                            helper.make_node("Shape", [inp_name], ["__dyn_img_shape"], start=0, end=1),
                            helper.make_node(
                                "Constant",
                                [],
                                ["__dyn_ones_2"],
                                value=numpy_helper.from_array(np.array([1, 1], dtype=np.int64)),
                            ),
                            helper.make_node(
                                "Concat",
                                ["__dyn_img_shape", "__dyn_ones_2"],
                                ["__dyn_cls_expand_shape"],
                                axis=0,
                            ),
                        ]
                    )
                    batch_shape_added = True
                node.input[1] = "__dyn_cls_expand_shape"
            new_nodes.append(node)
        del model.graph.node[:]
        model.graph.node.extend(new_nodes)
        del model.graph.value_info[:]

    if emb_name is not None:
        existing_outputs = {o.name for o in model.graph.output}
        if emb_name not in existing_outputs:
            dim0: int | str = "batch" if dynamic_batch else 1
            model.graph.output.append(
                helper.make_tensor_value_info(emb_name, TensorProto.FLOAT, [dim0, 768])
            )

    return model.SerializeToString(), emb_name


def build_trt_fp16_engine(
    onnx_path: Path,
    engine_path: Path,
    *,
    max_batch: int = MAX_CLASSIFIER_BATCH,
    include_embedding: bool = True,
) -> Path:
    """Compile a dynamic-batch ONNX classifier to a TensorRT FP16 .engine file."""
    import tensorrt as trt

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = engine_path.with_suffix(".engine.tmp")
    started = perf_counter()
    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, trt_logger)

    dynamic = max_batch > 1
    onnx_bytes, emb_name = _prepare_classifier_onnx(
        onnx_path, dynamic_batch=dynamic, include_embedding=include_embedding
    )
    logger.info(
        "Building TensorRT FP16 engine (batch 1..%d, embedding=%s) for classifier %s...",
        max_batch,
        emb_name or "none",
        onnx_path.name,
    )
    if not parser.parse(onnx_bytes):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_path}: {errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2 GB
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    if dynamic:
        inp = network.get_input(0)
        _, c, h, w = tuple(int(d) for d in inp.shape)
        profile = builder.create_optimization_profile()
        opt_batch = min(max_batch, 12)
        profile.set_shape(
            inp.name,
            (1, c, h, w),
            (opt_batch, c, h, w),
            (max_batch, c, h, w),
        )
        config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build FP16 engine for {onnx_path}")

    with tmp_path.open("wb") as f:
        f.write(bytes(serialized))
    tmp_path.replace(engine_path)
    logger.info(
        "Built TensorRT FP16 engine %s (%.1f MB) in %.1fs",
        engine_path.name,
        engine_path.stat().st_size / (1024 ** 2),
        perf_counter() - started,
    )
    return engine_path


class TrtClassifier:
    """Runs a batched TensorRT FP16 `.engine` classifier using PyTorch CUDA tensors."""

    def __init__(self, onnx_path: str, engine_path: Path, meta: ClassifierMeta):
        import tensorrt as trt
        import torch

        self.name = Path(onnx_path).stem
        self.meta = meta
        self.classes = meta.classes
        self.img_size = meta.img_size
        self.backend = f"TensorRT-FP16 ({engine_path.name})"
        self._torch = torch
        self._lock = Lock()

        trt_logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(trt_logger)
        self._engine = self._runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"Could not deserialize TensorRT engine: {engine_path}")
        self._context = self._engine.create_execution_context()

        self._in_name: str | None = None
        self._out_name: str | None = None
        self._emb_name: str | None = None
        for idx in range(self._engine.num_io_tensors):
            tname = self._engine.get_tensor_name(idx)
            mode = self._engine.get_tensor_mode(tname)
            if mode == trt.TensorIOMode.INPUT:
                self._in_name = tname
            elif tname == meta.output_name or self._out_name is None:
                if tname == meta.output_name and self._out_name is not None:
                    self._emb_name = self._out_name
                    self._out_name = tname
                else:
                    self._out_name = tname
            else:
                self._emb_name = tname

        assert self._in_name is not None and self._out_name is not None
        raw_in_shape = tuple(int(d) for d in self._engine.get_tensor_shape(self._in_name))
        self._dynamic = raw_in_shape[0] < 0
        if self._dynamic:
            _, _, max_shape = self._engine.get_tensor_profile_shape(self._in_name, 0)
            self._max_batch = int(max_shape[0])
            in_tail = tuple(int(d) for d in max_shape[1:])
        else:
            self._max_batch = int(raw_in_shape[0])
            in_tail = raw_in_shape[1:]

        out_tail = tuple(int(d) for d in self._engine.get_tensor_shape(self._out_name)[1:])
        self._in_tail = in_tail
        self._in_buf = torch.empty((self._max_batch, *in_tail), dtype=torch.float32, device="cuda")
        self._u8_buf = torch.empty(
            (self._max_batch, self.img_size, self.img_size, 3),
            dtype=torch.uint8,
            device="cuda",
        )
        mean_np = self.meta.mean.reshape(1, 3, 1, 1)
        std_np = self.meta.std.reshape(1, 3, 1, 1)
        self._inv_std_255_gpu = torch.tensor(
            1.0 / (255.0 * std_np), dtype=torch.float32, device="cuda"
        )
        self._mean_div_std_gpu = torch.tensor(
            mean_np / std_np, dtype=torch.float32, device="cuda"
        )
        self._out_buf = torch.empty((self._max_batch, *out_tail), dtype=torch.float32, device="cuda")

        self._emb_buf = None
        if self._emb_name is not None:
            emb_tail = tuple(int(d) for d in self._engine.get_tensor_shape(self._emb_name)[1:])
            self._emb_buf = torch.empty((self._max_batch, *emb_tail), dtype=torch.float32, device="cuda")

        if not self._dynamic:
            self._context.set_tensor_address(self._in_name, int(self._in_buf.data_ptr()))
            self._context.set_tensor_address(self._out_name, int(self._out_buf.data_ptr()))
            if self._emb_name is not None and self._emb_buf is not None:
                self._context.set_tensor_address(self._emb_name, int(self._emb_buf.data_ptr()))

        self._stream = torch.cuda.Stream()

        logger.info(
            "Loaded TensorRT FP16 classifier %s (%dx%d, max_batch=%d, classes=%s, embedding=%s, engine=%.1f MB)",
            Path(onnx_path).name,
            self.img_size,
            self.img_size,
            self._max_batch,
            list(self.classes),
            self._emb_buf is not None,
            engine_path.stat().st_size / (1024 ** 2),
        )

    @property
    def has_embedding(self) -> bool:
        return self._emb_buf is not None

    def _run_batch_locked(
        self, batch_arr: NDArray[np.float32], need_embedding: bool
    ) -> tuple[NDArray[np.float32], NDArray[np.float32] | None]:
        torch = self._torch
        n = int(batch_arr.shape[0])
        in_view = self._in_buf[:n]
        out_view = self._out_buf[:n]
        emb_view = self._emb_buf[:n] if self._emb_buf is not None else None
        if self._dynamic:
            self._context.set_input_shape(self._in_name, (n, *self._in_tail))
            self._context.set_tensor_address(self._in_name, int(in_view.data_ptr()))
            self._context.set_tensor_address(self._out_name, int(out_view.data_ptr()))
            if self._emb_name is not None and emb_view is not None:
                self._context.set_tensor_address(self._emb_name, int(emb_view.data_ptr()))
        with torch.cuda.stream(self._stream):
            in_view.copy_(torch.from_numpy(batch_arr), non_blocking=True)
            ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 returned False")
        self._stream.synchronize()
        probs = out_view.detach().cpu().numpy().copy()
        embs = (
            emb_view.detach().cpu().numpy().copy()
            if need_embedding and emb_view is not None
            else None
        )
        return probs, embs

    def _run_u8_batch_locked(
        self, u8_batch: NDArray[np.uint8], need_embedding: bool
    ) -> tuple[NDArray[np.float32], NDArray[np.float32] | None]:
        """Transfer uint8 BGR crops to GPU, normalize to ImageNet NCHW FP32 on CUDA, and run TRT."""
        torch = self._torch
        n = int(u8_batch.shape[0])
        u8_view = self._u8_buf[:n]
        in_view = self._in_buf[:n]
        out_view = self._out_buf[:n]
        emb_view = self._emb_buf[:n] if self._emb_buf is not None else None
        if self._dynamic:
            self._context.set_input_shape(self._in_name, (n, *self._in_tail))
            self._context.set_tensor_address(self._in_name, int(in_view.data_ptr()))
            self._context.set_tensor_address(self._out_name, int(out_view.data_ptr()))
            if self._emb_name is not None and emb_view is not None:
                self._context.set_tensor_address(self._emb_name, int(emb_view.data_ptr()))
        with torch.cuda.device(self._in_buf.device), torch.cuda.stream(self._stream):
            u8_view.copy_(torch.from_numpy(u8_batch), non_blocking=True)
            rgb = u8_view[..., [2, 1, 0]].permute(0, 3, 1, 2).to(torch.float32)
            rgb.mul_(self._inv_std_255_gpu).sub_(self._mean_div_std_gpu)
            in_view.copy_(rgb)
            ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 returned False")
        self._stream.synchronize()
        probs = out_view.detach().cpu().numpy().copy()
        embs = (
            emb_view.detach().cpu().numpy().copy()
            if need_embedding and emb_view is not None
            else None
        )
        return probs, embs

    def predict_tensor(self, arr: NDArray[np.float32]) -> NDArray[np.float32]:
        with self._lock:
            probs, _ = self._run_batch_locked(arr, need_embedding=False)
            return probs[0]

    def predict_crop(self, crop_bgr: NDArray[np.uint8]) -> dict[str, float]:
        return self.predict_crops([crop_bgr])[0]

    def predict_crops(
        self,
        crops_bgr: Sequence[NDArray[np.uint8]],
        *,
        is_mono_flags: Sequence[bool] | None = None,
    ) -> list[dict[str, float]]:
        if not crops_bgr:
            return []
        u8_all = _letterbox_batch_u8(crops_bgr, self.meta, is_mono_flags=is_mono_flags)
        all_probs: list[NDArray[np.float32]] = []
        with self._lock:
            for start in range(0, len(crops_bgr), self._max_batch):
                chunk = u8_all[start : start + self._max_batch]
                probs, _ = self._run_u8_batch_locked(chunk, need_embedding=False)
                all_probs.append(probs)
        merged = np.concatenate(all_probs, axis=0)
        return [
            {name: float(prob) for name, prob in zip(self.classes, row, strict=True)}
            for row in merged
        ]

    def predict_crop_with_embedding(
        self, crop_bgr: NDArray[np.uint8]
    ) -> tuple[dict[str, float], NDArray[np.float32] | None]:
        u8 = _letterbox_batch_u8([crop_bgr], self.meta)
        with self._lock:
            probs, embs = self._run_u8_batch_locked(u8, need_embedding=True)
        emb = _l2_normalize(embs[0]) if embs is not None else None
        return (
            {name: float(prob) for name, prob in zip(self.classes, probs[0], strict=True)},
            emb,
        )


class OnnxClassifier:
    """Runs an exported ONNX multi-label classifier reading preprocessing & classes from metadata."""

    def __init__(self, model_path: str):
        try:
            import torch  # noqa: F401 - ensures CUDA/cuDNN DLLs are registered for ORT
        except Exception:
            pass
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(directory="")
            except Exception:
                pass

        self.name = Path(model_path).stem
        self.meta = read_onnx_metadata(model_path)
        self.classes = self.meta.classes
        self.img_size = self.meta.img_size

        avail = ort.get_available_providers()
        preferred = [
            p
            for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
            if p in avail
        ] or ["CPUExecutionProvider"]

        options = ort.SessionOptions()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        model_bytes, emb_name = _prepare_classifier_onnx(
            Path(model_path), dynamic_batch=True, include_embedding=True
        )
        self._emb_name: str | None = emb_name

        try:
            self._session = ort.InferenceSession(
                model_bytes, sess_options=options, providers=preferred
            )
        except Exception as err:
            logger.warning(
                "Classifier accelerator open failed (%s); falling back to CPUExecutionProvider",
                err,
            )
            self._session = ort.InferenceSession(
                model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
            )

        self.backend = f"ONNX ({self._session.get_providers()[0]})"
        self._lock = Lock()
        logger.info(
            "Loaded ONNX classifier %s (%dx%d, classes=%s, embedding=%s, providers=%s)",
            Path(model_path).name,
            self.img_size,
            self.img_size,
            list(self.classes),
            self._emb_name is not None,
            self._session.get_providers(),
        )

    @property
    def has_embedding(self) -> bool:
        return self._emb_name is not None

    def predict_tensor(self, arr: NDArray[np.float32]) -> NDArray[np.float32]:
        with self._lock:
            return self._session.run(
                [self.meta.output_name], {self.meta.input_name: arr}
            )[0][0]

    def predict_crop(self, crop_bgr: NDArray[np.uint8]) -> dict[str, float]:
        arr = _preprocess_crop(crop_bgr, self.meta)
        probs = self.predict_tensor(arr)
        return {name: float(prob) for name, prob in zip(self.classes, probs, strict=True)}

    def predict_crops(self, crops_bgr: Sequence[NDArray[np.uint8]]) -> list[dict[str, float]]:
        if not crops_bgr:
            return []
        batch_arr = np.ascontiguousarray(
            np.concatenate([_preprocess_crop(c, self.meta) for c in crops_bgr], axis=0),
            dtype=np.float32,
        )
        with self._lock:
            probs = self._session.run(
                [self.meta.output_name], {self.meta.input_name: batch_arr}
            )[0]
        return [
            {name: float(prob) for name, prob in zip(self.classes, row, strict=True)}
            for row in probs
        ]

    def predict_crop_with_embedding(
        self, crop_bgr: NDArray[np.uint8]
    ) -> tuple[dict[str, float], NDArray[np.float32] | None]:
        arr = _preprocess_crop(crop_bgr, self.meta)
        with self._lock:
            if self._emb_name is not None:
                probs_out, emb_out = self._session.run(
                    [self.meta.output_name, self._emb_name],
                    {self.meta.input_name: arr},
                )
                return (
                    {name: float(prob) for name, prob in zip(self.classes, probs_out[0], strict=True)},
                    _l2_normalize(emb_out[0]),
                )
            probs_out = self._session.run(
                [self.meta.output_name], {self.meta.input_name: arr}
            )[0][0]
            return (
                {name: float(prob) for name, prob in zip(self.classes, probs_out, strict=True)},
                None,
            )


def open_classifier(
    model_path: str,
    *,
    prefer_tensorrt: bool = False,
    cache_directory: Path | None = None,
    max_batch: int = MAX_CLASSIFIER_BATCH,
) -> TrtClassifier | OnnxClassifier:
    """Open a classifier using cached batched FP16 TensorRT `.engine` when enabled, else ONNX Runtime."""
    if prefer_tensorrt:
        try:
            import tensorrt as trt
            import torch

            if torch.cuda.is_available():
                src = Path(model_path)
                meta = read_onnx_metadata(model_path)
                cache_dir = cache_directory or (src.parent / "trt_cache")
                trt_ver = trt.__version__.split(".")[0]
                dev_tag = f"sm{''.join(map(str, torch.cuda.get_device_capability(0)))}"
                eng_name = f"{src.stem}_{_file_sha12(src)}_emb_b{max_batch}_trt{trt_ver}_{dev_tag}_fp16.engine"
                engine_path = cache_dir / eng_name
                if not engine_path.is_file():
                    build_trt_fp16_engine(
                        src, engine_path, max_batch=max_batch, include_embedding=True
                    )
                return TrtClassifier(model_path, engine_path, meta)
        except Exception as err:
            logger.warning(
                "TensorRT FP16 classifier unavailable for %s (%s); falling back to ONNX Runtime",
                Path(model_path).name,
                err,
            )
    return OnnxClassifier(model_path)


def resolve_classifier_thresholds(
    classes: tuple[str, ...], confidence: float | dict[str, float]
) -> dict[str, float]:
    if not isinstance(confidence, dict):
        return {name: float(confidence) for name in classes}
    unknown = set(confidence) - set(classes)
    if unknown:
        raise ValueError(
            f"Unknown classifier classes: {', '.join(sorted(unknown))}. "
            f"Available classes: {', '.join(classes)}"
        )
    return {name: float(threshold) for name, threshold in confidence.items()}


@dataclass(frozen=True)
class _ClassifierStage:
    runner: TrtClassifier | OnnxClassifier
    padding: float
    min_box_px: int
    interval: float
    thresholds: dict[str, float]
    sources: frozenset[str] | None  # None = run on every source of this detector


class AsyncObservationHook:
    """Offload per-frame Stage-1 observation consumers (e.g. TrackIdentifier) off the GPU loop."""

    def __init__(
        self,
        callback: Callable[[str, Observation], None],
        *,
        maxsize: int = 4,
        name: str = "stage1-identities",
    ) -> None:
        self._callback = callback
        self._queue: Queue[list[tuple[str, Observation]] | None] = Queue(maxsize=maxsize)
        self._stop = Event()
        self._thread = Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit_batch(self, items: list[tuple[str, Observation]]) -> None:
        if not items or self._stop.is_set():
            return
        while True:
            try:
                self._queue.put_nowait(items)
                return
            except Full:
                try:
                    self._queue.get_nowait()
                except Empty:
                    return

    def __call__(self, source: str, observation: Observation) -> None:
        self.submit_batch([(source, observation)])

    def _run(self) -> None:
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                return
            for source, obs in item:
                if self._stop.is_set():
                    return
                try:
                    self._callback(source, obs)
                except Exception:
                    logger.exception("Async Stage-1 observer failed for %s", source)

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                break
        try:
            self._queue.put_nowait(None)
        except Full:
            pass
        self._thread.join(timeout=2.0)


class TwoStageDetector:
    """Wraps a Stage-1 ObjectDetector (YOLO detect/segment) with one or more Stage-2 classifiers.

    Supports per-camera routing (`sources` on each `ClassifierConfig`), per-stage rate limiting
    (`interval`), `on_stage1` forwarding for `TrackIdentifier`, `on_preview` publishing so
    LivePreview shows both Stage-1 cow outlines/identities and Stage-2 event boxes, and
    optional 1-deep Stage-1/Stage-2 pipelining (`overlap_stage2=True`) so YOLO and DINOv2
    overlap concurrently on separate CUDA streams.
    """

    def __init__(
        self,
        stage1: ObjectDetector,
        stages: Sequence[tuple[TrtClassifier | OnnxClassifier, ClassifierConfig, frozenset[str] | None]],
        on_stage1: Callable[[str, Observation], None] | None = None,
        on_preview: Callable[[str, Observation], None] | None = None,
        *,
        overlap_stage2: bool = False,
    ):
        self.stage1 = stage1
        self._stages = tuple(
            _ClassifierStage(
                runner=runner,
                padding=float(cfg.padding),
                min_box_px=int(cfg.min_box_px),
                interval=float(cfg.interval),
                thresholds=resolve_classifier_thresholds(runner.classes, cfg.confidence),
                sources=src_filter,
            )
            for runner, cfg, src_filter in stages
        )
        self._on_stage1 = on_stage1
        self._on_preview = on_preview
        self._overlap_stage2 = bool(overlap_stage2)
        self._stage2_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage2-dinov2")
            if self._overlap_stage2
            else None
        )
        self._pending_stage2: Future[dict[str, tuple[Observation, ...]]] | None = None
        self._last_run: dict[tuple[int, str], float] = {}
        self._summarised_at = perf_counter()
        self._frames = 0
        self._crops = 0
        self._busy_ms = 0.0

    def close(self) -> None:
        pending = self._pending_stage2
        self._pending_stage2 = None
        if pending is not None:
            try:
                pending.result(timeout=5.0)
            except Exception:
                pass
        if self._stage2_pool is not None:
            self._stage2_pool.shutdown(wait=False)
            self._stage2_pool = None

    def stage_for_label(
        self, label: str
    ) -> tuple[TrtClassifier | OnnxClassifier, float] | None:
        """Return the `(runner, padding)` responsible for a Stage-2 class label."""
        for st in self._stages:
            if label in st.thresholds or label in st.runner.classes:
                return st.runner, st.padding
        return None

    def _dispatch_stage1_hook(
        self, stage1_out: dict[str, tuple[Observation, ...]]
    ) -> None:
        if self._on_stage1 is None:
            return
        if isinstance(self._on_stage1, AsyncObservationHook):
            batch_items = [
                (source, observations[-1])
                for source, observations in stage1_out.items()
                if observations
            ]
            self._on_stage1.submit_batch(batch_items)
            return
        for source, observations in stage1_out.items():
            if observations:
                self._on_stage1(source, observations[-1])

    def detect(self, frames: Frames) -> dict[str, tuple[Observation, ...]]:
        # Stage 1 runs while any previous batch's Stage 2 executes concurrently on stage2-dinov2.
        stage1_out = self.stage1.detect(frames)
        self._dispatch_stage1_hook(stage1_out)
        if not self._overlap_stage2 or self._stage2_pool is None:
            return self._classify_stage1(stage1_out)
        prev_future = self._pending_stage2
        prev_result: dict[str, tuple[Observation, ...]] = (
            prev_future.result() if prev_future is not None else {}
        )
        self._pending_stage2 = self._stage2_pool.submit(
            self._classify_stage1, stage1_out
        )
        return prev_result

    def _classify_stage1(
        self, stage1_out: dict[str, tuple[Observation, ...]]
    ) -> dict[str, tuple[Observation, ...]]:
        started = perf_counter()
        mapped: dict[str, tuple[Observation, ...]] = {}
        cls_boxes_by_src: dict[str, list[BoundingBox]] = {}
        conf_by_src: dict[str, dict[str, float]] = {}
        ran_sources: set[str] = set()
        mono_cache: dict[str, bool] = {}
        crops_in_batch = 0

        # Collect all crops across active cameras per classifier stage so each stage executes in ONE GPU batch!
        for stage_idx, st in enumerate(self._stages):
            stage_crops: list[NDArray[np.uint8]] = []
            stage_mono: list[bool] = []
            stage_meta: list[tuple[str, BoundingBox]] = []
            for source, observations in stage1_out.items():
                if not observations:
                    continue
                if st.sources is not None and source not in st.sources:
                    continue
                if st.interval > 0.0:
                    last = self._last_run.get((stage_idx, source), -1e9)
                    if (started - last) < st.interval:
                        continue
                    self._last_run[(stage_idx, source)] = started
                ran_sources.add(source)
                latest = observations[-1]
                img = latest.image
                if img is None:
                    continue
                frame_mono = mono_cache.get(source)
                if frame_mono is None:
                    # Check monochrome once per camera frame on a tiny strided sample (<0.05 ms)
                    frame_mono = is_monochrome(img[::8, ::8] if min(img.shape[:2]) >= 64 else img)
                    mono_cache[source] = frame_mono
                h, w = img.shape[:2]
                for box in latest.boxes:
                    if (box.x2 - box.x1) < st.min_box_px or (box.y2 - box.y1) < st.min_box_px:
                        continue
                    px1, py1, px2, py2 = expand_box(
                        box.x1, box.y1, box.x2, box.y2, st.padding, w, h
                    )
                    crop = img[py1:py2, px1:px2]
                    if crop.size == 0:
                        continue
                    stage_crops.append(crop)
                    stage_mono.append(frame_mono)
                    stage_meta.append((source, box))

            if not stage_crops:
                continue
            crops_in_batch += len(stage_crops)
            if isinstance(st.runner, TrtClassifier):
                batch_probs = st.runner.predict_crops(stage_crops, is_mono_flags=stage_mono)
            elif hasattr(st.runner, "predict_crops"):
                batch_probs = st.runner.predict_crops(stage_crops)
            else:
                batch_probs = [st.runner.predict_crop(c) for c in stage_crops]

            for (source, box), probs in zip(stage_meta, batch_probs, strict=True):
                src_boxes = cls_boxes_by_src.setdefault(source, [])
                src_conf = conf_by_src.setdefault(source, {})
                for name, threshold in st.thresholds.items():
                    score = probs[name]
                    if score >= threshold:
                        src_boxes.append(
                            BoundingBox(
                                box.x1,
                                box.y1,
                                box.x2,
                                box.y2,
                                name,
                                score,
                                box.track_id,
                                box.outline,
                            )
                        )
                        src_conf[name] = max(src_conf.get(name, 0.0), score)

        for source, observations in stage1_out.items():
            if not observations:
                mapped[source] = observations
                continue
            latest = observations[-1]
            detected = tuple(cls_boxes_by_src.get(source, ()))
            confidences = conf_by_src.get(source, {})
            if self._on_preview is not None:
                preview_boxes = (*latest.boxes, *detected)
                self._on_preview(
                    source,
                    Observation(latest.date, latest.image, confidences, boxes=preview_boxes),
                )
            context = tuple(
                Observation(obs.date, obs.image, {}, boxes=detected)
                for obs in observations[:-1]
            )
            mapped[source] = (
                *context,
                Observation(latest.date, latest.image, confidences, boxes=detected),
            )

        elapsed_ms = (perf_counter() - started) * 1000.0
        self._frames += len(ran_sources)
        self._crops += crops_in_batch
        self._busy_ms += elapsed_ms
        if perf_counter() - self._summarised_at >= SUMMARY_SECONDS and self._frames > 0:
            logger.info(
                "Classifier (2-stage): %d frame(s), %d crop(s) over %.0fs; %.1fms/frame, %.1fms/crop",
                self._frames,
                self._crops,
                perf_counter() - self._summarised_at,
                self._busy_ms / self._frames,
                self._busy_ms / max(1, self._crops),
            )
            self._summarised_at = perf_counter()
            self._frames = 0
            self._crops = 0
            self._busy_ms = 0.0

        return mapped
