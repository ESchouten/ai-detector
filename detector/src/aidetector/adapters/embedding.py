"""Run an ONNX image model on pictures: of individuals, or of an event's boxes.

The model takes float32 RGB pictures as N×3×H×W and returns one embedding per
picture as N×D, or one per token as N×T×D, of which the first is the
picture's. A model that takes pictures of any size is given square ones of the
size it is opened with. Its metadata may set `mean` and `std`, three
comma-separated values each on the 0 to 1 scale, for the normalisation it was
trained with; ImageNet's are used otherwise. A picture is stretched to the
model's size, unless the metadata sets `letterbox`, a grey from 0 to 255: then
it keeps its proportions, centred on that grey, as the model was trained.

A model that also judges what a picture shows names its classes in the
metadata's `names`, a JSON list, and has two named outputs: `embedding`, as
above, and `scores`, N×C with one probability from 0 to 1 per name. Its
metadata may set `margin`, the share of a box's width and height that was
added on each side of the pictures it was trained with.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.diagnostics import memory_in_use
from aidetector.domain.models import Pixels

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BOX_MARGIN = 0.35


def input_size(path: str) -> int:
    """The larger side of the model's input, for preparing execution providers."""
    import onnx

    model = onnx.load(path, load_external_data=False)
    dimensions = model.graph.input[0].type.tensor_type.shape.dim
    sizes = [dimension.dim_value for dimension in dimensions[2:]]
    if len(dimensions) != 4 or not all(sizes):
        raise ValueError(
            "The individuals model needs an N×3×H×W input with a fixed height and width"
        )
    return max(sizes)


def _open_batch(path: str) -> str | None:
    """The name of the model's batch dimension when it is left open."""
    import onnx

    try:
        model = onnx.load(path, load_external_data=False)
    except OSError:
        # ONNX Runtime says what is wrong with the file when it opens it.
        return None
    batch = model.graph.input[0].type.tensor_type.shape.dim[0]
    return None if batch.HasField("dim_value") else batch.dim_param or None


def model_key(path: str) -> str:
    """Name embeddings by the model file that made them."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(2**20):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _triple(metadata: dict[str, str], key: str, default: tuple[float, ...]):
    if key not in metadata:
        return np.asarray(default, np.float32)
    values = [float(value) for value in metadata[key].split(",")]
    if len(values) != 3:
        raise ValueError(f"The individuals model's {key} needs three values")
    return np.asarray(values, np.float32)


def _names(metadata: dict[str, str]) -> tuple[str, ...]:
    if "names" not in metadata:
        return ()
    names = json.loads(metadata["names"])
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("The model's names must be a JSON list of distinct classes")
    return tuple(names)


def processor_session(path: str) -> Any:
    """An ONNX Runtime session on the processor, bypassing any active
    accelerator wrapper installed on `ort.InferenceSession`."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    # Camera capture and the detectors need the processor between runs.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    # Both hold the memory of a run until the next, and make it no faster.
    options.enable_mem_pattern = options.enable_cpu_mem_arena = False
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = min(4, max(2, (os.cpu_count() or 4) // 2))
    factory = getattr(ort.InferenceSession, "__wrapped__", ort.InferenceSession)
    try:
        return factory(path, sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as error:
        # ONNX Runtime's own errors share no narrower base.
        raise RuntimeError(f"Could not open {Path(path).name}: {error}") from error


class EmbeddingModel:
    """One ONNX Runtime or TensorRT session, shared by the delivery workers.

    Create it inside the inference runtime's scope, which supplies execution
    providers, with an already-opened `session`, or with `processor` anywhere,
    to run on the processor. When the accelerator rejects the model, it falls
    back to the processor with a warning. ONNX Runtime allows concurrent runs
    on one session. `size` is the side of the pictures given to a model that
    takes any size; their embeddings are kept apart from another size's.
    """

    def __init__(
        self,
        path: str,
        key: str,
        size: int | None = None,
        processor: bool = False,
        session: Any = None,
    ):
        if session is not None:
            self._session: Any = session
        elif processor:
            self._session = processor_session(path)
        else:
            import onnxruntime as ort

            options = ort.SessionOptions()
            if "CoreMLExecutionProvider" in ort.get_available_providers() and (
                open_batch := _open_batch(path)
            ):
                # Core ML cannot plan a model whose batch is left open, such as
                # a vision transformer, whose reshapes depend on it; one
                # picture at a time it runs the whole model.
                options.add_free_dimension_override_by_name(open_batch, 1)
            try:
                self._session = ort.InferenceSession(path, sess_options=options)
            except Exception as error:
                # ONNX Runtime's own errors share no narrower base.
                logger.warning(
                    "Could not open embedding model %s on the accelerator (%s); "
                    "falling back to the processor",
                    key,
                    error,
                )
                self._session = processor_session(path)
        self.providers: tuple[str, ...] = tuple(self._session.get_providers())
        model_input = self._session.get_inputs()[0]
        self._input = model_input.name
        batch, _, height, width = model_input.shape
        if isinstance(height, int) and isinstance(width, int):
            self.key = key
            self._size = (width, height)
        elif size is None:
            raise ValueError(
                "The model takes pictures of any size and needs to be told which"
            )
        else:
            self.key = f"{key}-{size}"
            self._size = (size, size)
        # A fixed batch of one takes its pictures one at a time.
        self._batch = 1 if batch == 1 else None
        metadata = self._session.get_modelmeta().custom_metadata_map
        self._mean = _triple(metadata, "mean", IMAGENET_MEAN)
        self._std = _triple(metadata, "std", IMAGENET_STD)
        # Precomputed float32 lookup tables (RGB channel x 256 uint8 values) turn
        # BGR uint8 -> normalised RGB float32 CHW into one allocation instead of six.
        ramp = np.arange(256, dtype=np.float32) / np.float32(255.0)
        self._lut = ((ramp[None, :] - self._mean[:, None]) / self._std[:, None]).astype(
            np.float32
        )
        self._run_uint8 = getattr(self._session, "run_uint8", None)
        letterbox = metadata.get("letterbox")
        self._letterbox = None if letterbox is None else int(letterbox)
        self.names = _names(metadata)
        self.margin = float(metadata.get("margin", BOX_MARGIN))
        if self.margin < 0:
            raise ValueError("The model's margin cannot be negative")
        outputs = [output.name for output in self._session.get_outputs()]
        if self.names and not {"embedding", "scores"} <= set(outputs):
            raise ValueError(
                "A model with names needs outputs called embedding and scores"
            )
        self._outputs = ["embedding", "scores"] if self.names else outputs[:1]
        logger.info(
            "Embedding model %s ready (%dx%d, %s); %s",
            self.key,
            self._size[0],
            self._size[1],
            "stretched" if self._letterbox is None else f"letterbox={self._letterbox}",
            memory_in_use(),
        )
        if self.names:
            # Find a model that breaks its contract now, not at the first event.
            self.infer([np.full((*self._size[::-1], 3), 114, np.uint8)])

    def close(self) -> None:
        if (close := getattr(self._session, "close", None)) is not None:
            close()

    def _resized(self, image: Pixels) -> Pixels:
        height, width = image.shape[:2]
        size = self._size
        if self._letterbox is not None:
            scale = min(size[0] / width, size[1] / height)
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
        shrinking = width > size[0] or height > size[1]
        resized = cv2.resize(
            image,
            size,
            interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC,
        )
        if self._letterbox is not None:
            boxed = np.full((*self._size[::-1], 3), self._letterbox, np.uint8)
            left, top = (self._size[0] - size[0]) // 2, (self._size[1] - size[1]) // 2
            boxed[top : top + size[1], left : left + size[0]] = resized
            return boxed
        return resized

    def _pixels(self, image: Pixels) -> NDArray[np.float32]:
        resized = self._resized(image)
        h, w = resized.shape[:2]
        out = np.empty((3, h, w), dtype=np.float32)
        lut = self._lut
        # BGR -> RGB while normalising through the 256-entry LUT.
        np.take(lut[0], resized[:, :, 2], out=out[0])
        np.take(lut[1], resized[:, :, 1], out=out[1])
        np.take(lut[2], resized[:, :, 0], out=out[2])
        return out

    def infer(
        self, images: Sequence[Pixels]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32] | None]:
        """L2-normalised embeddings of BGR pictures, one row each, and the
        probability of each of the model's names, for a model that has them.
        Raises a RuntimeError when the model fails."""
        if self._run_uint8 is not None:
            batch = np.stack([self._resized(image) for image in images])
            size = self._batch or len(batch)
            try:
                runs = [
                    self._run_uint8(
                        self._outputs,
                        batch[start : start + size],
                        self._mean,
                        self._std,
                    )
                    for start in range(0, len(batch), size)
                ]
            except Exception as error:
                raise RuntimeError(f"Model {self.key} failed: {error}") from error
        else:
            pixels = np.stack([self._pixels(image) for image in images])
            size = self._batch or len(pixels)
            try:
                runs = [
                    self._session.run(
                        self._outputs, {self._input: pixels[start : start + size]}
                    )
                    for start in range(0, len(pixels), size)
                ]
            except Exception as error:
                # ONNX Runtime's own errors share no narrower base.
                raise RuntimeError(f"Model {self.key} failed: {error}") from error
        vectors = np.concatenate([run[0] for run in runs]).astype(np.float32)
        if vectors.ndim == 3:
            vectors = vectors[:, 0]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # A picture the model gives no direction for is like nothing, instead
        # of numbers that spoil every comparison made with it.
        broken = ~np.isfinite(norms[:, 0]) | (norms[:, 0] == 0)
        if broken.any():
            logger.warning(
                "Model %s gave no usable embedding for %d of %d picture(s)",
                self.key,
                int(broken.sum()),
                len(vectors),
            )
            vectors[broken], norms[broken] = 0, 1
        if not self.names:
            return vectors / norms, None
        scores = np.concatenate([run[1] for run in runs]).astype(np.float32)
        # Scores on another scale would read as always or never sure.
        if (
            scores.shape != (len(images), len(self.names))
            or not ((scores >= 0) & (scores <= 1)).all()
        ):
            raise ValueError(
                "The model's scores must be one probability per name for each picture"
            )
        return vectors / norms, scores

    def embed(self, images: Sequence[Pixels]) -> NDArray[np.float32]:
        """L2-normalised embeddings of BGR pictures, one row each."""
        return self.infer(images)[0]
