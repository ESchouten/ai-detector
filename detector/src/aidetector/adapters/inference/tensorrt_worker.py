"""Short-lived SDK export and GPU smoke test; the parent publishes the engine."""

import faulthandler
import json
import logging
import os
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, cast

from aidetector.adapters.inference.parent_control import exit_with_parent

if TYPE_CHECKING:
    from ultralytics.engine.results import Results

logger = logging.getLogger(__name__)
TRACE_INTERVAL = 60.0


def build_and_test(request: dict) -> None:
    logger.info("TensorRT preparation: importing NumPy")
    import numpy as np

    logger.info(
        "TensorRT preparation: NumPy %s ready; importing inference libraries",
        np.__version__,
    )
    from ultralytics import YOLO

    from aidetector.adapters.inference.onnx import ModelRequirements, inference_runtime
    from aidetector.configuration.settings import OnnxConfig

    logger.info("TensorRT preparation: inference libraries ready")
    # Stack snapshots read the main thread without the GIL; during the
    # Python-heavy export one crashed the helper (access violation in onnxslim).
    faulthandler.cancel_dump_traceback_later()
    arguments = request["export"]
    checkpoint = request["checkpoint"]
    requirements = (
        ModelRequirements(checkpoint, arguments["imgsz"], arguments["batch"]),
    )
    with inference_runtime(OnnxConfig(), requirements, "cuda"):
        logger.info("TensorRT preparation: loading checkpoint %s", checkpoint)
        model = YOLO(checkpoint, task=request["task"])
        logger.info(
            "TensorRT preparation: exporting and building engine; settings=%s",
            arguments,
        )
        exported = model.export(**arguments)
        logger.info(
            "TensorRT preparation: engine export complete; loading GPU test model"
        )
        del model
        model = YOLO(str(exported), task=request["task"])
        size = arguments["imgsz"]
        for count in sorted({1, arguments["batch"]}):
            for height in sorted({size, max(32, size // 2 // 32 * 32)}):
                logger.info(
                    "TensorRT GPU test: batch=%d; image=%dx%d", count, height, size
                )
                images = [
                    np.zeros((height, size, 3), dtype=np.uint8) for _ in range(count)
                ]
                # Only a request for embeddings returns tensors instead of results.
                results = cast(
                    "list[Results]",
                    model.predict(
                        images,
                        device=0,
                        imgsz=size,
                        batch=count,
                        rect=True,
                        verbose=False,
                    ),
                )
                # A model that finds turned boxes, as a text detector does,
                # returns those and no upright ones.
                found = [
                    result.boxes if result.obb is None else result.obb
                    for result in results
                ]
                if len(found) != count or any(
                    boxes is None or not np.isfinite(boxes.cpu().numpy().data).all()
                    for boxes in found
                ):
                    raise RuntimeError(
                        "TensorRT GPU smoke test produced invalid detection results"
                    )
        logger.info(
            "TensorRT GPU smoke test passed (batch 1..%d, square and rectangular inputs)",
            arguments["batch"],
        )


def run_helper(request_path: Path) -> int:
    # Enable diagnostics before importing inference libraries: a native import
    # can hang without ever raising a Python exception.
    faulthandler.enable()
    faulthandler.dump_traceback_later(TRACE_INTERVAL, repeat=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    Thread(target=exit_with_parent, daemon=True, name="parent-control").start()
    try:
        logger.info("TensorRT helper started; pid=%d", os.getpid())
        logger.info(
            "Python thread stacks are recorded every %.0fs until the inference libraries are loaded; a snapshot alone does not indicate a failure",
            TRACE_INTERVAL,
        )
        build_and_test(json.loads(request_path.read_text(encoding="utf-8")))
        return 0
    except Exception:
        logger.exception("TensorRT preparation failed")
        return 1
    finally:
        faulthandler.cancel_dump_traceback_later()
