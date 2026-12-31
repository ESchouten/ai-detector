"""Compile models for a Windows ML accelerator.

Its provider may compile a model at the first pictures, for minutes, and again
in every new process; monitoring would take that for a detector that hangs. So
a helper compiles and tests it first.
"""

import logging
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

from aidetector.adapters.inference.helper import run_helper
from aidetector.adapters.inference.prepared_models import PreparedModels, content_key

logger = logging.getLogger(__name__)
COMPILE_TIMEOUT = 1800.0
# Monitoring restarts a detector after two minutes without a finished batch.
FIRST_RUN_LIMIT = 60.0


def compiled(
    source: Path, settings: dict[str, Any], runtime: str, models: PreparedModels
) -> Path | None:
    """The folder of the compiled model, which is empty when the accelerator
    compiles nothing but runs the model well enough, or None when neither is
    known yet. The settings are what `compile_and_test` is given."""

    def make(folder: Path) -> None:
        run_helper(
            compile_and_test,
            str(source),
            str(folder / source.name),
            settings,
            timeout=COMPILE_TIMEOUT,
            stop=models.stop,
        )

    return models.faster(
        content_key({"onnxruntime": runtime, **settings}, source), make
    )


def picture_heights(size: int) -> list[int]:
    """Square, 4:3 and 16:9 camera pictures, letterboxed to the model's stride."""
    return sorted({size, -(-size * 3 // 4 // 32) * 32, -(-size * 9 // 16 // 32) * 32})


def compile_and_test(model: str, output: str, settings: dict[str, Any]) -> None:
    """Runs in a helper."""
    import onnxruntime as ort

    for name, library in settings["libraries"].items():
        if sys.platform == "win32":
            # Kept open until the helper exits.
            os.add_dll_directory(str(Path(library).parent))
        ort.register_execution_provider_library(name, library)
    devices = ort.get_ep_devices()

    def session_options() -> Any:
        options = ort.SessionOptions()
        for provider, kind, provider_options in settings["accelerators"]:
            device = next(
                device
                for device in devices
                if device.ep_name == provider and str(device.device.type) == kind
            )
            options.add_provider_for_devices([device], provider_options)
        return options

    logger.info("Compiling %s for %s", model, settings["accelerators"])
    started = perf_counter()
    try:
        ort.ModelCompiler(
            session_options(),
            model,
            embed_compiled_data_into_model=True,
            flags=ort.OrtCompileApiFlags.ERROR_IF_NO_NODES_COMPILED,
        ).compile_to_file(output)
        logger.info("Compiled in %.1fs: %s", perf_counter() - started, output)
        model = output
    except Exception:
        # A provider without compiled models may still start fast enough; the
        # test decides. ONNX Runtime's errors share no narrower base.
        logger.exception("The accelerator did not compile the model; testing it as is")
        Path(output).unlink(missing_ok=True)
    started = perf_counter()
    session = ort.InferenceSession(model, sess_options=session_options())
    logger.info("Opened %s in %.1fs", Path(model).name, perf_counter() - started)
    run_first_batches(session, settings["image_sizes"], settings["batch"])


def run_first_batches(session: Any, image_sizes: list[int], batch: int) -> None:
    """Every batch size and picture shape must finish its first run in time."""
    import numpy as np

    images = session.get_inputs()[0]
    dtype = np.float16 if images.type == "tensor(float16)" else np.float32
    shapes = [
        (count, height, size)
        for size in image_sizes
        for height in picture_heights(size)
        for count in range(1, batch + 1)
    ]
    for count, height, size in shapes:
        started = perf_counter()
        outputs = session.run(
            None, {images.name: np.zeros((count, 3, height, size), dtype)}
        )
        elapsed = perf_counter() - started
        logger.info("Test: batch=%d; image=%dx%d; %.2fs", count, height, size, elapsed)
        if elapsed > FIRST_RUN_LIMIT:
            raise RuntimeError(
                f"A first batch of {count} at {height}x{size} took {elapsed:.0f}s"
            )
        if not np.isfinite(np.asarray(outputs[0], dtype=np.float32)).all():
            raise RuntimeError("The accelerator returned invalid results")
    logger.info("Every batch size and picture shape ran within %.0fs", FIRST_RUN_LIMIT)
