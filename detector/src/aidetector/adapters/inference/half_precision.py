"""Make an ONNX model half as large, for an accelerator."""

from pathlib import Path

from aidetector.adapters.inference.helper import run_helper
from aidetector.adapters.inference.prepared_models import PreparedModels, content_key

CONVERSION_TIMEOUT = 600.0


def half_precision(path: str, models: PreparedModels) -> str:
    """The file of the model in half precision, which takes half the memory and
    still takes and gives float32, or the model itself when it cannot be
    converted. On 60 pictures of cows no two were 0.002 more or less alike."""
    import onnx
    import onnxruntime

    def make(folder: Path) -> None:
        # What a conversion takes of a process stays with it: more than the model
        # in half precision saves.
        output = str(folder / "model.onnx")
        run_helper(convert, path, output, timeout=CONVERSION_TIMEOUT, stop=models.stop)

    made_with = {
        "precision": 16,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
    }
    folder = models.faster(content_key(made_with, Path(path)), make, now=True)
    return path if folder is None else str(folder / "model.onnx")


def convert(path: str, output: str) -> None:
    """Runs in a helper."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    model = convert_float_to_float16(onnx.load(path), keep_io_types=True)
    # The conversion appends input casts after their consumers.
    OnnxModel(model).topological_sort()
    onnx.checker.check_model(model)
    onnx.save(model, output)
