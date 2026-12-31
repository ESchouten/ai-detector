import logging

import onnxruntime as ort
import pytest

from aidetector.adapters.inference import compiled_models
from aidetector.adapters.inference.compiled_models import (
    compile_and_test,
    picture_heights,
    run_first_batches,
)
from aidetector.adapters.inference.helper import run_helper
from tests.support.onnx_model import write_detection_model


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model.onnx"
    write_detection_model(path)
    return path


def test_a_helper_tests_a_model_that_the_provider_does_not_compile_as_it_is(
    model, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    cpu = next(device for device in ort.get_ep_devices())
    settings = {
        "accelerators": [[cpu.ep_name, str(cpu.device.type), {}]],
        "libraries": {},
        "image_sizes": [96],
        "batch": 2,
    }
    output = tmp_path / "compiled.onnx"
    run_helper(compile_and_test, str(model), str(output), settings, timeout=120)
    assert "did not compile the model; testing it as is" in caplog.text
    assert "Test: batch=2; image=64x96" in caplog.text
    assert not output.exists()


def test_slow_first_batch_rejects_the_accelerator(model, monkeypatch):
    monkeypatch.setattr(compiled_models, "FIRST_RUN_LIMIT", 0.0)
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="first batch of 1 at 64x64"):
        run_first_batches(session, [64], 2)


@pytest.mark.parametrize(
    ("size", "heights"),
    [(640, [384, 480, 640]), (64, [64]), (96, [64, 96]), (320, [192, 256, 320])],
)
def test_tested_pictures_cover_square_and_camera_shapes(size, heights):
    assert picture_heights(size) == heights
