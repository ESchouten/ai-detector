import sys

import numpy as np
import pytest
from ultralytics import YOLO

from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.adapters.inference.runtime import inference_runtime
from aidetector.adapters.inference.text import open_finder
from aidetector.configuration.settings import OnnxConfig


def test_a_real_text_detector_runs_as_a_detectors_model_and_gives_its_words_corners(
    tmp_path,
    prepared,
):
    # Untaught, so what it finds means nothing: this is how it is asked.
    checkpoint = tmp_path / "words.pt"
    YOLO("yolo26n-obb.yaml").save(checkpoint)
    onnx = OnnxConfig()
    models = (ModelRequirements(str(checkpoint), image_size=64, batch_size=1),)
    with (
        inference_runtime(onnx, models, "default", prepared) as runtime,
        open_finder(str(checkpoint), 64, 0.0, runtime) as finder,
    ):
        corners = finder(np.full((48, 64, 3), 90, np.uint8))

        assert corners.dtype == np.float32
        assert corners.shape[1:] == (4, 2) and len(corners)
        # Converted for this computer, as a detector's checkpoint is.
        name = "model.mlpackage" if sys.platform == "darwin" else "model.onnx"
        assert [path.name for path in prepared.folder.glob("*/*")] == [name]


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML runs on a Mac")
def test_text_detector_switches_to_rectangular_core_ml_for_widescreen_pictures(
    tmp_path,
    prepared,
):
    checkpoint = tmp_path / "words.pt"
    YOLO("yolo26n-obb.yaml").save(checkpoint)
    onnx = OnnxConfig()
    models = (ModelRequirements(str(checkpoint), image_size=128, batch_size=1),)
    with (
        inference_runtime(onnx, models, "default", prepared) as runtime,
        open_finder(str(checkpoint), 128, 0.0, runtime) as finder,
    ):
        [square] = finder.model.models.values()
        assert square.predictor.model.imgsz == [128, 128]
        corners = finder(np.full((72, 128, 3), 90, np.uint8))
        assert corners.dtype == np.float32
        assert corners.shape[1:] == (4, 2)
        [wide] = finder.model.models.values()
        assert square.predictor is None
        assert wide.predictor.model.imgsz == [96, 128]
    assert wide.predictor is None
