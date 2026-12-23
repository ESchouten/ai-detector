import sys

import numpy as np
import pytest
from ultralytics import YOLO

from aidetector.adapters.inference.onnx import (
    InferenceOptions,
    ModelRequirements,
    inference_runtime,
)
from aidetector.adapters.inference.text import open_finder
from aidetector.configuration.settings import OnnxConfig


def test_a_real_text_detector_runs_as_a_detectors_model_and_gives_its_words_corners(
    tmp_path,
):
    # Untaught, so what it finds means nothing: this is how it is asked.
    checkpoint = tmp_path / "words.pt"
    YOLO("yolo26n-obb.yaml").save(checkpoint)
    onnx = OnnxConfig()
    models = (ModelRequirements(str(checkpoint), image_size=64, batch_size=1),)
    cache = tmp_path / "prepared"
    with (
        inference_runtime(onnx, models, "default") as options,
        open_finder(
            str(checkpoint), 64, 0.0, onnx, "default", options, cache
        ) as finder,
    ):
        corners = finder(np.full((48, 64, 3), 90, np.uint8))

        assert corners.dtype == np.float32
        assert corners.shape[1:] == (4, 2) and len(corners)
        # Converted for this computer, as a detector's checkpoint is.
        prepared = "model.mlpackage" if sys.platform == "darwin" else "model.onnx"
        assert [path.name for path in cache.glob("*/*")] == [prepared]


def test_a_text_detector_is_offered_for_a_tensorrt_engine_as_a_detectors_model_is(
    tmp_path,
):
    checkpoint = tmp_path / "words.pt"
    YOLO("yolo26n-obb.yaml").save(checkpoint)
    offered = []

    class Engines:
        def prepare(self, config, onnx, batch, options):
            offered.append((config.model, config.task, config.imgsz, batch))
            # None yet: built for the next start, PyTorch runs it meanwhile.

    with open_finder(
        str(checkpoint),
        64,
        0.0,
        OnnxConfig(),
        "cuda",
        InferenceOptions(),
        tmp_path / "prepared",
        engines=Engines(),
    ) as finder:
        assert offered == [(str(checkpoint), "obb", 64, 1)]
        assert len(finder(np.full((48, 64, 3), 90, np.uint8)))
    assert not (tmp_path / "prepared").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML runs on a Mac")
def test_text_detector_switches_to_rectangular_core_ml_for_widescreen_pictures(
    tmp_path,
):
    checkpoint = tmp_path / "words.pt"
    YOLO("yolo26n-obb.yaml").save(checkpoint)
    onnx = OnnxConfig()
    models = (ModelRequirements(str(checkpoint), image_size=128, batch_size=1),)
    cache = tmp_path / "prepared"
    with (
        inference_runtime(onnx, models, "default") as options,
        open_finder(
            str(checkpoint), 128, 0.0, onnx, "default", options, cache
        ) as finder,
    ):
        square_model = finder._model
        assert square_model.predictor.model.imgsz == [128, 128]
        corners = finder(np.full((72, 128, 3), 90, np.uint8))
        assert corners.dtype == np.float32
        assert corners.shape[1:] == (4, 2)
        assert finder._model is not square_model
        assert square_model.predictor is None
        assert finder._model.predictor.model.imgsz == [96, 128]
    assert finder._model.predictor is None
