from datetime import datetime

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from aidetector.adapters.inference.contents import ContentsDetector
from aidetector.adapters.inference.loading import LoadedModel
from aidetector.bootstrap import run_application
from aidetector.configuration.detectors import ContainsConfig
from aidetector.configuration.settings import Config
from aidetector.domain.models import BoundingBox, Frame, Observation
from tests.support.onnx_model import write_detection_model
from tests.support.settings import watching

UPPER, LOWER = (0, 0, 40, 20), (0, 20, 40, 40)
CORNER, BESIDE = (0, 0, 10, 10), (44, 0, 64, 40)
TWO_COWS = ContainsConfig(
    model="cows.pt", confidence={"cow": 0.3}, count_min=2, share_min=0.15
)


def frame(second=0):
    return Frame(datetime(2026, 1, 1, second=second), np.zeros((64, 64, 3), np.uint8))


def mounting(score=0.7, box=(0, 0, 40, 40)):
    return BoundingBox(*box, "mounting", score)


class Finder:
    """Finds what each camera has in its box, in the order of the cameras."""

    def __init__(self, **boxes):
        self.boxes = boxes

    def detect(self, frames):
        return {
            camera: tuple(
                Observation(
                    frame.date,
                    frame.image,
                    {box.label: box.confidence for box in self.boxes[camera]}
                    if frame is seen[-1]
                    else {},
                    self.boxes[camera],
                )
                for frame in seen
            )
            for camera, seen in frames.items()
        }


class Cows:
    """A segmentation model that sees cows in these places, whole and filled."""

    names = {0: "cow", 1: "dog"}

    def __init__(self, *places, score=0.9, label=0):
        self.pictures = []
        self.found = [[*place, score, label] for place in places]

    def predict(self, source, **arguments):
        self.pictures += source
        masks = torch.zeros((len(self.found), 64, 64))
        for mask, (x1, y1, x2, y2, *_) in zip(masks, self.found, strict=True):
            mask[y1:y2, x1:x2] = 1
        return [
            Results(
                orig_img=picture,
                path="",
                names=self.names,
                boxes=torch.tensor(self.found, dtype=torch.float32).reshape(-1, 6),
                masks=masks,
            )
            for picture in source
        ]


@pytest.mark.parametrize(
    "cows, counts",
    [
        (Cows(UPPER, LOWER), True),
        (Cows(UPPER), False),
        (Cows(UPPER, (0, 0, 40, 24)), False),
        (Cows(UPPER, (0, 14, 40, 40)), True),
        (Cows(UPPER, CORNER), False),
        (Cows(UPPER, BESIDE), False),
        (Cows(UPPER, LOWER, score=0.2), False),
        (Cows(UPPER, LOWER, label=1), False),
        (Cows(), False),
    ],
)
def test_a_box_counts_when_enough_of_what_it_must_hold_fills_it(cows, counts):
    detector = ContentsDetector(Finder(pen=(mounting(),)), LoadedModel(cows), TWO_COWS)
    earlier, latest = detector.detect({"pen": (frame(0), frame(1))})["pen"]
    assert latest.confidence == ({"mounting": 0.7} if counts else {})
    assert latest.boxes == earlier.boxes == ((mounting(),) if counts else ())
    assert earlier.confidence == {}


def test_the_score_is_that_of_the_surest_box_that_counts():
    empty = mounting(0.95, BESIDE)
    detector = ContentsDetector(
        Finder(pen=(empty, mounting(0.7), mounting(0.8))),
        LoadedModel(Cows(UPPER, LOWER)),
        TWO_COWS,
    )
    [seen] = detector.detect({"pen": (frame(),)})["pen"]
    assert seen.boxes == (mounting(0.7), mounting(0.8))
    assert seen.confidence == {"mounting": 0.8}


def test_only_pictures_with_a_box_that_starts_events_are_looked_at_again():
    followed = BoundingBox(*UPPER, "cow", 0.9, track_id=1)
    cows = Cows()
    detector = ContentsDetector(
        Finder(empty=(), calm=(followed,), busy=(followed, mounting())),
        LoadedModel(cows),
        TWO_COWS,
        followed={"cow"},
    )
    frames = {camera: (frame(),) for camera in ("empty", "calm", "busy")}
    found = detector.detect(frames)
    assert [picture is frames["busy"][0].image for picture in cows.pictures] == [True]
    assert [seen.boxes for [seen] in found.values()] == [(), (followed,), (followed,)]
    assert found["busy"][0].confidence == {"cow": 0.9}


@pytest.mark.parametrize("count_min, recordings", [(2, 1), (3, 0)])
def test_a_recording_is_made_only_of_boxes_that_hold_enough(
    tmp_path, count_min, recordings
):
    write_detection_model(tmp_path / "mounting.onnx", box=(10, 10, 40, 50))
    write_detection_model(
        tmp_path / "cows.onnx",
        box=(10, 10, 40, 28),
        segment=True,
        detail=("calf", (10, 32, 40, 50)),
    )
    assert cv2.imwrite(str(tmp_path / "input.png"), frame().image)
    config = Config.model_validate(
        {
            **watching(
                "input.png",
                yolo={
                    "model": "mounting.onnx",
                    "imgsz": 64,
                    "frames_min": 1,
                    "contains": {
                        "model": "cows.onnx",
                        "confidence": 0.3,
                        "imgsz": 64,
                        "count_min": count_min,
                        "share_min": 0.4,
                    },
                },
                exporters={"disk": {}},
            ),
            "onnx": {"provider": "CPUExecutionProvider"},
        }
    )
    run_application(config, tmp_path, tmp_path)
    assert len(list(tmp_path.glob("detections/*/*/*/best.jpg"))) == recordings
