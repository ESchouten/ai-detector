from types import SimpleNamespace

import pytest

from aidetector.bootstrap import _event_policies
from aidetector.configuration.detectors import YoloConfig
from aidetector.domain.policy import EventPolicy

DETECTOR = SimpleNamespace(classes={0: ("legs", 0.5), 1: ("tail_up", 0.5)})


def test_one_value_for_every_class_keeps_one_policy():
    policy, per_class = _event_policies(
        YoloConfig(model="m.pt", frames_min=2, timeout=4), DETECTOR
    )
    assert policy == EventPolicy(min_frames=2, inactivity_timeout=4)
    assert per_class is None


def test_a_class_a_map_leaves_out_has_the_default():
    _, per_class = _event_policies(
        YoloConfig(
            model="m.pt",
            frames_min={"tail_up": 5},
            timeout=8,
            time_max={"legs": 30},
            include_trailing_time=2,
        ),
        DETECTOR,
    )
    assert per_class is not None
    assert per_class("tail_up") == EventPolicy(5, 60, 8, 2)
    assert per_class("legs") == EventPolicy(3, 30, 8, 2)


def test_a_map_naming_a_class_the_model_lacks_stops_the_detector():
    with pytest.raises(ValueError, match="Unknown YOLO classes: calf"):
        _event_policies(YoloConfig(model="m.pt", frames_min={"calf": 2}), DETECTOR)
