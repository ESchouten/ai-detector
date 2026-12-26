from aidetector.bootstrap import _event_policy
from aidetector.configuration.detectors import YoloConfig
from aidetector.domain.policy import EventPolicy


def test_one_value_for_every_class_gives_them_one_policy():
    policy = _event_policy(YoloConfig(model="m.pt", frames_min=2, timeout=4))
    assert policy("legs") == policy("tail_up")
    assert policy("legs") == EventPolicy(min_frames=2, inactivity_timeout=4)


def test_a_class_a_map_leaves_out_has_the_default():
    policy = _event_policy(
        YoloConfig(
            model="m.pt",
            frames_min={"tail_up": 5},
            timeout=8,
            time_max={"legs": 30},
            frames_interval={"tail_up": 10},
            include_trailing_time=2,
        )
    )
    assert policy("tail_up") == EventPolicy(5, 60, 8, 2, 10)
    assert policy("legs") == EventPolicy(3, 30, 8, 2)
