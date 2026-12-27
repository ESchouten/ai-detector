from aidetector.adapters.exporters.telegram import Wording
from aidetector.adapters.media.event_media import EventMedia
from aidetector.bootstrap import _event_policy, build_destinations
from aidetector.configuration.detectors import YoloConfig
from aidetector.configuration.settings import Config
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


def test_recordings_go_on_while_a_known_individual_is_quiet(tmp_path):
    def quiet(**yolo):
        config = Config.model_validate(
            {
                "cameras": {"barn": {"source": "0"}},
                "alarm": {"topic": "farm-alarm"},
                "recipients": {"farmer": {"token": "token", "chat": "412"}},
                "detectors": {
                    "calving": {
                        "cameras": {"barn": {}},
                        "yolo": {"model": "m.pt", **yolo},
                        "exporters": {
                            "alarm": True,
                            "disk": {},
                            "telegram": {"recipient": "farmer"},
                            "webhook": {"url": "https://example.test"},
                        },
                    }
                },
            }
        )
        destinations = build_destinations(
            config, "calving", tmp_path, EventMedia(), Wording()
        )
        return [one.name for one in destinations if one.told is not None]

    assert quiet() == []
    assert quiet(individual_cooldown={"steps": [["legs", "head"], ["calf"]]}) == [
        "alarm",
        "telegram-1",
        "webhook-1",
    ]
