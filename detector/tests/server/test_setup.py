"""What setup and the settings pages change: what each camera does, who gets
alerts, the phone alarm and AI connections."""

import pytest

from aidetector.server.problems import Problem
from aidetector.server.settings import edits
from aidetector.server.settings.form import normalized
from aidetector.server.settings.presets import Presets, identity_detector

CAMERAS = {
    "barn": {"name": "Barn", "source": "rtsp://camera.local/barn"},
    "pen": {"name": "Calving pen", "source": "rtsp://camera.local/pen"},
    "robot": {"name": "Robot", "source": "rtsp://camera.local/robot"},
}
FARMER = {"name": "Farmer", "token": "123:abc", "chat": "42"}


@pytest.fixture
def presets(tmp_path):
    return Presets(tmp_path / "presets")


@pytest.fixture
def settings():
    return normalized({"cameras": CAMERAS, "detectors": {}})


def detecting(settings, preset):
    return {
        detector["name"]: sorted(detector["cameras"])
        for detector in settings["detectors"].values()
        if (detector.get("preset") or {}).get("id") == preset
    }


def test_what_is_ticked_for_a_camera_is_done_by_one_detector_that_follows_the_preset(
    settings, presets
):
    heat = presets.detector("cow-catcher", None)
    edits.detect_on(settings, heat, ["barn", "pen"])
    assert detecting(settings, "cow-catcher") == {"Cow Catcher": ["barn", "pen"]}
    [detector] = settings["detectors"].values()
    assert detector["kind"] == "cow" and detector["preset"]["auto_update"]
    settings["detectors"][next(iter(settings["detectors"]))]["cameras"]["barn"] = {
        "area": [[0, 0], [1, 0], [1, 1]]
    }
    edits.detect_on(settings, heat, ["barn", "robot"])
    assert detecting(settings, "cow-catcher") == {"Cow Catcher": ["barn", "robot"]}
    # What was set for a camera that stays, stays.
    assert next(iter(settings["detectors"].values()))["cameras"]["barn"] == {
        "area": [[0, 0], [1, 0], [1, 1]]
    }
    edits.detect_on(settings, heat, [])
    assert settings["detectors"] == {}
    with pytest.raises(Problem, match="gone"):
        edits.detect_on(settings, heat, ["stable"])


def test_a_detector_added_in_setup_alerts_everyone_there_is_and_rings_the_alarm_there_is(
    settings, presets
):
    settings["recipients"] = {"farmer": FARMER}
    settings["alarm"] = {"topic": "aidetector-long-random-topic"}
    calving = presets.detector("calving-catcher", None)
    edits.detect_on(settings, calving, ["pen"])
    [detector] = settings["detectors"].values()
    telegram = detector["exporters"]["telegram"]
    assert [alert["recipient"] for alert in telegram] == ["farmer"]
    # As the preset says how its alerts look.
    assert telegram[0] == {**telegram[0], **(calving.telegram or {})}
    assert detector["exporters"]["alarm"] is True


def test_recognising_brings_the_identity_detector_to_the_chosen_cameras_and_none_turns_it_off(
    settings, presets
):
    cow = presets.identity("cow", None)
    edits.recognise_on(settings, cow, ["barn"])
    following = identity_detector(settings, "cow")
    assert following and settings["detectors"][following]["name"] == "Cow"
    assert settings["individuals"]["cow"]["preset"]["detector"] == following
    assert edits.cameras_recognising(settings, "cow") == ["barn"]
    edits.recognise_on(settings, cow, ["barn", "robot"])
    assert edits.cameras_recognising(settings, "cow") == ["barn", "robot"]
    edits.recognise_on(settings, cow, [])
    assert settings["individuals"] == {} and settings["detectors"] == {}


def test_readers_read_the_followed_cameras_a_person_switches_on(settings, presets):
    assert edits.reader_cameras(settings, "cow") is None
    with pytest.raises(Problem, match="no_reader"):
        edits.choose_reader_cameras(settings, "cow", ["barn"])
    edits.recognise_on(settings, presets.identity("cow", None), ["barn", "robot"])
    assert edits.reader_cameras(settings, "cow") == []
    edits.choose_reader_cameras(settings, "cow", ["robot", "pen"])
    # The calving pen is not followed, so nothing reads there.
    assert edits.reader_cameras(settings, "cow") == ["robot"]
    assert "readers" not in settings["cameras"]["pen"]
    edits.choose_reader_cameras(settings, "cow", [])
    assert edits.reader_cameras(settings, "cow") == []


def test_a_place_is_marked_on_a_camera_found_there_by_itself_or_not_there(settings):
    edits.save_place(settings, "robot", "Robot 2", [0.4, 0.6])
    edits.save_place(settings, "robot", "Robot 3", "auto")
    assert settings["cameras"]["robot"]["exits"] == {
        "agrigate": {"Robot 2": [0.4, 0.6], "Robot 3": "auto"}
    }
    edits.save_place(settings, "robot", "Robot 2", None)
    edits.save_place(settings, "robot", "Robot 3", None)
    assert "exits" not in settings["cameras"]["robot"]


def test_a_recipient_is_saved_once_its_test_alert_arrived_and_alerts_the_detectors_chosen(
    settings, presets
):
    edits.detect_on(settings, presets.detector("cow-catcher", None), ["barn"])
    edits.detect_on(settings, presets.detector("calving-catcher", None), ["pen"])
    heat, calving = settings["detectors"]
    all_presets = presets.detectors()
    with pytest.raises(Problem, match="confirm_test_alert"):
        edits.save_recipient(settings, None, FARMER, None, False, all_presets)
    farmer = edits.save_recipient(settings, None, FARMER, [heat], True, all_presets)
    assert edits.alerts_to(settings["detectors"][heat], farmer)
    assert not edits.alerts_to(settings["detectors"][calving], farmer)
    # The same chat needs no new test alert, only another name.
    edits.save_recipient(
        settings, farmer, {**FARMER, "name": "Erik"}, [calving], False, all_presets
    )
    assert settings["recipients"][farmer]["name"] == "Erik"
    assert [
        edits.alerts_to(settings["detectors"][d], farmer) for d in (heat, calving)
    ] == [False, True]
    with pytest.raises(Problem, match="recipient_exists"):
        edits.save_recipient(
            settings, None, {**FARMER, "name": "Other"}, None, True, all_presets
        )
    edits.delete_recipient(settings, farmer)
    assert not edits.alerts_to(settings["detectors"][calving], farmer)
    with pytest.raises(Problem, match="gone"):
        edits.delete_recipient(settings, farmer)


def test_the_phone_alarm_rings_for_the_detectors_chosen_and_its_outage_notices_need_it(
    settings, presets
):
    edits.detect_on(settings, presets.detector("calving-catcher", None), ["pen"])
    [calving] = settings["detectors"]
    with pytest.raises(Problem, match="alarm_not_set_up"):
        edits.save_alarm_outages(settings, True)
    edits.save_alarm(settings, "aidetector-topic", [calving])
    edits.save_alarm_outages(settings, True)
    assert settings["alarm"] == {"topic": "aidetector-topic", "outages": True}
    assert settings["detectors"][calving]["exporters"]["alarm"] is True
    edits.delete_alarm(settings)
    assert (
        "alarm" not in settings
        and settings["detectors"][calving]["exporters"]["alarm"] is False
    )


CONNECTION = {
    "name": "OpenRouter",
    "url": "https://openrouter.ai/api/v1",
    "key": "secret",
    "model": "openrouter/vision-model",
}


def test_the_first_ai_connection_asks_the_questions_of_presets_and_a_later_one_leaves_them(
    settings, presets
):
    edits.detect_on(settings, presets.detector("calving-catcher", None), ["pen"])
    [calving] = settings["detectors"]
    first = edits.save_connection(settings, None, CONNECTION)
    assert settings["detectors"][calving]["vlm"][0]["connection"] == first
    other = edits.save_connection(settings, None, {**CONNECTION, "name": "Local"})
    assert settings["detectors"][calving]["vlm"][0]["connection"] == first
    with pytest.raises(Problem, match="connection_name_taken"):
        edits.save_connection(settings, other, CONNECTION)
    with pytest.raises(Problem, match="connection_in_use"):
        edits.delete_connection(settings, first)
    edits.delete_connection(settings, other)
    assert list(settings["ai_connections"]) == [first]


def test_an_ai_connection_needs_a_model_or_several_to_try_in_order():
    with pytest.raises(Problem, match="invalid_settings"):
        edits.checked_connection({**CONNECTION, "model": []})
    assert edits.checked_connection({**CONNECTION, "model": ["a", "b"]})["model"] == [
        "a",
        "b",
    ]
    assert (
        edits.checked_connection(
            {key: value for key, value in CONNECTION.items() if key != "name"}
        )["name"]
        == "AI connection"
    )


def test_choosing_a_preset_keeps_a_typed_name_cameras_and_alerts_and_the_question_its_connection():
    detector = {
        **edits.new_detector(),
        "name": "My barn",
        "cameras": {"barn": {}},
        "vlm": [{"prompt": "old", "connection": "connection-1"}],
    }
    detector["exporters"]["telegram"] = [{"recipient": "farmer"}]
    preset = {
        **edits.new_detector(),
        "vlm": [{"prompt": "Is a cow mounting?"}],
        "preset": {"id": "cow-catcher"},
    }
    chosen = edits.choose_preset(
        preset, detector, added=False, names=[], preset_name="Cow Catcher"
    )
    assert chosen["name"] == "My barn" and chosen["cameras"] == {"barn": {}}
    assert chosen["exporters"]["telegram"] == [{"recipient": "farmer"}]
    assert chosen["vlm"] == [
        {"prompt": "Is a cow mounting?", "connection": "connection-1"}
    ]
    assert chosen["preset"]["auto_update"] is True
    unnamed = edits.choose_preset(
        preset,
        {**detector, "name": ""},
        added=True,
        names=["Cow Catcher"],
        preset_name="Cow Catcher",
    )
    assert unnamed["name"] == "Cow Catcher (2)"
    assert edits.preset_name("calving-catcher.low-power") == "Calving Catcher Low Power"
