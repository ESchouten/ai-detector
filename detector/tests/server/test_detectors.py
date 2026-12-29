"""What setup and the settings pages change: what each camera does, who is
told, and who is recognised."""

from dataclasses import replace

import pytest

from aidetector.configuration.detectors import WatchedConfig
from aidetector.configuration.services import AiConnectionConfig, RecipientConfig
from aidetector.server.problems import Problem
from aidetector.server.settings.alerts import (
    remove_alarm,
    remove_connection,
    remove_recipient,
    save_alarm,
    save_connection,
    save_recipient,
)
from aidetector.server.settings.cameras import remove_camera
from aidetector.server.settings.detectors import (
    Chosen,
    alerts,
    cameras_detecting,
    detect_on,
    free_name,
    remove_detector,
    save_detector,
)
from aidetector.server.settings.following import Choice, brought_detector, note_changes
from aidetector.server.settings.model import changed, checked, read, written
from aidetector.server.settings.presets import Presets
from aidetector.server.settings.recognition import (
    cameras_following,
    cameras_reading,
    mark_place,
    read_on,
    recognise_on,
    save_following,
)

CAMERAS = {
    "barn": {"name": "Barn", "source": "rtsp://camera.local/barn"},
    "pen": {"name": "Calving pen", "source": "rtsp://camera.local/pen"},
    "robot": {"name": "Robot", "source": "rtsp://camera.local/robot"},
}
FARMER = RecipientConfig(name="Farmer", token="123:abc", chat="42")
MODEL = AiConnectionConfig(
    name="OpenRouter", key="secret", model=("openrouter/vision",)
)
PART = WatchedConfig.model_validate({"area": [[0, 0], [1, 0], [1, 1]]})
WHOLE = WatchedConfig()


@pytest.fixture
def presets(tmp_path):
    return Presets(tmp_path / "presets", preview=True)


@pytest.fixture
def settings():
    return read({"cameras": CAMERAS})


def detecting(settings, presets, id, cameras):
    preset = presets.detectors.get(id)
    return checked(detect_on(settings, id, preset, cameras, "Heat", app=False))


def following(settings, presets, watched):
    preset = presets.identities.get("cow")
    return checked(save_following(settings, Choice("cow"), preset, watched))


# ---- detectors --------------------------------------------------------------------------


def test_a_detector_is_made_from_a_preset_with_what_a_person_chose(settings, presets):
    settings, farmer = save_recipient(settings, None, FARMER, None, True, {})
    chosen = Chosen("Heat", Choice("cow-catcher"), {"barn": PART}, recipients=[farmer])
    found = presets.detectors.all()
    settings, id = save_detector(settings, None, chosen, found)
    detector = settings.detectors[id]
    assert (id, detector.name, detector.kind) == ("detector-1", "Heat", "cow")
    assert detector.cameras == {"barn": PART}
    assert detector.exporters.disk[0].directory == "mounts"
    assert detector.vlm[0].connection is None and not detector.exporters.alarm
    another = replace(chosen, name=free_name(settings, "Heat"))
    changed, other = save_detector(settings, None, another, found)
    assert (other, changed.detectors[other].name) == ("detector-2", "Heat (2)")
    assert written(checked(settings)) == written(settings)


def test_another_preset_changes_what_a_detector_looks_for_and_not_whom_it_tells(
    settings, presets
):
    settings, farmer = save_recipient(settings, None, FARMER, None, True, {})
    settings, ai = save_connection(settings, None, MODEL)
    webhook = {"url": "https://farm.example/hook"}
    found = presets.detectors.all()

    def saving(settings, id, preset, **more):
        chosen = Chosen("Pen", Choice(preset), {"pen": PART}, [farmer], **more)
        return save_detector(settings, id, chosen, found)

    settings, id = saving(settings, None, "calving-catcher")
    before = settings.detectors[id]
    assert not before.vlm and not before.exporters.telegram[0].include_video
    own = written(settings)
    own["detectors"][id]["exporters"]["webhook"] = [webhook]
    settings, _ = saving(read(own), id, "cow-catcher", connection=ai)
    detector = settings.detectors[id]
    assert detector.exporters.disk[0].directory == "mounts"
    assert written(detector.exporters)["webhook"] == [webhook]
    assert alerts(detector, farmer) and detector.exporters.telegram[0].include_video
    assert "mounting" in detector.vlm[0].prompt and detector.vlm[0].connection == ai
    settings, _ = saving(settings, id, "cow-catcher")
    assert settings.detectors[id].vlm[0].connection is None


def test_a_person_chooses_which_classes_of_its_model_a_detector_looks_for(
    settings, presets
):
    found = presets.detectors.all()

    def saving(settings, id, mode=None, off=None, preset="calving-catcher"):
        chosen = Chosen("Pen", Choice(preset, mode), {"pen": WHOLE}, classes_off=off)
        settings, id = save_detector(settings, id, chosen, found)
        return checked(settings), settings.detectors[id]

    # It begins as its preset has it.
    settings, detector = saving(settings, None)
    assert detector.classes_off == ("tail_up",)
    settings, detector = saving(settings, "detector-1", off=["calf"])
    assert detector.classes_off == ("calf",)
    # The choice is no part of what the preset gives, and stays in another mode.
    assert note_changes(settings) == settings
    settings, detector = saving(settings, "detector-1", mode="low-power")
    assert detector.classes_off == ("calf",)
    everything = list(detector.yolo.confidence)
    with pytest.raises(Problem, match="choose_what_to_look_for"):
        saving(settings, "detector-1", mode="low-power", off=everything)
    # Another model has other classes, and this one names none.
    _, detector = saving(settings, "detector-1", off=["calf"], preset="cow-catcher")
    assert detector.classes_off == ()


def test_a_detector_with_settings_of_its_own_keeps_them(presets):
    own = {
        "name": "Own",
        "cameras": {"barn": {}},
        "yolo": {"model": "mine.pt"},
        "exporters": {"disk": [{"directory": "mine", "strategy": "ALL"}]},
    }
    settings = read({"cameras": CAMERAS, "detectors": {"own": own}})
    chosen = Chosen("Renamed", None, {"barn": WHOLE, "pen": WHOLE})
    settings, _ = save_detector(settings, "own", chosen, presets.detectors.all())
    assert written(settings.detectors["own"]) == {
        **own,
        "name": "Renamed",
        "cameras": {"barn": {}, "pen": {}},
    }


def test_a_detector_is_refused_while_something_it_needs_is_missing(settings, presets):
    settings = detecting(settings, presets, "cow-catcher", ["barn"])
    found = presets.detectors.all()
    heat = Choice("cow-catcher")
    for id, chosen, code in [
        (None, Chosen("New", heat, {}), "choose_a_camera"),
        (None, Chosen("New", heat, {"office": WHOLE}), "camera_gone"),
        (None, Chosen("New", None, {"barn": WHOLE}), "choose_a_preset"),
        (None, Chosen("New", Choice("goat"), {"barn": WHOLE}), "preset_gone"),
        (None, Chosen("Heat", heat, {"pen": WHOLE}), "detector_name_taken"),
        ("detector-9", Chosen("New", heat, {"pen": WHOLE}), "detector_gone"),
    ]:
        with pytest.raises(Problem, match=code):
            save_detector(settings, id, chosen, found)
    with pytest.raises(Problem, match="detector_gone"):
        remove_detector(settings, "detector-9")
    assert not remove_detector(settings, "detector-1").detectors


# ---- setup ------------------------------------------------------------------------------


def test_what_is_ticked_for_a_camera_is_done_by_one_detector(settings, presets):
    settings = detecting(settings, presets, "cow-catcher", ["barn", "pen"])
    chosen = Chosen("Heat", Choice("cow-catcher"), {"barn": PART, "pen": WHOLE})
    settings, id = save_detector(
        settings, "detector-1", chosen, presets.detectors.all()
    )
    settings = detecting(settings, presets, "cow-catcher", ["robot", "barn"])
    assert list(settings.detectors) == [id]
    # What was set for a camera that stays, stays.
    assert settings.detectors[id].cameras == {"barn": PART, "robot": WHOLE}
    assert cameras_detecting(settings, "cow-catcher") == ["barn", "robot"]
    assert not detecting(settings, presets, "cow-catcher", []).detectors
    with pytest.raises(Problem, match="camera_gone"):
        detecting(settings, presets, "cow-catcher", ["stable"])


def test_a_detector_added_in_setup_tells_everyone_there_is(settings, presets):
    settings, farmer = save_recipient(settings, None, FARMER, None, True, {})
    settings, ai = save_connection(settings, None, MODEL)
    settings = save_alarm(settings, "farm-alarm", False, [])
    settings = detecting(settings, presets, "cow-catcher", ["pen"])
    [detector] = settings.detectors.values()
    assert alerts(detector, farmer) and detector.exporters.alarm
    assert detector.vlm[0].connection == ai


# ---- alerts -----------------------------------------------------------------------------


def test_a_recipient_is_saved_once_its_test_message_arrived_and_is_told_by_the_detectors_chosen(
    settings, presets
):
    settings = detecting(settings, presets, "cow-catcher", ["barn"])
    settings = detecting(settings, presets, "calving-catcher", ["pen"])
    found = presets.detectors.all()
    heat, calving = settings.detectors

    def telling(settings, id):
        return [d for d, detector in settings.detectors.items() if alerts(detector, id)]

    with pytest.raises(Problem, match="confirm_test_alert"):
        save_recipient(settings, None, FARMER, None, False, found)
    settings, farmer = save_recipient(settings, None, FARMER, [heat], True, found)
    assert telling(settings, farmer) == [heat]
    # The same chat needs no new message for another name.
    erik = RecipientConfig(name="Erik", token=FARMER.token, chat=FARMER.chat)
    settings, _ = save_recipient(settings, farmer, erik, [calving], False, found)
    assert telling(settings, farmer) == [calving]
    settings, _ = save_recipient(settings, farmer, erik, None, False, found)
    assert telling(settings, farmer) == [calving]
    for double in [FARMER, RecipientConfig(name="Erik", token="9:z", chat="9")]:
        with pytest.raises(Problem, match="recipient_exists"):
            save_recipient(settings, None, double, None, True, found)
    left = checked(remove_recipient(settings, farmer))
    assert not left.recipients and not telling(left, farmer)
    with pytest.raises(Problem, match="recipient_gone"):
        remove_recipient(left, farmer)


def test_the_phone_alarm_rings_for_the_detectors_chosen(settings, presets):
    settings = detecting(settings, presets, "calving-catcher", ["pen"])
    settings = checked(save_alarm(settings, "farm-alarm", True, ["detector-1"]))
    assert written(settings.alarm) == {"topic": "farm-alarm", "outages": True}
    assert settings.detectors["detector-1"].exporters.alarm
    with pytest.raises(Problem, match="detector_gone"):
        save_alarm(settings, "farm-alarm", True, ["detector-9"])
    settings = checked(remove_alarm(settings))
    assert not settings.alarm and not settings.detectors["detector-1"].exporters.alarm


def test_the_first_ai_connection_is_asked_what_waited_for_one(settings, presets):
    own = written(detecting(settings, presets, "calving-catcher", ["pen"]))
    own["detectors"]["detector-1"]["vlm"] = [
        {"prompt": "Is she calving?"},
        {"classes": ["tail_up"], "prompt": "Is her tail raised?"},
    ]
    settings = read(own)

    def asked(settings):
        """Each of its questions is about other classes, so all are asked."""
        [connection] = {q.connection for q in settings.detectors["detector-1"].vlm}
        return connection

    settings, first = save_connection(settings, None, MODEL)
    assert asked(settings) == first
    local = AiConnectionConfig(name="Local", model=("ollama/llava",))
    settings, other = save_connection(settings, None, local)
    assert asked(settings) == first
    with pytest.raises(Problem, match="connection_name_taken"):
        save_connection(settings, other, MODEL)
    settings = checked(remove_connection(settings, first))
    assert asked(settings) is None and list(settings.ai_connections) == [other]
    with pytest.raises(Problem, match="connection_gone"):
        remove_connection(settings, first)


# ---- recognising individuals ------------------------------------------------------------


def test_recognising_brings_the_detector_of_its_preset_to_the_chosen_cameras(
    settings, presets
):
    with pytest.raises(Problem, match="kind_gone"):
        recognise_on(settings, "cow", ["barn"])
    settings = following(settings, presets, {"barn": PART})
    id = brought_detector(settings, "cow")
    assert settings.detectors[id].name == "Cow"
    settings = checked(recognise_on(settings, "cow", ["barn", "robot"]))
    assert settings.detectors[id].cameras == {"barn": PART, "robot": WHOLE}
    assert cameras_following(settings, "cow") == ["barn", "robot"]
    # It is changed where its kind is, not among the detectors.
    with pytest.raises(Problem, match="detector_of_identities"):
        remove_detector(settings, id)
    alone = remove_camera(remove_camera(settings, "barn"), "robot")
    assert not alone.individuals and not alone.detectors
    settings = recognise_on(settings, "cow", [])
    assert not settings.individuals and not settings.detectors


def test_a_kind_that_does_not_move_on_with_its_preset_keeps_what_it_has(
    settings, presets
):
    settings = following(settings, presets, {"barn": WHOLE})
    before = settings.individuals["cow"].preset.version
    cow = presets.identities.get("cow")
    newer = replace(cow, individuals=changed(cow.individuals, precision=0.95))
    held = Choice("cow", auto_update=False)
    settings = checked(save_following(settings, held, newer, {"robot": PART}))
    kept = settings.individuals["cow"].preset
    assert (kept.version, kept.auto_update) == (before, False)
    assert settings.detectors[kept.detector].cameras == {"robot": PART}
    moved = save_following(settings, Choice("cow"), newer, None)
    assert moved.individuals["cow"].preset.version == newer.version
    assert set(moved.detectors[kept.detector].cameras) == {"robot"}


def test_readers_read_the_followed_cameras_a_person_switches_on(settings, presets):
    assert cameras_reading(settings, "cow") is None
    with pytest.raises(Problem, match="no_reader"):
        read_on(settings, "cow", ["barn"])
    settings = following(settings, presets, {"barn": WHOLE, "robot": WHOLE})
    assert cameras_reading(settings, "cow") == []
    settings = checked(read_on(settings, "cow", ["robot", "pen"]))
    # The calving pen is not followed, so nothing reads there.
    assert cameras_reading(settings, "cow") == ["robot"]
    assert "readers" not in written(settings)["cameras"]["pen"]
    assert cameras_reading(read_on(settings, "cow", []), "cow") == []


def test_a_place_is_marked_on_a_camera_found_there_by_itself_or_not_there(settings):
    settings = mark_place(settings, "robot", "Robot 2", (0.4, 0.6))
    settings = checked(mark_place(settings, "robot", "Robot 3", "auto"))
    assert written(settings)["cameras"]["robot"]["exits"] == {
        "agrigate": {"Robot 2": [0.4, 0.6], "Robot 3": "auto"}
    }
    settings = mark_place(settings, "robot", "Robot 2", None)
    settings = mark_place(settings, "robot", "Robot 3", None)
    assert "exits" not in written(settings)["cameras"]["robot"]
