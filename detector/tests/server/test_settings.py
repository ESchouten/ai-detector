"""The settings a person saves: read in one form, checked, and kept safe."""

import asyncio
import json

import pytest

from aidetector.configuration.detectors import WatchedConfig
from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings.cameras import at_host, remove_camera, save_camera
from aidetector.server.settings.detectors import Chosen, save_detector
from aidetector.server.settings.following import Choice, changes_of
from aidetector.server.settings.model import for_detector, read, written
from aidetector.server.settings.presets import Presets
from aidetector.server.settings.store import SettingsStore

BARN = {"name": "Barn", "source": "rtsp://camera.local/first"}
YARD = {"name": "Yard", "source": "rtsp://camera.local/second"}
SAVED = {
    "cameras": {"barn": BARN, "yard": YARD},
    "detectors": {"detector-1": {"name": "Activity", "cameras": {"barn": {}}}},
}


@pytest.fixture
def config(tmp_path):
    return tmp_path / "config.json"


def opened(config, saved=SAVED):
    if saved is not None:
        config.write_text(json.dumps(saved))
    folder = config.parent
    return SettingsStore(
        config, Notes(folder / "app.json"), Presets(folder / "presets", preview=True)
    )


def renamed(name):
    """A change that gives the barn's camera another name."""
    return lambda s: save_camera(s, "barn", name, BARN["source"])


def test_what_the_file_leaves_out_gets_a_name_and_stays_out_of_the_file():
    settings = read(
        {
            "onnx": {"provider": "CPUExecutionProvider"},
            "language": "klingon",
            "cameras": {"barn": {"source": f" {BARN['source']} "}},
            "recipients": {"phone": {"token": "token", "chat": "chat"}},
            "detectors": {
                "activity": {
                    "cameras": {"barn": {}},
                    "detection": {"interval": 3},
                    "vlm": None,
                    "exporters": {
                        "disk": {"strategy": "ALL"},
                        "telegram": {"recipient": "phone", "include_video": False},
                    },
                }
            },
        }
    )
    assert written(settings) == {
        "onnx": {"provider": "CPUExecutionProvider"},
        "cameras": {"barn": {"name": "Camera 1", "source": BARN["source"]}},
        "recipients": {
            "phone": {"name": "Telegram 1", "token": "token", "chat": "chat"}
        },
        "detectors": {
            "activity": {
                "name": "Detector 1",
                "cameras": {"barn": {}},
                "detection": {"interval": 3},
                "vlm": [],
                "exporters": {
                    "disk": [{"strategy": "ALL"}],
                    "telegram": [{"recipient": "phone", "include_video": False}],
                },
            }
        },
    }
    assert read(written(settings)) == settings


def _with_detector(**changes):
    return {
        **SAVED,
        "detectors": {"activity": {**SAVED["detectors"]["detector-1"], **changes}},
    }


@pytest.mark.parametrize(
    ("settings", "told"),
    [
        (None, "settings"),
        ({**SAVED, "unknown": True}, "unknown"),
        (
            _with_detector(detection={"interval": -1}),
            "detectors.activity.detection.interval",
        ),
        (_with_detector(cameras={}), "detectors.activity.cameras"),
        (_with_detector(cameras={"office": {}}), "unknown camera: office"),
        (
            _with_detector(exporters={"telegram": {"recipient": "phone"}}),
            "unknown recipient: phone",
        ),
        (_with_detector(exporters={"alarm": True}), "alarm that is not set up"),
        (
            {
                **SAVED,
                "cameras": {"barn": BARN, "twin": {**YARD, "source": BARN["source"]}},
            },
            "same source",
        ),
        (
            _with_detector(
                yolo={"model": "model.pt", "task": "private-task"}, key="private-key"
            ),
            "yolo.task",
        ),
    ],
)
def test_settings_are_refused_with_the_place_of_each_fault_without_quoting_what_is_there(
    settings, told
):
    with pytest.raises(Problem) as refused:
        read(settings)
    assert refused.value.code == "invalid_settings"
    detail = refused.value.params["detail"]
    assert told in detail
    assert not any(
        secret in detail for secret in ["private-task", "private-key", "camera.local"]
    )


@pytest.mark.anyio
async def test_settings_that_cannot_be_read_are_left_as_they_are_and_can_be_recovered(
    config,
):
    store = opened(config)
    original = await store.read()
    for damaged in ["{broken", "null", json.dumps({**SAVED, "unknown": True})]:
        config.write_text(damaged)
        with pytest.raises(Problem):
            await store.read()
        assert config.read_text() == damaged
        assert store.recoverable()
        assert await store.recover() == original
        assert await store.read() == original
    aside = [p.read_text() for p in config.parent.glob("*.invalid")]
    assert "{broken" in aside


@pytest.mark.anyio
async def test_a_settings_file_that_is_gone_is_not_a_new_installation_when_there_were_settings(
    config, tmp_path
):
    store = opened(config)
    original = await store.read()
    config.unlink()
    reopened = opened(config, saved=None)
    with pytest.raises(Problem, match="settings_missing"):
        await reopened.read()
    assert await reopened.recover() == original

    folder = tmp_path / "new"
    folder.mkdir()
    new = opened(folder / "config.json", saved=None)
    assert not (await new.read()).cameras
    assert not new.recoverable()
    await new.update(lambda settings: save_camera(settings, None, **BARN))
    saved = json.loads((folder / "config.json").read_text())
    assert list(saved["cameras"].values()) == [BARN]


@pytest.mark.anyio
async def test_changes_run_one_at_a_time_and_a_refused_one_changes_nothing(config):
    store = opened(config, {**SAVED, "detectors": {}})
    results = await asyncio.gather(
        store.update(lambda s: save_camera(s, None, "Pen", "rtsp://camera.local/3")),
        store.update(lambda s: save_camera(s, None, "Barn", "rtsp://camera.local/4")),
        store.update(lambda s: save_camera(s, None, "Robot", "rtsp://camera.local/5")),
        return_exceptions=True,
    )
    assert isinstance(results[1], Problem)
    names = [camera.name for camera in (await store.read()).cameras.values()]
    assert names == ["Barn", "Yard", "Pen", "Robot"]
    before = config.stat().st_ino
    await store.update(renamed("Barn"))
    assert config.stat().st_ino == before


@pytest.mark.anyio
async def test_edited_settings_replace_only_those_a_person_opened(config):
    store = opened(config)
    read_first = written(await store.read())
    edited = {**read_first, "language": "nl"}
    await store.update(renamed("Main barn"))
    with pytest.raises(Problem, match="settings_changed_meanwhile"):
        await store.replace(edited, read_first)
    present = written(await store.read())
    settings = await store.replace({**present, "language": "nl"}, present)
    assert settings.language == "nl"
    assert settings.cameras["barn"].name == "Main barn"


@pytest.mark.anyio
async def test_a_setting_that_was_changed_in_the_file_itself_is_noted(config):
    store = opened(config, {**SAVED, "detectors": {}})
    found = store.presets.detectors.all()
    heat = Chosen("Heat", Choice("cow-catcher"), {"barn": WatchedConfig()})
    await store.update(lambda s: save_detector(s, None, heat, found))

    async def read_after(store, **changes):
        saved = json.loads(config.read_text())
        saved["detectors"]["detector-1"]["yolo"].update(changes)
        config.write_text(json.dumps(saved))
        [detector] = (await store.read()).detectors.values()
        return detector

    detector = await read_after(store, confidence=0.7)
    assert changes_of(detector) == ["yolo.confidence"]
    # Again, by a person who had closed the application.
    detector = await read_after(opened(config, None), timeout=20)
    assert detector.preset.original == {"yolo": {"confidence": 0.88, "timeout": 6}}
    # Without the settings from before, nothing says what the preset gave.
    config.with_name("config.json.last-valid").write_text("damaged")
    detector = await read_after(opened(config, None), timeout=25)
    assert detector.preset is None
    assert (detector.yolo.confidence, detector.yolo.timeout) == (0.7, 25)


@pytest.mark.anyio
async def test_a_backup_replaces_all_settings_and_leaves_those_there_were_beside_them(
    config,
):
    config.write_text("{broken")
    store = opened(config, saved=None)
    await store.restore({**SAVED, "language": "de"})
    assert (await store.read()).language == "de"
    assert [p.read_text() for p in config.parent.glob("*.replaced")] == ["{broken"]


def test_the_detector_starts_again_only_for_what_it_uses():
    saved = {
        **SAVED,
        "recipients": {
            "farm": {"name": "Farm", "token": "t", "chat": "1"},
            "spare": {"name": "Spare", "token": "t", "chat": "2"},
        },
        "detectors": {
            "detector-1": {
                "name": "Activity",
                "cameras": {"barn": {}},
                "exporters": {"telegram": {"recipient": "farm"}},
            }
        },
    }
    used = for_detector(read(saved))

    def after(**changes):
        return for_detector(read({**saved, **changes}))

    detector, cameras = saved["detectors"]["detector-1"], saved["cameras"]
    recipients = saved["recipients"]
    for unused in [
        {"language": "nl"},
        {"cameras": {**cameras, "barn": {**BARN, "name": "Main barn"}}},
        {"cameras": {"barn": BARN}},
        {"cameras": {**cameras, "office": {"source": "0"}}},
        {"recipients": {**recipients, "farm": {**recipients["farm"], "name": "Me"}}},
        {"recipients": {"farm": recipients["farm"]}},
        {"detectors": {"detector-1": {**detector, "name": "Resting"}}},
    ]:
        assert after(**unused) == used, unused
    for change in [
        {"cameras": {**cameras, "barn": {**BARN, "source": "rtsp://camera.local/3"}}},
        {"recipients": {**recipients, "farm": {**recipients["farm"], "token": "new"}}},
        {"detectors": {"detector-1": {**detector, "cameras": {"yard": {}}}}},
    ]:
        assert after(**change) != used, change


def test_two_cameras_have_neither_the_same_address_nor_the_same_name():
    settings = read(SAVED)
    for name, source, code in [
        ("Other", BARN["source"], "camera_saved_already"),
        ("Barn", "rtsp://camera.local/third", "camera_name_taken"),
    ]:
        with pytest.raises(Problem, match=code):
            save_camera(settings, None, name, source)


def test_a_camera_keeps_its_id_and_detectors_at_another_address_but_not_what_was_found_there():
    found = {
        "onvif": {"address": "http://camera.local/onvif/device_service"},
        "device": {"mac": "aa:bb:cc:dd:ee:01"},
        "readers": ["ear-tag"],
    }
    saved = {**SAVED, "cameras": {"barn": {**BARN, **found}}}
    moved = "rtsp://camera.local/moved"
    settings, id = save_camera(read(saved), "barn", "Barn", moved)
    assert id == "barn"
    assert written(settings)["cameras"]["barn"] == {
        "name": "Barn",
        "source": moved,
        "readers": ["ear-tag"],
    }
    assert set(settings.detectors["detector-1"].cameras) == {"barn"}
    # A camera added where one moved away from is another camera.
    first, id = save_camera(read({"cameras": {}}), None, **BARN)
    away, _ = save_camera(first, id, "Barn", moved)
    _, other = save_camera(away, None, "New", BARN["source"])
    assert other != id


def test_removing_a_camera_takes_along_the_detectors_that_watched_no_other():
    saved = {
        **SAVED,
        "detectors": {
            "detector-1": {"name": "Barn only", "cameras": {"barn": {}}},
            "detector-2": {"name": "Both", "cameras": {"barn": {}, "yard": {}}},
        },
    }
    left = remove_camera(read(saved), "barn")
    assert {id: set(d.cameras) for id, d in left.detectors.items()} == {
        "detector-2": {"yard"}
    }
    with pytest.raises(Problem, match="camera_gone"):
        remove_camera(left, "barn")


def test_a_moved_camera_keeps_its_port_path_and_login():
    source = "rtsp://farmer:secret@192.168.1.20:554/stream?channel=1"
    assert at_host(source, "192.168.1.30") == source.replace("1.20", "1.30")
    assert at_host("http://[fe80::1]/onvif", "192.168.1.30") == (
        "http://192.168.1.30/onvif"
    )
