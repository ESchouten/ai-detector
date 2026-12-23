"""Detectors that follow a preset take what it gives, and keep what a person chose."""

import copy
import json
from dataclasses import replace

import pytest

from aidetector.server.notes import Notes
from aidetector.server.settings import edits
from aidetector.server.settings.form import preset_version
from aidetector.server.settings.presets import (
    DetectorPreset,
    Presets,
    follow_presets,
    from_preset,
    newer_presets,
)
from aidetector.server.settings.store import SettingsFiles, SettingsStore

BARN = {"name": "Barn", "source": "rtsp://camera.local/first"}
PEN = {"name": "Calving pen", "source": "rtsp://camera.local/second"}


@pytest.fixture
def config(tmp_path):
    return tmp_path / "config.json"


@pytest.fixture
def store(config):
    return SettingsStore(SettingsFiles(config, Notes(config.with_name("app.json"))))


@pytest.fixture
def presets(tmp_path):
    return {p.id: p for p in Presets(tmp_path / "presets").detectors()}


def with_detector(preset: DetectorPreset, **changes) -> DetectorPreset:
    return replace(preset, detector={**copy.deepcopy(preset.detector), **changes})


async def watch(store, camera, preset, id, mode=None):
    """Adds the camera and a detector of the preset, as setup does; the camera's ID."""

    def add(settings):
        camera_id = edits.save_camera(settings, None, **camera)
        detector = edits.choose_preset(
            from_preset(preset, id, mode),
            {**edits.new_detector(), "cameras": {camera_id: {}}},
            added=True,
            names=[d["name"] for d in settings["detectors"].values()],
            preset_name=edits.preset_name(id),
        )
        return camera_id, edits.save_detector(settings, None, detector, [preset])

    return await store.update(add)


async def detector(store, id="detector-1"):
    return (await store.read())["detectors"][id]


async def change(store, id="detector-1", **changes):
    saved = await detector(store, id)
    await store.update(lambda s: edits.save_detector(s, id, {**saved, **changes}, []))
    return await detector(store, id)


async def follow(store, presets):
    return await store.update(lambda s: follow_presets(s, list(presets)))


async def newer(store, presets):
    return [p.id for p in newer_presets(await store.read(), list(presets))]


def with_new_model(presets):
    preset = presets["cow-catcher"]
    yolo = {
        **preset.detector["yolo"],
        "model": "https://models.example.test/v18.pt",
        "imgsz": 800,
    }
    newer = with_detector(preset, yolo=yolo)
    return [newer if p.id == newer.id else p for p in presets.values()], newer


@pytest.mark.anyio
async def test_a_detector_that_follows_a_preset_takes_its_new_model_and_keeps_what_was_chosen(
    store, presets, config
):
    camera, _ = await watch(store, BARN, presets["cow-catcher"], "cow-catcher")
    other, calving_id = await watch(
        store, PEN, presets["calving-catcher"], "calving-catcher"
    )
    await store.update(
        lambda s: edits.save_recipient(
            s,
            None,
            {"name": "Phone", "token": "fixture-token", "chat": "123"},
            None,
            True,
            [],
        )
    )
    await store.update(
        lambda s: edits.save_connection(
            s, None, {"model": ["gemini/gemini-3.5-flash"], "key": "key"}
        )
    )
    area = [[0, 0], [0.5, 0], [0.5, 1]]
    saved = await detector(store)
    before = await change(
        store,
        cameras={camera: {}, other: {"area": area}},
        exporters={
            "disk": [],
            "webhook": [],
            "alarm": False,
            "telegram": [{"recipient": "recipient-1", "alert_every": 2}],
        },
        vlm=[
            {
                "prompt": "Is a cow mounting?",
                "strategy": "VIDEO",
                "connection": "connection-1",
            }
        ],
    )
    assert before["preset"] == saved["preset"]
    calving = await detector(store, calving_id)
    released, preset = with_new_model(presets)
    assert await newer(store, released) == ["cow-catcher"]

    assert await follow(store, released) == ["Cow Catcher"]
    assert await newer(store, released) == []
    assert await detector(store) == {
        **before,
        "yolo": preset.detector["yolo"],
        "preset": {**before["preset"], "version": preset_version(preset.detector)},
    }
    assert await detector(store, calving_id) == calving

    # The next start finds nothing to do and does not replace the file.
    written = config.stat().st_ino
    assert await follow(store, released) == []
    assert config.stat().st_ino == written


@pytest.mark.anyio
async def test_a_detector_in_one_of_its_presets_modes_follows_that_mode(store, presets):
    low_power = presets["calving-catcher.low-power"]
    await watch(store, PEN, low_power, "calving-catcher", "low-power")
    # The preset itself looks more often, and that is not something to take.
    assert await newer(store, presets.values()) == []
    yolo = {
        **low_power.detector["yolo"],
        "model": "https://models.example.test/calving-v9.pt",
    }
    released = {**presets, low_power.id: with_detector(low_power, yolo=yolo)}
    assert await newer(store, released.values()) == ["calving-catcher.low-power"]
    assert await follow(store, released.values()) == ["Calving Catcher"]
    followed = await detector(store)
    assert followed["yolo"]["model"] == yolo["model"]
    assert followed["detection"]["interval"] == 5
    assert followed["preset"] == {
        "id": "calving-catcher",
        "mode": "low-power",
        "version": preset_version(released[low_power.id].detector),
        "auto_update": True,
    }


@pytest.mark.anyio
async def test_a_presets_telegram_settings_replace_the_defaults_of_its_detectors_alerts(
    store, presets
):
    calving = replace(
        presets["calving-catcher"],
        telegram={"include_video": False, "include_image": True},
    )
    camera, _ = await watch(store, PEN, calving, "calving-catcher")
    own = {**edits.new_detector(), "name": "Own", "cameras": {camera: {}}}
    await store.update(lambda s: edits.save_detector(s, None, own, [calving]))
    await store.update(
        lambda s: edits.save_recipient(
            s,
            None,
            {"name": "Group", "token": "group-token", "chat": "456"},
            ["detector-1", "detector-2"],
            True,
            [calving],
        )
    )

    async def alerts(id):
        return (await detector(store, id))["exporters"]["telegram"]

    assert await alerts("detector-1") == [
        {"recipient": "recipient-1", "include_video": False, "include_image": True}
    ]
    assert await alerts("detector-2") == [{"recipient": "recipient-1"}]

    # Changed Telegram settings alone are followed, over what the preset set before.
    calving = replace(calving, telegram={"include_video": True, "alert_every": 3})
    assert await newer(store, [calving]) == ["calving-catcher"]
    assert await follow(store, [calving]) == ["Calving Catcher"]
    assert await alerts("detector-1") == [
        {
            "recipient": "recipient-1",
            "include_video": True,
            "include_image": True,
            "alert_every": 3,
        }
    ]
    assert await alerts("detector-2") == [{"recipient": "recipient-1"}]
    assert await newer(store, [calving]) == []


@pytest.mark.anyio
async def test_a_detector_with_automatic_updates_off_keeps_its_model_until_they_are_on(
    store, presets
):
    await watch(store, BARN, presets["cow-catcher"], "cow-catcher")
    saved = await detector(store)
    await change(store, preset={**saved["preset"], "auto_update": False})
    released, preset = with_new_model(presets)
    assert await newer(store, released) == []
    assert await follow(store, released) == []
    assert (await detector(store))["yolo"] == saved["yolo"]

    await change(store, preset=saved["preset"])
    assert await follow(store, released) == ["Cow Catcher"]
    assert (await detector(store))["yolo"] == preset.detector["yolo"]


@pytest.mark.anyio
async def test_a_name_other_cameras_or_delivery_keep_the_preset_and_other_detection_ends_it(
    store, presets
):
    camera, _ = await watch(store, BARN, presets["cow-catcher"], "cow-catcher")
    saved = await detector(store)
    other = await store.update(lambda s: edits.save_camera(s, None, **PEN))
    chosen = await change(
        store,
        name="Entrance",
        cameras={camera: {}, other: {}},
        exporters={
            **saved["exporters"],
            "disk": [{"directory": "entrance", "strategy": "ALL"}],
        },
    )
    assert chosen["preset"] == saved["preset"]
    yolo = {**saved["yolo"], "confidence": 0.7}
    tuned = await change(store, yolo=yolo)
    assert tuned == {**{k: v for k, v in chosen.items() if k != "preset"}, "yolo": yolo}
    released, _ = with_new_model(presets)
    assert await follow(store, released) == []
    # A preset that is gone leaves its detectors as they are.
    await change(store, yolo=saved["yolo"], preset=saved["preset"])
    assert await follow(store, [p for p in released if p.id != "cow-catcher"]) == []


@pytest.mark.anyio
async def test_settings_tuned_in_config_json_itself_stop_following_a_preset(
    store, presets, config
):
    await watch(store, BARN, presets["cow-catcher"], "cow-catcher")
    written = json.loads(config.read_text())
    written["detectors"]["detector-1"]["yolo"]["confidence"] = 0.7
    config.write_text(json.dumps(written))
    released, _ = with_new_model(presets)
    assert "preset" not in await detector(store)
    assert await follow(store, released) == []
    assert (await detector(store))["yolo"]["confidence"] == 0.7


def test_the_version_of_a_preset_does_not_depend_on_how_the_settings_are_written():
    # Settings hold this value from earlier releases. Computing it otherwise
    # would make every detector stop following its preset at the next update.
    version = "708de73ca71ea031e1d8231926fd04f8ee4e690b8ff75f85f944227793b982bd"
    detection = {"interval": 1}
    for detector in [
        {
            **edits.new_detector(),
            "yolo": {"model": "yolo11n.pt", "confidence": 0.5},
            "detection": detection,
        },
        {
            **edits.new_detector(),
            "name": "Another",
            "cameras": {"barn": {}},
            "vlm": [{"prompt": "Is it there?", "strategy": "VIDEO"}],
            "yolo": {"confidence": 0.5, "model": "yolo11n.pt"},
            "detection": detection,
        },
    ]:
        assert preset_version(detector) == version


@pytest.mark.anyio
async def test_the_preset_sets_the_local_check_of_events_and_the_question_stays(
    store, presets
):
    await watch(store, BARN, presets["cow-catcher"], "cow-catcher")
    vlm = (await change(store, vlm=[{"prompt": "Check the clip"}]))["vlm"]
    checking = with_detector(
        presets["cow-catcher"], dino={"model": "judge.onnx", "mode": "filter"}
    )
    assert await follow(store, [checking]) == ["Cow Catcher"]
    followed = await detector(store)
    assert followed["dino"]["mode"] == "filter"
    assert followed["vlm"] == vlm
    assert await follow(store, [presets["cow-catcher"]]) == ["Cow Catcher"]
    assert "dino" not in await detector(store)
