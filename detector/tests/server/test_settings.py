"""The settings a person saves: one form, checked, kept safe and applied."""

import asyncio
import json

import pytest

from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings import edits
from aidetector.server.settings.form import SCHEMA_URL, empty, normalized
from aidetector.server.settings.store import SettingsFiles, SettingsStore

BARN = {"name": "Barn", "source": "rtsp://camera.local/first"}
YARD = {"name": "Yard", "source": "rtsp://camera.local/second"}
SAVED = {
    "cameras": {"barn": BARN, "yard": YARD},
    "detectors": {"detector-1": {"name": "Activity", "cameras": {"barn": {}}}},
}
PHONE = {"name": "Phone", "token": "token", "chat": "chat"}


class Runtime:
    """The detector as the store sees it: what it was told, in order."""

    def __init__(self, files=None, applying=None):
        self.calls: list[str] = []
        self.names: list[str] = []
        self.failures: list[BaseException] = []
        self.files = files
        self.applying = applying

    async def apply(self):
        self.calls.append("apply")
        if self.applying:
            await self.applying(self)

    async def stop(self):
        self.calls.append("stop")

    def saved(self, settings):
        camera = settings["cameras"].get("barn")
        detector = settings["detectors"].get("detector-1")
        if camera and detector:
            self.names.append(f"{camera['name']}, {detector['name']}")

    def fail(self, error):
        self.failures.append(error)


@pytest.fixture
def config(tmp_path):
    return tmp_path / "config.json"


def opened(config, saved=SAVED, runtime=None):
    if saved is not None:
        config.write_text(json.dumps(saved))
    return SettingsStore(
        SettingsFiles(config, Notes(config.with_name("app.json"))), runtime
    )


def detector_on(cameras, name="Detector"):
    return {**edits.new_detector(), "name": name, "cameras": {c: {} for c in cameras}}


def test_settings_are_read_in_one_form_whatever_the_file_leaves_out_or_writes_as_one_value():
    settings = normalized(
        {
            "onnx": {"provider": "CPUExecutionProvider"},
            "cameras": {"barn": {"source": f" {BARN['source']} "}},
            "recipients": {"phone": {"token": " token ", "chat": "chat"}},
            "detectors": {
                "activity": {
                    "cameras": {"barn": {}},
                    "detection": {"interval": 3},
                    "yolo": None,
                    "vlm": None,
                    "exporters": {
                        "disk": {"strategy": "ALL"},
                        "telegram": {"recipient": "phone", "include_video": False},
                    },
                }
            },
        }
    )
    assert settings == {
        "onnx": {"provider": "CPUExecutionProvider"},
        "cameras": {"barn": {"name": "Camera 1", "source": BARN["source"]}},
        "recipients": {
            "phone": {"name": "Telegram 1", "token": " token ", "chat": "chat"}
        },
        "individuals": {},
        "ai_connections": {},
        "detectors": {
            "activity": {
                "name": "Detector 1",
                "cameras": {"barn": {}},
                "detection": {"interval": 3},
                "yolo": None,
                "vlm": [],
                "exporters": {
                    "disk": [{"strategy": "ALL"}],
                    "telegram": [{"recipient": "phone", "include_video": False}],
                    "webhook": [],
                    "alarm": False,
                },
            }
        },
    }
    assert normalized(settings) == settings


def _with_detector(**changes):
    return {
        **SAVED,
        "detectors": {"activity": {**SAVED["detectors"]["detector-1"], **changes}},
    }


@pytest.mark.parametrize(
    ("settings", "told"),
    [
        ({**SAVED, "unknown": True}, "unknown"),
        (
            _with_detector(detection={"interval": -1}),
            "detectors.activity.detection.interval",
        ),
        (_with_detector(cameras={}), "detectors.activity.cameras"),
        (_with_detector(cameras={"office": {}}), "unknown camera: office"),
        (
            _with_detector(yolo={"model": "model.pt", "confidence": 2}),
            "yolo.confidence",
        ),
        (_with_detector(exporters={"unexpected": {}}), "exporters.unexpected"),
        (
            _with_detector(exporters={"telegram": {"recipient": "phone"}}),
            "unknown recipient: phone",
        ),
        (_with_detector(exporters={"alarm": True}), "alarm that is not set up"),
        (
            _with_detector(vlm={"prompt": "Is it?", "connection": "ai"}),
            "unknown AI connection: ai",
        ),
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
        normalized(settings)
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
        assert store.recovery_available()
        await store.recover()
        assert await store.read() == original
    aside = [
        p.read_text() for p in config.parent.iterdir() if p.name.endswith(".invalid")
    ]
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
    await reopened.recover()
    assert await reopened.read() == original

    new = opened(tmp_path / "new" / "config.json", saved=None)
    assert await new.read() == {"$schema": SCHEMA_URL, **empty()}
    assert not new.recovery_available()
    await new.update(lambda settings: edits.save_camera(settings, None, **BARN))
    written = json.loads((tmp_path / "new" / "config.json").read_text())
    assert list(written["cameras"].values()) == [BARN]


@pytest.mark.anyio
async def test_changes_run_one_at_a_time_and_a_refused_one_does_not_stop_the_next(
    config,
):
    applied = []

    async def applying(runtime):
        await asyncio.sleep(0)
        applied.append(list(json.loads(config.read_text())["detectors"]))

    store = opened(config, {**SAVED, "detectors": {}}, Runtime(applying=applying))

    def save(detector):
        return store.update(
            lambda settings: edits.save_detector(settings, None, detector, [])
        )

    results = await asyncio.gather(
        save(detector_on(["barn"], "First")),
        save(detector_on([], "No camera")),
        save(detector_on(["yard"], "Second")),
        return_exceptions=True,
    )
    assert results[0] == "detector-1" and results[2] == "detector-2"
    assert isinstance(results[1], Problem)
    assert applied == [["detector-1"], ["detector-1", "detector-2"]]


@pytest.mark.anyio
async def test_settings_stay_saved_when_the_detector_cannot_apply_them_which_its_status_tells(
    config,
):
    failure = RuntimeError("Detector could not restart")

    async def applying(runtime):
        raise failure

    runtime = Runtime(applying=applying)
    store = opened(config, {**SAVED, "detectors": {}}, runtime)
    id = await store.update(
        lambda settings: edits.save_detector(settings, None, detector_on(["barn"]), [])
    )
    assert runtime.failures == [failure]
    assert (await store.read())["detectors"][id]["cameras"] == {"barn": {}}


@pytest.mark.anyio
async def test_the_detector_restarts_only_for_what_it_uses_and_gets_new_names_without_that(
    config,
):
    runtime = Runtime()
    saved = {
        **SAVED,
        "recipients": {"recipient-1": PHONE},
        "detectors": {
            "detector-1": {
                **SAVED["detectors"]["detector-1"],
                "exporters": {"telegram": {"recipient": "recipient-1"}},
            }
        },
    }
    store = opened(config, saved, runtime)

    def recipient(settings, id, **changes):
        return edits.save_recipient(settings, id, {**PHONE, **changes}, None, True, [])

    await store.update(
        lambda s: edits.save_camera(s, "barn", "Main barn", BARN["source"])
    )
    await store.update(lambda s: edits.save_camera(s, None, "Office", "0"))
    await store.update(lambda s: edits.remove_camera(s, "yard"))
    await store.update(lambda s: recipient(s, "recipient-1", name="Farm"))
    await store.update(lambda s: recipient(s, None, name="Spare", chat="other"))
    detector = (await store.read())["detectors"]["detector-1"]
    await store.update(
        lambda s: edits.save_detector(
            s, "detector-1", {**detector, "name": "Resting"}, []
        )
    )
    await store.update(lambda s: s.update(language="nl"))
    assert runtime.calls == []
    assert list(dict.fromkeys(runtime.names)) == [
        "Barn, Activity",
        "Main barn, Activity",
        "Main barn, Resting",
    ]

    await store.update(
        lambda s: edits.save_camera(s, "barn", "Main barn", "rtsp://camera.local/new")
    )
    await store.update(lambda s: recipient(s, "recipient-1", name="Farm", token="new"))
    assert runtime.calls == ["apply", "apply"]
    await store.update(lambda s: edits.delete_detector(s, "detector-1"))
    assert runtime.calls[2:] == ["stop"]


@pytest.mark.anyio
async def test_a_detector_that_is_gone_or_a_double_is_not_saved_over_another(config):
    store = opened(config)
    await store.update(
        lambda s: edits.save_detector(s, None, detector_on(["yard"], "Second"), [])
    )
    before = config.read_text()
    activity = detector_on(["yard"], "Activity")
    for change, code in [
        (lambda s: edits.delete_detector(s, "detector-9"), "detector_gone"),
        (lambda s: edits.save_detector(s, "detector-9", activity, []), "detector_gone"),
        (
            lambda s: edits.save_detector(s, "detector-2", activity, []),
            "detector_name_taken",
        ),
    ]:
        with pytest.raises(Problem, match=code):
            await store.update(change)
    assert config.read_text() == before
    # The first free number, so what recordings are named after is not given to another.
    await store.update(lambda s: edits.delete_detector(s, "detector-1"))
    assert list((await store.read())["detectors"]) == ["detector-2"]
    id = await store.update(
        lambda s: edits.save_detector(s, None, detector_on(["barn"], "Third"), [])
    )
    assert id == "detector-1"


@pytest.mark.anyio
async def test_two_cameras_have_neither_the_same_address_nor_the_same_name(config):
    store = opened(config)
    for name, source, code in [
        ("Other", BARN["source"], "camera_saved_already"),
        ("Barn", "rtsp://camera.local/third", "camera_name_taken"),
    ]:
        with pytest.raises(Problem, match=code):
            await store.update(
                lambda s, name=name, source=source: edits.save_camera(
                    s, None, name, source
                )
            )


@pytest.mark.anyio
async def test_a_camera_keeps_its_id_and_detectors_at_another_address_but_not_what_was_found_there(
    config,
):
    found = {
        "onvif": {"address": "http://camera.local/onvif/device_service"},
        "device": {"mac": "aa:bb:cc:dd:ee:01"},
    }
    store = opened(
        config, {**SAVED, "cameras": {**SAVED["cameras"], "barn": {**BARN, **found}}}
    )
    await store.update(
        lambda s: edits.save_camera(s, "barn", "Barn", "rtsp://camera.local/moved")
    )
    settings = await store.read()
    assert settings["cameras"]["barn"] == {
        "name": "Barn",
        "source": "rtsp://camera.local/moved",
    }
    assert settings["detectors"]["detector-1"]["cameras"] == {"barn": {}}


@pytest.mark.anyio
async def test_removing_a_camera_takes_along_the_detectors_that_watched_no_other(
    config,
):
    saved = {
        **SAVED,
        "detectors": {
            "detector-1": {"name": "Barn only", "cameras": {"barn": {}}},
            "detector-2": {"name": "Both", "cameras": {"barn": {}, "yard": {}}},
        },
    }
    store = opened(config, saved)
    await store.update(lambda s: edits.remove_camera(s, "barn"))
    detectors = (await store.read())["detectors"]
    assert list(detectors) == ["detector-2"]
    assert detectors["detector-2"]["cameras"] == {"yard": {}}


def test_a_moved_camera_keeps_its_port_path_and_login():
    assert (
        edits.moved_source(
            "rtsp://farmer:secret@192.168.1.20:554/stream?channel=1", "192.168.1.30"
        )
        == "rtsp://farmer:secret@192.168.1.30:554/stream?channel=1"
    )
    assert (
        edits.moved_source("http://192.168.1.20/onvif", "192.168.1.30")
        == "http://192.168.1.30/onvif"
    )
