"""An installation of version 1.0 converts its settings by itself."""

import json
from pathlib import Path

import pytest

from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings.model import camera_id, read, written
from aidetector.server.settings.presets import Presets
from aidetector.server.settings.store import SettingsStore
from aidetector.server.settings.version_1_0 import from_version_1_0, is_version_1_0

FIXTURES = Path(__file__).parent / "fixtures" / "version-1-0"
BARN, YARD, OFFICE = "36a0d244bb96", "11558b6e242e", "5feceb66ffc8"


def fixture(name: str):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def convert(config, app=None):
    def kind_of(preset):
        return "cow" if preset in {"cow-catcher", "calving-catcher"} else None

    return written(read(from_version_1_0(config, app, kind_of)))


def test_the_settings_of_version_1_0_become_one_file_that_tells_everything_once():
    config, app = fixture("config"), fixture("app")
    assert is_version_1_0(config, app)
    converted = convert(config, app)
    assert (config, app) == (fixture("config"), fixture("app"))

    # A camera keeps the name recordings gave it, and what was found out about it.
    assert converted["cameras"] == {
        BARN: {
            "name": "Barn",
            "source": "rtsp://farmer:secret@192.168.1.50:554/stream1",
            "onvif": {
                "address": "http://192.168.1.50/onvif/device_service",
                "profile": "main",
            },
            "device": {"mac": "aa:bb:cc:dd:ee:01", "serial": "4X1"},
        },
        YARD: {
            "name": "Yard",
            "source": "rtsp://farmer:secret@192.168.1.77:554/stream1",
        },
        OFFICE: {"name": "Office", "source": "0"},
    }
    assert converted["recipients"] == {
        "recipient-1": {"name": "Farmer", "token": "telegram-token", "chat": "412"}
    }
    assert converted["ai_connections"] == {
        "connection-1": {
            "name": "Verifier",
            "model": ["openai/vision"],
            "key": "verifier-key",
            "url": None,
            "headers": {},
        }
    }
    assert converted["alarm"] == {"topic": "farm-alarm"}
    assert converted["language"] == "nl"
    assert converted["health"]["url"] == config["health"]["url"]

    mounts, calvings = converted["detectors"].values()
    [mounts_then, calvings_then] = app["detectors"]
    assert (mounts["name"], calvings["name"]) == ("Cow Catcher", "Calving")
    assert (mounts["kind"], calvings["kind"]) == ("cow", "cow")
    assert mounts["preset"]["version"] == mounts_then["presetVersion"]
    assert calvings["preset"]["version"] == calvings_then["presetVersion"]
    areas = config["detectors"][0]["detection"]["areas"]
    area = areas[converted["cameras"][YARD]["source"]]
    assert mounts["cameras"] == {BARN: {}, YARD: {"area": area}}
    assert mounts["yolo"] == config["detectors"][0]["yolo"]
    assert mounts["vlm"][0]["connection"] == "connection-1"
    assert mounts["exporters"] == {
        "disk": [{"directory": "mounts"}],
        "telegram": [{"recipient": "recipient-1"}],
        "webhook": [],
        "alarm": False,
    }
    # The question waits for an AI connection, and the alarm is no longer a webhook.
    assert "connection" not in calvings["vlm"][0]
    assert calvings["exporters"]["webhook"] == []
    assert calvings["exporters"]["alarm"] is True


class Installation:
    """The files of an installation of version 1.0, and the store over them."""

    def __init__(self, folder: Path, config, app):
        self.folder = folder
        self.write("config", config)
        self.write("app", app)
        self.store = SettingsStore(
            folder / "config.json",
            Notes(folder / "app.json"),
            Presets(folder / "presets", preview=True),
        )

    def write(self, name, value):
        (self.folder / f"{name}.json").write_text(json.dumps(value))

    def file(self, name):
        return json.loads((self.folder / name).read_text())


@pytest.mark.anyio
async def test_settings_are_converted_as_they_are_first_read_and_the_old_files_kept(
    tmp_path,
):
    config, app = fixture("config"), fixture("app")
    phone = {"id": "a", "name": "Phone", "hash": "h", "created": 1.0, "expires": 2.0}
    notes = {"monitoring": True, "port": 8080, "devices": [phone]}
    since = "2026-10-16T12:00:00Z"
    old = {**app, **notes, "outages": {app["streams"][0]["id"]: since}}
    installation = Installation(tmp_path, config, old)

    settings = await installation.store.read()
    assert written(settings) == convert(config, app)
    assert installation.file("config.json") == written(settings)
    # What this computer noted stays; an outage names the camera as the settings do.
    assert installation.file("app.json") == {**notes, "outages": {BARN: since}}
    assert installation.file("config.json.version-1.0") == config
    assert installation.file("app.json.version-1.0") == old
    assert await installation.store.read() == settings


@pytest.mark.anyio
async def test_a_detector_follows_its_preset_on_and_one_with_its_own_settings_does_not(
    tmp_path,
):
    config, app = fixture("config"), fixture("app")
    config["detectors"][0]["yolo"]["confidence"] = 0.7
    app["detectors"][1].update(mode="low-power", autoUpdate=False)
    settings = await Installation(tmp_path, config, app).store.read()
    tuned, calving = settings.detectors.values()
    assert tuned.preset is None
    assert (calving.preset.id, calving.preset.mode) == ("calving-catcher", "low-power")
    assert calving.preset.version == app["detectors"][1]["presetVersion"]
    assert not calving.preset.auto_update


@pytest.mark.anyio
async def test_a_backup_of_version_1_0_is_converted_too(tmp_path):
    present = {"cameras": {}, "detectors": {}}
    installation = Installation(tmp_path, present, {})
    settings = await installation.store.restore(fixture("config"), fixture("app"))
    assert set(settings.cameras) == {BARN, YARD, OFFICE}


def test_settings_of_the_first_versions_are_read_without_names_lists_or_the_second_file():
    source = " rtsp://camera.test/live "
    quiet = {"start": "22:00", "end": "06:00"}
    telegram = [
        {"token": "one", "chat": "1", "alert_every": 3},
        {"token": "two", "chat": "2", "quiet": quiet},
    ]
    yolo = {"model": "yolo11n.pt", "strategy": "LATEST"}
    delivery = {"disk": {}, "telegram": telegram}
    detection = {"source": source}
    converted = convert(
        {
            "detectors": [
                {"detection": detection, "yolo": yolo, "vlm": None},
                {"detection": detection, "yolo": None, "exporters": delivery},
            ]
        }
    )
    source = source.strip()
    camera = {"name": "Camera 1", "source": source}
    assert converted["cameras"] == {camera_id(source): camera}
    first, second = converted["detectors"].values()
    assert (first["name"], second["name"]) == ("Detector 1", "Detector 2")
    assert first["yolo"] == {"model": "yolo11n.pt"}
    assert second["exporters"]["disk"] == [{}]
    assert second["exporters"]["telegram"] == [
        {"recipient": "recipient-1", "alert_every": 3},
        {"recipient": "recipient-2"},
    ]
    assert [(r["name"], r.get("quiet")) for r in converted["recipients"].values()] == [
        ("Telegram 1", None),
        ("Telegram 2", quiet),
    ]


@pytest.mark.parametrize(
    ("model", "url", "asked"),
    [
        (["gemini/a", "gemini/b"], None, (["gemini/a", "gemini/b"], None)),
        ("gpt-5-mini", None, (["openai/gpt-5-mini"], None)),
        ("openai/v", "http://nas:8000/v1", (["openai/v"], "http://nas:8000/v1")),
        ("ollama_chat/l", "http://nas:11434", (["ollama/l"], "http://nas:11434/v1")),
        ("ollama_chat/l", "http://nas:11434/", (["ollama/l"], "http://nas:11434/v1")),
        ("ollama/l", "http://nas:11434/v1", (["ollama/l"], "http://nas:11434/v1")),
    ],
)
def test_an_ai_model_is_asked_where_version_1_0_asked_it(model, url, asked):
    service = {"label": "AI", "model": model, "url": url, "key": "key"}
    converted = convert({"detectors": []}, {"llms": [service]})
    [connection] = converted["ai_connections"].values()
    assert (connection["model"], connection["url"]) == asked


def test_a_camera_named_after_its_address_gets_a_name_without_the_login():
    address = "rtsp://farmer:secret@192.168.1.20:554/stream"
    streams = [{"label": address, "source": address}]
    converted = convert({"detectors": []}, {"streams": streams})
    [camera] = converted["cameras"].values()
    assert camera == {"name": "Camera 1", "source": address}


@pytest.mark.parametrize(
    ("config", "app", "file", "place"),
    [
        (
            {"detectors": [{"detection": {"source": 5}}]},
            {},
            "config.json",
            "detectors.0.detection.source",
        ),
        ({"detectors": []}, {"streams": "secret"}, "app.json", "streams"),
        (
            {"detectors": []},
            {"telegrams": [{"token": "secret"}]},
            "app.json",
            "telegrams.0.chat",
        ),
    ],
)
def test_settings_that_cannot_be_converted_name_the_file_and_place_never_what_is_there(
    config, app, file, place
):
    with pytest.raises(Problem) as refused:
        convert(config, app)
    assert refused.value.code == "invalid_settings"
    detail = str(refused.value.params["detail"])
    assert detail.startswith(f"{file}: ") and place in detail
    assert "secret" not in repr(refused.value)
