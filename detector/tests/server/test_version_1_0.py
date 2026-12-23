"""Settings of version 1.0 are converted by the installation itself."""

import copy
import json
from pathlib import Path

import pytest

from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings.form import camera_id, normalized
from aidetector.server.settings.store import SettingsFiles, SettingsStore
from aidetector.server.settings.version_1_0 import from_version_1_0, is_version_1_0

FIXTURES = Path(__file__).parent / "fixtures" / "version-1-0"
BARN, YARD, OFFICE = "36a0d244bb96", "11558b6e242e", "5feceb66ffc8"


def fixture(name: str):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def convert(config, app=None):
    return normalized(from_version_1_0(config, app))


def test_the_settings_of_version_1_0_become_one_file_that_tells_everything_once():
    config, app = fixture("config"), fixture("app")
    before = copy.deepcopy((config, app))
    assert is_version_1_0(config, app)
    converted = convert(config, app)
    assert (config, app) == before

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
    assert converted["health"] == config["health"]

    mounts, calvings = (
        converted["detectors"]["detector-1"],
        converted["detectors"]["detector-2"],
    )
    assert mounts["name"] == "Cow Catcher"
    assert mounts["preset"] == {
        "id": "cow-catcher",
        "version": app["detectors"][0]["presetVersion"],
        "auto_update": True,
    }
    yard = converted["cameras"][YARD]["source"]
    assert mounts["cameras"] == {
        BARN: {},
        YARD: {"area": config["detectors"][0]["detection"]["areas"][yard]},
    }
    assert mounts["yolo"] == config["detectors"][0]["yolo"]
    assert [mounts["kind"], calvings["kind"]] == ["cow", "cow"]
    assert mounts["vlm"] == [
        {
            "prompt": "Is one cow mounting another cow in this image or video?",
            "strategy": "VIDEO",
            "connection": "connection-1",
        }
    ]
    assert mounts["exporters"] == {
        "disk": [{"directory": "mounts"}],
        "telegram": [{"recipient": "recipient-1"}],
        "webhook": [],
        "alarm": False,
    }
    assert calvings["name"] == "Calving"
    assert calvings["detection"] == {"interval": 1}
    # The question waits for an AI connection, and the alarm is no longer a webhook.
    assert "connection" not in calvings["vlm"][0]
    assert [calvings["exporters"]["webhook"], calvings["exporters"]["alarm"]] == [
        [],
        True,
    ]


def store(tmp_path: Path) -> tuple[SettingsStore, Path, Path]:
    config, app = tmp_path / "config.json", tmp_path / "app.json"
    return SettingsStore(SettingsFiles(config, Notes(app))), config, app


@pytest.mark.anyio
async def test_settings_are_converted_as_they_are_first_read_and_the_old_files_kept(
    tmp_path,
):
    settings, config_file, app_file = store(tmp_path)
    config, app = fixture("config"), fixture("app")
    since = "2026-10-16T12:00:00.000Z"
    devices = [
        {"id": "phone", "name": "Phone", "hash": "hash", "created": 1, "expires": 2}
    ]
    notes = {"monitoring": True, "port": 8080, "devices": devices}
    old = {**app, **notes, "outages": {app["streams"][0]["id"]: since}}
    config_file.write_text(json.dumps(config))
    app_file.write_text(json.dumps(old))

    read = await settings.read()
    assert read == convert(config, app)
    assert json.loads(config_file.read_text()) == read
    assert not is_version_1_0(read, None)
    # What this computer noted stays; an outage names the camera as the settings do.
    assert json.loads(app_file.read_text()) == {**notes, "outages": {BARN: since}}
    assert json.loads((tmp_path / "config.json.version-1.0").read_text()) == config
    assert json.loads((tmp_path / "app.json.version-1.0").read_text()) == old
    assert await settings.read() == read


@pytest.mark.anyio
async def test_a_detector_follows_its_preset_on_and_one_with_its_own_settings_does_not(
    tmp_path,
):
    settings, config_file, app_file = store(tmp_path)
    config, app = fixture("config"), fixture("app")
    config["detectors"][0]["yolo"]["confidence"] = 0.7
    app["detectors"][1].update(mode="low-power", autoUpdate=False)
    config_file.write_text(json.dumps(config))
    app_file.write_text(json.dumps(app))
    detectors = (await settings.read())["detectors"]
    assert "preset" not in detectors["detector-1"]
    assert detectors["detector-2"]["preset"] == {
        "id": "calving-catcher",
        "mode": "low-power",
        "version": app["detectors"][1]["presetVersion"],
        "auto_update": False,
    }


def test_settings_of_the_first_versions_are_read_without_names_lists_or_the_second_file():
    source = " rtsp://camera.test/live "
    telegram = [
        {"token": "one", "chat": "1", "alert_every": 3},
        {"token": "two", "chat": "2", "quiet": {"start": "22:00", "end": "06:00"}},
    ]
    converted = convert(
        {
            "detectors": [
                {
                    "detection": {"source": source},
                    "yolo": {"model": "yolo11n.pt", "strategy": "LATEST"},
                    "vlm": None,
                },
                {
                    "detection": {"source": source.strip()},
                    "yolo": None,
                    "exporters": {"disk": {}, "telegram": telegram},
                },
            ]
        }
    )
    camera = camera_id(source.strip())
    assert converted["cameras"] == {
        camera: {"name": "Camera 1", "source": source.strip()}
    }
    first, second = (
        converted["detectors"]["detector-1"],
        converted["detectors"]["detector-2"],
    )
    assert [first["name"], second["name"]] == ["Detector 1", "Detector 2"]
    assert first["yolo"] == {"model": "yolo11n.pt"}
    assert second["exporters"] == {
        "disk": [{}],
        "telegram": [
            {"recipient": "recipient-1", "alert_every": 3},
            {"recipient": "recipient-2"},
        ],
        "webhook": [],
        "alarm": False,
    }
    assert [(r["name"], r.get("quiet")) for r in converted["recipients"].values()] == [
        ("Telegram 1", None),
        ("Telegram 2", {"start": "22:00", "end": "06:00"}),
    ]


@pytest.mark.parametrize(
    ("model", "url", "asked"),
    [
        (
            ["gemini/gemini-3.8-flash", "gemini/gemini-3.7-flash"],
            None,
            (["gemini/gemini-3.8-flash", "gemini/gemini-3.7-flash"], None),
        ),
        ("gpt-5-mini", None, (["openai/gpt-5-mini"], None)),
        (
            "openai/vision",
            "http://nas:8000/v1",
            (["openai/vision"], "http://nas:8000/v1"),
        ),
        (
            "ollama_chat/llava",
            "http://nas:11434",
            (["ollama/llava"], "http://nas:11434/v1"),
        ),
        (
            "ollama_chat/llava",
            "http://nas:11434/",
            (["ollama/llava"], "http://nas:11434/v1"),
        ),
        (
            "ollama_chat/llava",
            "http://nas:11434/v1",
            (["ollama/llava"], "http://nas:11434/v1"),
        ),
    ],
)
def test_an_ai_model_is_asked_where_version_1_0_asked_it(model, url, asked):
    converted = convert(
        {"detectors": []},
        {"llms": [{"label": "AI", "model": model, "url": url, "key": "key"}]},
    )
    connection = converted["ai_connections"]["connection-1"]
    assert (connection["model"], connection["url"]) == asked


def test_a_camera_named_after_its_address_gets_a_name_without_the_login():
    address = "rtsp://farmer:secret@192.168.1.20:554/stream"
    converted = convert(
        {"detectors": []}, {"streams": [{"label": address, "source": address}]}
    )
    assert converted["cameras"] == {
        camera_id(address): {"name": "Camera 1", "source": address}
    }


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
    with pytest.raises(Problem) as raised:
        from_version_1_0(config, app)
    assert raised.value.code == "invalid_old_settings"
    assert raised.value.params["file"] == file
    assert place in str(raised.value.params["places"])
    assert "secret" not in repr(raised.value)
