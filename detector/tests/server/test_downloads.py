"""What people save from the app as a ZIP, and the backup they bring back."""

import hashlib
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from aidetector.server.downloads.backup import backup, in_backup
from aidetector.server.downloads.diagnostics import diagnostics
from aidetector.server.downloads.exports import named_pictures, recordings
from aidetector.server.downloads.zipping import zipped
from aidetector.server.individuals import KindFolder
from aidetector.server.paths import Paths
from aidetector.server.problems import Problem
from aidetector.server.recordings import Archive
from aidetector.server.settings.model import read, written
from tests.server.test_individuals import OUTLINE, id, provide, sighting
from tests.server.test_recordings import TIMESTAMP, record

VERSION_1_0 = Path(__file__).parent / "fixtures" / "version-1-0"
SETTINGS = {
    "cameras": {
        "barn": {"name": "Barn", "source": "rtsp://admin:hunter22@192.168.1.10/stream"}
    },
    "recipients": {
        "farmer": {
            "name": "987654",
            "token": "123456:telegram-secret",
            "chat": "987654",
        }
    },
    "health": {"url": "https://health.example/ping/health-secret", "interval": 60},
}


def as_zip(entries) -> bytes:
    return b"".join(zipped(entries))


def files_in(contents: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        assert archive.testzip() is None
        return {name: archive.read(name) for name in archive.namelist()}


def test_a_zip_holds_files_and_texts_without_what_was_removed_meanwhile(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00" * 600_000)
    gone = tmp_path / "gone.jpg"
    entries = [("README.txt", "hello"), ("clip.mp4", clip), ("gone.jpg", gone)]
    found = files_in(as_zip(entries))
    assert found == {"README.txt": b"hello", "clip.mp4": b"\x00" * 600_000}


def test_recordings_are_grouped_by_what_people_made_of_them(tmp_path):
    root = tmp_path / "detections"
    first = record(root)
    (first / "clean.jpg").write_bytes(b"clean")
    (first / "best.jpg").write_bytes(b"best")
    (first / "notes.txt").write_text("not of a recording")
    review = {
        "validated": True,
        "source": "web",
        "reviewed_at": "2026-09-22T11:00:00Z",
    }
    # Which brings it to the same stage as the first, of the same moment.
    record(root, folder="rejected", review=review)
    later = "2026-09-23T08-00-00.000000"
    record(root, folder="rejected", timestamp=later)
    archive = Archive(root)
    files = files_in(as_zip(recordings(archive, archive.find(), photos_only=False)))
    assert sorted(files) == [
        "README.txt",
        f"detections/cow/approved/{TIMESTAMP}-approved/best.jpg",
        f"detections/cow/approved/{TIMESTAMP}-approved/clean.jpg",
        f"detections/cow/approved/{TIMESTAMP}-approved/metadata.json",
        f"detections/cow/approved/{TIMESTAMP}-rejected/metadata.json",
        f"detections/cow/rejected/{later}/metadata.json",
    ]
    assert b"3 recorded events" in files["README.txt"]
    photos = files_in(as_zip(recordings(archive, archive.find(), photos_only=True)))
    assert "PHOTOS-ONLY.txt" in photos
    assert not any(name.endswith("best.jpg") for name in photos)


def test_named_pictures_come_with_a_manifest_that_says_who_is_on_each(tmp_path):
    cows = KindFolder(tmp_path / "cow")
    for number in "1234":
        sighting(cows, id(number), "2026-10-01T12:00:00")
    # Named at a place, by a person and by its tag; the last has no name.
    given = {"1": ("412", "agrigate"), "2": ("412", "person"), "3": ("87", "ear-tag")}
    provide(cows, **given)
    files = files_in(as_zip(named_pictures([cows], "1.2.3")))
    pictures = [f"photos/{id(number)}/crop-1.jpg" for number in "123"]
    assert sorted(files) == ["manifest.json", *pictures]
    manifest = json.loads(files["manifest.json"])
    assert manifest["individuals"] == ["412", "87"]
    first, second, third = manifest["photos"]
    assert first == {
        "key": f"{id('1')}-1",
        "individual": "412",
        "kind": "cow",
        "label": "cow",
        "t": datetime.fromisoformat("2026-10-01T12:00:00").timestamp(),
        "camera": first["camera"],
        "track": 1,
        "source": "agrigate",
        "confirmed": False,
        "monochrome": None,
        "visit": id("1"),
        "outline": [list(point) for point in OUTLINE],
        "file": pictures[0],
        # By which who receives it leaves out a picture it already has.
        "sha256": hashlib.sha256(files[pictures[0]]).hexdigest(),
    }
    assert [second["source"], third["source"]] == ["person", "ear-tag"]


def test_a_backup_is_read_also_from_version_1_0_and_from_its_config_json_alone():
    settings = read(SETTINGS)
    saved = as_zip(backup(settings))
    assert sorted(files_in(saved)) == ["README.txt", "config.json"]
    assert in_backup(saved) == (written(settings), None)
    assert in_backup(json.dumps(SETTINGS).encode()) == (SETTINGS, None)
    then = {
        name: (VERSION_1_0 / name).read_text() for name in ("config.json", "app.json")
    }
    config, app = in_backup(as_zip(then.items()))
    assert (config, app) == tuple(map(json.loads, then.values()))


@pytest.mark.parametrize(
    "contents",
    [b"PK\x03\x04 broken", b"not json", as_zip([("README.txt", "no settings")])],
)
def test_something_else_than_a_backup_is_told(contents):
    with pytest.raises(Problem, match="not_a_backup"):
        in_backup(contents)


def test_diagnostics_hold_logs_and_settings_without_secrets_devices_and_pictures(
    tmp_path,
):
    paths = Paths(tmp_path)
    paths.config.write_text(json.dumps(SETTINGS))
    notes = {"devices": [{"key": "device-key"}], "monitoring": True}
    paths.notes.write_text(json.dumps(notes))
    paths.logs.mkdir()
    (paths.logs / "detector.log").write_text(
        "Bot 123456:telegram-secret said no\n"
        "reading rtsp://admin:hunter22@192.168.1.10/stream\n"
    )
    (paths.logs / "detector.log.1").write_text("older \x1b[31mred\x1b[0m line\n")
    (paths.logs / "picture.jpg").write_bytes(b"jpeg")
    cows = paths.individuals / "cow"
    (cows / "sightings").mkdir(parents=True)
    (cows / "names.json").write_text("{}")
    (cows / "exits.json").write_text("{broken")
    (cows / "places.json").write_text(
        json.dumps({"Robot 2": {"url": "http://farm/?token=farm-secret"}})
    )
    (cows / "agrigate.jsonl").write_text(
        '{"said": "Bot 123456:telegram-secret"}\nnot json health-secret\n'
    )
    files = dict(diagnostics(paths, "2.0.0", {"provider": "CPU"}))
    assert sorted(files) == [
        "README.txt",
        "individuals/cow/agrigate.jsonl",
        "individuals/cow/exits.json",
        "individuals/cow/places.json",
        "logs/detector.log",
        "logs/detector.log.1",
        "settings/app.json",
        "settings/config.json",
        "system.json",
    ]
    everything = "\n".join(files.values())
    for secret in (
        "telegram-secret",
        "hunter22",
        "device-key",
        "987654",
        "farm-secret",
    ):
        assert secret not in everything
    config = json.loads(files["settings/config.json"])
    assert config["cameras"]["barn"]["source"] == "rtsp://***:***@192.168.1.10/stream"
    assert config["recipients"]["farmer"] == dict.fromkeys(
        ("name", "token", "chat"), "***"
    )
    assert config["health"] == {"url": "***", "interval": 60}
    assert files["logs/detector.log.1"] == "older red line\n"
    assert json.loads(files["system.json"])["runtime"] == {"provider": "CPU"}
    assert json.loads(files["individuals/cow/exits.json"]) == {
        "unreadable": "JSONDecodeError"
    }


def test_diagnostics_are_made_also_without_settings_or_with_damaged_ones(tmp_path):
    paths = Paths(tmp_path)
    paths.config.write_text("{damaged")
    files = dict(diagnostics(paths, "2.0.0", None))
    assert json.loads(files["settings/config.json"]) == {
        "unreadable": "JSONDecodeError"
    }
    assert json.loads(files["settings/app.json"]) is None
