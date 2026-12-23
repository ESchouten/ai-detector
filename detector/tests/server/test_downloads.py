"""What people download, and what is read back from a backup."""

import io
import json
import zipfile
from pathlib import Path

import pytest

from aidetector.server.downloads import (
    backup_files,
    diagnostic_files,
    recording_files,
    settings_in_backup,
    zipped,
)
from aidetector.server.problems import Problem
from aidetector.server.recordings import Archive
from tests.server.test_recordings import METADATA, TIMESTAMP, record

FIXTURES = Path(__file__).parent / "fixtures" / "version-1-0"


def unzipped(entries) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(b"".join(zipped(entries)))) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_a_zip_holds_files_and_texts_as_they_are_and_leaves_out_what_was_removed(
    tmp_path,
):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"\x00" * 200_000)
    files = unzipped(
        [
            ("README.txt", "hello"),
            ("video.mp4", video),
            ("gone.jpg", tmp_path / "gone.jpg"),
        ]
    )
    assert files == {"README.txt": b"hello", "video.mp4": b"\x00" * 200_000}


def test_recordings_are_grouped_by_reviewed_stage_and_the_same_moment_in_two_stages_overwrites_nothing(
    tmp_path,
):
    root = tmp_path / "detections"
    first = record(root)
    (first / "clean.jpg").write_bytes(b"clean")
    (first / "best.jpg").write_bytes(b"best")
    (first / "notes.txt").write_text("not a recording file")
    record(
        root,
        folder="rejected",
        review={
            "validated": True,
            "source": "web",
            "reviewed_at": "2026-09-22T11:00:00Z",
        },
    )
    later = "2026-09-23T08-00-00.000000"
    record(root, folder="rejected", timestamp=later)
    archive = Archive(root)
    files = unzipped(recording_files(archive, archive.locations(), photos_only=False))
    assert sorted(files) == [
        "README.txt",
        f"detections/cow/approved/{TIMESTAMP}-approved/best.jpg",
        f"detections/cow/approved/{TIMESTAMP}-approved/clean.jpg",
        f"detections/cow/approved/{TIMESTAMP}-approved/metadata.json",
        f"detections/cow/approved/{TIMESTAMP}-rejected/metadata.json",
        f"detections/cow/rejected/{later}/metadata.json",
    ]
    assert b"3 recorded events" in files["README.txt"]
    assert (
        json.loads(files[f"detections/cow/rejected/{later}/metadata.json"])[
            "confidence"
        ]
        == METADATA["confidence"]
    )
    photos = unzipped(recording_files(archive, archive.locations(), photos_only=True))
    assert "PHOTOS-ONLY.txt" in photos
    assert not any(name.endswith("best.jpg") for name in photos)


SETTINGS = {
    "cameras": {
        "barn": {"name": "Barn", "source": "rtsp://admin:hunter22@192.168.1.10/stream"}
    },
    "recipients": {
        "farmer": {
            "name": "Farmer",
            "token": "123456:telegram-secret",
            "chat": "987654",
        }
    },
}


def test_a_backup_is_read_from_its_zip_from_a_zip_of_version_1_0_or_from_config_json_alone():
    backup = unzipped(backup_files(SETTINGS))
    assert sorted(backup) == ["README.txt", "config.json"]
    assert settings_in_backup(b"".join(zipped(backup_files(SETTINGS)))) == SETTINGS
    assert settings_in_backup(json.dumps(SETTINGS).encode()) == SETTINGS
    old = b"".join(
        zipped(
            [
                ("config.json", (FIXTURES / "config.json").read_text()),
                ("app.json", (FIXTURES / "app.json").read_text()),
            ]
        )
    )
    converted = settings_in_backup(old)
    assert {camera["name"] for camera in converted["cameras"].values()} >= {"Office"}
    for damaged in (
        b"PK\x03\x04 broken",
        b"not json",
        b"".join(zipped([("README.txt", "no settings")])),
    ):
        with pytest.raises(Problem, match="not_a_backup"):
            settings_in_backup(damaged)


def test_diagnostics_hold_logs_and_settings_without_secrets_device_keys_pictures_or_sightings(
    tmp_path,
):
    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    (data / "config.json").write_text(json.dumps(SETTINGS))
    (data / "app.json").write_text(
        json.dumps({"devices": [{"key": "device-key"}], "monitoring": True})
    )
    (data / "logs" / "detector.log").write_text(
        "Bot 123456:telegram-secret said no\nreading rtsp://admin:hunter22@192.168.1.10/stream\n"
    )
    (data / "logs" / "detector.log.1").write_text("older \x1b[31mred\x1b[0m line\n")
    (data / "logs" / "picture.jpg").write_bytes(b"jpeg")
    cows = data / "individuals" / "cow"
    cows.mkdir(parents=True)
    (cows / "places.json").write_text(
        json.dumps({"Robot 2": {"url": "http://farm/?token=farm-secret"}})
    )
    (cows / "agrigate.jsonl").write_text(
        '{"token": "x", "said": "Bot 123456:telegram-secret"}\nnot json\n'
    )
    (cows / "exits.json").write_text("{broken")
    (cows / "sightings").mkdir()
    files = {
        name: text
        for name, text in diagnostic_files(data, "2.0.0", {"provider": "CPU"})
    }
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
    assert "\x1b" not in files["logs/detector.log.1"]
    assert (
        json.loads(files["settings/config.json"])["recipients"]["farmer"]["token"]
        == "***"
    )
    assert json.loads(files["individuals/cow/exits.json"]) == {
        "unreadable": "JSONDecodeError"
    }
    assert files["individuals/cow/agrigate.jsonl"].splitlines()[1] == "not json"
    assert json.loads(files["system.json"])["runtime"] == {"provider": "CPU"}


def test_diagnostics_are_made_also_without_settings_or_with_damaged_ones(tmp_path):
    (tmp_path / "config.json").write_text("{damaged")
    files = dict(diagnostic_files(tmp_path, "2.0.0", None))
    assert json.loads(files["settings/config.json"]) == {
        "unreadable": "JSONDecodeError"
    }
    assert json.loads(files["settings/app.json"]) is None
