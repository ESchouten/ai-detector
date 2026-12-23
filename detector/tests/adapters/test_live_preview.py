import hashlib
import json
from datetime import datetime
from threading import Event
from time import monotonic, sleep, time

import numpy as np

from aidetector.adapters.files import replace_file
from aidetector.adapters.live_preview import LivePreview
from aidetector.adapters.media.images import decode_jpeg
from aidetector.adapters.sources.streams import CapturedFrame
from aidetector.domain.models import (
    BoundingBox,
    Candidate,
    Frame,
    Individual,
    Observation,
)


def wait_for(condition):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        result = condition()
        if result:
            return result
        sleep(0.02)
    raise AssertionError("Live preview did not progress")


def read_record(file):
    try:
        return json.loads(file.read_text())
    except FileNotFoundError:
        return None
    except PermissionError:
        # Windows refuses to open a file while the publisher replaces it.
        return None


def lease(directory, source, value=None):
    source_key = hashlib.sha256(source.encode()).hexdigest()
    leases = directory / "leases"
    leases.mkdir(parents=True, exist_ok=True)
    (leases / f"{source_key}.json").write_text(
        json.dumps(
            value if value is not None else {"version": 1, "expiresAt": time() + 12}
        )
    )
    return source_key


def observation(track_id=17, outline=()):
    return Observation(
        datetime(2026, 1, 1),
        np.zeros((16, 24, 3), dtype=np.uint8),
        {"cow": 0.9},
        (BoundingBox(1, 2, 10, 12, "cow", 0.9, track_id, outline),),
    )


def test_nothing_is_published_without_a_valid_viewer_and_late_viewer_works(tmp_path):
    publisher = LivePreview(tmp_path)
    publish = publisher.observer("detector-1", ("camera",))
    key = lease(tmp_path, "camera", ["malformed lease"])
    file = tmp_path / "frames" / f"{key}.detector-1.json"
    with publisher.open():
        wait_for(lambda: read_record(tmp_path / "session.json"))
        publish("camera", observation())
        sleep(0.3)
        assert not file.exists()
        lease(tmp_path, "camera")

        def publish_until_visible():
            publish("camera", observation())
            return read_record(file)

        record = wait_for(publish_until_visible)
        assert record["sourceKey"] == key
    assert not (tmp_path / "session.json").exists()


def test_multiple_rules_publish_picture_size_and_boxes_and_overwrite(tmp_path):
    key = lease(tmp_path, "rtsp://user:secret@camera/live")
    publisher = LivePreview(tmp_path, interval=0.01)
    first = publisher.observer("detector-1", ("rtsp://user:secret@camera/live",))
    second = publisher.observer("detector-2", ("rtsp://user:secret@camera/live",))
    file = tmp_path / "frames" / f"{key}.detector-1.json"
    with publisher.open():
        wait_for(lambda: read_record(tmp_path / "session.json"))
        first("rtsp://user:secret@camera/live", observation(20))
        second("rtsp://user:secret@camera/live", observation(80))
        wait_for(lambda: len(list((tmp_path / "frames").glob("*.json"))) == 2)
        record = read_record(file)
        assert record["runId"] == publisher.run_id
        assert record["boxes"] == [
            {
                "x1": 1,
                "y1": 2,
                "x2": 10,
                "y2": 12,
                "label": "cow",
                "confidence": 0.9,
                "trackId": 20,
                "outline": [],
                "identity": None,
            }
        ]
        assert record["image"] == {"width": 24, "height": 16}
        assert "secret" not in json.dumps(record)
        first("rtsp://user:secret@camera/live", observation(120))
        updated = wait_for(
            lambda: (
                (result := read_record(file))
                and result["publishedAt"] != record["publishedAt"]
                and result
            )
        )
        assert updated["boxes"][0]["trackId"] == 120
        assert len(list((tmp_path / "frames").iterdir())) == 2


class Register:
    def __init__(self):
        self.asked = []

    def identity(self, source, track_id):
        self.asked.append((source, track_id))
        if track_id != 7:
            return None
        return Individual(
            7,
            "cow",
            "a" * 32,
            (Candidate("412", 0.61), Candidate("233", 0.2)),
            True,
        )


def test_tracked_boxes_carry_who_they_are(tmp_path):
    key = lease(tmp_path, "camera")
    register = Register()
    publisher = LivePreview(tmp_path, interval=0.01)
    publish = publisher.observer("detector-1", ("camera",), register)
    file = tmp_path / "frames" / f"{key}.detector-1.json"
    with publisher.open():
        wait_for(lambda: read_record(tmp_path / "session.json"))
        publish("camera", observation(7))
        record = wait_for(lambda: read_record(file))
        assert record["boxes"][0]["identity"] == {
            "sighting": "a" * 32,
            "name": "412",
            "candidates": [
                {"name": "412", "score": 0.61},
                {"name": "233", "score": 0.2},
            ],
        }
        publish("camera", observation(None))
        untracked = wait_for(
            lambda: (
                (result := read_record(file))
                and result["boxes"][0]["trackId"] is None
                and result
            )
        )
        assert untracked["boxes"][0]["identity"] is None
    assert register.asked == [("camera", 7)]


def test_outlines_are_drawn_with_fewer_points(tmp_path):
    key = lease(tmp_path, "camera")
    publisher = LivePreview(tmp_path, interval=0.01)
    publish = publisher.observer("detector-1", ("camera",))
    file = tmp_path / "frames" / f"{key}.detector-1.json"
    # A square traced pixel by pixel along its sides.
    square = (
        *((x, 2) for x in range(2, 12)),
        *((12, y) for y in range(2, 12)),
        *((x, 12) for x in range(12, 2, -1)),
        *((2, y) for y in range(12, 2, -1)),
    )
    with publisher.open():
        wait_for(lambda: read_record(tmp_path / "session.json"))
        publish("camera", observation(outline=square))
        outline = wait_for(lambda: read_record(file))["boxes"][0]["outline"]
    assert sorted(outline) == [[2, 2], [2, 12], [12, 2], [12, 12]]


def test_slow_write_does_not_block_inference_and_keeps_only_latest_pending(
    tmp_path, monkeypatch
):
    key = lease(tmp_path, "camera")
    entered, release = Event(), Event()
    values = []

    def write(path, content):
        frame = path.parent.name == "frames"
        if frame and not entered.is_set():
            entered.set()
            assert release.wait(5)
        replace_file(path, content)
        # Counted once in place: Windows refuses to open a file while it is replaced.
        if frame:
            values.append(json.loads(content)["boxes"][0]["trackId"])

    monkeypatch.setattr("aidetector.adapters.live_preview.replace_file", write)
    publisher = LivePreview(tmp_path, interval=0.01)
    publish = publisher.observer("detector-1", ("camera",))
    with publisher.open():
        try:
            wait_for(lambda: (publish("camera", observation(1)), entered.is_set())[1])
            for value in range(2, 100):
                publish("camera", observation(value))
            assert values == []
        finally:
            release.set()
        wait_for(lambda: len(values) == 2)
        assert values == [1, 99]
        assert read_record(tmp_path / "frames" / f"{key}.detector-1.json")


def test_write_failure_does_not_starve_other_rules_and_disconnect_stops_publication(
    tmp_path, monkeypatch, caplog
):
    key = lease(tmp_path, "camera")

    def write(path, content):
        if path.name == f"{key}.detector-1.json":
            raise OSError("Preview folder is full")
        replace_file(path, content)

    monkeypatch.setattr("aidetector.adapters.live_preview.replace_file", write)
    publisher = LivePreview(tmp_path, interval=0.01)
    first = publisher.observer("detector-1", ("camera",))
    second = publisher.observer("detector-2", ("camera",))
    file = tmp_path / "frames" / f"{key}.detector-2.json"
    with publisher.open():
        wait_for(lambda: read_record(tmp_path / "session.json"))
        first("camera", observation(1))
        second("camera", observation(2))
        record = wait_for(lambda: read_record(file))
        assert "Preview folder is full" in caplog.text
        (tmp_path / "leases" / f"{key}.json").unlink()
        second("camera", observation(3))
        sleep(0.5)
        assert read_record(file) == record


def test_new_run_removes_old_frames_and_owned_temporary_files(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    key = "a" * 64
    (frames / f"{key}.detector-1.json").write_text("old run")
    (frames / f"{key}.detector-1.{'b' * 32}.tmp").write_text("unfinished")
    (frames / "unrelated.txt").write_text("keep")
    with LivePreview(tmp_path).open():
        wait_for(lambda: read_record(tmp_path / "session.json"))
        assert [file.name for file in frames.iterdir()] == ["unrelated.txt"]


def test_watched_camera_pictures_are_shown_eight_a_second_and_unwatched_not(tmp_path):
    publisher = LivePreview(tmp_path, interval=0.01)
    publisher.observer("detector-1", ("watched", "unwatched"))
    key = lease(tmp_path, "watched")
    other = hashlib.sha256(b"unwatched").hexdigest()
    frame = CapturedFrame(
        Frame(datetime(2026, 1, 1), np.zeros((960, 1920, 3), np.uint8))
    )
    with publisher.open(("watched", "unwatched")):
        session = wait_for(lambda: read_record(tmp_path / "session.json"))
        assert session["pictures"] == sorted([key, other])
        wait_for(lambda: publisher.wants("watched", 1.0))
        assert not publisher.wants("unwatched", 1.0)
        assert not publisher.wants("not captured", 1.0)
        publisher.show("watched", frame, 1.0)
        assert not publisher.wants("watched", 1.1)
        assert publisher.wants("watched", 1.125)
        file = tmp_path / "pictures" / f"{key}.jpg"
        wait_for(file.exists)
        picture = decode_jpeg(file.read_bytes())
        assert picture.shape == (480, 960, 3)
        assert not (tmp_path / "pictures" / f"{other}.jpg").exists()
