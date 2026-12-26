import json
from contextlib import nullcontext
from datetime import datetime
from itertools import count
from threading import Event

import cv2
import pytest

from aidetector.adapters.exporters.disk import DiskExporter
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.media.images import encode_jpeg
from aidetector.adapters.sources.files import FileSource
from aidetector.application.delivery import Destination, EventDelivery
from aidetector.application.pipeline import DetectionPipeline, VerificationPipeline
from aidetector.bootstrap import run_application
from aidetector.configuration.detectors import DiskConfig
from aidetector.configuration.settings import Config
from aidetector.contract.recordings import EventMetadata
from aidetector.domain.models import (
    BoundingBox,
    Observation,
    ValidationResult,
    ValidationStatus,
)
from aidetector.domain.policy import Cooldown, EventPolicy, ExportPolicy
from tests.support.media import write_video
from tests.support.settings import watching


class ScheduledDetector:
    labels = frozenset({"cow"})

    def __init__(self):
        self.frame_index = 0

    def detect(self, sources):
        outputs = {}
        for source, frames in sources.items():
            frame = frames[-1]
            matching = self.frame_index in (1, 2, 3)
            scores = {"cow": 0.8 + self.frame_index * 0.05} if matching else {}
            boxes = (
                (BoundingBox(8, 8, 24, 32, "cow", scores["cow"]),) if matching else ()
            )
            outputs[source] = (
                Observation(frame.date, frame.image, scores, boxes=boxes),
            )
            self.frame_index += 1
        return outputs


class ApprovingValidator:
    def validate(self, event):
        return ValidationResult(ValidationStatus.APPROVED)


def test_configured_minimum_blocks_a_single_new_class_during_cooldown(
    tmp_path, monkeypatch, caplog
):
    class CalvingDetector:
        labels = frozenset({"calf", "legs"})

        def __init__(self):
            self.index = 0

        def detect(self, sources):
            outputs = {}
            for source, frames in sources.items():
                frame = frames[-1]
                scores = {"calf": 0.91}
                if self.index == 5:
                    scores["legs"] = 0.7
                outputs[source] = (Observation(frame.date, frame.image, scores),)
                self.index += 1
            return outputs

    monkeypatch.setattr(
        "aidetector.adapters.inference.yolo.open_detector",
        lambda *args, **kwargs: nullcontext(CalvingDetector()),
    )
    write_video(tmp_path / "input.avi")
    (tmp_path / "test.pt").write_bytes(b"stand-in for the inference adapter")
    config = Config.model_validate(
        watching(
            "input.avi",
            detection={"frames_width": 64},
            yolo={
                "model": "test.pt",
                "frames_min": 3,
                "time_max": 0.5,
                "timeout": 0,
                "include_trailing_time": 0,
                "cooldown": {"calf": 43200, "legs": 1800},
            },
            kind="cow",
            exporters={"disk": {"directory": "calving"}},
        )
    )
    caplog.set_level("INFO")
    run_application(config, tmp_path, tmp_path)

    recordings = list(
        (tmp_path / "detections/calving/unvalidated").glob("*/metadata.json")
    )
    assert len(recordings) == 1
    recording = json.loads(recordings[0].read_text())
    assert recording["confidences"] == {"calf": 0.91}
    assert (recording["detector"], recording["kind"]) == ("detector-1", "cow")
    assert "Event skipped: not enough frames outside cooldown" in caplog.messages


@pytest.mark.parametrize("category", [None, "Camera 1"])
def test_video_to_validated_archive_uses_real_media_and_flushes_at_eof(
    tmp_path, category
):
    video = tmp_path / "input.avi"
    write_video(video)
    source = FileSource(
        {"barn": str(video)}, width=1280, interval=0, started_at=datetime(2026, 1, 1)
    )
    pipeline = DetectionPipeline(
        ScheduledDetector(),
        lambda _: EventPolicy(min_frames=3, inactivity_timeout=2, trailing_time=0.2),
    )
    root = tmp_path / "detections"
    exporter = DiskExporter(DiskConfig(directory=category), root, EventMedia())
    delivery = EventDelivery(
        "detector-1",
        (Destination("disk", exporter, ExportPolicy()),),
        Cooldown(),
        VerificationPipeline(vlm=ApprovingValidator()),
    )
    completed = []
    try:
        for batch in source.batches():
            completed.extend(pipeline.process(batch))
    finally:
        source.close()
    assert pipeline.finish() == []
    assert len(completed) == 1
    assert delivery.deliver(completed[0]).failures == 0

    category_path = root / (category or "cow")
    [directory] = list((category_path / "approved").iterdir())
    assert list(root.glob("*/approved/*/metadata.json")) == [
        directory / "metadata.json"
    ]
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["validated"] is True
    assert metadata["detections"] == 5
    assert metadata["duration"] == 0.4
    assert metadata["confidence"] == pytest.approx(0.95)
    assert metadata["timestamp"] == directory.name
    assert metadata["start"] == "2026-01-01T00:00:00.100000"
    assert metadata["end"] == "2026-01-01T00:00:00.500000"
    assert metadata["crop"] == {"x1": 8, "y1": 8, "x2": 24, "y2": 32}
    EventMetadata.model_validate(metadata)
    assert cv2.imread(str(directory / "best.jpg")).shape == (48, 64, 3)
    assert cv2.imread(str(directory / "clean.jpg")).shape == (48, 64, 3)
    capture = cv2.VideoCapture(str(directory / "video.mp4"))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
        assert capture.read()[0]
    finally:
        capture.release()
    assert list((category_path / ".pending").iterdir()) == []


def test_no_yolo_flow_archives_unclassified_frames_without_overwriting(tmp_path):
    video = tmp_path / "input.avi"
    write_video(video, frames=1)
    source = FileSource(
        {"barn": str(video)}, width=1280, interval=0, started_at=datetime(2026, 1, 1)
    )
    pipeline = DetectionPipeline()
    batch = next(source.batches())
    [event] = pipeline.process(batch)
    root = tmp_path / "detections"
    delivery = EventDelivery(
        "detector-1",
        (
            Destination(
                "disk", DiskExporter(DiskConfig(), root, EventMedia()), ExportPolicy()
            ),
        ),
        Cooldown(),
    )
    assert delivery.deliver(event).failures == 0
    assert delivery.deliver(event).failures == 0
    directories = sorted((root / "unclassified" / "unvalidated").iterdir())
    assert len(directories) == 2
    assert directories[0].name != directories[1].name
    for directory in directories:
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["validated"] is None
        assert metadata["confidences"] == {}
        assert metadata["timestamp"] == directory.name


def test_each_file_flushes_before_the_next_file_is_read(tmp_path):
    first, second = tmp_path / "first.avi", tmp_path / "second.avi"
    write_video(first, frames=4)
    write_video(second, frames=4)
    source = FileSource(
        {"barn": str(first), "yard": str(second)}, width=1280, interval=0
    )
    pipeline = DetectionPipeline(
        ScheduledDetector(), lambda _: EventPolicy(min_frames=3)
    )
    ended = []
    for batch in source.batches():
        if "yard" in batch.frames:
            assert ended == ["barn"]
        ended.extend(event.camera for event in pipeline.process(batch))
    assert ended == ["barn"]
    assert pipeline.finish() == []


def record_every_frame(tmp_path, monkeypatch):
    """Runs a detector that archives every frame of its one event, and gives the
    raw pictures it saw and how the run went."""
    seen = []

    class SeeingDetector(ScheduledDetector):
        def detect(self, sources):
            seen.extend(frame.image for [frame] in sources.values())
            return super().detect(sources)

    monkeypatch.setattr(
        "aidetector.adapters.inference.yolo.open_detector",
        lambda *args, **kwargs: nullcontext(SeeingDetector()),
    )
    write_video(tmp_path / "input.avi")
    (tmp_path / "test.pt").write_bytes(b"stand-in")
    config = Config.model_validate(
        watching(
            "input.avi",
            detection={"frames_width": 64},
            yolo={
                "model": "test.pt",
                "frames_min": 3,
                "time_max": 10,
                "timeout": 2,
                "include_trailing_time": 0.2,
            },
            exporters={"disk": {"directory": "calving", "strategy": "ALL"}},
        )
    )
    [stats] = run_application(config, tmp_path, tmp_path)
    return seen, stats


def test_run_application_compresses_non_best_window_frames_end_to_end(
    tmp_path, monkeypatch
):
    recorded_events = []

    class InspectingExporter(DiskExporter):
        def export(self, result):
            recorded_events.append(result.event)
            super().export(result)

    monkeypatch.setattr("aidetector.bootstrap.DiskExporter", InspectingExporter)
    record_every_frame(tmp_path, monkeypatch)

    [event] = recorded_events
    assert len(event.observations) == 5
    assert event.best.image is not None
    assert event.best.encoded_image is None
    non_best = [item for item in event.observations if item is not event.best]
    assert all(
        item.image is None
        and item.encoded_image is not None
        and item.encoded_image().startswith(b"\xff\xd8")
        for item in non_best
    )
    [directory] = (tmp_path / "detections/calving/unvalidated").iterdir()
    assert (directory / "best.jpg").is_file()
    assert (directory / "clean.jpg").is_file()
    assert (directory / "video.mp4").is_file()


def test_pictures_compressed_beside_detection_keep_their_content_and_order(
    tmp_path, monkeypatch
):
    calls = count()
    second_done = Event()

    def first_is_done_last(image, quality):
        call = next(calls)
        if call == 0:
            assert second_done.wait(10)
        jpeg = encode_jpeg(image, quality)
        if call == 1:
            second_done.set()
        return jpeg

    monkeypatch.setattr("aidetector.bootstrap.encode_jpeg", first_is_done_last)
    seen, stats = record_every_frame(tmp_path, monkeypatch)

    assert not stats.failed
    [directory] = (tmp_path / "detections/calving/unvalidated").iterdir()
    # The event is the second to the sixth picture; the fourth is its best.
    assert [path.read_bytes() for path in sorted(directory.glob("*_?.jpg"))] == [
        encode_jpeg(image, 95 if index == 3 else 85)
        for index, image in enumerate(seen[1:6], start=1)
    ]


def test_picture_that_cannot_be_compressed_is_a_failed_delivery(tmp_path, monkeypatch):
    def failing(image, quality):
        raise MediaError("JPEG encoding failed")

    monkeypatch.setattr("aidetector.bootstrap.encode_jpeg", failing)
    _, stats = record_every_frame(tmp_path, monkeypatch)

    assert (stats.events, stats.delivery_failures) == (1, 1)
    assert list((tmp_path / "detections/calving/unvalidated").iterdir()) == []
