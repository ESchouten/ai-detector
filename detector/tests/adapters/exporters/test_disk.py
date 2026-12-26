import errno
import json
import logging
import shutil
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from aidetector.adapters.exporters.disk import DiskExporter
from aidetector.adapters.exporters.metadata import recorded_sightings
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.event_media import EventMedia
from aidetector.application.ports import DeliveryError
from aidetector.configuration.detectors import DiskConfig
from aidetector.contract.recordings import EventMetadata
from aidetector.domain.models import (
    Candidate,
    DetectionEvent,
    EventResult,
    Identification,
    Individual,
    Observation,
    ValidationResult,
    ValidationStatus,
)


def event_result(status=ValidationStatus.UNVALIDATED, error=None):
    observation = Observation(
        datetime(2026, 1, 1), np.zeros((8, 8, 3), dtype=np.uint8), {"cow": 0.9}
    )
    return EventResult(
        DetectionEvent("camera", (observation,)),
        ValidationResult(status, error),
        id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        detector="detector-1",
    )


def test_failed_archive_does_not_publish_partial_files(tmp_path, monkeypatch):
    media = EventMedia()

    def failed_video(*args, **kwargs):
        raise MediaError("Encoding failed")

    monkeypatch.setattr(media, "video", failed_video)
    exporter = DiskExporter(DiskConfig(strategy="ALL"), tmp_path, media)
    with pytest.raises(DeliveryError, match="Encoding failed"):
        exporter.export(event_result())
    assert list((tmp_path / "cow/unvalidated").iterdir()) == []
    assert list((tmp_path / "cow/.pending").iterdir()) == []


@pytest.mark.parametrize("collision", [errno.EEXIST, errno.ENOTEMPTY])
def test_archive_publication_retries_a_concurrent_timestamp_collision(
    tmp_path, monkeypatch, collision
):
    result = event_result()
    rename = Path.rename
    competing_archive = None

    def publish(path, target):
        nonlocal competing_archive
        if competing_archive is None:
            competing_archive = target
            target.mkdir()
            (target / "existing.txt").write_text("Existing archive")
            raise OSError(collision, "Destination already exists")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", publish)
    DiskExporter(DiskConfig(), tmp_path, EventMedia()).export(result)

    assert (competing_archive / "existing.txt").read_text() == "Existing archive"
    [metadata_path] = list(tmp_path.glob("cow/unvalidated/*/metadata.json"))
    metadata = EventMetadata.model_validate_json(metadata_path.read_text())
    assert metadata.timestamp == metadata_path.parent.name
    assert metadata.event_id == result.id
    assert metadata.camera == result.event.camera
    assert metadata.timestamp == "2026-01-01T00-00-00.000001"
    assert len(list((tmp_path / "cow/unvalidated").iterdir())) == 2
    assert list((tmp_path / "cow/.pending").iterdir()) == []


def test_archive_publication_failure_cleans_staging_and_reports_delivery_error(
    tmp_path, monkeypatch
):
    def cannot_publish(path, target):
        raise PermissionError(errno.EACCES, "Cannot publish archive")

    monkeypatch.setattr(Path, "rename", cannot_publish)
    with pytest.raises(DeliveryError, match="Cannot publish archive"):
        DiskExporter(DiskConfig(), tmp_path, EventMedia()).export(event_result())
    assert list((tmp_path / "cow/unvalidated").iterdir()) == []
    assert list((tmp_path / "cow/.pending").iterdir()) == []


@pytest.mark.parametrize(
    "status, stage, validated, error",
    [
        (ValidationStatus.APPROVED, "approved", True, None),
        (ValidationStatus.REJECTED, "rejected", False, None),
        (ValidationStatus.UNVALIDATED, "unvalidated", None, None),
        (ValidationStatus.FAILED, "unvalidated", None, "Verifier unavailable"),
    ],
)
def test_archive_preserves_public_stages_and_validation_metadata(
    tmp_path, status, stage, validated, error
):
    DiskExporter(DiskConfig(), tmp_path, EventMedia()).export(
        event_result(status, error)
    )
    [metadata_path] = list(tmp_path.glob("cow/*/*/metadata.json"))
    assert metadata_path.parent.parent.name == stage
    metadata = EventMetadata.model_validate_json(metadata_path.read_text())
    assert metadata.validated is validated
    assert metadata.validation_error == error


@pytest.mark.parametrize(
    "identification, individuals, failure",
    [
        (None, None, None),
        (Identification(error="disk full"), None, "disk full"),
        (
            Identification(
                (
                    Individual(
                        7,
                        "cow",
                        "cow",
                        "b" * 32,
                        (Candidate("412", 0.8),),
                        recognised=True,
                    ),
                    Individual(8, "cow", "cow", "c" * 32, (Candidate("233", 0.3),)),
                )
            ),
            [
                {
                    "track": 7,
                    "kind": "cow",
                    "label": "cow",
                    "sighting": "b" * 32,
                    "name": "412",
                    "candidates": [{"name": "412", "score": 0.8}],
                },
                {
                    "track": 8,
                    "kind": "cow",
                    "label": "cow",
                    "sighting": "c" * 32,
                    "name": None,
                    "candidates": [{"name": "233", "score": 0.3}],
                },
            ],
            None,
        ),
    ],
)
def test_archive_records_the_recognised_individuals(
    tmp_path, identification, individuals, failure
):
    plain = event_result()
    DiskExporter(DiskConfig(), tmp_path, EventMedia()).export(
        replace(plain, identification=identification)
    )
    [metadata_path] = list(tmp_path.glob("cow/unvalidated/*/metadata.json"))
    metadata = json.loads(metadata_path.read_text())
    assert metadata["individuals"] == individuals
    assert metadata["individuals_error"] == failure
    EventMetadata.model_validate(metadata)


def test_published_metadata_leaves_the_review_to_the_web_application(tmp_path):
    DiskExporter(DiskConfig(), tmp_path, EventMedia()).export(event_result())
    [metadata_path] = list(tmp_path.glob("cow/unvalidated/*/metadata.json"))
    assert "review" not in json.loads(metadata_path.read_text())


def test_all_strategy_archives_every_frame_and_the_standard_event_files(tmp_path):
    started = datetime(2026, 1, 1)
    observations = tuple(
        Observation(
            started + timedelta(seconds=second),
            np.full((24, 32, 3), color, dtype=np.uint8),
            confidence,
        )
        for second, color, confidence in (
            (0, 0, {}),
            (0, 120, {"cow": 0.95}),
            (1, 240, {"cow": 0.8}),
        )
    )
    result = EventResult(
        DetectionEvent("camera", observations),
        ValidationResult(ValidationStatus.APPROVED),
        id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        detector="detector-1",
    )

    DiskExporter(DiskConfig(strategy="ALL"), tmp_path, EventMedia()).export(result)

    [directory] = (tmp_path / "cow/approved").iterdir()
    frame_names = (
        "2026-01-01T00-00-00.000000_0.jpg",
        "2026-01-01T00-00-00.000000_1.jpg",
        "2026-01-01T00-00-01.000000_2.jpg",
    )
    assert {path.name for path in directory.iterdir()} == {
        *frame_names,
        "best.jpg",
        "clean.jpg",
        "video.mp4",
        "metadata.json",
    }
    for filename, observation in zip(frame_names, observations, strict=True):
        image = cv2.imread(str(directory / filename))
        assert np.array_equal(image, observation.image)
    assert np.array_equal(
        cv2.imread(str(directory / "clean.jpg")), result.event.best.image
    )
    assert cv2.imread(str(directory / "best.jpg")).shape == (24, 32, 3)
    metadata = EventMetadata.model_validate_json(
        (directory / "metadata.json").read_text()
    )
    assert metadata.timestamp == directory.name
    assert metadata.detections == 3
    assert metadata.confidences == {"cow": 0.95}
    assert metadata.duration == 1
    assert metadata.validated is True

    capture = cv2.VideoCapture(str(directory / "video.mp4"))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        for expected in observations:
            success, image = capture.read()
            assert success
            assert image.shape == expected.image.shape
            assert float(image.mean()) == pytest.approx(expected.image.mean(), abs=3)
        assert not capture.read()[0]
    finally:
        capture.release()
    assert list((tmp_path / "cow/.pending").iterdir()) == []


def test_recorded_sightings_caches_valid_entries_ignores_damaged_and_evicts(
    tmp_path, monkeypatch, caplog
):
    detections = tmp_path / "detections"
    reader = recorded_sightings(detections)
    assert reader() == frozenset()

    sid_a = "a" * 32
    sid_pending = "b" * 32
    payload = {
        "timestamp": "2026-01-01T00-00-00.000000",
        "validated": True,
        "confidence": 0.9,
        "confidences": {"cow": 0.9},
        "detections": 1,
        "start": "2026-01-01T00:00:00",
        "end": "2026-01-01T00:00:01",
        "duration": 1.0,
        "individuals": [
            {
                "track": 1,
                "label": "cow",
                "sighting": sid_a,
                "name": None,
                "candidates": [],
            }
        ],
    }
    good = detections / "heat" / "approved" / "2026-01-01T00-00-00.000000"
    good.mkdir(parents=True)
    (good / "metadata.json").write_text(json.dumps(payload), encoding="utf-8")

    pending = detections / "heat" / ".pending" / "event-1"
    pending.mkdir(parents=True)
    pending_payload = {
        **payload,
        "individuals": [
            {
                "track": 2,
                "label": "cow",
                "sighting": sid_pending,
                "name": None,
                "candidates": [],
            }
        ],
    }
    (pending / "metadata.json").write_text(
        json.dumps(pending_payload), encoding="utf-8"
    )

    broken = detections / "calving" / "unvalidated" / "2026-01-01T01-00-00.000000"
    broken.mkdir(parents=True)
    (broken / "metadata.json").write_text("{not-json", encoding="utf-8")

    reads = 0
    real_read_bytes = Path.read_bytes

    def counting_read(self: Path) -> bytes:
        nonlocal reads
        if self.name == "metadata.json":
            reads += 1
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", counting_read)
    caplog.set_level(logging.WARNING)
    assert reader() == frozenset({sid_a})
    assert reads == 2
    assert "Ignoring damaged recording metadata" in caplog.text

    # Unchanged directories (valid and damaged) are served from cache.
    assert reader() == frozenset({sid_a})
    assert reads == 2

    # Deleting a recording drops its sighting on the next scan.
    shutil.rmtree(good)
    assert reader() == frozenset()

    # Transient I/O errors propagate so callers skip cleanup for that pass.
    def fail_iterdir(self: Path):
        raise PermissionError("busy")

    monkeypatch.setattr(Path, "iterdir", fail_iterdir)
    with pytest.raises(PermissionError):
        reader()


def test_all_strategy_reuses_compressed_frames_without_reencoding(
    tmp_path, monkeypatch
):
    from unittest.mock import Mock

    from aidetector.adapters.media.images import encode_jpeg

    started = datetime(2026, 1, 1)
    raw_first = np.full((24, 32, 3), 40, dtype=np.uint8)
    raw_best = np.full((24, 32, 3), 180, dtype=np.uint8)
    preencoded = encode_jpeg(raw_first, quality=85)

    observations = (
        Observation(started, None, {}, encoded_image=lambda: preencoded),
        Observation(started + timedelta(seconds=1), raw_best, {"cow": 0.95}),
    )
    result = EventResult(
        DetectionEvent("camera", observations),
        ValidationResult(ValidationStatus.APPROVED),
        id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        detector="detector-1",
    )

    encoder = Mock(wraps=encode_jpeg)
    monkeypatch.setattr("aidetector.adapters.exporters.disk.encode_jpeg", encoder)
    DiskExporter(DiskConfig(strategy="ALL"), tmp_path, EventMedia()).export(result)

    [directory] = (tmp_path / "cow/approved").iterdir()
    assert {path.name for path in directory.iterdir()} == {
        "2026-01-01T00-00-00.000000_0.jpg",
        "2026-01-01T00-00-01.000000_1.jpg",
        "best.jpg",
        "clean.jpg",
        "video.mp4",
        "metadata.json",
    }
    assert (directory / "2026-01-01T00-00-00.000000_0.jpg").read_bytes() == preencoded
    # Only the single raw observation was JPEG-encoded by DiskExporter.
    assert encoder.call_count == 1
    metadata = EventMetadata.model_validate_json(
        (directory / "metadata.json").read_text()
    )
    assert metadata.detections == 2
    assert metadata.duration == 1
