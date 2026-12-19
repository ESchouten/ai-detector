from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from aidetector.adapters.dino import DinoValidator
from aidetector.adapters.exporters.archive_metadata import EventMetadata
from aidetector.adapters.media.images import encode_jpeg
from aidetector.application.delivery import EventDelivery
from aidetector.application.pipeline import VerificationPipeline
from aidetector.application.ports import camera_id
from aidetector.configuration import DetectorConfig, DinoConfig, DiskConfig
from aidetector.domain.models import (
    BoundingBox,
    DetectionEvent,
    EventResult,
    Observation,
    ValidationResult,
    ValidationStatus,
)
from aidetector.domain.policy import Cooldown, ExportPolicy
from tests.support.onnx_model import write_embedding_model

NOW = datetime(2026, 1, 2)
MOUNTS = (DiskConfig(directory="mounts"),)


class ByColour:
    key = "test-encoder"

    def embed(self, images):
        colours = np.stack([image.mean(axis=(0, 1)) for image in images])
        # Treat JPEG colour bleed as noise so the reference directions are exact.
        return np.eye(3, dtype=np.float32)[colours.argmax(axis=1)]


def frame(real, n=0):
    image = np.zeros((80, 120, 3), np.uint8)
    image[20:60, 40:80, int(real)] = 255
    return Observation(
        NOW + timedelta(seconds=n),
        image,
        {"mounting": 0.97},
        (BoundingBox(40, 20, 80, 60, "mounting", 0.97),),
    )


def event(*real):
    return DetectionEvent(
        "barn", tuple(frame(value, i) for i, value in enumerate(real))
    )


def bank(root):
    paths = []
    for i in range(6):
        real = i < 3
        folder = root / "mounts" / "unvalidated" / str(i)
        folder.mkdir(parents=True)
        record = event(real)
        result = EventResult(
            record, ValidationResult(ValidationStatus.UNVALIDATED), f"{i:032x}"
        )
        data = EventMetadata.from_result(result, str(i)).model_dump()
        data.update(
            review={"validated": real, "source": "web", "reviewed_at": NOW.isoformat()},
            end=(NOW - timedelta(days=i + 1)).isoformat(),
        )
        (folder / "metadata.json").write_text(json.dumps(data))
        (folder / "clean.jpg").write_bytes(encode_jpeg(record.best.image))
        paths.append(folder / "metadata.json")
    return paths


def validator(root, mode="filter", disks=MOUNTS):
    return DinoValidator(
        DinoConfig(model="local.onnx", mode=mode), ByColour(), root, disks
    )


def test_dino_advice_preserves_delivery_and_archive(tmp_path):
    bank(tmp_path)
    sample = event(False, False, False, False)
    result = (
        EventDelivery(
            (), Cooldown(), VerificationPipeline(dino=validator(tmp_path, "observe"))
        )
        .deliver(sample)
        .result
    )
    assert result.validation.status is ValidationStatus.UNVALIDATED
    info = EventMetadata.from_result(result, "t")
    assert info.dino.decision == "likely_false"
    assert not info.dino.filtered
    assert info.dino.frames == 3
    assert info.dino.rule.model_key == "test-encoder"
    assert info.dino.rule.mode == "observe"
    assert info.dino.rule.similarity_min == 0.85
    assert info.dino.rule.margin_min == 0.05
    assert info.dino.rule.examples_min == 3
    assert sorted(s.offset_seconds for s in info.dino.samples) == [0, 2, 3]
    assert all(s.negative_similarity == 1 for s in info.dino.samples)
    assert info.dino.positive_similarity == 0
    assert info.dino.negative_similarity == 1
    assert EventMetadata.model_validate_json(info.model_dump_json()).dino == info.dino
    assert ExportPolicy().accepts(sample, result.validation)


def test_filter_requires_agreement_and_does_not_consume_cooldown(tmp_path):
    bank(tmp_path)
    gate = validator(tmp_path)
    delivery = EventDelivery((), Cooldown(100), VerificationPipeline(dino=gate))
    sample = event(False, False, False)
    first, mid, last = sample.observations
    sample = replace(
        sample,
        observations=(first, mid.with_encoded_image(encode_jpeg(mid.image)), last),
    )
    result = delivery.deliver(sample).result
    assert result.validation.status is ValidationStatus.REJECTED
    assert result.validation.dino.filtered
    assert not ExportPolicy().accepts(sample, result.validation)
    assert ExportPolicy(export_rejected=True).accepts(sample, result.validation)
    assert (
        delivery.deliver(event(True, True, True)).result.validation.dino.decision
        == "likely_real"
    )
    mixed = gate.validate(event(True, False, False)).dino
    assert mixed.decision == "uncertain"
    assert not mixed.filtered
    assert sorted(s.negative_similarity for s in mixed.samples) == [0, 1, 1]
    assert gate.validate(event(False, False)).status is ValidationStatus.UNVALIDATED


@pytest.mark.parametrize(
    "change",
    [
        {"review": None, "validated": False},
        {"camera": camera_id("next door")},
        {"end": NOW.isoformat()},
        {"event_id": f"{1:032x}"},
    ],
)
def test_examples_are_distinct_earlier_manual_reviews_for_this_camera(tmp_path, change):
    file = bank(tmp_path)[0]
    gate = validator(tmp_path)
    assert gate.validate(event(False, False, False)).dino.filtered
    data = json.loads(file.read_text())
    file.write_text(json.dumps({**data, **change}))
    review = gate.validate(event(False, False, False)).dino
    assert (review.positives, review.negatives, review.decision) == (2, 3, "learning")


def test_examples_are_the_reviews_in_this_events_archive_folder_of_any_class(
    tmp_path,
):
    file = bank(tmp_path)[0]
    data = json.loads(file.read_text())
    file.write_text(json.dumps({**data, "confidences": {"calf": 0.99}}))
    assert validator(tmp_path).validate(event(False, False, False)).dino.filtered
    elsewhere = validator(tmp_path, disks=(DiskConfig(directory="calvings"),))
    review = elsewhere.validate(event(False, False, False)).dino
    assert (review.positives, review.negatives, review.decision) == (0, 0, "learning")
    by_class = validator(tmp_path, disks=(DiskConfig(),))
    assert by_class.validate(event(False, False, False)).dino.decision == "learning"
    (tmp_path / "mounts").rename(tmp_path / "mounting")
    assert by_class.validate(event(False, False, False)).dino.filtered


def test_multi_object_or_multiple_classes_never_suppress(tmp_path):
    bank(tmp_path)
    gate = validator(tmp_path)
    sample = event(False, False, False)
    first = sample.best
    for extra in (
        replace(first, boxes=first.boxes * 2),
        replace(first, confidence={"calf": 0.91}),
        replace(first, boxes=()),
    ):
        result = gate.validate(
            replace(sample, observations=(*sample.observations, extra))
        )
        assert result.dino.decision == "uncertain"
        assert result.status is ValidationStatus.UNVALIDATED


def test_missing_model_keeps_the_event_eligible(tmp_path):
    config = DinoConfig(model="local.onnx", mode="filter")
    result = DinoValidator(config, None, tmp_path, MOUNTS).validate(
        event(False, False, False)
    )
    assert result.dino.decision == "unavailable"
    assert result.dino.label == "mounting"
    assert not result.dino.samples
    assert result.status is ValidationStatus.UNVALIDATED


def test_live_comparison_uses_normalised_onnx_embeddings_and_skips_broken_refs(
    tmp_path,
):
    from aidetector.adapters.individuals.embedding import EmbeddingModel, model_key

    paths = bank(tmp_path)
    path = str(tmp_path / "encoder.onnx")
    write_embedding_model(path, size=None)
    config = DinoConfig(model=path, mode="filter")
    model = EmbeddingModel(path, model_key(path), config.size, processor=True)
    check = DinoValidator(config, model, tmp_path, MOUNTS)
    result = check.validate(event(False, False, False)).dino
    assert result.filtered
    assert result.rule.model_key == model_key(path) + "-224"
    assert path not in repr(result)
    assert check.validate(event(True, True, True)).dino.decision == "likely_real"
    (paths[1].parent / "clean.jpg").write_bytes(b"broken")
    after_restart = DinoValidator(config, model, tmp_path, MOUNTS)
    review = after_restart.validate(event(False, False, False)).dino
    assert (review.positives, review.negatives, review.decision) == (2, 3, "learning")


def test_dino_requires_detector_boxes():
    with pytest.raises(ValueError, match="YOLO detection boxes"):
        DetectorConfig.model_validate(
            {"detection": {"source": "barn.mp4"}, "dino": {"model": "local.onnx"}}
        )


def test_failed_inference_keeps_normal_delivery(tmp_path):
    class Broken:
        key = "broken"

        def embed(self, images):
            raise RuntimeError("model unavailable")

    bank(tmp_path)
    check = DinoValidator(
        DinoConfig(model="local.onnx", mode="filter"), Broken(), tmp_path, MOUNTS
    )
    result = check.validate(event(False, False, False))
    assert result.dino.decision == "unavailable"
    assert result.dino.label == "mounting"
    assert not result.dino.samples
    assert result.status is ValidationStatus.UNVALIDATED
