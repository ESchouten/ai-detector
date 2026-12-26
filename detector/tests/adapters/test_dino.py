from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial

import numpy as np
import pytest

from aidetector.adapters.dino import DinoValidator
from aidetector.adapters.exporters.metadata import event_metadata
from aidetector.adapters.media.images import encode_jpeg
from aidetector.application.delivery import EventDelivery
from aidetector.application.pipeline import VerificationPipeline
from aidetector.configuration.detectors import DetectorConfig, DinoConfig, DiskConfig
from aidetector.contract.recordings import EventMetadata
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
    """Embeds a picture as its strongest colour. With names, it also gives
    each colour's share as the score of the class named for it, in the
    pictures' blue, green, red order."""

    key = "test-encoder"
    margin = 0.0

    def __init__(self, names=()):
        self.names = names

    def infer(self, images):
        colours = np.stack([image.mean(axis=(0, 1)) for image in images])
        # Treat JPEG colour bleed as noise so the reference directions are exact.
        vectors = np.eye(3, dtype=np.float32)[colours.argmax(axis=1)]
        return vectors, (colours / 255).astype(np.float32) if self.names else None


# Blue is no event, green a mount and red a calf, as the frames below are lit.
NAMES = ("nothing", "mounting", "calf")
WATCHED = frozenset({"mounting", "calf"})


def frame(real, n=0, label="mounting"):
    image = np.zeros((80, 120, 3), np.uint8)
    image[20:60, 40:80, int(real)] = 255
    return Observation(
        NOW + timedelta(seconds=n),
        image,
        {label: 0.97},
        (BoundingBox(40, 20, 80, 60, label, 0.97),),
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
            record,
            ValidationResult(ValidationStatus.UNVALIDATED),
            f"{i:032x}",
            "detector-1",
        )
        data = event_metadata(result, str(i)).model_dump()
        data.update(
            review={
                "validated": real,
                "source": "web",
                "reviewed_at": f"{NOW.isoformat()}Z",
            },
            end=(NOW - timedelta(days=i + 1)).isoformat(),
        )
        (folder / "metadata.json").write_text(json.dumps(data))
        (folder / "clean.jpg").write_bytes(encode_jpeg(record.best.image))
        paths.append(folder / "metadata.json")
    return paths


def validator(root, mode="filter", disks=MOUNTS, names=(), **settings):
    return DinoValidator(
        DinoConfig(model="local.onnx", mode=mode, **settings),
        ByColour(names),
        root,
        disks,
        WATCHED,
    )


def test_dino_advice_preserves_delivery_and_archive(tmp_path):
    bank(tmp_path)
    sample = event(False, False, False, False)
    result = (
        EventDelivery(
            "detector-1",
            (),
            Cooldown(),
            VerificationPipeline(dino=validator(tmp_path, "observe")),
        )
        .deliver(sample)
        .result
    )
    assert result.validation.status is ValidationStatus.UNVALIDATED
    info = event_metadata(result, "t")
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
    delivery = EventDelivery(
        "detector-1", (), Cooldown(100), VerificationPipeline(dino=gate)
    )
    sample = event(False, False, False)
    first, mid, last = sample.observations
    sample = replace(
        sample,
        observations=(
            first,
            mid.with_encoded_image(partial(encode_jpeg, mid.image)),
            last,
        ),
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
        {"camera": "next door"},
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


def test_reviews_never_compare_a_picture_with_several_objects(tmp_path):
    bank(tmp_path)
    gate = validator(tmp_path)
    sample = event(False, False, False)
    first, *later = sample.observations
    crowded = replace(
        sample, observations=(replace(first, boxes=first.boxes * 2), *later)
    )
    result = gate.validate(crowded)
    assert result.dino.decision == "uncertain"
    assert (result.dino.positives, result.dino.negatives) == (0, 0)
    assert result.status is ValidationStatus.UNVALIDATED
    # Pictures in between carry the boxes only to draw them.
    drawn = replace(first, date=NOW + timedelta(seconds=9), confidence={})
    between = replace(sample, observations=(*sample.observations, drawn))
    review = gate.validate(between).dino
    assert review.filtered
    assert review.frames == 3


def test_a_trained_model_judges_events_without_any_review(tmp_path):
    gate = validator(tmp_path, names=NAMES)
    assert gate.rule.confidence == {"mounting": 0.5, "calf": 0.5}
    false = gate.validate(event(False, False, False, False))
    assert false.status is ValidationStatus.REJECTED
    review = false.dino
    assert (review.decision, review.source, review.filtered) == (
        "likely_false",
        "model",
        True,
    )
    assert (review.positives, review.negatives, review.frames) == (0, 0, 3)
    assert review.positive_similarity is None
    assert [(s.offset_seconds, s.label) for s in review.samples] == [
        (0, "mounting"),
        (2, "mounting"),
        (3, "mounting"),
    ]
    assert all(s.scores == {"mounting": 0, "calf": 0} for s in review.samples)
    assert (
        EventMetadata.model_validate_json(
            event_metadata(
                EventResult(event(False), false, f"{1:032x}", "detector-1"), "t"
            ).model_dump_json()
        ).dino
        == review
    )

    # One real picture among false ones keeps the alert.
    real = gate.validate(event(False, False, True, False, False))
    assert real.status is ValidationStatus.UNVALIDATED
    assert (real.dino.decision, real.dino.source) == ("likely_real", "model")
    assert max(s.scores["mounting"] for s in real.dino.samples) == 1


def test_the_strongest_picture_of_every_class_is_judged(tmp_path):
    gate = validator(tmp_path, names=NAMES)
    frames = [frame(False, n) for n in range(6)]
    # The only real sign shows in between, as another class.
    frames[2] = frame(2, 2, label="calf")
    review = gate.validate(DetectionEvent("barn", tuple(frames))).dino
    assert (review.decision, review.frames) == ("likely_real", 3)
    assert [s.offset_seconds for s in review.samples] == [0, 2, 5]

    # Without it, the false pictures are still told from every class.
    frames[2] = frame(False, 2, label="calf")
    assert gate.validate(DetectionEvent("barn", tuple(frames))).dino.filtered


def test_a_sign_of_the_event_taken_for_another_class_still_counts(tmp_path):
    gate = validator(tmp_path, names=NAMES)
    # The detector calls it a mount, the model a calf: both raise this alert.
    review = gate.validate(event(2, 2, 2)).dino
    assert (review.decision, review.source) == ("likely_real", "model")
    assert review.samples[0].scores == {"mounting": 0, "calf": 1}

    # A class the detector does not alert on does not make the event real.
    only_mounts = DinoValidator(
        DinoConfig(model="local.onnx", mode="filter"),
        ByColour(NAMES),
        tmp_path,
        MOUNTS,
        frozenset({"mounting"}),
    )
    assert only_mounts.rule.confidence == {"mounting": 0.5}
    assert only_mounts.validate(event(2, 2, 2)).dino.filtered


def test_a_box_the_model_cannot_judge_is_never_held_against_the_event(tmp_path):
    gate = validator(tmp_path, names=NAMES, confidence={"mounting": 0.5})
    assert gate.rule.confidence == {"mounting": 0.5}
    frames = [frame(False, n) for n in range(3)]
    assert gate.validate(DetectionEvent("barn", tuple(frames))).dino.filtered
    frames[1] = frame(False, 1, label="calf")
    review = gate.validate(DetectionEvent("barn", tuple(frames))).dino
    assert (review.decision, review.source, review.filtered) == (
        "learning",
        None,
        False,
    )
    assert review.samples[1].scores == {}

    tail = frozenset({"tail_up"})
    unknown = DinoValidator(
        DinoConfig(model="local.onnx", mode="filter"),
        ByColour(NAMES),
        tmp_path,
        MOUNTS,
        tail,
    )
    assert unknown.rule.confidence == {}
    review = unknown.validate(event(False, False, False)).dino
    assert (review.decision, review.filtered) == ("learning", False)


def test_every_object_of_a_picture_is_judged(tmp_path):
    gate = validator(tmp_path, names=NAMES)
    sample = event(False, False, False)
    first, *later = sample.observations
    image = first.image.copy()
    image[0:10, 0:10, 1] = 255
    second = BoundingBox(0, 0, 10, 10, "mounting", 0.9)
    crowded = replace(
        sample,
        observations=(
            replace(first, image=image, boxes=(*first.boxes, second)),
            *later,
        ),
    )
    review = gate.validate(crowded).dino
    assert (review.decision, review.frames, len(review.samples)) == (
        "likely_real",
        3,
        4,
    )
    lone = replace(first, image=image, boxes=(*first.boxes, replace(second, x2=20)))
    review = gate.validate(replace(sample, observations=(lone, *later))).dino
    assert review.samples[1].scores["mounting"] == 0.5
    assert review.decision == "likely_real"
    stricter = validator(tmp_path, names=NAMES, confidence=0.51)
    assert stricter.validate(replace(sample, observations=(lone, *later))).dino.filtered


def test_the_cameras_own_reviews_go_before_the_model(tmp_path):
    bank(tmp_path)
    # Here the farm's reviews say green is real and blue false; the model's
    # classes are named the other way round.
    contrary = ("mounting", "nothing", "calf")
    gate = DinoValidator(
        DinoConfig(model="local.onnx", mode="filter"),
        ByColour(contrary),
        tmp_path,
        MOUNTS,
        WATCHED,
    )
    kept = gate.validate(event(True, True, True))
    assert all(s.scores == {"mounting": 0, "calf": 0} for s in kept.dino.samples)
    assert (kept.dino.decision, kept.dino.source) == ("likely_real", "reviews")
    assert kept.status is ValidationStatus.UNVALIDATED
    stopped = gate.validate(event(False, False, False)).dino
    assert stopped.samples[0].scores["mounting"] == 1
    assert (stopped.decision, stopped.source, stopped.filtered) == (
        "likely_false",
        "reviews",
        True,
    )
    # Reviews that disagree among the pictures leave it to the model.
    mixed = gate.validate(event(True, False, False)).dino
    assert (mixed.decision, mixed.source) == ("likely_real", "model")


def test_a_confidence_for_a_class_the_model_does_not_name_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Unknown DINO classes: mountin"):
        validator(tmp_path, names=NAMES, confidence={"mountin": 0.5})
    with pytest.raises(ValueError, match="Available classes: none"):
        validator(tmp_path, confidence={"mounting": 0.5})


def test_a_model_that_names_none_of_the_detectors_classes_says_so(tmp_path, caplog):
    with caplog.at_level("INFO"):
        validator(tmp_path, names=NAMES)
    assert "The DINO model judges mounting, calf" in caplog.text
    caplog.clear()
    validator(tmp_path, names=("Mounting",))
    assert "judges none of the detector's classes: it names Mounting" in caplog.text


def test_missing_model_keeps_the_event_eligible(tmp_path):
    config = DinoConfig(model="local.onnx", mode="filter")
    result = DinoValidator(config, None, tmp_path, MOUNTS, WATCHED).validate(
        event(False, False, False)
    )
    assert result.dino.decision == "unavailable"
    assert result.dino.label == "mounting"
    assert not result.dino.samples
    assert result.status is ValidationStatus.UNVALIDATED


def test_live_comparison_uses_normalised_onnx_embeddings_and_skips_broken_refs(
    tmp_path,
):
    from aidetector.adapters.embedding import EmbeddingModel, model_key

    paths = bank(tmp_path)
    path = str(tmp_path / "encoder.onnx")
    write_embedding_model(path, size=None)
    config = DinoConfig(model=path, mode="filter")
    model = EmbeddingModel(path, model_key(path), config.size, processor=True)
    check = DinoValidator(config, model, tmp_path, MOUNTS, WATCHED)
    result = check.validate(event(False, False, False)).dino
    assert result.filtered
    assert result.rule.model_key == model_key(path) + "-224"
    assert path not in repr(result)
    assert check.validate(event(True, True, True)).dino.decision == "likely_real"
    (paths[1].parent / "clean.jpg").write_bytes(b"broken")
    after_restart = DinoValidator(config, model, tmp_path, MOUNTS, WATCHED)
    review = after_restart.validate(event(False, False, False)).dino
    assert (review.positives, review.negatives, review.decision) == (2, 3, "learning")


def test_dino_requires_detector_boxes():
    with pytest.raises(ValueError, match="YOLO detection boxes"):
        DetectorConfig.model_validate(
            {"cameras": {"barn": {}}, "dino": {"model": "local.onnx"}}
        )


def test_failed_inference_keeps_normal_delivery(tmp_path):
    class Broken(ByColour):
        def infer(self, images):
            raise RuntimeError("model unavailable")

    bank(tmp_path)
    check = DinoValidator(
        DinoConfig(model="local.onnx", mode="filter"),
        Broken(),
        tmp_path,
        MOUNTS,
        WATCHED,
    )
    result = check.validate(event(False, False, False))
    assert result.dino.decision == "unavailable"
    assert result.dino.label == "mounting"
    assert not result.dino.samples
    assert result.status is ValidationStatus.UNVALIDATED
