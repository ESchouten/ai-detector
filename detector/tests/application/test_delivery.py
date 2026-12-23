from datetime import datetime, timedelta
from uuid import UUID

import numpy as np
import pytest

from aidetector.application.delivery import Destination, EventDelivery
from aidetector.application.pipeline import VerificationPipeline
from aidetector.application.ports import (
    DeliveryError,
    IdentificationUnavailable,
    ValidationUnavailable,
)
from aidetector.domain.models import (
    Candidate,
    DetectionEvent,
    Identification,
    Individual,
    Observation,
    ValidationResult,
    ValidationStatus,
)
from aidetector.domain.policy import Cooldown, EventPolicy, ExportPolicy


def event(second=0):
    observation = Observation(
        datetime(2026, 1, 1) + timedelta(seconds=second),
        np.zeros((8, 8, 3), dtype=np.uint8),
        {"cow": 0.9},
    )
    return DetectionEvent("camera", (observation,))


class RecordingExporter:
    def __init__(self, error=None):
        self.results = []
        self.error = error

    def export(self, result):
        self.results.append(result)
        if self.error:
            raise self.error


class Validator:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def validate(self, event):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return ValidationResult(self.result)


def test_event_identity_is_shared_across_destinations_and_unique_per_delivery():
    disk, telegram = RecordingExporter(), RecordingExporter()
    delivery = EventDelivery(
        "detector-1",
        (
            Destination("disk", disk, ExportPolicy()),
            Destination("telegram", telegram, ExportPolicy()),
        ),
        Cooldown(),
    )
    delivery.deliver(event())
    delivery.deliver(event(1))
    assert disk.results[0].id == telegram.results[0].id
    assert disk.results[0].id != disk.results[1].id
    assert UUID(disk.results[0].id).version == 4


def test_connection_failures_and_recovery_report_status_without_exposing_credentials():
    exporter = RecordingExporter(DeliveryError("secret connection error"))
    validator = Validator(ValidationUnavailable("secret validation error"))
    statuses = []
    delivery = EventDelivery(
        "detector-1",
        (
            Destination(
                "telegram-1", exporter, ExportPolicy(archive_failed_validation=True)
            ),
        ),
        Cooldown(),
        VerificationPipeline(vlm=validator),
        statuses.append,
    )
    delivery.deliver(event())
    assert [status.kind for status in statuses] == [
        "validation_failed",
        "delivery_failed",
    ]
    assert "secret" not in repr(statuses)
    statuses.clear()
    validator.result = ValidationStatus.APPROVED
    exporter.error = None
    delivery.deliver(event(1))
    assert [status.kind for status in statuses] == ["validation", "delivery"]


def test_optional_validation_exports_unvalidated_event(caplog):
    caplog.set_level("INFO")
    exporter = RecordingExporter()
    delivery = EventDelivery(
        "detector-1", (Destination("disk", exporter, ExportPolicy()),), Cooldown()
    )
    assert delivery.deliver(event()).failures == 0
    assert exporter.results[0].validation.status is ValidationStatus.UNVALIDATED
    assert "Event collected: 1 frame(s) over 0.00s" in caplog.text
    assert "Event validation: unvalidated" in caplog.text
    assert "Event delivered to disk" in caplog.text


@pytest.mark.parametrize(
    "threshold,rejected,exports",
    [
        (0.95, True, 0),
        (0.5, False, 0),
        (0.5, True, 1),
        ({"horse": 0.5}, True, 0),
        ({"cow": 0.9}, True, 1),
    ],
)
def test_export_filters_combine_confidence_and_rejection_policy(
    threshold, rejected, exports
):
    exporter = RecordingExporter()
    delivery = EventDelivery(
        "detector-1",
        (Destination("disk", exporter, ExportPolicy(threshold, rejected)),),
        Cooldown(),
        VerificationPipeline(vlm=Validator(ValidationStatus.REJECTED)),
    )
    delivery.deliver(event())
    assert len(exporter.results) == exports


def test_cooldown_prevents_repeated_validation_calls(caplog):
    caplog.set_level("INFO")
    validator = Validator(ValidationStatus.APPROVED)
    delivery = EventDelivery(
        "detector-1", (), Cooldown(10), VerificationPipeline(vlm=validator)
    )
    assert delivery.deliver(event(0)).result is not None
    assert delivery.deliver(event(9)).result is None
    assert delivery.deliver(event(10)).result is not None
    assert validator.calls == 2
    assert (
        caplog.messages.count("Event skipped: not enough frames outside cooldown") == 1
    )
    assert caplog.messages.count("Event validation: approved") == 2


@pytest.mark.parametrize("verified", [False, True])
def test_a_single_new_class_does_not_notify_during_another_class_cooldown(
    verified, caplog
):
    caplog.set_level("INFO")
    disk, telegram = RecordingExporter(), RecordingExporter()
    validator = Validator(ValidationStatus.APPROVED) if verified else None
    delivery = EventDelivery(
        "detector-1",
        (
            Destination("disk", disk, ExportPolicy()),
            Destination("telegram", telegram, ExportPolicy()),
        ),
        Cooldown({"calf": 43200, "legs": 1800}, lambda _: EventPolicy(min_frames=10)),
        VerificationPipeline(vlm=validator),
    )

    def calving(second, legs_frames):
        return DetectionEvent(
            "camera",
            tuple(
                Observation(
                    datetime(2026, 1, 1) + timedelta(seconds=second + i),
                    np.zeros((8, 8, 3), dtype=np.uint8),
                    {"calf": 0.91, **({"legs": 0.7} if i < legs_frames else {})},
                )
                for i in range(36)
            ),
        )

    assert delivery.deliver(calving(0, 0)).result is not None
    assert delivery.deliver(calving(1900, 1)).result is None
    assert len(disk.results) == len(telegram.results) == 1
    if validator is not None:
        assert validator.calls == 1
    assert "Event skipped: not enough frames outside cooldown" in caplog.messages

    sufficient = calving(2000, 10)
    report = delivery.deliver(sufficient)
    assert report.result is not None
    assert report.result.event is sufficient
    assert len(disk.results) == len(telegram.results) == 2
    if validator is not None:
        assert validator.calls == 2


@pytest.mark.parametrize(
    "outcome", [ValidationStatus.REJECTED, ValidationUnavailable("offline")]
)
def test_rejection_or_unavailable_validation_does_not_consume_cooldown(outcome):
    validator = Validator(outcome)
    delivery = EventDelivery(
        "detector-1", (), Cooldown(10), VerificationPipeline(vlm=validator)
    )
    delivery.deliver(event(0))
    delivery.deliver(event(1))
    assert validator.calls == 2


@pytest.mark.parametrize("verified", [False, True])
def test_delivery_failure_does_not_undo_acceptance_cooldown(verified):
    exporter = RecordingExporter(DeliveryError("HTTP status 503"))
    validator = Validator(ValidationStatus.APPROVED) if verified else None
    delivery = EventDelivery(
        "detector-1",
        (Destination("webhook", exporter, ExportPolicy()),),
        Cooldown(10),
        VerificationPipeline(vlm=validator),
    )

    first = delivery.deliver(event(0))
    repeated = delivery.deliver(event(1))

    assert first.failures == 1
    assert repeated.result is None
    assert len(exporter.results) == 1


def test_failed_validation_is_archived_but_does_not_notify():
    archive, notification = RecordingExporter(), RecordingExporter()
    delivery = EventDelivery(
        "detector-1",
        (
            Destination("disk", archive, ExportPolicy(archive_failed_validation=True)),
            Destination("webhook", notification, ExportPolicy(export_rejected=True)),
        ),
        Cooldown(),
        VerificationPipeline(
            vlm=Validator(
                ValidationUnavailable("All configured models are unavailable")
            )
        ),
    )
    assert delivery.deliver(event()).failures == 0
    assert notification.results == []
    assert archive.results[0].validation.status is ValidationStatus.FAILED
    assert (
        archive.results[0].validation.error == "All configured models are unavailable"
    )


def test_failed_destination_does_not_prevent_independent_destination(caplog):
    caplog.set_level("INFO")
    broken = RecordingExporter(DeliveryError("HTTP status 503"))
    working = RecordingExporter()
    delivery = EventDelivery(
        "detector-1",
        (
            Destination("webhook", broken, ExportPolicy()),
            Destination("disk", working, ExportPolicy()),
        ),
        Cooldown(),
    )
    assert delivery.deliver(event()).failures == 1
    assert len(working.results) == 1
    assert "Delivery to webhook failed: HTTP status 503" in caplog.text
    assert "Event delivered to webhook" not in caplog.text
    assert "Event delivered to disk" in caplog.text


def test_programming_error_surfaces_after_independent_destinations_are_attempted():
    working = RecordingExporter()
    delivery = EventDelivery(
        "detector-1",
        (
            Destination("broken", RecordingExporter(TypeError("bug")), ExportPolicy()),
            Destination("disk", working, ExportPolicy()),
        ),
        Cooldown(),
    )
    with pytest.raises(TypeError, match="bug"):
        delivery.deliver(event())
    assert len(working.results) == 1


def test_all_unexpected_destination_failures_remain_observable(caplog):
    working = RecordingExporter()
    first_error = TypeError("first bug")
    delivery = EventDelivery(
        "detector-1",
        (
            Destination("first", RecordingExporter(first_error), ExportPolicy()),
            Destination(
                "second", RecordingExporter(RuntimeError("second bug")), ExportPolicy()
            ),
            Destination("working", working, ExportPolicy()),
        ),
        Cooldown(),
    )
    with pytest.raises(TypeError, match="first bug") as caught:
        delivery.deliver(event())
    assert caught.value is first_error
    assert len(working.results) == 1
    assert "Unexpected delivery failure at first" in caplog.text
    assert "Unexpected delivery failure at second" in caplog.text
    assert "second bug" in caplog.text


class Identifier:
    def __init__(self, individuals=(), error=None):
        self.individuals = individuals
        self.error = error
        self.calls = []

    def identify(self, event):
        self.calls.append(event)
        if self.error:
            raise self.error
        return self.individuals


def test_results_carry_the_individuals_recognised_in_the_event(caplog):
    caplog.set_level("INFO")
    exporter = RecordingExporter()
    individuals = (
        Individual(
            3, "cow", "cow", "a" * 32, (Candidate("412", 0.8),), recognised=True
        ),
        Individual(
            5, "cow", "cow", "b" * 32, (Candidate("233", 0.4), Candidate("87", 0.3))
        ),
    )
    identifier = Identifier(individuals)
    delivery = EventDelivery(
        "detector-1",
        (Destination("disk", exporter, ExportPolicy()),),
        Cooldown(),
        identifier=identifier,
    )
    delivered = event()
    delivery.deliver(delivered)
    result = exporter.results[0]
    assert identifier.calls == [delivered]
    assert result.identification == Identification(individuals)
    assert [individual.name for individual in individuals] == ["412", None]
    assert "Individuals: 412, 233/87" in caplog.text


def test_rejected_events_are_not_identified():
    exporter = RecordingExporter()
    identifier = Identifier()
    delivery = EventDelivery(
        "detector-1",
        (Destination("disk", exporter, ExportPolicy(export_rejected=True)),),
        Cooldown(),
        VerificationPipeline(vlm=Validator(ValidationStatus.REJECTED)),
        identifier=identifier,
    )
    delivery.deliver(event())
    assert identifier.calls == []
    assert exporter.results[0].identification is None


def test_unavailable_identification_is_recorded_and_the_event_still_delivered(caplog):
    exporter = RecordingExporter()
    delivery = EventDelivery(
        "detector-1",
        (Destination("telegram", exporter, ExportPolicy()),),
        Cooldown(),
        identifier=Identifier(error=IdentificationUnavailable("disk full")),
    )
    assert delivery.deliver(event()).failures == 0
    assert exporter.results[0].identification == Identification(error="disk full")
    assert "Recognising individuals failed: disk full" in caplog.text


def test_a_fault_in_recognising_individuals_still_delivers_the_event(caplog):
    exporter = RecordingExporter()
    delivery = EventDelivery(
        "detector-1",
        (Destination("telegram", exporter, ExportPolicy()),),
        Cooldown(),
        identifier=Identifier(error=ValueError("broken numbers")),
    )
    assert delivery.deliver(event()).failures == 0
    assert exporter.results[0].identification == Identification(
        error="Recognising individuals failed: broken numbers"
    )
    assert "Traceback" in caplog.text


@pytest.mark.parametrize(
    "decision, filtered, outcome",
    [
        ("likely_false", True, ValidationStatus.REJECTED),
        ("likely_false", False, ValidationStatus.APPROVED),
        ("learning", False, ValidationStatus.APPROVED),
        ("uncertain", False, ValidationStatus.REJECTED),
        ("unavailable", False, ValidationStatus.APPROVED),
        ("likely_real", False, ValidationStatus.FAILED),
    ],
)
def test_verification_runs_dino_before_vlm_and_keeps_each_result(
    decision, filtered, outcome
):
    from aidetector.domain.models import DinoReview

    steps = []
    review = DinoReview(decision, filtered=filtered)
    sample = event()

    class Dino:
        def validate(self, candidate):
            assert candidate is sample
            steps.append("dino")
            return ValidationResult(
                ValidationStatus.REJECTED if filtered else ValidationStatus.UNVALIDATED,
                dino=review,
            )

    class Vlm:
        def validate(self, candidate):
            assert candidate is sample
            steps.append("vlm")
            if outcome is ValidationStatus.FAILED:
                raise ValidationUnavailable("offline")
            return ValidationResult(outcome)

    result = VerificationPipeline(dino=Dino(), vlm=Vlm()).validate(sample)
    assert steps == (["dino"] if filtered else ["dino", "vlm"])
    assert result.status is outcome
    assert result.dino == review
    assert result.error == ("offline" if outcome is ValidationStatus.FAILED else None)
