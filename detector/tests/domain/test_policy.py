from datetime import datetime, timedelta

import numpy as np
import pytest

from aidetector.domain.models import (
    DetectionEvent,
    EventResult,
    Observation,
    ValidationResult,
    ValidationStatus,
)
from aidetector.domain.policy import Cooldown, EventPolicy, confidence_matches

START = datetime(2026, 1, 1)
IMAGE = np.zeros((8, 8, 3), dtype=np.uint8)


def observation(second: float, **scores: float) -> Observation:
    return Observation(START + timedelta(seconds=second), IMAGE, scores)


def result(event: DetectionEvent, status: ValidationStatus) -> EventResult:
    return EventResult(
        event, ValidationResult(status), id="a" * 32, detector="detector-1"
    )


def test_default_cooldown_allows_an_immediate_repeat():
    cooldown = Cooldown()
    event = DetectionEvent("camera", (observation(0, cow=0.9),))
    cooldown.record(result(event, ValidationStatus.APPROVED))

    assert cooldown.allows(event)


def test_unscored_events_have_no_class_cooldown():
    cooldown = Cooldown(3600)
    event = DetectionEvent("camera", (observation(0),))
    cooldown.record(result(event, ValidationStatus.UNVALIDATED))

    assert cooldown.allows(event)


def test_cooldown_uses_source_and_class_with_inclusive_boundary():
    cooldown = Cooldown({"cow": 10, "horse": 2})
    first = DetectionEvent("one", (observation(0, cow=0.8),))
    assert cooldown.allows(first)
    cooldown.record(result(first, ValidationStatus.APPROVED))
    assert not cooldown.allows(DetectionEvent("one", (observation(9, cow=0.8),)))
    assert cooldown.allows(DetectionEvent("one", (observation(10, cow=0.8),)))
    assert cooldown.allows(DetectionEvent("two", (observation(1, cow=0.8),)))
    assert cooldown.allows(DetectionEvent("one", (observation(1, horse=0.8),)))


def test_a_clock_that_goes_back_does_not_make_a_cooldown_longer():
    cooldown = Cooldown(900)
    first = DetectionEvent("camera", (observation(3600, cow=0.8),))
    cooldown.record(result(first, ValidationStatus.APPROVED))
    again = DetectionEvent("camera", (observation(1, cow=0.8),))
    assert cooldown.allows(again)
    cooldown.record(result(again, ValidationStatus.APPROVED))
    assert not cooldown.allows(DetectionEvent("camera", (observation(2, cow=0.8),)))

    none = Cooldown(0)
    none.record(result(first, ValidationStatus.APPROVED))
    assert none.allows(again)


def test_unspecified_cooldown_class_is_unrestricted():
    cooldown = Cooldown({"cow": 10})
    event = DetectionEvent("one", (observation(0, horse=0.8),))
    cooldown.record(result(event, ValidationStatus.APPROVED))
    assert cooldown.allows(event)


@pytest.mark.parametrize(
    "status, consumes_cooldown",
    [
        (ValidationStatus.APPROVED, True),
        (ValidationStatus.UNVALIDATED, True),
        (ValidationStatus.REJECTED, False),
        (ValidationStatus.FAILED, False),
    ],
)
def test_cooldown_uses_validation_outcome(status, consumes_cooldown):
    cooldown = Cooldown(10)
    first = DetectionEvent("camera", (observation(0, cow=0.9),))

    cooldown.record(result(first, status))

    repeated = DetectionEvent("camera", (observation(1, cow=0.9),))
    assert cooldown.allows(repeated) is not consumes_cooldown
    assert cooldown.allows(DetectionEvent("camera", (observation(10, cow=0.9),)))


@pytest.mark.parametrize("status", [ValidationStatus.REJECTED, ValidationStatus.FAILED])
def test_unsuccessful_validation_preserves_the_previous_cooldown(status):
    cooldown = Cooldown(10)
    accepted = DetectionEvent("camera", (observation(0, cow=0.9),))
    unsuccessful = DetectionEvent("camera", (observation(5, cow=0.9),))

    cooldown.record(result(accepted, ValidationStatus.APPROVED))
    cooldown.record(result(unsuccessful, status))

    assert not cooldown.allows(DetectionEvent("camera", (observation(9, cow=0.9),)))
    assert cooldown.allows(DetectionEvent("camera", (observation(10, cow=0.9),)))


@pytest.mark.parametrize("legs_frames, allowed", [(9, False), (10, True)])
def test_frames_inside_calf_cooldown_cannot_qualify_a_new_legs_event(
    legs_frames, allowed
):
    cooldown = Cooldown(
        {"calf": 43200, "legs": 1800}, lambda _: EventPolicy(min_frames=10)
    )
    first = DetectionEvent(
        "camera", tuple(observation(i, calf=0.91, legs=0.7) for i in range(10))
    )
    cooldown.record(result(first, ValidationStatus.UNVALIDATED))
    repeated = DetectionEvent(
        "camera",
        tuple(
            observation(
                1900 + i, calf=0.91, **({"legs": 0.7} if i < legs_frames else {})
            )
            for i in range(36)
        ),
    )

    assert cooldown.allows(repeated) is allowed


def test_minimum_counts_eligible_images_once_and_does_not_count_context():
    cooldown = Cooldown(policy=lambda _: EventPolicy(min_frames=2))
    too_short = DetectionEvent(
        "camera", (observation(0), observation(1, cow=0.9, horse=0.8), observation(2))
    )
    enough = DetectionEvent(
        "camera", (observation(0, cow=0.9), observation(1, horse=0.8))
    )

    assert not cooldown.allows(too_short)
    assert cooldown.allows(enough)


def test_cooldown_expiring_during_an_event_counts_only_images_after_expiry():
    cooldown = Cooldown(10, lambda _: EventPolicy(min_frames=2))
    first = DetectionEvent("camera", (observation(0, cow=0.9), observation(1, cow=0.8)))
    cooldown.record(result(first, ValidationStatus.APPROVED))
    before_expiry = observation(9, cow=0.99)
    at_expiry = observation(10, cow=0.8)
    after_expiry = observation(11, cow=0.9)
    assert not cooldown.allows(DetectionEvent("camera", (before_expiry, at_expiry)))
    crossing = DetectionEvent("camera", (before_expiry, at_expiry, after_expiry))
    assert cooldown.allows(crossing)
    cooldown.record(result(crossing, ValidationStatus.APPROVED))

    assert not cooldown.allows(
        DetectionEvent("camera", (observation(20, cow=0.9), observation(21, cow=0.8)))
    )
    assert cooldown.allows(
        DetectionEvent("camera", (observation(21, cow=0.9), observation(22, cow=0.8)))
    )


def test_new_class_can_qualify_outside_the_best_image_without_resetting_a_blocked_class():
    cooldown = Cooldown({"calf": 10, "legs": 20}, lambda _: EventPolicy(min_frames=2))
    first = DetectionEvent(
        "camera", (observation(0, calf=0.9), observation(1, calf=0.8))
    )
    cooldown.record(result(first, ValidationStatus.UNVALIDATED))
    mixed = DetectionEvent(
        "camera",
        (observation(5, calf=0.99), observation(6, legs=0.8), observation(7, legs=0.7)),
    )
    assert cooldown.allows(mixed)
    cooldown.record(result(mixed, ValidationStatus.UNVALIDATED))

    assert mixed.best.confidence == {"calf": 0.99}
    assert not cooldown.allows(
        DetectionEvent("camera", (observation(8, legs=0.8), observation(9, legs=0.7)))
    )
    assert cooldown.allows(
        DetectionEvent("camera", (observation(10, calf=0.9), observation(11, calf=0.8)))
    )
    assert not cooldown.allows(
        DetectionEvent("camera", (observation(25, legs=0.8), observation(26, legs=0.7)))
    )
    assert cooldown.allows(
        DetectionEvent("camera", (observation(26, legs=0.8), observation(27, legs=0.7)))
    )


def test_confidence_thresholds_include_equality_and_support_no_model():
    assert confidence_matches({}, None)
    assert confidence_matches({}, 0)
    assert not confidence_matches({}, 0.1)
    assert confidence_matches({"cow": 0.8, "horse": 0.3}, {"cow": 0.8})
    assert not confidence_matches({"cow": 0.8}, {"horse": 0.5})


@pytest.mark.parametrize(
    "negative,positive,offset,decision,filtered",
    [
        (0.875, 0.5, 2, "likely_false", True),
        (0.874, 0.5, 2, "uncertain", False),
        (1.0, 0.875, 2, "uncertain", False),
        (1.0, 0, 1, "likely_false", False),
    ],
)
def test_dino_requires_three_distinct_times_and_each_frames_margin(
    negative, positive, offset, decision, filtered
):
    from aidetector.domain.models import DinoReview, DinoRule, DinoSample
    from aidetector.domain.policy import score_dino

    rule = DinoRule("test", "filter", {}, 3, 0.875, 0.125)
    samples = (
        DinoSample(0, "mounting", {}, 0, 1),
        DinoSample(1, "mounting", {}, 0, 1),
        DinoSample(offset, "mounting", {}, positive, negative),
    )
    result = score_dino(DinoReview("learning", rule=rule), rule, samples)
    assert result.decision == decision
    assert result.filtered is filtered
    assert result.source == (None if decision == "uncertain" else "reviews")
    assert result.samples == samples
    assert result.negative_similarity > rule.similarity_min


@pytest.mark.parametrize(
    "scores,similarities,decision,source",
    [
        # Below every class's confidence in every box: false.
        ([{"a": 0.49, "b": 0.69}] * 3, None, "likely_false", "model"),
        # A confidence is reached from the value itself, by any class, once.
        (
            [{"a": 0.49, "b": 0.7}, {"a": 0, "b": 0}, {"a": 0, "b": 0}],
            None,
            "likely_real",
            "model",
        ),
        (
            [{"a": 0.5, "b": 0}, {"a": 0, "b": 0}, {"a": 0, "b": 0}],
            None,
            "likely_real",
            "model",
        ),
        # A box the model could not judge is not held against the event.
        ([{"a": 0, "b": 0}, {}, {"a": 0, "b": 0}], None, "learning", None),
        ([{"a": 0.9, "b": 0}, {}, {}], None, "likely_real", "model"),
        # Clear reviews go before the model, either way.
        ([{"a": 0.9, "b": 0}] * 3, (0, 1), "likely_false", "reviews"),
        ([{"a": 0, "b": 0}] * 3, (1, 0), "likely_real", "reviews"),
        # Unclear reviews leave it to the model, and say so without one.
        ([{"a": 0, "b": 0}] * 3, (0.9, 0.9), "likely_false", "model"),
        ([{}] * 3, (0.9, 0.9), "uncertain", None),
    ],
)
def test_dino_model_judges_every_box_and_clear_reviews_go_first(
    scores, similarities, decision, source
):
    from aidetector.domain.models import DinoReview, DinoRule, DinoSample
    from aidetector.domain.policy import score_dino

    rule = DinoRule("test", "filter", {"a": 0.5, "b": 0.7}, 3, 0.875, 0.125)
    samples = tuple(
        DinoSample(offset, "a", judged, *(similarities or (None, None)))
        for offset, judged in enumerate(scores)
    )
    result = score_dino(DinoReview("learning", rule=rule), rule, samples)
    assert (result.decision, result.source) == (decision, source)
    assert result.filtered is (decision == "likely_false")
    assert (result.positive_similarity is None) is (similarities is None)
    observed = score_dino(
        DinoReview("learning"),
        DinoRule("test", "observe", rule.confidence, 3, 0.875, 0.125),
        samples,
    )
    assert (observed.decision, observed.filtered) == (decision, False)
    # Two boxes of one picture are one moment, not the three a filter needs.
    crowded = tuple(
        DinoSample(min(s.offset_seconds, 1), "a", s.scores) for s in samples
    )
    assert not score_dino(DinoReview("learning"), rule, crowded).filtered


def test_an_event_needs_the_frames_its_classes_need():
    cooldown = Cooldown(
        policy=lambda label: EventPolicy({"legs": 1, "tail_up": 3}[label])
    )
    assert cooldown.allows(DetectionEvent("one", (observation(0, legs=0.8),)))
    two = (observation(0, tail_up=0.8), observation(1, tail_up=0.8))
    assert not cooldown.allows(DetectionEvent("one", two))
    assert cooldown.allows(DetectionEvent("one", (*two, observation(2, tail_up=0.8))))
