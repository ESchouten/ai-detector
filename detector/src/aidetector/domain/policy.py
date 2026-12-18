from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from aidetector.domain.models import (
    DetectionEvent,
    DinoReview,
    DinoRule,
    DinoSample,
    EventResult,
    Observation,
    ValidationResult,
    ValidationStatus,
)

ConfidenceThreshold = float | dict[str, float]


def confidence_matches(
    confidence: Mapping[str, float], threshold: ConfidenceThreshold | None
) -> bool:
    if threshold is None:
        return True
    if isinstance(threshold, dict):
        return any(
            name in threshold and score >= threshold[name]
            for name, score in confidence.items()
        )
    return max(confidence.values(), default=0.0) >= threshold


@dataclass(frozen=True)
class EventPolicy:
    min_frames: int = 3
    max_duration: float = 60
    inactivity_timeout: float = 5
    trailing_time: float = 1


def score_dino(
    review: DinoReview, rule: DinoRule, samples: tuple[DinoSample, ...]
) -> DinoReview:
    """Base the decision on every sampled frame. The averages are descriptive."""

    def supports(match: float, other: float) -> bool:
        return match >= rule.similarity_min and match - other > rule.margin_min

    if not samples:
        return replace(review, decision="unavailable")
    false_alarm = all(
        supports(s.negative_similarity, s.positive_similarity) for s in samples
    )
    real = all(supports(s.positive_similarity, s.negative_similarity) for s in samples)
    return replace(
        review,
        decision="likely_false"
        if false_alarm
        else "likely_real"
        if real
        else "uncertain",
        filtered=rule.mode == "filter"
        and false_alarm
        and len({s.offset_seconds for s in samples}) == 3,
        frames=len(samples),
        samples=samples,
        positive_similarity=sum(s.positive_similarity for s in samples) / len(samples),
        negative_similarity=sum(s.negative_similarity for s in samples) / len(samples),
    )


@dataclass(frozen=True)
class ExportPolicy:
    confidence: ConfidenceThreshold | None = None
    export_rejected: bool = False
    archive_failed_validation: bool = False

    def accepts(self, event: DetectionEvent, validation: ValidationResult) -> bool:
        if not confidence_matches(event.best.confidence, self.confidence):
            return False
        if validation.status is ValidationStatus.FAILED:
            return self.archive_failed_validation
        if validation.status is ValidationStatus.REJECTED:
            return self.export_rejected
        return True


class Cooldown:
    def __init__(self, seconds: float | dict[str, float] = 0, *, min_frames: int = 1):
        self.seconds = seconds
        self.min_frames = min_frames
        self._last_accepted: dict[tuple[str, str], datetime] = {}

    def _outside(self, source: str, name: str, date: datetime) -> bool:
        previous = self._last_accepted.get((source, name))
        duration = (
            self.seconds.get(name, 0)
            if isinstance(self.seconds, dict)
            else self.seconds
        )
        return previous is None or (date - previous).total_seconds() >= duration

    def allows(self, event: DetectionEvent) -> bool:
        if not any(observation.confidence for observation in event.observations):
            return True
        return (
            sum(
                any(
                    self._outside(event.source, name, observation.date)
                    for name in observation.confidence
                )
                for observation in event.observations
            )
            >= self.min_frames
        )

    def record(self, result: EventResult) -> None:
        """Only approved or deliberately unvalidated outcomes consume cooldown."""
        if result.validation.status not in (
            ValidationStatus.APPROVED,
            ValidationStatus.UNVALIDATED,
        ):
            return
        event = result.event
        best: dict[str, Observation] = {}
        for observation in event.observations:
            for name, score in observation.confidence.items():
                candidate = best.get(name)
                if self._outside(event.source, name, observation.date) and (
                    candidate is None or score > candidate.confidence[name]
                ):
                    best[name] = observation
        # Decide against the old cooldowns before updating any class in this event.
        for name, observation in best.items():
            self._last_accepted[event.source, name] = observation.date
