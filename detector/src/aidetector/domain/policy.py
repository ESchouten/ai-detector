from __future__ import annotations

from collections.abc import Callable, Mapping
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
    """Decide from every sampled box. The averages are descriptive.

    The camera's own reviewed recordings go first when every box was compared
    with them and all agree. Otherwise the model decides: the event is false
    when it judged every box and none reaches a class's confidence, and real
    as soon as one does. A box it cannot judge is never held against the event.
    """

    def supports(match: float | None, other: float | None) -> bool:
        return (
            match is not None
            and other is not None
            and match >= rule.similarity_min
            and match - other > rule.margin_min
        )

    def real(sample: DinoSample) -> bool:
        return any(
            score >= rule.confidence[label] for label, score in sample.scores.items()
        )

    if not samples:
        return replace(review, decision="unavailable")
    decision, source = review.decision, None
    if all(supports(s.negative_similarity, s.positive_similarity) for s in samples):
        decision, source = "likely_false", "reviews"
    elif all(supports(s.positive_similarity, s.negative_similarity) for s in samples):
        decision, source = "likely_real", "reviews"
    elif any(real(s) for s in samples):
        decision, source = "likely_real", "model"
    elif all(s.scores for s in samples):
        decision, source = "likely_false", "model"
    elif any(s.positive_similarity is not None for s in samples):
        decision = "uncertain"
    compared = [
        (s.positive_similarity, s.negative_similarity)
        for s in samples
        if s.positive_similarity is not None and s.negative_similarity is not None
    ]
    frames = len({s.offset_seconds for s in samples})
    return replace(
        review,
        decision=decision,
        source=source,
        filtered=rule.mode == "filter" and decision == "likely_false" and frames >= 3,
        frames=frames,
        samples=samples,
        positive_similarity=sum(yes for yes, _ in compared) / len(compared)
        if compared
        else None,
        negative_similarity=sum(no for _, no in compared) / len(compared)
        if compared
        else None,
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
    def __init__(
        self,
        seconds: float | dict[str, float] = 0,
        *,
        min_frames: int | Callable[[str], int] = 1,
    ):
        self.seconds = seconds
        self.min_frames = min_frames
        self._last_accepted: dict[tuple[str, str], datetime] = {}

    def _min_frames(self, event: DetectionEvent) -> int:
        """An event's classes share their minimum, when it is set per class."""
        if isinstance(self.min_frames, int):
            return self.min_frames
        return min(
            (
                self.min_frames(name)
                for observation in event.observations
                for name in observation.confidence
            ),
            default=1,
        )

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
        return sum(
            any(
                self._outside(event.source, name, observation.date)
                for name in observation.confidence
            )
            for observation in event.observations
        ) >= self._min_frames(event)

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
