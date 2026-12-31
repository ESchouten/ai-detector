from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from aidetector.domain.models import (
    DetectionEvent,
    DinoReview,
    DinoRule,
    DinoSample,
    EventResult,
    Observation,
    Place,
    ValidationResult,
    ValidationStatus,
    whose,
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
    # Seconds between the pictures of an event; 0 for every picture.
    interval: float = 0


type PolicyOf = Callable[[str], EventPolicy]
"""The policy of a class. Classes with different ones make events of their own."""


def default_policy(label: str) -> EventPolicy:
    return EventPolicy()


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
        policy: PolicyOf = lambda label: EventPolicy(min_frames=1),
    ):
        self.seconds = seconds
        self.policy = policy
        self._last_accepted: dict[tuple[str, str], datetime] = {}

    def _outside(self, camera: str, name: str, date: datetime) -> bool:
        previous = self._last_accepted.get((camera, name))
        duration = (
            self.seconds.get(name, 0)
            if isinstance(self.seconds, dict)
            else self.seconds
        )
        if previous is None:
            return True
        # An event before the one accepted last: the clock was set back since.
        return not 0 <= (date - previous).total_seconds() < duration

    def allows(self, event: DetectionEvent) -> bool:
        labels = {
            name
            for observation in event.observations
            for name in observation.confidence
        }
        if not labels:
            return True
        return sum(
            any(
                self._outside(event.camera, name, observation.date)
                for name in observation.confidence
            )
            for observation in event.observations
        ) >= min(self.policy(name).min_frames for name in labels)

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
                if self._outside(event.camera, name, observation.date) and (
                    candidate is None or score > candidate.confidence[name]
                ):
                    best[name] = observation
        # Decide against the old cooldowns before updating any class in this event.
        for name, observation in best.items():
            self._last_accepted[event.camera, name] = observation.date


type News = tuple[str, str, int]
"""An individual's kind and name, and which of the steps it is in."""


class Told:
    """What a destination was told of the individuals that have a name, so that
    it hears of each step of each one once in so many seconds. `steps` are the
    classes that say the same, such as a water bag and the legs of a calf.

    What was not surely told before is news: a sign of somebody without a name,
    of nobody or of one of several, and a class in no step.
    """

    def __init__(
        self, seconds: float, steps: Sequence[Collection[str]], policy: PolicyOf
    ):
        self.seconds = seconds
        self.policy = policy
        self._steps = {name: step for step, names in enumerate(steps) for name in names}
        self._last: dict[News, datetime] = {}

    def knows(self, result: EventResult) -> bool:
        """Whether an event only repeats what was told: its news is in fewer
        pictures than an event needs."""

        def repeats(date: datetime, sign: set[News]) -> bool:
            return bool(sign) and all(self._lately(news, date) for news in sign)

        labels = {
            name for seen in result.event.observations for name in seen.confidence
        }
        if not labels:
            return False
        return sum(
            not signs or not all(repeats(date, sign) for sign in signs)
            for date, signs in self._pictures(result)
        ) < min(self.policy(name).min_frames for name in labels)

    def tell(self, result: EventResult) -> None:
        """Take note of an event that was delivered: of what at least half of its
        pictures showed of one individual."""
        pictures = self._pictures(result)
        shown = Counter(
            news
            for _, signs in pictures
            for news in {news for sign in signs if len(sign) == 1 for news in sign}
        )
        end = result.event.end
        for news, times in shown.items():
            if 2 * times >= len(pictures) and not self._lately(news, end):
                self._last[news] = end

    def _lately(self, news: News, date: datetime) -> bool:
        last = self._last.get(news)
        return last is not None and 0 <= (date - last).total_seconds() < self.seconds

    def _pictures(self, result: EventResult) -> list[tuple[datetime, list[set[News]]]]:
        """When each scored picture was taken, and what each box in it says of
        whom."""
        # One that the tracker gave another number is still the same.
        seen: dict[tuple[str, str | None, int], list[tuple[datetime, Place]]] = {}
        for one in result.individuals:
            who = one.kind, one.name, 0 if one.name else one.track_id
            seen.setdefault(who, []).extend(one.places)
        image = result.event.best.image

        def signs(picture: Observation) -> list[set[News]]:
            if image is None:
                return []
            # Where each was at the nearest moment that it was seen: a tracker
            # loses one that lies down now and then.
            places = {
                who: min(where, key=lambda place: abs(place[0] - picture.date))[1]
                for who, where in seen.items()
                if where
            }
            return [
                {
                    (kind, name, self._steps[box.label])
                    for kind, name, _ in whose(box.within(image), places)
                    if name is not None and box.label in self._steps
                }
                for box in picture.boxes
            ]

        return [
            (picture.date, signs(picture))
            for picture in result.event.observations
            if picture.confidence
        ]
