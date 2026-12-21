from collections.abc import Callable
from dataclasses import dataclass, replace

from aidetector.application.ports import (
    EventValidator,
    ObjectDetector,
    PublishObservation,
    ReportStatus,
    SourceBatch,
    StatusEvent,
    ValidationUnavailable,
    ignore_observation,
    ignore_status,
)
from aidetector.domain.events import EventAssembler
from aidetector.domain.models import (
    CompressImage,
    DetectionEvent,
    Observation,
    ValidationResult,
    ValidationStatus,
)
from aidetector.domain.policy import EventPolicy

_DEFAULT_POLICY = EventPolicy()


class DetectionPipeline:
    """Turn source batches into completed events; one detector worker owns access."""

    def __init__(
        self,
        detector: ObjectDetector | None = None,
        policy: EventPolicy = _DEFAULT_POLICY,
        report_status: ReportStatus = ignore_status,
        publish_observation: PublishObservation = ignore_observation,
        assemble_events: bool = True,
        compress_image: CompressImage | None = None,
        followed: frozenset[str] = frozenset(),
        class_policy: Callable[[str], EventPolicy] | None = None,
    ):
        """With `class_policy`, the classes it gives different policies make
        events of their own, each by its own policy."""
        self.detector = detector
        self.policy = policy
        self.class_policy = class_policy
        self.compress_image = compress_image
        self._assemblers: dict[EventPolicy, EventAssembler] = {}
        self.report_status = report_status
        self.publish_observation = publish_observation
        self.assemble_events = assemble_events
        self.followed = followed

    def _event_observations(
        self, observations: tuple[Observation, ...]
    ) -> tuple[Observation, ...]:
        """Publish all tracks live, but keep them out of event scores and crops."""
        followed = self.followed
        if not followed:
            return observations
        return tuple(
            replace(
                obs,
                confidence={
                    k: v for k, v in obs.confidence.items() if k not in followed
                },
                boxes=tuple(box for box in obs.boxes if box.label not in followed),
            )
            for obs in observations
        )

    def _assembler(self, policy: EventPolicy) -> EventAssembler:
        if policy not in self._assemblers:
            self._assemblers[policy] = EventAssembler(
                policy, compress_image=self.compress_image
            )
        return self._assemblers[policy]

    def _observe(
        self, source: str, observations: tuple[Observation, ...]
    ) -> list[DetectionEvent]:
        class_policy = self.class_policy
        if class_policy is None:
            return self._assembler(self.policy).observe(source, observations)
        policies = dict.fromkeys(
            [
                *self._assemblers,
                *(
                    class_policy(name)
                    for observation in observations
                    for name in observation.confidence
                ),
            ]
        )
        completed: list[DetectionEvent] = []
        for policy in policies:
            # Frames without its classes are its context and trailing frames.
            completed.extend(
                self._assembler(policy).observe(
                    source,
                    tuple(
                        replace(
                            obs,
                            confidence={
                                name: score
                                for name, score in obs.confidence.items()
                                if class_policy(name) == policy
                            },
                            boxes=tuple(
                                box
                                for box in obs.boxes
                                if box.label is None
                                or box.label not in obs.confidence
                                or class_policy(box.label) == policy
                            ),
                        )
                        for obs in observations
                    ),
                )
            )
        return completed

    def process(self, batch: SourceBatch) -> list[DetectionEvent]:
        if self.detector is None:
            snapshots = [
                DetectionEvent(
                    source, (Observation(frames[-1].date, frames[-1].image, {}),)
                )
                for source, frames in batch.frames.items()
            ]
            for event in snapshots:
                self.publish_observation(
                    event.source,
                    event.observations[-1],
                    batch.originals.get(event.source),
                )
                self.report_status(StatusEvent("processed", event.source))
            return snapshots
        completed: list[DetectionEvent] = []
        if batch.frames:
            for source, observations in self.detector.detect(batch.frames).items():
                self.publish_observation(
                    source, observations[-1], batch.originals.get(source)
                )
                self.report_status(StatusEvent("inference", source))
                if self.assemble_events:
                    completed.extend(
                        self._observe(source, self._event_observations(observations))
                    )
        if not self.assemble_events:
            return completed
        for assembler in self._assemblers.values():
            if batch.advance_to is not None:
                completed.extend(assembler.advance(batch.advance_to))
            for source in batch.finished_sources:
                completed.extend(assembler.finish(source))
        return completed

    def finish(self) -> list[DetectionEvent]:
        return [
            event
            for assembler in self._assemblers.values()
            for event in assembler.finish()
        ]


@dataclass(frozen=True, kw_only=True)
class VerificationPipeline:
    """Check completed events locally before any optional external verification."""

    dino: EventValidator | None = None
    vlm: EventValidator | None = None

    @property
    def enabled(self) -> bool:
        return self.dino is not None or self.vlm is not None

    def validate(self, event: DetectionEvent) -> ValidationResult:
        result = ValidationResult(ValidationStatus.UNVALIDATED)
        try:
            if self.dino is not None:
                result = self.dino.validate(event)
            if result.status is ValidationStatus.UNVALIDATED and self.vlm is not None:
                return replace(self.vlm.validate(event), dino=result.dino)
        except ValidationUnavailable as error:
            return ValidationResult(
                ValidationStatus.FAILED, str(error), dino=result.dino
            )
        return result
