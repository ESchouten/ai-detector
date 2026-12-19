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
    ):
        self.detector = detector
        self.events = EventAssembler(policy, compress_image=compress_image)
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

    def process(self, batch: SourceBatch) -> list[DetectionEvent]:
        if self.detector is None:
            snapshots = [
                DetectionEvent(
                    source, (Observation(frames[-1].date, frames[-1].image, {}),)
                )
                for source, frames in batch.frames.items()
            ]
            for event in snapshots:
                self.publish_observation(event.source, event.observations[-1])
                self.report_status(StatusEvent("processed", event.source))
            return snapshots
        completed: list[DetectionEvent] = []
        if batch.frames:
            for source, observations in self.detector.detect(batch.frames).items():
                self.publish_observation(source, observations[-1])
                self.report_status(StatusEvent("inference", source))
                if self.assemble_events:
                    completed.extend(
                        self.events.observe(
                            source, self._event_observations(observations)
                        )
                    )
        if not self.assemble_events:
            return completed
        if batch.advance_to is not None:
            completed.extend(self.events.advance(batch.advance_to))
        for source in batch.finished_sources:
            completed.extend(self.events.finish(source))
        return completed

    def finish(self) -> list[DetectionEvent]:
        return self.events.finish()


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
