import hashlib
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from aidetector.domain.models import (
    DetectionEvent,
    EventResult,
    Frame,
    Individual,
    Observation,
    Pixels,
    ValidationResult,
)

Frames = Mapping[str, tuple[Frame, ...]]
Originals = Mapping[str, Pixels]
"""Per source, its newest frame's picture as the camera gave it, before it
was shrunk; only for the sources asked to keep it."""

PublishObservation = Callable[[str, Observation, Pixels | None], None]
"""Told of a source's newest observation, with its picture as the camera gave
it when the source kept that."""


def ignore_observation(
    source: str, observation: Observation, original: Pixels | None
) -> None:
    pass


@dataclass(frozen=True)
class StatusEvent:
    """An operational observation reported by an I/O boundary, apart from event rules."""

    kind: Literal[
        "preparing",
        "preparation_failed",
        "ready",
        "models_ready",
        "frame",
        "inference",
        "processed",
        "offline",
        "notice",
        "backend",
        "validation",
        "validation_failed",
        "delivery",
        "delivery_failed",
        "waiting_delivery",
        "processing_resumed",
    ]
    source: str | None = None
    message: str | None = None
    rule_id: str | None = None
    destination_id: str | None = None


ReportStatus = Callable[[StatusEvent], None]


def ignore_status(event: StatusEvent) -> None:
    """Ordinary CLI callers need no machine-readable status channel."""


def source_key(source: str) -> str:
    """Name a source in status records and live pictures, never by its address."""
    return hashlib.sha256(source.encode()).hexdigest()


def camera_id(source: str) -> str:
    """The short source key that names a camera in logs and archives."""
    return source_key(source)[:12]


@dataclass(frozen=True)
class SourceBatch:
    """Frames, an optional event clock, and sources that reached EOF.

    Live inputs advance to their newest frame time, or wall time when idle.
    Finite inputs omit advance_to and progress only through media timestamps.
    The pipeline processes frames before advancing the clock and finishing sources.
    """

    frames: Frames
    advance_to: datetime | None = None
    finished_sources: tuple[str, ...] = ()
    originals: Originals = field(default_factory=dict)


class SourceError(RuntimeError):
    pass


class ValidationUnavailable(RuntimeError):
    pass


class DeliveryError(RuntimeError):
    pass


class IdentificationUnavailable(RuntimeError):
    pass


class FrameSource(Protocol):
    """Yield nonempty, time-ordered frame tuples for each source in a batch.

    Images are borrowed read-only uint8 H×W×3 BGR arrays and remain valid after
    iteration advances.
    Empty batches can signal idle time or EOF. The caller closes the generator
    to release acquisition resources. Report expected input failures as SourceError.
    """

    def batches(self) -> Generator[SourceBatch, None, None]: ...

    def close(self) -> None:
        """Request stop and wake adapter-managed waits; repeated calls are safe.

        Native I/O may finish under its own timeout before iteration can stop.
        """
        ...


class ObjectDetector(Protocol):
    """Return nonempty, time-ordered observations for each input source.

    Keep source identities separate and preserve borrowed input images.
    Returned images and confidence mappings are read-only to their consumers.
    """

    def detect(self, frames: Frames) -> dict[str, tuple[Observation, ...]]: ...


class EventValidator(Protocol):
    """Verify an event without changing it.

    Raise ValidationUnavailable for expected verification failures. Unexpected
    exceptions propagate to supervision rather than becoming an ordinary rejection.
    """

    def validate(self, event: DetectionEvent) -> ValidationResult: ...


class EventIdentifier(Protocol):
    """Recognise an event's tracked individuals and keep their pictures as sightings.

    Called for every verified or unverified event, never for a rejected one.
    Raise IdentificationUnavailable for expected failures; the event is still
    delivered, with the error recorded instead of names. So is it on any other
    failure, which is also logged with its traceback: recognising individuals
    never stops a detector.
    """

    def identify(
        self, event: DetectionEvent, event_id: str
    ) -> tuple[Individual, ...]: ...


class TrackIdentities(Protocol):
    """Who a tracked object is while it is being watched, for live pictures.

    Answers quickly and never raises; None while the track is not known yet.
    """

    def identity(self, source: str, track_id: int) -> Individual | None: ...


class EventExporter(Protocol):
    """Deliver a result without changing the event or its borrowed data.

    Raise DeliveryError for expected delivery failures. The application attempts
    independent destinations before propagating an unexpected exception.
    """

    def export(self, result: EventResult) -> None: ...


class HealthMonitor(Protocol):
    """The runtime owns execution and joining; unexpected failures leave run().

    Repeated stop calls wake interval waits without joining or interrupting a
    request already in progress. That request retains its configured timeout.
    """

    def run(self) -> None: ...

    def stop(self) -> None: ...
