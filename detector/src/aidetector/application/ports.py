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
"""Per camera, by its ID, the frames it gave."""
Originals = Mapping[str, Pixels]
"""Per camera, its newest frame's picture as the camera gave it, before it was
shrunk; only for the cameras asked to keep it."""

PublishObservation = Callable[[str, Observation, Pixels | None], None]
"""Told of a camera's newest observation, with its picture as the camera gave
it when that was kept."""


def ignore_observation(
    camera: str, observation: Observation, original: Pixels | None
) -> None:
    pass


StatusKind = Literal[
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


StatusReason = Literal[
    # What is being prepared.
    "checking_hardware",
    "loading_hardware",
    "downloading_model",
    "converting_model",
    "building_engine",
    "opening_model",
    # Why it could not be: the server has no such model or does not give it, it
    # is not the server it says it is, it does not answer, there is no such file.
    "model_refused",
    "model_untrusted",
    "model_unreachable",
    "model_missing",
    # What detection goes on without: DirectML, a downloaded provider, or any
    # acceleration at all.
    "no_directml",
    "no_downloaded_acceleration",
    "no_acceleration",
    # Why a camera is offline.
    "unreachable",
    "disconnected",
]


@dataclass(frozen=True)
class StatusEvent:
    """How far something is or how it goes, apart from the rules for events.
    What people read of it is up to whoever shows it, in their language."""

    kind: StatusKind
    camera: str | None = None
    reason: StatusReason | None = None
    detector: str | None = None
    destination: str | None = None
    detail: str | None = None
    """What has a name in every language: what runs a model, an HTTP status, or
    how large a camera's picture is."""


ReportStatus = Callable[[StatusEvent], None]


def ignore_status(event: StatusEvent) -> None:
    """Ordinary CLI callers need no machine-readable status channel."""


@dataclass(frozen=True)
class SourceBatch:
    """Frames, an optional event clock, and cameras whose files reached EOF.

    Live inputs advance to their newest frame time, or wall time when idle.
    Finite inputs omit advance_to and progress only through media timestamps.
    The pipeline processes frames before advancing the clock and finishing cameras.
    """

    frames: Frames
    advance_to: datetime | None = None
    finished: tuple[str, ...] = ()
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
    """Yield nonempty, time-ordered frame tuples for each camera in a batch.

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
    """Return nonempty, time-ordered observations for each camera.

    Keep cameras separate and preserve borrowed input images.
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

    def identify(self, event: DetectionEvent) -> tuple[Individual, ...]: ...


class TrackIdentities(Protocol):
    """Who a tracked object is while it is being watched, for live pictures.

    Answers quickly and never raises; None while the track is not known yet.
    """

    def identity(self, camera: str, track_id: int) -> Individual | None: ...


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
