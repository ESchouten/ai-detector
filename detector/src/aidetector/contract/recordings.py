"""metadata.json in detections/<category>/<stage>/<time>/, beside the pictures of one event."""

from typing import Literal

from pydantic import AwareDatetime, ConfigDict, Field

from aidetector.configuration.common import Id
from aidetector.contract.shape import Shape, SightingId
from aidetector.domain.models import DinoReview


class CropMetadata(Shape):
    """The part of the picture with the event in it, in pixels."""

    model_config = ConfigDict(extra="ignore")

    x1: int
    y1: int
    x2: int
    y2: int


class CandidateMetadata(Shape):
    name: str
    score: float


class IndividualMetadata(Shape):
    """A tracked object of the event and the named individuals it resembles most."""

    track: int
    label: str
    sighting: SightingId
    """The one under individuals/sightings/ that holds this track's pictures."""
    name: str | None
    """Set when the best candidate cleared the installation's naming threshold."""
    candidates: list[CandidateMetadata]


class ManualReview(Shape):
    """A person's verdict on the event, which the web application adds to its
    metadata.json."""

    validated: bool
    source: Literal["web", "telegram"]
    reviewed_at: AwareDatetime


class EventMetadata(Shape):
    """metadata.json: an event as the detector recorded it, once."""

    timestamp: str
    event_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    camera: Id | None = None
    """None in a recording of before version 1.0."""
    validated: bool | None
    confidence: float = Field(ge=0, le=1)
    confidences: dict[str, float]
    detections: int = Field(ge=1)
    start: str
    end: str
    duration: float = Field(ge=0)
    crop: CropMetadata | None = None
    validation_error: str | None = None
    dino: DinoReview | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    individuals: list[IndividualMetadata] | None = None
    """None when individuals are not recognised for this event."""
    individuals_error: str | None = None
    review: ManualReview | None = Field(default=None, exclude=True)
    """Leaves `validated` as the validator's own result."""
