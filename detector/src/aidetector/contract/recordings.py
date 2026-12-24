"""An event: metadata.json in detections/<category>/<stage>/<time>/, beside its pictures."""

from typing import Annotated, Literal

from pydantic import AwareDatetime, ConfigDict, Field

from aidetector.configuration.common import Id
from aidetector.contract.shape import Shape, SightingId
from aidetector.domain.models import DinoReview

LocalTime = Annotated[str, Field(json_schema_extra={"format": "date-time-local"})]
"""By the clock of the computer that recorded it, as 2026-12-23T14:05:00."""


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
    kind: Id = "cow"
    """The kind of individual it is, by its ID in the settings. A recording of
    when there was only one leaves it out."""
    label: str
    """The class it was tracked as."""
    sighting: SightingId
    """The one under individuals/<kind>/sightings/ that holds this track's
    pictures."""
    name: str | None
    """Set when the best candidate cleared the installation's naming threshold."""
    candidates: list[CandidateMetadata]


class ManualReview(Shape):
    """A person's verdict on the event, which the server adds to its
    metadata.json."""

    validated: bool
    source: Literal["web", "telegram"]
    reviewed_at: AwareDatetime


class Handling(Shape):
    """What a person does about the event, which the server adds to its
    metadata.json."""

    state: Literal["going", "later", "done"]
    """Somebody goes to look, wants to be called again, or did what it asked
    for."""
    by: str | None
    """The device that said so, by its ID; None when it is not known."""
    at: AwareDatetime
    again: AwareDatetime | None = None
    """When phones ring again for `later`."""
    about: SightingId | None = None
    """Which one of its individuals it was about, when a person said that."""
    note: str | None = None
    """What there is to know of what was done, such as the name of a bull."""


class EventMetadata(Shape):
    """An event as the detector tells it: metadata.json of its recording, and
    what a webhook is sent."""

    timestamp: LocalTime
    event_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    detector: Id | None = None
    """None in a recording of version 1.0 and before."""
    kind: Id | None = None
    """The kind of individual its detector is about; None when it is about
    nothing in particular, and in a recording of version 1.0 and before."""
    camera: Id | None = None
    """None in a recording of before version 1.0."""
    validated: bool | None
    confidence: float = Field(ge=0, le=1)
    confidences: dict[str, float]
    detections: int = Field(ge=1)
    start: LocalTime
    end: LocalTime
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
    handling: Handling | None = Field(default=None, exclude=True)
