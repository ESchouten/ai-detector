"""What a detector and the application that started it, with `--managed`, tell
each other while it runs.

Each message is a line of JSON: the detector's on its output, which then
carries nothing else, and the application's on the detector's input. `type`
says which one it is, by its name in the contract. The end of the input asks
the detector to stop, as `stop` does.
"""

from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, TypeAdapter

from aidetector.application.ports import StatusKind, StatusReason
from aidetector.configuration.common import Id
from aidetector.configuration.services import Provider
from aidetector.contract.recordings import EventMetadata
from aidetector.contract.shape import Name, Shape, SightingId


class StatusRecord(Shape):
    """From the detector: how far it is, and what goes well or wrong. What
    people read of it is up to the application."""

    type: Literal["status"] = "status"
    event: StatusKind
    at: AwareDatetime
    camera: Id | None = None
    reason: StatusReason | None = None
    detail: str | None = None
    """What has a name in every language: what runs a model, an HTTP status, or
    how large a camera's picture is."""
    detector: Id | None = None
    destination: str | None = Field(
        default=None, pattern=r"^(?:alarm|app|(?:disk|telegram|webhook)-[1-9]\d*)$"
    )


class LiveCameras(Shape):
    """From the detector: the cameras it reads itself from now on, and so can
    give pictures of. Some cameras allow no second connection."""

    type: Literal["cameras"] = "cameras"
    cameras: list[Id]


class LivePicture(Shape):
    """From the detector: the newest picture of a camera someone watches."""

    type: Literal["picture"] = "picture"
    camera: Id
    jpeg: str
    """The JPEG file in Base64."""


class LiveCandidate(Shape):
    name: str
    score: float


class LiveIdentity(Shape):
    """Who a tracked box is, once its pictures were saved as a sighting."""

    kind: Id
    """The kind of individual it is, by its ID in the settings."""
    sighting: SightingId
    name: str | None
    """Set when it is recognised, or was given a name: by a person, an
    identity provider or a reader of the name it carries."""
    candidates: list[LiveCandidate]
    """The named individuals it resembles most, best first."""


class LiveBox(Shape):
    """Something the detector found, in pixels of the picture."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str | None
    confidence: float | None
    track_id: int | None
    outline: list[tuple[int, int]]
    """Points around it, when the model segments and it is followed."""
    identity: LiveIdentity | None


class LiveImage(Shape):
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class LiveFrame(Shape):
    """From the detector: what one of its detectors found in the newest
    picture of a camera someone watches."""

    type: Literal["frame"] = "frame"
    camera: Id
    detector: Id
    valid_for: float
    """For how many seconds this says what is there, when nothing newer comes."""
    image: LiveImage
    boxes: list[LiveBox]


class Alert(Shape):
    """From the detector: an event for the phones that have the app."""

    type: Literal["alert"] = "alert"
    event: EventMetadata
    jpeg: str
    """What was found in its best picture, as a JPEG file in Base64."""


class AlertClip(Shape):
    """From the detector: the clip of such an event, once it is made."""

    type: Literal["alert_clip"] = "alert_clip"
    event_id: str
    mp4: str
    """An MP4 file in Base64."""


class Stop(Shape):
    """To the detector: finish what was seen, deliver it, and stop."""

    type: Literal["stop"] = "stop"


class Watch(Shape):
    """To the detector: what someone looks at from now on, and nothing else."""

    type: Literal["watch"] = "watch"
    pictures: list[Id]
    """The cameras whose pictures are shown."""
    frames: list[Id]
    """The cameras of which is shown what was found."""


Happening = Literal["identified", "visit_started", "visit_ended", "refused"]


class PlaceEvent(Shape):
    """What happened at a place where another system knows who is there, such
    as a milking robot. Whom it refused leaves it at once."""

    at: AwareDatetime
    place: str
    """Its name, as the `exits` of a camera have it."""
    what: Happening
    individual: Name | None
    """The name the system has for it; None when it did not say."""


class Happened(Shape):
    """To the detector: what happened at the places of an outside system,
    oldest first, also what did before the detector started."""

    type: Literal["happened"] = "happened"
    provider: Provider
    kind: Id
    """The kind of individual the names are for."""
    events: list[PlaceEvent]


class KnownIndividual(Shape):
    name: Name
    numbers: list[str]
    """Numbers it carries on itself, as they are read."""
    long_numbers: list[str]
    """Numbers it carries of which only the end is large enough to read."""
    facts: dict[str, str] = {}
    """What messages can tell of it, by the ID that the `facts` of a detector
    have, in the language of the application."""


class Known(Shape):
    """To the detector: every individual of a kind that an outside system
    knows, instead of those it knew before. From then on a name that a reader
    reads counts only when one of them carries it."""

    type: Literal["known"] = "known"
    provider: Provider
    kind: Id
    individuals: list[KnownIndividual]


class Words(Shape):
    """To the detector: how its messages to people say something, in the
    language of the application."""

    type: Literal["words"] = "words"
    question: str = "Is this detection correct?"
    individuals: dict[Id, str] = {}
    """What an individual of a kind is called in full, with its name or number
    in the place of `{name}`."""
    nobody: dict[Id, str] = {}
    """What an alert of a detector adds when nobody in it is known: whom it can
    be about."""


Command = Stop | Watch | Happened | Known | Words
COMMANDS: TypeAdapter[Command] = TypeAdapter(
    Annotated[Command, Field(discriminator="type")]
)
