"""The individuals folder, which has one like this for each kind: what a name
means, and what an individual looks like, belongs to its kind.

```text
individuals/<kind>/
├── names.json                 written by people: sighting ID -> name, which were a Yes, and which to remove
├── numbers.json               written by the web application: who got another number, and which sightings are hers
├── provided.json              written by the detector: sighting ID -> the name its track had, and who gave it
├── places.json                written by the detector: per camera and place, how many left it and got a name
├── seen.json                  written by the detector: who is on each camera now, and where each was last seen
├── exits.json                 written by the detector: per camera and place, what is counted to find its exit
├── maps.json                  written by the detector: the floors that cameras share, and how each looks at them
├── map-<name>.webp            and each of those floors from above, while nobody is on it
└── sightings/<sighting ID>/
    ├── sighting.json          written once by the detector
    ├── crop-1.jpg, ...        the track's best pictures, whole
    └── reads.json, read-*.jpg what the readers read on the track's pictures
```

What the detector keeps there for itself is in `adapters/individuals/records.py`.
"""

from typing import Literal

from pydantic import ConfigDict, Field

from aidetector.configuration.common import Id
from aidetector.contract.shape import Name, Shape, SightingId


class SightingFile(Shape):
    """sighting.json: one tracked object's best pictures, saved once it has
    been seen a while."""

    # A sighting stays on disk for as long as it has a name, so one written by
    # an earlier version may say more than is read now.
    model_config = ConfigDict(extra="ignore")

    version: Literal[1] = 1
    id: SightingId
    camera: Id
    label: str
    """The class it was tracked as, such as `cow`."""
    track: int
    """The tracker's number for it."""
    seen: str
    """When it was first seen, or when it left the place where a provider
    named it, in the local time of the computer it was seen on."""
    crops: int = Field(ge=1)
    """How many pictures it has: crop-1.jpg and onwards."""
    outlines: list[list[tuple[int, int]]] = []
    """Each picture's outline as [x, y] points in its pixels, empty without a
    segmentation model; the model sees the pictures grey outside them."""
    monochrome: bool | None = None
    """Whether every picture is without colour, as in infrared light; None in
    a record of before that was kept."""


class ReadCrop(Shape):
    read: str
    confidence: float
    """How sure the reader was."""


class ReadRecord(Shape):
    """What one reader read on a track's pictures."""

    name: str | None = None
    """The name the reader was sure of on enough pictures, which names the
    track: read from read-<reader>-found.jpg."""
    box: tuple[int, int, int, int] | None = None
    """The part (x1, y1, x2, y2) of read-<reader>-picture.jpg which that is."""
    crops: list[ReadCrop] = []
    """What read-<reader>-1.jpg and onwards read as: the tallest finds, to
    train a reader with."""


class ReadsFile(Shape):
    """reads.json: what each reader read on a track's pictures, by the
    reader's name; replaced as more is seen."""

    version: Literal[1] = 1
    readers: dict[str, ReadRecord] = {}


class NamesFile(Shape):
    """names.json: the names people gave to sightings, which only the web
    application writes; a name is shared by all its sightings."""

    version: Literal[1] = 1
    names: dict[SightingId, Name] = {}
    confirmed: list[SightingId] = []
    """Those named by answering Yes to the detector's own guess, which its
    threshold is never set with."""
    unnamed: list[SightingId] = []
    """Those a person took a provider's name off."""
    discarded: list[SightingId] = []
    """Those without a name that a person threw away; the detector removes them."""


class Given(Shape):
    """The name a track was given."""

    name: Name
    by: str
    """Who gave it: a `person`, or an outside system by its name, such as
    `agrigate`, or a reader by its name, such as `ear-tag`."""
    confirmed: bool = False
    """Whether a person only said Yes to the detector's own guess."""


class ProvidedFile(Shape):
    """provided.json: the names tracks had when the detector kept their
    pictures, oldest first; a name a person gave the same sighting comes
    before it."""

    version: Literal[1] = 1
    names: dict[SightingId, Given] = {}


class Renumbered(Shape):
    """What a sighting is called since its individual got another number."""

    was: Name
    """The name that names.json or provided.json has for it. With another one
    there, given since, this says nothing."""
    now: Name


class NumbersFile(Shape):
    """numbers.json: what the individuals that an outside system knows were
    called, which only the web application writes. A number goes from one
    animal to another, such as with the collar of one that left; a life number
    does not. The names in the other files stay as they were given."""

    version: Literal[1] = 1
    checked: str | None = None
    """When that was last looked at, in the local time of the computer."""
    known: dict[str, list[Name]] = {}
    """By the long number each carries for life: its names, the last one its
    name now."""
    renumbered: dict[SightingId, Renumbered] = {}


class Tally(Shape):
    """How many individuals an identity provider says a place let out while a
    detector watched it on a camera, as far back as the provider remembers,
    and for how many of them a track got the name."""

    left: int
    named: int


class PlacesFile(Shape):
    """places.json: per camera and place, how its naming goes now."""

    version: Literal[1] = 1
    places: dict[Id, dict[str, Tally]] = {}


class LetOut(Shape):
    """What a detector counted from one time a place had let an individual
    out until the next, by cell of the picture, row after row."""

    hits: list[int] = []
    """The cells an individual was first seen in or beside as the place let
    this one out."""
    inside: dict[int, int] = {}
    """How many were first seen in or beside each cell in the times the place
    let one out."""
    outside: dict[int, int] = {}
    """And how many in the rest of the time."""
    seconds_inside: float = 0.0
    seconds_outside: float = 0.0


class Finding(Shape):
    """What a detector has counted to find where a place lets its individuals
    out on a camera, and the point it found."""

    columns: int = 0
    rows: int = 0
    exit: tuple[float, float] | None = None
    """The point, as fractions of the picture's width and height."""
    seen: tuple[float, float] | None = None
    """Where it was found when the place last let one out."""
    times: int = 0
    """How many times in a row it has been found about there: it counts only
    when found often enough."""
    let_outs: list[LetOut] = []
    """The last times the place let one out, oldest first, until it is found."""


class ExitsFile(Shape):
    """exits.json: per camera and place, how far finding its exit is.
    The web application takes one out to have it found again."""

    version: Literal[1] = 1
    exits: dict[Id, dict[str, Finding]] = {}


class CameraView(Shape):
    """How a camera hangs above the floor and looks at it, as `views.py` finds
    it, in metres and radians. A map lies in metres from its top left; a
    picture is measured from its middle in halves of its width."""

    focal: float
    """In halves of the picture's width."""
    bend: float
    """How much the lens bends lines."""
    tilt: float
    """How far it looks down."""
    roll: float
    """How far it hangs askew."""
    height: float
    x: float
    y: float
    turn: float
    """Which way it looks from there, clockwise from the right."""


class FloorMap(Shape):
    """A floor that some cameras see, from above."""

    cameras: dict[Id, CameraView]
    width: float
    height: float
    size: float
    """How large an individual on it is, in metres."""
    level: float
    """How far the middles of individuals are above it, in metres."""
    places: int
    """From how many places that two cameras showed someone at it was made."""


class MapsFile(Shape):
    """maps.json: the floors that cameras share, by the name in that of its
    picture."""

    version: Literal[1] = 1
    maps: dict[Id, FloorMap] = {}


class CameraSeen(Shape):
    """Who is on one camera now: those with a name, and how many have none."""

    updated: str
    names: list[str] = []
    unnamed: int = 0


class LastSeen(Shape):
    """Where and when someone was last seen under a name."""

    camera: Id
    seen: str


class SuspectSighting(Shape):
    """A provider-named sighting that strongly resembles another individual."""

    id: SightingId
    given: str
    suggested: str


class GraySeen(Shape):
    """The naming threshold in infrared light, once there was a track in it."""

    threshold: float | None = None


class SeenFile(Shape):
    """seen.json: who is on each camera now, where each was last seen, and
    which names to look at."""

    version: Literal[1] = 1
    threshold: float | None = None
    """From which likeness on a track is named by itself; None while names
    can only be suggested."""
    gray: GraySeen | None = None
    cameras: dict[Id, CameraSeen] = {}
    last: dict[str, LastSeen] = {}
    suspects: list[SuspectSighting] = []
    """First those nobody is compared with until a person looked at them."""
