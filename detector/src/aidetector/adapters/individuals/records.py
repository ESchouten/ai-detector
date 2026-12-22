"""The individuals folder shared with the web application.

```text
individuals/
├── names.json                 written by people: sighting ID -> name, which were a Yes, and which to remove
├── provided.json              written by the detector: sighting ID -> the name its track had, and who gave it
├── places.json                written by the detector: per camera and place, how many left it and got a name
├── seen.json                  written by the detector: who is on each camera now, and where each was last seen
├── exits.json                 written by the detector: per camera and place, what is counted to find its exit
├── floors.json                written by the detector: per two cameras, how the floor both see lies in their pictures
├── maps.json                  written by the detector: the floors that cameras share, and how each looks at them
├── map-<name>.webp            and each of those floors from above, while nobody is on it
├── thresholds.json            written by the detector: the naming thresholds it last set for a large gallery
├── agrigate.jsonl             written by the detector: what the farm service said and when, for diagnostics
└── sightings/<sighting ID>/
    ├── sighting.json          written once by the detector
    ├── crop-1.jpg, ...        the track's best pictures, whole
    ├── vectors-<model>.npy    their embeddings, per model file
    ├── gray-<model>.npy       their embeddings in grey, to compare with infrared pictures
    ├── likeness-<model>.npy   as the model sees them that says which pictures differ
    └── reads.json, read-*.jpg what the readers read on the track's pictures
```
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

SightingId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class SightingRecord(BaseModel):
    """One tracked object's best pictures, saved once it has been seen a while."""

    # A sighting stays on disk for as long as it has a name, so one written by
    # an earlier version may say more than is read now.
    model_config = ConfigDict(extra="ignore")

    version: Literal[1] = 1
    id: SightingId
    # The camera's 12-character ID, as in the logs and archive; never its address.
    camera: str = Field(pattern=r"^[a-f0-9]{12}$")
    label: str
    track: int
    # Source time the track was first seen, or when it left the place where a
    # provider named it, in this computer's local time.
    seen: str
    crops: int = Field(ge=1)
    # Each picture's outline as [x, y] points in its pixels, empty without a
    # segmentation model; the model sees the pictures grey outside them.
    outlines: list[list[tuple[int, int]]] = []
    # Whether every picture is without colour, as in infrared light; None in a
    # record of before that was kept.
    monochrome: bool | None = None


class ReadCrop(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # What the find read as, and how sure the reader was.
    read: str
    confidence: float


class ReadRecord(BaseModel):
    """What one reader read on a track's pictures."""

    model_config = ConfigDict(extra="forbid")

    # The name the reader was sure of on enough pictures, which names the
    # track: read from read-<reader>-found.jpg, which is the part `box` (x1,
    # y1, x2, y2) of read-<reader>-picture.jpg.
    name: str | None = None
    box: tuple[int, int, int, int] | None = None
    # read-<reader>-1.jpg and onwards: the tallest finds, to train a reader
    # with.
    crops: list[ReadCrop] = []


class ReadsRecord(BaseModel):
    """What each reader read on a track's pictures, by the reader's name;
    replaced as more is seen."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    readers: dict[str, ReadRecord] = {}


class NamesFile(BaseModel):
    """The names people gave to sightings; a name is shared by all its sightings."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    names: dict[SightingId, Annotated[str, Field(min_length=1, pattern=r"\S")]] = {}
    # Sightings named by answering Yes to the detector's own guess.
    confirmed: list[SightingId] = []
    # Sightings a person took a provider's name off.
    unnamed: list[SightingId] = []
    # Sightings without a name that a person threw away; the detector removes
    # them.
    discarded: list[SightingId] = []


class Given(BaseModel):
    """The name a track was given."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1, pattern=r"\S")]
    # Who gave it: a `person`, or an identity provider by its name, such as
    # `agrigate`, or a reader by its name, such as `ear-tag`.
    by: str
    # Whether a person only said Yes to the detector's own guess.
    confirmed: bool = False


class ProvidedFile(BaseModel):
    """The names tracks had when the detector kept their pictures, oldest
    first; a name a person gave the same sighting comes before it."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    names: dict[SightingId, Given] = {}


class Tally(BaseModel):
    """How many individuals an identity provider says a place let out while a
    detector watched it on a camera, as far back as the provider remembers,
    and for how many of them a track got the name."""

    model_config = ConfigDict(extra="forbid")

    left: int
    named: int


class PlacesFile(BaseModel):
    """Per camera source and place, how its naming goes now."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    places: dict[str, dict[str, Tally]] = {}


class LetOut(BaseModel):
    """What a detector counted from one time a place had let an individual
    out until the next, by cell of the picture, row after row."""

    model_config = ConfigDict(extra="forbid")

    # The cells an individual was first seen in or beside as the place let
    # this one out.
    hits: list[int] = []
    # How many were first seen in or beside each cell in the times the place
    # let one out, and how many in the rest of the time.
    inside: dict[int, int] = {}
    outside: dict[int, int] = {}
    # How long those times lasted together, and the rest of the time.
    seconds_inside: float = 0.0
    seconds_outside: float = 0.0


class Finding(BaseModel):
    """What a detector has counted to find where a place lets its individuals
    out on a camera, and the point it found."""

    model_config = ConfigDict(extra="forbid")

    columns: int = 0
    rows: int = 0
    # The point, as fractions of the picture's width and height.
    exit: tuple[float, float] | None = None
    # Where it was found when the place last let one out, and how many times
    # in a row it has been found about there: it counts only when found often
    # enough.
    seen: tuple[float, float] | None = None
    times: int = 0
    # The last times the place let one out, oldest first, until it is found.
    let_outs: list[LetOut] = []


class ExitsFile(BaseModel):
    """Per camera source and place, how far finding its exit is."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    exits: dict[str, dict[str, Finding]] = {}


# Where a place in one camera's picture is in another's, and the way back: two
# homographies, row after row, of places from the picture's middle, as fractions
# of it.
Floor = Annotated[list[float], Field(min_length=18, max_length=18)]


class FloorsFile(BaseModel):
    """Per two cameras of one detector, by their source keys, how the floor
    both see lies in their pictures; None when it no longer does."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    floors: dict[str, dict[str, Floor | None]] = {}


class CameraView(BaseModel):
    """How a camera hangs above the floor and looks at it, as `views.py` finds
    it: its focal length in halves of its picture's width, how much its lens
    bends lines, how far it looks down and hangs askew, its height, where on
    the map it is, and which way it looks from there, clockwise from the
    right. In metres and radians."""

    model_config = ConfigDict(extra="forbid")

    focal: float
    bend: float
    tilt: float
    roll: float
    height: float
    x: float
    y: float
    turn: float


class FloorMap(BaseModel):
    """A floor that some cameras of one detector see, from above."""

    model_config = ConfigDict(extra="forbid")

    # By their source keys.
    cameras: dict[str, CameraView]
    # How large it is, an individual on it, and how far the middles of these are
    # above it, in metres.
    width: float
    height: float
    size: float
    level: float
    # From how many places that two cameras showed someone at it was made.
    places: int


class MapsFile(BaseModel):
    """The floors that cameras share, by the name in that of its picture."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    maps: dict[str, FloorMap] = {}


class CameraSeen(BaseModel):
    """Who is on one camera now: those with a name, and how many have none."""

    model_config = ConfigDict(extra="forbid")

    updated: str
    names: list[str] = []
    unnamed: int = 0


class LastSeen(BaseModel):
    """Where and when someone was last seen under a name."""

    model_config = ConfigDict(extra="forbid")

    camera: str = Field(pattern=r"^[a-f0-9]{12}$")
    seen: str


class SuspectSighting(BaseModel):
    """A provider-named sighting that strongly resembles another individual."""

    model_config = ConfigDict(extra="forbid")

    id: SightingId
    given: str
    suggested: str


class GraySeen(BaseModel):
    """The naming threshold in infrared light, once there was a track in it."""

    model_config = ConfigDict(extra="forbid")

    threshold: float | None = None


class SeenFile(BaseModel):
    """Who is on each camera now, where each was last seen, and which names to
    look at. Cameras go by their 12-character ID, never their address."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    threshold: float | None = None
    gray: GraySeen | None = None
    cameras: dict[str, CameraSeen] = {}
    last: dict[str, LastSeen] = {}
    # First those nobody is compared with until a person looked at them.
    suspects: list[SuspectSighting] = []


class ThresholdsFile(BaseModel):
    """The naming thresholds last calculated for a large gallery, with the
    model and precision they hold for. A run starts with them."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    model: str
    precision: float
    colour: float | None = None
    infrared: float | None = None


@dataclass(frozen=True)
class Names:
    """What the sightings are called: what a person said in `NamesFile`, and
    else what a provider did."""

    called: Mapping[str, str] = field(default_factory=dict)
    # Those among them that a provider named, or that a Yes did.
    provided: frozenset[str] = frozenset()
    confirmed: frozenset[str] = frozenset()
    # Those a person took a provider's name off, and those thrown away.
    unnamed: frozenset[str] = frozenset()
    discarded: frozenset[str] = frozenset()
    # Which names.json it was: when it was changed, and its size.
    said: tuple[int, int] | None = None

    @classmethod
    def of(
        cls,
        said: tuple[int, int] | None,
        file: NamesFile,
        provided: Mapping[str, Given],
    ) -> "Names":
        own = {
            sighting: given
            for sighting, given in provided.items()
            if sighting not in file.names and sighting not in file.unnamed
        }
        called = {sighting: given.name for sighting, given in own.items()} | file.names
        yes = {sighting for sighting, given in own.items() if given.confirmed}
        return cls(
            called,
            frozenset(own),
            frozenset(called.keys() & (yes | set(file.confirmed))),
            frozenset(file.unnamed),
            frozenset(file.discarded) - called.keys(),
            said,
        )

    def person(self, sighting: str) -> str | None:
        """What a person called it."""
        return None if sighting in self.provided else self.called.get(sighting)
