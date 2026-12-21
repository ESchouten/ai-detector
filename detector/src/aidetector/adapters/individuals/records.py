"""The individuals folder shared with the web application.

```text
individuals/
├── names.json                 written by people: sighting ID -> name, which were a Yes, and which to remove
├── provided.json              written by the detector: sighting ID -> the name its track had, and who gave it
├── places.json                written by the detector: per camera and place, how many left it and got a name
├── floors.json                written by the detector: shared walking areas per camera pair
├── seen.json                  written by the detector: recognised individuals per camera now, and where each was last seen
├── thresholds.json            written by the detector: the naming thresholds it last calculated for a large gallery
├── passages.jsonl             written by the detector: causal pre-label recognition log per external naming (rotated to passages.jsonl.1)
├── agrigate.jsonl             written by the detector: received Agrigate provider events with local receive time (rotated to agrigate.jsonl.1)
└── sightings/<sighting ID>/
    ├── sighting.json          written once by the detector
    ├── crop-1.jpg, ...        the track's best pictures, whole
    ├── vectors-<model>.npy    their embeddings, per model file
    ├── gray-<model>.npy       grayscale embeddings of colour sightings, for infrared matching
    ├── later-<model>.npy      embeddings of the track's later pictures
    └── reads.json, read-*.jpg what the readers read on the track's pictures
```
"""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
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
    # The event that saved it; tracks seen before their event are saved without.
    event_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    crops: int = Field(ge=1)
    # Each picture's outline as [x, y] points in its pixels, empty without a
    # segmentation model; the model sees the pictures grey outside them.
    outlines: list[list[tuple[int, int]]] = []
    # True when every saved crop was monochrome (e.g. night infrared); None on
    # records saved before this field existed.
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
    # True when this name came solely from a person confirming the detector's
    # own guess, so follow-up sightings from the same track never ask in
    # threshold calibration either.
    confirmed: bool = False

    @model_serializer(mode="wrap")
    def _omit_unconfirmed(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data = dict(handler(self))
        if not self.confirmed:
            data.pop("confirmed", None)
        return data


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


class Counted(BaseModel):
    """What a detector counted from one time a place had let an individual
    out until the next: the same counts as a `Finding` holds in all, with
    only the cells that counted."""

    model_config = ConfigDict(extra="forbid")

    windows: int
    hits: dict[int, int] = {}
    inside: dict[int, int] = {}
    outside: dict[int, int] = {}
    seconds_inside: float = 0.0
    seconds_outside: float = 0.0


class Finding(BaseModel):
    """What a detector has counted to find where a place lets its individuals
    out on a camera, and the point it found."""

    model_config = ConfigDict(extra="forbid")

    # The point, as fractions of the picture's width and height.
    exit: tuple[float, float] | None = None
    # Where it was found when the place last let one out, and how many times
    # in a row it has been found about there: it counts only when found often
    # enough.
    seen: tuple[float, float] | None = None
    times: int = 0
    # How many individuals the place let out while the camera was watched.
    windows: int = 0
    # Per cell of the picture, row after row: in how many of those times an
    # individual was first seen there, and how many were first seen there in
    # those times and in the rest of the time.
    hits: list[int] = []
    inside: list[int] = []
    outside: list[int] = []
    # How long those times lasted together, and the rest of the time.
    seconds_inside: float = 0.0
    seconds_outside: float = 0.0
    # The same per time the place let one out, for the last of those times,
    # oldest first: the exit also shows in the last of them alone.
    recent: list[Counted] = []


class ExitsFile(BaseModel):
    """Per camera source and place, how far finding its exit is."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    exits: dict[str, dict[str, Finding]] = {}


class Floor(BaseModel):
    """Step counts on one grid, with sparse pairs of cells across two cameras."""

    model_config = ConfigDict(extra="forbid")
    columns: int = Field(gt=0)
    rows: int = Field(gt=0)
    first: list[Annotated[int, Field(ge=0)]]
    second: list[Annotated[int, Field(ge=0)]]
    together: list[tuple[int, int, int]] = []
    apart: list[tuple[int, int, int]] = []

    @model_validator(mode="after")
    def check_grid(self) -> "Floor":
        cells = self.columns * self.rows
        if len(self.first) != cells or len(self.second) != cells:
            raise ValueError("Floor counts must match the grid")
        for counts in (self.together, self.apart):
            if any(
                not (0 <= a < cells and 0 <= b < cells and n > 0) for a, b, n in counts
            ):
                raise ValueError("Invalid floor cell pair or count")
        return self


SourceKey = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class FloorsFile(BaseModel):
    """Counts keyed by source hashes. Camera URLs can include credentials."""

    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    floors: dict[SourceKey, dict[SourceKey, Floor]]


class SeenIndividual(BaseModel):
    """One recognised or given individual currently visible on a camera."""

    model_config = ConfigDict(extra="forbid")

    name: str
    sighting: SightingId
    since: str
    seen: str


class CameraSeen(BaseModel):
    """Individuals currently tracked on one camera."""

    model_config = ConfigDict(extra="forbid")

    updated: str
    individuals: list[SeenIndividual] = []
    unnamed: int = 0
    # True once the pair sees enough shared cells to exchange names.
    overlaps: dict[Annotated[str, Field(pattern=r"^[a-f0-9]{12}$")], bool] = {}


class LastSeen(BaseModel):
    """Where a named individual was last seen recognised."""

    model_config = ConfigDict(extra="forbid")

    camera: str = Field(pattern=r"^[a-f0-9]{12}$")
    seen: str
    sighting: SightingId


class SuspectSighting(BaseModel):
    """A provider-named sighting that strongly resembles another individual."""

    model_config = ConfigDict(extra="forbid")

    id: SightingId
    given: str
    suggested: str
    # True when clearly contradicted and held out of matching and threshold
    # setting until a person confirms, changes, or removes the name.
    quarantined: bool = False


class GraySeen(BaseModel):
    """Infrared greyscale matching threshold once a monochrome track has run."""

    model_config = ConfigDict(extra="forbid")

    threshold: float | None = None


class SeenFile(BaseModel):
    """Live snapshot of recognised individuals across cameras, and where each
    named individual was last seen. Cameras are named by their 12-character ID,
    never their address."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    threshold: float | None = None
    gray: GraySeen | None = None
    cameras: dict[str, CameraSeen] = {}
    last: dict[str, LastSeen] = {}
    suspects: list[SuspectSighting] = []
    # Full uncapped list of provider-named sightings currently auto-quarantined
    # out of matching; `suspects` above is capped for the review list.
    quarantined: list[SightingId] = []


class ThresholdsFile(BaseModel):
    """The naming thresholds last calculated for a large gallery, with the
    model and precision they hold for. A run starts with them."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    model: str
    precision: float
    colour: float | None = None
    infrared: float | None = None
