"""The individuals folder shared with the web application.

```text
individuals/
├── names.json                 written by people: sighting ID -> name, and which were a Yes
├── provided.json              written by the detector: sighting ID -> the name its track had, and who gave it
├── sharing.json               written by the web application: this farm's code and key in exports
├── groups.json                written by the detector: unnamed look-alikes
└── sightings/<sighting ID>/
    ├── sighting.json          written once by the detector
    ├── crop-1.jpg, ...        the track's best pictures, whole
    ├── vectors-<model>.npy    their embeddings, per model file
    ├── later-<model>.npy      embeddings of the track's later pictures
    ├── coat-<models>.json     coat details shared with named pictures
    └── reads.json, read-*.jpg what the readers read on the track's pictures
```
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

SightingId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
# How an individual stands to the camera, by the part of itself that it shows,
# as KoeHerkenning Open names it. Going round from its right side: VIEWS.
View = Literal[
    "right",
    "right-front",
    "front",
    "left-front",
    "left",
    "left-back",
    "back",
    "right-back",
]


class SightingRecord(BaseModel):
    """One tracked object's best pictures, saved once it has been seen a while."""

    model_config = ConfigDict(extra="forbid")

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
    # Of a track that had a name: whether its pictures were taken in infrared
    # light, and how it stood to the camera on each, where it was walking.
    night: bool = False
    views: list[View | None] = []


class CoatRecord(BaseModel):
    """The coat details a named sighting shares with other sightings' pictures."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    # Per other sighting, the count for each of its pictures compared, by place.
    shared: dict[SightingId, dict[int, int]]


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


class Given(BaseModel):
    """The name a track was given."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1, pattern=r"\S")]
    # Who gave it: a `person`, or an identity provider by its name, such as
    # `agrigate`, or a reader by its name, such as `ear-tag`.
    by: str


class ProvidedFile(BaseModel):
    """The names tracks had when the detector kept their pictures, oldest
    first; a name a person gave the same sighting comes before it."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    names: dict[SightingId, Given] = {}


class Suggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    score: float


class SightingGroup(BaseModel):
    """Unnamed sightings that look alike, and the named individuals they resemble."""

    model_config = ConfigDict(extra="forbid")

    sightings: list[SightingId] = Field(min_length=1)
    suggestions: list[Suggestion]


class GroupsFile(BaseModel):
    """The latest unnamed sightings in look-alike groups, largest first.

    Rewritten after new sightings; a sighting named since may still be listed.
    """

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    # The model file whose embeddings were grouped.
    model: str
    groups: list[SightingGroup]
