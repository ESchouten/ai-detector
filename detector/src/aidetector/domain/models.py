from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

type Pixels = NDArray[np.uint8]
"""A picture's borrowed read-only uint8 H×W×3 BGR pixels."""

type CompressImage = Callable[[Pixels], Callable[[], bytes]]
"""Starts to compress a picture; what it returns waits for the JPEG."""


@dataclass(frozen=True)
class BoundingBox:
    """Image-space bounds, optionally labeled by object detection."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str | None = None
    confidence: float | None = None
    track_id: int | None = None
    # The object's outline from a segmentation model, as image-space points;
    # only for classes whose pictures are kept to recognise individuals.
    outline: tuple[tuple[int, int], ...] = ()

    @classmethod
    def enclosing(cls, boxes: Sequence[BoundingBox]) -> BoundingBox | None:
        if not boxes:
            return None
        return cls(
            min(box.x1 for box in boxes),
            min(box.y1 for box in boxes),
            max(box.x2 for box in boxes),
            max(box.y2 for box in boxes),
        )

    def within(self, image: Pixels) -> Place:
        """Where it is in its picture, or in another of the same size."""
        height, width = image.shape[:2]
        return self.x1 / width, self.y1 / height, self.x2 / width, self.y2 / height


Point = tuple[float, float]

Area = Sequence[Sequence[float]]
"""Polygon corners as x, y fractions of a picture's width and height."""

Place = tuple[float, float, float, float]
"""A box as fractions of its picture's width and height, so that detectors
that analyse the same camera at different sizes can compare theirs."""

# How long before or after a moment a tracked object was seen about then.
NEARBY = 1.0


def place_at(places: Sequence[tuple[datetime, Place]], date: datetime) -> Place | None:
    """Where a tracked object was at a moment, from where it was seen in time
    order: on the way between where it was within `NEARBY` seconds before and
    after, or where it was at the one of the two that is that near."""
    index = bisect_left(places, date, key=lambda place: place[0])
    near = [
        place
        for place in places[max(index - 1, 0) : index + 1]
        if abs((place[0] - date).total_seconds()) <= NEARBY
    ]
    if len(near) < 2:
        return near[0][1] if near else None
    (earlier, start), (later, end) = near
    share = (date - earlier) / (later - earlier)
    return (
        start[0] + (end[0] - start[0]) * share,
        start[1] + (end[1] - start[1]) * share,
        start[2] + (end[2] - start[2]) * share,
        start[3] + (end[3] - start[3]) * share,
    )


# How much of a box lies inside another one that it is in, and how large at most
# something is that is on an individual, such as the legs of a calf on the cow
# that they come out of: on ten signs of six calvings up to 0.17 of her box.
INSIDE = 0.5
SMALL = 1 / 3


def whose[One](box: Place, places: Mapping[One, Place]) -> list[One]:
    """Those that a box of an event is about, by where everyone is: who is
    inside it, and whom it is on when it is small. Something small that lies on
    more than one is nobody's: it does not say which."""

    def size(place: Place) -> float:
        return (place[2] - place[0]) * (place[3] - place[1])

    def shared(place: Place) -> float:
        width = min(place[2], box[2]) - max(place[0], box[0])
        height = min(place[3], box[3]) - max(place[1], box[1])
        return max(width, 0.0) * max(height, 0.0)

    inside = [
        one
        for one, place in places.items()
        if 0 < size(place) and shared(place) >= INSIDE * size(place)
    ]
    under = [
        one
        for one, place in places.items()
        if 0 < size(box) <= SMALL * size(place) and shared(place) >= INSIDE * size(box)
    ]
    return inside + (under if len(under) == 1 else [])


def inside(area: Area, x: float, y: float) -> bool:
    """Whether a point, in fractions of the picture, lies within the polygon."""
    result = False
    for (x1, y1), (x2, y2) in zip(area, (*area[1:], area[0]), strict=True):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            result = not result
    return result


@dataclass(frozen=True)
class Frame:
    """Source timestamp and borrowed read-only uint8 H×W×3 BGR pixels."""

    date: datetime
    image: Pixels


@dataclass(frozen=True)
class Observation:
    """A frame with class scores and display boxes; context may be unscored.

    Image pixels follow Frame's borrowed read-only uint8 H×W×3 BGR contract.
    While held in an event window, non-best observations may store in
    ``encoded_image`` what gives their JPEG (with ``image=None``).
    Class scores are also borrowed read-only.
    """

    date: datetime
    image: Pixels | None
    confidence: Mapping[str, float]
    boxes: tuple[BoundingBox, ...] = ()
    encoded_image: Callable[[], bytes] | None = None

    @property
    def enclosing_box(self) -> BoundingBox | None:
        return BoundingBox.enclosing(self.boxes)

    @property
    def score(self) -> float:
        return max(self.confidence.values(), default=0.0)

    def with_encoded_image(self, encoded: Callable[[], bytes]) -> Observation:
        return replace(self, image=None, encoded_image=encoded)


@dataclass(frozen=True)
class DetectionEvent:
    """A completed, nonempty sequence from one camera, ordered by source time."""

    camera: str
    observations: tuple[Observation, ...]

    @property
    def best(self) -> Observation:
        return max(self.observations, key=lambda observation: observation.score)

    @property
    def start(self) -> datetime:
        return self.observations[0].date

    @property
    def end(self) -> datetime:
        return self.observations[-1].date

    @property
    def duration(self) -> float:
        return (self.end - self.start).total_seconds()


class ValidationStatus(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    UNVALIDATED = "unvalidated"
    FAILED = "failed"


@dataclass(frozen=True)
class DinoRule:
    """Identify the model and thresholds used when the event occurred.

    `confidence` holds, per class the model judges for this detector, the
    score from which a box counts as real. It is empty for a model that only
    gives embeddings.
    """

    model_key: str | None
    mode: Literal["observe", "filter"]
    confidence: Mapping[str, float]
    examples_min: int
    similarity_min: float
    margin_min: float


@dataclass(frozen=True)
class DinoSample:
    """One box of a sampled observation, timed from the start of the event.

    `scores` are the model's for the classes it judges, empty when it cannot
    judge a box of this label. The similarities are to the camera's reviewed
    recordings, absent when they were not compared.
    """

    offset_seconds: float
    label: str
    scores: Mapping[str, float] = field(default_factory=dict)
    positive_similarity: float | None = None
    negative_similarity: float | None = None


@dataclass(frozen=True)
class DinoReview:
    """Independent advice, kept even when it did not decide delivery.

    `source` says what the decision rests on: the camera's reviewed
    recordings, or else the model's own class scores.
    """

    decision: Literal[
        "likely_false", "likely_real", "uncertain", "learning", "unavailable"
    ]
    filtered: bool = False
    source: Literal["model", "reviews"] | None = None
    label: str | None = None
    positives: int = 0
    negatives: int = 0
    frames: int = 0
    positive_similarity: float | None = None
    negative_similarity: float | None = None
    rule: DinoRule | None = None
    samples: tuple[DinoSample, ...] = ()


@dataclass(frozen=True)
class ValidationResult:
    status: ValidationStatus
    error: str | None = None
    dino: DinoReview | None = None

    @property
    def validated(self) -> bool | None:
        if self.status is ValidationStatus.APPROVED:
            return True
        if self.status is ValidationStatus.REJECTED:
            return False
        return None


@dataclass(frozen=True)
class Candidate:
    """A named individual and how much a tracked object resembles it."""

    name: str
    score: float


@dataclass(frozen=True)
class Individual:
    """One tracked object of an event, compared with the named individuals of
    its kind.

    Candidates are ordered best first and can be empty even with named
    sightings. An explicit name takes priority; automatic recognition
    requires positive similarity and a positive margin reaching the
    installation's threshold. `sighting` names the saved pictures of this
    track that a person can name. `places` are where it was during the event,
    in time order.
    """

    track_id: int
    kind: str
    label: str
    sighting: str
    candidates: tuple[Candidate, ...] = ()
    recognised: bool = False
    places: tuple[tuple[datetime, Place], ...] = ()

    @property
    def name(self) -> str | None:
        return self.candidates[0].name if self.recognised else None

    @property
    def names(self) -> tuple[str, ...]:
        """Its name, or while it has none, the names it resembles, likeliest
        first: a guess."""
        names = tuple(candidate.name for candidate in self.candidates)
        return names[:1] if self.recognised else names


@dataclass(frozen=True)
class Identification:
    """The individuals of an event, or why they could not be recognised."""

    individuals: tuple[Individual, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class EventResult:
    """An event of a detector and its verification outcome, independent of
    delivery.

    `kind` is the kind of individual the detector is about, and
    `identification` is None when no individuals were looked for.
    """

    event: DetectionEvent
    validation: ValidationResult
    id: str
    detector: str
    kind: str | None = None
    identification: Identification | None = None

    @property
    def individuals(self) -> tuple[Individual, ...]:
        return () if self.identification is None else self.identification.individuals
