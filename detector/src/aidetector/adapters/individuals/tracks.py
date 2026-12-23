"""A tracker's tracks, and the individuals they show.

A tracker gives an individual another number when it loses it for a moment, and
each camera has its own tracker. What is known of an individual, who it is and
how alike its pictures are to everyone, belongs to all tracks that show it.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime
from math import hypot

import numpy as np

from aidetector.adapters.individuals.crops import Seen, area, cut, edges, small, under
from aidetector.adapters.individuals.readers import Readings
from aidetector.adapters.individuals.scoring import (
    QUERY_PICTURES,
    Gallery,
    Vectors,
)
from aidetector.adapters.individuals.visits import Visit, Word
from aidetector.configuration.individuals import VisitConfig
from aidetector.domain.models import BoundingBox, Observation, Place

Point = tuple[float, float]
# Where a track was is kept every PLACED seconds of source time, PLACES_MAX
# times at most, for the events of detectors that follow nobody themselves.
PLACED = 0.5
PLACES_MAX = 1200
# Two tracks are different individuals once they were seen in one picture for so
# many seconds of source time in all. A tracker often gives one individual two
# numbers for a moment: the old one is still there when the new one comes.
TOGETHER = 10.0
# How much more alike a new track must be to the lost one it goes on with than
# to any other, and than any other new track is.
LEAD = 0.1


@dataclass(frozen=True)
class Sighting:
    """A track's first pictures as they were saved, which a person can name."""

    id: str
    # As the model that recognises sees them, without those it gave no
    # direction; empty without one.
    vectors: Vectors
    # Whether nothing was in the way on the pictures.
    whole: bool


@dataclass(frozen=True)
class Evidence:
    """How alike a track's pictures are to each individual of a gallery,
    added up over the pictures."""

    gallery: Gallery
    alike: Vectors | float
    pictures: int
    # How many of the track's looks are in it.
    looks: int


class Pictures:
    """A track's best pictures so far, cut out as they come, so no frame is kept.

    Whole pictures, away from the frame's edge and with little of another in
    front, come first, largest first and spread over time so they show
    different moments; others only make up the number.
    """

    def __init__(self) -> None:
        self._whole: list[Seen] = []
        self._other: list[Seen] = []

    def add(
        self, observation: Observation, box: BoundingBox, rules: VisitConfig
    ) -> None:
        if small(box):
            return
        whole = (
            not edges(observation, box)
            and under(box, observation.boxes) <= rules.covered_max
        )
        kept, room = (
            (self._whole, 2 * QUERY_PICTURES)
            if whole
            else (self._other, QUERY_PICTURES)
        )
        # Only the best `room` can be chosen, so only those are cut out.
        if len(kept) == room and area(box) <= kept[-1].area:
            return
        kept.append(cut(observation, box))
        kept.sort(key=lambda seen: seen.area, reverse=True)
        del kept[room:]

    @property
    def whole(self) -> bool:
        return bool(self._whole)

    def chosen(self) -> list[Seen]:
        whole = sorted(self._whole, key=lambda seen: seen.moment)
        most = min(QUERY_PICTURES, len(whole))
        picks = np.linspace(0, len(whole) - 1, most).round().astype(int)
        chosen = [whole[index] for index in picks]
        return chosen + self._other[: QUERY_PICTURES - len(chosen)]


@dataclass
class Met:
    """Since when a track was seen in one picture with another, and for how
    many seconds in all."""

    since: datetime
    seconds: float = 0.0


class Track:
    """What one camera's tracker follows, under one number at a time."""

    def __init__(self, camera: str, number: int, label: str, seen: datetime):
        self.camera = camera
        # Its numbers and since when it had each, the present one last.
        self.numbers = [(seen, number)]
        self.label = label
        self.first = self.last = seen
        # Where it was and when, oldest first.
        self.places: deque[tuple[datetime, Place]] = deque(maxlen=PLACES_MAX)
        # The middle of its box when it was first seen and now, as fractions of
        # the picture's diagonal; None where it came or went by itself, and
        # once it is known which lost track it goes on with.
        self.born: Point | None = None
        self.where: Point | None = None
        # The tracks that were seen in one picture with it.
        self.met: dict[Track, Met] = {}
        self.someone = Someone(self)
        # Its pictures until they are saved as its sighting, and that.
        self.pictures = Pictures()
        self.saving: Future[None] | None = None
        self.sighting: Sighting | None = None
        # When it was last looked at since, and all its pictures as the model
        # that recognises sees them, which are all of colour or all infrared.
        self.looked = seen
        self.looks: list[Vectors] = []
        # When it was last looked at and seen to be itself, and when since then
        # it looked like a neighbour.
        self.sure = seen
        self.strange: list[datetime] = []
        self.infrared: bool | None = None
        self.evidence: Evidence | None = None
        self.visit: Visit | None = None
        # What each reader read on its pictures, and what an identity provider
        # or reader last called this very track.
        self.readings: dict[str, Readings] = {}
        self.provided: Word | None = None

    @property
    def number(self) -> int:
        return self.numbers[-1][1]

    @property
    def beside(self) -> list[Track]:
        """The tracks that show other individuals."""
        return [other for other, met in self.met.items() if met.seconds >= TOGETHER]

    def went_by(self, number: int, start: datetime, end: datetime) -> bool:
        """Whether it was there under a number between two moments."""
        ends = [*(since for since, _ in self.numbers[1:]), self.last]
        return any(
            one == number and since <= end and start <= until
            for (since, one), until in zip(self.numbers, ends, strict=True)
        )


class Someone:
    """The individual that one or more tracks show."""

    def __init__(self, *tracks: Track):
        self.tracks = list(tracks)
        # The sightings of its tracks, which a person can name, oldest first.
        self.sightings: list[str] = []
        # What it was called last: by a person, and by an identity provider
        # or reader.
        self.person: Word | None = None
        self.provided: Word | None = None
        # The name the model last recognised.
        self.recognised: str | None = None

    @property
    def word(self) -> Word | None:
        """What it is called: a person's word stands above a provider's. Of
        two that agree a Yes to the detector's own guess says the least."""
        if self.person is None:
            return self.provided
        if (
            self.person.given.confirmed
            and self.provided is not None
            and self.provided.name == self.person.name
        ):
            return self.provided
        return self.person

    @property
    def name(self) -> str | None:
        return None if self.word is None else self.word.name


def alike(one: Track, other: Track) -> float:
    """How alike the most alike pictures of two tracks are."""
    return float((np.concatenate(one.looks) @ np.concatenate(other.looks).T).max())


def join(one: Track, other: Track) -> bool:
    """Take two tracks to show the same individual from now on, unless that
    cannot be: they go by different names, or either was seen beside the other
    or beside one that has the name."""
    stays, goes = one.someone, other.someone
    name = stays.name or goes.name
    beside = {
        near.someone for track in (*stays.tracks, *goes.tracks) for near in track.beside
    }
    if (
        stays is goes
        or one.label != other.label
        or goes.name not in (None, name)
        or beside & {stays, goes}
        or (name is not None and any(near.name == name for near in beside))
    ):
        return False
    for track in goes.tracks:
        track.someone = stays
    stays.tracks += goes.tracks
    stays.sightings += goes.sightings
    stays.person = stays.person or goes.person
    stays.provided = stays.provided or goes.provided
    stays.recognised = stays.recognised or goes.recognised
    return True


def part(track: Track) -> Someone:
    """Take a track to show another individual than those it was joined with.
    It goes by what a provider said of it itself, and they no longer do."""
    before = track.someone
    before.tracks.remove(track)
    alone = track.someone = Someone(track)
    if track.sighting is not None:
        before.sightings.remove(track.sighting.id)
        alone.sightings.append(track.sighting.id)
    alone.provided = track.provided
    if before.provided is track.provided:
        words = [other.provided for other in before.tracks if other.provided]
        before.provided = words[-1] if words else None
    return alone


def goes_on_with(
    track: Track, tracks: Collection[Track], rules: VisitConfig
) -> Track | None:
    """The track that was lost shortly before a new one was first seen near
    there, when the two look like each other, and clearly more so than either
    does like any other track that it may be. Nobody while one of those has
    no pictures yet."""
    lost = [old for old in tracks if _may_go_on(track, old, rules)]
    if not lost or not all(old.looks for old in lost):
        return None
    likeness = {old: alike(track, old) for old in lost}
    likest = max(lost, key=likeness.__getitem__)
    rivals = [
        new for new in tracks if new is not track and _may_go_on(new, likest, rules)
    ]
    if not all(new.looks for new in rivals):
        return None
    sure = likeness.pop(likest)
    others = [*likeness.values(), *(alike(new, likest) for new in rivals)]
    if sure < max(rules.lost_same_min, LEAD + max(others, default=0)):
        return None
    return likest


def _may_go_on(new: Track, lost: Track, rules: VisitConfig) -> bool:
    """Whether a new track may be a lost one by when and where it was first
    seen, and in what light."""
    if (
        new.born is None
        or lost.where is None
        or {new.infrared, lost.infrared} == {True, False}
    ):
        return False
    away = (new.first - lost.last).total_seconds()
    apart = hypot(new.born[0] - lost.where[0], new.born[1] - lost.where[1])
    return (
        0 < away <= rules.lost_max
        and apart <= rules.lost_distance_max
        # And nobody went on with it before.
        and not any(
            other.camera == lost.camera and other.last > lost.last
            for other in lost.someone.tracks
        )
    )
