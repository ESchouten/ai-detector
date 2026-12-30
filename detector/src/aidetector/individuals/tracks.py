"""A tracker's tracks, and the individuals they show.

A tracker gives an individual another number when it loses it for a moment, and
each camera has its own tracker. What is known of an individual, who it is and
how alike its pictures are to everyone, belongs to all tracks that show it.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import hypot

import numpy as np

from aidetector.configuration.individuals import VisitConfig
from aidetector.domain.models import Place, Point, place_at, whose
from aidetector.individuals.names import Word
from aidetector.individuals.scoring import Gallery, Vectors

# Seconds of source time out of sight after which a track has gone: its number
# shows another from then on.
GONE = 10.0
# Where a track was is kept every PLACED seconds of source time, PLACES_MAX
# times at most, to say later who was in an event.
PLACED = 0.5
PLACES_MAX = 1200
# Two tracks are different individuals once they were seen in one picture for so
# many seconds of source time in all. A tracker often gives one individual two
# numbers for a moment: the old one is still there when the new one comes.
TOGETHER = 10.0
# A track is where another was lost when their boxes share so much of what they
# fill together.
THERE = 0.2
# How much more alike a new track must be to the lost one it goes on with than
# to any other, and than any other new track is.
LEAD = 0.1
# A track was in an event when the event's boxes were about it on half or more of
# the event's pictures with boxes that it was there for, and on OFTEN of them at
# least, or on half of them all in a shorter event. So a track that was only
# there for a part of a long event counts too: the tracker may follow the same
# individual under a new number halfway.
OFTEN = 3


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
        self.number = number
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
        self.sighting: Sighting | None = None
        # All its pictures as the model that recognises sees them, which are
        # all of colour or all infrared.
        self.looks: list[Vectors] = []
        self.infrared: bool | None = None
        # When it was last looked at and seen to be itself, and when since then
        # it looked like a neighbour.
        self.sure = seen
        self.strange: list[datetime] = []
        self.evidence: Evidence | None = None
        # What an identity provider or reader last called this very track.
        self.provided: Word | None = None

    @property
    def beside(self) -> list[Track]:
        """The tracks that show other individuals."""
        return [other for other, met in self.met.items() if met.seconds >= TOGETHER]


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


def took_over(track: Track, other: Track, moment: datetime) -> bool:
    """Whether a tracker's number may have gone from the individual of a track
    to that of another: the other was lost shortly before `moment`, and the
    track was at that place since it was last seen to be itself."""
    lost = other.places[-1][1]
    return 0 < (moment - other.last).total_seconds() < GONE and any(
        _shared(place, lost) >= THERE
        for seen, place in track.places
        if seen >= track.sure
    )


def _shared(one: Place, other: Place) -> float:
    """What two boxes share of what they fill together."""
    width = min(one[2], other[2]) - max(one[0], other[0])
    height = min(one[3], other[3]) - max(one[1], other[1])
    both = max(width, 0.0) * max(height, 0.0)
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (one, other)]
    return both / (sum(areas) - both)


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


def in_event(
    tracks: Mapping[Track, Sequence[tuple[datetime, Place]]],
    boxes: Sequence[tuple[datetime, Sequence[Place]]],
) -> list[Track]:
    """The tracks that the boxes of an event's pictures are about, by where each
    was about then, those of the most pictures first."""
    often = max(1, min(OFTEN, (len(boxes) + 1) // 2))
    there: Counter[Track] = Counter()
    times: Counter[Track] = Counter()
    for moment, then in boxes:
        places = {
            track: place
            for track, where in tracks.items()
            if (place := place_at(where, moment)) is not None
        }
        there.update(places.keys())
        times.update({track for box in then for track in whose(box, places)})
    return sorted(
        (
            track
            for track in tracks
            if times[track] >= often and 2 * times[track] >= there[track]
        ),
        key=times.__getitem__,
        reverse=True,
    )
