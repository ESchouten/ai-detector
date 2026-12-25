"""Find which tracks of two cameras show the same individual, by where they are
and what they look like.

Individuals of one kind are about as high, so the middles of their boxes lie
on one plane above the floor, and eight numbers say where a point of a plane
that one camera sees is in the picture of another. That map is found from the
tracks alone. Of the tracks that two cameras showed at the same time, two that
look most like each other are often the same individual. The right map puts
those in one place, wherever they were, and a wrong one does so for a few of
them, by chance. Once it is known, every place where two tracks are at the
same time says how likely it is that they are one, and so does what they look
like.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from itertools import combinations, compress
from math import hypot, sqrt
from operator import itemgetter

import numpy as np
from numpy.typing import NDArray

from aidetector.configuration.individuals import FloorConfig
from aidetector.domain.models import Place
from aidetector.individuals.scoring import Vectors, unit
from aidetector.individuals.tracks import GONE, Track

Numbers = NDArray[np.floating]
Centres = Mapping[bool | None, Vectors]

logger = logging.getLogger(__name__)
# Cameras are compared once in so many seconds: by the first picture that each
# shows in them.
EVERY = 2.0
# How many of the tracks that have gone a camera's floors are still looked for
# with.
KEPT = 600
# How far its middle has to go for a track to be at another place. Distances
# are in sizes of the box that is there, the square root of its area: what is
# far from a camera is close together in its picture.
MOVED = 0.25
# Seconds between two times that a floor is looked for.
FINDING = 600.0
# Two tracks can be compared when both were there for so many seconds, by at
# most so many of the last places where they were at the same time.
BOTH = 30.0
PLACES_MAX = 10
# The maps drawn, from a place of each of so many pairs of tracks, and how many
# of the best are made finer.
DRAWN = 2000
OF_EACH = 6
FINER = 12
# A map puts two tracks together when they are at one place in this share of
# those. It is a floor when it does so for so many of the pairs that are most
# clearly more like each other than like anyone else, with so many places
# between them: one place each says little of a map that is drawn from it. So
# many of those have to be apart: there is a map that fits any four, wherever
# they are. One that is known is no longer when it does so for fewer.
TOGETHER = 0.7
CLEAREST = 30
PAIRS_MIN = 10
PLACES_MIN = 20
APART_MIN = 5
KNOWN_MIN = 3
# A map of two cameras never shows the floor as in a mirror. It hardly ever
# makes anything this many times larger or smaller than its boxes are: both
# shrink with how far it is, but the floor is also seen aslant.
LARGER_MAX = 3.0
# Two tracks are held to be one or not by the last places where they were both
# seen. One where they rest counts again every minute, so many times.
VOTES = 8
RESTING = 60.0
RESTED = 3
# How much a place can say against it, and what they look like either way.
AGAINST = 4.0
ALIKE = 6.0
# By how many times the spread two tracks of one individual look more alike
# than two of others.
SAME = 1.8
# How much further off another may be that could be the one seen there.
RIVAL = 0.6


def fitted(here: Numbers, there: Numbers, weight: Numbers | float = 1.0) -> Numbers:
    """The map that best takes the points `here` to those `there`, for each of
    a stack of them. Where the points say nothing, as beside a straight
    walkway, it changes as little as it can."""
    x, y = np.moveaxis(here - 0.5, -1, 0)
    u, v = np.moveaxis(there - 0.5, -1, 0)
    one, none = np.ones_like(x), np.zeros_like(x)
    weights = np.concatenate([weight * one, weight * one], -1)[..., None]
    rows = weights * np.concatenate(
        [
            np.stack([x, y, one, none, none, none, -u * x, -u * y], -1),
            np.stack([none, none, none, x, y, one, -v * x, -v * y], -1),
        ],
        -2,
    )
    across = np.swapaxes(rows, -1, -2)
    square = across @ rows + 1e-6 * rows.shape[-2] * np.eye(8)
    where = weights * np.concatenate([u, v], -1)[..., None]
    numbers = np.linalg.solve(square, across @ where)[..., 0]
    whole = np.concatenate([numbers, np.ones((*x.shape[:-1], 1))], -1)
    return whole.reshape(*x.shape[:-1], 3, 3)


def _both(here: Numbers, there: Numbers, weight: Numbers | float = 1.0) -> Numbers:
    """The map there and the one back."""
    return np.stack([fitted(here, there, weight), fitted(there, here, weight)], -3)


def mapped(floor: Numbers, points: Numbers) -> Numbers:
    """Where points of one picture are in the other; nowhere for one that the
    other camera has behind it."""
    there = np.concatenate([points - 0.5, np.ones((len(points), 1))], 1) @ floor.T
    return there[:, :2] / np.where(there[:, 2:] > 0, there[:, 2:], np.nan) + 0.5


def _apart(floor: Numbers, here: Numbers, there: Numbers) -> Numbers:
    """How far two are from being at one place, in the picture where that is
    furthest. Rows of the middle of a box and its size, that can be broadcast
    to each other."""

    def way(floor: Numbers, here: Numbers, there: Numbers) -> Numbers:
        points = mapped(floor, here[..., :2].reshape(-1, 2))
        away = points.reshape(*here.shape[:-1], 2) - there[..., :2]
        return np.linalg.norm(away, axis=-1) / there[..., 2]

    there_, back = way(floor[0], here, there), way(floor[1], there, here)
    return np.nan_to_num(np.maximum(there_, back), nan=np.inf)


def _possible(floor: Numbers, here: Numbers, there: Numbers) -> NDArray[np.bool_]:
    """Where a map from one picture to another can be of two cameras above one
    floor, by rows of a middle and size in each."""
    far = np.concatenate([here[:, :2] - 0.5, np.ones((len(here), 1))], 1) @ floor[2]
    larger = np.linalg.det(floor) / np.where(far > 0, far, np.nan) ** 3
    larger *= (here[:, 2] / there[:, 2]) ** 2
    return (larger > LARGER_MAX**-2) & (larger < LARGER_MAX**2)


@dataclass(frozen=True)
class Walked:
    """Where a track of one camera was, in rows of from when until when, the
    middle of its box and its size, and what it looks like on average, in
    colour or in infrared."""

    places: Numbers
    look: Vectors
    infrared: bool | None


@dataclass(frozen=True)
class Found:
    """What the tracks of two cameras say."""

    # The map from the first camera's picture to the second's and the one back.
    floor: Numbers | None
    # What tracks look like on each on average, by whether that is infrared, and
    # how alike two that are not the same usually are, with the spread of that.
    centres: tuple[Centres, Centres]
    usual: float
    spread: float
    # Where the pairs of tracks were that the floor puts together, the clearest
    # first, in rows of a middle and size in the one picture and in the other.
    met: Numbers

    def alike(self, here: Sequence[_Walk], there: Sequence[_Walk]) -> Numbers:
        """What it says of every two that they look so much alike: the
        logarithm of how many times likelier that is of one individual than of
        two. Nothing while one has no pictures yet."""
        first = _from_centre(here, self.centres[0])
        second = _from_centre(there, self.centres[1])
        more = (first @ second.T - self.usual) / self.spread
        says = np.clip(SAME * more - SAME**2 / 2, -ALIKE, ALIKE)
        return np.where(np.logical_and.outer(first.any(1), second.any(1)), says, 0)


def _centres(side: Sequence[Walked]) -> Centres:
    lights = {one.infrared for one in side}
    return {
        light: np.mean([one.look for one in side if one.infrared == light], axis=0)
        for light in lights
    }


def _from_centre(side: Sequence[Walked | _Walk], centres: Centres) -> Vectors:
    """What each looks like beside the others on its camera: every picture from
    one place shares its light and angle. Zeros for one that cannot say."""
    zeros = np.zeros_like(next(iter(centres.values())))
    return unit(
        np.stack(
            [
                zeros
                if one.look is None or one.infrared not in centres
                else one.look - centres[one.infrared]
                for one in side
            ]
        )
    )


def find(
    here: Sequence[Walked],
    there: Sequence[Walked],
    near_max: float,
    known: Numbers | None,
) -> Found | None:
    """What two cameras' tracks say, with no floor when they share none, and
    the one that is `known` while they do not contradict it. None when there
    are too few to compare."""
    if not here or not there:
        return None
    centres = _centres(here), _centres(there)
    first, second = _from_centre(here, centres[0]), _from_centre(there, centres[1])
    (begins, ends), (begins_there, ends_there) = (
        np.array([(one.places[0, 0], one.places[-1, 1]) for one in side]).T
        for side in (here, there)
    )
    both = np.minimum.outer(ends, ends_there) - np.maximum.outer(begins, begins_there)
    alike = first @ second.T
    compared = alike[both >= BOTH]
    if len(compared) < PAIRS_MIN:
        return None
    usual, spread = float(compared.mean()), float(compared.std()) or 1.0
    alike[both < BOTH] = usual
    clear = np.where(both >= BOTH, alike - _most_other(alike), 0)
    clearest = np.argsort(-clear, axis=None)[: np.count_nonzero(clear > 0)]
    pairs = [
        _together(here[one].places, there[other].places)
        for one, other in np.column_stack(np.unravel_index(clearest, clear.shape))
    ]
    pairs = [pair for pair in pairs if len(pair)]
    floor = _floor(pairs, near_max, known)
    met = np.empty((0, 6))
    if floor is not None and pairs:
        stay = _stay(floor, pairs, near_max)
        met = np.concatenate([met, *compress(pairs, stay)])
    return Found(floor, centres, usual, spread, met)


def _together(one: Numbers, other: Numbers) -> Numbers:
    """The last places where two tracks were at the same time, each in rows of
    a middle and size in the one picture and in the other."""
    same = (one[:, None, 0] <= other[:, 1]) & (other[:, 0] <= one[:, None, 1])
    rows, others = np.nonzero(same)
    places = np.concatenate([one[rows, 2:], other[others, 2:]], 1)
    return places[-PLACES_MAX:]


def _floor(
    pairs: Sequence[Numbers], near_max: float, known: Numbers | None
) -> Numbers | None:
    """The map that puts most of these pairs of tracks together, if it does so
    for enough of the clearest, which come first. Otherwise the one `known`,
    unless it does so for too few: then a camera was moved."""
    clearest = pairs[:CLEAREST]
    if len(clearest) < PAIRS_MIN:
        return known
    floor = _best(clearest, near_max)
    stay = _stay(floor, clearest, near_max)
    places = np.concatenate([np.empty((0, 6)), *compress(clearest, stay)])
    if (
        stay.sum() >= PAIRS_MIN
        and len(places) >= PLACES_MIN
        and _count_apart(places, near_max) >= APART_MIN
    ):
        floors = [floor] if known is None else [floor, known]
        finer = (_finer(one, pairs, near_max) for one in floors)
        return max(finer, key=itemgetter(1))[0]
    if known is not None and len(clearest) == CLEAREST:
        if _stay(known, clearest, near_max).sum() < KNOWN_MIN:
            return None
    return known


def _count_apart(places: Numbers, near_max: float) -> int:
    """How many of these places are apart from each other in both pictures,
    each time the one that is furthest from those before."""
    away = np.full((len(places), len(places)), np.inf)
    for shown in (places[:, :3], places[:, 3:]):
        size = (shown[:, None, 2] + shown[:, 2]) / 2
        distance = np.linalg.norm(shown[:, None, :2] - shown[:, :2], axis=-1)
        away = np.minimum(away, distance / size)
    nearest, count = away[away.sum(1).argmax()], 1
    while nearest.max() >= near_max:
        nearest = np.minimum(nearest, away[nearest.argmax()])
        count += 1
    return count


def _best(pairs: Sequence[Numbers], near_max: float) -> Numbers:
    """The map that puts most of these pairs of tracks together."""
    random = np.random.default_rng(0)
    times = np.array([len(pair) for pair in pairs])
    drawn = np.argsort(random.random((DRAWN, len(pairs))), axis=1)[:, :OF_EACH]
    rows = (np.cumsum(times) - times)[drawn]
    rows += (random.random(drawn.shape) * times[drawn]).astype(int)
    all_places = np.concatenate(pairs)
    places = all_places[rows]
    floors = _both(places[..., :2], places[..., 3:5])
    together = _stay_batch(floors, all_places, times, near_max)
    finer = (
        _finer(floors[one], pairs, near_max) for one in np.argsort(together)[-FINER:]
    )
    return max(finer, key=itemgetter(1))[0]


def _stay_batch(
    floors: Numbers, all_places: Numbers, times: NDArray[np.intp], near_max: float
) -> NDArray[np.intp]:
    """Count pairs put together by each of many candidate floors in chunks,
    avoiding repeating pair concatenation and allocations 2,000 times."""
    here, there = all_places[:, :3], all_places[:, 3:]
    pair_idx = np.repeat(np.arange(len(times)), times)
    required = TOGETHER * times
    h_hom = np.concatenate([here[:, :2] - 0.5, np.ones((len(here), 1))], 1)
    t_hom = np.concatenate([there[:, :2] - 0.5, np.ones((len(there), 1))], 1)
    inv_h_size = 1.0 / here[:, 2]
    inv_t_size = 1.0 / there[:, 2]
    ratio_ht = (here[:, 2] / there[:, 2]) ** 2
    ratio_th = 1.0 / ratio_ht
    low, high = LARGER_MAX**-2, LARGER_MAX**2
    counts = np.empty(len(floors), np.intp)
    chunk = 128
    n_pairs = len(times)
    for start in range(0, len(floors), chunk):
        end = min(len(floors), start + chunk)
        f0 = floors[start:end, 0]
        f1 = floors[start:end, 1]
        # (B, P, 3) projections for forward and backward homographies.
        p_there = np.einsum("ij,bkj->bik", h_hom, f0)
        p_here = np.einsum("ij,bkj->bik", t_hom, f1)
        w0 = p_there[..., 2]
        w1 = p_here[..., 2]
        valid = (w0 > 0) & (w1 > 0)
        safe_w0 = np.where(valid, w0, 1.0)
        safe_w1 = np.where(valid, w1, 1.0)
        d0 = p_there[..., :2] / safe_w0[..., None] + 0.5 - there[:, :2]
        d1 = p_here[..., :2] / safe_w1[..., None] + 0.5 - here[:, :2]
        dist0 = np.hypot(d0[..., 0], d0[..., 1]) * inv_t_size
        dist1 = np.hypot(d1[..., 0], d1[..., 1]) * inv_h_size
        near = valid & (dist0 < near_max) & (dist1 < near_max)
        det0 = np.linalg.det(f0)[:, None]
        det1 = np.linalg.det(f1)[:, None]
        lg0 = (det0 / (safe_w0**3)) * ratio_ht
        lg1 = (det1 / (safe_w1**3)) * ratio_th
        near &= (lg0 > low) & (lg0 < high) & (lg1 > low) & (lg1 < high)
        for offset in range(end - start):
            counts[start + offset] = int(
                (np.bincount(pair_idx, near[offset], n_pairs) >= required).sum()
            )
    return counts


def _finer(
    floor: Numbers, pairs: Sequence[Numbers], near_max: float
) -> tuple[Numbers, int]:
    """A map that was made from a few places, made from all pairs of tracks it
    puts together, for as long as those become more, and how many they are."""
    places = np.concatenate(pairs)
    times = np.array([len(pair) for pair in pairs])
    weights = 1 / np.sqrt(np.repeat(times, times) * places[:, 2] * places[:, 5])
    stay, before = _stay(floor, pairs, near_max), 0
    while stay.sum() > before and stay.sum() >= OF_EACH:
        before = stay.sum()
        at = np.repeat(stay, times)
        finer = _both(places[at, :2], places[at, 3:5], weights[at])
        more = _stay(finer, pairs, near_max)
        if more.sum() >= before:
            floor, stay = finer, more
    return floor, int(stay.sum())


def _stay(
    floor: Numbers, pairs: Sequence[Numbers], near_max: float
) -> NDArray[np.bool_]:
    """Which of these pairs of tracks a map puts together."""
    places = np.concatenate(pairs)
    times = np.array([len(pair) for pair in pairs])
    here, there = places[:, :3], places[:, 3:]
    near = _apart(floor, here, there) < near_max
    near &= _possible(floor[0], here, there) & _possible(floor[1], there, here)
    pair = np.repeat(np.arange(len(pairs)), times)
    return np.bincount(pair, near, len(pairs)) >= TOGETHER * times


class _Walk:
    """Where a track is and was, and what it looks like on average."""

    def __init__(self) -> None:
        self.now = 0.0, 0.0, 0.0
        # Rows of from when, until when, and its middle and size on average.
        self.places: list[list[float]] = []
        self.look: Vectors | None = None
        self.infrared: bool | None = None
        self._looks = 0
        # Where it was first seen at the last place, and in how many pictures.
        self._came = 0.0, 0.0
        self._times = 0

    def at(self, moment: float, place: Place) -> None:
        left, top, right, bottom = place
        size = sqrt((right - left) * (bottom - top))
        x, y = middle = (left + right) / 2, (top + bottom) / 2
        self.now = x, y, size
        if self.places and hypot(x - self._came[0], y - self._came[1]) < MOVED * size:
            last = self.places[-1]
            last[1] = moment
            self._times += 1
            for index, number in enumerate(self.now, 2):
                last[index] += (number - last[index]) / self._times
        else:
            self.places.append([moment, moment, *self.now])
            self._came = middle
            self._times = 1

    def see(self, track: Track) -> None:
        if len(track.looks) != self._looks:
            self._looks = len(track.looks)
            self.look = np.concatenate(track.looks).mean(axis=0)
            self.infrared = track.infrared

    @property
    def walked(self) -> Walked | None:
        """What a floor can be found by, once it has pictures."""
        if self.look is None:
            return None
        return Walked(np.array(self.places), self.look, self.infrared)


@dataclass
class _Camera:
    # The last time it was compared, and who was there.
    time: int = -1
    here: list[Track] = field(default_factory=list)
    walks: dict[Track, _Walk] = field(default_factory=dict)
    gone: deque[Walked] = field(default_factory=lambda: deque(maxlen=KEPT))

    def walked(self) -> list[Walked]:
        here = (walk.walked for walk in self.walks.values())
        return [*self.gone, *(walked for walked in here if walked is not None)]


@dataclass
class _Pair:
    """Two tracks on two cameras: at which place of each they are, since when,
    how often that counted again, and what the last places said."""

    places: tuple[int, int]
    since: float
    rested: int = 0
    votes: deque[float] = field(default_factory=lambda: deque(maxlen=VOTES))

    def take(self, places: tuple[int, int], now: float, vote: float) -> None:
        if places != self.places:
            self.places, self.since, self.rested = places, now, 0
        elif self.votes:
            if self.rested == RESTED or now - self.since < RESTING * (self.rested + 1):
                return
            self.rested += 1
        self.votes.append(vote)


@dataclass
class _Shared:
    """What two cameras may both see."""

    # The map from the first picture to the second and the one back.
    floor: Numbers | None = None
    # What their tracks said when that was last looked for, and when it is
    # looked for next.
    found: Found | None = None
    next: float | None = None
    # Where both last showed the same tracks often enough to say how they hang
    # to each other: at night they may show too few.
    met: Numbers | None = None
    pairs: dict[tuple[Track, Track], _Pair] = field(default_factory=dict)


class Floors:
    """The floors that cameras share, two by two, found by themselves and `kept`
    from one run to the next: per two cameras the map from the first picture to
    the second and the one back, row after row."""

    def __init__(
        self,
        rules: FloorConfig,
        sources: Collection[str],
        kept: Mapping[str, Mapping[str, Sequence[float] | None]],
    ):
        self.rules = rules
        self._cameras = {source: _Camera() for source in sources}
        self._shared: dict[tuple[str, str], _Shared] = {}
        self._now = 0.0
        for first, second in combinations(sorted(self._cameras), 2):
            floor = kept.get(first, {}).get(second)
            self._shared[first, second] = _Shared(
                None if floor is None else np.array(floor).reshape(2, 3, 3)
            )

    def watch(
        self, source: str, moment: datetime, standing: Mapping[Track, Place]
    ) -> list[tuple[Track, Track]]:
        """The tracks that are the same individual as one on another camera,
        each with that one, once both cameras have shown the moment. `standing`
        is where the boxes on this camera are, as fractions of its picture."""
        camera = self._cameras[source]
        now = self._now = moment.timestamp()
        time = int(now / EVERY)
        if time == camera.time:
            return []
        camera.time, camera.here = time, list(standing)
        for track, place in standing.items():
            walk = camera.walks.setdefault(track, _Walk())
            walk.at(now, place)
            walk.see(track)
        for track, walk in list(camera.walks.items()):
            if now - walk.places[-1][1] > GONE:
                del camera.walks[track]
                if (walked := walk.walked) is not None:
                    camera.gone.append(walked)
        same = []
        for sources, shared in self._shared.items():
            first, second = (self._cameras[each] for each in sources)
            if source not in sources or first.time != second.time:
                continue
            if shared.next is None:
                shared.next = now + FINDING
            if shared.floor is not None and first.here and second.here:
                same += self._same(shared, shared.floor, first, second)
        return same

    def _same(
        self, shared: _Shared, floor: Numbers, first: _Camera, second: _Camera
    ) -> list[tuple[Track, Track]]:
        """Who are the same individual, by all that is known of every two."""
        for pair in list(shared.pairs):
            if pair[0] not in first.walks or pair[1] not in second.walks:
                del shared.pairs[pair]
        near_max = self.rules.near_max
        walks = [[each.walks[track] for track in each.here] for each in (first, second)]
        here, there = (np.array([walk.now for walk in side]) for side in walks)
        apart = _apart(floor, here[:, None], there[None])
        # The logarithm of how many times likelier it is of one individual than
        # of two to be so far apart.
        votes = np.maximum(2 * (1 - (apart / near_max) ** 2), -AGAINST)
        votes[(votes > 0) & (_doubtful(apart, near_max))] = 0
        sure = np.full(apart.shape, -np.inf)
        for row, one in enumerate(walks[0]):
            for column, other in enumerate(walks[1]):
                tracks = first.here[row], second.here[column]
                places = len(one.places), len(other.places)
                pair = shared.pairs.get(tracks)
                if pair is None:
                    if apart[row, column] >= 3 * near_max:
                        continue
                    pair = shared.pairs[tracks] = _Pair(places, self._now)
                pair.take(places, self._now, votes[row, column])
                sure[row, column] = sum(pair.votes)
        if shared.found is not None:
            sure += shared.found.alike(*walks)
        # As sure of these two as of nobody else that either may be.
        same = sure - np.maximum(_most_other(sure), 0) >= self.rules.sure_min
        return [
            (first.here[row], second.here[column]) for row, column in np.argwhere(same)
        ]

    def places(self) -> dict[str, Numbers]:
        """Where the tracks of each camera were, the last ones last, in rows of
        a middle and size."""
        return {
            source: np.concatenate(
                [np.empty((0, 3)), *(one.places[:, 2:] for one in camera.walked())]
            )
            for source, camera in self._cameras.items()
        }

    def met(self) -> dict[tuple[str, str], Numbers]:
        """Where every two cameras that share a floor showed the same tracks,
        the clearest first, in rows of a middle and size in the picture of
        each."""
        return {
            sources: shared.met
            for sources, shared in self._shared.items()
            if shared.met is not None
        }

    @property
    def waiting(self) -> bool:
        """Whether a floor is to be looked for now."""
        return any(
            shared.next is not None and self._now >= shared.next
            for shared in self._shared.values()
        )

    def due(self) -> tuple[tuple[str, str], Callable[[], Found | None]] | None:
        """Two cameras whose floor is to be looked for now, and how, which
        takes up to a few seconds."""
        for sources, shared in self._shared.items():
            if shared.next is None or self._now < shared.next:
                continue
            shared.next = self._now + FINDING
            here, there = (self._cameras[source].walked() for source in sources)
            return sources, partial(
                find, here, there, self.rules.near_max, shared.floor
            )
        return None

    def learn(
        self, sources: tuple[str, str], found: Found | None
    ) -> tuple[str, str, list[float] | None] | None:
        """Take in what came of looking for a floor; what to keep of it from
        now on, where that is something else."""
        shared = self._shared[sources]
        if found is None:
            return None
        shared.found, before, shared.floor = found, shared.floor, found.floor
        if found.floor is None or len(found.met) >= PLACES_MIN:
            shared.met = None if found.floor is None else found.met
        if found.floor is before:
            return None
        if before is None or found.floor is None:
            logger.info(
                "Cameras %s and %s %s",
                *sources,
                "see the same floor" if before is None else "no longer see one floor",
            )
        kept = None if found.floor is None else found.floor.ravel().tolist()
        return *sources, kept


def _doubtful(apart: Numbers, near_max: float) -> NDArray[np.bool_]:
    """Where someone else is about as near whose own place in the other picture
    is empty: that camera may miss the one that is there, and show the other."""

    def one_way(apart: Numbers) -> NDArray[np.bool_]:
        alone = np.where(_least_other(apart) > near_max, apart, np.inf)
        return _least_other(alone.T).T < apart + RIVAL

    return one_way(apart) | one_way(apart.T).T


def _most_other(numbers: Numbers) -> Numbers:
    """For each number the most of the others in its row and in its column."""
    return -np.minimum(_least_other(-numbers), _least_other(-numbers.T).T)


def _least_other(numbers: Numbers) -> Numbers:
    """For each number the least of the others in its row."""
    padded = np.pad(numbers, ((0, 0), (0, 1)), constant_values=np.inf)
    least = np.sort(padded, axis=1)[:, :2]
    first = np.argmin(numbers, axis=1)[:, None] == np.arange(numbers.shape[1])
    return np.where(first, least[:, 1:], least[:, :1])
