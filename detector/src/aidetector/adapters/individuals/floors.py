"""Find which tracks of two cameras show the same individual, by where they
walk.

Individuals of one kind are about as high, so the middles of their boxes lie
on one plane above the floor, and eight numbers say where a point of a plane
that one camera sees is in the picture of another. Two cameras that see the
same floor see the same individuals take their steps there at the same moment,
and one such map fits those steps. It is found from the tracks alone: maps are
drawn from pairs of tracks that walked at the same time, and the one that fits
the most steps is it, unless steps taken seconds apart fit one about as well.
Two tracks that then stay together, step after step, show the same individual.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from itertools import combinations
from math import hypot

import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.records import Floor
from aidetector.application.ports import camera_id, source_key
from aidetector.configuration import CamerasConfig

Point = tuple[float, float]
Numbers = NDArray[np.floating]

logger = logging.getLogger(__name__)
# Seconds out of sight after which a track is begun anew.
GONE = 2.0
# The last steps on each camera are kept, and a map is looked for when there
# are this many, and again when there are twice as many as the time before or
# all that are kept are new.
STEPS_MIN = 100
STEPS_MAX = 2000
# Steps this many seconds apart say how many fit a map by chance. Individuals
# often walk at the same times of the day, so that is more than it seems.
APART = (-20.0, -10.0, 10.0, 20.0)
# How many times as many steps must fit as by chance, and of how many pairs of
# tracks at least. In made-up barns with 6 to 40 cows, cameras that shared a
# floor had 2.5 to 70 times as many within 20 minutes and others at most 1.8.
CONTRAST = 3
PAIRS_MIN = 10
# The maps drawn, how many steps of each of two pairs of tracks one is drawn
# from, and the most steps they are tried on.
DRAWN = 600
OF_EACH = 4
TRIED = 4000


def fitted(here: Numbers, there: Numbers) -> Numbers:
    """The map that best takes the points `here` to those `there`, for each of
    a stack of them. Where the points say nothing, as beside a straight
    walkway, it changes as little as it can."""
    x, y = np.moveaxis(here - 0.5, -1, 0)
    u, v = np.moveaxis(there - 0.5, -1, 0)
    one, none = np.ones_like(x), np.zeros_like(x)
    rows = np.concatenate(
        [
            np.stack([x, y, one, none, none, none, -u * x, -u * y], -1),
            np.stack([none, none, none, x, y, one, -v * x, -v * y], -1),
        ],
        -2,
    )
    across = np.swapaxes(rows, -1, -2)
    square = across @ rows + 1e-6 * rows.shape[-2] * np.eye(8)
    numbers = np.linalg.solve(square, across @ np.concatenate([u, v], -1)[..., None])
    whole = np.concatenate([numbers[..., 0], np.ones((*x.shape[:-1], 1))], -1)
    return whole.reshape(*x.shape[:-1], 3, 3)


def mapped(floor: Numbers, points: Numbers) -> Numbers:
    """Where points of one picture are in the other; nowhere for one that the
    other camera has behind it."""
    there = np.concatenate([points - 0.5, np.ones((len(points), 1))], 1) @ floor.T
    depth = np.where(there[:, 2:] > 0, there[:, 2:], np.nan)
    return there[:, :2] / depth + 0.5


def find(
    first: Numbers, second: Numbers, rules: CamerasConfig, known: Numbers | None = None
) -> Numbers | None:
    """The map from the first camera's picture to the second's and the one
    back, going by the steps on each: rows of a time, a track and where it
    stepped to. The ones `known` are tried too. None when the two share no
    floor."""
    random = np.random.default_rng(0)
    floor, steps, pairs = _best(first, second, rules, random, known)
    if pairs < PAIRS_MIN:
        return None
    by_chance = max(
        _best(first, second + (apart, 0, 0, 0), rules, random)[1] for apart in APART
    )
    return floor if steps >= CONTRAST * by_chance else None


def _best(
    first: Numbers,
    second: Numbers,
    rules: CamerasConfig,
    random: np.random.Generator,
    known: Numbers | None = None,
) -> tuple[Numbers | None, int, int]:
    """The maps that fit the most of the steps that were taken together, how
    many those are and of how many pairs of tracks."""
    together = np.abs(first[:, :1] - second[:, 0]) <= rules.apart_max
    steps = np.argwhere(together)
    if len(steps) > TRIED:
        steps = random.choice(steps, TRIED, replace=False)
    here, there = first[steps[:, 0], 2:], second[steps[:, 1], 2:]
    tracks = np.stack([first[steps[:, 0], 1], second[steps[:, 1], 1]], 1)
    _, pair, counts = np.unique(tracks, axis=0, return_inverse=True, return_counts=True)
    pair = pair.reshape(-1)
    of_pair = np.split(np.argsort(pair, kind="stable"), np.cumsum(counts)[:-1])
    walked = [of for of in of_pair if len(of) >= OF_EACH]
    if len(walked) < 2:
        return known, 0, 0
    drawn = np.array(
        [
            np.concatenate(
                [random.choice(walked[of], OF_EACH, replace=False) for of in two]
            )
            for two in random.integers(len(walked), size=(DRAWN, 2))
        ]
    )
    floors = [*([] if known is None else known[:1]), *fitted(here[drawn], there[drawn])]

    def fit(floor: Numbers) -> NDArray[np.bool_]:
        away = np.linalg.norm(mapped(floor, here) - there, axis=1)
        return away < rules.near_max

    fits = [fit(floor) for floor in floors]
    best = max(fits, key=np.count_nonzero)
    # Drawn from a few steps, it fits more once it is made from all of those.
    while np.count_nonzero(best) >= OF_EACH:
        more = fit(fitted(here[best], there[best]))
        if np.count_nonzero(more) <= np.count_nonzero(best):
            break
        best = more
    if not best.any():
        return known, 0, 0
    both = np.stack([fitted(here[best], there[best]), fitted(there[best], here[best])])
    return both, int(np.count_nonzero(best)), len(np.unique(pair[best]))


@dataclass
class _Walker:
    """A track of one camera: its number, where it was in the last two
    pictures it is in, and where it took its last step."""

    number: int
    seen: datetime
    place: Point
    before: tuple[datetime, Point]
    stepped: Point

    def at(self, moment: datetime) -> Point:
        """Where it was at a moment that is about now."""
        then, there = self.before
        apart = (self.seen - then).total_seconds()
        since = (moment - then).total_seconds()
        if apart <= 0 or since >= apart:
            return self.place
        x, y = there
        share = max(0.0, since / apart)
        return x + (self.place[0] - x) * share, y + (self.place[1] - y) * share


@dataclass
class _Camera[T: Hashable]:
    walkers: dict[T, _Walker] = field(default_factory=dict)
    seen: datetime = datetime.min
    # Its last steps: a time in seconds, the track's number and the place.
    steps: deque[tuple[float, int, float, float]] = field(
        default_factory=lambda: deque(maxlen=STEPS_MAX)
    )
    taken: int = 0


@dataclass
class _Shared[T: Hashable]:
    """What two cameras may both see."""

    # The map from the first picture to the second, and the one back.
    floor: Numbers | None = None
    # How many steps there were when it was last looked for.
    looked: int = 0
    # The steps taken since the other camera's last picture: when, on which
    # of the two, by whom and where to.
    waiting: deque[tuple[datetime, int, T, Point]] = field(default_factory=deque)
    # In how many of their last steps, without a break, two tracks were at the
    # same place.
    together: dict[tuple[T, T], int] = field(default_factory=dict)


class Floors[T: Hashable]:
    """The floors that the cameras of one detector share, two by two, found
    by themselves and `kept` from one run to the next, under the hashed names
    of the two: a camera's address can hold its password."""

    def __init__(
        self,
        rules: CamerasConfig,
        sources: Collection[str],
        kept: Mapping[str, Mapping[str, Floor | None]],
    ):
        self.rules = rules
        self._cameras: dict[str, _Camera[T]] = {source: _Camera() for source in sources}
        self._shared: dict[tuple[str, str], _Shared[T]] = {}
        self._numbers = 0
        for first, second in combinations(sorted(self._cameras), 2):
            floor = kept.get(source_key(first), {}).get(source_key(second))
            self._shared[first, second] = _Shared(
                None if floor is None else np.array(floor).reshape(2, 3, 3)
            )

    def watch(
        self, source: str, now: datetime, standing: Mapping[T, Point]
    ) -> list[tuple[T, T]]:
        """The tracks that have stayed together with one on another camera,
        each with that one, once both cameras have shown it. `standing` is
        where the middles of the boxes on this camera are, as fractions of its
        picture."""
        stepped = self._stepped(self._cameras[source], now, standing)
        pairs = []
        for sources, shared in self._shared.items():
            if source not in sources or shared.floor is None:
                continue
            side = sources.index(source)
            shared.waiting += [(now, side, track, standing[track]) for track in stepped]
            cameras = [self._cameras[each] for each in sources]
            shown = min(camera.seen for camera in cameras)
            while shared.waiting and (
                shared.waiting[0][0] <= shown
                or (now - shared.waiting[0][0]).total_seconds() > GONE
            ):
                pair = self._together(shared, cameras, *shared.waiting.popleft())
                if pair is not None:
                    pairs.append(pair)
        return pairs

    def _stepped(
        self, camera: _Camera[T], now: datetime, standing: Mapping[T, Point]
    ) -> list[T]:
        """The tracks that have gone on a step since their last."""
        camera.seen = now
        walkers = camera.walkers
        for track, walker in list(walkers.items()):
            if (now - walker.seen).total_seconds() > GONE:
                del walkers[track]
        stepped = []
        for track, place in standing.items():
            walker = walkers.get(track)
            if walker is None:
                # Where it is first seen it has not stepped to.
                self._numbers += 1
                walkers[track] = _Walker(self._numbers, now, place, (now, place), place)
                continue
            walker.before = walker.seen, walker.place
            walker.seen, walker.place = now, place
            x, y = walker.stepped
            if hypot(place[0] - x, place[1] - y) >= self.rules.stepped_min:
                walker.stepped = place
                stepped.append(track)
                camera.steps.append((now.timestamp(), walker.number, *place))
                camera.taken += 1
        return stepped

    def _together(
        self,
        shared: _Shared[T],
        cameras: Sequence[_Camera[T]],
        moment: datetime,
        side: int,
        track: T,
        place: Point,
    ) -> tuple[T, T] | None:
        """Count who was where a track stepped to; the one that has stayed
        with it for enough steps more than anyone else stayed with either."""
        together, there = shared.together, cameras[1 - side].walkers
        for pair in list(together):
            if any(pair[end] not in cameras[end].walkers for end in (0, 1)):
                del together[pair]
        places = {
            other: walker.at(moment)
            for other, walker in there.items()
            if (moment - walker.seen).total_seconds() <= self.rules.apart_max
        }
        if not places or track not in cameras[side].walkers:
            return None
        assert shared.floor is not None
        floor, back = shared.floor if side == 0 else shared.floor[::-1]
        mine, theirs = np.array([place]), np.array(list(places.values()))
        # As each camera sees it: far from one, a pace is small in its picture.
        away = np.maximum(
            np.linalg.norm(mapped(floor, mine) - theirs, axis=1),
            np.linalg.norm(mapped(back, theirs) - mine, axis=1),
        )
        counts = {}
        for other, near in zip(places, away < self.rules.near_max, strict=True):
            pair = (track, other) if side == 0 else (other, track)
            if near:
                counts[pair] = together[pair] = together.get(pair, 0) + 1
            else:
                together.pop(pair, None)
        if not counts:
            return None
        likeliest = max(counts, key=counts.__getitem__)
        rivals = [
            count
            for pair, count in together.items()
            if pair != likeliest
            and (pair[0] == likeliest[0] or pair[1] == likeliest[1])
        ]
        if counts[likeliest] - max(rivals, default=0) < self.rules.together_min:
            return None
        return likeliest

    def due(self) -> tuple[tuple[str, str], Callable[[], Numbers | None]] | None:
        """Two cameras whose floor is to be looked for now, and how, which
        takes up to half a second."""
        for sources, shared in self._shared.items():
            first, second = (self._cameras[source] for source in sources)
            taken = min(first.taken, second.taken)
            if taken < max(
                STEPS_MIN, min(2 * shared.looked, shared.looked + STEPS_MAX)
            ):
                continue
            shared.looked = taken
            steps = np.array(first.steps), np.array(second.steps)
            return sources, partial(find, *steps, self.rules, shared.floor)
        return None

    def learn(
        self, sources: tuple[str, str], floor: Numbers | None
    ) -> tuple[str, str, Floor | None] | None:
        """Take in what came of looking for a floor; what to keep of it, if
        that is news. One that is known only goes when as many steps as are
        kept say so: a camera may have been turned."""
        shared = self._shared[sources]
        if floor is None and (shared.floor is None or shared.looked < STEPS_MAX):
            return None
        if (floor is None) != (shared.floor is None):
            logger.info(
                "Cameras %s and %s %s the same floor",
                *map(camera_id, sources),
                "no longer see" if floor is None else "see",
            )
        shared.floor = floor
        first, second = map(source_key, sources)
        return first, second, None if floor is None else floor.ravel().tolist()
