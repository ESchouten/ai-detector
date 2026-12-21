"""Find which tracks of two cameras show the same individual, by where they
walk.

Individuals of one kind are about as high, so the middles of their boxes lie
on one plane above the floor, and eight numbers say where a point of a plane
that one camera sees is in the picture of another. Two cameras that see the
same floor see the same individuals there at the same moment, and one such map
fits where they are. It is found from the tracks alone. Maps are drawn from
pairs of tracks that walked at the same time, and each is judged by the pairs
that it keeps together for as long as both are seen: the right one does so for
everyone who crosses the shared floor, while a wrong one fits a pair here and
there by chance, and about as well as any other wrong one. How well those do
is seen from the pairs that the best map leaves. Two tracks that stay
together, step after step, show the same individual.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property, partial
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
# The last steps on two cameras are kept, and their floor is looked for when
# there are this many, and again when there are twice as many as the time
# before or, at most, so many more; once it is found, all that are kept.
STEPS_MIN = 400
STEPS_MORE = 2000
STEPS_MAX = 6000
# Two tracks can say something of a floor when each took so many steps while
# the other was seen, and the two together so many.
WALKED = 2
WALKED_TOGETHER = 6
# Two tracks stay together when they are at the same place in this share of
# those steps.
STAYED = 0.7
# The maps drawn, from how many places of each of two pairs of tracks, and how
# many of the best are made finer.
DRAWN = 1000
OF_EACH = 4
REFINED = 12
# The right map keeps so many pairs of tracks together, and for this many
# times the steps of the best map for any others. In made-up barns the best of
# two cameras that shared no floor had at most 3 times those, 3.7 when cows
# set off in two lanes at the same moments and as fast, and that of two that
# did share one 4 to 100 times.
PAIRS_MIN = 8
LEAD = 4


@dataclass(frozen=True)
class Step:
    """A step on the first (0) or the second (1) of two cameras: by which
    track, where to, and where each track on the other camera was then, in
    rows of a number and a place."""

    side: int
    number: int
    place: Point
    others: Numbers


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
    """Where points of one picture are in the other, by one map or by one for
    each; nowhere for one that the other camera has behind it."""
    whole = np.concatenate([points - 0.5, np.ones((len(points), 1))], 1)
    there = np.einsum("...ij,...j->...i", floor, whole)
    depth = np.where(there[:, 2:] > 0, there[:, 2:], np.nan)
    return there[:, :2] / depth + 0.5


def find(
    steps: Sequence[Step], near_max: float, known: Numbers | None = None
) -> Numbers | None:
    """The map from the first camera's picture to the second's and the one
    back, going by the steps on both. The ones `known` are tried too. None
    when the two share no floor."""
    walks = _walks(steps)
    # Two tracks that no map of their own keeps together never are.
    own = walks.begins[:, None] + (
        np.linspace(0, 1, 2 * OF_EACH) * (walks.count[:, None] - 1)
    ).round().astype(int)
    floor = _both(walks.here[own], walks.there[own])[:, walks.pair]
    walks = walks.only(walks.together(floor, near_max) > 0)
    pairs = len(walks.count)
    if pairs < PAIRS_MIN:
        return None
    random = np.random.default_rng(0)
    one = random.integers(pairs, size=DRAWN)
    two = np.stack([one, (one + random.integers(1, pairs, DRAWN)) % pairs], 1)
    part = (np.arange(OF_EACH) + random.random((DRAWN, 2, OF_EACH))) / OF_EACH
    drawn = walks.begins[two, None] + (part * walks.count[two, None]).astype(int)
    drawn = drawn.reshape(DRAWN, -1)
    floors = list(_both(walks.here[drawn], walks.there[drawn]).swapaxes(0, 1))
    if known is not None:
        floors.append(known)
    together = np.array([walks.together(floor, near_max) for floor in floors])

    def best(of: NDArray[np.bool_]) -> tuple[Numbers, NDArray[np.integer]]:
        """The map that keeps these pairs together for the most steps, and for
        how many each."""
        finest = floors[0], np.zeros(pairs, int)
        for one in np.argsort((together * of).sum(axis=1))[-REFINED:]:
            floor, stayed = floors[one], together[one] * of
            # Drawn from a few places, it is better made from all it fits.
            while stayed.any():
                rows = (stayed > 0)[walks.pair]
                finer = _both(walks.here[rows], walks.there[rows])
                more = walks.together(finer, near_max) * of
                if more.sum() <= stayed.sum():
                    break
                floor, stayed = finer, more
            if stayed.sum() > finest[1].sum():
                finest = floor, stayed
        return finest

    floor, stayed = best(np.ones(pairs, bool))
    _, chance = best(stayed == 0)
    if np.count_nonzero(stayed) < PAIRS_MIN or stayed.sum() < LEAD * chance.sum():
        return None
    return floor


@dataclass(frozen=True)
class _Walks:
    """Two by two, the tracks that two cameras showed at the same time: where
    the two were at each step that either took, in the first picture and in the
    second, and which pair they are, one pair after another."""

    here: Numbers
    there: Numbers
    pair: NDArray[np.integer]

    @cached_property
    def count(self) -> NDArray[np.integer]:
        return np.bincount(self.pair)

    @cached_property
    def begins(self) -> NDArray[np.integer]:
        return np.cumsum(self.count) - self.count

    def only(self, pairs: NDArray[np.bool_]) -> _Walks:
        rows = pairs[self.pair]
        number = np.cumsum(pairs) - 1
        return _Walks(self.here[rows], self.there[rows], number[self.pair[rows]])

    def together(self, floor: Numbers, near_max: float) -> NDArray[np.integer]:
        """At how many steps the two of each pair were at one place, if they
        stayed together."""
        near = _apart(floor, self.here, self.there) < near_max
        times = np.bincount(self.pair[near], minlength=len(self.count))
        return np.where(times >= STAYED * self.count, times, 0)


def _walks(steps: Sequence[Step]) -> _Walks:
    """Those that both walked."""
    others = np.concatenate([step.others for step in steps])
    at = np.repeat(np.arange(len(steps)), [len(step.others) for step in steps])
    first = np.array([step.side == 0 for step in steps])[at]
    place = np.array([step.place for step in steps])[at]
    number = np.array([step.number for step in steps])[at]
    here = np.where(first[:, None], place, others[:, 1:])
    there = np.where(first[:, None], others[:, 1:], place)
    two = np.where(first, [number, others[:, 0]], [others[:, 0], number])
    order = np.lexsort(two)
    two, first = two[:, order], first[order]
    pair = np.cumsum(np.diff(two, axis=1, prepend=two[:, :1]).any(axis=0))
    each = np.stack([np.bincount(pair, first), np.bincount(pair, ~first)])
    walked = (each.min(axis=0) >= WALKED) & (each.sum(axis=0) >= WALKED_TOGETHER)
    return _Walks(here[order], there[order], pair).only(walked)


def _both(here: Numbers, there: Numbers) -> Numbers:
    return np.stack([fitted(here, there), fitted(there, here)])


def _apart(floor: Numbers, here: Numbers, there: Numbers) -> Numbers:
    """How far two places are from being one, in the picture where that is
    furthest: what is far from a camera is close together in its picture."""
    return np.maximum(
        np.linalg.norm(mapped(floor[0], here) - there, axis=1),
        np.linalg.norm(mapped(floor[1], there) - here, axis=1),
    )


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


@dataclass
class _Shared[T: Hashable]:
    """What two cameras may both see."""

    # The map from the first picture to the second and the one back, and the
    # number of steps at which it is looked for next.
    floor: Numbers | None = None
    next: int = STEPS_MIN
    # The last steps on the two, and how many there were in all.
    steps: deque[Step] = field(default_factory=lambda: deque(maxlen=STEPS_MAX))
    taken: int = 0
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
            self._shared[first, second] = (
                _Shared()
                if floor is None
                else _Shared(np.array(floor).reshape(2, 3, 3), STEPS_MAX)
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
            if source not in sources:
                continue
            side = sources.index(source)
            shared.waiting += [(now, side, track, standing[track]) for track in stepped]
            cameras = [self._cameras[each] for each in sources]
            shown = min(camera.seen for camera in cameras)
            while shared.waiting and (
                shared.waiting[0][0] <= shown
                or (now - shared.waiting[0][0]).total_seconds() > GONE
            ):
                pair = self._take(shared, cameras, *shared.waiting.popleft())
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
        return stepped

    def _take(
        self,
        shared: _Shared[T],
        cameras: Sequence[_Camera[T]],
        moment: datetime,
        side: int,
        track: T,
        place: Point,
    ) -> tuple[T, T] | None:
        """Take in a step now that the other camera has shown the moment, if
        it has, and who has stayed together with the track until then."""
        walker, other = cameras[side].walkers.get(track), cameras[1 - side]
        apart_max = self.rules.apart_max
        if walker is None or (moment - other.seen).total_seconds() > apart_max:
            return None
        there = {
            track: (one.number, *one.at(moment))
            for track, one in other.walkers.items()
            if (moment - one.seen).total_seconds() <= apart_max
        }
        others = np.array(list(there.values()), np.float32).reshape(-1, 3)
        shared.steps.append(Step(side, walker.number, place, others))
        shared.taken += 1
        if shared.floor is None or not there:
            return None
        for pair in list(shared.together):
            if any(pair[end] not in cameras[end].walkers for end in (0, 1)):
                del shared.together[pair]
        floor = shared.floor if side == 0 else shared.floor[::-1]
        apart = _apart(floor, np.array([place]), others[:, 1:])
        return self._together(shared, side, track, dict(zip(there, apart, strict=True)))

    def _together(
        self, shared: _Shared[T], side: int, track: T, apart: Mapping[T, float]
    ) -> tuple[T, T] | None:
        """Count who was where a track stepped to; the one that has stayed
        with it for enough steps more than anyone else stayed with either."""
        together = shared.together
        counts = {}
        for other, away in apart.items():
            pair = (track, other) if side == 0 else (other, track)
            if away < self.rules.near_max:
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
        takes up to a few seconds."""
        for sources, shared in self._shared.items():
            if shared.taken < shared.next:
                continue
            more = STEPS_MORE if shared.floor is None else STEPS_MAX
            shared.next = shared.taken + min(shared.taken, more)
            steps = tuple(shared.steps)
            return sources, partial(find, steps, self.rules.near_max, shared.floor)
        return None

    def learn(
        self, sources: tuple[str, str], floor: Numbers | None
    ) -> tuple[str, str, Floor | None] | None:
        """Take in what came of looking for a floor; what to keep of it, if
        that is news. One that is known only goes when as many steps as are
        kept say so: a camera may have been turned, and what was seen before
        that says nothing of the floor it sees now."""
        shared = self._shared[sources]
        if floor is None and (shared.floor is None or len(shared.steps) < STEPS_MAX):
            return None
        if (floor is None) != (shared.floor is None):
            logger.info(
                "Cameras %s and %s %s the same floor",
                *map(camera_id, sources),
                "no longer see" if floor is None else "see",
            )
        if floor is None:
            self._shared[sources] = _Shared()
        shared.floor = floor
        first, second = map(source_key, sources)
        return first, second, None if floor is None else floor.ravel().tolist()
