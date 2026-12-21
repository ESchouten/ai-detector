"""Find which tracks of two cameras show the same individual, by where they
walk.

Individuals of one kind are about as high, so the middles of their boxes lie
on one plane above the floor, and eight numbers say where a point of a plane
that one camera sees is in the picture of another. Two cameras that see the
same floor see the same individuals there at the same moment, and one such map
fits where they are. It is found from the tracks alone. Maps are drawn from
pairs of tracks that walked at the same time, and those that fit best are
judged by what they explain: whoever steps to a place where the other camera
sees individuals too must be there in its picture, in one track that stays
with it for as long as both are seen. Two tracks that stay together, step
after step, show the same individual.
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
# The last steps on two cameras are kept, and their floor is looked for when
# there are this many, and again when there are twice as many as the time
# before or all that are kept are new.
STEPS_MIN = 400
STEPS_MAX = 2000
# The maps drawn, how many places of each of two pairs of tracks one is drawn
# from, the most places they are tried on, and how many are judged.
DRAWN = 600
OF_EACH = 4
TRIED = 4000
JUDGED = 8
# A camera sees individuals at a place when so many steps were taken there.
STEPPED = 3
# Two tracks stay together when they are at the same place in this share of
# the steps that both are seen at.
STAYED = 0.7
# The share of the steps a map must explain, as each of the two cameras sees
# it, and of how many at least. In made-up barns it was at most 0.1 for two
# cameras that shared no floor, 0.33 for two lanes on which cows set off at
# the same moments, and 0.4 to 0.9 for two that did share one.
EXPLAINED = 0.35
EXPLAINED_OF = 20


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
    """Where points of one picture are in the other; nowhere for one that the
    other camera has behind it."""
    there = np.concatenate([points - 0.5, np.ones((len(points), 1))], 1) @ floor.T
    depth = np.where(there[:, 2:] > 0, there[:, 2:], np.nan)
    return there[:, :2] / depth + 0.5


def find(
    steps: Sequence[Step], near_max: float, known: Numbers | None = None
) -> Numbers | None:
    """The map from the first camera's picture to the second's and the one
    back, going by the steps on both. The ones `known` are tried too. None
    when the two share no floor."""
    side = np.array([step.side for step in steps])
    place = np.array([step.place for step in steps])
    # A row for every track that the other camera saw at a step: which step,
    # where the two were in the first picture and the second, and which two.
    others = np.concatenate([step.others for step in steps])
    at = np.repeat(np.arange(len(steps)), [len(step.others) for step in steps])
    number = np.array([step.number for step in steps])[at]
    first = side[at] == 0
    here = np.where(first[:, None], place[at], others[:, 1:])
    there = np.where(first[:, None], others[:, 1:], place[at])
    pair = np.where(first, [number, others[:, 0]], [others[:, 0], number])
    _, pair = np.unique(pair, axis=1, return_inverse=True)
    pair = pair.reshape(-1)

    def explained(floor: Numbers) -> float:
        seen = np.zeros(len(steps), bool)
        for one in (0, 1):
            on, theirs = side == one, place[side != one]
            away = mapped(floor[one], place[on])[:, None] - theirs
            near = np.linalg.norm(away, axis=2) < near_max
            seen[on] = np.count_nonzero(near, axis=1) >= STEPPED
        together = seen[at] & (_apart(floor, here, there) < near_max)
        times = np.bincount(pair[together], minlength=pair.max() + 1)
        both = np.bincount(pair[seen[at]], minlength=pair.max() + 1)
        stayed = times >= np.maximum(OF_EACH, STAYED * both)
        found = np.zeros(len(steps), bool)
        found[at[together & stayed[pair]]] = True
        return min(
            np.count_nonzero(found & (side == one))
            / max(EXPLAINED_OF, np.count_nonzero(seen & (side == one)))
            for one in (0, 1)
        )

    floors = _fitting(here, there, pair, first, near_max, known)
    best = max(floors, key=explained, default=None)
    return None if best is None or explained(best) < EXPLAINED else best


def _fitting(
    here: Numbers,
    there: Numbers,
    pair: NDArray[np.integer],
    first: NDArray[np.bool_],
    near_max: float,
    known: Numbers | None,
) -> list[Numbers]:
    """The maps that put the most pairs of places together, going by the
    tracks that walked at the same time."""
    walked = [
        rows
        for rows in np.split(
            np.argsort(pair, kind="stable"), np.cumsum(np.bincount(pair))[:-1]
        )
        if 2 * min(np.count_nonzero(first[rows]), np.count_nonzero(~first[rows]))
        >= OF_EACH
    ]
    if len(walked) < 2:
        return []
    random = np.random.default_rng(0)
    drawn = np.array(
        [
            np.concatenate(
                [random.choice(walked[of], OF_EACH, replace=False) for of in two]
            )
            for two in random.integers(len(walked), size=(DRAWN, 2))
        ]
    )
    floors = np.stack(_both(here[drawn], there[drawn]), 1)
    if known is not None:
        floors = np.concatenate([floors, known[None]])
    rows = np.concatenate(walked)
    if len(rows) > TRIED:
        rows = random.choice(rows, TRIED, replace=False)
    here, there = here[rows], there[rows]
    fits = [_apart(floor, here, there) < near_max for floor in floors]
    fitting = []
    for fit in sorted(fits, key=np.count_nonzero)[-JUDGED:]:
        # Drawn from a few places, it fits more once it is made from all those.
        while np.count_nonzero(fit) >= OF_EACH:
            floor = np.stack(_both(here[fit], there[fit]))
            more = _apart(floor, here, there) < near_max
            if np.count_nonzero(more) <= np.count_nonzero(fit):
                fitting.append(floor)
                break
            fit = more
    return fitting


def _both(here: Numbers, there: Numbers) -> tuple[Numbers, Numbers]:
    return fitted(here, there), fitted(there, here)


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
        takes up to a second."""
        for sources, shared in self._shared.items():
            if shared.taken < shared.next:
                continue
            shared.next = min(2 * shared.taken, shared.taken + STEPS_MAX)
            steps = tuple(shared.steps)
            return sources, partial(find, steps, self.rules.near_max, shared.floor)
        return None

    def learn(
        self, sources: tuple[str, str], floor: Numbers | None
    ) -> tuple[str, str, Floor | None] | None:
        """Take in what came of looking for a floor; what to keep of it, if
        that is news. One that is known only goes when as many steps as are
        kept say so: a camera may have been turned."""
        shared = self._shared[sources]
        if floor is None and (shared.floor is None or len(shared.steps) < STEPS_MAX):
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
