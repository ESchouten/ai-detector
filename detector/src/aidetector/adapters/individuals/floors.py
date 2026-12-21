"""Give a track the name its individual has on another camera.

Two cameras that see the same piece of floor see the same individuals walk
there. An individual stands under the middle of its box's lower edge, each
picture is laid out in cells, and a track has taken a step each time it has
gone on far enough. A step is counted in the cell it was taken into, and with
it each step a track of the other camera took within a moment of it, and each
it took a while apart. A cell of one camera and a cell of the other lie on
the same floor when the steps into them are taken together time and again,
and far more often than that while apart: individuals that only walk at the
same times of the day step as often apart as together. Two tracks that have
walked in step on that floor, with nobody else of either camera there, show
the same individual.
"""

from __future__ import annotations

import logging
from collections import Counter, deque
from collections.abc import Collection, Hashable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations
from math import hypot

from aidetector.adapters.individuals.records import Floor
from aidetector.application.ports import camera_id, source_key
from aidetector.configuration import CamerasConfig

Point = tuple[float, float]

logger = logging.getLogger(__name__)
# A longer gap in pictures or track observations breaks continuity.
WATCHED = 2.0
# Seconds of pictures between two times the cells on the same floor are worked
# out from the counts, and between two times the counts are kept.
RECKONED = 60.0


class SharedFloor[T: Hashable]:
    """What is counted of the floor two cameras both see, and the tracks of
    the two that walk in step on it. The cameras are its sides 0 and 1."""

    def __init__(self, rules: CamerasConfig, kept: Floor | None = None):
        self.rules = rules
        cells = rules.columns * rules.rows
        if kept is None or (kept.columns, kept.rows) != (rules.columns, rules.rows):
            kept = Floor(
                columns=rules.columns,
                rows=rules.rows,
                first=[0] * cells,
                second=[0] * cells,
            )
        self._steps = (list(kept.first), list(kept.second))
        # Per cell of side 0 and cell of side 1.
        self._together = Counter({(a, b): count for a, b, count in kept.together})
        self._apart = Counter({(a, b): count for a, b, count in kept.apart})
        # Each side's latest steps as time, cell and track, when it was last
        # seen, and the cell each of its tracks stands in.
        self._taken: tuple[deque[tuple[datetime, int, T]], ...] = (
            deque(),
            deque(),
        )
        self._seen = [datetime.min, datetime.min]
        self._standing: list[Mapping[T, int]] = [{}, {}]
        # Per track of side 0 and track of side 1, when each took a step
        # together with the other.
        self._walking: dict[tuple[T, T], tuple[set[datetime], set[datetime]]] = {}
        # Per side and cell, the other side's cells on the same floor, and
        # when that was worked out.
        self._same: tuple[dict[int, set[int]], dict[int, set[int]]] = ({}, {})
        self._reckoned = datetime.min
        # Whether the counts changed since they were kept, and since the
        # cells were worked out.
        self.changed = self._counted = False
        self._reckon()

    def floor(self) -> Floor:
        """What is counted so far, to keep."""
        self.changed = False
        return Floor(
            columns=self.rules.columns,
            rows=self.rules.rows,
            first=self._steps[0],
            second=self._steps[1],
            together=[(a, b, count) for (a, b), count in self._together.items()],
            apart=[(a, b, count) for (a, b), count in self._apart.items()],
        )

    @property
    def found(self) -> bool:
        """Whether it is known where on both cameras the floor lies."""
        return bool(self._same[0])

    def see(self, side: int, now: datetime, standing: Mapping[T, int]) -> None:
        """A picture of a side, with the cell each of its tracks stands in."""
        previous = self._seen[side]
        if previous != datetime.min and (now - previous).total_seconds() > WATCHED:
            # A reconnect must not finish a match from before the gap.
            self._walking.clear()
            for recent in self._taken:
                recent.clear()
        self._seen[side] = now
        self._standing[side] = standing
        # A rival can appear without taking a step. Require a fresh walk
        # after an ambiguous encounter, even if everyone stood still.
        for pair in list(self._walking):
            partner = self._standing[1 - side].get(pair[1 - side])
            if partner is None or pair[side] not in standing:
                del self._walking[pair]
                continue
            shared = self._same[1 - side].get(partner, ())
            if any(
                cell in shared for tid, cell in standing.items() if tid != pair[side]
            ):
                del self._walking[pair]
        if (now - self._reckoned).total_seconds() >= RECKONED:
            self._reckoned = now
            if self._counted:
                self._reckon()

    def step(self, side: int, now: datetime, cell: int, track: T) -> tuple[T, T] | None:
        """Count a step a track of a side took into a cell; the track of side
        0 and the track of side 1 that have walked in step for long enough
        with it."""
        other = 1 - side
        if abs((now - self._seen[other]).total_seconds()) > WATCHED:
            return None
        rules = self.rules
        self._steps[side][cell] += 1
        self.changed = self._counted = True
        same = self._same[side].get(cell, ())
        # Per track of the other side that stepped with this one on the same
        # floor, when.
        beside: dict[T, set[datetime]] = {}
        for at, there, partner in self._taken[other]:
            apart = abs((now - at).total_seconds())
            cells = (cell, there) if side == 0 else (there, cell)
            if apart <= rules.apart_max:
                self._together[cells] += 1
                if there in same:
                    beside.setdefault(partner, set()).add(at)
            elif abs(apart - rules.otherwise) <= rules.apart_max:
                self._apart[cells] += 1
        taken = self._taken[side]
        taken.append((now, cell, track))
        kept = timedelta(seconds=rules.otherwise + rules.apart_max + WATCHED)
        while taken[0][0] < now - kept:
            taken.popleft()
        return self._walked(side, now, cell, track, beside)

    def _walked(
        self,
        side: int,
        now: datetime,
        cell: int,
        track: T,
        beside: Mapping[T, set[datetime]],
    ) -> tuple[T, T] | None:
        """The pair a track makes with the one track of the other side that
        stepped with it, once each has taken enough steps with the other. Not
        while anyone else of either camera stands where they are: then nobody
        can say who walks with whom."""
        other = 1 - side
        mine, theirs = self._standing[side], self._standing[other]
        same = self._same[side].get(cell, ())
        there = beside.keys() | {
            partner for partner, where in theirs.items() if where in same
        }
        if len(there) != 1:
            if there:
                self._unpair(side, track)
                for rival in there:
                    self._unpair(other, rival)
            return None
        [partner] = there
        back = self._same[other].get(theirs.get(partner, -1), ())
        if any(where in back for another, where in mine.items() if another != track):
            self._unpair(side, track)
            self._unpair(other, partner)
            return None
        if partner not in beside or partner not in theirs:
            # It stands there and took no step with this one.
            return None
        pair = (track, partner) if side == 0 else (partner, track)
        for walking in list(self._walking):
            # Either walked with another before.
            if (walking[0] == pair[0]) != (walking[1] == pair[1]):
                del self._walking[walking]
        steps = self._walking.setdefault(pair, (set(), set()))
        enough = self.rules.together_min
        # Evidence only needs to reach the threshold, even on a long track.
        if len(steps[side]) < enough:
            steps[side].add(now)
        if len(steps[other]) < enough:
            steps[other].update(beside[partner])
        return pair if min(len(steps[0]), len(steps[1])) >= enough else None

    def _unpair(self, side: int, track: T) -> None:
        for walking in list(self._walking):
            if walking[side] == track:
                del self._walking[walking]

    def _reckon(self) -> None:
        """Work out from the counts which cells lie on the same floor."""
        rules = self.rules
        around = _around(rules.columns, rules.rows)
        same: tuple[dict[int, set[int]], dict[int, set[int]]] = ({}, {})
        for (a, b), count in self._together.items():
            first, second = self._steps[0][a], self._steps[1][b]
            if min(first, second) < rules.steps_min:
                continue
            # A single step can coincide with several steps in neighbouring
            # cells on the other camera. Pooling those votes here made
            # separate walkways with similar traffic look like one floor.
            if count < rules.share_min * max(first, second):
                continue
            # Use neighbours only for the comparison with delayed traffic.
            # The delayed window is sampled twice, before and after.
            together_a = sum(self._together[a, near] for near in around[b])
            apart_a = sum(self._apart[a, near] for near in around[b])
            if together_a < rules.contrast_min * (apart_a / 2 + 1):
                continue
            together_b = sum(self._together[near, b] for near in around[a])
            apart_b = sum(self._apart[near, b] for near in around[a])
            if together_b < rules.contrast_min * (apart_b / 2 + 1):
                continue
            same[0].setdefault(a, set()).add(b)
            same[1].setdefault(b, set()).add(a)
        if min(len(same[0]), len(same[1])) < rules.cells_min:
            same = ({}, {})
        if self._same != same:
            self._walking.clear()
        self._same = same
        self._counted = False


def _around(columns: int, rows: int) -> list[list[int]]:
    """Per cell, it and the cells beside it."""
    return [
        [
            beside * columns + along
            for beside in range(max(0, row - 1), min(rows, row + 2))
            for along in range(max(0, column - 1), min(columns, column + 2))
        ]
        for row in range(rows)
        for column in range(columns)
    ]


@dataclass
class _Walker:
    """A track of one camera: where it took its last step, the cell it
    stands in and when it was last seen."""

    stepped: Point
    cell: int
    seen: datetime


class Floors[T: Hashable]:
    """The floors that the cameras of one detector share, two by two, found
    by themselves and `kept` from one run to the next, under the hashed names
    of the two: a camera's address can hold its password."""

    def __init__(
        self,
        rules: CamerasConfig,
        sources: Collection[str],
        kept: Mapping[str, Mapping[str, Floor]],
    ):
        self.rules = rules
        self._walkers: dict[str, dict[T, _Walker]] = {source: {} for source in sources}
        self._shared: dict[tuple[str, str], SharedFloor[T]] = {
            (first, second): SharedFloor(
                rules, kept.get(source_key(first), {}).get(source_key(second))
            )
            for first, second in combinations(sorted(self._walkers), 2)
        }
        self._kept = datetime.min

    def watch(
        self, source: str, now: datetime, standing: Mapping[T, Point]
    ) -> list[tuple[T, T]]:
        """The tracks on a camera that have now walked in step with one on
        another, each with that one. `standing` is where its tracks stand, as
        fractions of its picture."""
        walkers = self._walkers[source]
        for track, walker in list(walkers.items()):
            if (now - walker.seen).total_seconds() > WATCHED:
                del walkers[track]
        stepped = self._stepped(walkers, now, standing)
        cells = {
            track: walker.cell
            for track, walker in walkers.items()
            if (now - walker.seen).total_seconds() <= self.rules.apart_max
        }
        pairs = []
        for sources, shared in self._shared.items():
            if source not in sources:
                continue
            side = sources.index(source)
            found = shared.found
            shared.see(side, now, cells)
            if shared.found != found:
                logger.info(
                    "Cameras %s and %s %s the same floor",
                    *map(camera_id, sources),
                    "see" if shared.found else "no longer see",
                )
            for track in stepped:
                walked = shared.step(side, now, cells[track], track)
                if walked is not None:
                    pairs.append((track, walked[1 - side]))
        return pairs

    def _stepped(
        self, walkers: dict[T, _Walker], now: datetime, standing: Mapping[T, Point]
    ) -> list[T]:
        """The tracks that have gone on a step since their last."""
        columns, rows = self.rules.columns, self.rules.rows
        stepped = []
        for track, (x, y) in standing.items():
            column = min(columns - 1, max(0, int(x * columns)))
            row = min(rows - 1, max(0, int(y * rows)))
            cell = row * columns + column
            walker = walkers.get(track)
            if walker is None:
                # Where it is first seen it has not stepped to.
                walkers[track] = _Walker((x, y), cell, now)
                continue
            walker.cell, walker.seen = cell, now
            if (
                hypot(x - walker.stepped[0], y - walker.stepped[1])
                >= self.rules.stepped_min
            ):
                walker.stepped = x, y
                stepped.append(track)
        return stepped

    def changes(self, now: datetime | None = None) -> list[tuple[str, str, Floor]]:
        """What is counted of the floors of every two cameras, by their hashed
        names, when it changed since it was last kept: once in a while, or
        always without a time."""
        if now is not None:
            if (now - self._kept).total_seconds() < RECKONED:
                return []
            self._kept = now
        return [
            (source_key(first), source_key(second), shared.floor())
            for (first, second), shared in self._shared.items()
            if shared.changed
        ]
