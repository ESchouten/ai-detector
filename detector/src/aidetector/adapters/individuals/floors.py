"""Give a track the name its individual has on another camera.

Two cameras that see the same piece of floor see the same individuals walk
there. An individual stands under the middle of its box's lower edge, each
picture is laid out in cells, and a track has taken a step each time it has
gone on far enough. A step is counted in the cell it was taken into, and with
it each step a track of the other camera took within a moment of it, and each
it took a while apart. A cell of one camera and a cell of the other lie on
the same floor when the steps into them are taken together time and again,
and far more often than that while apart: individuals that only walk at the
same times of the day step as often apart as together. A track without a name
that has walked in step with a named track of the other camera on that floor,
and nobody else of either camera there, is the same individual.
"""

from __future__ import annotations

import logging
from collections import Counter, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import hypot

from aidetector.adapters.individuals.records import Floor, Given
from aidetector.application.ports import camera_id
from aidetector.configuration import CamerasConfig

Point = tuple[float, float]

logger = logging.getLogger(__name__)
# Seconds since a camera's last picture after which it is not watched, and
# since a track's last box after which it is forgotten.
WATCHED = 2.0
FORGOTTEN = 30.0
# Seconds of pictures between two times the cells on the same floor are worked
# out from the counts, and between two times the counts are kept.
RECKONED = 60.0


class SharedFloor:
    """What is counted of the floor two cameras both see, and the tracks of
    the two that walk in step on it. The cameras are its sides 0 and 1."""

    def __init__(self, rules: CamerasConfig, kept: Floor | None = None):
        self.rules = rules
        cells = rules.columns * rules.rows
        if kept is None or len(kept.first) != cells or len(kept.second) != cells:
            kept = Floor(first=[0] * cells, second=[0] * cells)
        self._steps = (list(kept.first), list(kept.second))
        # Per cell of side 0 and cell of side 1.
        self._together = Counter({(a, b): count for a, b, count in kept.together})
        self._apart = Counter({(a, b): count for a, b, count in kept.apart})
        # Each side's latest steps as time, cell and track, when it was last
        # seen, and the cell each of its tracks stands in.
        self._taken: tuple[deque[tuple[datetime, int, int]], ...] = (deque(), deque())
        self._seen = [datetime.min, datetime.min]
        self._standing: list[Mapping[int, int]] = [{}, {}]
        # Per track of side 0 and track of side 1, when each took a step
        # together with the other.
        self._walking: dict[tuple[int, int], tuple[set[datetime], set[datetime]]] = {}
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
            first=list(self._steps[0]),
            second=list(self._steps[1]),
            together=[(a, b, count) for (a, b), count in self._together.items()],
            apart=[(a, b, count) for (a, b), count in self._apart.items()],
        )

    @property
    def cells(self) -> int:
        """How many cells of side 0 lie on the floor both cameras see."""
        return len(self._same[0])

    def see(self, side: int, now: datetime, standing: Mapping[int, int]) -> None:
        """A picture of a side, with the cell each of its tracks stands in."""
        self._seen[side] = now
        self._standing[side] = standing
        if (now - self._reckoned).total_seconds() >= RECKONED:
            self._reckoned = now
            if self._counted:
                self._reckon()

    def step(
        self, side: int, now: datetime, cell: int, track: int
    ) -> tuple[int, int] | None:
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
        beside: dict[int, set[datetime]] = {}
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
        track: int,
        beside: Mapping[int, set[datetime]],
    ) -> tuple[int, int] | None:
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
                self.forget(side, track)
            return None
        [partner] = there
        back = self._same[other].get(theirs.get(partner, -1), ())
        if any(where in back for another, where in mine.items() if another != track):
            self.forget(side, track)
            self.forget(other, partner)
            return None
        if partner not in beside:
            # It stands there and took no step with this one.
            return None
        pair = (track, partner) if side == 0 else (partner, track)
        for walking in list(self._walking):
            # Either walked with another before.
            if (walking[0] == pair[0]) != (walking[1] == pair[1]):
                del self._walking[walking]
        steps = self._walking.setdefault(pair, (set(), set()))
        steps[side].add(now)
        steps[other].update(beside[partner])
        enough = self.rules.together_min
        return pair if min(len(steps[0]), len(steps[1])) >= enough else None

    def forget(self, side: int, track: int) -> None:
        """A track that has gone, or beside whom another stands."""
        for walking in list(self._walking):
            if walking[side] == track:
                del self._walking[walking]

    def _reckon(self) -> None:
        """Work out from the counts which cells lie on the same floor."""
        rules = self.rules
        around = _around(rules.columns, rules.rows)

        def gathered(counts: Counter, side: int) -> Counter:
            """Per cell of the other side, the counts of a side's cell and
            the cells beside it."""
            total: Counter = Counter()
            for cells, count in counts.items():
                for near in around[cells[side]]:
                    total[(near, cells[1]) if side == 0 else (cells[0], near)] += count
            return total

        same: tuple[dict[int, set[int]], dict[int, set[int]]] = ({}, {})
        together = gathered(self._together, 0), gathered(self._together, 1)
        apart = gathered(self._apart, 0), gathered(self._apart, 1)
        for cells in together[0].keys() & together[1].keys():
            # The steps into each cell, against those taken with them into
            # the other cell and the ones beside it. Two times that long
            # apart are counted, before and after, for one together.
            if all(
                self._steps[side][cells[side]] >= rules.steps_min
                and together[1 - side][cells]
                >= rules.share_min * self._steps[side][cells[side]]
                and together[1 - side][cells]
                >= rules.contrast_min * (apart[1 - side][cells] / 2 + 1)
                for side in (0, 1)
            ):
                same[0].setdefault(cells[0], set()).add(cells[1])
                same[1].setdefault(cells[1], set()).add(cells[0])
        if len(same[0]) < rules.cells_min:
            same = ({}, {})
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
    stands in, when it was last seen and the name it was given."""

    stepped: Point
    cell: int
    seen: datetime
    given: Given | None


class Floors:
    """The floors that the cameras of one detector share, two by two, found
    by themselves and kept from one run to the next."""

    def __init__(self, rules: CamerasConfig, kept: Mapping[str, Mapping[str, Floor]]):
        self.rules = rules
        self._kept = kept
        # Per camera, its tracks.
        self._cameras: dict[str, dict[int, _Walker]] = {}
        self._shared: dict[tuple[str, str], SharedFloor] = {}
        # When what is counted was last kept, and how many cells each two
        # cameras shared when that was last said.
        self._last = datetime.min
        self._found: dict[tuple[str, str], int] = {}

    def _with(self, source: str) -> Iterator[tuple[str, SharedFloor, int]]:
        """Each other camera, the floor shared with it and which side of it
        `source` is."""
        for cameras, shared in self._shared.items():
            if source in cameras:
                side = cameras.index(source)
                yield cameras[1 - side], shared, side

    def _cell(self, where: Point) -> int:
        columns, rows = self.rules.columns, self.rules.rows
        column = min(columns - 1, max(0, int(where[0] * columns)))
        row = min(rows - 1, max(0, int(where[1] * rows)))
        return row * columns + column

    def _camera(self, source: str) -> dict[int, _Walker]:
        camera = self._cameras.get(source)
        if camera is None:
            for other in self._cameras:
                first, second = cameras = min(source, other), max(source, other)
                self._shared[cameras] = SharedFloor(
                    self.rules, self._kept.get(first, {}).get(second)
                )
            camera = self._cameras[source] = {}
        return camera

    def _stepped(
        self,
        camera: dict[int, _Walker],
        now: datetime,
        standing: Mapping[int, tuple[Point, Given | None]],
    ) -> list[int]:
        """The tracks that have gone on a step since their last."""
        stepped = []
        for track, (where, given) in standing.items():
            walker = camera.get(track)
            if walker is None:
                # Where it is first seen it has not stepped to.
                camera[track] = _Walker(where, self._cell(where), now, given)
                continue
            walker.cell, walker.seen, walker.given = self._cell(where), now, given
            if (
                hypot(where[0] - walker.stepped[0], where[1] - walker.stepped[1])
                >= self.rules.stepped_min
            ):
                walker.stepped = where
                stepped.append(track)
        return stepped

    def _carried(
        self, source: str, track: int, other: str, partner: int
    ) -> tuple[tuple[str, int], Given] | None:
        """Which of two tracks that walk in step has no name, and the name
        of the other."""
        mine, theirs = self._cameras[source][track], self._cameras[other][partner]
        if mine.given is None and theirs.given is not None:
            unnamed, name = (source, track), theirs.given
            mine.given = name
        elif theirs.given is None and mine.given is not None:
            unnamed, name = (other, partner), mine.given
            theirs.given = name
        else:
            return None
        logger.info(
            "Track %d on camera %s walks in step with track %d on camera %s: %s",
            track,
            camera_id(source),
            partner,
            camera_id(other),
            name.name,
        )
        return unnamed, name

    def watch(
        self,
        source: str,
        now: datetime,
        standing: Mapping[int, tuple[Point, Given | None]],
    ) -> dict[tuple[str, int], Given]:
        """Count the steps of a camera's tracks in the picture taken at `now`:
        per track where it stands and the name it was given. The tracks
        without a name, by camera, that have walked in step with a named
        track of another camera, and that name."""
        camera = self._camera(source)
        stepped = self._stepped(camera, now, standing)
        for track, walker in list(camera.items()):
            if (now - walker.seen).total_seconds() >= FORGOTTEN:
                del camera[track]
                for _, shared, side in self._with(source):
                    shared.forget(side, track)
        # One the camera missed for a moment still stands where it stood.
        cells = {
            track: walker.cell
            for track, walker in camera.items()
            if (now - walker.seen).total_seconds() <= self.rules.apart_max
        }
        for _, shared, side in self._with(source):
            shared.see(side, now, cells)
        named: dict[tuple[str, int], Given] = {}
        for track in stepped:
            for other, shared, side in self._with(source):
                walked = shared.step(side, now, cells[track], track)
                if walked is None or walked[1 - side] not in self._cameras[other]:
                    continue
                carried = self._carried(source, track, other, walked[1 - side])
                if carried is not None:
                    named[carried[0]] = carried[1]
        return named

    def kept(self, now: datetime) -> list[tuple[str, str, Floor]]:
        """Now and then: per two cameras whose counts changed, what is
        counted, to keep."""
        if (now - self._last).total_seconds() < RECKONED:
            return []
        self._last = now
        for cameras, shared in self._shared.items():
            if shared.cells != self._found.get(cameras, 0):
                self._found[cameras] = shared.cells
                logger.info(
                    "Cameras %s and %s see the same floor in %d cell(s)",
                    camera_id(cameras[0]),
                    camera_id(cameras[1]),
                    shared.cells,
                )
        return [
            (*cameras, shared.floor())
            for cameras, shared in self._shared.items()
            if shared.changed
        ]
