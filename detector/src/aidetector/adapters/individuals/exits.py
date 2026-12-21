"""Find where a place lets its individuals out, on a camera whose exit is set
to `"auto"`.

A place says when it lets an individual out and when it identifies the next.
Between those two the one it let out steps out, and where the camera then
first sees a track, time and again, and seldom at other times, is the place's
exit. The picture is laid out in cells, and for each the finder counts in how
many of those times a track was first seen in or beside it, and how often
tracks are first seen there in those times and in the rest of the time.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence
from datetime import datetime, timedelta
from math import ceil, hypot
from typing import Protocol

from aidetector.adapters.individuals.records import Counted, Finding
from aidetector.configuration import FindingConfig

Point = tuple[float, float]

logger = logging.getLogger(__name__)
# Seconds between two pictures from which the camera was not watched in
# between.
GAP = 1.0


class LettingOut(Protocol):
    """When a place let an individual out and identified the next."""

    def left(self, place: str, after: datetime) -> list[tuple[datetime, str, str]]: ...

    def identified(self, place: str, after: datetime) -> datetime | None: ...


class ExitFinder:
    """Counts for one place on one camera until its exit is found. What was
    seen is counted `late` seconds after the place could first speak of it:
    the place may say a little later that it let one out."""

    def __init__(
        self,
        place: str,
        provider: LettingOut,
        rules: FindingConfig,
        late: float,
        kept: Finding | None = None,
    ):
        self.place = place
        self.provider = provider
        self.rules = rules
        cells = rules.columns * rules.rows
        if kept is None or len(kept.hits) != cells:
            kept = Finding(hits=[0] * cells, inside=[0] * cells, outside=[0] * cells)
        # What is counted so far, and what it was when the place had last let
        # one out: that is kept, as a new record each time.
        self._counts = kept.model_copy(deep=True)
        self.finding = kept
        self._settled = timedelta(seconds=max(rules.before, rules.lived_min) + late)
        # The pictures and the tracks first seen that are not counted yet.
        self._pictures: deque[tuple[datetime, float]] = deque()
        self._born: deque[tuple[datetime, list[int]]] = deque()
        # Per time the place let one out that is not over yet, the cells
        # where a track was first seen.
        self._seen: dict[datetime, set[int]] = {}
        self._last: datetime | None = None
        # Since when the pictures come without a gap, and until when the
        # times the place let one out are counted.
        self._resumed = self._counted = datetime.min

    def born(self, at: datetime, where: Point) -> None:
        """A track first seen at `where`, which has been followed long enough
        since. Not one first seen as the pictures start or come back: every
        individual in view is then."""
        if (at - self._resumed).total_seconds() < self.rules.lived_min:
            return
        columns, rows = self.rules.columns, self.rules.rows
        column = min(columns - 1, int(where[0] * columns))
        row = min(rows - 1, int(where[1] * rows))
        self._born.append(
            (
                at,
                [
                    beside * columns + along
                    for beside in range(max(0, row - 1), min(rows, row + 2))
                    for along in range(max(0, column - 1), min(columns, column + 2))
                ],
            )
        )

    def _until(self, out: datetime) -> datetime:
        """Until when the one the place let out at `out` may be first seen."""
        late = out + timedelta(seconds=self.rules.waited_max)
        following = self.provider.identified(self.place, out)
        if following is None:
            return late
        return min(following + timedelta(seconds=self.rules.after), late)

    def _letting_out(self, at: datetime) -> list[datetime]:
        """The times the place let one out that `at` falls in."""
        before = timedelta(seconds=self.rules.before)
        outs = self.provider.left(
            self.place, at - timedelta(seconds=self.rules.waited_max)
        )
        return [
            out
            for out, *_ in outs
            if self._counted < out and out - before <= at <= self._until(out)
        ]

    def watch(self, now: datetime) -> Point | None:
        """Count the picture taken at `now`; the exit, once it is found."""
        if self._last is None:
            # A time that had begun before the camera was watched is not one.
            self._counted = now + timedelta(seconds=self.rules.before)
        step = 0.0 if self._last is None else (now - self._last).total_seconds()
        if self._last is None or step > GAP:
            self._resumed = now
        self._pictures.append((now, min(GAP, step)))
        self._last = now
        horizon = now - self._settled
        self._count(horizon)
        counts = self._counts
        over = False
        for out, *_ in self.provider.left(self.place, self._counted):
            if self._until(out) > horizon:
                break
            self._counted, over = out, True
            counts.windows += 1
            for cell in self._seen.pop(out, ()):
                counts.hits[cell] += 1
        if not over:
            return None
        counts.recent.append(_since(self.finding, counts))
        while (
            sum(counted.windows for counted in counts.recent[1:])
            >= self.rules.recent_max
        ):
            del counts.recent[0]
        self._confirm(_exit(counts, self.rules) or _recent_exit(counts, self.rules))
        if counts.exit is not None:
            counts.recent = []
        self.finding = counts.model_copy(deep=True)
        if counts.exit is None and _should_log_progress(counts, self.rules):
            # How far it is, for whoever reads the log of a place whose exit
            # does not get found; quiet after the initial stretch so cameras
            # that never see the place do not fill the log forever.
            logger.info(
                "Looking for where an individual comes out of %s: it let out "
                "%d, at most %d of them were first seen at one spot, and a "
                "point showed %d time(s) in a row",
                self.place,
                counts.windows,
                max(counts.hits),
                counts.times,
            )
        return counts.exit

    def _confirm(self, point: Point | None) -> None:
        """The exit, once it is found about where it was the time before,
        often enough in a row: where tracks happen to be first seen in the
        times a place lets one out that the camera does not see, a point shows
        once and is gone or elsewhere the next time."""
        counts, rules = self._counts, self.rules
        steady = (
            point is not None
            and counts.seen is not None
            and hypot(point[0] - counts.seen[0], point[1] - counts.seen[1])
            <= rules.moved_max
        )
        counts.times = 0 if point is None else counts.times + 1 if steady else 1
        counts.seen = point
        if point is not None and counts.times >= rules.found_min:
            counts.exit = point

    def _count(self, horizon: datetime) -> None:
        """Count the pictures and the tracks first seen until `horizon`."""
        counts = self._counts
        while self._pictures and self._pictures[0][0] <= horizon:
            at, step = self._pictures.popleft()
            if self._letting_out(at):
                counts.seconds_inside += step
            else:
                counts.seconds_outside += step
        while self._born and self._born[0][0] <= horizon:
            at, cells = self._born.popleft()
            outs = self._letting_out(at)
            for cell in cells:
                (counts.inside if outs else counts.outside)[cell] += 1
            for out in outs:
                self._seen.setdefault(out, set()).update(cells)


def _should_log_progress(counts: Finding, rules: FindingConfig) -> bool:
    """Log every let-out until `let_out_min`, whenever a candidate point is
    steady, then at intervals of `let_out_min` up to `recent_max` and
    `recent_max` thereafter."""
    if counts.times > 0 or counts.windows <= rules.let_out_min:
        return True
    if counts.windows <= rules.recent_max:
        return counts.windows % rules.let_out_min == 0
    return counts.windows % rules.recent_max == 0


def _since(then: Finding, now: Finding) -> Counted:
    """What was counted between two records of the same counts."""

    def more(before: list[int], after: list[int]) -> dict[int, int]:
        return {
            cell: count - before[cell]
            for cell, count in enumerate(after)
            if count > before[cell]
        }

    return Counted(
        windows=now.windows - then.windows,
        hits=more(then.hits, now.hits),
        inside=more(then.inside, now.inside),
        outside=more(then.outside, now.outside),
        seconds_inside=now.seconds_inside - then.seconds_inside,
        seconds_outside=now.seconds_outside - then.seconds_outside,
    )


def _recent_exit(counts: Finding, rules: FindingConfig) -> Point | None:
    """The exit as the last times the place let one out show it alone, the
    fewest of them that do: what was counted while a camera could not see who
    came out, as in the dark, would otherwise hide for days an exit that
    shows as soon as it can."""
    cells = len(counts.hits)
    last = Finding(hits=[0] * cells, inside=[0] * cells, outside=[0] * cells)
    for counted in reversed(counts.recent):
        last.windows += counted.windows
        last.seconds_inside += counted.seconds_inside
        last.seconds_outside += counted.seconds_outside
        for total, more in (
            (last.hits, counted.hits),
            (last.inside, counted.inside),
            (last.outside, counted.outside),
        ):
            for cell, count in more.items():
                total[cell] += count
        if last.windows >= rules.recent_min and (point := _exit(last, rules)):
            return point
    return None


def _single_component(cells: Sequence[int], columns: int) -> bool:
    """Whether all qualifying grid cells form one 8-connected cluster."""
    remaining = {(cell % columns, cell // columns) for cell in cells}
    stack = [next(iter(remaining))]
    remaining.remove(stack[0])
    while stack:
        col, row = stack.pop()
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if dc == 0 and dr == 0:
                    continue
                neighbour = (col + dc, row + dr)
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    stack.append(neighbour)
    return not remaining


def _exit(counts: Finding, rules: FindingConfig) -> Point | None:
    """The middle of the cells where a track was first seen in enough of the
    times the place let one out, and far more often then than otherwise."""
    if (
        counts.windows < rules.let_out_min
        or not counts.seconds_inside
        or not counts.seconds_outside
    ):
        return None
    hits_min = ceil(counts.windows * rules.share_min)
    # One more outside than was counted: a cell where nobody was seen yet
    # outside those times has not shown that nobody is.
    cells = [
        cell
        for cell, hits in enumerate(counts.hits)
        if hits >= hits_min
        and counts.inside[cell] / counts.seconds_inside
        >= rules.contrast_min * (counts.outside[cell] + 1) / counts.seconds_outside
    ]
    if not cells or not _single_component(cells, rules.columns):
        return None
    columns = [cell % rules.columns for cell in cells]
    rows = [cell // rules.columns for cell in cells]
    return (
        (min(columns) + max(columns) + 1) / 2 / rules.columns,
        (min(rows) + max(rows) + 1) / 2 / rules.rows,
    )
