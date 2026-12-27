"""Find where a place lets its individuals out, on a camera whose exit is set
to `"auto"`.

A place says when it lets an individual out and when it identifies the next.
Between those two the one it let out steps out, and where the camera then
first sees a track, time and again, and seldom at other times, is the place's
exit. The picture is laid out in cells, and for each the finder counts in how
many of those times a track first seen went through it or beside it in its
first seconds, and how often that is so in those times and in the rest of the
time. Where it went counts, not only where it began: a model that sees one
before it is quite out of the place first sees each somewhere else.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Collection, Sequence
from datetime import datetime, timedelta
from math import hypot
from typing import Protocol

from aidetector.configuration.individuals import FindingConfig
from aidetector.contract.individuals import Finding, LetOut
from aidetector.domain.models import Point

# Seconds between two pictures from which the camera was not watched in
# between.
GAP = 1.0


class LettingOut(Protocol):
    """When a place let an individual out and identified the next."""

    def left(self, place: str, after: datetime) -> list[tuple[datetime, str, str]]: ...

    def identified(self, place: str, after: datetime) -> datetime | None: ...


class ExitFinder:
    """Counts for one place on one camera, also once its exit is found: what
    the camera showed by then, as in the dark, may have been a little beside
    it. What was seen is counted `late` seconds after the place could first
    speak of it: the place may say a little later that it let one out."""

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
        kept = kept or Finding()
        if (kept.columns, kept.rows) != (rules.columns, rules.rows):
            kept = Finding(columns=rules.columns, rows=rules.rows, exit=kept.exit)
        # What is kept of it: a new record each time the place let one out.
        self.finding = kept
        self._settled = timedelta(seconds=max(rules.before, rules.lived_min) + late)
        # The pictures, and the cells that tracks first seen came to, that are
        # not counted yet.
        self._pictures: deque[tuple[datetime, float]] = deque()
        self._born: list[tuple[datetime, set[int]]] = []
        # What is counted since the place last let one out, and per time it
        # did that is not over yet, the cells where a track was first seen.
        self._counting = LetOut()
        self._seen: dict[datetime, set[int]] = {}
        self._last: datetime | None = None
        # Since when the pictures come without a gap, and until when the
        # times the place let one out are counted.
        self._resumed = self._counted = datetime.min

    def born(self, trail: Sequence[tuple[datetime, Point]]) -> None:
        """Where a track was, and when, from when it was first seen until it
        had been followed long enough. Not one first seen as the pictures start
        or come back: every individual in view is then."""
        if (trail[0][0] - self._resumed).total_seconds() < self.rules.lived_min:
            return
        columns, rows = self.rules.columns, self.rules.rows
        passed: set[int] = set()
        for at, (x, y) in trail:
            column = min(columns - 1, int(x * columns))
            row = min(rows - 1, int(y * rows))
            cells = {
                beside * columns + along
                for beside in range(max(0, row - 1), min(rows, row + 2))
                for along in range(max(0, column - 1), min(columns, column + 2))
            } - passed
            if cells:
                self._born.append((at, cells))
                passed |= cells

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
        """Count the picture taken at `now`; the exit, as last found."""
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
        for out, *_ in self.provider.left(self.place, self._counted):
            if self._until(out) > horizon:
                break
            self._counted = out
            self._counting.hits = sorted(self._seen.pop(out, ()))
            self._found(self._counting)
            self._counting = LetOut()
        return self.finding.exit

    def _found(self, let_out: LetOut) -> None:
        """Look for the exit with one more individual let out. It counts once
        it is found about where it was the time before, often enough in a
        row: where tracks happen to be first seen in the times a place lets
        one out that the camera does not see, a point shows once and is gone
        or elsewhere the next time. One found before stays until it is found
        elsewhere."""
        rules, before = self.rules, self.finding
        let_outs = [*before.let_outs, let_out][-rules.recent_max :]
        seen = _exit(let_outs, rules)

        def there(point: Point | None) -> bool:
            return (
                seen is not None
                and point is not None
                and hypot(seen[0] - point[0], seen[1] - point[1]) <= rules.moved_max
            )

        times = 0 if seen is None else before.times + 1 if there(before.seen) else 1
        moved = times >= rules.found_min and not there(before.exit)
        self.finding = Finding(
            columns=rules.columns,
            rows=rules.rows,
            exit=seen if moved else before.exit,
            seen=seen,
            times=times,
            let_outs=let_outs,
        )

    def _count(self, horizon: datetime) -> None:
        """Count the pictures and the tracks first seen until `horizon`."""
        counting = self._counting
        while self._pictures and self._pictures[0][0] <= horizon:
            at, step = self._pictures.popleft()
            if self._letting_out(at):
                counting.seconds_inside += step
            else:
                counting.seconds_outside += step
        born, self._born = self._born, []
        for at, cells in born:
            if at > horizon:
                self._born.append((at, cells))
                continue
            outs = self._letting_out(at)
            counted = counting.inside if outs else counting.outside
            for cell in cells:
                counted[cell] = counted.get(cell, 0) + 1
            for out in outs:
                self._seen.setdefault(out, set()).update(cells)


def _exit(let_outs: list[LetOut], rules: FindingConfig) -> Point | None:
    """The middle of the cells where a track was first seen in enough of the
    times the place let one out, and far more often then than otherwise. Not
    where those lie apart: one of them may be where the next goes in."""
    seconds_inside = sum(let_out.seconds_inside for let_out in let_outs)
    seconds_outside = sum(let_out.seconds_outside for let_out in let_outs)
    if len(let_outs) < rules.let_out_min or not seconds_inside or not seconds_outside:
        return None
    hits: Counter[int] = Counter()
    inside: Counter[int] = Counter()
    outside: Counter[int] = Counter()
    for let_out in let_outs:
        hits.update(let_out.hits)
        inside.update(let_out.inside)
        outside.update(let_out.outside)
    # One more outside than was counted: a cell where nobody was seen yet
    # outside those times has not shown that nobody is.
    cells = {
        (cell % rules.columns, cell // rules.columns)
        for cell, hit in hits.items()
        if hit >= len(let_outs) * rules.share_min
        and inside[cell] / seconds_inside
        >= rules.contrast_min * (outside[cell] + 1) / seconds_outside
    }
    if not cells or not _one_spot(cells):
        return None
    columns, rows = zip(*cells, strict=True)
    return (
        (min(columns) + max(columns) + 1) / 2 / rules.columns,
        (min(rows) + max(rows) + 1) / 2 / rules.rows,
    )


def _one_spot(cells: Collection[tuple[int, int]]) -> bool:
    """Whether the cells all touch one another."""
    left = set(cells)
    reached = [left.pop()]
    while reached:
        column, row = reached.pop()
        beside = {
            cell for cell in left if max(abs(cell[0] - column), abs(cell[1] - row)) == 1
        }
        left -= beside
        reached.extend(beside)
    return not left
