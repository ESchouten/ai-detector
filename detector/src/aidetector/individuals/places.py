"""Name the tracks that come out of a place where an identity provider says who is.

A place is somewhere such as a milking robot's box where something other than
the camera knows which individual is: it read a responder there. Its exit is
marked as one point where an individual comes out: the track first seen there
whose outline comes over that point is the individual the place says it let
out. So is one that was followed in the place, as it walks out of where it
stood during the visit. When a place's exit on a camera is set to `"auto"`,
that point is found by itself (`exits.py`).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Hashable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Protocol

from aidetector.configuration.individuals import DepartureConfig
from aidetector.contract.individuals import Given
from aidetector.domain.models import Area, Place, Point, inside
from aidetector.individuals.exits import ExitFinder
from aidetector.individuals.names import Word

# When a place let an individual out, who, empty when it did not say, and
# whether it had served or refused it.
Out = tuple[datetime, str, str]

logger = logging.getLogger(__name__)
# Seconds without its box after which a track near a place is forgotten. One that
# is back sooner is not first seen then: when a tracker's number turns out to be
# on another individual, that one's track goes on. How long it must be followed
# since it came over the exit to have come out, and which word of the provider is
# about it, are `individuals.places.departure` in the configuration.
FORGOTTEN = 600.0
# Seconds a track must stand still for it to have been in a place, and seconds
# without its box after which one found elsewhere did not walk there from it.
STOOD = 10.0
LOST = 2.0


class Provider(Protocol):
    """Who is at a place, from something that reads it there. Answers from
    what it already knows, and never raises."""

    # What its names are kept as given by.
    name: str

    def named(self, place: str, after: datetime, until: datetime) -> str | None: ...

    def serving(self, place: str, at: datetime) -> bool: ...

    def left(self, place: str, after: datetime) -> list[Out]: ...

    def identified(self, place: str, after: datetime) -> datetime | None: ...


@dataclass
class _Spot:
    """Where a track stood still, since when and until when."""

    box: Place
    since: datetime
    until: datetime


@dataclass
class _Stay:
    # When its track was first seen, and since when it did not stand still
    # elsewhere.
    began: datetime
    first: datetime
    seen: datetime
    # Where it stands now.
    spot: _Spot
    # Whether the track may have come from the place, when its outline came
    # over the exit, and whether it is known what came of it.
    near: bool = False
    came: datetime | None = None
    left: bool = False
    # Where it has been since it was first seen, until that is counted to find
    # the exit.
    trail: list[tuple[datetime, Point]] | None = field(default_factory=list)
    # Where it stood before, for one that was followed in there.
    stood: _Spot | None = None
    # Whether it was first seen on another: a second track of that one.
    double: bool = False

    @classmethod
    def begin(cls, now: datetime, box: Place) -> _Stay:
        return cls(now, now, now, _Spot(box, now, now))

    def goes_on(self, now: datetime, box: Place) -> _Stay:
        """Take in where it is now. One that stood still and walks clear of that
        spot is as one first seen then: it may have stood in the place."""
        spot = self.spot
        if _within(_middle(box), spot.box):
            spot.until = now
        elif (now - self.seen).total_seconds() > LOST or (
            spot.until - spot.since
        ).total_seconds() < STOOD:
            self.spot = _Spot(box, now, now)
        elif _clear(box, spot.box):
            return replace(
                _Stay.begin(now, box),
                stood=spot,
                began=self.began,
                double=self.double,
            )
        self.seen = now
        return self


@dataclass
class _Refused:
    """The last one the place refused, and what its track was called for it."""

    at: datetime
    word: Word
    stay: _Stay


class ProviderPlace[T: Hashable]:
    """One place in one camera's picture, and the tracks around its exit. One
    without a marked exit names nobody until its `finder` has found it. The
    provider may be slow to say that `others`, its other places, let one out."""

    def __init__(
        self,
        name: str,
        provider: Provider,
        rules: DepartureConfig,
        exit: Point | None = None,
        finder: ExitFinder | None = None,
        others: Collection[str] = (),
    ):
        self.name = name
        self.exit = exit
        self._finder = finder
        # What is counted to find the exit, to keep whenever it is another.
        self.finding = None if finder is None else finder.finding
        self.provider = provider
        self.rules = rules
        self._others = [other for other in others if other != name]
        self._stays: dict[T, _Stay] = {}
        # What the provider said until here has named a track.
        self._named_until = datetime.min
        # Since when the place is watched, and when it named a track.
        self._since: datetime | None = None
        self._named: list[datetime] = []
        self._refused: _Refused | None = None

    def departures(
        self, now: datetime, boxes: Mapping[T, Place], outlines: Mapping[T, Area]
    ) -> tuple[dict[T, Word], Word | None]:
        """What the tracks are called that have just come out at the place's
        exit, and what no longer holds of what one was called before. `boxes`
        and `outlines` are where they are now, as fractions of the picture; a
        track without an outline never comes over the exit, since the corner of
        a box is not the individual."""
        self._since = self._since or now
        if self._finder is not None:
            self.exit = self._finder.watch(now)
            self.finding = self._finder.finding
            if self.exit is not None:
                self._since = now
                self._named = []
                logger.info(
                    "Found where an individual comes out of %s: %.2f, %.2f",
                    self.name,
                    *self.exit,
                )
                self._finder = None
        exit = self.exit
        over = {
            track
            for track, outline in outlines.items()
            if exit is not None and len(outline) >= 3 and inside(outline, *exit)
        }
        self._watch(now, boxes, over)
        withdrawn = self._refused_again(now, over)
        # Of the tracks waiting over the exit, the one that came latest is
        # closest to a newly arrived let-out and claims it first.
        waiting = [track for track in boxes if self._stays[track].came is not None]
        waiting.sort(key=lambda track: self._stays[track].came or now, reverse=True)
        words = {
            track: word
            for track in waiting
            if (word := self._come_out(now, self._stays[track])) is not None
        }
        self._named += [now] * len(words)
        return words, withdrawn

    def over(self, box: Place) -> bool:
        """Whether a box lies over the exit."""
        if self.exit is None:
            return False
        return _within(self.exit, box)

    def _watch(self, now: datetime, boxes: Mapping[T, Place], over: set[T]) -> None:
        for track, stay in list(self._stays.items()):
            if (now - stay.seen).total_seconds() >= FORGOTTEN:
                del self._stays[track]
        for track, box in boxes.items():
            stay = self._stays.get(track)
            stay = (
                self._appears(now, track, boxes)
                if stay is None
                else stay.goes_on(now, box)
            )
            self._stays[track] = stay
            if self._finder is not None and stay.trail is not None:
                stay.trail.append((now, _middle(box)))
                lived = (now - stay.first).total_seconds()
                if lived >= self._finder.rules.lived_min:
                    self._finder.born(stay.trail)
                    stay.trail = None
            if stay.came is not None or self.exit is None:
                continue
            if not self.over(box):
                # One that has gone on from the exit is a passer-by, not who
                # the place lets out much later.
                stay.near = False
                continue
            within = self.rules.appeared_max if stay.stood is None else 0
            if (now - stay.first).total_seconds() <= within:
                # One first seen over the exit, or just beside it a moment
                # before, may have come from the place unseen, even while bars
                # keep its outline off the exit. One that was followed before
                # must walk straight from where it stood to the exit.
                stay.near = True
            if track in over:
                stay.came = now

    def _appears(self, now: datetime, track: T, boxes: Mapping[T, Place]) -> _Stay:
        """A new track, and whether its middle lies on one that was there."""
        stay = _Stay.begin(now, boxes[track])
        middle = _middle(boxes[track])
        stay.double = any(
            other in self._stays and _within(middle, box)
            for other, box in boxes.items()
            if other != track
        )
        return stay

    def _come_out(self, now: datetime, stay: _Stay) -> Word | None:
        """What a track is called that came over the exit long enough ago,
        wherever it is now: one may cross the exit in less. Not one that cannot
        have come out of the place: it was never first seen over or just beside
        the exit, or the place was busy with its visitor, who is still inside.
        It is whom the place had let out last when the track came out, unless
        the place had named the next by then, or else whom it lets out first
        shortly after: the place may say so a little later than the camera
        sees it. At a place they walk through it is whom `_walked_through`
        says. Each one the place lets out names one track."""
        came = stay.came
        if (
            came is None
            or stay.left
            or not stay.near
            or (now - came).total_seconds() < self.rules.inside_min
        ):
            return None
        if self.provider.serving(self.name, came):
            # It may still go into the place and come out of it.
            stay.near = False
            logger.info("One came out of %s while it was busy", self.name)
            return None
        late = came + timedelta(seconds=self.rules.early_max)
        out = self._let_out(stay, came, late)
        if out is None and now < late:
            # The place may yet say that it let it out.
            return None
        stay.left = True
        if out is None:
            logger.info("One came out of %s, which let nobody out", self.name)
            return None
        at, name, kind = out
        if (
            stay.stood is not None
            and not self._passed(out)
            and not self._served(at, stay.stood)
        ):
            logger.info("One that stood elsewhere came by the exit of %s", self.name)
            return None
        self._named_until = at
        self._refused = None
        logger.info(
            "%s came out of %s (%s, %+.1fs)",
            name or "One it did not identify",
            self.name,
            kind,
            (came - at).total_seconds(),
        )
        if not name:
            return None
        word = Word(Given(name=name, by=self.provider.name))
        if kind == "refused":
            self._refused = _Refused(at, word, stay)
        return word

    def _let_out(self, stay: _Stay, came: datetime, late: datetime) -> Out | None:
        """Whom the place let out that came out at `came`: nobody that already
        named a track, or from too long before."""
        outs = self.provider.left(
            self.name,
            max(self._named_until, came - timedelta(seconds=self.rules.named_max)),
        )
        if any(self._passed(out) for out in outs):
            return self._walked_through(stay, outs)
        before = [out for out in outs if out[0] <= came]
        if before and self.provider.named(self.name, before[-1][0], came) is None:
            at, name, _ = before[-1]
            if not name or not self._went_elsewhere(name, at, came):
                return before[-1]
            self._named_until = at
            logger.info(
                "Not who came out of %s: %s was at another place since",
                self.name,
                name,
            )
        return next((out for out in outs if came < out[0] <= late), None)

    def _walked_through(self, stay: _Stay, outs: list[Out]) -> Out | None:
        """Whom a place that individuals walk through, such as a selection gate,
        identified before the camera first saw this one. However long it waited
        in between, since they come one behind the other. Never whom it
        identified after that, which is the one behind. When two are still to
        come, the camera may have missed the first, and nobody is named: one
        name too few does not shift those after it."""
        if stay.double:
            return None
        before = [
            out
            for out in outs
            if out[0] <= stay.began
            and not (out[1] and self._went_elsewhere(out[1], out[0], stay.began))
        ]
        if len(before) > 1:
            self._named_until = before[-1][0]
            logger.info(
                "One came out of %s, which let out %d since the last",
                self.name,
                len(before),
            )
            return None
        return before[0] if before else None

    def _served(self, at: datetime, stood: _Spot) -> bool:
        """Whether one stood still for most of the time from the place
        identifying the one it let out at `at` until then."""
        outs = [out for out, *_ in self.provider.left(self.name, datetime.min)]
        before = max((out for out in outs if out < at), default=datetime.min)
        began = self.provider.identified(self.name, before)
        return (
            began is not None
            and began < at
            and 2 * (min(stood.until, at) - max(stood.since, began)) >= at - began
        )

    def _passed(self, out: Out) -> bool:
        """Whether it walked through: let out the moment it was identified."""
        at = out[0]
        return self.provider.identified(self.name, at - datetime.resolution) == at

    def _went_elsewhere(self, name: str, after: datetime, until: datetime) -> bool:
        return any(
            self.provider.named(other, after, until) == name
            or any(
                who == name and at <= until
                for at, who, _ in self.provider.left(other, after)
            )
            for other in self._others
        )

    def _refused_again(self, now: datetime, over: set[T]) -> Word | None:
        """What a track was called when the place refused one that it refuses
        again soon after: that one never left the place, and the track only
        showed it behind the gate."""
        last = self._refused
        if last is None:
            return None
        again = next(iter(self.provider.left(self.name, last.at)), None)
        if again is None:
            if (now - last.at).total_seconds() > self.rules.repeat_max:
                self._refused = None
            return None
        self._refused = None
        at, name, kind = again
        if (kind, name) != ("refused", last.word.name) or (
            at - last.at
        ).total_seconds() > self.rules.repeat_max:
            return None
        if self._named:
            self._named.pop()
        if any(self._stays[track] is last.stay for track in over):
            # Once it leaves, the newer refusal is about it.
            last.stay.left = False
            last.stay.came = now
        logger.info("%s never left %s, which refused it again", name, self.name)
        return last.word

    def tally(self) -> tuple[int, int]:
        """How many individuals the provider says the place let out since it
        is watched here, as far back as the provider remembers, and for how
        many of them a track got the name. Far fewer names than individuals
        says that the place is marked at the wrong spot. The one it let out
        last is counted once she has her name or the place lets out the next:
        she may stand in it for minutes yet."""
        if self._since is None:
            return 0, 0
        left = [at for at, *_ in self.provider.left(self.name, self._since)]
        if left and not (self._named and self._named[-1] >= left[-1]):
            left = left[:-1]
        self._named = [at for at in self._named if left and at >= left[0]]
        return len(left), min(len(left), len(self._named))


def _middle(box: Place) -> Point:
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2


def _within(point: Point, box: Place) -> bool:
    (x, y), (left, top, right, bottom) = point, box
    return left <= x <= right and top <= y <= bottom


def _clear(one: Place, other: Place) -> bool:
    """Whether two boxes have nothing in common."""
    return (
        one[2] <= other[0]
        or other[2] <= one[0]
        or one[3] <= other[1]
        or other[3] <= one[1]
    )
