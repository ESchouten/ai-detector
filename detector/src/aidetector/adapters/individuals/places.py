"""Name the tracks that leave a place where an identity provider says who is.

A place is a part of a camera's picture, such as a milking robot's box, where
something other than the camera knows which individual is: it read a
responder there. The provider names one individual at a time, so the track
that stood in the place and then leaves it is that individual. Where the
camera hardly sees who stands in the place, its exit is marked, with the place
or alone, as one point where an individual comes out: the track whose outline
comes over that point is the individual the place says it let out. On a
camera where a place is not marked at all, that point is found by itself
(`exits.py`).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from aidetector.adapters.individuals.exits import ExitFinder, Point
from aidetector.adapters.individuals.records import Finding
from aidetector.configuration import DepartureConfig, FindingConfig
from aidetector.domain.models import Area, inside

# A box by its corners, as fractions of the picture's width and height.
Box = tuple[float, float, float, float]

logger = logging.getLogger(__name__)
# Seconds without its box after which a track in a place is forgotten. How
# long it must have been inside and then outside to have left, or followed
# since it came into the exit to have come out, and which word of the provider
# is about it, are
# `providers.departure` in the configuration.
FORGOTTEN = 30.0


class Provider(Protocol):
    """Who is at a place, from something that reads it there. Answers from
    what it already knows, and never raises."""

    # What its names are kept as given by.
    name: str

    def named(self, place: str, after: datetime, until: datetime) -> str | None: ...

    def serving(self, place: str, at: datetime) -> bool: ...

    def left(self, place: str, after: datetime) -> list[tuple[datetime, str, str]]: ...

    def identified(self, place: str, after: datetime) -> datetime | None: ...

    def places(self) -> list[tuple[str, ...]]: ...


@dataclass
class _Stay:
    first: datetime
    seen: datetime
    # Seconds inside so far, when it was last inside and since when outside.
    inside: float = 0.0
    last: datetime | None = None
    outside: datetime | None = None
    left: bool = False
    # With an exit: whether it may come from the place, and when it came over
    # the exit since it was last in the place.
    near: bool = False
    came: datetime | None = None
    # Where it was first seen, until that is counted to find the exit.
    born: Point | None = None


class ProviderPlace:
    """One place in one camera's picture, and the tracks in and around it:
    marked by its own area, by the point of its exit, or by both. One that
    is not marked names nobody until its `finder` has found its exit."""

    def __init__(
        self,
        name: str,
        area: Area | None,
        provider: Provider,
        rules: DepartureConfig,
        exit: Point | None = None,
        finder: ExitFinder | None = None,
        peers: Collection[str] = (),
    ):
        self.name = name
        self.area = area
        self.exit = exit
        self._finder = finder
        # What is counted to find the exit, to keep whenever it is another.
        self.finding = None if finder is None else finder.finding
        self.provider = provider
        self.rules = rules
        seen = {name.casefold()}
        unique: list[str] = []
        for peer in peers:
            key = peer.casefold()
            if key not in seen:
                seen.add(key)
                unique.append(peer)
        self._peers: tuple[str, ...] = tuple(unique)
        self._stays: dict[int, _Stay] = {}
        # What the provider said until here has named a track.
        self._named_until = datetime.min
        # Since when the place is watched, and when it named a track.
        self._since: datetime | None = None
        self._named: list[datetime] = []
        # The last track named by a refusal at an exit: cancelled if the same
        # individual is refused again within `repeat_max`.
        self._last_refusal: tuple[datetime, str, int] | None = None
        self._cancelled: list[int] = []

    @property
    def peers(self) -> tuple[str, ...]:
        """Other configured place names checked when filtering delayed let-outs."""
        return self._peers

    def _seen_elsewhere(self, after: datetime, until: datetime, name: str) -> bool:
        """Whether `name` was named or let out at another watched place strictly
        after `after` and no later than `until`."""
        return any(
            self.provider.named(peer, after, until) == name
            or any(
                who == name and event_at <= until
                for event_at, who, _ in self.provider.left(peer, after)
            )
            for peer in self._peers
        )

    def _over_exit(
        self,
        track_id: int,
        box: Box,
        outlines: Mapping[int, Area],
    ) -> bool:
        """Whether `track_id` covers `self.exit`.

        Requires the track's segmentation outline to contain the exit unless
        the track was already seen inside `self.area`. Missing or short
        outlines do not fall back to the bounding box.
        """
        if self.exit is None:
            return False
        left, top, right, bottom = box
        if not (left <= self.exit[0] <= right and top <= self.exit[1] <= bottom):
            return False
        stay = self._stays.get(track_id)
        if stay is not None and stay.last is not None:
            return True
        outline = outlines.get(track_id)
        return outline is not None and len(outline) >= 3 and inside(outline, *self.exit)

    def _watch_exit(
        self,
        now: datetime,
        track_id: int,
        box: Box,
        stay: _Stay,
        outlines: Mapping[int, Area],
    ) -> None:
        if stay.came is not None or self.exit is None:
            return
        left, top, right, bottom = box
        if not (left <= self.exit[0] <= right and top <= self.exit[1] <= bottom):
            # Disarm an empty-corner birth once the box moves off the exit so a
            # passer-by cannot stay eligible and claim a much later let-out.
            if stay.last is None:
                stay.near = False
            return
        if (now - stay.first).total_seconds() <= self.rules.appeared_max:
            # One first seen over the exit, or just beside it a moment before,
            # may have come from the place unseen even if bars briefly keep its
            # outline off the exit point.
            stay.near = True
        if self._over_exit(track_id, box, outlines):
            stay.came = now

    def _watch(
        self,
        now: datetime,
        boxes: Mapping[int, Box],
        outlines: Mapping[int, Area],
    ) -> None:
        for track_id, stay in list(self._stays.items()):
            if (now - stay.seen).total_seconds() >= FORGOTTEN:
                del self._stays[track_id]
        for track_id, box in boxes.items():
            left, top, right, bottom = box
            stay = self._stays.get(track_id)
            centre = (left + right) / 2, (top + bottom) / 2
            if stay is None:
                stay = self._stays[track_id] = _Stay(now, now)
                stay.born = None if self._finder is None else centre
            # A track that was away for a while was not inside all that time.
            step = min(1.0, (now - stay.seen).total_seconds())
            stay.seen = now
            if (
                self._finder is not None
                and stay.born is not None
                and (now - stay.first).total_seconds() >= self._finder.rules.lived_min
            ):
                self._finder.born(stay.first, stay.born)
                stay.born = None
            if self.area is not None and inside(self.area, *centre):
                stay.inside += step
                stay.last, stay.outside = now, None
                stay.near, stay.came = True, None
                continue
            if stay.outside is None:
                stay.outside = now
            self._watch_exit(now, track_id, box, stay, outlines)

    def _name(self, now: datetime, track_id: int, stay: _Stay) -> str | None:
        """Who the provider says the track that left is, unless it only stood
        in front of the place."""
        last = stay.last or now
        if any(
            other.outside is None
            and other.inside > stay.inside
            and (now - other.seen).total_seconds() < self.rules.unseen_max
            for other in self._stays.values()
        ):
            reason = "another has been inside for longer"
        elif self.provider.serving(self.name, last):
            reason = "the place was still busy with its visitor"
        else:
            until = last - timedelta(seconds=self.rules.named_min)
            name = self.provider.named(
                self.name,
                max(self._named_until, last - timedelta(seconds=self.rules.named_max)),
                until,
            )
            self._named_until = until
            if name is not None:
                logger.info("Track %d left %s: %s", track_id, self.name, name)
                return name
            reason = "nobody was named there"
        logger.info("Track %d left %s unnamed: %s", track_id, self.name, reason)
        return None

    def _come_out(self, now: datetime, track_id: int, stay: _Stay) -> str | None:
        """Who the place let out, for the track that came over the exit long
        enough ago, wherever it is now: one may cross the exit in less. Not
        one that cannot have come out of the place: it was never in the place
        nor first seen over or just beside the exit, or the place was busy with
        its visitor, who is still inside. Where only the exit is marked, that
        leaves the ones first seen there. It is whom the place had let out
        last when the track came out, unless the place had named the next by
        then, or else whom it lets out first shortly after: the place may say
        so a little later than the camera sees it. Each one the place lets out
        names one track."""
        if (
            stay.left
            or not stay.near
            or stay.came is None
            or (now - stay.came).total_seconds() < self.rules.inside_min
        ):
            return None
        if self.provider.serving(self.name, stay.came):
            # It may still go into the place and come out of it.
            stay.near = False
            reason = "the place was busy with its visitor"
        else:
            late = stay.came + timedelta(seconds=self.rules.early_max)
            out = self._let_out(stay.came, late)
            if out is None and now < late:
                # The place may yet say that it let it out.
                return None
            stay.left = True
            if out is not None:
                out_at, name, kind = out
                self._named_until = out_at
                self._last_refusal = (
                    (out_at, name, track_id) if kind == "refused" else None
                )
                logger.info(
                    "Track %d came out of %s: %s (%s, %+.1fs)",
                    track_id,
                    self.name,
                    name,
                    kind,
                    (stay.came - out_at).total_seconds(),
                )
                return name
            reason = "the place let nobody out"
        logger.info("Track %d came out of %s unnamed: %s", track_id, self.name, reason)
        return None

    def _let_out(
        self, came: datetime, late: datetime
    ) -> tuple[datetime, str, str] | None:
        """When the place let out the one that came out at `came`, who, and
        the event kind: nobody that already named a track, or from too long
        before."""
        outs = self.provider.left(
            self.name,
            max(self._named_until, came - timedelta(seconds=self.rules.named_max)),
        )
        before = [out for out in outs if out[0] <= came]
        if before and self.provider.named(self.name, before[-1][0], came) is None:
            out_at, name, kind = before[-1]
            if not self._seen_elsewhere(out_at, came, name):
                return before[-1]
            self._named_until = out_at
            logger.info(
                "Ignoring stale let-out of %s from %s (%s): seen at another watched "
                "place before track arrived",
                name,
                self.name,
                kind,
            )
        return next((out for out in outs if came < out[0] <= late), None)

    def _check_repeated_refusal(
        self,
        now: datetime,
        boxes: Mapping[int, Box],
        outlines: Mapping[int, Area],
    ) -> None:
        """Cancel the previous refused track's naming when the place refuses
        the same individual again within `repeat_max`: it stayed inside the
        place and that short track only showed it behind the gate."""
        if self._last_refusal is None or self.exit is None:
            return
        last_at, last_name, last_track = self._last_refusal
        later = self.provider.left(self.name, last_at)
        if not later:
            if (now - last_at).total_seconds() > self.rules.repeat_max:
                self._last_refusal = None
            return
        next_at, next_name, next_kind = later[0]
        gap = (next_at - last_at).total_seconds()
        self._last_refusal = None
        if (
            next_kind == "refused"
            and next_name == last_name
            and gap <= self.rules.repeat_max
        ):
            self._cancelled.append(last_track)
            if self._named:
                self._named.pop()
            # If the same track is still standing over the exit, let the newer
            # refusal name it once it actually leaves.
            if (
                (box := boxes.get(last_track)) is not None
                and (stay := self._stays.get(last_track)) is not None
                and self._over_exit(last_track, box, outlines)
            ):
                stay.left = False
                stay.came = now
            logger.info(
                "Cancelled repeated refusal naming of track %d at %s "
                "(%s refused again after %.0fs)",
                last_track,
                self.name,
                last_name,
                gap,
            )

    def take_cancelled(self) -> list[int]:
        """Track IDs whose refusal namings were cancelled since the last call."""
        cancelled, self._cancelled = self._cancelled, []
        return cancelled

    def departures(
        self,
        now: datetime,
        boxes: Mapping[int, Box],
        outlines: Mapping[int, Area],
    ) -> dict[int, str]:
        """The tracks that have just left the place, or with an exit have just
        come out there, with the name the provider gave in the place. `boxes`
        and `outlines` are normalised to fractions of the picture at `now`;
        exit hits require a track's outline so empty box corners do not claim
        an exit."""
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
        self._watch(now, boxes, outlines)
        self._check_repeated_refusal(now, boxes, outlines)
        named = self._departed(now, boxes)
        self._named += [now] * len(named)
        return named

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

    def _departed(self, now: datetime, boxes: Mapping[int, Box]) -> dict[int, str]:
        named = {}
        if self.exit is not None:
            # Among tracks waiting over the exit, the one that came latest is
            # closest to a newly arrived let-out and claims it first.
            ordered = sorted(
                boxes,
                key=lambda track_id: (
                    self._stays[track_id].came is not None,
                    self._stays[track_id].came or now,
                ),
                reverse=True,
            )
            for track_id in ordered:
                name = self._come_out(now, track_id, self._stays[track_id])
                if name is not None:
                    named[track_id] = name
            return named
        for track_id in boxes:
            stay = self._stays[track_id]
            if (
                stay.left
                or stay.inside < self.rules.inside_min
                or stay.outside is None
                or (now - stay.outside).total_seconds() < self.rules.outside_min
            ):
                continue
            stay.left = True
            name = self._name(now, track_id, stay)
            if name is not None:
                named[track_id] = name
        return named


class Places:
    """The places in one camera's picture: the ones marked there, and every
    other place the provider tells of (except those skipped because they are
    disabled on this camera or marked on another), whose exit is found by
    itself and kept from one run to the next."""

    def __init__(
        self,
        marked: Sequence[ProviderPlace],
        provider: Provider,
        departure: DepartureConfig,
        finding: FindingConfig,
        kept: Mapping[str, Finding],
        skip: Collection[str] = (),
    ):
        self._places = list(marked)
        self._known = {place.name.lower() for place in marked} | {
            name.lower() for name in skip
        }
        self._provider = provider
        self._departure = departure
        self._finding = finding
        self._kept = kept

    def __iter__(self) -> Iterator[ProviderPlace]:
        for names in self._provider.places():
            # A place is marked by any of the names the provider gives it.
            if self._known.isdisjoint(name.lower() for name in names):
                self._known.add(names[0].lower())
                self._places.append(self._unmarked(names[0]))
        return iter(self._places)

    def _unmarked(self, name: str) -> ProviderPlace:
        kept = self._kept.get(name)
        if kept is not None and kept.exit is not None:
            return ProviderPlace(name, None, self._provider, self._departure, kept.exit)
        finder = ExitFinder(
            name, self._provider, self._finding, self._departure.early_max, kept
        )
        return ProviderPlace(name, None, self._provider, self._departure, None, finder)
