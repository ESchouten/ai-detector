"""What asks for a person: events, bundled by whom they are about.

The detector records one event at a time. To the people of a farm all the times
that a cow is mounted in a day are one matter: she is in heat. In each of those
recordings is another cow too, and nobody can see from one of them which of the
two it is about. So a matter is about the one who is in more of them than anyone
else, and as long as there is no such one, about each of them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from heapq import heapify, heappop, heappush
from itertools import groupby
from typing import Literal

from aidetector.contract.recordings import Handling, IndividualMetadata
from aidetector.server.individuals import natural
from aidetector.server.recordings import Event, NameOf
from aidetector.server.settings.kinds import Kind
from aidetector.server.settings.model import Settings, called

LASTS = timedelta(hours=24)
"""So long after its last event a matter still asks for a person, and an event
of the same individual still belongs to it."""
OCCASION = timedelta(hours=1)
"""The same for events on a camera of which nobody knows who is in them: later
ones can be about another."""

State = Literal["open", "going", "later", "done", "wrong", "past"]
ASKS = frozenset[State]({"open", "going", "later"})
"""In these it still asks for a person."""


# ---- what is asked ----------------------------------------------------------------------


@dataclass(frozen=True)
class Asked:
    """What the events of a detector ask of a person."""

    task: str
    """What those of other detectors have too when they ask for the same."""
    called: str
    """What one is that it finds: in heat."""
    kind: str | None = None
    facts: tuple[str, ...] = ()
    """What there is to know of one, as its alerts tell it."""
    go: bool = False
    """Somebody has to go and look at once."""
    lasts: bool = False
    """It goes on with one of them, as being in heat does, and is no new thing
    each time that it is seen."""
    best: tuple[float, float] | None = None
    """When it is best to do something about it, in hours after it began."""


def asked(
    settings: Settings, kinds: Mapping[str, Kind], language: str | None
) -> Callable[[Event], Asked]:
    def of(event: Event) -> Asked:
        detector = settings.detectors.get(event.metadata.detector or "")
        if not detector:
            return Asked(event.address.category, called=event.address.category)
        preset = detector.preset.id if detector.preset else ""
        kind = kinds.get(detector.kind or "")
        words = kind.called(language) if kind else None
        if not kind or not words or preset not in words.now:
            task = preset or event.metadata.detector or ""
            return Asked(task, called(detector), detector.kind, detector.facts)
        return Asked(
            task=preset,
            called=words.now[preset],
            kind=detector.kind,
            facts=detector.facts,
            go=preset in kind.go,
            lasts=True,
            best=kind.best.get(preset),
        )

    return of


# ---- bundling ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Matter:
    asked: Asked
    names: tuple[str, ...]
    """Whom it is about, or when that is not known, which of these; empty when
    nobody in it is recognised."""
    events: tuple[Event, ...]
    """Newest first."""
    state: State
    handling: Handling | None
    """What a person last did about it."""

    @property
    def since(self) -> datetime:
        return self.events[-1].start

    @property
    def last(self) -> datetime:
        return self.events[0].end

    def goes_on(self, now: datetime) -> bool:
        """Whether it still is so, as far as anybody can tell."""
        if self.state == "done":
            return self.asked.lasts and now - self.last <= LASTS
        return self.state in ASKS


def matters(
    events: Iterable[Event],
    asked: Callable[[Event], Asked],
    name_of: NameOf,
    now: datetime,
) -> list[Matter]:
    """All of them, the one with the newest event first."""
    piles: defaultdict[tuple[Asked, State], list[Event]] = defaultdict(list)
    seen = set()
    for event in events:
        # What the AI rejected called nobody, and one event can be recorded in
        # two categories.
        copy = event.metadata.event_id
        if (event.stage == "rejected" and not event.metadata.review) or copy in seen:
            continue
        seen.update({copy} - {None})
        asks, state = asked(event), "open"
        if event.stage == "rejected":
            state = "wrong"
        elif _was_seen(event) and not (asks.lasts and _names(event, name_of)):
            # What comes later is something else, or can be about another.
            state = "done"
        piles[asks, state].append(event)
    found = [
        _matter(asks, names, bundle, state, now)
        for (asks, state), pile in piles.items()
        for names, bundle in _bundled(pile, name_of)
    ]
    return sorted(found, key=lambda matter: matter.last, reverse=True)


def _matter(
    asks: Asked,
    names: Sequence[str],
    events: Sequence[Event],
    state: State,
    now: datetime,
) -> Matter:
    handled = [h for event in events if (h := event.metadata.handling)]
    handling = max(handled, key=lambda handling: handling.at, default=None)
    if state == "open":
        if any(map(_was_seen, events)):
            state = "done"
        elif now - events[0].end > LASTS:
            state = "past"
        elif handling:
            state = handling.state
    return Matter(asks, tuple(names), tuple(events), state, handling)


def _was_seen(event: Event) -> bool:
    """A person knows of it: here, or by what they made of it on Telegram."""
    review, handling = event.metadata.review, event.metadata.handling
    return bool(review) or bool(handling and handling.state == "done")


def meant(event: Event) -> list[IndividualMetadata]:
    """Those in it that it can be about."""
    there = event.metadata.individuals or []
    return [one for one in there if event.metadata.kind in {None, one.kind}]


def _names(event: Event, name_of: NameOf) -> set[str]:
    return {name for one in meant(event) if (name := name_of(one))}


def _bundled(
    events: list[Event], name_of: NameOf
) -> Iterable[tuple[Sequence[str], list[Event]]]:
    names = {event.address: _names(event, name_of) for event in events}
    left = {address for address, known in names.items() if known}
    of: defaultdict[str, list[Event]] = defaultdict(list)
    for event in events:
        for name in names[event.address]:
            of[name].append(event)
    order = sorted(of, key=natural)
    waiting = [run for name in order for run in _runs(of[name], LASTS)]
    most = [(-len(run), number) for number, run in enumerate(waiting)]
    heapify(most)
    while left:
        run = waiting[heappop(most)[1]]
        rest = [event for event in run if event.address in left]
        if len(rest) < len(run):
            # Some of them turned out to be about another.
            for shorter in _runs(rest, LASTS):
                waiting.append(shorter)
                heappush(most, (-len(shorter), len(waiting) - 1))
            continue
        yield (
            sorted(set.intersection(*(names[e.address] for e in run)), key=natural),
            run,
        )
        left -= {event.address for event in run}
    nameless = [event for event in events if not names[event.address]]
    nameless.sort(key=lambda event: event.metadata.camera or "")
    for _, there in groupby(nameless, key=lambda event: event.metadata.camera):
        for run in _runs(there, OCCASION):
            yield [], run


def _runs(events: Iterable[Event], gap: timedelta) -> list[list[Event]]:
    """The events that follow each other within some time, newest first."""
    runs: list[list[Event]] = []
    for event in events:
        if runs and runs[-1][-1].start - event.end <= gap:
            runs[-1].append(event)
        else:
            runs.append([event])
    return runs
