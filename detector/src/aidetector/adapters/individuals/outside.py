"""What other systems say of the individuals, such as a milking robot that
reads a responder. The application follows those systems and passes on what
they say; here it is kept for whoever asks, per kind of individual.
"""

from __future__ import annotations

import logging
from bisect import insort
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock

from aidetector.contract.messages import (
    Happened,
    Happening,
    Known,
    KnownIndividual,
    PlaceEvent,
)

# What a place said is forgotten after this long.
KEPT = timedelta(hours=1)
# A visit's end may be told this much later than the pictures show it.
LATE = timedelta(seconds=2)
# No visit takes longer, so one whose end was never told is over by then.
VISIT_MAX = timedelta(minutes=20)
_ENDS = {"visit_ended", "refused"}
# What the places said is kept in a file for diagnostics, and one before it,
# each of this many bytes at most.
JOURNAL_MAX = 5 * 1024 * 1024
# How many of its last characters tell a long number from the others.
ENDING_MIN = 4


@dataclass(frozen=True)
class _Said:
    at: datetime
    what: Happening
    # Empty when the place named none.
    name: str


class _Line(PlaceEvent):
    """What a place said, as it is written down, and when that was heard."""

    heard: datetime


class Places:
    """What the places of one system said in the last hour of one kind.

    Times are this computer's, as the pictures' are. What is heard is also
    written to a file by the system's name in `directory`.
    """

    def __init__(self, name: str, directory: Path):
        # What the names it gives are kept as given by.
        self.name = name
        self._directory = directory
        # Per place, by its name, oldest first.
        self._said: dict[str, list[_Said]] = {}
        self._lock = Lock()
        self._journal = RotatingFileHandler(
            directory / f"{name}.jsonl",
            maxBytes=JOURNAL_MAX,
            backupCount=1,
            encoding="utf-8",
            delay=True,
        )

    def heard(self, events: Iterable[PlaceEvent]) -> None:
        """Take in what happened at the places."""
        self._directory.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC)
        for event in events:
            one = _Said(
                event.at.astimezone().replace(tzinfo=None),
                event.what,
                event.individual or "",
            )
            with self._lock:
                said = self._said.setdefault(event.place, [])
                insort(said, one, key=lambda one: one.at)
                while said[0].at < said[-1].at - KEPT:
                    del said[0]
            line = _Line(**dict(event), heard=now).model_dump_json()
            self._journal.emit(logging.makeLogRecord({"msg": line}))

    def _of(self, place: str) -> list[_Said]:
        with self._lock:
            return list(self._said.get(place, ()))

    def named(self, place: str, after: datetime, until: datetime) -> str | None:
        """Who the place named last, later than `after` and no later than `until`."""
        named = [
            one.name for one in self._of(place) if one.name and after < one.at <= until
        ]
        return named[-1] if named else None

    def serving(self, place: str, at: datetime) -> bool:
        """Whether the place was busy with a visit, such as a milking, so that
        whoever left then was not the one it named."""
        visits = [
            one.what
            for one in self._of(place)
            if (one.what == "visit_started" and at - VISIT_MAX < one.at <= at)
            or (one.what in _ENDS and one.at <= at + LATE)
        ]
        return visits[-1:] == ["visit_started"]

    def left(self, place: str, after: datetime) -> list[tuple[datetime, str, str]]:
        """When the place let an individual out, served or refused, later than
        `after`, which one (empty when unnamed), and what happened, oldest
        first."""
        return [
            (one.at, one.name, one.what)
            for one in self._of(place)
            if one.what in _ENDS and one.at > after
        ]

    def identified(self, place: str, after: datetime) -> datetime | None:
        """When the place first identified an individual later than `after`."""
        times = (
            one.at
            for one in self._of(place)
            if one.what == "identified" and one.name and one.at > after
        )
        return next(times, None)


class OutsideSystems:
    """Whatever the application passes on, by the system that said it and the
    kind of individual it is about. What is heard of a kind is written down in
    its own folder under `directory`."""

    def __init__(self, directory: Path):
        self._directory = directory
        self._lock = Lock()
        self._places: dict[tuple[str, str], Places] = {}
        self._known: dict[str, dict[str, list[KnownIndividual]]] = {}

    def happened(self, message: Happened) -> None:
        self.places(message.provider, message.kind).heard(message.events)

    def know(self, message: Known) -> None:
        with self._lock:
            self._known.setdefault(message.kind, {})[message.provider] = (
                message.individuals
            )

    def places(self, provider: str, kind: str) -> Places:
        with self._lock:
            return self._places.setdefault(
                (provider, kind), Places(provider, self._directory / kind)
            )

    def facts(self, kind: str, name: str) -> dict[str, str]:
        """What messages can tell of the individual with this name."""
        with self._lock:
            systems = list(self._known.get(kind, {}).values())
        return {
            fact: text
            for individuals in systems
            for one in individuals
            if one.name == name
            for fact, text in one.facts.items()
        }

    def carrying(self, kind: str, read: str) -> str | None:
        """Whose name was read: of the one individual that carries it, as a
        number or as the end of a longer one. Nobody's when no individual
        carries it, or more than one. As long as no system says who there are,
        what was read is the name."""
        with self._lock:
            systems = list(self._known.get(kind, {}).values())
        if not systems:
            return read
        carrying = {
            one.name
            for individuals in systems
            for one in individuals
            if read in one.numbers
            or (
                len(read) >= ENDING_MIN
                and any(number.endswith(read) for number in one.long_numbers)
            )
        }
        return carrying.pop() if len(carrying) == 1 else None
