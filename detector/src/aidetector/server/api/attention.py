"""What asks for a person now, what was done about the rest, and saying that."""

from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from functools import cached_property
from typing import Annotated, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from aidetector.contract.recordings import Handling, IndividualMetadata, LocalTime
from aidetector.contract.shape import SightingId
from aidetector.server import matters
from aidetector.server.api.common import Device, Server
from aidetector.server.api.snapshot import Edit
from aidetector.server.installation import Installation
from aidetector.server.matters import State, meant
from aidetector.server.problems import gone
from aidetector.server.recordings import Event, Recording

router = APIRouter()

RECENT = timedelta(days=3)
EARLIER = 12
CYCLE = timedelta(days=500)
"""Longer than from one calving to the next."""
AGAIN = timedelta(minutes=15)
NOTES = 6


class Who(BaseModel):
    """Someone it is about, with what the connected system tells."""

    name: str
    facts: list[str]


class Unnamed(BaseModel):
    """Someone in it whose name is not known."""

    kind: str
    sighting: SightingId
    resembles: list[str]
    """The names it can have, the likeliest first."""


class By(BaseModel):
    you: bool
    name: str | None
    """What the device is called; None for this computer and one that is gone."""


class Best(BaseModel):
    """When it is best done, by a rule of thumb."""

    since: LocalTime
    until: LocalTime


class Matter(BaseModel):
    """What asks for a person: events that belong together."""

    called: str
    """What one is, in the language of the app: in heat."""
    kind: str | None
    who: list[Who]
    """The one it is about, or when that is not known, those it can be about."""
    unnamed: list[Unnamed]
    state: State
    """`past` when nobody said anything about it in time."""
    go: bool
    """Somebody has to go and look at once."""
    act: str | None
    """What one is after a person did what it asks for: inseminated. None when
    there is no more to do than to look."""
    ask: str | None
    """What there is to know of that: which bull."""
    notes: list[str]
    """What people answered to that before."""
    best: Best | None
    since: LocalTime
    last: LocalTime
    recordings: list[str]
    """By their IDs, newest first."""
    latest: Recording
    by: By | None
    """Who last did something about it, `at` when, with a `note` of it."""
    at: datetime | None
    again: datetime | None
    note: str | None


class Attention(BaseModel):
    now: list[Matter]
    earlier: list[Matter]
    held_back: int
    """How many events the AI rejected in the last day, so that they called
    nobody."""


def _local(at: datetime) -> str:
    return at.astimezone().replace(tzinfo=None).isoformat(timespec="seconds")


class _Shown:
    """Turns what is found into what the app shows, for the one that asks."""

    def __init__(self, server: Installation, device: str | None, language: str):
        self.server = server
        self.device = device
        self.devices = {d.id: d.name for d in server.access.devices()}
        self.name_of = server.individuals.name_of()
        self.asking = server.individuals.unnamed()
        self.facts_of = server.facts(language)

    def matter(self, found: matters.Matter) -> Matter | None:
        asks, archive, handling = found.asked, self.server.archive, found.handling
        try:
            latest = archive.read(found.events[0].address, self.name_of)
        except (OSError, ValueError):
            return None
        best = asks.best and Best(
            since=_local(found.since + timedelta(hours=asks.best[0])),
            until=_local(found.since + timedelta(hours=asks.best[1])),
        )
        return Matter(
            called=asks.called,
            kind=asks.kind,
            who=[
                Who(name=name, facts=self.facts_of(asks.kind, name, asks.facts))
                for name in found.names
            ],
            unnamed=self._unnamed(found.events),
            state=found.state,
            go=asks.go,
            act=asks.act,
            ask=asks.ask,
            notes=self._notes[asks.task][:NOTES] if asks.ask else [],
            best=best or None,
            since=_local(found.since),
            last=_local(found.last),
            recordings=[str(event.address) for event in found.events],
            latest=latest,
            by=self._by(handling) if handling else None,
            at=handling.at if handling else None,
            again=handling.again if handling else None,
            note=handling.note if handling else None,
        )

    def _unnamed(self, events: tuple[Event, ...]) -> list[Unnamed]:
        found = {
            one.sighting: Unnamed(
                kind=one.kind,
                sighting=one.sighting,
                resembles=[candidate.name for candidate in one.candidates],
            )
            for event in events
            for one in meant(event)
            if self.asking(one)
        }
        return list(found.values())

    def _by(self, handling: Handling) -> By:
        name = self.devices.get(handling.by or "")
        return By(you=handling.by == self.device, name=name)

    @cached_property
    def _notes(self) -> defaultdict[str, list[str]]:
        """What people noted before for each task, the latest first and once."""
        noted = [
            (handling.at, asked(event).task, handling.note)
            for asked in [self.server.asked()]
            for event in self.server.archive.events(datetime.now(UTC) - CYCLE)
            if (handling := event.metadata.handling) and handling.note
        ]
        found: defaultdict[str, list[str]] = defaultdict(list)
        for _, task, note in sorted(noted, reverse=True):
            if note not in found[task]:
                found[task].append(note)
        return found


def _attention(server: Installation, device: str | None, language: str) -> Attention:
    shown = _Shown(server, device, language)
    now, earlier = [], []
    for found in server.matters(RECENT, language):
        asks = found.state in {"open", "going", "later"}
        if (asks or len(earlier) < EARLIER) and (matter := shown.matter(found)):
            (now if asks else earlier).append(matter)
    # What cannot wait comes first.
    now.sort(key=lambda matter: not matter.go)
    held = [
        event
        for event in server.archive.events(datetime.now(UTC) - timedelta(days=1))
        if event.stage == "rejected" and not event.metadata.review
    ]
    return Attention(now=now, earlier=earlier, held_back=len(held))


@router.get("/attention")
async def attention(server: Server, device: Device, edit: Edit) -> Attention:
    return await asyncio.to_thread(_attention, server, device, edit.language)


@router.get("/attention/{kind}/{name}")
async def about(
    kind: str, name: str, server: Server, device: Device, edit: Edit
) -> list[Matter]:
    """All there was about one, the latest first."""

    def read() -> list[Matter]:
        shown = _Shown(server, device, edit.language)
        hers = [
            found
            for found in server.matters(CYCLE, edit.language)
            if found.asked.kind == kind and name in found.names
        ]
        return [matter for found in hers if (matter := shown.matter(found))]

    return await asyncio.to_thread(read)


class Doing(BaseModel):
    recordings: Annotated[list[str], Field(min_length=1)]
    """Those of the matter, as the app shows it."""
    state: Literal["going", "later", "done", "wrong"] | None
    """None takes back what was said."""
    who: str | None = None
    """Whom it is about, when a person said so."""
    note: Annotated[str, Field(max_length=80)] | None = None


@router.put("/attention")
async def do(body: Doing, server: Server, device: Device, edit: Edit) -> Attention:
    """Says what a person does about a matter. That is also what they make of
    its recordings: right once it is done, and else wrong."""

    def save() -> Attention:
        _do(server, device, body)
        return _attention(server, device, edit.language)

    return await asyncio.to_thread(save)


def _do(server: Installation, device: str | None, body: Doing) -> None:
    archive, name_of, now = (
        server.archive,
        server.individuals.name_of(),
        datetime.now(UTC),
    )

    def handling(there: list[IndividualMetadata]) -> Handling | None:
        if body.state is None or body.state == "wrong":
            return None
        meant = (one.sighting for one in there if body.who and one.name == body.who)
        return Handling(
            state=body.state,
            by=device,
            at=now,
            again=now + AGAIN if body.state == "later" else None,
            about=next(meant, None),
            note=(body.note or "").strip() or None,
        )

    handled = {}
    for address in map(archive.address, body.recordings):
        with contextlib.suppress(FileNotFoundError):
            there = archive.read(address, name_of).individuals or []
            handled[address] = handling(there)
    if not handled:
        raise gone("recording_gone")
    if body.state in {"going", "later"}:
        archive.handle(handled)
    else:
        right = None if body.state is None else body.state == "done"
        archive.handle(handled, right)
