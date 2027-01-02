"""What asks for a person now, what was done about the rest, and saying that."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from aidetector.contract.recordings import Handling, LocalTime
from aidetector.contract.shape import SightingId
from aidetector.server import matters
from aidetector.server.api.common import Device, Server
from aidetector.server.api.snapshot import Edit
from aidetector.server.individuals import Last, last_of
from aidetector.server.installation import Installation
from aidetector.server.matters import ASKS, Asked, State, meant
from aidetector.server.problems import gone
from aidetector.server.recordings import Event, Recording
from aidetector.server.settings.kinds import Awaited

router = APIRouter()

RECENT = timedelta(days=3)
NEAR = timedelta(hours=12)
"""Whoever was seen longer ago is as likely anywhere else."""
EARLIER = 12
CYCLE = timedelta(days=500)
"""Longer than from one calving to the next."""
AGAIN = timedelta(minutes=15)


class Who(BaseModel):
    """Someone it is about, with what the connected system tells."""

    name: str
    facts: list[str]
    last: Last | None
    """Of somebody to look for: where it was seen last, if that was not long
    ago."""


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
    """When it is best to do something about it, by a rule of thumb."""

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
    can_be: list[Who]
    """When nobody in it is known: those of whom the connected system says that
    this is to come, with when."""
    state: State
    """`past` when nobody said anything about it in time."""
    goes_on: bool
    """It still is so, as far as anybody can tell, also after a person saw it."""
    go: bool
    """Somebody has to go and look at once."""
    best: Best | None
    since: LocalTime
    last: LocalTime
    recordings: list[str]
    """By their IDs, newest first."""
    latest: Recording
    by: By | None
    """Who last did something about it, and `at` when."""
    at: datetime | None
    again: datetime | None


class Coming(BaseModel):
    """Something that is to come, by what the connected system knows."""

    called: str
    kind: str
    who: list[Who]
    """The one that can wait least first, each with when."""


class Attention(BaseModel):
    now: list[Matter]
    earlier: list[Matter]
    coming: list[Coming]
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
        self.language = language
        self.facts_of = server.facts(language)
        self.now = datetime.now().astimezone()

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
                Who(
                    name=name,
                    facts=self.facts_of(asks.kind, name, asks.facts),
                    last=None,
                )
                for name in found.names
            ],
            unnamed=self._unnamed(found.events),
            can_be=self._can_be(asks) if not found.names else [],
            state=found.state,
            goes_on=found.goes_on(self.now),
            go=asks.go,
            best=best or None,
            since=_local(found.since),
            last=_local(found.last),
            recordings=[str(event.address) for event in found.events],
            latest=latest,
            by=self._by(handling) if handling else None,
            at=handling.at if handling else None,
            again=handling.again if handling else None,
        )

    def _can_be(self, asks: Asked) -> list[Who]:
        coming = self.server.can_be(asks.kind, asks.task, self.language)
        return self.awaited(asks.kind, coming.who) if asks.kind and coming else []

    def awaited(self, kind: str, who: Iterable[Awaited]) -> list[Who]:
        seen, since = self.server.individuals.of(kind).seen(), self.now - NEAR
        found = []
        for one in who:
            last = last_of(seen, one.name)
            near = last if last and last.at > since else None
            found.append(Who(name=one.name, facts=[one.told], last=near))
        return found

    def _unnamed(self, events: tuple[Event, ...]) -> list[Unnamed]:
        found = {
            one.sighting: Unnamed(
                kind=one.kind,
                sighting=one.sighting,
                resembles=list(one.resembles),
            )
            for event in events
            for one in meant(event)
            if self.asking(one)
        }
        return list(found.values())

    def _by(self, handling: Handling) -> By:
        name = self.devices.get(handling.by or "")
        return By(you=handling.by == self.device, name=name)


def _attention(server: Installation, device: str | None, language: str) -> Attention:
    shown = _Shown(server, device, language)
    now, earlier = [], []
    for found in server.matters(RECENT, language):
        asks = found.state in ASKS
        if found.state == "past" and not found.names and not found.asked.go:
            # Nobody said anything of it, and nobody knows whom it is about.
            continue
        if (asks or len(earlier) < EARLIER) and (matter := shown.matter(found)):
            (now if asks else earlier).append(matter)
    # What cannot wait comes first.
    now.sort(key=lambda matter: not matter.go)
    held = [
        event
        for event in server.archive.events(datetime.now(UTC) - timedelta(days=1))
        if event.stage == "rejected" and not event.reviewed
    ]
    coming = [
        Coming(called=each.called, kind=kind, who=shown.awaited(kind, each.who))
        for kind, all in server.coming(language).items()
        for each in all
    ]
    return Attention(now=now, earlier=earlier, coming=coming, held_back=len(held))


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
    state: Literal["later", "right", "wrong", "seen"] | None
    """What a person makes of it is `right` or `wrong`, and `seen` says neither.
    None takes back what was said."""


@router.put("/attention")
async def do(body: Doing, server: Server, device: Device, edit: Edit) -> Attention:
    """Says what a person does about a matter, or makes of its recordings."""

    def save() -> Attention:
        _do(server, device, body)
        return _attention(server, device, edit.language)

    return await asyncio.to_thread(save)


def _do(server: Installation, device: str | None, body: Doing) -> None:
    archive, now = server.archive, datetime.now(UTC)
    handling = None
    if body.state and body.state != "wrong":
        handling = Handling(
            state="later" if body.state == "later" else "done",
            by=device,
            at=now,
            again=now + AGAIN if body.state == "later" else None,
        )
    addresses = [
        address
        for address in map(archive.address, body.recordings)
        if archive.path(*address).is_dir()
    ]
    if not addresses:
        raise gone("recording_gone")
    handled = dict.fromkeys(addresses, handling)
    if body.state in {"right", "wrong", None}:
        archive.handle(handled, None if body.state is None else body.state == "right")
    else:
        archive.handle(handled)
