"""Agrigate, which reads a dairy farm's own systems: its milking robots and the
program that manages the herd. Its API is docs/api.md of
https://github.com/ESchouten/agrigate.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    ValidationError,
)

from aidetector.configuration.services import AgrigateConfig
from aidetector.contract.messages import Happening, PlaceEvent
from aidetector.server.cameras.network import everyone, is_open
from aidetector.server.providers.provider import (
    Fault,
    Individual,
    Place,
    Unanswered,
    Upstream,
    Visitor,
)
from aidetector.server.settings.kinds import Fields

PORT = 8099
"""Where it answers, unless a person chose another."""
WAITS = 30
"""Seconds it can wait for something to happen before it answers."""
HAPPENINGS: dict[str, Happening] = {
    "identified": "identified",
    "visitStarted": "visit_started",
    "visitEnded": "visit_ended",
    "refused": "refused",
}
PROGRAMS = {"t4c": "T4C / Horizon", "fullsense": "FULLSENSE"}
FAULTS: dict[str, Fault] = {"unreachable": "unreachable", "loginRejected": "refused"}
COUNTS = {"animals", "presence"}
"""What it has to read from a source before that matters here. Of a manure robot
it only reads the machine."""


# ---- its answers, as far as they are used -----------------------------------------------


Text = Annotated[
    str | None,
    # What another version tells differently is as good as not told.
    BeforeValidator(lambda value: value if isinstance(value, str) else None),
    AfterValidator(lambda value: value and value.strip()),
]


class _Animal(BaseModel):
    number: Text = None
    name: Text = None
    since: datetime | None = None


class _Source(BaseModel):
    name: Text = None
    make: str
    online: bool
    error: Text = None
    message: Text = None
    reads: dict[str, Any]


class _Sources(BaseModel):
    sources: list[_Source]


class _MachineSource(BaseModel):
    source: str


class _Machine(BaseModel):
    name: str
    kind: str
    identifies: bool
    online: bool
    animal: _Animal | None = None
    sources: list[_MachineSource]


class _Machines(BaseModel):
    machines: list[_Machine]


class _EventMachine(BaseModel):
    name: str


class _Event(BaseModel):
    time: datetime
    kind: str
    machine: _EventMachine
    animal: _Animal | None = None


class _Events(BaseModel):
    events: list[Any]
    last: int


class _Cow(BaseModel):
    """All else it tells of her is for the texts of her kind."""

    model_config = ConfigDict(extra="allow")

    number: Text = None
    workNumber: Text = None
    lifeNumber: Text = None


class _Herd(BaseModel):
    animals: list[_Cow]


# ---- asking it --------------------------------------------------------------------------


class Agrigate:
    name = "Agrigate"
    kind = "cow"

    def __init__(self, client: httpx.AsyncClient, settings: AgrigateConfig):
        self.client = client
        self.url = settings.url.rstrip("/")
        token = settings.token
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._after = 0
        """The last event it told."""

    async def _ask[T: BaseModel](self, answer: type[T], what: str, within: float) -> T:
        try:
            response = await self.client.get(
                self.url + what, headers=self.headers, timeout=within
            )
        except httpx.HTTPError:
            raise Unanswered("no answer") from None
        # After some wrong tokens it does not listen for a minute.
        if response.status_code in {401, 429}:
            raise Unanswered("it refuses the token", "token")
        if not response.is_success:
            raise Unanswered(f"status {response.status_code}")
        try:
            return answer.model_validate_json(response.content)
        except ValidationError:
            raise Unanswered("not understood") from None

    async def upstreams(self) -> list[Upstream]:
        answer = await self._ask(_Sources, "/api/sources", 3)
        return [
            Upstream(
                name=source.name or source.make,
                connected=source.online,
                fault=FAULTS.get(source.error, "unexpected") if source.error else None,
                said=source.message,
            )
            for source in answer.sources
            if COUNTS & source.reads.keys()
        ]

    async def places(self) -> list[Place]:
        answer = await self._ask(_Machines, "/api/machines", 3)
        return [
            Place(
                name=machine.name,
                kind=machine.kind,
                through=_programs(machine.sources),
                connected=machine.online,
                last=_visitor(machine.animal),
            )
            for machine in answer.machines
            if machine.identifies
        ]

    async def happened(self) -> list[PlaceEvent]:
        asked = f"/api/events?after={self._after}&wait={WAITS}"
        answer = await self._ask(_Events, asked, WAITS + 10)
        self._after = answer.last
        return [event for each in answer.events if (event := _event(each))]

    async def individuals(self) -> list[Individual]:
        """A place calls a cow by her number. Of the life number on a Dutch ear
        tag, only the last four digits before the check digit are large enough
        to read; a tag of the farm's own has the work number."""
        herd = await self._ask(_Herd, "/api/animals", 10)
        return [
            Individual(
                name=cow.number,
                numbers=[cow.workNumber] if cow.workNumber else [],
                long_numbers=[re.sub(r"[\W_]", "", cow.lifeNumber)[:-1]]
                if cow.lifeNumber
                else [],
                fields=_fields(cow),
            )
            for cow in herd.animals
            if cow.number
        ]

    async def fields(self, name: str) -> Fields:
        cow = await self._ask(_Cow, f"/api/animals/{quote(name, safe='')}", 3)
        # It also answers with the cow whose transponder has this number.
        return _fields(cow) if cow.number == name else {}


def _fields(cow: _Cow) -> Fields:
    """Its lists, such as all her inseminations, go in no text."""
    return {
        field: value
        for field, value in cow.model_dump().items()
        if isinstance(value, str | int | float) and value != ""
    }


def _programs(sources: list[_MachineSource]) -> str | None:
    """A second driver of the same program has a number behind its name."""
    known = [PROGRAMS.get(re.sub(r"-\d+$", "", each.source)) for each in sources]
    programs = [program for program in known if program]
    return ", ".join(programs) if programs and len(programs) == len(known) else None


def _visitor(animal: _Animal | None) -> Visitor | None:
    if animal and animal.number and animal.since:
        return Visitor(name=animal.number, at=animal.since)
    return None


def _event(told: Any) -> PlaceEvent | None:
    """None for what else happens, now or in a newer version."""
    try:
        event = _Event.model_validate(told)
        who = event.animal or _Animal()
        return PlaceEvent(
            at=event.time,
            place=event.machine.name,
            what=HAPPENINGS[event.kind],
            individual=who.number or who.name,
        )
    except (ValidationError, KeyError):
        return None


# ---- finding it -------------------------------------------------------------------------


class Found(BaseModel):
    url: str
    token: bool
    """Whether it asks for its token."""


async def find_agrigate(
    client: httpx.AsyncClient, open: Callable[[str, int], Awaitable[bool]] = is_open
) -> list[Found]:
    """Agrigate on this computer and its networks. `open` says whether
    something answers at an address."""

    async def at(host: str) -> Found | None:
        if not await open(host, PORT):
            return None
        url = f"http://{host}:{PORT}"
        try:
            response = await client.get(f"{url}/api", timeout=2)
            said = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(said, dict):
            return None
        refused = response.status_code == 401 and said.get("error") == "unauthorized"
        if refused or said.get("service") == "agrigate":
            return Found(url=url, token=refused)
        return None

    asked = [at(host) for host in ["localhost", *everyone()]]
    return [found for found in await asyncio.gather(*asked) if found]
