"""Agrigate, which reads a dairy farm's own systems: its milking robots and the
program that manages the herd. Its API is docs/api.md of
https://github.com/ESchouten/agrigate.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from pydantic import AfterValidator, BaseModel, BeforeValidator, ValidationError

from aidetector.configuration.services import AgrigateConfig
from aidetector.contract.messages import Happening, KnownIndividual, PlaceEvent
from aidetector.server.cameras.network import everyone, is_open
from aidetector.server.providers.provider import Fact, Place, Unanswered, Visitor
from aidetector.server.texts import day, days, days_ago, text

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
PLACES = {
    "milkingRobot": "Milking robot",
    "feedingStation": "Feeding station",
    "gate": "Gate",
}
PROGRAMS = {"t4c": "T4C / Horizon", "fullsense": "FULLSENSE"}
FERTILITY = {
    "open": "Not pregnant",
    "inseminated": "Inseminated",
    "pregnant": "Pregnant",
    "doNotBreed": "Do not inseminate",
}


# ---- its answers, as far as they are used -----------------------------------------------


def _or_nothing(*kinds: type) -> BeforeValidator:
    """What another version tells differently is as good as not told."""

    def read(value: Any) -> Any:
        return value if isinstance(value, kinds) and value is not True else None

    return BeforeValidator(read)


Text = Annotated[
    str | None, _or_nothing(str), AfterValidator(lambda v: v and v.strip())
]
Number = Annotated[float | None, _or_nothing(int, float)]


class _Animal(BaseModel):
    number: Text = None
    name: Text = None
    since: datetime | None = None


class _Source(BaseModel):
    source: str


class _Machine(BaseModel):
    name: str
    kind: str
    identifies: bool
    online: bool
    animal: _Animal | None = None
    sources: list[_Source]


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
    number: Text = None
    name: Text = None
    workNumber: Text = None
    lifeNumber: Text = None
    group: Text = None
    lactation: Number = None
    calvingDate: Text = None
    daysInMilk: Number = None
    production: Text = None
    reproduction: Text = None
    pregnantDays: Number = None
    daysSinceHeat: Number = None
    daysSinceInsemination: Number = None
    inseminationsThisLactation: Number = None
    expectedCalving: Text = None
    dryOffDate: Text = None
    birthDate: Text = None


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

    async def places(self) -> list[Place]:
        answer = await self._ask(_Machines, "/api/machines", 3)
        return [
            Place(
                name=machine.name,
                kind=PLACES.get(machine.kind),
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

    async def individuals(self, language: str | None) -> list[KnownIndividual]:
        """A place calls a cow by her number. Of the life number on a Dutch ear
        tag, only the last four digits before the check digit are large enough
        to read; a tag of the farm's own has the work number."""
        herd = await self._ask(_Herd, "/api/animals", 10)
        return [
            KnownIndividual(
                name=cow.number,
                numbers=[cow.workNumber] if cow.workNumber else [],
                long_numbers=[re.sub(r"[\W_]", "", cow.lifeNumber)[:-1]]
                if cow.lifeNumber
                else [],
                facts=_told(cow, language),
            )
            for cow in herd.animals
            if cow.number
        ]

    async def facts(self, name: str) -> list[Fact]:
        cow = await self._ask(_Cow, f"/api/animals/{quote(name, safe='')}", 3)
        # It also answers with the cow whose transponder has this number.
        return _facts(cow) if cow.number == name else []


def _programs(sources: list[_Source]) -> str | None:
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


def _day(text: str | None) -> date | None:
    try:
        return date.fromisoformat(text[:10]) if text else None
    except ValueError:
        return None


def _facts(cow: _Cow) -> list[Fact]:
    """In the order people read them."""
    known = [
        ("Name", "text", cow.name),
        ("Group", "text", cow.group),
        ("Lactation number", "number", cow.lactation),
        ("Last calving", "date", _day(cow.calvingDate)),
        ("Since calving", "days", cow.daysInMilk),
        ("Fertility", "word", FERTILITY.get(cow.reproduction or "")),
        ("Since last heat", "days", cow.daysSinceHeat),
        ("Since last insemination", "days", cow.daysSinceInsemination),
        ("Inseminations this lactation", "number", cow.inseminationsThisLactation),
        ("Expected to calve", "date", _day(cow.expectedCalving)),
        ("Dry off", "date", _day(cow.dryOffDate)),
        ("Born", "date", _day(cow.birthDate)),
        ("Life number", "text", cow.lifeNumber),
    ]
    return [
        Fact.model_validate(
            {
                "name": name,
                "type": type,
                "value": str(value) if type == "date" else value,
            }
        )
        for name, type, value in known
        if value not in {None, ""}
    ]


def _told(cow: _Cow, language: str | None) -> dict[str, str]:
    """What an alert can tell of her, by the IDs that the `facts` of a
    detector have."""
    told = {}
    if cow.production in {"dry", "young"}:
        told["production"] = text(language, f"agrigate.{cow.production}")
    elif cow.daysInMilk is not None:
        milked = days(cow.daysInMilk, language)
        told["production"] = text(language, "agrigate.in_milk", days=milked)
    # Since she last calved: an insemination before that says nothing any more.
    never = cow.inseminationsThisLactation == 0
    inseminated = None if never else cow.daysSinceInsemination
    if cow.reproduction == "pregnant" and cow.pregnantDays is not None:
        carried = days(cow.pregnantDays, language)
        told["fertility"] = text(language, "agrigate.pregnant_for", days=carried)
        inseminated = None
    elif cow.reproduction == "open" and never:
        told["fertility"] = text(language, "agrigate.not_inseminated")
    elif cow.reproduction in FERTILITY and (
        cow.reproduction != "inseminated" or inseminated is None
    ):
        told["fertility"] = text(language, f"agrigate.{cow.reproduction}")
    if inseminated is not None:
        ago = days_ago(inseminated, language)
        told["inseminated"] = text(language, "agrigate.inseminated_ago", ago=ago)
    if calves := _day(cow.expectedCalving):
        on = day(calves, language)
        told["expected_calving"] = text(language, "agrigate.expected_calving", day=on)
    if cow.lactation is not None:
        number = f"{cow.lactation:g}"
        told["lactation"] = text(language, "agrigate.lactation", number=number)
    return told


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
