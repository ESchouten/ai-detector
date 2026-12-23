"""Systems outside the app that know individuals, such as a dairy farm's
milking robots, each as a plug-in in this module.

While the detector runs, every connected system is asked what happens at its
places and whom it knows, and the detector is told. Pages ask it which places
there are and what it knows of one individual.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Literal, Protocol
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ValidationError

from aidetector.configuration import services
from aidetector.contract.messages import (
    Happened,
    Happening,
    Known,
    KnownIndividual,
    PlaceEvent,
)
from aidetector.server.cameras.network import is_open, local_addresses, neighbours
from aidetector.server.kinds import KINDS
from aidetector.server.settings.form import Json

logger = logging.getLogger(__name__)

RETRY = {"unreachable": 5.0, "token": 60.0}
KNOWN_FOR = 10 * 60.0
type Fact = str | int | float


class Unanswered(Exception):
    """Why a system gave no answer. Its message goes into the log, so it
    quotes no address or token."""

    def __init__(
        self, message: str, problem: Literal["unreachable", "token"] = "unreachable"
    ):
        super().__init__(message)
        self.problem = problem


class Last(BaseModel):
    name: str
    at: datetime


class Place(BaseModel):
    """A place where a system knows who is there."""

    name: str
    kind: str
    """What it is, in the system's words, such as `robot`."""
    program: str | None
    """What the system reads it through, where that is not the machine itself."""
    connected: bool
    last: Last | None


class FoundSystem(BaseModel):
    url: str
    token: bool
    """Whether it asks for a token."""


class Provider(Protocol):
    name: str
    kind: str

    async def places(self) -> list[Place]: ...

    async def happened(self) -> list[PlaceEvent]:
        """What happened since it was last asked, oldest first; at first all it
        still knows. It may wait for something to happen."""
        ...

    async def individuals(self) -> list[KnownIndividual]: ...

    async def facts(self, name: str) -> dict[str, Fact]: ...


# ---- Agrigate ----------------------------------------------------------------------------

AGRIGATE_PORTS = (8080, 8099)
"""Where it answers by default; one that was there before version 2.0 keeps 8099."""
WAIT = 30
WHAT: dict[str, Happening] = {
    "identified": "identified",
    "visitStarted": "visit_started",
    "visitEnded": "visit_ended",
    "refused": "refused",
}
PROGRAMS = {"t4c": "T4C / Horizon", "fullsense": "FULLSENSE"}


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


class Agrigate:
    """Reads a dairy farm's own systems; its API is docs/api.md of
    https://github.com/ESchouten/agrigate, as far as it is used here."""

    name = "Agrigate"
    kind = "cow"

    def __init__(self, client: httpx.AsyncClient, settings: dict[str, Any]):
        self.client = client
        self.url = settings["url"].rstrip("/")
        token = settings.get("token")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._after = 0

    async def _ask(self, what: str, timeout: float) -> Any:
        try:
            response = await self.client.get(
                self.url + what, headers=self.headers, timeout=timeout
            )
            body = response.json() if response.is_success else None
        except httpx.HTTPError:
            # Its message can hold the address.
            raise Unanswered("no answer") from None
        except ValueError:
            raise Unanswered("not understood") from None
        # It does not listen for a minute after a few wrong tokens.
        if response.status_code in (401, 429):
            raise Unanswered("it refuses the token", "token")
        if not response.is_success or not isinstance(body, dict):
            raise Unanswered(f"status {response.status_code}")
        return body

    async def places(self) -> list[Place]:
        machines = (await self._ask("/api/machines", 3)).get("machines")
        if not isinstance(machines, list):
            raise Unanswered("not understood")
        found = []
        for machine in machines:
            try:
                if not machine["identifies"]:
                    continue
                sources = machine["sources"]
                programs = [
                    program
                    for s in sources
                    if (program := PROGRAMS.get(re.sub(r"-\d+$", "", s["source"])))
                ]
                animal = machine.get("animal") or {}
                found.append(
                    Place(
                        name=machine["name"],
                        kind=machine["kind"],
                        program=", ".join(programs)
                        if programs and len(programs) == len(sources)
                        else None,
                        connected=machine["online"],
                        last=Last(name=animal["number"], at=animal["since"])
                        if _text(animal.get("number")) and animal.get("since")
                        else None,
                    )
                )
            except (KeyError, TypeError, ValidationError):
                raise Unanswered("not understood") from None
        return found

    async def happened(self) -> list[PlaceEvent]:
        answer = await self._ask(
            f"/api/events?after={self._after}&wait={WAIT}", WAIT + 10
        )
        if not isinstance(answer.get("events"), list) or not isinstance(
            answer.get("last"), int
        ):
            raise Unanswered("not understood")
        self._after = answer["last"]
        events = []
        for event in answer["events"]:
            # Other things happen too, and new ones may with a newer version.
            try:
                animal = event.get("animal") or {}
                events.append(
                    PlaceEvent(
                        at=event["time"],
                        place=event["machine"]["name"],
                        what=WHAT[event["kind"]],
                        individual=_text(animal.get("number"))
                        or _text(animal.get("name"))
                        or None,
                    )
                )
            except (KeyError, TypeError, AttributeError, ValidationError):
                continue
        return events

    async def individuals(self) -> list[KnownIndividual]:
        """The places call a cow by her number. A Dutch ear tag shows large the
        last four digits of her life number before the check digit; what a
        farm prints itself is her work number."""
        animals = (await self._ask("/api/animals", 10)).get("animals")
        if not isinstance(animals, list):
            raise Unanswered("not understood")
        known = []
        for animal in animals:
            if not isinstance(animal, dict) or not (
                number := _text(animal.get("number"))
            ):
                continue
            work, life = (
                _text(animal.get("workNumber")),
                _text(animal.get("lifeNumber")),
            )
            known.append(
                KnownIndividual(
                    name=number,
                    numbers=[work] if work else [],
                    long_numbers=[re.sub(r"[\W_]", "", life)[:-1]] if life else [],
                )
            )
        return known

    async def facts(self, name: str) -> dict[str, Fact]:
        known = await self._ask(f"/api/animals/{quote(name, safe='')}", 3)
        # It also answers with the one whose transponder has this number.
        if _text(known.get("number")) != name:
            return {}
        found: dict[str, Fact] = {}
        for fact in KINDS[self.kind].facts:
            value = known.get(fact.id)
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) or (
                isinstance(value, str) and value.strip()
            ):
                found[fact.id] = value.strip() if isinstance(value, str) else value
        return found


async def find_agrigate(
    client: httpx.AsyncClient,
    knock: Callable[[str, int], Awaitable[bool]] = is_open,
) -> list[FoundSystem]:
    """Agrigate on this computer and the others of its network, on its default
    ports; `knock` tells whether something listens there."""
    own = [address for _, address in local_addresses()]
    hosts = [
        "localhost",
        *dict.fromkeys(h for a in own for h in neighbours(a) if h not in own),
    ]

    async def at(host: str, port: int) -> FoundSystem | None:
        if not await knock(host, port):
            return None
        url = f"http://{host}:{port}"
        try:
            response = await client.get(f"{url}/api", timeout=2)
            said = response.json() if response.content else {}
        except (httpx.HTTPError, ValueError):
            return None
        refused = response.status_code == 401
        if isinstance(said, dict) and (
            said.get("service") == "agrigate"
            or (refused and said.get("error") == "unauthorized")
        ):
            return FoundSystem(url=url, token=refused)
        return None

    found = await asyncio.gather(
        *(at(host, port) for host in hosts for port in AGRIGATE_PORTS)
    )
    return [system for system in found if system]


PLUGINS: dict[services.Provider, Callable[[httpx.AsyncClient, Json], Provider]] = {
    "agrigate": Agrigate
}


def connected(
    client: httpx.AsyncClient, settings: dict[str, Any]
) -> dict[services.Provider, Provider]:
    providers = settings.get("providers") or {}
    return {
        id: plugin(client, providers[id])
        for id, plugin in PLUGINS.items()
        if providers.get(id)
    }


async def follow(
    client: httpx.AsyncClient,
    settings: dict[str, Any],
    tell: Callable[[Happened | Known], None],
    pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Follows the connected systems while the detector runs, until cancelled."""

    async def repeat(name: str, what: str, ask) -> None:
        said = None
        while True:
            try:
                wait = await ask()
                message = f"{name} says {what}"
            except Unanswered as error:
                message = f"{name} does not say {what} ({error})"
                wait = RETRY[error.problem]
            if message != said:
                logger.info(message)
                said = message
            await pause(wait)

    async with asyncio.TaskGroup() as group:
        for id, provider in connected(client, settings).items():
            # Nobody is known before the first answer, and then a read is nobody's name.
            tell(Known(provider=id, kind=provider.kind, individuals=[]))

            async def events(id=id, provider=provider) -> float:
                if happened := await provider.happened():
                    tell(Happened(provider=id, kind=provider.kind, events=happened))
                return 0

            async def individuals(id=id, provider=provider) -> float:
                tell(
                    Known(
                        provider=id,
                        kind=provider.kind,
                        individuals=await provider.individuals(),
                    )
                )
                return KNOWN_FOR

            group.create_task(repeat(provider.name, "who is at which place", events))
            group.create_task(repeat(provider.name, "who there are", individuals))
