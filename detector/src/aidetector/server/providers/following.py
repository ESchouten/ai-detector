"""Follows the outside systems while the detector runs: tells the detector what
happens at their places and whom they know, and a person when they are gone."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

import httpx

from aidetector.configuration import services
from aidetector.contract.messages import Happened, Known, KnownIndividual
from aidetector.server.monitoring.status import OutOfReach
from aidetector.server.providers.agrigate import Agrigate
from aidetector.server.providers.provider import (
    Individual,
    Provider,
    Trouble,
    Unanswered,
)
from aidetector.server.settings.model import Settings

logger = logging.getLogger(__name__)

AGAIN: dict[Trouble, float] = {"unreachable": 5.0, "token": 60.0}
KNOWN_FOR = 10 * 60.0
LOOK_EVERY = 60.0
A_WHILE = 5
"""So many looks after the first at which something is gone, a person is told. A
computer or a network that starts again is back by then."""

type Pause = Callable[[float], Awaitable[None]]
type Ask = Callable[[], Awaitable[float]]
"""Asks a system something, and says how many seconds that holds."""
type Introduce = Callable[[str, list[Individual]], list[KnownIndividual]]
"""How the detector is told of those of a kind that a system knows."""


def connected(
    client: httpx.AsyncClient, settings: Settings
) -> dict[services.Provider, Provider]:
    """The systems this installation is connected to."""
    found: dict[services.Provider, Provider] = {}
    if agrigate := settings.providers.agrigate:
        found["agrigate"] = Agrigate(client, agrigate)
    return found


async def follow(
    client: httpx.AsyncClient,
    settings: Settings,
    introduce: Introduce,
    tell: Callable[[Happened | Known], None],
    pause: Pause = asyncio.sleep,
) -> None:
    async with asyncio.TaskGroup() as group:
        for id, provider in connected(client, settings).items():
            # Until it answers it knows nobody, so no name that is read counts yet.
            tell(Known(provider=id, kind=provider.kind, individuals=[]))
            events = _events(id, provider, tell)
            herd = _herd(id, provider, introduce, tell)
            who, where = "who there are", "who is at which place"
            group.create_task(_repeat(events, provider.name, where, pause))
            group.create_task(_repeat(herd, provider.name, who, pause))


def _events(
    id: services.Provider, provider: Provider, tell: Callable[[Happened], None]
) -> Ask:
    async def ask() -> float:
        if events := await provider.happened():
            tell(Happened(provider=id, kind=provider.kind, events=events))
        return 0

    return ask


def _herd(
    id: services.Provider,
    provider: Provider,
    introduce: Introduce,
    tell: Callable[[Known], None],
) -> Ask:
    async def ask() -> float:
        everyone = introduce(provider.kind, await provider.individuals())
        tell(Known(provider=id, kind=provider.kind, individuals=everyone))
        return KNOWN_FOR

    return ask


async def watch(
    client: httpx.AsyncClient,
    settings: Settings,
    miss: Callable[[list[OutOfReach]], None],
    pause: Pause = asyncio.sleep,
) -> None:
    """Says what has been out of reach for a while, each time it looked. A
    system of a kind that nothing here is about is not missed."""
    systems = connected(client, settings).values()
    kinds = {detector.kind for detector in settings.detectors.values()}
    missed = [s for s in systems if s.kind in kinds | settings.individuals.keys()]
    looks: dict[str | None, int] = {}
    while True:
        gone: dict[str | None, bool] = {}
        for provider in missed:
            gone |= await _gone(provider)
        looks = {name: looks.get(name, 0) + 1 for name in gone}
        miss(
            [
                OutOfReach(name=name, refused=refused)
                for name, refused in gone.items()
                if looks[name] > A_WHILE
            ]
        )
        await pause(LOOK_EVERY)


async def _gone(provider: Provider) -> dict[str | None, bool]:
    """What is out of reach now, and whether that refuses the login."""
    try:
        upstreams = await provider.upstreams()
    except Unanswered as unanswered:
        return {None: unanswered.trouble == "token"}
    return {each.name: each.fault == "refused" for each in upstreams if each.lost}


async def _repeat(ask: Ask, name: str, what: str, pause: Pause) -> None:
    said = None
    while True:
        try:
            wait = await ask()
            message = f"{name} says {what}"
        except Unanswered as unanswered:
            wait = AGAIN[unanswered.trouble]
            message = f"{name} does not say {what} ({unanswered})"
        if message != said:
            logger.info(message)
            said = message
        await pause(wait)
