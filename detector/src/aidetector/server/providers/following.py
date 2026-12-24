"""Follows the outside systems while the detector runs, and tells the detector
what happens at their places and whom they know."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

import httpx

from aidetector.configuration import services
from aidetector.contract.messages import Happened, Known, KnownIndividual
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
