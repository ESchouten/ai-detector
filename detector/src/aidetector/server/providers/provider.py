"""What the server asks of an outside system, and what it is told."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Protocol

from pydantic import BaseModel

from aidetector.contract.messages import PlaceEvent
from aidetector.server.settings.kinds import Fields

Trouble = Literal["unreachable", "token"]
Fault = Literal["unreachable", "refused", "unexpected"]
"""`refused`: it does not accept the login. `unexpected`: it answers, but not all
of that is understood."""


class Unanswered(Exception):
    """Why a system gave no answer. This goes into the log, so it quotes no
    address or token."""

    def __init__(self, reason: str, trouble: Trouble = "unreachable"):
        super().__init__(reason)
        self.trouble: Trouble = trouble


class Upstream(BaseModel):
    """What the system has it from itself."""

    name: str
    connected: bool
    fault: Fault | None
    """None while it is not connected either: it is still connecting."""
    said: str | None
    """What the system says of it, in its own words."""

    @property
    def lost(self) -> bool:
        return not self.connected and self.fault is not None


class Visitor(BaseModel):
    name: str
    at: datetime


class Place(BaseModel):
    """Where a system knows who is there."""

    name: str
    kind: str
    """As the system calls such a place. The kind has a word for it."""
    through: str | None
    """The program the system asks, when it does not ask the place itself."""
    connected: bool
    last: Visitor | None


class Individual(BaseModel):
    name: str
    numbers: list[str]
    """Numbers it carries on itself, as they are read."""
    long_numbers: list[str]
    """Numbers it carries of which only the end is large enough to read."""
    fields: Fields


class Provider(Protocol):
    name: str
    kind: str
    """The kind of individual it knows."""

    async def upstreams(self) -> list[Upstream]:
        """What it knows individuals, or their whereabouts, from."""
        ...

    async def places(self) -> list[Place]: ...

    async def happened(self) -> list[PlaceEvent]:
        """What happened since this was last asked, oldest first, and at first
        all it remembers. It can wait for something to happen."""
        ...

    async def individuals(self) -> list[Individual]:
        """Everyone it knows."""
        ...

    async def fields(self, name: str) -> Fields:
        """What it knows of one; nothing of one that it does not know."""
        ...
