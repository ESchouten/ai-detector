"""What the server asks of an outside system, and what it is told."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Protocol

from pydantic import BaseModel

from aidetector.contract.messages import KnownIndividual, PlaceEvent

Trouble = Literal["unreachable", "token"]


class Unanswered(Exception):
    """Why a system gave no answer. This goes into the log, so it quotes no
    address or token."""

    def __init__(self, reason: str, trouble: Trouble = "unreachable"):
        super().__init__(reason)
        self.trouble: Trouble = trouble


class Visitor(BaseModel):
    name: str
    at: datetime


class Place(BaseModel):
    """Where a system knows who is there."""

    name: str
    kind: str | None
    """What people call such a place, in English, which the app translates;
    None for one there is no word for."""
    through: str | None
    """The program the system asks, when it does not ask the place itself."""
    connected: bool
    last: Visitor | None


class Fact(BaseModel):
    """Something a system knows of an individual besides who it is."""

    name: str
    """In English, as `value` is when it is a `word`. The app translates both."""
    type: Literal["text", "number", "days", "date", "word"]
    value: str | float


class Provider(Protocol):
    name: str
    kind: str
    """The kind of individual it knows."""

    async def places(self) -> list[Place]: ...

    async def happened(self) -> list[PlaceEvent]:
        """What happened since this was last asked, oldest first, and at first
        all it remembers. It can wait for something to happen."""
        ...

    async def individuals(self, language: str | None) -> list[KnownIndividual]:
        """Everyone it knows, with what alerts can tell of each in this
        language."""
        ...

    async def facts(self, name: str) -> list[Fact]:
        """What it knows of one, if it knows that one."""
        ...
