"""What takes the disk's space, and making room."""

from __future__ import annotations

import asyncio
from datetime import date

from fastapi import APIRouter
from pydantic import BaseModel

from aidetector.server.api.common import Server
from aidetector.server.problems import Problem
from aidetector.server.storage import size_of, space_for

router = APIRouter(prefix="/storage")


class Storage(BaseModel):
    """In bytes."""

    free: int
    total: int
    low: bool


@router.get("")
def storage(server: Server) -> Storage:
    space = space_for(server.paths.detections)
    return Storage(free=space.free, total=space.total, low=space.low)


class Used(BaseModel):
    """In bytes, by what it is for."""

    recordings: int
    individuals: int
    models: int
    named: int
    """How many sightings have a name."""
    unnamed: int


@router.get("/used")
async def used(server: Server) -> Used:
    """Takes a while with many recordings."""

    def count() -> Used:
        counts = [folder.counts() for folder in server.individuals.all()]
        return Used(
            recordings=size_of(server.paths.detections),
            individuals=size_of(server.paths.individuals),
            models=size_of(server.paths.models),
            named=sum(named for named, _ in counts),
            unnamed=sum(unnamed for _, unnamed in counts),
        )

    return await asyncio.to_thread(count)


def _past(day: date) -> date:
    if day > date.today():
        raise Problem("date_in_future")
    return day


class Before(BaseModel):
    count: int
    agreed: str
    """Stands for exactly these recordings, to remove no other."""


@router.get("/recordings")
async def before(day: date, server: Server) -> Before:
    """The recordings from before a day."""
    count, agreed = await asyncio.to_thread(server.archive.before, _past(day))
    return Before(count=count, agreed=agreed)


class OldRemoval(BaseModel):
    before: date
    agreed: str


@router.post("/recordings/remove")
async def remove(body: OldRemoval, server: Server) -> Before:
    """Answers with what is left from before that day."""
    day = _past(body.before)
    await asyncio.to_thread(server.archive.remove_before, day, body.agreed)
    return await before(day, server)


@router.post("/models/clear", status_code=204)
async def clear_models(server: Server) -> None:
    settings = await server.read()
    await server.supervisor.while_off(asyncio.to_thread(server.models.clear, settings))
