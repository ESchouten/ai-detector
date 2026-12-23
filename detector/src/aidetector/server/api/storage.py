"""Disk space, and clearing recordings and downloaded models."""

import asyncio
from datetime import date

from fastapi import APIRouter
from pydantic import BaseModel

from aidetector.server.api.common import The
from aidetector.server.problems import Problem
from aidetector.server.storage import clear_model_cache, disk_space

router = APIRouter(tags=["storage"])


class Space(BaseModel):
    available: int
    total: int
    low: bool


@router.get("/storage")
def space(server: The) -> Space:
    found = disk_space(server.paths.detections)
    return Space(available=found.available, total=found.total, low=found.low)


class Before(BaseModel):
    count: int
    revision: str
    """Stands for exactly these recordings, to remove them by."""


def _day(before: date) -> date:
    # Recordings are named by this computer's calendar day.
    if before > date.today():
        raise Problem("date_in_future")
    return before


@router.get("/storage/recordings")
async def before(before: date, server: The) -> Before:
    found, revision = await asyncio.to_thread(server.archive.before, _day(before))
    return Before(count=len(found), revision=revision)


class RecordingRemoval(BaseModel):
    before: date
    revision: str


@router.post("/storage/recordings/remove")
async def remove(body: RecordingRemoval, server: The) -> int:
    return await asyncio.to_thread(
        server.archive.remove_before, _day(body.before), body.revision
    )


@router.post("/storage/models/clear", status_code=204)
async def clear(server: The) -> None:
    settings = await server.read()
    await server.supervisor.while_stopped(
        lambda: asyncio.to_thread(clear_model_cache, server.paths.data, settings)
    )
