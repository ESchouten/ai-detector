"""The recordings, as people look through them and say what they make of them."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from aidetector.server.api.common import Server, saved_as, shown
from aidetector.server.downloads.exports import recordings
from aidetector.server.problems import Problem
from aidetector.server.recordings import (
    Filter,
    Page,
    Recording,
    presets_of_categories,
)

router = APIRouter(prefix="/recordings")

HOUR = 60 * 60

type Wanted = Annotated[Filter, Query()]


class Category(BaseModel):
    """Recordings that belong together, by the folder they are in."""

    id: str
    preset: str | None
    """What its detectors look for, when that is one thing."""


@router.get("/categories")
async def categories(server: Server) -> list[Category]:
    presets = presets_of_categories(server.settings)
    found = await asyncio.to_thread(server.archive.categories)
    return [Category(id=category, preset=presets.get(category)) for category in found]


@router.get("")
async def page(
    server: Server,
    filter: Wanted,
    after: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> Page:
    def read() -> Page:
        name_of = server.individuals.name_of()
        return server.archive.page(filter, after, limit, name_of)

    return await asyncio.to_thread(read)


@router.get("/export")
async def export(
    server: Server, filter: Wanted, photos_only: bool = False
) -> StreamingResponse:
    name_of = await asyncio.to_thread(server.individuals.name_of)
    found = await asyncio.to_thread(server.archive.find, filter, name_of)
    if not found:
        raise Problem("no_recordings", status=404)
    return saved_as("recordings", recordings(server.archive, found, photos_only))


@router.get("/{id:path}/media/{file}")
def media(id: str, file: str, server: Server) -> FileResponse:
    path, kind = server.archive.media(server.archive.address(id), file)
    return shown(path, kind, HOUR)


class Review(BaseModel):
    right: bool | None
    """Whether the detector was right; None takes that back."""


@router.put("/{id:path}/review")
def review(id: str, body: Review, server: Server) -> Recording:
    server.archive.review(server.archive.address(id), body.right, "web")
    return _recording(id, server)


@router.get("/{id:path}")
def one(id: str, server: Server) -> Recording:
    return _recording(id, server)


def _recording(id: str, server: Server) -> Recording:
    name_of = server.individuals.name_of()
    return server.archive.read(server.archive.address(id), name_of)


@router.delete("/{id:path}", status_code=204)
def remove(id: str, server: Server) -> None:
    server.archive.remove(server.archive.address(id))
