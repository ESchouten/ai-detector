"""Recordings: pages of them, their pictures and clips, reviews, and a ZIP."""

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from aidetector.server.api.common import The
from aidetector.server.downloads import recording_files, today, zipped
from aidetector.server.problems import Problem, gone
from aidetector.server.recordings import (
    MEDIA_TYPES,
    STAGES,
    Address,
    Filter,
    Page,
    Recording,
    Stage,
    categories_of_presets,
)

router = APIRouter(tags=["recordings"])


class Categories(BaseModel):
    categories: list[str]
    presets: dict[str, str]
    """The preset each category comes from, to colour it by."""


@router.get("/recordings/categories")
async def categories(server: The) -> Categories:
    settings = await server.read()
    return Categories(
        categories=await asyncio.to_thread(server.archive.categories),
        presets=categories_of_presets(settings),
    )


def _checked(filter: Filter) -> Filter:
    if filter.since and filter.until and filter.since > filter.until:
        raise Problem("dates_reversed")
    return filter


type Filtered = Annotated[Filter, Query()]


@router.get("/recordings")
async def page(
    server: The,
    filter: Filtered,
    offset: Annotated[int, Field(ge=0)] = 0,
    limit: Annotated[int, Field(ge=1, le=100)] = 30,
) -> Page:
    filter = _checked(filter)
    name_of = server.individuals.name_of() if filter.individual else None
    return await asyncio.to_thread(server.archive.page, filter, offset, limit, name_of)


@router.get("/recordings/count")
async def count(server: The, filter: Filtered) -> int:
    filter = _checked(filter)
    name_of = server.individuals.name_of() if filter.individual else None
    return len(await asyncio.to_thread(server.archive.locations, filter, name_of))


class Review(BaseModel):
    validated: bool | None
    """None takes a person's review off."""


@router.put("/recordings/{category}/{folder}/{timestamp}/review")
async def review(
    category: str, folder: Stage, timestamp: str, body: Review, server: The
) -> Recording:
    address = Address(category=category, folder=folder, timestamp=timestamp)
    return await asyncio.to_thread(
        server.archive.review, address, body.validated, "web"
    )


class Reviewed(BaseModel):
    address: Address
    stage: Stage


@router.post("/recordings/reviews")
async def reviews(
    addresses: Annotated[list[Address], Field(max_length=100)], server: The
) -> list[Reviewed]:
    """The stage each recording has now, as reviews elsewhere may have changed it."""

    def read() -> list[Reviewed]:
        found = []
        for address in addresses:
            review = server.archive.review_of(address)
            stage = (
                address.folder
                if review is None
                else ("approved" if review.validated else "rejected")
            )
            found.append(Reviewed(address=address, stage=stage))
        return found

    return await asyncio.to_thread(read)


@router.delete("/recordings/{category}/{folder}/{timestamp}", status_code=204)
async def remove(category: str, folder: Stage, timestamp: str, server: The) -> None:
    address = Address(category=category, folder=folder, timestamp=timestamp)
    await asyncio.to_thread(server.archive.remove, address)


@router.get("/recordings/{category}/{folder}/{timestamp}/{file}")
def media(
    category: str, folder: Stage, timestamp: str, file: str, server: The
) -> FileResponse:
    """A picture or clip of a recording, or its metadata.json; clips by parts as players ask."""
    kind = {**MEDIA_TYPES, ".json": "application/json"}.get(
        f".{file.rsplit('.', 1)[-1].lower()}"
    )
    if folder not in STAGES or kind is None:
        raise gone("recording")
    path = server.archive.path(category, folder, timestamp, file)
    if not path.is_file():
        raise gone("recording")
    return FileResponse(
        path, media_type=kind, headers={"Cache-Control": "private, max-age=30"}
    )


@router.get("/recordings/export")
async def export(
    server: The, filter: Filtered, content: Literal["all", "photos"] = "all"
) -> StreamingResponse:
    filter = _checked(filter)
    name_of = server.individuals.name_of() if filter.individual else None
    located = await asyncio.to_thread(server.archive.locations, filter, name_of)
    if not located:
        raise Problem("no_recordings", status=404)
    return StreamingResponse(
        zipped(recording_files(server.archive, located, content == "photos")),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="AI-Detector-recordings-{today()}.zip"'
        },
    )
