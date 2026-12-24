"""Who there are: their names and pictures, where they are, and what else is
known of them."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Annotated

from fastapi import APIRouter
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from aidetector.configuration.common import Point
from aidetector.contract.individuals import CameraView
from aidetector.contract.shape import SightingId
from aidetector.server.api.access import VERSION
from aidetector.server.api.common import Server, saved_as, shown
from aidetector.server.api.recognition import exits
from aidetector.server.api.snapshot import Edit
from aidetector.server.downloads.exports import named_pictures
from aidetector.server.individuals import Overview, SightingDetail
from aidetector.server.problems import Problem
from aidetector.server.providers.agrigate import Agrigate
from aidetector.server.providers.following import connected
from aidetector.server.providers.provider import Unanswered
from aidetector.server.settings.kinds import Fact, Milestone, Value

router = APIRouter()

DAY = 24 * 60 * 60
Name = Annotated[str, Field(min_length=1, max_length=80, pattern=r"\S")]


@router.get("/individuals/{kind}")
async def overview(kind: str, server: Server) -> Overview:
    return await asyncio.to_thread(server.individuals.of(kind).overview)


@router.get("/individuals/{kind}/names")
def names(kind: str, server: Server) -> list[str]:
    """To choose from while giving one."""
    return server.individuals.of(kind).names()


class Facts(BaseModel):
    """What the connected systems know of one, in the texts of its kind."""

    facts: list[Fact]
    moments: list[Milestone]
    since: str | None
    """Since when these are, when the first of them is where that begins."""


@router.get("/individuals/{kind}/facts/{name}")
async def facts(kind: str, name: str, server: Server, edit: Edit) -> Facts:
    fields: dict[str, Value] = {}
    for system in connected(server.client, server.settings).values():
        if system.kind == kind:
            # Where it is connected says why one does not answer.
            with contextlib.suppress(Unanswered):
                fields |= await system.fields(name)
    if not (teller := server.teller(kind, edit.language)):
        return Facts(facts=[], moments=[], since=None)
    return Facts(
        facts=teller.page(fields),
        moments=teller.moments(fields),
        since=teller.since(fields),
    )


# ---- naming -----------------------------------------------------------------------------


class Sightings(BaseModel):
    sightings: Annotated[list[SightingId], Field(min_length=1)]


class Naming(Sightings):
    name: Name
    confirmed: bool = False
    """A Yes to the name that the detector suggested."""


class Named(BaseModel):
    name: str
    """As it is spelled already."""


@router.post("/individuals/{kind}/name")
def give_name(kind: str, body: Naming, server: Server) -> Named:
    folder = server.individuals.of(kind)
    return Named(name=folder.name(body.sightings, body.name, body.confirmed))


@router.post("/individuals/{kind}/unname", status_code=204)
def take_name_off(kind: str, body: Sightings, server: Server) -> None:
    server.individuals.of(kind).unname(body.sightings)


class Removal(BaseModel):
    name: str | None
    """None removes everyone."""


@router.post("/individuals/{kind}/remove", status_code=204)
def remove(kind: str, body: Removal, server: Server) -> None:
    server.individuals.of(kind).remove(body.name)


# ---- pictures ---------------------------------------------------------------------------


@router.get("/individuals/{kind}/sightings/{id}")
def sighting(kind: str, id: str, server: Server) -> SightingDetail:
    return server.individuals.of(kind).sighting(id)


@router.get("/individuals/{kind}/sightings/{id}/{picture}")
def picture(kind: str, id: str, picture: str, server: Server) -> FileResponse:
    file = server.individuals.of(kind).picture(id, picture)
    # The pictures of a sighting never change.
    return shown(file, "image/jpeg", DAY)


class PictureCount(BaseModel):
    pictures: int


@router.get("/named-pictures/count")
async def count_named(server: Server) -> PictureCount:
    def count() -> int:
        folders = server.individuals.all()
        return sum(each.file.crops for folder in folders for each in folder.named())

    return PictureCount(pictures=await asyncio.to_thread(count))


@router.get("/named-pictures")
def export(server: Server) -> StreamingResponse:
    folders = [folder for folder in server.individuals.all() if folder.named()]
    if not folders:
        raise Problem("nobody_named", status=404)
    return saved_as("identities", named_pictures(folders, VERSION))


# ---- the floor from above ---------------------------------------------------------------


class MapExit(BaseModel):
    name: str
    at: Point
    """In the camera's picture."""


class MapCamera(BaseModel):
    view: CameraView
    exits: list[MapExit]


class Floor(BaseModel):
    """A floor that more cameras see, to show on it who is where."""

    kind: str
    picture: str
    drawn: float
    """When, so that a new one is noticed."""
    width: float
    height: float
    size: float
    level: float
    cameras: dict[str, MapCamera]


@router.get("/maps")
def maps(server: Server) -> list[Floor]:
    settings = server.settings
    places = exits(settings, server.individuals.of(Agrigate.kind))
    found = []
    for kind in settings.individuals:
        for floor in server.individuals.of(kind).maps():
            cameras = {
                id: MapCamera(
                    view=view,
                    exits=[
                        MapExit(name=name, at=at)
                        for name, seen in places.items()
                        if id in seen and (at := seen[id].at)
                    ],
                )
                for id, view in floor.cameras.items()
                if id in settings.cameras
            }
            if len(cameras) > 1:
                about = floor.model_dump(exclude={"cameras", "places"})
                found.append(Floor(kind=kind, **about, cameras=cameras))
    return found


@router.get("/maps/{kind}/{picture}")
def map_picture(
    kind: str, picture: str, server: Server, drawn: float = 0
) -> FileResponse:
    """`drawn` changes its address when it is drawn again, for an app that keeps
    the pictures it showed."""
    return shown(server.individuals.of(kind).map_picture(picture), "image/webp")
