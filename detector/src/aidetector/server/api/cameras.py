"""Cameras: finding them, connecting one, its check picture, saving it, and
when each was watched."""

import asyncio
from datetime import datetime, timedelta
from enum import IntEnum
from typing import Annotated

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from aidetector.server.api.common import The
from aidetector.server.cameras import onvif
from aidetector.server.history import Stretch
from aidetector.server.problems import Problem, gone
from aidetector.server.recordings import Recording
from aidetector.server.settings import edits

router = APIRouter(tags=["cameras"])

Text = Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")]


class Found(BaseModel):
    address: str
    name: str


class Search(BaseModel):
    cameras: list[Found]
    complete: bool
    """False when the network could not be called on, so some may be missing."""


@router.post("/cameras/search")
async def search(server: The) -> Search:
    found, complete = await server.search()
    return Search(
        cameras=[Found(address=f.address, name=f.name) for f in found],
        complete=complete,
    )


class Connection(BaseModel):
    """A camera as a person gives it: a device's address and login, or a stream address."""

    address: str = ""
    username: str = ""
    password: str = ""
    stream: str = ""
    profile: str | None = None
    """The channel to stream, of a device with more."""


class Profile(BaseModel):
    token: str
    name: str


class Onvif(BaseModel):
    address: str
    profile: str | None = None


class Stream(BaseModel):
    source: str
    profiles: list[Profile]
    onvif: Onvif | None


@router.post("/cameras/connect")
async def connect(body: Connection) -> Stream:
    """The stream address of a camera, and its channels."""
    if body.stream.strip():
        return Stream(
            source=onvif.with_login(body.stream, body.username, body.password),
            profiles=[],
            onvif=None,
        )
    if not body.address.strip():
        raise Problem("camera_address_invalid")
    stream = await onvif.resolve(
        body.address, body.username, body.password, body.profile
    )
    return Stream(
        source=stream.source,
        profiles=[Profile(token=p.token, name=p.name) for p in stream.profiles],
        onvif=Onvif(**stream.onvif) if stream.onvif else None,
    )


class CheckRequest(BaseModel):
    source: Text


class Check(BaseModel):
    id: str
    """The check to save the camera with, and of its picture."""


@router.post("/cameras/checks")
async def check(body: CheckRequest, server: The) -> Check:
    """Takes a picture of the camera; its address is saved only once it showed one."""
    return Check(id=await server.checks.check(onvif.with_login(body.source)))


@router.get("/cameras/checks/{id}/picture.jpg")
def check_picture(id: str, server: The) -> FileResponse:
    picture = server.checks.picture(id)
    if picture is None or not picture.is_file():
        raise gone("check")
    return FileResponse(
        picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"}
    )


class Camera(BaseModel):
    id: str
    name: str
    source: str
    onvif: Onvif | None = None
    detectors: list[str]
    """The detectors that watch it, by ID."""


@router.get("/cameras")
async def cameras(server: The) -> list[Camera]:
    settings = await server.read()
    return [
        Camera(
            id=id,
            name=camera["name"],
            source=camera["source"],
            onvif=camera.get("onvif"),
            detectors=[
                d
                for d, detector in settings["detectors"].items()
                if id in detector["cameras"]
            ],
        )
        for id, camera in settings["cameras"].items()
    ]


class CameraChange(BaseModel):
    name: Text
    source: Text
    check: str | None = None
    """The check that showed a picture at this address, for a new address."""
    onvif: Onvif | None = None
    """Where it answers ONVIF; None for one whose stream address was typed."""


class Saved(BaseModel):
    id: str


async def _save(server, id: str | None, body: CameraChange) -> Saved:
    settings = await server.read()
    if id is None or settings["cameras"].get(id, {}).get("source") != body.source:
        server.checks.confirm(body.check, body.source)
    onvif_settings = body.onvif.model_dump(exclude_none=True) if body.onvif else None
    saved = await server.update(
        lambda s: edits.save_camera(
            s, id, body.name.strip(), body.source, onvif_settings
        )
    )
    return Saved(id=saved)


@router.post("/cameras")
async def add(body: CameraChange, server: The) -> Saved:
    return await _save(server, None, body)


@router.put("/cameras/{id}")
async def change(id: str, body: CameraChange, server: The) -> Saved:
    return await _save(server, id, body)


@router.delete("/cameras/{id}", status_code=204)
async def remove(id: str, server: The) -> None:
    await server.update(lambda s: edits.remove_camera(s, id))


class CameraHistory(BaseModel):
    id: str
    name: str
    stretches: list[Stretch]
    recordings: list[Recording]


class History(BaseModel):
    since: datetime
    until: datetime
    cameras: list[CameraHistory]
    others: list[Recording]
    """Of a camera that was removed, or from before recordings told their camera."""


class Hours(IntEnum):
    """How far back the history goes; a query's text is read as one of these."""

    hour = 1
    day = 24
    week = 168


@router.get("/cameras/history")
async def history(server: The, hours: Hours = Hours.day) -> History:
    """When each camera was watched and what it recorded."""
    until = datetime.now().astimezone()
    since = until - timedelta(hours=hours)
    settings = await server.read()
    watched = await asyncio.to_thread(server.history.read, since, until)
    recorded = await asyncio.to_thread(server.archive.between, since, until)
    cameras = settings["cameras"]
    return History(
        since=since,
        until=until,
        cameras=[
            CameraHistory(
                id=id,
                name=camera["name"],
                stretches=watched.get(id, []),
                recordings=[r for r in recorded if r.camera == id],
            )
            for id, camera in cameras.items()
        ],
        others=[r for r in recorded if r.camera is None or r.camera not in cameras],
    )
