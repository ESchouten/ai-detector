"""Cameras: finding one, seeing its picture, saving it, and when it was watched."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from aidetector.configuration.settings import OnvifConfig
from aidetector.server.api.common import Server, shown
from aidetector.server.api.snapshot import Changed, Edit
from aidetector.server.cameras.onvif import with_login
from aidetector.server.monitoring.history import Stretch
from aidetector.server.problems import gone
from aidetector.server.recordings import Stage
from aidetector.server.settings.cameras import remove_camera, save_camera

router = APIRouter(prefix="/cameras")

Text = Annotated[str, Field(min_length=1, pattern=r"\S")]


# ---- finding one ------------------------------------------------------------------------


class FoundCamera(BaseModel):
    address: str
    name: str


class FoundCameras(BaseModel):
    cameras: list[FoundCamera]
    complete: bool
    """False when the network did not let all of them answer."""


@router.post("/search")
async def search(server: Server) -> FoundCameras:
    found, complete = await server.search()
    cameras = [FoundCamera(address=each.address, name=each.name) for each in found]
    return FoundCameras(cameras=cameras, complete=complete)


class CameraLogin(BaseModel):
    """The address of a device, or of a stream."""

    address: Text
    username: str = ""
    password: str = ""
    channel: str | None = None
    """Of a device with more."""


class Channel(BaseModel):
    id: str
    name: str


class CameraStream(BaseModel):
    source: str
    channels: list[Channel]
    onvif: OnvifConfig | None


@router.post("/connect")
async def connect(body: CameraLogin) -> CameraStream:
    address, login = body.address.strip(), (body.username, body.password)
    if "://" in address and not address.startswith("http"):
        source = with_login(address, *login)
        return CameraStream(source=source, channels=[], onvif=None)
    from aidetector.server.cameras.asking import stream_of

    stream = await stream_of(address, login, body.channel)
    channels = [Channel(id=each.token, name=each.name) for each in stream.profiles]
    return CameraStream(source=stream.source, channels=channels, onvif=stream.onvif)


class CheckRequest(BaseModel):
    source: Text


class Check(BaseModel):
    id: str


@router.post("/checks")
async def check(body: CheckRequest, server: Server) -> Check:
    """Takes a picture. Only an address that gave one is saved."""
    return Check(id=await server.checks.check(body.source.strip()))


@router.get("/checks/{id}/picture.jpg")
def check_picture(id: str, server: Server) -> FileResponse:
    if not (picture := server.checks.picture(id)):
        raise gone("camera_check_gone")
    return shown(picture, "image/jpeg")


# ---- saving one -------------------------------------------------------------------------


class CameraChange(BaseModel):
    name: Text
    source: Text
    onvif: OnvifConfig | None = None
    check: str | None = None
    """Of a new address."""


async def _save(edit: Edit, id: str | None, body: CameraChange) -> Changed:
    name, source = body.name.strip(), body.source.strip()
    saved = (await edit.server.read()).cameras.get(id or "")
    if not saved or saved.source != source:
        edit.server.checks.confirm(body.check, source)
    return await edit.save(lambda s: save_camera(s, id, name, source, body.onvif))


@router.post("")
async def add(body: CameraChange, edit: Edit) -> Changed:
    return await _save(edit, None, body)


@router.put("/{id}")
async def change(id: str, body: CameraChange, edit: Edit) -> Changed:
    return await _save(edit, id, body)


@router.delete("/{id}")
async def remove(id: str, edit: Edit) -> Changed:
    return await edit.change(lambda s: remove_camera(s, id))


# ---- when they were watched -------------------------------------------------------------


class Moment(BaseModel):
    """A recording, where it stands in time."""

    recording: str
    at: datetime
    category: str
    stage: Stage


class CameraHistory(BaseModel):
    watched: list[Stretch]
    recordings: list[Moment]


class History(BaseModel):
    since: datetime
    until: datetime
    cameras: dict[str, CameraHistory]


@router.get("/history")
async def history(
    server: Server, hours: Annotated[int, Query(ge=1, le=30 * 24)] = 24
) -> History:
    until = datetime.now().astimezone()
    since = until - timedelta(hours=hours)
    watched = await asyncio.to_thread(server.history.read, since, until)
    events = await asyncio.to_thread(server.archive.events, since)
    recordings: defaultdict[str, list[Moment]] = defaultdict(list)
    for event in events:
        if camera := event.metadata.camera:
            moment = Moment(
                recording=str(event.address),
                at=event.start,
                category=event.address.category,
                stage=event.stage,
            )
            recordings[camera].append(moment)
    cameras = {
        id: CameraHistory(watched=watched.get(id, []), recordings=recordings[id])
        for id in server.settings.cameras
    }
    return History(since=since, until=until, cameras=cameras)
