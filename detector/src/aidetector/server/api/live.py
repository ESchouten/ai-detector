"""One connection for all that changes by itself.

The app says what it looks at, whenever that changes. It is sent the pictures
of a camera as binary messages: its ID, a newline and the JPEG, or nothing
after the newline when the camera shows nothing now. All else is JSON, of which
`type` says what it is.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from typing import Literal

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from aidetector.contract.messages import LiveFrame
from aidetector.server.api.common import Device, Server
from aidetector.server.installation import Revisions
from aidetector.server.live import Cleared, Live, Picture, Viewer
from aidetector.server.monitoring.status import Status

router = APIRouter()

PAIR_FIRST = 4401
LOOK_EVERY = 1.0


class Looking(BaseModel):
    """The cameras whose pictures an app shows, and those of which it shows
    what is found."""

    pictures: set[str]
    frames: set[str]


class StatusTold(BaseModel):
    """At once, and when it changes."""

    type: Literal["status"] = "status"
    status: Status


class RevisionsTold(BaseModel):
    """At once, and when a person, here or on another device, or the detector
    changed something else."""

    type: Literal["changed"] = "changed"
    revisions: Revisions


MESSAGES = (Looking, LiveFrame, Cleared, StatusTold, RevisionsTold)


async def _listen(socket: WebSocket, live: Live, viewer: Viewer) -> None:
    while True:
        with contextlib.suppress(ValidationError):
            looking = Looking.model_validate_json(await socket.receive_text())
            live.look(viewer, looking.pictures, looking.frames)


async def _show(socket: WebSocket, viewer: Viewer) -> None:
    while True:
        for sent in await viewer.next():
            match sent:
                case Picture(camera=camera, jpeg=jpeg):
                    await socket.send_bytes(camera.encode() + b"\n" + (jpeg or b""))
                case _:
                    await socket.send_text(sent.model_dump_json())


async def _tell(socket: WebSocket, now: Callable[[], BaseModel]) -> None:
    """Sends something whenever it differs from what was sent."""
    sent = None
    while True:
        told = await asyncio.to_thread(now)
        if told != sent:
            await socket.send_text(told.model_dump_json())
            sent = told
        await asyncio.sleep(LOOK_EVERY)


@router.websocket("/live")
async def live(socket: WebSocket, server: Server, device: Device) -> None:
    await socket.accept()
    if not device:
        return await socket.close(PAIR_FIRST)
    viewer = Viewer()
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(_listen(socket, server.live, viewer))
            group.create_task(_show(socket, viewer))
            group.create_task(_tell(socket, lambda: StatusTold(status=server.status())))
            group.create_task(
                _tell(socket, lambda: RevisionsTold(revisions=server.revisions()))
            )
    except* WebSocketDisconnect:
        pass
    finally:
        server.live.leave(viewer)
