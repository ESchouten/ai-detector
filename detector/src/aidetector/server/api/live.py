"""One connection for all that changes by itself.

The app says what it looks at, whenever that changes:
`{"pictures": [camera, ...], "frames": [camera, ...]}`. It is sent

- a camera's picture as a binary message: its ID, a newline and the JPEG,
  or nothing after the newline when the camera shows nothing now,
- `{"type": "frame", ...}` with what a detector sees on a camera, and
  `{"type": "cleared", "camera": ...}` when that no longer holds,
- `{"type": "status", "status": ...}`, at once and when it changes,
- `{"type": "changed", "revisions": ...}`, at once and when a person, here or
  on another device, or the detector changed something else.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from aidetector.contract.messages import LiveFrame
from aidetector.server.api.common import Device, Server
from aidetector.server.live import Cleared, Live, Picture, Viewer

router = APIRouter()

PAIR_FIRST = 4401
LOOK_EVERY = 1.0


class Looking(BaseModel):
    pictures: set[str] = set()
    frames: set[str] = set()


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
                case Cleared(camera=camera):
                    cleared = {"type": "cleared", "camera": camera}
                    await socket.send_text(json.dumps(cleared))
                case LiveFrame():
                    await socket.send_text(sent.model_dump_json())


async def _tell(
    socket: WebSocket, type: str, name: str, now: Callable[[], BaseModel]
) -> None:
    """Sends something whenever it differs from what was sent."""
    sent = None
    while True:
        value = await asyncio.to_thread(now)
        if value != sent:
            message = f'{{"type":"{type}","{name}":{value.model_dump_json()}}}'
            await socket.send_text(message)
            sent = value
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
            group.create_task(_tell(socket, "status", "status", server.status))
            group.create_task(_tell(socket, "changed", "revisions", server.revisions))
    except* WebSocketDisconnect:
        pass
    finally:
        server.live.leave(viewer)
