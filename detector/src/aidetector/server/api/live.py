"""One WebSocket per app for all that changes by itself: the pictures of the
cameras looked at, what the detectors find in them, and the monitoring status.

The app sends what it looks at, as often as that changes:
`{"pictures": [camera, ...], "frames": [camera, ...]}`. It is sent:

- a picture as a binary message: the camera's ID, a newline, and the JPEG;
  only the newline for a camera that shows nothing now,
- `{"type": "frame", ...}` as the detector tells it, and
  `{"type": "cleared", "camera": ...}` once that no longer holds,
- `{"type": "status", ...}` at once and whenever it changes.

A connection that falls behind gets the newest of each and misses what was between.
"""

import asyncio
import contextlib
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from aidetector.contract.messages import LiveFrame
from aidetector.server.api.common import device_of
from aidetector.server.live import Cleared, LiveHub, Picture, Viewer
from aidetector.server.supervisor import Supervisor

router = APIRouter(tags=["live"])

STATUS_EVERY = 1.0


class Looking(BaseModel):
    pictures: list[str] = []
    frames: list[str] = []


async def _listen(socket: WebSocket, live: LiveHub, viewer: Viewer) -> None:
    while True:
        try:
            looking = Looking.model_validate_json(await socket.receive_text())
        except ValidationError:
            continue
        live.watch(viewer, set(looking.pictures), set(looking.frames))


async def _status(socket: WebSocket, supervisor: Supervisor) -> None:
    sent = None
    while True:
        now = supervisor.status().model_dump_json()
        if now != sent:
            await socket.send_text(f'{{"type":"status","status":{now}}}')
            sent = now
        await asyncio.sleep(STATUS_EVERY)


async def _send(socket: WebSocket, viewer: Viewer) -> None:
    while True:
        for sent in await viewer.next():
            match sent:
                case Picture(camera, jpeg):
                    await socket.send_bytes(camera.encode() + b"\n" + (jpeg or b""))
                case Cleared(camera):
                    await socket.send_text(
                        json.dumps({"type": "cleared", "camera": camera})
                    )
                case LiveFrame():
                    await socket.send_text(sent.model_dump_json())


@router.websocket("/live")
async def live(socket: WebSocket) -> None:
    if device_of(socket) is None:
        await socket.close(code=4401)
        return
    server = socket.app.state.server
    await socket.accept()
    viewer = Viewer()
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(_listen(socket, server.live, viewer))
            group.create_task(_status(socket, server.supervisor))
            group.create_task(_send(socket, viewer))
    except* (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        server.live.leave(viewer)
        with contextlib.suppress(RuntimeError):
            await socket.close()
