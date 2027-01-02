"""What every part of the API needs."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Annotated

from fastapi import Depends
from fastapi.responses import FileResponse, StreamingResponse
from starlette.requests import HTTPConnection

from aidetector.server.access import COOKIE, LOCAL, is_local, of_another_site
from aidetector.server.downloads.zipping import Entry, zipped
from aidetector.server.installation import Installation
from aidetector.server.problems import Problem


def _installation(connection: HTTPConnection) -> Installation:
    return connection.app.state.installation


Server = Annotated[Installation, Depends(_installation)]


# ---- who asks ---------------------------------------------------------------------------


def asking(connection: HTTPConnection, server: Server) -> str | None:
    """The device that asks: `local` for this computer, a paired device's ID,
    or None for any other."""
    headers = connection.headers
    if is_local(connection.client and connection.client.host, headers):
        return LOCAL
    scheme, _, key = headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        key = "" if of_another_site(headers) else connection.cookies.get(COOKIE, "")
    device = server.access.device(key)
    return device.id if device else None


Device = Annotated[str | None, Depends(asking)]


def known(device: Device) -> None:
    """Every other device pairs first."""
    if not device:
        raise Problem("pair_first", status=401)


def this_computer(device: Device) -> None:
    if device != LOCAL:
        raise Problem("this_computer_only", status=403)


# ---- files ------------------------------------------------------------------------------


def saved_as(name: str, entries: Iterable[Entry]) -> StreamingResponse:
    """A ZIP to save, under a name with today's date."""
    file = f"AI-Detector-{name}-{date.today().isoformat()}.zip"
    return StreamingResponse(
        zipped(entries),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{file}"'},
    )


def shown(file: str | object, media_type: str, seconds: int = 0) -> FileResponse:
    """A picture or clip, which the app may keep for so long."""
    kept = f"private, max-age={seconds}" if seconds else "no-cache"
    return FileResponse(
        str(file), media_type=media_type, headers={"Cache-Control": kept}
    )
