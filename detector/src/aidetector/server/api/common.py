"""What every part of the API needs."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, Request
from starlette.requests import HTTPConnection

from aidetector.server.access import COOKIE, LOCAL, is_local
from aidetector.server.problems import Problem
from aidetector.server.texts import language_of

if TYPE_CHECKING:
    from aidetector.server.app import Server


def _server(request: Request) -> Server:
    return request.app.state.server


if TYPE_CHECKING:
    The = Server
else:
    The = Annotated[Any, Depends(_server)]
    """The server, given to an endpoint."""


def device(request: Request) -> str:
    """Who asks: `local`, or a paired device's ID."""
    return request.state.device


def local_only(request: Request) -> None:
    """Only the app on this computer may do this, such as pair a new device."""
    if request.state.device != "local":
        raise Problem("this_computer_only", status=409)


def by_id[T](items: dict[str, T]) -> list[T | dict]:
    """A dictionary of the settings as a list, each with its ID."""
    return [{"id": id, **item} for id, item in items.items()]  # type: ignore[dict-item]


type Change[T] = Callable[[dict], T]


def device_of(request: HTTPConnection) -> str | None:
    """The device that asks: `local` for this computer, a paired device's ID,
    or None."""
    server = request.app.state.server
    peer = request.client.host if request.client else None
    if is_local(peer, request.headers.get("host", ""), request.headers):
        return LOCAL
    bearer = request.headers.get("authorization", "")
    key = bearer[7:] if bearer.lower().startswith("bearer ") else None
    if key is None:
        key = request.cookies.get(COOKIE)
        # A browser sends its cookie along to whatever page asks: only the app's own may.
        if key and request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
            return None
    device = server.access.identify(key)
    return device.id if device else None


def requested_language(request: HTTPConnection) -> str | None:
    accepted = request.headers.get("accept-language", "")
    first = accepted.split(",")[0].split(";")[0].strip()
    return language_of(first) if first else None
