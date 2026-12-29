"""Pairing a device, and the devices that may open the app."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field

from aidetector.server.access import COOKIE, LOCAL, YEAR
from aidetector.server.api.common import Device, Server, this_computer
from aidetector.server.cameras.network import reachable_addresses
from aidetector.version import PREVIEW, REF_NAME

VERSION = re.sub(r"^v(?=\d)", "", REF_NAME)

open_router = APIRouter()
"""What a device may ask before it is paired."""
router = APIRouter()


class Access(BaseModel):
    device: Literal["local", "paired", "unpaired"]
    version: str
    preview: bool


@open_router.get("/access")
def access(device: Device) -> Access:
    kind = "local" if device == LOCAL else "paired" if device else "unpaired"
    return Access(device=kind, version=VERSION, preview=PREVIEW)


class PairingRequest(BaseModel):
    code: str
    name: Annotated[str, Field(max_length=80)] = ""


class Paired(BaseModel):
    key: str
    """For an app to send as a bearer token. A browser gets it as a cookie."""


@open_router.post("/pair")
def pair(
    body: PairingRequest, request: Request, response: Response, server: Server
) -> Paired:
    key, _ = server.access.pair(body.code, body.name)
    response.set_cookie(
        COOKIE,
        key,
        max_age=YEAR,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )
    return Paired(key=key)


class PairedDevice(BaseModel):
    id: str
    name: str
    paired: float
    """In seconds since the epoch."""
    this: bool
    """It is the one that asks."""
    alerts: bool
    """It is a phone that takes alerts."""


@router.get("/devices")
def devices(server: Server, device: Device) -> list[PairedDevice]:
    return [
        PairedDevice(
            id=d.id,
            name=d.name,
            paired=d.created / 1000,
            this=d.id == device,
            alerts=d.push is not None,
        )
        for d in server.access.devices()
    ]


@router.delete("/devices/{id}", status_code=204)
def forget(id: str, server: Server) -> None:
    server.access.revoke(id)


class PairingCode(BaseModel):
    code: str
    expires: float
    addresses: list[str]
    """Where another device finds this server, the easiest first."""


@router.post("/devices/pairing", dependencies=[Depends(this_computer)])
def pairing(server: Server, request: Request) -> PairingCode:
    pairing = server.access.begin_pairing()
    port = f":{request.url.port}" if request.url.port not in {None, 80} else ""
    hosts = ["aidetector.local", *reachable_addresses()]
    return PairingCode(
        code=pairing.code,
        expires=pairing.expires,
        addresses=[f"http://{host}{port}" for host in hosts],
    )
