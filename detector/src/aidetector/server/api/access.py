"""Pairing a device, and the devices that may open the app."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field

from aidetector.server.about import PREVIEW, VERSION
from aidetector.server.access import COOKIE, LOCAL, YEAR
from aidetector.server.api.common import The, device, local_only
from aidetector.server.cameras.network import lan_addresses

router = APIRouter(tags=["access"])


class AccessState(BaseModel):
    """Whether this device may open the app, and what it runs."""

    device: Literal["local", "paired", "unpaired"]
    version: str
    preview: bool


@router.get("/access")
def access(request: Request) -> AccessState:
    found = request.state.device
    state = "local" if found == LOCAL else "paired" if found else "unpaired"
    return AccessState(device=state, version=VERSION, preview=PREVIEW)


class PairRequest(BaseModel):
    code: Annotated[str, Field(pattern=r"^\s*\d{6}\s*$")]
    name: Annotated[str, Field(max_length=80)] = ""


class Paired(BaseModel):
    key: str
    """For an app to send as `Authorization: Bearer <key>`; a browser gets it as a cookie."""
    id: str


@router.post("/pair")
def pair(
    body: PairRequest, request: Request, response: Response, server: The
) -> Paired:
    key, paired = server.access.pair(body.code, body.name)
    response.set_cookie(
        COOKIE,
        key,
        max_age=YEAR,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )
    return Paired(key=key, id=paired.id)


class Device(BaseModel):
    id: str
    name: str
    created: float
    expires: float
    this: bool
    """The device that asks."""


@router.get("/devices")
def devices(server: The, asking: Annotated[str, Depends(device)]) -> list[Device]:
    return [
        Device(
            id=d.id,
            name=d.name,
            created=d.created,
            expires=d.expires,
            this=d.id == asking,
        )
        for d in server.access.devices()
    ]


@router.delete("/devices/{id}", status_code=204)
def revoke(id: str, server: The) -> None:
    server.access.revoke(id)


class PairingCode(BaseModel):
    code: str
    expires: float
    addresses: list[str]
    """Where the device to pair finds this server: by name, then by each address."""


@router.post("/devices/pairing", dependencies=[Depends(local_only)])
def pairing(server: The, request: Request) -> PairingCode:
    """A code that pairs one device in the next five minutes; only this computer gives one."""
    code, expires = server.access.create_pairing()
    port = request.url.port
    suffix = f":{port}" if port not in (None, 80) else ""
    return PairingCode(
        code=code,
        expires=expires,
        addresses=[
            f"{host}{suffix}" for host in ("aidetector.local", *lan_addresses())
        ],
    )
