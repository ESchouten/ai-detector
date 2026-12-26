"""Finds cameras by ONVIF, the language in which most of them say where their
stream is and who they are. `asking` asks one of them that."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import httpx
from wsdiscovery import QName, WSDiscovery

from aidetector.server.cameras.network import everyone, is_open
from aidetector.server.problems import Problem

logger = logging.getLogger(__name__)

PORTS = (80, 8000, 8080, 2020, 8899)
"""The standard one, then those of Reolink and other makers."""
SERVICE = "/onvif/device_service"
NAME = "onvif://www.onvif.org/name/"
CAMERA = QName("http://www.onvif.org/ver10/network/wsdl", "NetworkVideoTransmitter")
WHAT_TIME_IS_IT = """\
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body>
<GetSystemDateAndTime xmlns="http://www.onvif.org/ver10/device/wsdl"/>
</s:Body></s:Envelope>"""
"""The one question every device answers without a login."""


@dataclass(frozen=True)
class Found:
    address: str
    name: str

    @property
    def host(self) -> str:
        return urlsplit(self.address).hostname or self.address


# ---- addresses --------------------------------------------------------------------------


def device_address(typed: str) -> str:
    """Where a device answers, from what a person typed or it announced."""
    parts = urlsplit(typed if "://" in typed else f"http://{typed}")
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise Problem("camera_address_invalid")
    if parts.username or parts.password:
        raise Problem("camera_login_in_address")
    return urlunsplit((parts.scheme, parts.netloc, parts.path or SERVICE, "", ""))


def with_login(stream: str, username: str = "", password: str = "") -> str:
    parts = urlsplit(stream.strip())
    if parts.scheme not in {"rtsp", "rtsps", "http", "https"} or not parts.hostname:
        raise Problem("camera_stream_invalid")
    if not username and not password:
        return parts.geturl()
    host = parts.netloc.rpartition("@")[2]
    login = f"{quote(username, safe='')}:{quote(password, safe='')}"
    return urlunsplit(parts._replace(netloc=f"{login}@{host}"))


def login_of(source: str) -> tuple[str, str]:
    parts = urlsplit(source)
    return unquote(parts.username or ""), unquote(parts.password or "")


# ---- finding cameras --------------------------------------------------------------------


def _called_out() -> list[Found]:
    """The cameras that answer when the whole network is asked; some never do."""
    discovery = WSDiscovery()
    discovery.start()
    try:
        services = discovery.searchServices(types=[CAMERA], timeout=5)
    finally:
        discovery.stop()
    found = []
    for service in services:
        names = [str(scope.getValue()) for scope in service.getScopes()]
        name = next((unquote(n[len(NAME) :]) for n in names if n.startswith(NAME)), "")
        for address in service.getXAddrs():
            with contextlib.suppress(Problem):
                camera = Found(device_address(address), name)
                found.append(Found(camera.address, name or camera.host))
                break
    return found


async def _camera_at(client: httpx.AsyncClient, host: str) -> Found | None:
    """The camera at an address, if there is one that speaks ONVIF."""
    for port in PORTS:
        if not await is_open(host, port):
            continue
        address = f"http://{host}{'' if port == 80 else f':{port}'}{SERVICE}"
        with contextlib.suppress(httpx.HTTPError):
            answer = await client.post(
                address,
                content=WHAT_TIME_IS_IT,
                headers={"Content-Type": "application/soap+xml; charset=utf-8"},
                timeout=2,
            )
            if "GetSystemDateAndTimeResponse" in answer.text:
                return Found(address, host)
    return None


async def cameras_at(client: httpx.AsyncClient, hosts: list[str]) -> list[Found]:
    """The cameras among some addresses, asked one by one: a firewall may stop
    a question to everyone."""
    asked = await asyncio.gather(*(_camera_at(client, host) for host in hosts))
    return [camera for camera in asked if camera]


class Search:
    """Looks for cameras once at a time; who asks meanwhile gets the same answer."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self._looking: asyncio.Task[tuple[list[Found], bool]] | None = None

    async def __call__(self) -> tuple[list[Found], bool]:
        """The cameras, and whether that can be all of them."""
        if not self._looking or self._looking.done():
            self._looking = asyncio.create_task(self._look())
        return await asyncio.shield(self._looking)

    async def _look(self) -> tuple[list[Found], bool]:
        complete, announced = True, []
        try:
            announced = await asyncio.to_thread(_called_out)
        except OSError as error:
            logger.warning("The network could not be asked for cameras: %s", error)
            complete = False
        asked = await cameras_at(self.client, everyone())
        found = {camera.host: camera for camera in [*asked, *announced]}
        logger.info(
            "Camera search: %d announced themselves, %d answered, %d in all",
            len(announced),
            len(asked),
            len(found),
        )
        return sorted(found.values(), key=lambda c: c.name.casefold()), complete
