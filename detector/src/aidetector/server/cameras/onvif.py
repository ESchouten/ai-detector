"""ONVIF, the language most cameras tell their stream addresses and
themselves in."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import httpx
from onvif import ONVIFCamera
from onvif.exceptions import ONVIFAuthError, ONVIFError
from wsdiscovery import QName, WSDiscovery

from aidetector.server.cameras.network import (
    is_open,
    local_addresses,
    mac_address,
    neighbours,
)
from aidetector.server.logs import redact
from aidetector.server.problems import Problem

logger = logging.getLogger(__name__)

PORTS = (80, 8000, 8080, 2020, 8899)
"""Where cameras and recorders answer ONVIF: the standard port, then Reolink's and other makers' own."""
DATE_REQUEST = (
    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body>'
    '<GetSystemDateAndTime xmlns="http://www.onvif.org/ver10/device/wsdl"/></s:Body></s:Envelope>'
)
NAME_SCOPE = "onvif://www.onvif.org/name/"


@dataclass(frozen=True)
class Found:
    address: str
    name: str


@dataclass(frozen=True)
class Profile:
    token: str
    name: str


@dataclass(frozen=True)
class Stream:
    source: str
    profiles: list[Profile]
    onvif: dict[str, str] | None


def device_address(value: str) -> str:
    """http://host[:port]/path of a device, from what a person typed."""
    parts = urlsplit(value if "://" in value else f"http://{value}")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise Problem("camera_address_invalid")
    if parts.username or parts.password:
        raise Problem("camera_login_in_address")
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path or "/onvif/device_service", "", "")
    )


def with_login(value: str, username: str = "", password: str = "") -> str:
    parts = urlsplit(value.strip())
    if (
        parts.scheme.lower() not in ("rtsp", "rtsps", "http", "https")
        or not parts.hostname
    ):
        raise Problem("camera_stream_invalid")
    if not (username or password):
        return parts.geturl()
    host = parts.netloc.rpartition("@")[2]
    login = f"{quote(username, safe='')}:{quote(password, safe='')}@"
    return urlunsplit(parts._replace(netloc=login + host))


def login_of(source: str) -> tuple[str, str]:
    parts = urlsplit(source)
    return unquote(parts.username or ""), unquote(parts.password or "")


def _named(scopes: list[str], fallback: str) -> str:
    for scope in scopes:
        if scope.startswith(NAME_SCOPE):
            return unquote(scope[len(NAME_SCOPE) :]) or fallback
    return fallback


def _announced() -> list[Found]:
    """The cameras that answer the call on the networks; some never do."""
    discovery = WSDiscovery()
    discovery.start()
    try:
        services = discovery.searchServices(
            types=[
                QName(
                    "http://www.onvif.org/ver10/network/wsdl", "NetworkVideoTransmitter"
                )
            ],
            timeout=5,
        )
    finally:
        discovery.stop()
    found = []
    for service in services:
        scopes = [str(scope.getValue()) for scope in service.getScopes()]
        for value in service.getXAddrs():
            try:
                address = device_address(value)
            except Problem:
                continue
            host = urlsplit(address).hostname or address
            found.append(Found(address, _named(scopes, host)))
            break
    return found


async def _speaks_onvif(client: httpx.AsyncClient, address: str) -> bool:
    """Whether an address answers the one ONVIF question that needs no login."""
    try:
        response = await client.post(
            address,
            content=DATE_REQUEST,
            headers={"Content-Type": "application/soap+xml; charset=utf-8"},
            timeout=2,
        )
        return "GetSystemDateAndTimeResponse" in response.text
    except httpx.HTTPError:
        return False


async def cameras_at(
    client: httpx.AsyncClient, hosts: list[str], ports=PORTS
) -> list[Found]:
    """The cameras among some addresses, asked directly: a firewall may drop the call."""

    async def at(host: str) -> Found | None:
        for port in ports:
            address = (
                f"http://{host}{'' if port == 80 else f':{port}'}/onvif/device_service"
            )
            if await is_open(host, port) and await _speaks_onvif(client, address):
                return Found(address, host)
        return None

    return [
        found for found in await asyncio.gather(*(at(host) for host in hosts)) if found
    ]


class Search:
    """One search at a time; who asks meanwhile gets the same answer."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self._pending: asyncio.Task[tuple[list[Found], bool]] | None = None

    async def __call__(self) -> tuple[list[Found], bool]:
        """The cameras, and whether the search was complete."""
        if self._pending is None:
            self._pending = asyncio.create_task(self._search())
            self._pending.add_done_callback(lambda _: setattr(self, "_pending", None))
        return await asyncio.shield(self._pending)

    async def _search(self) -> tuple[list[Found], bool]:
        local = local_addresses()
        hosts = list(
            dict.fromkeys(host for _, address in local for host in neighbours(address))
        )
        complete = True
        try:
            announced = await asyncio.to_thread(_announced)
        except OSError as error:
            logger.warning("Cameras could not be called on the network: %s", error)
            announced, complete = [], False
        asked = await cameras_at(self.client, hosts)
        found = {urlsplit(camera.address).hostname: camera for camera in announced}
        for camera in asked:
            found.setdefault(urlsplit(camera.address).hostname, camera)
        logger.info(
            "Camera search on %d connection(s): %d announced, %d answered when asked, %d listed",
            len(local),
            len(announced),
            len(asked),
            len(found),
        )
        return sorted(
            found.values(), key=lambda camera: camera.name.casefold()
        ), complete


def _device(address: str, username: str, password: str) -> ONVIFCamera:
    parts = urlsplit(address)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return ONVIFCamera(
        parts.hostname or "", port, username or None, password or None, adjust_time=True
    )


def _failure(address: str, error: BaseException) -> Problem:
    said = redact(str(error))
    logger.warning("Camera at %s did not connect: %s", urlsplit(address).netloc, said)
    if isinstance(error, ONVIFAuthError) or re.search(
        r"\b(401|403)\b|unauthori[sz]ed|not ?authori[sz]ed|authentication|sender not authorized",
        said,
        re.I,
    ):
        return Problem("camera_login_refused")
    if isinstance(error, (TimeoutError, OSError, httpx.TimeoutException)) or re.search(
        r"timed? ?out|refused|unreachable", said, re.I
    ):
        return Problem("camera_no_answer")
    return Problem("camera_not_connected")


async def resolve(
    address: str, username: str, password: str, profile: str | None = None
) -> Stream:
    """The stream of a device's channel, the first one unless another is chosen."""
    address = device_address(address)
    device = _device(address, username, password)
    try:
        # A recorder with many channels can take well over ten seconds to list them.
        async with asyncio.timeout(40):
            await device.update_xaddrs()
            media = await device.create_media_service()
            profiles = [
                Profile(str(p.token), str(p.Name) if p.Name else f"Camera {p.token}")
                for p in await media.GetProfiles()
            ]
            if not profiles:
                raise Problem("camera_no_stream")
            chosen = profile or profiles[0].token
            if all(p.token != chosen for p in profiles):
                raise Problem("camera_channel_gone", status=404)
            uri = await media.GetStreamUri(
                {
                    "StreamSetup": {
                        "Stream": "RTP-Unicast",
                        "Transport": {"Protocol": "RTSP"},
                    },
                    "ProfileToken": chosen,
                }
            )
    except Problem:
        raise
    except (ONVIFError, OSError, TimeoutError, httpx.HTTPError, ValueError) as error:
        raise _failure(address, error) from error
    finally:
        await device.close()
    if not getattr(uri, "Uri", None):
        raise Problem("camera_no_stream_address")
    return Stream(
        source=with_login(uri.Uri, username, password),
        profiles=profiles,
        onvif={"address": address, "profile": chosen},
    )


async def identity(address: str, username: str, password: str) -> dict[str, Any]:
    """The serial number and MAC address a device gives of itself, as far as it does."""
    device = _device(address, username, password)
    found: dict[str, Any] = {}
    try:
        async with asyncio.timeout(20):
            await device.update_xaddrs()
            management = await device.create_devicemgmt_service()
            information = await management.GetDeviceInformation()
            if serial := str(information.SerialNumber or "").strip():
                found["serial"] = serial
            try:
                interfaces = await management.GetNetworkInterfaces()
            except ONVIFError:
                interfaces = []
            for interface in interfaces:
                info = getattr(interface, "Info", None)
                if mac := mac_address(getattr(info, "HwAddress", None)):
                    found["mac"] = mac
                    break
    except (
        ONVIFError,
        OSError,
        TimeoutError,
        httpx.HTTPError,
        ValueError,
        AttributeError,
    ):
        return {}
    finally:
        await device.close()
    return found
