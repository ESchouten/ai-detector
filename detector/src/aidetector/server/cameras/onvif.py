"""ONVIF, the language in which most cameras say where their stream is and who
they are."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import httpx
from onvif import ONVIFCamera
from onvif.exceptions import ONVIFAuthError, ONVIFError
from wsdiscovery import QName, WSDiscovery

from aidetector.configuration.settings import DeviceConfig, OnvifConfig
from aidetector.server.cameras.network import everyone, is_open, mac_address
from aidetector.server.logs import redact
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
LISTED_WITHIN = 40.0
"""Seconds; a recorder with many channels takes long to list them."""
REFUSED = r"\b(401|403)\b|not ?authori[sz]ed|unauthori[sz]ed|authentication"
SILENT = r"timed? ?out|refused|unreachable"
FAILURES = (ONVIFError, OSError, httpx.HTTPError, ValueError, AttributeError)


@dataclass(frozen=True)
class Found:
    address: str
    name: str

    @property
    def host(self) -> str:
        return urlsplit(self.address).hostname or self.address


@dataclass(frozen=True)
class Profile:
    """A channel of a recorder, or another picture of the same camera."""

    token: str
    name: str


@dataclass(frozen=True)
class Stream:
    source: str
    profiles: list[Profile] = field(default_factory=list)
    onvif: OnvifConfig | None = None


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


# ---- asking one -------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def _asking(
    address: str, login: tuple[str, str], within: float
) -> AsyncGenerator[ONVIFCamera]:
    parts = urlsplit(address)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    user, password = (each or None for each in login)
    device = ONVIFCamera(parts.hostname or "", port, user, password, adjust_time=True)
    try:
        async with asyncio.timeout(within):
            await device.update_xaddrs()
            yield device
    finally:
        await device.close()


def _failure(address: str, error: BaseException) -> Problem:
    said = redact(str(error))
    logger.warning("%s did not connect: %s", urlsplit(address).netloc, said)
    if isinstance(error, ONVIFAuthError) or re.search(REFUSED, said, re.I):
        return Problem("camera_login_refused")
    if isinstance(error, (OSError, httpx.TimeoutException)):
        return Problem("camera_no_answer")
    if re.search(SILENT, said, re.I):
        return Problem("camera_no_answer")
    return Problem("camera_not_connected")


async def stream_of(
    address: str, login: tuple[str, str], profile: str | None = None
) -> Stream:
    """The stream of a device: of its first channel, or the chosen one."""
    address = device_address(address)
    try:
        async with _asking(address, login, LISTED_WITHIN) as device:
            media = await device.create_media_service()
            profiles = [
                Profile(str(p.token), str(p.Name or f"Camera {p.token}"))
                for p in await media.GetProfiles()
            ]
            if not profiles:
                raise Problem("camera_no_stream")
            chosen = profile or profiles[0].token
            if chosen not in {p.token for p in profiles}:
                raise Problem("camera_channel_gone", status=404)
            transport = {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}}
            answer = await media.GetStreamUri(
                {"StreamSetup": transport, "ProfileToken": chosen}
            )
    except FAILURES as error:
        raise _failure(address, error) from error
    if not (uri := getattr(answer, "Uri", None)):
        raise Problem("camera_no_stream_address")
    onvif = OnvifConfig(address=address, profile=chosen)
    return Stream(with_login(uri, *login), profiles, onvif)


async def identity(address: str, login: tuple[str, str]) -> DeviceConfig:
    """The serial number and MAC address that a device tells, if it does."""
    serial = mac = None
    with contextlib.suppress(*FAILURES):
        async with _asking(address, login, 20) as device:
            management = await device.create_devicemgmt_service()
            about: Any = await management.GetDeviceInformation()
            serial = str(about.SerialNumber or "").strip() or None
            for interface in await management.GetNetworkInterfaces():
                info = getattr(interface, "Info", None)
                if mac := mac_address(getattr(info, "HwAddress", None)):
                    break
    return DeviceConfig(mac=mac, serial=serial)
