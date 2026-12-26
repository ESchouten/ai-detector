"""Asks one device, over ONVIF, where its stream is and who it is.

The library for this takes 20 MB of memory. It is loaded by who asks, as when
a camera is added, and a computer that only watches its cameras does without.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx
from onvif import ONVIFCamera
from onvif.exceptions import ONVIFAuthError, ONVIFError

from aidetector.configuration.settings import DeviceConfig, OnvifConfig
from aidetector.server.cameras.network import mac_address
from aidetector.server.cameras.onvif import device_address, with_login
from aidetector.server.logs import redact
from aidetector.server.problems import Problem

logger = logging.getLogger(__name__)

LISTED_WITHIN = 40.0
"""Seconds; a recorder with many channels takes long to list them."""
REFUSED = r"\b(401|403)\b|not ?authori[sz]ed|unauthori[sz]ed|authentication"
SILENT = r"timed? ?out|refused|unreachable"
FAILURES = (ONVIFError, OSError, httpx.HTTPError, ValueError, AttributeError)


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
