"""Who may use the server.

The app on this computer may: the request comes from loopback, asks for a
loopback name, is not of another site and went through no proxy. Any other
device pairs once, with six digits that this computer shows for five minutes,
and gets a key: a cookie in a browser, a bearer token in an app.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from urllib.parse import urlsplit

from aidetector.server.notes import Noted, Notes, PairedDevice, Subscription
from aidetector.server.problems import Problem

YEAR = 365 * 24 * 60 * 60
CODE_VALID = 5 * 60
TRIES = 10
DEVICES = 50
COOKIE = "ai-detector-device"
LOCAL = "local"
"""What the app on this computer is called in place of a device's ID."""

_LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
_LOCAL_NAMES = {"localhost", "127.0.0.1", "::1"}
_OF_A_PROXY = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-real-ip", "via")


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def of_another_site(headers: Mapping[str, str]) -> bool:
    """A page elsewhere asks, for which a browser sends the cookie along."""
    return headers.get("sec-fetch-site") in {"cross-site", "same-site"}


def is_local(peer: str | None, headers: Mapping[str, str]) -> bool:
    host = headers.get("host", "")
    origin = headers.get("origin")
    return (
        peer in _LOOPBACK
        and urlsplit(f"//{host}").hostname in _LOCAL_NAMES
        and not any(header in headers for header in _OF_A_PROXY)
        and not of_another_site(headers)
        and (origin is None or urlsplit(origin).netloc == host)
    )


@dataclass(frozen=True)
class Pairing:
    code: str
    expires: float
    tries_left: int = TRIES


class Access:
    def __init__(self, notes: Notes, now: Callable[[], float] = time.time):
        self.notes = notes
        self.now = now
        self._pairing: Pairing | None = None

    def devices(self) -> list[PairedDevice]:
        return self._valid(self.notes.read())

    def phones(self) -> list[PairedDevice]:
        """Those that take alerts."""
        return [device for device in self.devices() if device.push]

    def _valid(self, noted: Noted) -> list[PairedDevice]:
        return [d for d in noted.devices or [] if d.expires > self.now() * 1000]

    def device(self, key: str | None) -> PairedDevice | None:
        """The device that has this key."""
        if not key:
            return None
        hashed = _hash(key)
        for device in self.devices():
            if hmac.compare_digest(device.hash, hashed):
                return device
        return None

    def begin_pairing(self) -> Pairing:
        """A new code for one device, instead of the one before."""
        code = f"{secrets.randbelow(1_000_000):06}"
        self._pairing = Pairing(code, self.now() + CODE_VALID)
        return self._pairing

    def pair(self, code: str, name: str) -> tuple[str, PairedDevice]:
        """The key of the device that gives the right code."""
        pairing = self._pairing
        if not pairing or pairing.expires <= self.now():
            raise Problem("pairing_expired")
        if not hmac.compare_digest(pairing.code, code.strip()):
            left = pairing.tries_left - 1
            self._pairing = replace(pairing, tries_left=left) if left else None
            raise Problem("pairing_wrong_code")
        self._pairing = None
        key = secrets.token_urlsafe(32)
        device = PairedDevice(
            id=uuid.uuid4().hex,
            name=name.strip() or "Device",
            hash=_hash(key),
            created=self.now() * 1000,
            expires=(self.now() + YEAR) * 1000,
        )

        def added(noted: Noted) -> dict[str, list[PairedDevice]]:
            devices = self._valid(noted)
            if len(devices) >= DEVICES:
                raise Problem("too_many_devices", status=409)
            return {"devices": [*devices, device]}

        self.notes.change(added)
        return key, device

    def subscribe(
        self, id: str, push: Subscription | None, language: str | None = None
    ) -> None:
        """Where this device takes alerts from now on, and in what language."""
        if push:
            # As another device, for a phone that was paired before.
            self.unsubscribe(push)
        self._change(
            lambda device: device.id == id, {"push": push, "language": language}
        )

    def unsubscribe(self, push: Subscription) -> None:
        self._change(lambda device: device.push == push, {"push": None})

    def _change(
        self, which: Callable[[PairedDevice], bool], change: dict[str, object]
    ) -> None:
        self.notes.change(
            lambda noted: {
                "devices": [
                    device.model_copy(update=change) if which(device) else device
                    for device in self._valid(noted)
                ]
            }
        )

    def revoke(self, id: str) -> None:
        self.notes.change(
            lambda noted: {"devices": [d for d in self._valid(noted) if d.id != id]}
        )
