"""Who may use the server.

The app on this computer is trusted: the peer and the address asked for are
both loopback, the request is not cross-site and it carries no proxy headers.
Another device pairs once with a six-digit code that a trusted one shows, and
gets a key it sends from then on, as a cookie in a browser and as a bearer
token from an app; only the key's hash is kept, in app.json.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from aidetector.server.notes import Notes, PairedDevice
from aidetector.server.problems import Problem

YEAR = 365 * 24 * 60 * 60
CODE_VALID = 5 * 60
COOKIE = "ai-detector-device"
LOCAL = "local"
"""The device ID of the app on this computer."""

_PROXY_HEADERS = (
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-real-ip",
    "via",
)
_LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
_LOCAL_NAMES = {"localhost", "127.0.0.1", "[::1]", "::1"}


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def is_local(peer: str | None, host: str, headers: Mapping[str, str]) -> bool:
    """Whether the request comes from the app or a browser on this computer.
    A reverse proxy here forwards from loopback, and what it forwards is not local."""
    name = (
        host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
    )
    origin = headers.get("origin")
    return (
        peer in _LOOPBACK
        and not any(header in headers for header in _PROXY_HEADERS)
        and name in _LOCAL_NAMES
        and headers.get("sec-fetch-site", "") not in {"cross-site", "same-site"}
        and (origin is None or origin.split("://", 1)[-1] == host)
    )


@dataclass
class _Pairing:
    code: str
    expires: float
    attempts: int = 0


class Access:
    def __init__(self, notes: Notes, now: Callable[[], float] = time.time):
        self.notes = notes
        self.now = now
        self._pairing: _Pairing | None = None

    def devices(self) -> list[PairedDevice]:
        return [device for device in self.notes.devices if device.expires > self.now()]

    def identify(self, key: str | None) -> PairedDevice | None:
        if not key:
            return None
        digest = _hash(key)
        return next(
            (d for d in self.devices() if hmac.compare_digest(d.hash, digest)), None
        )

    def create_pairing(self) -> tuple[str, float]:
        """A new code, which replaces the one before; its time to expire."""
        self._pairing = _Pairing(
            f"{secrets.randbelow(1_000_000):06d}", self.now() + CODE_VALID
        )
        return self._pairing.code, self._pairing.expires

    def pair(self, code: str, name: str) -> tuple[str, PairedDevice]:
        """The key of a device that gave the code, and how it is known."""
        pairing = self._pairing
        if not pairing or pairing.expires <= self.now() or pairing.attempts >= 10:
            raise Problem("pairing_expired")
        pairing.attempts += 1
        if not hmac.compare_digest(code.strip(), pairing.code):
            raise Problem("pairing_wrong_code")
        self._pairing = None
        key = secrets.token_urlsafe(32)
        device = PairedDevice(
            id=str(uuid.uuid4()),
            name=name.strip()[:80] or "Device",
            hash=_hash(key),
            created=self.now(),
            expires=self.now() + YEAR,
        )

        def add(saved: list[PairedDevice]) -> list[PairedDevice]:
            devices = [d for d in saved if d.expires > self.now()]
            if len(devices) >= 50:
                raise Problem("too_many_devices", status=409)
            return [*devices, device]

        self.notes.change_devices(add)
        return key, device

    def revoke(self, id: str) -> None:
        self.notes.change_devices(lambda devices: [d for d in devices if d.id != id])
