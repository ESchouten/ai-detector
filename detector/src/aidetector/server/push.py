"""Web Push: a short message to a phone wherever it is.

It goes by way of the push service that the phone chose, usually that of
Google. Nobody has to register there: this server signs with a key of its own,
which the phone asked for messages of, and encrypts for that phone alone. So
the service knows that there is a message, and not what it says.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from urllib.parse import urlsplit

import http_ece
import httpx
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from py_vapid import Vapid02, b64urldecode, b64urlencode

from aidetector.server.notes import Notes, Subscription

LARGEST = 3993
"""What a message can hold: encrypted it is 4096 bytes."""
CURVE = ec.SECP256R1()
SIGNED_FOR = 12 * 60 * 60
ABOUT = "https://github.com/ESchouten/ai-detector"
"""Where a push service can read whose messages these are."""


class Unsubscribed(Exception):
    """The phone no longer takes messages here."""


class Refused(Exception):
    """The push service does not take this message, and never will."""


class Busy(Exception):
    """The push service cannot be reached, or cannot take a message now."""


class Push:
    def __init__(
        self,
        client: httpx.AsyncClient,
        notes: Notes,
        now: Callable[[], float] = time.time,
    ):
        self.client = client
        self.notes = notes
        self.now = now

    def _private_key(self) -> ec.EllipticCurvePrivateKey:
        """Made once: every phone asked for messages signed with it."""
        if not (noted := self.notes.read().push_key):
            secret = ec.generate_private_key(CURVE).private_numbers().private_value
            made = b64urlencode(secret.to_bytes(32))
            self.notes.change(lambda noted: {"push_key": noted.push_key or made})
            noted = self.notes.read().push_key or made
        secret = int.from_bytes(b64urldecode(noted.encode()))
        return ec.derive_private_key(secret, CURVE)

    @property
    def key(self) -> str:
        """What a phone asks for messages with."""
        public = self._private_key().public_key()
        point = public.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
        return b64urlencode(point)

    async def send(
        self, to: Subscription, message: bytes, lasts: float, urgent: bool
    ) -> None:
        """Hands over a message. A phone that is off or away gets it once it is
        back, within `lasts` seconds; an urgent one wakes a phone that sleeps."""
        service = urlsplit(to.endpoint)
        claims = {
            "aud": f"{service.scheme}://{service.netloc}",
            "exp": int(self.now()) + SIGNED_FOR,
            "sub": ABOUT,
        }
        # It wants an e-mail address for `sub`, for which a web address does too.
        signed = Vapid02(self._private_key(), {"no-strict": True}).sign(claims)
        body = http_ece.encrypt(
            message,
            salt=os.urandom(16),
            private_key=ec.generate_private_key(CURVE),
            dh=b64urldecode(to.p256dh.encode()),
            auth_secret=b64urldecode(to.auth.encode()),
            version="aes128gcm",
        )
        try:
            response = await self.client.post(
                to.endpoint,
                content=body,
                headers={
                    **signed,
                    "Content-Encoding": "aes128gcm",
                    "TTL": str(int(lasts)),
                    "Urgency": "high" if urgent else "normal",
                },
                timeout=15,
            )
        except httpx.HTTPError as error:
            raise Busy(repr(error)) from error
        status = response.status_code
        if status in {404, 410}:
            raise Unsubscribed
        if status == 429 or status >= 500:
            raise Busy(f"HTTP {status}")
        if response.is_error:
            raise Refused(f"HTTP {status}: {response.text[:200]}")
