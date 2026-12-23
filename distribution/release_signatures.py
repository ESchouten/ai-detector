"""Authenticate the desktop app's update feeds with the release key (Ed25519), the one that
also signs 1.0's Sparkle feed."""

import base64
import json

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

# Keep signatures specific to this application, platform and format. Windows' is the one
# 1.0's launcher checks, so that it updates into this app; DesktopUpdates.kt checks both.
CONTEXTS = {
    "windows-x64": b"AI Detector Windows updates v1\n",
    "macos-arm64": b"AI Detector macOS updates v1\n",
}


def verify_feed(envelope: bytes, public_key: str, platform: str) -> bytes:
    signed = json.loads(envelope)
    payload = base64.b64decode(signed["payload"], validate=True)
    signature = base64.b64decode(signed["signature"], validate=True)
    key = Ed25519PublicKey.from_public_bytes(
        base64.b64decode(public_key, validate=True)
    )
    key.verify(signature, CONTEXTS[platform] + payload)
    return payload


def sign_feed(
    payload: bytes, private_key: str, public_key: str, platform: str
) -> bytes:
    key = Ed25519PrivateKey.from_private_bytes(
        base64.b64decode(private_key, validate=True)
    )
    if key.public_key().public_bytes_raw() != base64.b64decode(
        public_key, validate=True
    ):
        raise ValueError("The update signing key does not match the bundled public key")
    return (
        json.dumps(
            {
                "payload": base64.b64encode(payload).decode(),
                "signature": base64.b64encode(
                    key.sign(CONTEXTS[platform] + payload)
                ).decode(),
            }
        )
        + "\n"
    ).encode()
