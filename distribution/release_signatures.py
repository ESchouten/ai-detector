"""Sign and check the lists of updates with the release key (Ed25519), which also signs Sparkle's."""

import base64
import json

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

# What a signature is for, so that a list for one system is none for the other. The app checks it
# (Updater.kt), and so do versions 1.0 and 2.0 on Windows.
PURPOSES = {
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
    key.verify(signature, PURPOSES[platform] + payload)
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
        raise ValueError(
            "The signing key does not belong to the public key of the apps"
        )
    return (
        json.dumps(
            {
                "payload": base64.b64encode(payload).decode(),
                "signature": base64.b64encode(
                    key.sign(PURPOSES[platform] + payload)
                ).decode(),
            }
        )
        + "\n"
    ).encode()
