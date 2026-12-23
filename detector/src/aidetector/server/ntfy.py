"""The phone alarm, which goes through the ntfy app."""

from __future__ import annotations

import secrets
import string
from typing import Literal

import httpx

from aidetector.server.problems import Problem

SERVICE = "https://ntfy.sh"


def new_topic() -> str:
    """Whoever knows the topic can hear and ring its alarms, so nobody can guess it."""
    letters = string.ascii_lowercase + string.digits
    return "aidetector-" + "".join(secrets.choice(letters) for _ in range(20))


def subscribe_link(topic: str) -> str:
    """Opens the topic in the ntfy app, which then listens to it."""
    return f"ntfy://ntfy.sh/{topic}?display=AI%20Detector"


async def publish(
    client: httpx.AsyncClient,
    topic: str,
    message: str,
    kind: Literal["alarm", "notice"] = "notice",
) -> None:
    urgent = kind == "alarm"
    try:
        response = await client.post(
            f"{SERVICE}/{topic}",
            content=message.encode(),
            headers={
                "Title": "AI Detector",
                "Priority": "urgent" if urgent else "default",
                "Tags": "rotating_light" if urgent else "video_camera",
            },
            timeout=15,
        )
    except httpx.HTTPError as error:
        raise Problem("ntfy_unreachable", status=503) from error
    if response.is_error:
        raise Problem("ntfy_refused", status=503, answer=response.status_code)
