"""Alerts on the phones that have the app, wherever they are.

A phone is told of an event at once, in one message with a small picture. Its
clip follows in parts, since a message holds 4 kB. Whatever a phone gets it
keeps, so it can show that without this server.

What is sent is a line of JSON, one of `MESSAGES`, and after it the bytes of a
picture or of a part of a clip.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from io import BytesIO
from itertools import chain, repeat
from typing import Literal

from PIL import Image
from pydantic import AwareDatetime, BaseModel

from aidetector.contract.messages import Alert, AlertClip
from aidetector.contract.recordings import EventMetadata
from aidetector.server.access import Access
from aidetector.server.matters import LASTS
from aidetector.server.notes import Subscription
from aidetector.server.problems import Problem
from aidetector.server.push import LARGEST, Busy, Push, Refused, Unsubscribed

logger = logging.getLogger(__name__)

PICTURE = (360, 360)
CLIP_LASTS = timedelta(minutes=30)
"""So long parts of a clip wait for a phone that is asleep or away."""
CLIPS_WAITING = 60
"""How many parts may wait for a phone at a time. Google drops all that waits,
alerts too, once that is more than a hundred messages."""
WAITS = (2.0, 5.0, 15.0, 60.0)
"""Seconds until a message that could not be sent is tried again, the last of
these from then on."""


class PhoneAlert(BaseModel):
    """What a phone shows of an event. Its picture follows, an AVIF file, unless
    the phone has it already."""

    type: Literal["alert"] = "alert"
    event: str
    matter: str
    """The same for alerts that are about the same, of which only the newest
    has to be seen."""
    detector: str
    detector_name: str
    title: str
    text: str
    at: AwareDatetime
    rings: bool
    """Whether it asks for attention, or only brings what a phone shows up to
    date."""
    go: bool
    """Somebody has to go and look at once."""


class PhoneClip(BaseModel):
    """A part of the clip of an event, an MP4 file. Its bytes follow."""

    type: Literal["clip"] = "clip"
    event: str
    part: int
    """Counted from 0."""
    parts: int


class PhoneNotice(BaseModel):
    """Something else to tell a person."""

    type: Literal["notice"] = "notice"
    text: str


MESSAGES = (PhoneAlert, PhoneClip, PhoneNotice)


def _packed(message: BaseModel, content: bytes = b"") -> bytes:
    return message.model_dump_json().encode() + b"\n" + content


def _with_picture(alert: PhoneAlert, jpeg: bytes) -> bytes:
    """The alert with its picture, as sharp as there is room for."""
    picture = Image.open(BytesIO(jpeg))
    picture.thumbnail(PICTURE)
    for quality in range(36, 0, -4):
        picture.save(file := BytesIO(), "AVIF", quality=quality)
        packed = _packed(alert, file.getvalue())
        if len(packed) <= LARGEST:
            return packed
    return _packed(alert)


def _in_parts(clip: AlertClip) -> list[bytes]:
    mp4 = base64.b64decode(clip.mp4)
    room = LARGEST - len(_packed(PhoneClip(event=clip.event_id, part=99, parts=99)))
    parts = [mp4[at : at + room] for at in range(0, len(mp4), room)]
    return [
        _packed(PhoneClip(event=clip.event_id, part=n, parts=len(parts)), part)
        for n, part in enumerate(parts)
    ]


@dataclass(frozen=True)
class _News:
    said: Callable[[str | None], list[bytes]]
    """Its messages, in a language."""
    lasts: timedelta
    urgent: bool


class Phones:
    def __init__(
        self,
        push: Push,
        access: Access,
        alert_of: Callable[[EventMetadata, str | None], PhoneAlert],
        pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], float] = time.time,
    ):
        """`alert_of` puts an event into words, in the language of a phone."""
        self.push = push
        self.access = access
        self._alert_of = alert_of
        self._pause = pause
        self._now = now
        self._news: asyncio.Queue[_News] = asyncio.Queue()
        self._clips: defaultdict[str, deque[float]] = defaultdict(deque)
        """When each part of a clip was sent to a phone, of late."""

    def hear(self, message: Alert | AlertClip) -> None:
        """Passes on what the detector tells of an event."""
        match message:
            case Alert(event=event, jpeg=jpeg):
                picture = base64.b64decode(jpeg)
                self._tell(
                    lambda language: _with_picture(
                        self._alert_of(event, language), picture
                    )
                )
            case AlertClip():
                parts = _in_parts(message)
                self._news.put_nowait(_News(lambda _: parts, CLIP_LASTS, False))

    def ring(self, alert: Callable[[str | None], PhoneAlert]) -> None:
        """Tells again of an event whose picture the phones have."""
        self._tell(lambda language: _packed(alert(language)))

    def _tell(self, said: Callable[[str | None], bytes]) -> None:
        self._news.put_nowait(_News(lambda language: [said(language)], LASTS, True))

    async def greet(self, phone: Subscription, text: str) -> None:
        """Shows that alerts arrive, before anybody counts on them."""
        message = _packed(PhoneNotice(text=text))
        try:
            await self.push.send(phone, message, CLIP_LASTS.total_seconds(), True)
        except Busy as error:
            raise Problem("push_unreachable", status=503) from error
        except (Refused, Unsubscribed) as error:
            logger.warning("Alerts to a phone are refused: %r", error)
            raise Problem("push_refused", status=503) from error

    async def run(self) -> None:
        async with asyncio.TaskGroup() as giving:
            while True:
                news = await self._news.get()
                for device in self.access.devices():
                    if device.push:
                        giving.create_task(self._give(device.id, news))

    async def _give(self, id: str, news: _News) -> None:
        try:
            until = self._now() + news.lasts.total_seconds()
            language = next(d.language for d in self.access.devices() if d.id == id)
            messages = await asyncio.to_thread(news.said, language)
            if news.urgent or self._clip_fits(id, len(messages)):
                for message in messages:
                    await self._send(id, message, until, news.urgent)
        except Exception:
            logger.exception("A phone could not be alerted")

    async def _send(self, id: str, message: bytes, until: float, urgent: bool) -> None:
        """Tries until it is sent, for what stops a camera often stops the
        internet too. Whoever no longer wants alerts gets none."""
        for wait in chain(WAITS, repeat(WAITS[-1])):
            lasts = until - self._now()
            phone = next((d.push for d in self.access.devices() if d.id == id), None)
            if not phone or lasts <= 0:
                return
            try:
                return await self.push.send(phone, message, lasts, urgent)
            except Busy as error:
                logger.warning("An alert to a phone waits: %s", error)
                await self._pause(wait)
            except Unsubscribed:
                logger.info("A phone no longer takes alerts")
                self.access.unsubscribe(phone)
            except Refused as error:
                logger.warning("An alert to a phone is refused: %s", error)
                return

    def _clip_fits(self, id: str, parts: int) -> bool:
        """Whether so many parts more may wait for this phone."""
        sent, now = self._clips[id], self._now()
        while sent and sent[0] <= now - CLIP_LASTS.total_seconds():
            sent.popleft()
        if len(sent) + parts > CLIPS_WAITING:
            return False
        sent.extend([now] * parts)
        return True
