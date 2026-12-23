"""The phone alarm through ntfy: its test, and the notices of cameras that
are not watched.

A camera that is not watched for five minutes is told about, and again when
it is watched for a minute; time in which the server did not run counts as
not watched. What stops the cameras often stops the internet too, so a notice
that cannot be sent is tried each minute, for a day.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import string
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

import httpx

from aidetector.server.problems import Problem
from aidetector.server.texts import moment, text

logger = logging.getLogger(__name__)

NTFY = "https://ntfy.sh"
UNNOTICED = timedelta(minutes=5)
SETTLED = timedelta(minutes=1)
INTERRUPTED = timedelta(seconds=30)
"""Longer than this between two samples, and the computer slept or the server did not run."""
WAKING = timedelta(minutes=2)
"""After that, cameras get this long to come back before their absence is news."""
RETRIES = 24 * 60


def new_topic() -> str:
    """Anyone who knows the topic can read and send its alarms, so it is long and random."""
    alphabet = string.ascii_lowercase + string.digits
    return "aidetector-" + "".join(secrets.choice(alphabet) for _ in range(20))


def subscribe_link(topic: str) -> str:
    """Opens the ntfy app on the topic and subscribes to it."""
    return f"ntfy://ntfy.sh/{topic}?display=AI%20Detector"


async def publish(
    client: httpx.AsyncClient,
    topic: str,
    message: str,
    priority: Literal["urgent", "default"],
) -> None:
    try:
        response = await client.post(
            f"{NTFY}/{topic}",
            content=message.encode(),
            headers={
                "Title": "AI Detector",
                "Priority": priority,
                "Tags": "rotating_light" if priority == "urgent" else "video_camera",
            },
            timeout=15,
        )
    except httpx.HTTPError as error:
        raise Problem("ntfy_unreachable", status=503) from error
    if response.is_error:
        raise Problem("ntfy_refused", status=503, status_code=response.status_code)


@dataclass
class Camera:
    id: str
    name: str
    watched: bool


@dataclass
class _Outage:
    camera: Camera
    since: datetime
    until: datetime | None = None
    """When the camera was first seen watched again."""
    told: bool = False
    sent: bool = False


@dataclass
class Notice:
    text: str
    stopped: list[str]


class Outages:
    def __init__(
        self,
        kept: dict[str, datetime] | None = None,
        last_running: datetime | None = None,
    ):
        """`kept` is what an earlier run noted, `last_running` when it last lived."""
        self._sampled = last_running
        self._waking_until: datetime | None = None
        self._outages = {
            id: _Outage(Camera(id, id, False), since, told=True, sent=True)
            for id, since in (kept or {}).items()
        }

    @property
    def kept(self) -> dict[str, datetime]:
        """The outages whose notice reached someone, for a later run."""
        return {id: outage.since for id, outage in self._outages.items() if outage.sent}

    def delivered(self, notice: Notice) -> None:
        for id in notice.stopped:
            if id in self._outages:
                self._outages[id].sent = True

    def sample(
        self, cameras: list[Camera], now: datetime, language: str | None
    ) -> Notice | None:
        """The cameras that should be watched now: none while monitoring is paused."""
        self._observe(cameras, now)
        outages = list(self._outages.values())
        waking = self._waking_until is not None and now < self._waking_until
        stopped = [
            o
            for o in outages
            if not o.told
            and o.until is None
            and now - o.since >= UNNOTICED
            and not waking
        ]
        for outage in stopped:
            outage.told = True
        back = {o.camera.id: o.until for o in outages if o.until is not None}
        returning = [o for o in outages if o.camera.id in back]
        settled = [o for o in returning if now - back[o.camera.id] >= SETTLED]
        # Cameras come back one after another and are told about together, but
        # nobody waits another minute for one that comes and goes.
        returned = (
            settled
            if len(settled) == len(returning)
            or any(now - back[o.camera.id] >= 2 * SETTLED for o in settled)
            else []
        )
        for outage in returned:
            del self._outages[outage.camera.id]
        # A short interruption nobody was told about is not worth a message.
        reported = [
            o for o in returned if o.told or back[o.camera.id] - o.since >= UNNOTICED
        ]
        still = [
            o for o in outages if o.told and o not in stopped and o not in returned
        ]
        if not stopped and not reported:
            return None
        return Notice(
            _wording(stopped, reported, still, now, language),
            [o.camera.id for o in stopped],
        )

    def _observe(self, cameras: list[Camera], now: datetime) -> None:
        before = self._sampled or now
        self._sampled = now
        away = now - before >= UNNOTICED
        if now - before > INTERRUPTED:
            self._waking_until = now + WAKING
        expected = {camera.id: camera for camera in cameras}
        for id, outage in list(self._outages.items()):
            camera = expected.get(id)
            if camera:
                outage.camera = camera
                outage.until = (outage.until or now) if camera.watched else None
            # While monitoring is paused, a camera someone was warned about is
            # still owed its return; one that was removed is not.
            elif cameras or not outage.told:
                del self._outages[id]
            else:
                outage.until = None
        for camera in cameras:
            if camera.id not in self._outages and (away or not camera.watched):
                self._outages[camera.id] = _Outage(
                    camera, before, now if camera.watched else None
                )


def _wording(
    stopped: list[_Outage],
    returned: list[_Outage],
    still: list[_Outage],
    now: datetime,
    language: str | None,
) -> str:
    def names(outages: list[_Outage]) -> str:
        return ", ".join(outage.camera.name for outage in outages)

    lines = []
    # Cameras that stopped at the same moment are told about in one sentence.
    for since in dict.fromkeys(outage.since for outage in returned):
        together = [outage for outage in returned if outage.since == since]
        until = max(outage.until for outage in together if outage.until)
        back = text(
            language,
            "outage.back",
            cameras=names(together),
            since=moment(since, language, now),
            until=moment(until, language, now),
        )
        lines.append(f"✅ {back}")
    if stopped:
        since = min(outage.since for outage in stopped)
        away = text(
            language,
            "outage.away",
            cameras=names(stopped),
            since=moment(since, language, now),
        )
        lines.append(f"⚠️ {away}")
    if still:
        lines.append(text(language, "outage.still", cameras=names(still)))
    return "\n".join(lines)


def alarmed_cameras(settings: dict[str, Any], watched: set[str]) -> list[Camera]:
    """The cameras of the detectors that ring the phone alarm. The status
    loses its cameras while the detector restarts; the settings keep them."""
    ids = dict.fromkeys(
        camera
        for detector in settings.get("detectors", {}).values()
        if detector.get("exporters", {}).get("alarm")
        for camera in detector.get("cameras", {})
    )
    cameras = settings.get("cameras", {})
    return [
        Camera(id, cameras.get(id, {}).get("name", id), id in watched)
        for id in ids
        if id in cameras
    ]


class OutageWatch:
    """Takes a sample every ten seconds, sends what it brings in order, and
    notes for the next start whom people were told about."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        settings: Callable[[], dict[str, Any]],
        watched: Callable[[], set[str] | None],
        note: Callable[[dict[str, datetime]], None],
        kept: dict[str, datetime],
        last_running: datetime | None,
        pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        """`watched` is None while monitoring is switched off; `pause` waits
        between two tries of a notice."""
        self.client = client
        self.settings = settings
        self.watched = watched
        self.note = note
        self.pause = pause
        self.outages = Outages(kept, last_running)
        self._noted = self.outages.kept
        self._queue: asyncio.Queue[tuple[int, Notice]] = asyncio.Queue()
        self._generation = 0
        self._enabled: bool | None = None

    @staticmethod
    def topic(settings: dict[str, Any]) -> str | None:
        alarm = settings.get("alarm") or {}
        return alarm.get("topic") if alarm.get("outages") else None

    def tick(self, now: datetime | None = None) -> None:
        now = now or datetime.now().astimezone()
        settings = self.settings()
        enabled = self.topic(settings) is not None
        if not enabled and self._enabled is not False:
            # Switching off also cancels what waits to be sent.
            self._generation += 1
            self.outages = Outages()
        self._enabled = enabled
        if enabled:
            watched = self.watched()
            cameras = alarmed_cameras(settings, watched) if watched is not None else []
            notice = self.outages.sample(cameras, now, settings.get("language"))
            if notice:
                self._queue.put_nowait((self._generation, notice))
        self._keep()

    def _keep(self) -> None:
        if self.outages.kept != self._noted:
            self._noted = self.outages.kept
            self.note(self._noted)

    async def run(self) -> None:
        async def ticks() -> None:
            while True:
                self.tick()
                await asyncio.sleep(10)

        async with asyncio.TaskGroup() as group:
            group.create_task(ticks())
            group.create_task(self.deliver())

    async def deliver(self) -> None:
        """Sends the notices in order, each tried every minute for a day."""
        while True:
            generation, notice = await self._queue.get()
            for attempt in range(1, RETRIES + 1):
                topic = self.topic(self.settings())
                if generation != self._generation or topic is None:
                    break
                try:
                    await publish(self.client, topic, notice.text, "default")
                except Problem as problem:
                    if attempt == 1:
                        logger.warning(
                            "Could not send an outage notice, trying each minute: %s",
                            problem.code,
                        )
                    await self.pause(60)
                    continue
                self.outages.delivered(notice)
                self._keep()
                break
