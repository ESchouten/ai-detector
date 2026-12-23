"""Notices on the phone alarm of cameras that nobody watches.

People hear of a camera that was not watched for five minutes, and again once
it is back for a minute. Time in which the computer or the server was off
counts too. What stops the cameras often stops the internet as well, so a
notice that cannot be sent is tried every minute, for a day.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from aidetector.server.problems import Problem
from aidetector.server.settings.model import Settings, called
from aidetector.server.texts import moment, text

logger = logging.getLogger(__name__)

UNNOTICED = timedelta(minutes=5)
"""Away for less than this is not worth a message."""
SETTLED = timedelta(minutes=1)
SAMPLES_EVERY = 10.0
INTERRUPTED = timedelta(seconds=30)
"""After longer than this without a sample, the computer slept or was off."""
WAKING = timedelta(minutes=2)
"""What the cameras then get to come back before their absence is news."""
TRIES = 24 * 60


@dataclass(frozen=True)
class Watched:
    """A camera that should be watched, and whether it is."""

    name: str
    now: bool


@dataclass
class Away:
    name: str
    since: datetime
    back: datetime | None = None
    """Since when it is watched again."""
    told: bool = False
    heard: bool = False
    """Whether the warning reached the phone."""


@dataclass
class News:
    stopped: list[Away] = field(default_factory=list)
    returned: list[Away] = field(default_factory=list)
    still: list[str] = field(default_factory=list)
    """The names of the others that people were warned about."""

    def __bool__(self) -> bool:
        return bool(self.stopped or self.returned)

    def words(self, language: str | None, now: datetime) -> str:
        def names(cameras: list[Away]) -> str:
            return ", ".join(camera.name for camera in cameras)

        lines = []
        # Those that stopped at the same moment are told in one sentence.
        for since in dict.fromkeys(camera.since for camera in self.returned):
            together = [camera for camera in self.returned if camera.since == since]
            back = text(
                language,
                "outage.back",
                cameras=names(together),
                since=moment(since, language, now),
                until=moment(max(c.back or now for c in together), language, now),
            )
            lines.append(f"✅ {back}")
        if self.stopped:
            since = min(camera.since for camera in self.stopped)
            away = text(
                language,
                "outage.away",
                cameras=names(self.stopped),
                since=moment(since, language, now),
            )
            lines.append(f"⚠️ {away}")
        if self.still:
            cameras = ", ".join(self.still)
            lines.append(text(language, "outage.still", cameras=cameras))
        return "\n".join(lines)


class Outages:
    """Which cameras are away, and what of that is news."""

    def __init__(
        self,
        warned: Mapping[str, datetime] | None = None,
        last_sample: datetime | None = None,
    ):
        """`warned` is of which cameras an earlier run warned people, and since
        when those were away; `last_sample` when that run ended."""
        self._last_sample = last_sample
        self._patient_until: datetime | None = None
        self._away = {
            id: Away(id, since, told=True, heard=True)
            for id, since in (warned or {}).items()
        }

    @property
    def warned(self) -> dict[str, datetime]:
        return {id: camera.since for id, camera in self._away.items() if camera.heard}

    def sample(self, cameras: Mapping[str, Watched], now: datetime) -> News:
        """Takes in how the cameras are now: none while monitoring is off."""
        self._observe(cameras, now)
        waking = self._patient_until is not None and now < self._patient_until
        stopped = [
            camera
            for camera in self._away.values()
            if not (camera.told or camera.back or waking)
            and now - camera.since >= UNNOTICED
        ]
        returned = self._returned(now)
        for camera in stopped:
            camera.told = True
        for id, camera in list(self._away.items()):
            if camera in returned:
                del self._away[id]
        return News(
            stopped,
            [c for c in returned if c.told or (c.back or now) - c.since >= UNNOTICED],
            [
                camera.name
                for camera in self._away.values()
                if camera.told and camera not in stopped
            ],
        )

    def _returned(self, now: datetime) -> list[Away]:
        """Cameras come back one after another and are told of together, but
        no longer than another minute after one that comes and goes."""
        back = {
            id: now - camera.back for id, camera in self._away.items() if camera.back
        }
        settled = [self._away[id] for id, since in back.items() if since >= SETTLED]
        waited = any(since >= 2 * SETTLED for since in back.values())
        return settled if waited or len(settled) == len(back) else []

    def _observe(self, cameras: Mapping[str, Watched], now: datetime) -> None:
        before = self._last_sample or now
        self._last_sample = now
        if now - before > INTERRUPTED:
            self._patient_until = now + WAKING
        for id, away in list(self._away.items()):
            if camera := cameras.get(id):
                away.name = camera.name
                away.back = (away.back or now) if camera.now else None
            elif cameras or not away.told:
                # It was removed, or monitoring was switched off unnoticed.
                del self._away[id]
            else:
                # While monitoring is off, people are still owed its return.
                away.back = None
        for id, camera in cameras.items():
            if id not in self._away and (not camera.now or now - before >= UNNOTICED):
                back = now if camera.now else None
                self._away[id] = Away(camera.name, before, back)


def cameras_told_about(settings: Settings, watched: set[str]) -> dict[str, Watched]:
    """The cameras of the detectors that ring the alarm, by the settings: the
    status has none while the detector starts again."""
    return {
        id: Watched(called(settings.cameras[id]), id in watched)
        for detector in settings.detectors.values()
        if detector.exporters.alarm
        for id in detector.cameras
    }


def notices_topic(settings: Settings) -> str | None:
    """Where these notices go, for who asked for them."""
    alarm = settings.alarm
    return alarm.topic if alarm and alarm.outages else None


class OutageNotices:
    """Samples the cameras and sends what is news, in order."""

    def __init__(
        self,
        settings: Callable[[], Settings],
        watched: Callable[[], set[str] | None],
        publish: Callable[[str, str], Awaitable[None]],
        note: Callable[[dict[str, datetime]], None],
        outages: Outages,
        pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        """`watched` is None while monitoring is off; `publish` sends a message
        to a topic; `note` keeps whom people were warned about for the next
        run; `pause` waits between two tries."""
        self.settings = settings
        self.watched = watched
        self.publish = publish
        self.note = note
        self.pause = pause
        self.outages = outages
        self._noted = outages.warned
        self._unsent: asyncio.Queue[tuple[Outages, News, str]] = asyncio.Queue()

    async def run(self) -> None:
        async def samples() -> None:
            while True:
                self.sample(datetime.now().astimezone())
                await asyncio.sleep(SAMPLES_EVERY)

        async with asyncio.TaskGroup() as group:
            group.create_task(samples())
            group.create_task(self.send())

    def sample(self, now: datetime) -> None:
        settings = self.settings()
        if notices_topic(settings) is None:
            # What waits to be sent belongs to the outages before.
            self.outages = Outages()
        else:
            watched = self.watched()
            cameras = {} if watched is None else cameras_told_about(settings, watched)
            if news := self.outages.sample(cameras, now):
                words = news.words(settings.language, now)
                self._unsent.put_nowait((self.outages, news, words))
        self._keep()

    def _keep(self) -> None:
        if self.outages.warned != self._noted:
            self._noted = self.outages.warned
            self.note(self._noted)

    async def send(self) -> None:
        while True:
            outages, news, words = await self._unsent.get()
            for tried in range(TRIES):
                topic = notices_topic(self.settings())
                if topic is None or outages is not self.outages:
                    break
                try:
                    await self.publish(topic, words)
                except Problem as problem:
                    if not tried:
                        logger.warning(
                            "A notice waits until it can be sent: %s", problem.code
                        )
                    await self.pause(60)
                    continue
                for camera in news.stopped:
                    camera.heard = True
                self._keep()
                break
