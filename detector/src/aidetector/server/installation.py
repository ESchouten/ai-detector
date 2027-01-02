"""An installation: everything the server has, put together, and what goes on
by itself while it runs."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
)
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date, datetime, timedelta
from functools import cache, partial
from pathlib import Path

import httpx
from pydantic import BaseModel

from aidetector.configuration.settings import DeviceConfig
from aidetector.contract.messages import Alert, AlertClip, KnownIndividual, Words
from aidetector.contract.recordings import EventMetadata
from aidetector.server.access import Access
from aidetector.server.awake import awake
from aidetector.server.cameras.checks import CameraChecks
from aidetector.server.cameras.moving import Following, notice
from aidetector.server.cameras.onvif import Search
from aidetector.server.individuals import Individuals
from aidetector.server.live import Live
from aidetector.server.matters import (
    LASTS,
    OCCASION,
    Asked,
    Matter,
    asked,
    matters,
    meant,
)
from aidetector.server.models import Models
from aidetector.server.monitoring.history import WatchHistory, WatchState
from aidetector.server.monitoring.nvidia import NvidiaRuntime
from aidetector.server.monitoring.outages import (
    OutageNotices,
    Outages,
    notices_topic,
)
from aidetector.server.monitoring.status import CameraState, OutOfReach, Status
from aidetector.server.monitoring.supervisor import (
    Around,
    DetectorCommand,
    Report,
    Supervisor,
    Tell,
    Told,
    while_running,
)
from aidetector.server.notes import Notes
from aidetector.server.ntfy import publish
from aidetector.server.paths import Paths
from aidetector.server.phones import PhoneAlert, Phones
from aidetector.server.problems import Problem
from aidetector.server.providers import following as outside
from aidetector.server.providers.provider import Individual
from aidetector.server.push import Push
from aidetector.server.recordings import Address, Archive, Event, Someone
from aidetector.server.settings.alerts import renew_models
from aidetector.server.settings.cameras import Move, move, remember_device
from aidetector.server.settings.following import (
    follow,
    newer,
    without_gone_modes,
)
from aidetector.server.settings.kinds import Coming, Fields, Teller
from aidetector.server.settings.model import (
    Settings,
    called,
    for_detector,
    new_settings,
    version,
    written,
)
from aidetector.server.settings.presets import Presets, detector_models
from aidetector.server.settings.store import SettingsStore
from aidetector.server.storage import space_for
from aidetector.server.telegram.inbox import Telegram
from aidetector.server.texts import capitalised, language_of, text
from aidetector.version import PREVIEW

logger = logging.getLogger(__name__)

SAMPLE_EVERY = 10.0
CALL_EVERY = 10.0
HOUR = 60 * 60.0
CAN_BE = 6
"""So many of those whom an alert can be about are named."""

type FactsOf = Callable[[str | None, str, Iterable[str]], list[str]]
"""Of somebody, by kind and name."""


class Revisions(BaseModel):
    """Another text when that part changed, so that every app reads it again."""

    settings: str
    recordings: str
    individuals: str


class Installation(Around):
    def __init__(
        self,
        paths: Paths,
        client: httpx.AsyncClient | None = None,
        command: DetectorCommand | None = None,
        cameras: Following | None = None,
    ):
        """`client` asks whatever is outside this computer, `command` starts
        the detector, and `cameras` finds the cameras that moved."""
        self.paths = paths
        self.client = client or httpx.AsyncClient(follow_redirects=True, timeout=30)
        self.notes = Notes(paths.notes)
        self.access = Access(self.notes)
        self.presets = Presets(paths.presets, PREVIEW)
        self.models = Models(paths.models, self.client)
        self.store = SettingsStore(paths.config, self.notes, self.presets)
        self.settings = new_settings()
        """As last read. While the file cannot be read, all that goes on by
        itself goes on with these."""
        self._revision = ""
        self.supervisor = Supervisor(paths.data, self.notes, self, command)
        self.archive = Archive(paths.detections)
        self.individuals = Individuals(paths.individuals)
        self.history = WatchHistory(paths.history)
        self.checks = CameraChecks(paths.camera_checks)
        self.search = Search(self.client)
        self.live = Live(self._sources)
        self.telegram = Telegram(
            self.client,
            self.archive,
            recipients=lambda: self.settings.recipients.values(),
            language=lambda: self.settings.language,
        )
        self.phones = Phones(Push(self.client, self.notes), self.access, self._alerted)
        self._nvidia = NvidiaRuntime(
            Path(sys.executable).parent / "nvidia-runtime",
            paths.data,
            self.supervisor.transcript.note,
        )
        self._cameras = cameras or Following(self)
        self._watching_with: Settings | None = None
        """What the detector was last started with."""
        self._told: Words | None = None
        self._out_of_reach: list[OutOfReach] = []
        """Of the connected systems, while the detector runs."""
        self._fields: dict[str, dict[str, Fields]] = {}
        """What the connected systems told last of everyone they know, by kind
        and name."""

    def _sources(self) -> dict[str, str]:
        return {id: camera.source for id, camera in self.settings.cameras.items()}

    # ---- the settings --------------------------------------------------------------------

    async def read(self) -> Settings:
        """The settings, read anew: a person may have edited the file."""
        return await self.take(self.store.read())

    async def take(self, read: Awaitable[Settings]) -> Settings:
        """Goes on with these settings."""
        self._go_on_with(await read)
        return self.settings

    async def change(self, change: Callable[[Settings], Settings]) -> None:
        await self.save(lambda settings: (change(settings), None))

    async def save[T](self, change: Callable[[Settings], tuple[Settings, T]]) -> T:
        """`change` gives the settings and what it wants to tell."""
        settings, told = await self.store.update(change)
        self._go_on_with(settings)
        return told

    def _go_on_with(self, settings: Settings) -> None:
        self.settings, self._revision = settings, version(written(settings))
        if not settings.detectors:
            self.supervisor.stop()
        used = for_detector(settings)
        if self._watching_with and used != self._watching_with:
            self._watching_with = used
            self.supervisor.restart("the settings changed")
        if self._told and self._words() != self._told:
            self._tell_words(self.supervisor.tell)

    async def _read_first(self) -> None:
        """At the start, also when a newer version cannot read what an older
        one saved. What cannot be read stays, for a person to put right."""
        try:
            await self.read()
        except Problem as problem:
            logger.error("The settings cannot be read: %r", problem)
            if refitted := await self.store.refit():
                logger.info("They follow their presets as those are now")
                self._go_on_with(refitted)
        if renew_models(self.settings) != self.settings:
            try:
                await self.change(renew_models)
                logger.info("The AI check asks the present models of Google")
            except OSError:
                logger.exception("The AI check keeps the former models of Google")

    # ---- around the detector -------------------------------------------------------------

    async def begin(self) -> Settings:
        self._watching_with = None
        settings = await self.read()
        self._watching_with = for_detector(settings)
        return settings

    async def prepare(
        self, settings: Settings, command: DetectorCommand, report: Report
    ) -> DetectorCommand:
        return await self._nvidia.prepare(settings, command, report)

    async def beside(self, settings: Settings, tell: Tell) -> None:
        systems = outside.connected(self.client, settings).values()
        known = {system.kind for system in systems}
        self._fields = {k: v for k, v in self._fields.items() if k in known}
        self._tell_words(tell)
        with awake(), self.live.detector(tell):
            following = outside.follow(self.client, settings, self._introduce, tell)
            watching = outside.watch(self.client, settings, self._miss)
            try:
                async with while_running(following, watching):
                    await asyncio.Event().wait()
            finally:
                self._miss([])

    def heard(self, message: Told) -> None:
        if isinstance(message, Alert | AlertClip):
            self.phones.hear(message)
        else:
            self.live.heard(message)

    def _words(self) -> Words:
        """What the detector's alerts say, with the names of individuals as
        their kind is called."""
        return Words(
            question=text(self.settings.language, "question"),
            individuals={
                kind: self._called(kind, "{name}") for kind in self.settings.individuals
            },
            nobody={
                id: words
                for id, detector in self.settings.detectors.items()
                if detector.preset
                and (words := self._can_be(detector.kind, detector.preset.id))
            },
        )

    def _called(self, kind: str | None, name: str, language: str | None = None) -> str:
        """Its name as messages have it: cow 412."""
        language = language or self.settings.language
        known = self.presets.kinds.valid()
        if kind not in known:
            return name
        return f"{capitalised(known[kind].called(language).one, language)} {name}"

    def _tell_words(self, tell: Tell) -> None:
        self._told = self._words()
        tell(self._told)

    # ---- what the connected systems know of one -------------------------------------------

    def teller(self, kind: str, language: str | None = None) -> Teller | None:
        """Tells that; none for a kind without a file. `language` is that of
        an app; None for what everyone gets."""
        if not (known := self.presets.kinds.valid().get(kind)):
            return None
        return Teller(known, language or self.settings.language, date.today())

    def _miss(self, gone: list[OutOfReach]) -> None:
        self._out_of_reach = gone

    def _introduce(
        self, kind: str, everyone: list[Individual]
    ) -> list[KnownIndividual]:
        self._fields[kind] = {one.name: one.fields for one in everyone}
        if self._told and self._words() != self._told:
            self._tell_words(self.supervisor.tell)
        teller = self.teller(kind)
        return [
            KnownIndividual(
                name=one.name,
                numbers=one.numbers,
                long_numbers=one.long_numbers,
                facts=teller.facts(one.fields) if teller else {},
            )
            for one in everyone
        ]

    def facts(self, language: str | None) -> FactsOf:
        """Which of the facts that are asked for are known of one, as alerts
        tell them."""
        teller = cache(lambda kind: self.teller(kind, language))

        def of(kind: str | None, name: str, asked: Iterable[str]) -> list[str]:
            fields = self._fields.get(kind or "", {}).get(name)
            if not fields or not (tells := teller(kind)):
                return []
            told = tells.facts(fields)
            return [told[fact] for fact in asked if fact in told]

        return of

    def coming(self, language: str | None = None) -> dict[str, list[Coming]]:
        """What is to come for those whom the connected systems know, by kind."""
        return {
            kind: teller.coming(everyone)
            for kind, everyone in self._fields.items()
            if (teller := self.teller(kind, language))
        }

    def can_be(
        self, kind: str | None, preset: str, language: str | None = None
    ) -> Coming | None:
        """Whom an event of this preset can be about when nobody in it is known:
        those for whom it is to come, the nearest first."""
        today = date.today()
        for coming in self.coming(language).get(kind or "", []):
            if preset in coming.presets:
                who = sorted(coming.who, key=lambda awaited: abs(awaited.on - today))
                return replace(coming, who=tuple(who[:CAN_BE]))
        return None

    def _can_be(
        self, kind: str | None, preset: str, language: str | None = None
    ) -> str | None:
        """The same as messages have it: expected to calve: 412, 87."""
        if not (coming := self.can_be(kind, preset, language)):
            return None
        return f"{coming.called}: {', '.join(awaited.name for awaited in coming.who)}"

    # ---- what asks for a person ----------------------------------------------------------

    def asked(self, language: str | None = None) -> Callable[[Event], Asked]:
        """`language` is that of an app; None for what everyone gets."""
        kinds = self.presets.kinds.valid()
        return asked(self.settings, kinds, language or self.settings.language)

    def matters(self, since: timedelta, language: str | None = None) -> list[Matter]:
        now = datetime.now().astimezone()
        events, name_of = self.archive.events(now - since), self.individuals.name_of()
        return matters(events, self.asked(language), name_of, now)

    async def call_again(self) -> None:
        """Rings for what somebody wanted to be called for again, once that is
        due. What cannot be told now is told as soon as it can."""
        now = datetime.now().astimezone()
        found = await asyncio.to_thread(self.matters, 2 * LASTS)
        for matter in found:
            handling = matter.handling
            if matter.state != "later" or not handling or not handling.again:
                continue
            if handling.again > now:
                continue
            if alarm := self.settings.alarm:
                await publish(self.client, alarm.topic, self._title(matter), "alarm")
            self.phones.ring(partial(self._alert, matter, rings=True))
            events = {event.address: None for event in matter.events}
            await asyncio.to_thread(self.archive.handle, events)

    def _title(self, matter: Matter, language: str | None = None) -> str:
        """Whom it is about and what: cow 412, in heat."""
        event = matter.events[0]
        asks, who = self.asked(language)(event), " / ".join(matter.names)
        if not who and (alike := [o.resembles for o in meant(event) if o.resembles]):
            who = f"{' / '.join(alike[0])}?"
        told = [self._called(asks.kind, who, language)] if who else []
        return " · ".join([*told, asks.called])

    def _alert(
        self, matter: Matter, language: str | None, rings: bool | None = None
    ) -> PhoneAlert:
        """The newest event of a matter as a phone shows it. It rings for what
        nobody knows of yet, or no longer thinks of."""
        language = self.settings.language or language_of(language)
        event, before = matter.events[0], matter.events[1:]
        asks = self.asked(language)(event)
        camera = self.settings.cameras.get(event.camera or "")
        detector = self.settings.detectors.get(event.detector or "")
        told = [called(camera)] if camera else []
        if len(matter.names) == 1:
            told += self.facts(language)(asks.kind, matter.names[0], asks.facts)
        elif not matter.names and (
            words := self._can_be(asks.kind, asks.task, language)
        ):
            told.append(words)
        if rings is None:
            lately = before and event.start - before[0].end <= OCCASION
            rings = matter.state == "open" and (asks.go or not lately)
        return PhoneAlert(
            event=event.id or "",
            matter=matter.events[-1].id or "",
            detector=event.detector or "",
            detector_name=called(detector) if detector else asks.called,
            title=self._title(matter, language),
            text=" · ".join(told),
            at=event.start,
            rings=rings,
            go=asks.go,
        )

    def _alerted(self, event: EventMetadata, language: str | None) -> PhoneAlert:
        """The same of an event that is not recorded yet."""
        address = Address(event.detector or "", "approved", event.timestamp)
        new, now = Event.of(address, event), datetime.now().astimezone()
        before = [e for e in self.archive.events(now - 2 * LASTS) if e.id != new.id]
        known = self.individuals.name_of()

        def name_of(one: Someone) -> str | None:
            """Pictures of who is still there are kept once they are gone."""
            return known(one) or (one.name if one in new.individuals else None)

        found = matters([new, *before], self.asked(), name_of, now)
        matter = next(matter for matter in found if new in matter.events)
        return self._alert(matter, language)

    async def _keep_calling(self) -> None:
        while True:
            await asyncio.sleep(CALL_EVERY)
            try:
                await self.call_again()
            except (OSError, ValueError, Problem) as error:
                logger.warning("Could not call again: %r", error)

    # ---- how it goes ---------------------------------------------------------------------

    def status(self) -> Status:
        space = space_for(self.paths.detections)
        status = self.supervisor.status()
        storage_low = space.free if space.low else None
        lacking = storage_low is not None or self._out_of_reach
        degraded = status.state == "watching" and lacking
        return status.model_copy(
            update={
                "state": "degraded" if degraded else status.state,
                "storage_low": storage_low,
                "out_of_reach": self._out_of_reach,
            }
        )

    def camera_states(self) -> Mapping[str, CameraState] | None:
        if not self.supervisor.on:
            return None
        return {camera.id: camera.state for camera in self.supervisor.status().cameras}

    def _watch_states(self) -> dict[str, WatchState]:
        """For the history: a person switched it off, or it does not run."""
        states = self.camera_states()
        if states is None:
            detectors = self.settings.detectors.values()
            return {id: "paused" for detector in detectors for id in detector.cameras}
        return {
            id: "stopped" if state == "unwatched" else state
            for id, state in states.items()
        }

    def revisions(self) -> Revisions:
        return Revisions(
            settings=self._revision,
            recordings=self.archive.revision(),
            individuals=self.individuals.revision(),
        )

    # ---- what goes on by itself ----------------------------------------------------------

    async def remember_device(
        self, camera: str, source: str, device: DeviceConfig
    ) -> None:
        await self.change(lambda s: remember_device(s, camera, source, device))

    async def cameras_moved(self, moves: list[Move]) -> list[Move]:
        made = await self.save(lambda settings: move(settings, moves))
        if made and (topic := notices_topic(self.settings)):
            with contextlib.suppress(Problem):
                await publish(self.client, topic, notice(self.settings, made))
        return made

    async def take_newer_presets(self) -> None:
        """What follows a preset goes on with the one published now, once its
        models are here: watching goes on while they are downloaded."""
        await self.presets.fetch(self.client)
        identities = self.presets.identities.valid()
        if without_gone_modes(self.settings, identities) != self.settings:
            await self.change(lambda s: without_gone_modes(s, identities))
        detectors, identities = newer(
            self.settings, self.presets.detectors.valid(), identities
        )
        detectors = {
            file: preset
            for file, preset in detectors.items()
            if await self.models.download(detector_models(preset))
        }
        identities = {
            file: preset
            for file, preset in identities.items()
            if await self.models.download(preset.models)
        }
        if detectors or identities:
            await self.change(lambda s: follow(s, detectors, identities))
            logger.info("Took newer presets: %s", ", ".join([*detectors, *identities]))

    async def _follow_presets(self) -> None:
        while True:
            wait = 24 * HOUR
            try:
                await self.take_newer_presets()
            except (httpx.HTTPError, OSError, ValueError, Problem) as error:
                logger.warning("Newer presets have to wait: %r", error)
                wait = HOUR
            await asyncio.sleep(wait)

    async def _keep_history(self) -> None:
        while True:
            try:
                states = self._watch_states()
                await asyncio.to_thread(self.history.sample, states)
            except OSError:
                logger.exception("Could not note when the cameras were watched")
            await asyncio.sleep(SAMPLE_EVERY)

    def _outage_notices(self, last_ran: datetime | None) -> OutageNotices:
        def watched() -> set[str] | None:
            states = self.camera_states()
            if states is None:
                return None
            return {id for id, state in states.items() if state == "watched"}

        noted = self.notes.read()
        return OutageNotices(
            settings=lambda: self.settings,
            watched=watched,
            publish=lambda topic, words: publish(self.client, topic, words),
            note=lambda warned: self.notes.note(outages=warned),
            outages=Outages(noted.outages, last_ran if noted.monitoring else None),
        )

    @asynccontextmanager
    async def running(self) -> AsyncGenerator[None]:
        last_ran = await asyncio.to_thread(self.history.start)
        await self._read_first()
        monitoring = asyncio.create_task(self.supervisor.run())
        try:
            async with while_running(
                self._keep_history(),
                self._follow_presets(),
                self._outage_notices(last_ran).run(),
                self._cameras.run(),
                self.telegram.run(),
                self.phones.run(),
                self._keep_calling(),
            ):
                yield
        finally:
            self.supervisor.quit()
            await monitoring
            await self.live.close()
            await self.client.aclose()
