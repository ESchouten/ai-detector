"""All that a person set, as the app shows it: `Snapshot`. Every change
answers with it as it is then, so the app never has to put it together."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from starlette.requests import HTTPConnection

from aidetector.configuration.common import PresetConfig
from aidetector.configuration.detectors import DetectorConfig, WatchedConfig
from aidetector.configuration.services import (
    AgrigateConfig,
    AiConnectionConfig,
    QuietHours,
)
from aidetector.configuration.settings import OnvifConfig
from aidetector.server.api.common import Server
from aidetector.server.installation import Installation
from aidetector.server.monitoring.status import Trouble
from aidetector.server.ntfy import subscribe_link
from aidetector.server.problems import Problem
from aidetector.server.providers.agrigate import Agrigate
from aidetector.server.settings.alerts import GOOGLE_MODELS
from aidetector.server.settings.detectors import cameras_detecting
from aidetector.server.settings.following import (
    Choice,
    brought_detector,
    brought_for,
    changes_of,
)
from aidetector.server.settings.model import Settings, called
from aidetector.server.settings.presets import (
    PresetDetector,
    Presets,
    class_name,
    classes_of,
    detects,
    mode_words,
    with_modes,
)
from aidetector.server.settings.recognition import (
    cameras_following,
    cameras_reading,
)
from aidetector.server.texts import language_of

router = APIRouter()


class PresetChoice(BaseModel):
    id: str
    mode: str | None = None
    auto_update: bool = True
    """Whether it goes on with what the preset gives later."""

    def chosen(self) -> Choice:
        return Choice(self.id, self.mode, self.auto_update)

    @classmethod
    def of(cls, followed: PresetConfig | None) -> PresetChoice | None:
        if not followed:
            return None
        return cls(id=followed.id, mode=followed.mode, auto_update=followed.auto_update)


class Camera(BaseModel):
    id: str
    name: str
    source: str
    onvif: OnvifConfig | None
    detectors: list[str]


class LookedFor(BaseModel):
    """A class that a detector can look for."""

    id: str
    name: str
    on: bool
    hint: bool
    """It only hints at what the detector is about."""


class Detector(BaseModel):
    id: str
    name: str
    kind: str | None
    preset: PresetChoice | None
    """None for one with settings of its own."""
    changed: list[str]
    """What a person changed of the settings that its preset gave, as the
    settings file calls it."""
    brought: bool
    """It came with recognising a kind, and is changed with that."""
    cameras: dict[str, WatchedConfig]
    classes: list[LookedFor]
    """As far as its settings name them."""
    recipients: list[str]
    alarm: bool
    app: bool
    """Whether it alerts the phones that have the app."""
    connection: str | None
    asks: bool
    """Whether it has a question for an AI, asked once there is a connection."""


class Recipient(BaseModel):
    id: str
    name: str
    token: str
    chat: str
    quiet: QuietHours | None


class Alarm(BaseModel):
    topic: str
    link: str
    """Opens it in the ntfy app."""
    outages: bool


class Connection(AiConnectionConfig):
    id: str


class Heartbeat(BaseModel):
    """An address that is asked while the detector watches, for a service that
    warns when that stops."""

    url: str
    interval: float


class Recognition(BaseModel):
    preset: PresetChoice | None
    """None for settings of its own."""
    recognises: bool
    """Whether it tells them apart by how they look."""
    cameras: list[str]
    reading: list[str] | None
    """Where it reads the number they wear; None when it cannot."""


class KindOf(BaseModel):
    """A kind of individual, in the words of the installation's language."""

    id: str
    one: str
    a: str
    many: str
    place: str | None
    tag: str | None
    """The shape of what they wear with their name on it, as the path of an
    SVG of 160 by 150."""
    recognition: Recognition | None
    """How they are followed, if they are."""
    kept: bool
    """There are pictures of them, or were."""
    agrigate: bool
    """Agrigate knows them."""


class Mode(BaseModel):
    """Another way to do what a preset does."""

    id: str
    name: str
    about: str | None


class DetectorPreset(BaseModel):
    id: str
    name: str
    modes: list[Mode]
    kind: str | None
    classes: list[LookedFor]
    """As a detector begins."""
    asks: bool
    """Whether it has a question for an AI."""


class IdentityPreset(BaseModel):
    id: str
    kind: str
    modes: list[Mode]
    watches: bool
    """It brings the detector that follows them, for which cameras are chosen."""


class Task(BaseModel):
    """What can be asked of a camera."""

    kind: str | None
    """None for what has nothing to do with one."""
    preset: str | None
    """To detect what this detector preset is for; None to tell them apart, for
    who turned that on."""
    cameras: list[str]
    """Where it is done now."""


class Snapshot(BaseModel):
    language: str
    chosen: bool
    """A person chose that language; else it is the one this app asked for."""
    cameras: list[Camera]
    detectors: list[Detector]
    phones: list[str]
    """The names of those that take alerts, in the app."""
    recipients: list[Recipient]
    alarm: Alarm | None
    connections: list[Connection]
    google_models: list[str]
    """What a new connection to Google asks, in this order."""
    kinds: list[KindOf]
    agrigate: AgrigateConfig | None
    heartbeat: Heartbeat | None
    detector_presets: list[DetectorPreset]
    identity_presets: list[IdentityPreset]
    tasks: list[Task]
    trouble: Trouble | None
    """What is wrong with a preset of one's own."""


def _detector(settings: Settings, id: str, presets: _Presets) -> Detector:
    detector, brought = settings.detectors[id], brought_for(settings, id)
    return Detector(
        id=id,
        name=called(detector),
        kind=brought or detector.kind,
        preset=PresetChoice.of(detector.preset),
        changed=changes_of(detector),
        brought=brought is not None,
        cameras=dict(detector.cameras),
        classes=presets.classes(detector),
        recipients=[alert.recipient for alert in detector.exporters.telegram],
        alarm=detector.exporters.alarm,
        app=detector.exporters.app,
        connection=detector.vlm[0].connection if detector.vlm else None,
        asks=bool(detector.vlm),
    )


def _recognition(settings: Settings, kind: str) -> Recognition | None:
    if not (individuals := settings.individuals.get(kind)):
        return None
    return Recognition(
        preset=PresetChoice.of(individuals.preset),
        recognises=individuals.model is not None,
        cameras=cameras_following(settings, kind),
        reading=cameras_reading(settings, kind),
    )


class _Presets:
    """What there is to choose, in a language."""

    def __init__(self, presets: Presets, language: str):
        self.language = language
        self.kinds = presets.kinds.valid()
        self.detectors = presets.detectors.valid()
        self.identities = presets.identities.valid()

    def classes(self, detector: DetectorConfig | PresetDetector) -> list[LookedFor]:
        kind = self.kinds.get(detector.kind or "")
        return [
            LookedFor(
                id=id,
                name=class_name(kind, id, self.language),
                on=id not in detector.classes_off,
                hint=kind is not None and id in kind.hints,
            )
            for id in classes_of(detector)
        ]

    def modes(self, kind: str | None, modes: list[str]) -> list[Mode]:
        its = self.kinds.get(kind or "")
        told = {mode: mode_words(its, mode, self.language) for mode in modes}
        return [Mode(id=mode, **dict(words)) for mode, words in told.items()]

    def of_detectors(self) -> list[DetectorPreset]:
        return [
            DetectorPreset(
                id=id,
                name=detects(self.kinds, id, self.language),
                modes=self.modes(self.detectors[id].kind, modes),
                kind=self.detectors[id].kind,
                classes=self.classes(self.detectors[id]),
                asks=bool(self.detectors[id].vlm),
            )
            for id, modes in with_modes(self.detectors).items()
        ]

    def of_identities(self) -> list[IdentityPreset]:
        return [
            IdentityPreset(
                id=id,
                kind=self.identities[id].kind,
                modes=self.modes(self.identities[id].kind, modes),
                watches=self.identities[id].detector is not None,
            )
            for id, modes in with_modes(self.identities).items()
        ]

    def tasks(self, settings: Settings) -> list[Task]:
        """What is offered: for each kind to detect what its presets are for,
        and once a person turned that on, to tell them apart. Then what has
        nothing to do with a kind."""

        def detecting(kind: str | None, preset: str) -> Task:
            cameras = cameras_detecting(settings, preset)
            return Task(kind=kind, preset=preset, cameras=cameras)

        found = []
        for kind, known in self.kinds.items():
            offered = known.called(self.language).tasks
            found += [detecting(kind, id) for id in offered if id in self.detectors]
            if brought := brought_detector(settings, kind):
                cameras = list(settings.detectors[brought].cameras)
                found.append(Task(kind=kind, preset=None, cameras=cameras))
        others = [
            id for id in with_modes(self.detectors) if not self.detectors[id].kind
        ]
        return found + [detecting(None, id) for id in others]


def _trouble(presets: Presets) -> Trouble | None:
    for folder in (presets.kinds, presets.detectors, presets.identities):
        try:
            folder.all()
        except Problem as problem:
            return Trouble(code=problem.code, params=problem.params)
    return None


def _kinds(server: Installation, presets: _Presets, language: str) -> list[KindOf]:
    settings = server.settings
    kept = {folder.kind for folder in server.individuals.all()}
    found = []
    for id in sorted({*presets.kinds, *settings.individuals, *kept}):
        known = presets.kinds.get(id)
        words = known.called(language) if known else None
        found.append(
            KindOf(
                id=id,
                one=words.one if words else id,
                a=words.a if words else id,
                many=words.many if words else id,
                place=words.place if words else None,
                tag=known.tag if known else None,
                recognition=_recognition(settings, id),
                kept=id in kept,
                agrigate=id == Agrigate.kind,
            )
        )
    return found


def snapshot(server: Installation, asked: str) -> Snapshot:
    """`asked` is the language this app asks for."""
    settings = server.settings
    language = settings.language or language_of(asked)
    presets = _Presets(server.presets, language)
    alarm, health = settings.alarm, settings.health
    return Snapshot(
        language=language,
        chosen=settings.language is not None,
        cameras=[
            Camera(
                id=id,
                name=called(camera),
                source=camera.source,
                onvif=camera.onvif,
                detectors=[
                    d for d, det in settings.detectors.items() if id in det.cameras
                ],
            )
            for id, camera in settings.cameras.items()
        ],
        detectors=[_detector(settings, id, presets) for id in settings.detectors],
        phones=[phone.name for phone in server.access.phones()],
        recipients=[
            Recipient(id=id, name=called(r), token=r.token, chat=r.chat, quiet=r.quiet)
            for id, r in settings.recipients.items()
        ],
        alarm=Alarm(
            topic=alarm.topic, link=subscribe_link(alarm.topic), outages=alarm.outages
        )
        if alarm
        else None,
        connections=[
            Connection(id=id, **connection.model_dump())
            for id, connection in settings.ai_connections.items()
        ],
        google_models=list(GOOGLE_MODELS),
        kinds=_kinds(server, presets, language),
        agrigate=settings.providers.agrigate,
        heartbeat=Heartbeat(url=health.url, interval=health.interval)
        if health
        else None,
        detector_presets=presets.of_detectors(),
        identity_presets=presets.of_identities(),
        tasks=presets.tasks(settings),
        trouble=_trouble(server.presets),
    )


# ---- reading and changing ---------------------------------------------------------------


class Changed(BaseModel):
    id: str | None
    """Of what was added."""
    snapshot: Snapshot


class Edits:
    """Changes the settings and answers with them as they are then."""

    def __init__(self, connection: HTTPConnection, server: Server):
        self.server = server
        self._asked = connection.headers.get("accept-language", "").split(",")[0]

    @property
    def language(self) -> str:
        return self.server.settings.language or language_of(self._asked)

    def detects(self, preset: str) -> str:
        """What a new detector of this preset is called."""
        return detects(self.server.presets.kinds.valid(), preset, self.language)

    def now(self, id: str | None = None) -> Changed:
        return Changed(id=id, snapshot=snapshot(self.server, self._asked))

    async def change(self, change: Callable[[Settings], Settings]) -> Changed:
        await self.server.change(change)
        return self.now()

    async def save(self, save: Callable[[Settings], tuple[Settings, str]]) -> Changed:
        return self.now(await self.server.save(save))


Edit = Annotated[Edits, Depends()]


@router.get("/snapshot")
async def everything(edit: Edit) -> Snapshot:
    await edit.server.read()
    return edit.now().snapshot
