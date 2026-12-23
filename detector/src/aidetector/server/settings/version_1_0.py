"""The settings as versions up to 1.0 saved them, and nothing else knows of.

config.json was for the detector and app.json for the web application, whose
lists had to be of the same order. A camera was its address, a recipient its
bot and chat, an AI connection all its settings, each written out in full
wherever it was used. The first versions left names and options empty.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ValidationError

from aidetector.server.problems import Problem
from aidetector.server.settings.model import SCHEMA_URL, Json, camera_id

NTFY = "https://ntfy.sh"


def is_version_1_0(config: Any, app: Any) -> bool:
    """Whether these files, None where missing, are of a version up to 1.0."""
    if config is None:
        return isinstance(app, dict) and isinstance(app.get("streams"), list)
    return isinstance(config, dict) and isinstance(config.get("detectors"), list)


def camera_then(id: str) -> str:
    """The ID now of a camera that version 1.0 called by the whole SHA-256 of
    the address it was added at."""
    return id[:12] if re.fullmatch(r"[0-9a-f]{64}", id) else id


def _filled(value: Any) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _several(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


type Text = Annotated[str | None, BeforeValidator(_filled)]
"""A text, which was left empty where there was none."""
type Several[T] = Annotated[list[T], BeforeValidator(_several)]


class Stream(BaseModel):
    source: Annotated[str, BeforeValidator(lambda v: _filled(v) or v)]
    label: Text = None
    connection: dict[str, Any] | None = None
    device: Any = None


class TelegramChat(BaseModel):
    label: Text = None
    token: str
    chat: str
    quiet: Any = None


class Service(BaseModel):
    label: Text = None
    model: Several[str] = []
    key: str | None = None
    url: str | None = None
    headers: dict[str, str] | None = None


class DetectorNotes(BaseModel):
    label: Text = None
    preset: Text = None
    presetVersion: Text = None
    autoUpdate: bool | None = None
    mode: Text = None


class PhoneAlarm(BaseModel):
    topic: str
    outages: bool | None = None


class Following(BaseModel):
    detector: Text = None


class App(BaseModel):
    """app.json, as far as it held settings."""

    language: str | None = None
    streams: Several[Stream] = []
    telegrams: Several[TelegramChat] = []
    llms: Several[Service] = []
    phoneAlarm: PhoneAlarm | None = None
    detectors: Several[DetectorNotes] = []
    identity: Following | None = None
    """Only test versions followed individuals, with a detector a preset brought."""


class Detection(BaseModel, extra="allow"):
    source: Several[str] = []
    areas: dict[str, Any] | None = None


class Detector(BaseModel, extra="allow"):
    detection: Detection


class Config(BaseModel, extra="allow"):
    detectors: list[Detector] = []


def _read[T: BaseModel](kind: type[T], file: str, value: Any) -> T:
    try:
        return kind.model_validate({} if value is None else value)
    except ValidationError as error:
        # Only where it is wrong: the message itself can quote a password.
        places = {".".join(map(str, e["loc"])) or "(root)" for e in error.errors()}
        detail = f"{file}: {', '.join(sorted(places))}"
        raise Problem("invalid_settings", detail=detail) from None


def _asked(service: Service) -> Json:
    """Version 1.0 asked through LiteLLM, which knew OpenAI's models without
    its name, and Ollama's own way of asking beside the usual one."""
    models = [re.sub(r"^ollama_chat/", "ollama/", name) for name in service.model]
    url = service.url
    if not url:
        models = [name if "/" in name else f"openai/{name}" for name in models]
        url = None
    elif any(name.startswith("ollama/") for name in models):
        url = re.sub(r"(/v1)?/*$", "/v1", url, count=1)
    return {
        "model": models,
        "key": service.key,
        "url": url,
        "headers": service.headers or {},
    }


class _Once:
    """Entries that were written in full wherever they were used, each kept
    once and named by an ID."""

    def __init__(self, kind: str, *same: str):
        self.kind = kind
        self.same = same
        self.entries: dict[str, Json] = {}

    def id(self, entry: Json, name: str | None = None) -> str:
        for id, known in self.entries.items():
            if all(known[key] == entry[key] for key in self.same):
                return id
        id = f"{self.kind}-{len(self.entries) + 1}"
        self.entries[id] = {**({"name": name} if name else {}), **entry}
        return id


class _Conversion:
    def __init__(self, app: App, kind_of: Callable[[str], str | None]):
        self.kind_of = kind_of
        self.recipients = _Once("recipient", "token", "chat")
        self.connections = _Once("connection", "model", "key", "url", "headers")
        self.alarm = app.phoneAlarm and f"{NTFY}/{app.phoneAlarm.topic}"
        for chat in app.telegrams:
            self.recipient(chat, chat.label)
        for service in app.llms:
            self.connections.id(_asked(service), service.label)

    def recipient(self, chat: TelegramChat, name: str | None = None) -> str:
        entry = chat.model_dump(include={"token", "chat", "quiet"}, exclude_none=True)
        return self.recipients.id(entry, name)

    def rings(self, webhook: Json) -> bool:
        """Whether this webhook is the phone alarm, which was one."""
        return bool(self.alarm) and webhook.get("url", "").split("?")[0] == self.alarm

    def question(self, question: Json) -> Json:
        """Without a key it was not asked yet, or no longer."""
        about = {"model", "key", "url", "headers"}
        kept = {key: value for key, value in question.items() if key not in about}
        if question.get("key") is None:
            return kept
        service = Service.model_validate(question)
        return {**kept, "connection": self.connections.id(_asked(service))}

    def alert(self, alert: Json) -> Json:
        about = {"token", "chat", "quiet"}
        kept = {key: value for key, value in alert.items() if key not in about}
        return {
            **kept,
            "recipient": self.recipient(TelegramChat.model_validate(alert)),
        }

    def exporters(self, exporters: Json) -> Json:
        webhooks = _several(exporters.get("webhook"))
        return {
            **exporters,
            "telegram": [self.alert(a) for a in _several(exporters.get("telegram"))],
            "webhook": [w for w in webhooks if not self.rings(w)],
            "alarm": any(map(self.rings, webhooks)),
        }

    def detector(self, detector: Detector, notes: DetectorNotes) -> Json:
        settings: Json = dict(detector.model_extra or {})
        areas = detector.detection.areas or {}
        settings["detection"] = detector.detection.model_extra or {}
        settings["cameras"] = {
            camera_id(source.strip()): {"area": area}
            if (area := areas.get(source.strip()))
            else {}
            for source in detector.detection.source
        }
        settings["vlm"] = [self.question(q) for q in _several(settings.get("vlm"))]
        if isinstance(yolo := settings.get("yolo"), dict):
            # The first versions wrote a strategy, which none of them used.
            settings["yolo"] = {k: v for k, v in yolo.items() if k != "strategy"}
        if isinstance(exporters := settings.get("exporters"), dict):
            settings["exporters"] = self.exporters(exporters)
        if notes.label:
            settings["name"] = notes.label
        if notes.preset and (kind := self.kind_of(notes.preset)):
            settings["kind"] = kind
        if notes.preset and notes.presetVersion:
            settings["preset"] = {
                "id": notes.preset,
                "version": notes.presetVersion,
                "auto_update": notes.autoUpdate is not False,
                **({"mode": notes.mode} if notes.mode else {}),
            }
        return settings


def _camera(stream: Stream) -> Json:
    connection = stream.connection or {}
    camera: Json = {"source": stream.source}
    # The first version named a camera after its address, login included.
    if stream.label and stream.label != stream.source:
        camera["name"] = stream.label
    if address := _filled(connection.get("address")):
        camera["onvif"] = {
            "address": address,
            "profile": _filled(connection.get("profileToken")),
        }
    if stream.device is not None:
        camera["device"] = stream.device
    return camera


def from_version_1_0(
    config: Any, app: Any, kind_of: Callable[[str], str | None]
) -> Json:
    """The settings of version 1.0 in the present form, still to be checked.
    `kind_of` says which kind a detector preset is about."""
    old, notes = _read(Config, "config.json", config), _read(App, "app.json", app)
    conversion = _Conversion(notes, kind_of)
    empty = DetectorNotes()
    noted = [*notes.detectors, *[empty] * len(old.detectors)]
    # Following individuals is turned on anew, which brings its own detector.
    following = notes.identity and notes.identity.detector
    detectors = [
        conversion.detector(detector, about)
        for detector, about in zip(old.detectors, noted, strict=False)
        if not following or about.label != following
    ]
    cameras = {camera_id(s.source): _camera(s) for s in notes.streams}
    for detector in old.detectors:
        for source in map(str.strip, detector.detection.source):
            cameras.setdefault(camera_id(source), {"source": source})
    settings: Json = {
        "$schema": SCHEMA_URL,
        "cameras": cameras,
        "detectors": {f"detector-{n}": d for n, d in enumerate(detectors, 1)},
        "recipients": conversion.recipients.entries,
        "ai_connections": conversion.connections.entries,
        # Such as the heartbeat; individuals are turned on anew.
        **without_individuals(old.model_extra or {}),
    }
    if notes.language:
        settings["language"] = notes.language
    if notes.phoneAlarm:
        settings["alarm"] = notes.phoneAlarm.model_dump(exclude_none=True)
    return settings


def without_individuals(settings: Json) -> Json:
    return {key: value for key, value in settings.items() if key != "individuals"}
