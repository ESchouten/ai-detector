"""The settings as versions up to 1.0 saved them.

config.json was for the detector and app.json for the web application, and
the two had to agree. A camera was its address, a recipient its bot and chat
and an AI connection all its settings, each written out wherever it was used,
and app.json told the names in lists of the same order. The first versions
left names and options empty. Nothing else knows of this form.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from aidetector.server.kinds import kind_of_preset
from aidetector.server.problems import Problem
from aidetector.server.settings.form import SCHEMA_URL, Json, camera_id

NTFY = "https://ntfy.sh"


def is_version_1_0(config: Any, app: Any) -> bool:
    """Whether config.json and app.json, None where missing, are of a version up to 1.0."""
    if config is not None:
        return isinstance(config, dict) and isinstance(config.get("detectors"), list)
    return isinstance(app, dict) and isinstance(app.get("streams"), list)


def noted_camera(id: str) -> str:
    """Version 1.0 called a camera by the whole SHA-256 of the address it was added at."""
    return id[:12] if re.fullmatch(r"[0-9a-f]{64}", id) else id


def _filled(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _listed(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


class _Loose(BaseModel):
    model_config = ConfigDict(extra="allow")


class _Stream(BaseModel):
    source: str
    label: str | None = None
    connection: dict[str, Any] | None = None
    device: Any = None

    @field_validator("source")
    @classmethod
    def trimmed(cls, value: str) -> str:
        return value.strip()


class _Telegram(BaseModel):
    label: str | None = None
    token: str
    chat: str
    quiet: Any = None


class _Service(BaseModel):
    label: str | None = None
    model: str | list[str] | None = None
    key: str | None = None
    url: str | None = None
    headers: dict[str, str] | None = None


class _Detector(BaseModel):
    label: str | None = None
    preset: str | None = None
    presetVersion: str | None = None
    autoUpdate: bool | None = None
    mode: str | None = None


class _Alarm(BaseModel):
    topic: str
    outages: bool | None = None


class _Identity(BaseModel):
    detector: str | None = None


class _App(BaseModel):
    language: str | None = None
    streams: list[_Stream] = []
    telegrams: list[_Telegram] = []
    llms: list[_Service] = []
    phoneAlarm: _Alarm | None = None
    detectors: list[_Detector] = []
    # Only test versions followed individuals, with a detector a preset brought.
    identity: _Identity | None = None

    @field_validator("streams", "telegrams", "llms", "detectors", mode="before")
    @classmethod
    def lists(cls, value: Any) -> Any:
        return [] if value is None else value


def _app(saved: Any) -> _App:
    try:
        return _App.model_validate(saved or {})
    except ValidationError as error:
        # Only where it is: the message itself can quote an address or a password.
        places = sorted(
            {".".join(map(str, e["loc"])) or "(root)" for e in error.errors()}
        )
        raise Problem(
            "invalid_old_settings", file="app.json", places=", ".join(places)
        ) from None


def _config(saved: Any) -> Json:
    config = saved if isinstance(saved, dict) else {"detectors": []}
    detectors = config.get("detectors")
    if not isinstance(detectors, list) or not all(
        isinstance(d, dict) for d in detectors
    ):
        raise Problem("invalid_old_settings", file="config.json", places="detectors")
    for index, detector in enumerate(detectors):
        detection = detector.get("detection")
        if not isinstance(detection, dict):
            raise Problem(
                "invalid_old_settings",
                file="config.json",
                places=f"detectors.{index}.detection",
            )
        if not all(
            isinstance(source, str) for source in _listed(detection.get("source"))
        ):
            raise Problem(
                "invalid_old_settings",
                file="config.json",
                places=f"detectors.{index}.detection.source",
            )
    return config


class _Shared:
    """Entries told in full wherever they were used, each kept once with an ID."""

    def __init__(self, kind: str, unnamed: str):
        self.entries: dict[str, Json] = {}
        self.kind = kind
        self.unnamed = unnamed

    def id(self, settings: Json, same, name: str | None = None) -> str:
        for id, entry in self.entries.items():
            if same(entry):
                return id
        number = len(self.entries) + 1
        id = f"{self.kind}-{number}"
        self.entries[id] = {**settings, "name": name or f"{self.unnamed} {number}"}
        return id


def _models_at(names: list[str], url: str | None) -> Json:
    """Version 1.0 asked through LiteLLM, which had ways of its own for OpenAI and Ollama."""
    model = [re.sub(r"^ollama_chat/", "ollama/", name) for name in names]
    if not url:
        return {
            "model": [name if "/" in name else f"openai/{name}" for name in model],
            "url": None,
        }
    ollama = any(name.startswith("ollama/") for name in model)
    return {
        "model": model,
        "url": re.sub(r"(/v1)?/*$", "/v1", url, count=1) if ollama else url,
    }


class _Conversion:
    """Recipients and AI connections that version 1.0 told in full wherever
    they were used, each kept once; and the phone alarm, which was a webhook."""

    def __init__(self, notes: _App):
        self.recipients = _Shared("recipient", "Telegram")
        self.connections = _Shared("connection", "AI connection")
        self.alarm_url = notes.phoneAlarm and f"{NTFY}/{notes.phoneAlarm.topic}"
        for telegram in notes.telegrams:
            self.recipient(
                telegram.token, telegram.chat, telegram.quiet, _filled(telegram.label)
            )
        for llm in notes.llms:
            self.connection(llm, _filled(llm.label))

    def recipient(
        self, token: str, chat: str, quiet: Any, name: str | None = None
    ) -> str:
        settings = {
            "token": token,
            "chat": chat,
            **({"quiet": quiet} if quiet is not None else {}),
        }
        return self.recipients.id(
            settings,
            lambda known: known["token"] == token and known["chat"] == chat,
            name,
        )

    def connection(self, service: _Service, name: str | None = None) -> str:
        settings = {
            **_models_at(_listed(service.model), service.url),
            "key": service.key,
            "headers": service.headers or {},
        }
        return self.connections.id(
            settings,
            lambda known: {**known, "name": ""} == {**settings, "name": ""},
            name,
        )

    def rings_alarm(self, webhook: Json) -> bool:
        url = webhook.get("url", "")
        alarm = self.alarm_url
        return bool(alarm) and (url == alarm or url.startswith(f"{alarm}?"))

    def questions(self, settings: Json) -> list[Json]:
        """Without a key a question was not asked yet, or no longer."""
        return [
            {
                **{
                    key: value
                    for key, value in question.items()
                    if key not in {"model", "key", "url", "headers"}
                },
                **(
                    {"connection": self.connection(_Service.model_validate(question))}
                    if question.get("key") is not None
                    else {}
                ),
            }
            for question in _listed(settings.get("vlm"))
        ]

    def exporters(self, exporters: Json) -> Json:
        webhooks = _listed(exporters.get("webhook"))
        return {
            **exporters,
            "telegram": [
                {
                    **{
                        key: value
                        for key, value in alert.items()
                        if key not in {"token", "chat", "quiet"}
                    },
                    "recipient": self.recipient(
                        alert["token"], alert["chat"], alert.get("quiet")
                    ),
                }
                for alert in _listed(exporters.get("telegram"))
            ],
            "webhook": [
                webhook for webhook in webhooks if not self.rings_alarm(webhook)
            ],
            "alarm": any(self.rings_alarm(webhook) for webhook in webhooks),
        }

    def detector(self, settings: Json, about: _Detector) -> Json:
        label = _filled(about.label)
        detection = dict(settings.get("detection") or {})
        sources = [source.strip() for source in _listed(detection.pop("source", None))]
        areas = detection.pop("areas", None) or {}
        yolo, exporters = settings.get("yolo"), settings.get("exporters")
        preset, version = _filled(about.preset), _filled(about.presetVersion)
        converted: Json = {
            **({"name": label} if label else {}),
            **(
                {
                    "preset": {
                        "id": preset,
                        "version": version,
                        "auto_update": about.autoUpdate is not False,
                        **({"mode": mode} if (mode := _filled(about.mode)) else {}),
                    }
                }
                if preset and version
                else {}
            ),
            **({"kind": kind} if preset and (kind := kind_of_preset(preset)) else {}),
            "cameras": {
                camera_id(source): (
                    {"area": areas[source]} if areas.get(source) else {}
                )
                for source in sources
            },
            "detection": detection,
            # The first versions wrote a strategy, which none of them used.
            **(
                {
                    "yolo": {
                        key: value for key, value in yolo.items() if key != "strategy"
                    }
                }
                if isinstance(yolo, dict)
                else {}
            ),
            **{
                key: value
                for key, value in settings.items()
                if key not in {"detection", "yolo", "vlm", "exporters"}
            },
            "vlm": self.questions(settings),
        }
        if isinstance(exporters, dict):
            converted["exporters"] = self.exporters(exporters)
        return converted


def _cameras(notes: _App, detectors: list[Json]) -> Json:
    cameras: Json = {}
    for stream in notes.streams:
        cameras[camera_id(stream.source)] = {
            # The first version named a camera after its address, login details included.
            **(
                {"name": label}
                if (label := _filled(stream.label)) and label != stream.source
                else {}
            ),
            "source": stream.source,
            **(
                {
                    "onvif": {
                        "address": address,
                        "profile": _filled(stream.connection.get("profileToken")),
                    }
                }
                if stream.connection
                and (address := _filled(stream.connection.get("address")))
                else {}
            ),
            **({"device": stream.device} if stream.device is not None else {}),
        }
    for detector in detectors:
        for source in _listed((detector.get("detection") or {}).get("source")):
            cameras.setdefault(camera_id(source.strip()), {"source": source.strip()})
    return cameras


def from_version_1_0(config: Any, app: Any) -> Json:
    """The settings of version 1.0 as the one file of the present form, still to be checked."""
    old = _config(config)
    notes = _app(app)
    conversion = _Conversion(notes)
    identity_label = _filled(notes.identity.detector) if notes.identity else None
    detectors = [
        conversion.detector(
            settings,
            notes.detectors[index] if index < len(notes.detectors) else _Detector(),
        )
        for index, settings in enumerate(old["detectors"])
        # Following individuals is turned on anew, which brings its own detector again.
        if not identity_label
        or index >= len(notes.detectors)
        or _filled(notes.detectors[index].label) != identity_label
    ]
    return {
        "$schema": SCHEMA_URL,
        **({"language": notes.language} if notes.language else {}),
        "cameras": _cameras(notes, old["detectors"]),
        "detectors": {
            f"detector-{n}": detector for n, detector in enumerate(detectors, 1)
        },
        "recipients": conversion.recipients.entries,
        "ai_connections": conversion.connections.entries,
        **(
            {"alarm": notes.phoneAlarm.model_dump(exclude_none=True)}
            if notes.phoneAlarm
            else {}
        ),
        **{
            key: value
            for key, value in old.items()
            if key not in {"detectors", "individuals"}
        },
    }
