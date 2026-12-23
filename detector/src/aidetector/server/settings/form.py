"""The settings in the one form the server works with.

config.json is kept as the JSON it is, so that what a person wrote stays as
written; the detector's models check it. In this form every camera, detector,
recipient and AI connection has a name, and what the file may leave out or
write as one value instead of a list is there, as a list. Edits are plain
functions on that JSON in memory.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import Field, ValidationError

from aidetector.configuration.common import ONLY_IDS, Id
from aidetector.configuration.detectors import DetectorConfig
from aidetector.configuration.settings import Config
from aidetector.server.problems import Problem

type Json = dict[str, Any]

LANGUAGES = ("en", "nl", "de", "fr", "es", "it", "pt", "pl", "ru", "uk", "tr", "zh")
SCHEMA_URL = "https://raw.githubusercontent.com/ESchouten/ai-detector/main/config/config.schema.json"


class Settings(Config):
    """What a person may save: the detector's settings, before there is a
    detector to start."""

    detectors: dict[Id, DetectorConfig] = Field(  # type: ignore[assignment]
        default_factory=dict, json_schema_extra=ONLY_IDS
    )


def issues(error: ValidationError) -> str:
    """What is wrong, by place, without the values: they can hold passwords."""
    return "\n".join(
        f"{'.'.join(map(str, item['loc'])) or 'settings'}: {item['msg']}"
        for item in error.errors(include_input=False, include_url=False)
    )


def check(settings: Json) -> Settings:
    try:
        return Settings.model_validate(settings)
    except ValidationError as error:
        raise Problem("invalid_settings", detail=issues(error)) from None


def _listed(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _named(entry: Json, unnamed: str) -> Json:
    return {**entry, "name": entry.get("name") or unnamed}


def complete_detector(detector: Json, unnamed: str = "Detector") -> Json:
    exporters = detector.get("exporters") or {}
    return {
        **detector,
        "name": detector.get("name") or unnamed,
        "detection": detector.get("detection") or {},
        "vlm": _listed(detector.get("vlm")),
        "exporters": {
            **exporters,
            "disk": _listed(exporters.get("disk")),
            "telegram": _listed(exporters.get("telegram")),
            "webhook": _listed(exporters.get("webhook")),
            "alarm": bool(exporters.get("alarm", False)),
        },
    }


def normalized(raw: object) -> Json:
    """The settings, checked, as a copy in the one form."""
    if not isinstance(raw, dict):
        raise Problem("invalid_settings", detail="settings: not an object")
    settings = copy.deepcopy(raw)
    check(settings)

    def numbered(key: str, change) -> Json:
        return {
            id: change(entry, number)
            for number, (id, entry) in enumerate((settings.get(key) or {}).items(), 1)
        }

    form: Json = {
        key: value
        for key, value in settings.items()
        if key
        not in {"language", "cameras", "detectors", "recipients", "ai_connections"}
    }
    if settings.get("language") in LANGUAGES:
        form["language"] = settings["language"]
    form["cameras"] = numbered(
        "cameras",
        lambda camera, n: {
            **_named(camera, f"Camera {n}"),
            "source": camera["source"].strip(),
        },
    )
    form["detectors"] = numbered(
        "detectors", lambda d, n: complete_detector(d, f"Detector {n}")
    )
    form["recipients"] = numbered("recipients", lambda r, n: _named(r, f"Telegram {n}"))
    form["ai_connections"] = numbered(
        "ai_connections", lambda c, n: _named(c, f"AI connection {n}")
    )
    form["individuals"] = settings.get("individuals") or {}
    return form


def empty() -> Json:
    return normalized({"$schema": SCHEMA_URL, "cameras": {}, "detectors": {}})


def new_id(kind: str, taken: Mapping[str, object]) -> str:
    """The ID for something added: the first number that is free."""
    number = 1
    while f"{kind}-{number}" in taken:
        number += 1
    return f"{kind}-{number}"


def unique_name(name: str, used: Iterable[str]) -> str:
    names = set(used)
    candidate, suffix = name, 2
    while candidate in names:
        candidate, suffix = f"{name} ({suffix})", suffix + 1
    return candidate


def camera_id(source: str, taken: Mapping[str, object] = {}) -> str:
    """The ID for a camera added at this address, which it keeps when its
    address changes; what recordings called a camera before cameras had an
    ID, unless one that moved away has it."""
    attempt = 0
    while True:
        name = f"{source}#{attempt}" if attempt else source
        id = hashlib.sha256(name.encode()).hexdigest()[:12]
        if id not in taken:
            return id
        attempt += 1


def followed_cameras(settings: Json, kind: str) -> set[str]:
    """The cameras a kind of individual is followed on: those of a detector
    that tracks with a segmentation model, unless it is about another kind."""
    return {
        camera
        for detector in settings["detectors"].values()
        if (yolo := detector.get("yolo"))
        and yolo.get("tracking")
        and yolo.get("task") == "segment"
        and (detector.get("kind") or kind) == kind
        for camera in detector["cameras"]
    }


def detector_settings(detector: Json) -> Json:
    """What a preset gives a detector: not its name, cameras, checks and
    delivery. The kind it is about follows from which preset it is."""
    return {
        key: value
        for key, value in detector.items()
        if key not in {"name", "preset", "kind", "cameras", "vlm", "exporters"}
    }


def _js(value: Any) -> str:
    """JSON as a browser writes it, keys in order: versions made by version
    1.0 and the web application stay the same here."""
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(
                f"{json.dumps(key, ensure_ascii=False)}:{_js(value[key])}"
                for key in sorted(value)
            )
            + "}"
        )
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_js(item) for item in value) + "]"
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if isinstance(value, float):
        if math.isfinite(value) and value == int(value) and abs(value) < 1e21:
            return str(int(value))
        text = repr(value)
        if "e" in text:
            mantissa, exponent = text.split("e")
            text = f"{mantissa}e{'-' if exponent.startswith('-') else '+'}{int(exponent.lstrip('+-'))}"
        return text
    return json.dumps(value, ensure_ascii=False)


def version(settings: Any) -> str:
    return hashlib.sha256(_js(settings).encode()).hexdigest()


def preset_version(detector: Json) -> str:
    """Names the detection settings a preset gives. A detector keeps the
    version it was given, which tells later whether it still has those
    settings and whether the preset moved on."""
    return version(detector_settings(detector))
