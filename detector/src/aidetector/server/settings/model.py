"""The settings as the server works with them: the detector's own models.

They are frozen, so every change makes new settings and can be refused as a
whole. A model remembers which fields were set, and only those are written:
what a person left out of config.json stays out of it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Container, Iterable, Mapping
from decimal import Decimal
from typing import Any, Protocol, Self

from pydantic import Field, ValidationError

from aidetector.configuration.common import ONLY_IDS, ConfigModel, Id
from aidetector.configuration.detectors import DetectorConfig
from aidetector.configuration.settings import Config
from aidetector.server.problems import Problem
from aidetector.server.texts import LANGUAGES

type Json = dict[str, Any]

SCHEMA_URL = "https://raw.githubusercontent.com/ESchouten/ai-detector/main/config/config.schema.json"


def changed[T: ConfigModel](model: T, /, **values: Any) -> T:
    """A copy with these values. A value that is the default is left out of
    the file."""
    copy = model.model_copy(update=values)
    for name in values:
        field = type(model).model_fields[name]
        if values[name] == field.get_default(call_default_factory=True):
            copy.model_fields_set.discard(name)
    return copy


class Settings(Config):
    """The detector's settings, which here need no detector yet."""

    detectors: dict[Id, DetectorConfig] = Field(
        default_factory=dict, json_schema_extra=ONLY_IDS
    )

    def having(self, **changes: Any) -> Self:
        return changed(self, **changes)


def new_settings() -> Settings:
    return read({"$schema": SCHEMA_URL, "cameras": {}, "detectors": {}})


# ---- reading and writing ----------------------------------------------------------------


def faults(error: ValidationError) -> str:
    """What is wrong and where, without what is there: that can be a password."""
    return "\n".join(
        f"{'.'.join(map(str, fault['loc'])) or 'settings'}: {fault['msg']}"
        for fault in error.errors(include_input=False, include_url=False)
    )


class _Named(Protocol):
    @property
    def name(self) -> str | None: ...


def _named[T: ConfigModel](entries: Mapping[str, T], word: str) -> dict[str, T]:
    """Everything a person can choose has a name, also when the file gives none."""
    return {
        id: entry
        if getattr(entry, "name", None)
        else changed(entry, name=f"{word} {number}")
        for number, (id, entry) in enumerate(entries.items(), 1)
    }


def read(raw: object) -> Settings:
    try:
        settings = Settings.model_validate(raw)
    except ValidationError as error:
        raise Problem("invalid_settings", detail=faults(error)) from None
    return settings.having(
        cameras=_named(settings.cameras, "Camera"),
        detectors=_named(settings.detectors, "Detector"),
        recipients=_named(settings.recipients, "Telegram"),
        ai_connections=_named(settings.ai_connections, "AI connection"),
        **(
            {"language": None}
            if settings.language and settings.language not in LANGUAGES
            else {}
        ),
    )


def written(model: ConfigModel) -> Json:
    """The model as JSON with only what was set."""
    return model.model_dump(mode="json", by_alias=True, exclude_unset=True)


def checked(settings: Settings) -> Settings:
    """Settings after a change, checked as a whole."""
    return read(written(settings))


# ---- names and IDs ----------------------------------------------------------------------


def called(entry: _Named) -> str:
    return entry.name or ""


def unique_name(name: str, taken: Container[str]) -> str:
    candidate, number = name, 2
    while candidate in taken:
        candidate, number = f"{name} ({number})", number + 1
    return candidate


def new_id(kind: str, taken: Container[str]) -> str:
    """The ID for something added: the first number that is free."""
    number = 1
    while f"{kind}-{number}" in taken:
        number += 1
    return f"{kind}-{number}"


def camera_id(source: str, taken: Container[str] = ()) -> str:
    """The ID for a camera added at this address, which it keeps when it
    moves. Recordings called a camera so before cameras had an ID. Another
    camera, added where one moved away from, gets one of its own."""
    attempt = 0
    while True:
        address = f"{source}#{attempt}" if attempt else source
        id = hashlib.sha256(address.encode()).hexdigest()[:12]
        if id not in taken:
            return id
        attempt += 1


def without[T](entries: Mapping[str, T], ids: Iterable[str]) -> dict[str, T]:
    left_out = set(ids)
    return {id: entry for id, entry in entries.items() if id not in left_out}


# ---- what the detector uses -------------------------------------------------------------


def for_detector(settings: Settings) -> Settings:
    """Without what changes nothing for the running detector: names, which
    presets are followed, and what no detector uses. It starts again only
    when this changed."""
    watched = {id for d in settings.detectors.values() for id in d.cameras}
    alerted = {
        alert.recipient
        for d in settings.detectors.values()
        for alert in d.exporters.telegram
    }
    asked = {q.connection for d in settings.detectors.values() for q in d.vlm}

    def used[T: ConfigModel](
        entries: Mapping[str, T], ids: Container[str | None], **unused: None
    ) -> dict[str, T]:
        return {
            id: changed(entry, **unused) for id, entry in entries.items() if id in ids
        }

    return settings.having(
        schema_url=None,
        language=None,
        cameras=used(settings.cameras, watched, name=None, onvif=None, device=None),
        detectors={
            # The alarm says which detector rings it.
            id: changed(d, preset=None, name=d.name if d.exporters.alarm else None)
            for id, d in settings.detectors.items()
        },
        recipients=used(settings.recipients, alerted, name=None),
        ai_connections=used(settings.ai_connections, asked, name=None),
        alarm=settings.alarm and changed(settings.alarm, outages=False),
        individuals={
            kind: changed(individuals, preset=None)
            for kind, individuals in settings.individuals.items()
        },
    )


# ---- versions of preset settings --------------------------------------------------------


def _js(value: Any) -> str:
    """JSON as a browser writes it, with sorted keys: the versions that the web
    app of versions 1.0 and 2.0 saved have to come out the same here."""
    match value:
        case dict():
            pairs = (f"{_js(key)}:{_js(value[key])}" for key in sorted(value))
            return f"{{{','.join(pairs)}}}"
        case list() | tuple():
            return f"[{','.join(map(_js, value))}]"
        case float() if math.isfinite(value) and value.is_integer():
            return str(int(value)) if abs(value) < 1e21 else _fraction(value)
        case float():
            return _fraction(value)
        case _:
            return json.dumps(value, ensure_ascii=False)


def _fraction(value: float) -> str:
    digits, e, exponent = repr(value).partition("e")
    if not e:
        return digits
    if abs(value) >= 1e21 or abs(value) < 1e-6:
        return f"{digits}e{int(exponent):+d}"
    return f"{Decimal(digits).scaleb(int(exponent)):f}"


def version(value: Any) -> str:
    """Names these settings, however they are written."""
    return hashlib.sha256(_js(value).encode()).hexdigest()
