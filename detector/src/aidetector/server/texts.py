"""The few words the server itself sends: to Telegram, to the phone alarm and
to the detector for its own messages. Everything else the app words.

texts.json holds each text in the twelve languages of the app, made from its
translations.
"""

from __future__ import annotations

import json
from datetime import datetime
from functools import cache
from importlib import resources
from typing import Literal, get_args

from babel.dates import format_datetime, format_time

Language = Literal[
    "en", "nl", "de", "fr", "es", "it", "pt", "pl", "ru", "uk", "tr", "zh"
]
LANGUAGES: tuple[str, ...] = get_args(Language)
_LOCALES = {"zh": "zh_Hans"}


@cache
def _texts() -> dict[str, dict[str, str]]:
    return json.loads(
        resources.files(__package__).joinpath("texts.json").read_text("utf-8")
    )


def language_of(language: str | None) -> str:
    """A language of the app: a regional one as its own, else English."""
    base = (language or "en").replace("_", "-").split("-")[0].lower()
    return base if base in LANGUAGES else "en"


def text(language: str | None, key: str, **values: str) -> str:
    texts = _texts()[key]
    return texts.get(language_of(language), texts["en"]).format(**values)


def has_text(key: str) -> bool:
    return key in _texts()


def moment(at: datetime, language: str | None, now: datetime | None = None) -> str:
    """The time of day for today, and the day with it for another day."""
    now = now or datetime.now().astimezone()
    at = at.astimezone(now.tzinfo)
    locale = _LOCALES.get(language_of(language), language_of(language))
    if at.date() == now.date():
        return format_time(at, "short", locale=locale)
    return format_datetime(at, "EEE d MMM HH:mm", locale=locale)
