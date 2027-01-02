"""The few words the server sends itself: to Telegram, to phones that ring and
to the detector for its alerts. The app has its own.

texts.json holds each in every language of the app.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from functools import cache
from importlib import resources

from babel.dates import (
    format_date,
    format_skeleton,
    format_time,
    format_timedelta,
    get_relative_name,
)
from babel.numbers import format_decimal
from babel.units import format_unit

LANGUAGES = ("en", "nl", "de", "fr", "es", "it", "pt", "pl", "ru", "uk", "tr", "zh")


@cache
def _texts() -> dict[str, dict[str, str]]:
    file = resources.files(__package__) / "texts.json"
    return json.loads(file.read_text("utf-8"))


def language_of(asked: str | None) -> str:
    """The app's language for one that is asked for, such as nl-BE; English
    when it has none."""
    language = (asked or "").replace("_", "-").partition("-")[0].lower()
    return language if language in LANGUAGES else "en"


def text(language: str | None, key: str, **values: str) -> str:
    return _texts()[key][language_of(language)].format(**values)


def capitalised(words: str, language: str | None) -> str:
    """As they begin a sentence."""
    first = "İ" if language == "tr" and words[:1] == "i" else words[:1].upper()
    return first + words[1:]


def day(on: date, language: str | None) -> str:
    """3 October 2026."""
    language = language_of(language)
    return format_date(on, "long", "en_GB" if language == "en" else language)


def _named(days: int, language: str) -> str | None:
    """Yesterday, today or tomorrow."""
    return get_relative_name("day", days, locale=language) if abs(days) < 2 else None


def short_day(on: date, language: str | None, today: date) -> str:
    """Sat 3 Oct, or yesterday, and of another year 3 Oct 2025."""
    language = language_of(language)
    if named := _named((on - today).days, language):
        return named
    skeleton = "MMMEd" if on.year == today.year else "yMMMd"
    locale = "en_GB" if language == "en" else language
    return format_skeleton(skeleton, on, locale=locale)


def number(value: float, language: str | None) -> str:
    """3, or 31.5."""
    return format_decimal(value, "#,##0.#", locale=language_of(language))


def days(count: int, language: str | None) -> str:
    """62 days."""
    return format_unit(count, "duration-day", locale=language_of(language))


def days_ago(days: int, language: str | None) -> str:
    """21 days ago, yesterday, or in 9 days."""
    language = language_of(language)
    return _named(-days, language) or format_timedelta(
        timedelta(days=-days),
        granularity="day",
        threshold=abs(days) + 1,
        add_direction=True,
        locale=language,
    )


def hours_ago(hours: int, language: str | None) -> str:
    """14 hours ago, or in 2 hours."""
    return format_timedelta(
        timedelta(hours=-hours),
        granularity="hour",
        threshold=abs(hours) + 1,
        add_direction=True,
        locale=language_of(language),
    )


def moment(at: datetime, language: str | None, now: datetime) -> str:
    """The time, with its day when that is not today."""
    at, language = at.astimezone(now.tzinfo), language_of(language)
    locale = "en_GB" if language == "en" else language
    time = format_time(at, "short", locale=locale)
    if at.date() == now.date():
        return time
    return f"{format_skeleton('MMMEd', at, locale=locale)} {time}"
