"""What a kind of individual is called, and what there is to tell of one.

A system that knows them, such as Agrigate, passes on its own fields. The file
of a kind has the texts those go in, such as `{daysInMilk:days} in milk`, so
nothing else here has to know a field. A text with a field in it that the
system does not have of somebody is left out.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from aidetector.server.texts import (
    capitalised,
    day,
    days,
    days_ago,
    hours_ago,
    number,
    short_day,
)

type Value = str | float
type Fields = Mapping[str, Value]
"""What a system knows of one, as it calls that itself."""

FIELD = re.compile(r"\{(\w+)(?::(\w+))?\}")
FORMATS = ("", "days", "ago", "date", "day", "hours")
"""As it is, and for a day or a number of days: 62 days, 21 days ago or in 9
days, 3 October 2026, and Sat 3 Oct. For a moment also 14 hours ago."""
HOUR = timedelta(hours=1)


class FileModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    """A newer file may tell more than this version asks."""


# ---- the file ---------------------------------------------------------------------------


class ModeWords(FileModel):
    name: str
    about: str | None = None
    """What it does otherwise than the preset itself, for who has to choose."""


class KindWords(FileModel):
    """What a language calls them, as a dictionary has it and as it stands
    within a sentence. The app's own sentences take these in."""

    one: str
    a: str
    """One of them, as what is chosen or tapped: a cow."""
    many: str
    place: str | None = None
    """Where they are, as the title of that part of the app: the barn."""
    tasks: dict[str, str] = {}
    """What the detector presets that setup offers detect, by preset."""
    now: dict[str, str] = {}
    """What one is when such a preset finds her, by preset: in heat."""
    classes: dict[str, str] = {}
    """What the classes of those presets' models are called: a raised tail."""
    modes: dict[str, ModeWords] = {}
    """What the modes of those presets are, by mode."""
    texts: dict[str, str] = {}
    """What there is to tell of one, with fields in it."""
    values: dict[str, dict[str, str]] = {}
    """What a field says in a word of its own, by field and word. One that is
    not here is as good as not known."""
    places: dict[str, str] = {}
    """What a system calls the places where it knows who is there."""


class Saying(FileModel):
    """A text for those of whom this is so. In a file one for everybody is
    only its text."""

    when: dict[str, Value] = {}
    say: str | None = None
    """By its key in `texts`, or itself when it is the same in every language.
    None when there is nothing to tell."""

    @model_validator(mode="before")
    @classmethod
    def for_everybody(cls, value: Any) -> Any:
        return {"say": value} if isinstance(value, str) else value


class Due(FileModel):
    """Something that is to come for those of whom a system knows a day, or
    when it counts in hours, a moment."""

    of: dict[str, str] = Field(min_length=1)
    """The fields with the day that it counts from, each with the text that tells
    it. Of somebody with more of these days the last one counts."""
    after: tuple[int, ...] = (0,)
    """It is to come so many days after that day, or once more after so many."""
    within: tuple[int, int]
    """From and until how many days from now it is told; what should have come
    already is below zero."""
    hours: bool = False
    """These are hours instead of days."""
    most: float = Field(1, gt=0, le=1)
    """It is told when it is so for at most this part of those for whom it can
    be. For more of them it tells something of the system, such as that it has
    not been heard for a while, and nothing of any of them."""
    when: dict[str, tuple[Value, ...]] = {}
    """What their fields have to say besides, each one of these."""
    presets: tuple[str, ...] = ()
    """The detector presets that find it. When nobody can tell whom one of their
    events is about, it can be one of these."""


class Kind(FileModel):
    presets: dict[str, tuple[str, ...]]
    """The detector presets that are about them, each with the facts that its
    alerts tell of one that is recognised."""
    go: frozenset[str] = frozenset()
    """Those for which somebody has to go and look at once, also at night."""
    hints: frozenset[str] = frozenset()
    """The classes that only hint at what a preset is about, as a raised tail at
    a calving. An event of nothing else is not that yet."""
    best: dict[str, tuple[float, float]] = {}
    """When it is best to do something about what a preset finds: from and until
    so many hours after it began."""
    tag: str | None = Field(None, pattern=r"^M[\d\s,.+MmZzLlHhVvCcSsQqTtAa-]+$")
    """The shape of what they wear with their name on it, as the path of an SVG
    of 160 by 150, such as an ear tag. The name goes in its lower two thirds."""
    facts: dict[str, tuple[Saying, ...]] = {}
    """What alerts can tell of one: the first of these that can be said."""
    due: dict[str, Due] = {}
    """What is to come, by the key of the text that it is called with, the one
    that can wait least first."""
    page: dict[str, str] = {}
    """What the page of one shows, in this order: a text, and what it is of."""
    moments: dict[str, str] = {}
    """What the page has a line of: a text, and the field with the day, or with
    how many days ago it was. The line begins at the first."""
    since: str | None = None
    """The text that says since when that is."""
    words: dict[str, KindWords]

    @field_validator("words")
    @classmethod
    def in_english(cls, words: dict[str, KindWords]) -> dict[str, KindWords]:
        """The words for a language that the file does not have."""
        if "en" not in words:
            raise ValueError("it needs words in English")
        return words

    @model_validator(mode="after")
    def can_be_told(self) -> Self:
        said = [s.say for sayings in self.facts.values() for s in sayings if s.say]
        said += [text for due in self.due.values() for text in due.of.values()]
        named = {*self.page, *self.moments, *([self.since] if self.since else [])}
        named |= {*self.due, *(key for key in said if not FIELD.search(key))}
        if missing := named - self.words["en"].texts.keys():
            raise ValueError(f"no text in English for {', '.join(sorted(missing))}")
        texts = [text for words in self.words.values() for text in words.texts.values()]
        for text in (*said, *self.page.values(), *texts):
            for field, format in FIELD.findall(text):
                if format not in FORMATS:
                    raise ValueError(f"{field} cannot be told as {format}")
        return self

    def called(self, language: str | None) -> KindWords:
        return self.words.get(language or "en", self.words["en"])


# ---- telling ----------------------------------------------------------------------------


class Fact(BaseModel):
    name: str
    value: str


class Milestone(BaseModel):
    name: str
    on: date


@dataclass(frozen=True)
class Awaited:
    """Somebody for whom something is to come."""

    name: str
    away: float
    """In how many days it is to come, or hours; below zero when it should have
    come already."""
    told: str


@dataclass(frozen=True)
class Coming:
    called: str
    presets: tuple[str, ...]
    who: tuple[Awaited, ...]
    """The first one first."""


@dataclass(frozen=True)
class Teller:
    """Tells what a system knows of those of a kind."""

    kind: Kind
    language: str | None
    now: datetime

    @property
    def today(self) -> date:
        return self.now.date()

    def facts(self, fields: Fields) -> dict[str, str]:
        """What alerts can tell of one, by fact."""
        told = {fact: self._first(s, fields) for fact, s in self.kind.facts.items()}
        return {fact: text for fact, text in told.items() if text}

    def page(self, fields: Fields) -> list[Fact]:
        told = [
            (self._text(name, fields), self._filled(of, fields))
            for name, of in self.kind.page.items()
        ]
        return [
            Fact(name=name, value=capitalised(value, self.language))
            for name, value in told
            if name and value
        ]

    def moments(self, fields: Fields) -> list[Milestone]:
        told = [
            (self._text(name, fields), self._on(fields.get(field)))
            for name, field in self.kind.moments.items()
        ]
        return [Milestone(name=name, on=on) for name, on in told if name and on]

    def coming(self, everyone: Mapping[str, Fields]) -> list[Coming]:
        """What is to come for those that a system knows, by name."""
        found = []
        for key, due in self.kind.due.items():
            last = {n: on for n, f in everyone.items() if (on := self._last(due, f))}
            who = [
                awaited
                for name, on in last.items()
                if (awaited := self._due(due, name, everyone[name], *on))
            ]
            if not who or len(who) > due.most * len(last):
                continue
            if called := self._text(key, {}):
                who.sort(key=lambda awaited: awaited.away)
                found.append(Coming(called, due.presets, tuple(who)))
        return found

    def _last(self, due: Due, fields: Fields) -> tuple[float, str] | None:
        """How long from now the last of its days is, and the text that tells it;
        None for somebody for whom it cannot be, or without such a day."""
        if any(fields.get(field) not in is_ for field, is_ in due.when.items()):
            return None
        away = self._hours if due.hours else self._days
        known = [(away(fields.get(field)), text) for field, text in due.of.items()]
        days = [(on, text) for on, text in known if on is not None]
        # Of two on the same day the one that the file has last.
        return max(reversed(days), key=lambda each: each[0], default=None)

    def _due(
        self, due: Due, name: str, fields: Fields, last: float, text: str
    ) -> Awaited | None:
        first, until = due.within
        away = next((a for n in due.after if first <= (a := last + n) <= until), None)
        if away is None or not (told := self._text(text, fields)):
            return None
        return Awaited(name, away, told)

    def since(self, fields: Fields) -> str | None:
        """What the time is called since the first of the moments."""
        first = next(iter(self.kind.moments.values()), "")
        known = self.kind.since and self._on(fields.get(first))
        return self._text(self.kind.since, fields) if known else None

    def place(self, called: str) -> str | None:
        """What people call such a place where a system knows who is there."""
        ours, english = self.kind.called(self.language), self.kind.words["en"]
        return ours.places.get(called) or english.places.get(called)

    def _first(self, sayings: tuple[Saying, ...], fields: Fields) -> str | None:
        for saying in sayings:
            if any(fields.get(field) != is_ for field, is_ in saying.when.items()):
                continue
            if saying.say is None:
                return None
            if text := self._text(saying.say, fields):
                return text
        return None

    def _text(self, key: str, fields: Fields) -> str | None:
        ours, english = self.kind.called(self.language), self.kind.words["en"]
        return self._filled(ours.texts.get(key) or english.texts.get(key, key), fields)

    def _filled(self, text: str, fields: Fields) -> str | None:
        """None when it takes something in that is not known."""
        told = {match[0]: self._told(match, fields) for match in FIELD.finditer(text)}
        if None in told.values():
            return None
        return FIELD.sub(lambda match: told[match[0]] or "", text)

    def _told(self, asked: re.Match[str], fields: Fields) -> str | None:
        field, format = asked[1], asked[2]
        value, language = fields.get(field), self.language
        words = self.kind.called(language).values.get(field)
        if words is not None:
            return words.get(str(value))
        if not format:
            return number(value, language) if isinstance(value, float | int) else value
        if format == "hours":
            hours = self._hours(value)
            # Of less than half an hour it would say in 0 hours.
            return None if hours is None else hours_ago(round(-hours) or 1, language)
        if not (on := self._on(value)):
            return None
        match format:
            case "date":
                return day(on, language)
            case "day":
                return short_day(on, language, self.today)
            case "days":
                return days(abs(self.today - on).days, language)
            case _:
                return days_ago((self.today - on).days, language)

    def _days(self, value: Value | None) -> int | None:
        on = self._on(value)
        return (on - self.today).days if on else None

    def _hours(self, value: Value | None) -> float | None:
        """How many hours from now a moment is, below zero when it has been."""
        try:
            at = datetime.fromisoformat(value) if isinstance(value, str) else None
        except ValueError:
            return None
        return (at - self.now) / HOUR if at and at.tzinfo else None

    def _on(self, value: Value | None) -> date | None:
        """The day a field has, or that was so many days ago."""
        if isinstance(value, float | int):
            return self.today - timedelta(days=round(value))
        try:
            return date.fromisoformat(value[:10]) if value else None
        except ValueError:
            return None
