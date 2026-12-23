"""Who is at which place, as Agrigate's farm service tells it.

The farm service (https://github.com/ESchouten/agrigate, docs/farm/API.md) reads
the farm's own systems, such as its milking robots, and gives what happened at
every place in one row: an animal identified, and where the place says so, its
visit started or ended, or the animal refused. It also knows the herd: every
animal's number, by which the places name it, with its work number and life
number, by which a reader of ear tags finds whose tag it read.
"""

from __future__ import annotations

import json
import logging
import time
from bisect import insort
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

import requests

from aidetector.configuration.services import AgrigateConfig

logger = logging.getLogger(__name__)
# Seconds the farm service holds a request until something happens, and that
# pass before asking again after a failure.
WAIT = 30
RETRY = 5.0
# What a place said is forgotten after this long.
KEPT = timedelta(hours=1)
# A visit's end may be told this much later than the pictures show it.
LATE = timedelta(seconds=2)
# No visit takes longer, so one whose end was never told is over by then.
VISIT_MAX = timedelta(minutes=20)
_ENDS = {"visitEnded", "refused"}
# Seconds the herd is taken as known before it is asked for again, and that
# pass before asking again after a failure.
HERD_KEPT = 600
HERD_RETRY = 60
# What the places said is kept in a file for diagnostics, and one before it,
# each of this many bytes at most.
JOURNAL_MAX = 5 * 1024 * 1024
# What an answer that is not understood raises while it is read.
_STRANGE = (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError)


@dataclass(frozen=True)
class _Said:
    at: datetime
    kind: str
    # The animal's number, or else its name; empty when the place named none.
    name: str


class _Unanswered(Exception):
    """Why the farm service gave no answer, in words that are safe to log."""


class _FarmService:
    """Asks the farm service, and says once when it stops answering and when
    it answers again."""

    def __init__(self, config: AgrigateConfig, path: str, unknown: str):
        self._url = config.url.rstrip("/") + path
        self._unknown = unknown
        self._failure: str | None = None
        self._session = requests.Session()
        if config.token:
            self._session.headers["Authorization"] = f"Bearer {config.token}"

    def ask(self, timeout: float, **params: int) -> Any:
        try:
            answer = self._session.get(self._url, params=params, timeout=timeout)
        except requests.RequestException as error:
            # The request's own message can hold the address and its token.
            raise _Unanswered(type(error).__name__) from error
        if answer.status_code == 401:
            raise _Unanswered("it refuses the token")
        if answer.status_code >= 400:
            raise _Unanswered(f"status {answer.status_code}")
        try:
            return answer.json()
        except ValueError as error:
            raise _Unanswered("its answer is not understood") from error

    def failed(self, error: _Unanswered) -> None:
        if str(error) != self._failure:
            logger.warning("Agrigate does not say %s (%s)", self._unknown, error)
            self._failure = str(error)

    def answered(self) -> None:
        if self._failure is not None:
            logger.info("Agrigate says %s again", self._unknown)
            self._failure = None


class Agrigate:
    """What every place said in the last hour, kept up to date on its own thread.

    Times are this computer's, as the pictures' are: the farm service runs on
    it or on the same network. What is heard is also written to
    `agrigate.jsonl` in `directory`, if that is given.
    """

    name = "agrigate"

    def __init__(self, config: AgrigateConfig, directory: Path | None = None):
        self._service = _FarmService(
            config, "/api/identity/events", "who is at which place"
        )
        # Per place, by its name and by its ID in lower case, oldest first.
        self._said: dict[str, list[_Said]] = {}
        self._lock = Lock()
        self._stop = Event()
        self._after = 0
        self._journal = logging.Logger("agrigate events")
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            self._journal.addHandler(
                RotatingFileHandler(
                    directory / "agrigate.jsonl",
                    maxBytes=JOURNAL_MAX,
                    backupCount=1,
                    encoding="utf-8",
                    delay=True,
                )
            )

    def heard(self, event: Mapping[str, Any]) -> None:
        """Take in what the farm service said happened at a place."""
        place, animal = event["place"], event.get("animal") or {}
        one = _Said(
            datetime.fromtimestamp(event["time"] / 1000),
            event["kind"],
            (animal.get("number") or animal.get("name") or "").strip(),
        )
        with self._lock:
            said = self._said.setdefault(place["id"].lower(), [])
            self._said[place["name"].lower()] = said
            insort(said, one, key=lambda one: one.at)
            while said[0].at < said[-1].at - KEPT:
                del said[0]
        # An animal's life number stays out of what a user sends for help.
        record = {
            **{key: event[key] for key in ("time", "kind", "place")},
            "received": round(time.time() * 1000),
            "animal": {key: animal.get(key) for key in ("number", "name")},
        }
        self._journal.info(json.dumps(record, separators=(",", ":")))

    def _ask(self) -> None:
        answer = self._service.ask(WAIT + 10, after=self._after, wait=WAIT)
        try:
            if answer["last"] < self._after:
                # A farm service that started again counts from one again.
                self._after = 0
                return
            events, self._after = answer["events"], answer["last"]
        except _STRANGE as error:
            raise _Unanswered("its answer is not understood") from error
        for event in events:
            try:
                self.heard(event)
            except _STRANGE:
                logger.warning("Agrigate said something that is not understood")

    def _follow(self) -> None:
        while not self._stop.is_set():
            try:
                self._ask()
                self._service.answered()
            except _Unanswered as error:
                self._service.failed(error)
                self._stop.wait(RETRY)

    @contextmanager
    def following(self) -> Generator[None]:
        """Follow the farm service until the block ends. A request that is
        waiting for something to happen is left to end by itself."""
        logger.info("Asking Agrigate who is at which place")
        Thread(target=self._follow, name="agrigate", daemon=True).start()
        try:
            yield
        finally:
            self._stop.set()
            for handler in self._journal.handlers:
                handler.close()

    def _of(self, place: str) -> list[_Said]:
        with self._lock:
            return list(self._said.get(place.lower(), ()))

    def named(self, place: str, after: datetime, until: datetime) -> str | None:
        """Who the place named last, later than `after` and no later than `until`."""
        named = [
            one.name for one in self._of(place) if one.name and after < one.at <= until
        ]
        return named[-1] if named else None

    def serving(self, place: str, at: datetime) -> bool:
        """Whether the place was busy with a visit, such as a milking, so that
        whoever left then was not the one it named."""
        visits = [
            one.kind
            for one in self._of(place)
            if (one.kind == "visitStarted" and at - VISIT_MAX < one.at <= at)
            or (one.kind in _ENDS and one.at <= at + LATE)
        ]
        return visits[-1:] == ["visitStarted"]

    def left(self, place: str, after: datetime) -> list[tuple[datetime, str, str]]:
        """When the place let an animal out, served or refused, later than
        `after`, which animal (empty when unnamed), and the event kind, oldest
        first."""
        return [
            (one.at, one.name, one.kind)
            for one in self._of(place)
            if one.kind in _ENDS and one.at > after
        ]

    def identified(self, place: str, after: datetime) -> datetime | None:
        """When the place first identified an animal later than `after`."""
        times = (
            one.at
            for one in self._of(place)
            if one.kind == "identified" and one.name and one.at > after
        )
        return next(times, None)


class Herd:
    """The animals the farm service knows, to say whose number was read.

    Asked for when a read needs it and again every `HERD_KEPT` seconds, on the
    thread that reads; while the farm service gives no answer, the herd it
    gave last stands, and before its first answer nobody is known.
    """

    def __init__(self, config: AgrigateConfig):
        self._service = _FarmService(config, "/api/cow/animals", "who is in the herd")
        self._lock = Lock()
        # Per animal: its number, its work number and its life number without
        # spaces and without the check digit it ends in.
        self._animals: list[tuple[str, str, str]] = []
        self._due = 0.0

    def _ask(self) -> None:
        answer = self._service.ask(10)
        try:
            self._animals = [
                (
                    number,
                    str(animal.get("workNumber") or "").strip(),
                    "".join(filter(str.isalnum, animal.get("lifeNumber") or ""))[:-1],
                )
                for animal in answer["animals"]
                if (number := str(animal.get("number") or "").strip())
            ]
        except _STRANGE as error:
            raise _Unanswered("its answer is not understood") from error
        logger.debug("Agrigate knows %d animals", len(self._animals))

    def named(self, read: str) -> str | None:
        """The number of the one animal that carries what was read: as its
        work number, or as the end, of four characters or more, of its life
        number before the check digit, which is what a Dutch ear tag shows
        large. Nobody when no animal carries it, or more than one."""
        with self._lock:
            if time.monotonic() >= self._due:
                try:
                    self._ask()
                    self._service.answered()
                    self._due = time.monotonic() + HERD_KEPT
                except _Unanswered as error:
                    self._service.failed(error)
                    self._due = time.monotonic() + HERD_RETRY
            animals = self._animals
        carrying = {
            number
            for number, work, life in animals
            if read == work or (len(read) >= 4 and life.endswith(read))
        }
        return carrying.pop() if len(carrying) == 1 else None
