"""Who is at which place, as Agrigate's farm service tells it.

The farm service (https://github.com/ESchouten/agrigate, docs/farm/API.md) reads
the farm's own systems, such as its milking robots, and gives what happened at
every place in one row: an animal identified, and where the place says so, its
visit started or ended, or the animal refused. It also knows the herd: every
animal's number and life number, which say whose number a reader read.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

import requests

from aidetector.configuration import AgrigateConfig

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
# Seconds the herd is known for before it is asked again, and after a failure.
HERD_KEPT = 600
HERD_RETRY = 60
EVENT_LOG_FILE = "agrigate.jsonl"
EVENT_LOG_ROTATED = "agrigate.jsonl.1"
EVENT_LOG_MAX_BYTES = 5 * 1024 * 1024


def _event_record(event: Mapping[str, Any], received_ms: int) -> dict[str, Any]:
    """Compact replay- and diagnostics-safe record of one Agrigate event."""
    place = event["place"]
    animal = event.get("animal") or {}
    record: dict[str, Any] = {}
    if "seq" in event:
        record["seq"] = event["seq"]
    record["time"] = event["time"]
    record["received"] = received_ms
    record["kind"] = event["kind"]
    place_out: dict[str, str] = {
        "id": str(place["id"]),
        "name": str(place["name"]),
    }
    if place_kind := place.get("kind"):
        place_out["kind"] = str(place_kind)
    record["place"] = place_out
    animal_out: dict[str, str] = {}
    if animal.get("number") is not None:
        animal_out["number"] = str(animal["number"]).strip()
    if animal.get("name") is not None:
        animal_out["name"] = str(animal["name"]).strip()
    record["animal"] = animal_out
    return record


@dataclass(frozen=True)
class _Said:
    at: datetime
    kind: str
    # The animal's number, or else its name; empty when the place named none.
    name: str


class _Unanswered(Exception):
    """Why the farm service gave no answer, in words that are safe to log."""


class Agrigate:
    """What every place said in the last hour, kept up to date on its own thread.

    Times are this computer's, as the pictures' are: the farm service runs on
    it or on the same network.
    """

    name = "agrigate"

    def __init__(
        self,
        config: AgrigateConfig,
        log_directory: Path | None = None,
        *,
        log_max_bytes: int = EVENT_LOG_MAX_BYTES,
    ):
        self._url = config.url.rstrip("/") + "/api/identity/events"
        self._headers = (
            {"Authorization": f"Bearer {config.token}"} if config.token else {}
        )
        # Per place, by its name and by its ID in lower case, oldest first.
        self._said: dict[str, list[_Said]] = {}
        self._lock = Lock()
        self._log_directory = log_directory
        self._log_max_bytes = log_max_bytes
        self._log_lock = Lock()
        self._warned_log_io = False
        self._seen_places: set[tuple[str, str]] = set()
        self._stop = Event()
        self._after = 0
        self._failure: str | None = None

    def _heard(self, events: list[dict]) -> None:
        if not events:
            return
        received_ms = round(time.time() * 1000)
        records: list[dict[str, Any]] = []
        new_places: list[tuple[str, str, str]] = []
        with self._lock:
            for event in events:
                place, animal = event["place"], event.get("animal") or {}
                place_id, place_name = place["id"], place["name"]
                said = self._said.setdefault(place_id.lower(), [])
                self._said[place_name.lower()] = said
                said.append(
                    _Said(
                        datetime.fromtimestamp(event["time"] / 1000),
                        event["kind"],
                        (animal.get("number") or animal.get("name") or "").strip(),
                    )
                )
                if len(said) > 1 and said[-1].at < said[-2].at:
                    said.sort(key=lambda one: one.at)
                oldest = said[-1].at - KEPT
                said[:] = [one for one in said if one.at >= oldest]
                key = (place_id.lower(), place_name.lower())
                if key not in self._seen_places:
                    self._seen_places.add(key)
                    new_places.append(
                        (place_name, place_id, str(place.get("kind") or ""))
                    )
                records.append(_event_record(event, received_ms))
        for place_name, place_id, place_kind in new_places:
            kind_note = f", kind={place_kind}" if place_kind else ""
            logger.info(
                "Agrigate reports place %s (id=%s%s)",
                place_name,
                place_id,
                kind_note,
            )
        for record in records:
            animal = record["animal"]
            who = animal.get("number") or animal.get("name") or "(unnamed)"
            delay = (record["received"] - record["time"]) / 1000
            logger.debug(
                "Agrigate %s at %s: %s (delay %+.1fs)",
                record["kind"],
                record["place"]["name"],
                who,
                delay,
            )
        if self._log_directory is not None and records:
            self._append_log(records)

    def _append_log(self, records: list[dict[str, Any]]) -> None:
        """Append events to `agrigate.jsonl`, rotating to `agrigate.jsonl.1`."""
        assert self._log_directory is not None
        lines: list[str] = []
        for record in records:
            try:
                lines.append(json.dumps(record, allow_nan=False, separators=(",", ":")))
            except (TypeError, ValueError) as error:
                logger.warning("Skipping non-serialisable Agrigate event: %s", error)
        if not lines:
            return
        path = self._log_directory / EVENT_LOG_FILE
        rotated = self._log_directory / EVENT_LOG_ROTATED
        with self._log_lock:
            try:
                self._log_directory.mkdir(parents=True, exist_ok=True)
                try:
                    size = path.stat().st_size
                except FileNotFoundError:
                    size = 0
                if self._log_max_bytes > 0 and size >= self._log_max_bytes:
                    os.replace(path, rotated)
                    size = 0
                handle = path.open("a", encoding="utf-8")
                try:
                    for line in lines:
                        if self._log_max_bytes > 0 and size >= self._log_max_bytes:
                            handle.flush()
                            handle.close()
                            os.replace(path, rotated)
                            handle = path.open("a", encoding="utf-8")
                            size = 0
                        payload = f"{line}\n"
                        handle.write(payload)
                        size += len(payload.encode("utf-8"))
                    handle.flush()
                finally:
                    handle.close()
                self._warned_log_io = False
            except OSError as error:
                if not self._warned_log_io:
                    self._warned_log_io = True
                    logger.warning("Cannot write Agrigate log %s: %s", path, error)

    def _ask(self, session: requests.Session) -> None:
        try:
            response = session.get(
                self._url,
                params={"after": self._after, "wait": WAIT},
                headers=self._headers,
                timeout=WAIT + 10,
            )
        except requests.RequestException as error:
            # The request's own message can hold the address and its token.
            raise _Unanswered(type(error).__name__) from error
        if response.status_code >= 400:
            raise _Unanswered(
                "it refuses the token"
                if response.status_code == 401
                else f"status {response.status_code}"
            )
        try:
            answer = response.json()
            # A farm service that started again counts from one again.
            if answer["last"] < self._after:
                self._after = 0
                return
            self._heard(answer["events"])
            self._after = answer["last"]
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise _Unanswered("its answer is not understood") from error

    def _follow(self) -> None:
        try:
            with requests.Session() as session:
                while not self._stop.is_set():
                    try:
                        self._ask(session)
                    except _Unanswered as error:
                        if str(error) != self._failure:
                            logger.warning(
                                "Agrigate does not say who is where (%s); trying again "
                                "every %.0fs",
                                error,
                                RETRY,
                            )
                            self._failure = str(error)
                        self._stop.wait(RETRY)
                    else:
                        if self._failure is not None:
                            logger.info("Agrigate answers again")
                        self._failure = None
        except Exception:
            logger.exception("Following Agrigate failed")
            raise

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

    def named(self, place: str, after: datetime, until: datetime) -> str | None:
        """Who the place named last, later than `after` and no later than `until`."""
        with self._lock:
            said = [
                one
                for one in self._said.get(place.lower(), ())
                if one.name and after < one.at <= until
            ]
        return max(said, key=lambda one: one.at).name if said else None

    def serving(self, place: str, at: datetime) -> bool:
        """Whether the place was busy with a visit, such as a milking, so that
        whoever left then was not the one it named."""
        with self._lock:
            visits = [
                one
                for one in self._said.get(place.lower(), ())
                if (one.kind == "visitStarted" and at - VISIT_MAX < one.at <= at)
                or (one.kind in _ENDS and one.at <= at + LATE)
            ]
        return bool(visits) and max(visits, key=lambda one: one.at).kind not in _ENDS

    def left(self, place: str, after: datetime) -> list[tuple[datetime, str, str]]:
        """When the place let an animal out, served or refused, later than
        `after`, which animal (empty when unnamed), and the event kind, oldest
        first."""
        with self._lock:
            return [
                (one.at, one.name, one.kind)
                for one in self._said.get(place.lower(), ())
                if one.kind in _ENDS and one.at > after
            ]

    def identified(self, place: str, after: datetime) -> datetime | None:
        """When the place first identified an animal later than `after`."""
        with self._lock:
            return next(
                (
                    one.at
                    for one in self._said.get(place.lower(), ())
                    if one.kind == "identified" and one.name and one.at > after
                ),
                None,
            )


def _life_digits(life_number: str) -> str:
    """A life number's characters without its spaces and its check digit."""
    return "".join(character for character in life_number if character.isalnum())[:-1]


class Herd:
    """The animals Agrigate's farm service knows, asked for when a read needs
    them and again every `HERD_KEPT` seconds; until it answers, nobody."""

    def __init__(self, config: AgrigateConfig):
        self._url = config.url.rstrip("/") + "/api/cow/animals"
        self._headers = (
            {"Authorization": f"Bearer {config.token}"} if config.token else {}
        )
        self._lock = Lock()
        # Each animal's number, work number and life number without check digit.
        self._animals: list[tuple[str, str, str]] = []
        self._due = 0.0
        self._failure: str | None = None
        self._tags: dict[str, str] = {}
        self._tags_of: list[tuple[str, str, str]] | None = None

    def _ask(self) -> list[tuple[str, str, str]]:
        try:
            response = requests.get(self._url, headers=self._headers, timeout=10)
        except requests.RequestException as error:
            # The request's own message can hold the address and its token.
            raise _Unanswered(type(error).__name__) from error
        if response.status_code >= 400:
            raise _Unanswered(
                "it refuses the token"
                if response.status_code == 401
                else f"status {response.status_code}"
            )
        try:
            return [
                (
                    str(animal["number"]).strip(),
                    str(animal.get("workNumber") or "").strip(),
                    _life_digits(str(animal.get("lifeNumber") or "")),
                )
                for animal in response.json()["animals"]
                if str(animal.get("number") or "").strip()
            ]
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise _Unanswered("its answer is not understood") from error

    def _known(self) -> list[tuple[str, str, str]]:
        with self._lock:
            if time.monotonic() < self._due:
                return self._animals
            try:
                self._animals = self._ask()
            except _Unanswered as error:
                if str(error) != self._failure:
                    logger.warning(
                        "Agrigate does not say who is in the herd (%s); reads of "
                        "the herd's numbers wait for it",
                        error,
                    )
                    self._failure = str(error)
                self._due = time.monotonic() + HERD_RETRY
            else:
                if self._failure is not None or not self._due:
                    logger.info("Agrigate knows %d animals", len(self._animals))
                self._failure = None
                self._due = time.monotonic() + HERD_KEPT
            return self._animals

    def tags(self) -> dict[str, str]:
        """The number each animal's tag carries, her work number or else the
        four characters before her life number's check digit, with her number;
        only those one animal carries. The same mapping until the herd is
        asked again."""
        known = self._known()
        if known is not self._tags_of:
            carried: dict[str, set[str]] = {}
            for number, work, life in known:
                tag = work or life[-4:]
                if tag:
                    carried.setdefault(tag, set()).add(number)
            self._tags = {
                tag: numbers.pop()
                for tag, numbers in carried.items()
                if len(numbers) == 1
            }
            self._tags_of = known
        return self._tags

    def name_of(self, read: str) -> str | None:
        """The number of the one animal whose work number this is, or whose
        life number ends in it before its check digit; nobody when it is no
        animal's or more than one's."""
        if not read:
            return None
        named = {
            number
            for number, work, life in self._known()
            if read == work or (len(read) >= 4 and life.endswith(read))
        }
        return named.pop() if len(named) == 1 else None
