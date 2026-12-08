"""Who is at which place, as Agrigate's farm service tells it.

The farm service (https://github.com/ESchouten/agrigate, docs/farm/API.md) reads
the farm's own systems, such as its milking robots, and gives what happened at
every place in one row: an animal identified, and where the place says so, its
visit started or ended, or the animal refused.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from threading import Event, Lock, Thread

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

    def __init__(self, config: AgrigateConfig):
        self._url = config.url.rstrip("/") + "/api/identity/events"
        self._headers = (
            {"Authorization": f"Bearer {config.token}"} if config.token else {}
        )
        # Per place, by its name and by its ID in lower case, oldest first.
        self._said: dict[str, list[_Said]] = {}
        # The name of each place it heard from, by its ID.
        self._names: dict[str, str] = {}
        self._lock = Lock()
        self._stop = Event()
        self._after = 0
        self._failure: str | None = None

    def _heard(self, events: list[dict]) -> None:
        with self._lock:
            for event in events:
                place, animal = event["place"], event.get("animal") or {}
                said = self._said.setdefault(place["id"].lower(), [])
                self._said[place["name"].lower()] = said
                self._names[place["id"]] = place["name"]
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
        `after`, which animal, and the event kind, oldest first."""
        with self._lock:
            return [
                (one.at, one.name, one.kind)
                for one in self._said.get(place.lower(), ())
                if one.kind in _ENDS and one.name and one.at > after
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

    def places(self) -> list[tuple[str, ...]]:
        """The places it heard from, each by its name and then its ID."""
        with self._lock:
            return [(name, place) for place, name in self._names.items()]
