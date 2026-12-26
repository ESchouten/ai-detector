"""When each camera was watched, for thirty days.

A day is a file with one line for every change, and begins with the states the
day before ended in, so that it can be read alone. `alive` holds when the
server last ran: between that and its next start nothing was watched.
"""

from __future__ import annotations

import contextlib
import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import AwareDatetime, BaseModel, ValidationError

from aidetector.server.settings.version_1_0 import camera_then

logger = logging.getLogger(__name__)

DAYS_KEPT = 30
WatchState = Literal["watched", "connecting", "offline", "paused", "stopped"]
"""`paused` by a person; `stopped` when the server or the detector did not run."""


class Stretch(BaseModel):
    since: AwareDatetime
    until: AwareDatetime
    state: WatchState


class _Change(NamedTuple):
    at: datetime
    state: WatchState


class _Line(BaseModel):
    at: AwareDatetime
    camera: str
    state: WatchState


def stretches(
    changes: Iterable[_Change], since: datetime, until: datetime
) -> list[Stretch]:
    """What lies between two moments: each state lasts until the next change."""
    found: list[Stretch] = []
    changes = list(changes)
    ends = [change.at for change in changes[1:]] + [until]
    for change, end in zip(changes, ends, strict=True):
        start, end = max(change.at, since), min(end, until)
        if start >= end:
            continue
        if found and found[-1].state == change.state and found[-1].until == start:
            found[-1].until = end
        else:
            found.append(Stretch(since=start, until=end, state=change.state))
    return found


class WatchHistory:
    def __init__(self, directory: Path):
        self.directory = directory
        self._alive_file = directory / "alive"
        self._states: dict[str, WatchState] = {}
        self._day: date | None = None

    # ---- writing -------------------------------------------------------------------------

    def start(self) -> datetime | None:
        """Ends what still went on when the server last ran, and says when that was."""
        ended = self._alive()
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            if ended:
                self._day = ended.astimezone().date()
                for line in self._lines(self._day):
                    self._states[line.camera] = line.state
                self._write(dict.fromkeys(self._states, "stopped"), ended)
        except OSError as error:
            logger.warning("Could not note until when was watched: %s", error)
        self._states.clear()
        return ended

    def sample(
        self, cameras: Mapping[str, WatchState], now: datetime | None = None
    ) -> None:
        """How the cameras are now; one that is no longer there has stopped."""
        now = (now or datetime.now()).astimezone()
        if now.date() != self._day:
            self._begin_day(now)
        gone = self._states.keys() - cameras.keys()
        self._write({**cameras, **dict.fromkeys(gone, "stopped")}, now)
        for camera in gone:
            del self._states[camera]
        self._alive_file.write_text(now.isoformat(), "utf-8")

    def _begin_day(self, now: datetime) -> None:
        self._day = now.date()
        went_on, self._states = self._states, {}
        self._write(went_on, datetime.combine(self._day, time(), now.tzinfo))
        oldest = (self._day - timedelta(days=DAYS_KEPT)).isoformat()
        for file in self.directory.glob("*.jsonl"):
            if file.stem < oldest:
                file.unlink(missing_ok=True)

    def _write(self, states: Mapping[str, WatchState], at: datetime) -> None:
        changed = [
            _Line(at=at, camera=camera, state=state).model_dump_json() + "\n"
            for camera, state in states.items()
            if self._states.get(camera) != state
        ]
        if changed and self._day:
            with self._file(self._day).open("a", encoding="utf-8") as file:
                file.writelines(changed)
        self._states.update(states)

    # ---- reading -------------------------------------------------------------------------

    def read(self, since: datetime, until: datetime) -> dict[str, list[Stretch]]:
        changes: defaultdict[str, list[_Change]] = defaultdict(list)
        day = since.astimezone().date()
        while day <= until.astimezone().date():
            for line in self._lines(day):
                changes[line.camera].append(_Change(line.at, line.state))
            day += timedelta(days=1)
        # What went on when the server last ran is only known until then.
        until = min(until, self._alive() or since)
        return {
            camera: found
            for camera, its in changes.items()
            if (found := stretches(its, since, until))
        }

    def _file(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}.jsonl"

    def _lines(self, day: date) -> list[_Line]:
        lines = []
        with contextlib.suppress(FileNotFoundError):
            for text in self._file(day).read_text("utf-8", "replace").splitlines():
                # A power cut can leave half a line.
                with contextlib.suppress(ValidationError):
                    line = _Line.model_validate_json(text)
                    line.camera = camera_then(line.camera)
                    lines.append(line)
        return lines

    def _alive(self) -> datetime | None:
        with contextlib.suppress(FileNotFoundError):
            try:
                saved = self._alive_file.read_text("utf-8", "replace").strip()
                return datetime.fromisoformat(saved).astimezone()
            except ValueError:
                # A power cut can leave the file empty, at that very moment.
                written = self._alive_file.stat().st_mtime
                return datetime.fromtimestamp(written).astimezone()
        return None
