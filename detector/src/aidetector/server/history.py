"""When each camera was really watched, for thirty days.

Every change of a camera's state is one line in the file of its day, and each
day's file starts with the states the day began in, so a day reads by itself.
`alive` holds the last moment the server ran: from then until its next start
nothing was watched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from aidetector.server.settings.version_1_0 import noted_camera
from aidetector.server.status import CameraState

DAYS_KEPT = 30
type WatchState = Literal["watched", "connecting", "offline", "paused", "stopped"]


def watch_state(state: CameraState) -> WatchState:
    if state == "monitoring":
        return "watched"
    if state == "paused":
        return "paused"
    return "offline" if state in ("offline", "failed") else "connecting"


class Stretch(BaseModel):
    since: datetime
    until: datetime
    state: WatchState


@dataclass(frozen=True)
class _Change:
    at: datetime
    camera: str
    state: WatchState


def stretches(
    changes: list[_Change], since: datetime, until: datetime, alive: datetime
) -> dict[str, list[Stretch]]:
    """Each state lasts until the camera's next change, the last one until
    the last moment the server is known to have run."""
    found: dict[str, list[Stretch]] = {}
    end = min(until, alive)
    open: dict[str, _Change] = {}

    def close(change: _Change, at: datetime) -> None:
        start, stop = max(change.at, since), min(at, end)
        if stop <= start:
            return
        camera = found.setdefault(change.camera, [])
        if camera and camera[-1].state == change.state and camera[-1].until == start:
            camera[-1].until = stop
        else:
            camera.append(Stretch(since=start, until=stop, state=change.state))

    for change in changes:
        if change.camera in open:
            close(open[change.camera], change.at)
        open[change.camera] = change
    for change in open.values():
        close(change, end)
    return found


class WatchHistory:
    def __init__(self, directory: Path):
        self.directory = directory
        self._states: dict[str, WatchState] = {}
        self._today: date | None = None

    def _file(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}.jsonl"

    def _changes(self, day: date) -> list[_Change]:
        try:
            lines = self._file(day).read_text("utf-8").splitlines()
        except FileNotFoundError:
            return []
        changes = []
        for line in lines:
            # A power cut can cut the last line short; the rest of the day still reads.
            try:
                saved = json.loads(line)
                at = datetime.fromisoformat(saved["at"].replace("Z", "+00:00"))
                changes.append(
                    _Change(at, noted_camera(saved["camera"]), saved["state"])
                )
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
        return changes

    def _alive(self) -> datetime | None:
        try:
            return datetime.fromisoformat(
                (self.directory / "alive")
                .read_text("utf-8")
                .strip()
                .replace("Z", "+00:00")
            )
        except (FileNotFoundError, ValueError):
            return None

    def start(self) -> datetime | None:
        """Closes what was open when the server last stopped, however it
        stopped, and tells when that was."""
        self.directory.mkdir(parents=True, exist_ok=True)
        stopped = self._alive()
        if stopped is None:
            return None
        self._today = stopped.astimezone().date()
        for change in self._changes(self._today):
            self._states[change.camera] = change.state
        self._write({camera: "stopped" for camera in self._states}, stopped)
        return stopped

    def sample(
        self, cameras: dict[str, WatchState], now: datetime | None = None
    ) -> None:
        """The state of every camera now; one no longer listed has stopped."""
        now = now or datetime.now().astimezone()
        day = now.astimezone().date()
        if day != self._today:
            carried = dict(self._states)
            self._states.clear()
            self._today = day
            self._write(carried, datetime.combine(day, time(), now.astimezone().tzinfo))
            self._prune(day)
        gone: dict[str, WatchState] = {
            camera: "stopped" for camera in self._states if camera not in cameras
        }
        self._write({**cameras, **gone}, now)
        for camera in gone:
            del self._states[camera]
        (self.directory / "alive").write_text(now.isoformat(), "utf-8")

    def _write(self, states: dict[str, WatchState], at: datetime) -> None:
        changed = {c: s for c, s in states.items() if self._states.get(c) != s}
        if not changed or self._today is None:
            return
        with self._file(self._today).open("a", encoding="utf-8") as file:
            for camera, state in changed.items():
                file.write(
                    json.dumps({"at": at.isoformat(), "camera": camera, "state": state})
                    + "\n"
                )
        self._states.update(changed)

    def _prune(self, today: date) -> None:
        oldest = (today - timedelta(days=DAYS_KEPT)).isoformat()
        for file in self.directory.glob("*.jsonl"):
            if file.name[:10] < oldest:
                file.unlink(missing_ok=True)

    def read(self, since: datetime, until: datetime) -> dict[str, list[Stretch]]:
        changes: list[_Change] = []
        day, last = since.astimezone().date(), until.astimezone().date()
        while day <= last:
            changes.extend(self._changes(day))
            day += timedelta(days=1)
        return stretches(changes, since, until, self._alive() or since)
