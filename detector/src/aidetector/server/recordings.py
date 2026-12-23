"""The recordings the detector made: detections/<category>/<stage>/<time>/.

The detector writes each folder once, metadata.json last. A person's review is
the only thing written back, as `review` in that metadata.json beside the
validator's own verdict, so the archive keeps the stage folder it was made in
and a review only changes the stage it is shown in.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from aidetector.adapters.files import replace_file
from aidetector.contract.recordings import (
    EventMetadata,
    IndividualMetadata,
    ManualReview,
)
from aidetector.server.problems import Problem, gone

logger = logging.getLogger(__name__)

type Stage = Literal["approved", "unvalidated", "rejected"]
STAGES: tuple[Stage, ...] = ("approved", "unvalidated", "rejected")
SUMMARY_FOR = 30.0

MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
}

type NameOf = Callable[[IndividualMetadata], str | None]
"""What an individual of a recording is called now: the names folder can have
changed it since the recording was made."""


def is_segment(value: str) -> bool:
    return (
        bool(value)
        and value not in {".", ".."}
        and not any(c in value for c in "/\\\0")
    )


class Address(BaseModel):
    """Where a recording is kept."""

    category: str
    folder: Stage
    """The stage folder the detector put it in."""
    timestamp: str

    def key(self) -> tuple[str, str, str]:
        return (self.category, self.folder, self.timestamp)


class Recording(EventMetadata):
    """A recording as the app shows it: its metadata, where it is and the
    stage a person's review gives it."""

    category: str
    folder: Stage
    stage: Stage
    review: ManualReview | None = None


class Filter(BaseModel):
    category: str | None = None
    stage: Stage | None = None
    individual: str | None = None
    kind: str | None = None
    since: date | None = None
    until: date | None = None
    """Calendar days as the recordings are named, on this computer's clock."""


class Page(BaseModel):
    items: list[Recording]
    next: int
    more: bool
    unreadable: int
    """How many recordings could not be read."""


def reviewed_stage(folder: Stage, review: ManualReview | None) -> Stage:
    if review is None:
        return folder
    return "approved" if review.validated else "rejected"


@dataclass
class _Summary:
    checked: float
    event: str | None
    review: ManualReview | None
    individuals: list[IndividualMetadata]


@dataclass
class Location:
    address: Address
    event: str | None
    stage: Stage
    review: ManualReview | None


class Archive:
    def __init__(self, directory: Path, clock: Callable[[], float] = time.time):
        self.directory = directory
        self.clock = clock
        self._lock = threading.Lock()
        self._folders: dict[Path, tuple[float, list[str]]] = {}
        self._summaries: dict[tuple[str, str, str], _Summary] = {}
        self.unreadable: set[tuple[str, str, str]] = set()

    def path(self, *segments: str) -> Path:
        """A file of the archive, never one outside it, also through a link."""
        if not all(is_segment(segment) for segment in segments):
            raise gone("recording")
        root = self.directory.resolve()
        found = root.joinpath(*segments).resolve()
        if found != root and root not in found.parents:
            raise gone("recording")
        return found

    def categories(self) -> list[str]:
        return self._listed(self.directory)

    def _listed(self, directory: Path) -> list[str]:
        try:
            modified = directory.stat().st_mtime
            cached = self._folders.get(directory)
            if cached and cached[0] == modified:
                return cached[1]
            names = sorted(
                entry.name for entry in directory.iterdir() if entry.is_dir()
            )
        except FileNotFoundError:
            self._folders.pop(directory, None)
            return []
        # Another recording may still come within the same tick of the folder's clock.
        if self.clock() - modified > 2:
            self._folders[directory] = (modified, names)
        return names

    def forget(self) -> None:
        self._folders.clear()
        self._summaries.clear()
        self.unreadable.clear()

    def addresses(self, filter: Filter | None = None) -> list[Address]:
        """Every finished recording, newest first, also those that cannot be read."""
        filter = filter or Filter()
        if filter.category is not None and not is_segment(filter.category):
            raise Problem("invalid_category")
        found: list[Address] = []
        for category in [filter.category] if filter.category else self.categories():
            for folder in STAGES:
                for timestamp in self._listed(self.directory / category / folder):
                    # The calendar days shown in Recordings, without a change of time zone.
                    day = timestamp[:10]
                    if (filter.since and day < filter.since.isoformat()) or (
                        filter.until and day > filter.until.isoformat()
                    ):
                        continue
                    found.append(
                        Address(category=category, folder=folder, timestamp=timestamp)
                    )
        # The detector's fixed-width ISO folder names sort by time.
        found.sort(key=lambda a: (a.category, a.folder))
        found.sort(key=lambda a: a.timestamp, reverse=True)
        return found

    def locations(
        self, filter: Filter | None = None, name_of: NameOf | None = None
    ) -> list[Location]:
        filter = filter or Filter()
        located: list[Location] = []
        for address in self.addresses(filter):
            summary = self._summary(address)
            stage = reviewed_stage(address.folder, summary.review)
            if filter.stage and filter.stage != stage:
                continue
            if filter.individual and not any(
                (not filter.kind or individual.kind == filter.kind)
                and (name_of(individual) if name_of else individual.name)
                == filter.individual
                for individual in summary.individuals
            ):
                continue
            located.append(Location(address, summary.event, stage, summary.review))
        return located

    def page(
        self, filter: Filter, offset: int, limit: int, name_of: NameOf | None = None
    ) -> Page:
        located = self.locations(filter, name_of)
        items: list[Recording] = []
        next = offset
        while len(items) < limit and next < len(located):
            recording = self.readable(located[next].address)
            next += 1
            if recording:
                items.append(recording)
        return Page(
            items=items,
            next=next,
            more=next < len(located),
            unreadable=len(self.unreadable),
        )

    def between(self, since: datetime, until: datetime) -> list[Recording]:
        """The recordings that began between two moments, newest first."""
        located = self.locations(
            Filter(since=since.astimezone().date(), until=until.astimezone().date())
        )
        found = []
        for location in located:
            recording = self.readable(location.address)
            if recording and since <= _moment(recording.start) <= until:
                found.append(recording)
        return found

    def readable(self, address: Address) -> Recording | None:
        """The recording, unless it is damaged or gone."""
        try:
            return self.read(address)
        except (OSError, ValueError, ValidationError) as error:
            if address.key() not in self.unreadable:
                logger.warning(
                    "Could not read recording %s; the others stay available: %s",
                    "/".join(address.key()),
                    error,
                )
            self.unreadable.add(address.key())
            return None

    def read(self, address: Address) -> Recording:
        metadata = self._metadata(address)
        review = _review(metadata)
        recording = Recording.model_validate(
            {
                **{key: value for key, value in metadata.items() if key != "review"},
                "category": address.category,
                "folder": address.folder,
                "stage": reviewed_stage(address.folder, review),
            }
        )
        recording.review = review
        self.unreadable.discard(address.key())
        return recording

    def _metadata(self, address: Address) -> dict[str, Any]:
        file = self.path(*address.key(), "metadata.json")
        metadata = json.loads(file.read_text("utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json is not an object")
        return metadata

    def _summary(self, address: Address) -> _Summary:
        cached = self._summaries.get(address.key())
        if cached and self.clock() - cached.checked < SUMMARY_FOR:
            return cached
        summary = _Summary(self.clock(), None, None, [])
        try:
            metadata = self._metadata(address)
        except (OSError, ValueError):
            metadata = None
        if metadata is not None:
            try:
                summary.review = _review(metadata)
            except ValidationError:
                # Shown in its folder's stage; reading it tells of the damage.
                pass
            try:
                event = EventMetadata.model_validate(metadata)
                summary.event = event.event_id
                summary.individuals = event.individuals or []
            except ValidationError:
                pass
        self._summaries[address.key()] = summary
        return summary

    def review_of(self, address: Address) -> ManualReview | None:
        self._summaries.pop(address.key(), None)
        return self._summary(address).review

    def review(
        self,
        address: Address,
        validated: bool | None,
        source: Literal["web", "telegram"],
    ) -> Recording:
        """Every copy of the event, in each of its categories, gets the same review."""
        with self._lock:
            current = self.read(address)
            addresses = self._event(current.event_id) if current.event_id else [address]
            self._write_reviews(addresses or [address], validated, source)
            return self.read(address)

    def review_event(
        self, event: str, validated: bool, source: Literal["web", "telegram"]
    ) -> bool:
        with self._lock:
            addresses = self._event(event)
            self._write_reviews(addresses, validated, source)
            return bool(addresses)

    def _event(self, event: str) -> list[Address]:
        return [
            location.address for location in self.locations() if location.event == event
        ]

    def _write_reviews(
        self,
        addresses: list[Address],
        validated: bool | None,
        source: Literal["web", "telegram"],
    ) -> None:
        review = (
            None
            if validated is None
            else ManualReview(
                validated=validated, source=source, reviewed_at=datetime.now(UTC)
            )
        )
        for address in addresses:
            metadata = self._metadata(address)
            _review(metadata)  # A review that is not understood is never replaced.
            if review:
                metadata["review"] = review.model_dump(mode="json")
            else:
                metadata.pop("review", None)
            # The detector's file keeps its permissions.
            replace_file(
                self.path(*address.key(), "metadata.json"),
                json.dumps(metadata, ensure_ascii=False).encode(),
            )
            self._summaries.pop(address.key(), None)

    def remove(self, address: Address) -> None:
        """One recording with its pictures and clip; a copy in another category stays."""
        with self._lock:
            try:
                shutil.rmtree(self.path(*address.key()))
            except FileNotFoundError as error:
                raise gone("recording") from error
            finally:
                self.forget()

    def before(self, day: date) -> tuple[list[Address], str]:
        """The recordings from before a day, and a revision that stands for
        exactly these, so that what a person confirmed is what goes."""
        found = [
            address
            for address in self.addresses()
            if address.timestamp[:10] < day.isoformat()
        ]
        revision = hashlib.sha256(
            json.dumps([a.key() for a in found]).encode()
        ).hexdigest()
        return found, revision

    def remove_before(self, day: date, revision: str) -> int:
        with self._lock:
            found, current = self.before(day)
            if current != revision:
                raise Problem("recordings_changed", status=409)
            removed = 0
            try:
                for address in found:
                    shutil.rmtree(self.path(*address.key()), ignore_errors=True)
                    removed += 1
            finally:
                self.forget()
            return removed

    def files(self, address: Address, photos_only: bool) -> Iterator[Path]:
        folder = self.path(*address.key())
        for entry in sorted(folder.iterdir()):
            if not entry.is_file():
                continue
            if photos_only:
                wanted = entry.name in {"clean.jpg", "metadata.json"}
            else:
                wanted = (
                    entry.name == "metadata.json" or entry.suffix.lower() in MEDIA_TYPES
                )
            if wanted:
                yield self.path(*address.key(), entry.name)


def _moment(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo else moment.astimezone()


def _review(metadata: dict[str, Any]) -> ManualReview | None:
    saved = metadata.get("review")
    return None if saved is None else ManualReview.model_validate(saved)


def categories_of_presets(settings: dict[str, Any]) -> dict[str, str]:
    """The preset each recording category comes from, to colour it by; a
    category that more presets write to is its own."""
    found: dict[str, set[str]] = {}
    for detector in settings.get("detectors", {}).values():
        preset = (detector.get("preset") or {}).get("id")
        for disk in detector.get("exporters", {}).get("disk", []):
            directory = disk.get("directory")
            if directory:
                found.setdefault(directory, set()).add(preset or directory)
    return {
        directory: next(iter(presets)) if len(presets) == 1 else directory
        for directory, presets in found.items()
    }
