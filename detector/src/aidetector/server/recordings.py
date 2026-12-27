"""The recordings: detections/<category>/<stage>/<time>/.

The detector makes each folder once, with metadata.json as the last file. The
only things written afterwards are what a person makes of it and does about it,
in that same file and beside the verdict of the AI. A review never moves a
recording: its folder stays as the detector named it, and the stage people see
follows the review.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import shutil
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from itertools import groupby
from pathlib import Path
from sys import intern
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel

from aidetector.adapters.files import replace_file
from aidetector.contract.recordings import (
    EventMetadata,
    Handling,
    IndividualMetadata,
    ManualReview,
)
from aidetector.server.problems import Problem, gone
from aidetector.server.settings.model import Settings

logger = logging.getLogger(__name__)

Stage = Literal["approved", "unvalidated", "rejected"]
STAGES: tuple[Stage, ...] = ("approved", "unvalidated", "rejected")
Reviewer = Literal["web", "telegram"]
METADATA = "metadata.json"
MEDIA = {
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


class Someone(NamedTuple):
    """An individual in a recording."""

    kind: str
    sighting: str
    name: str | None
    resembles: tuple[str, ...]
    """The names of those it looks like most."""

    @classmethod
    def of(cls, individual: IndividualMetadata) -> Someone:
        return cls(
            intern(individual.kind),
            individual.sighting,
            individual.name and intern(individual.name),
            tuple(intern(candidate.name) for candidate in individual.candidates),
        )


type NameOf = Callable[[Someone], str | None]
"""What an individual in a recording is called now, which may have changed."""


def as_recorded(individual: Someone) -> str | None:
    return individual.name


class Address(NamedTuple):
    """Where a recording is kept."""

    category: str
    folder: Stage
    """The stage the detector gave it."""
    timestamp: str

    def __str__(self) -> str:
        return "/".join(self)


class Recording(EventMetadata):
    id: str
    """Its address, as category/folder/timestamp."""
    category: str
    stage: Stage
    """What a person made of it, or else the detector."""
    review: ManualReview | None = None
    handling: Handling | None = None
    media: list[str]
    """Its pictures and clips, by the names of their files."""


class Filter(BaseModel):
    category: str | None = None
    stage: Stage | None = None
    camera: str | None = None
    kind: str | None = None
    individual: str | None = None
    """A name, of the `kind`."""
    since: date | None = None
    until: date | None = None
    """Days as this computer counted them when it recorded."""


class Page(BaseModel):
    items: list[Recording]
    total: int
    """How many there are, on all pages together."""
    next: str | None
    """What to ask the next page with; None when this is the last."""
    unreadable: int
    """How many recordings are damaged."""


def stage_of(folder: Stage, review: ManualReview | None) -> Stage:
    if review is None:
        return folder
    return "approved" if review.validated else "rejected"


@dataclass(frozen=True, slots=True)
class Located:
    address: Address
    stage: Stage


@dataclass(frozen=True, slots=True)
class Event(Located):
    """A recording as it stays in memory: only what it is found by and what
    tells whether it asks for a person, since there can be tens of thousands."""

    id: str | None
    """The same in every category that it is recorded in."""
    detector: str | None
    kind: str | None
    camera: str | None
    classes: tuple[str, ...]
    """What the detector's model saw in it."""
    start: datetime
    end: datetime
    individuals: tuple[Someone, ...]
    reviewed: bool
    handling: Handling | None

    @classmethod
    def of(cls, address: Address, event: EventMetadata) -> Event:
        return cls(
            address,
            stage_of(address.folder, event.review),
            id=event.event_id,
            detector=event.detector and intern(event.detector),
            kind=event.kind and intern(event.kind),
            camera=event.camera and intern(event.camera),
            classes=tuple(map(intern, event.confidences)),
            start=moment(event.start),
            end=moment(event.end),
            individuals=tuple(map(Someone.of, event.individuals or [])),
            reviewed=event.review is not None,
            handling=event.handling,
        )


class Archive:
    def __init__(self, directory: Path):
        self.directory = directory
        self._one_at_a_time = threading.Lock()
        """For what changes recordings."""
        self._known: dict[Address, Event] = {}
        """Each recording read so far, which the detector never changes."""
        self._damaged: set[Address] = set()
        self._reviews = 0
        """How many were made since the server started."""

    def revision(self) -> str:
        """Another text once a recording is added, removed or reviewed."""
        changed = 0
        for category in self.categories():
            for stage in STAGES:
                with contextlib.suppress(FileNotFoundError):
                    folder = self.directory / category / stage
                    changed = max(changed, folder.stat().st_mtime_ns)
        return f"{changed}-{self._reviews}"

    # ---- where they are ------------------------------------------------------------------

    def path(self, *parts: str) -> Path:
        """A file of the archive: never one outside it, not even by a link."""
        found = self.directory.joinpath(*parts).resolve()
        safe = all(part and part != ".." and not {*"/\\\0"} & {*part} for part in parts)
        if not safe or not found.is_relative_to(self.directory.resolve()):
            raise gone("recording_gone")
        return found

    def address(self, id: str) -> Address:
        category, _, rest = id.partition("/")
        folder, _, timestamp = rest.partition("/")
        stage = next((stage for stage in STAGES if stage == folder), None)
        if not stage:
            raise gone("recording_gone")
        address = Address(category, stage, timestamp)
        self.path(*address)
        return address

    def categories(self) -> list[str]:
        return sorted(_folders(self.directory))

    def _addresses(self, category: str | None, since: str, until: str):
        categories = self.categories() if category is None else [category]
        for name in categories:
            for stage in STAGES:
                for timestamp in _folders(self.path(name, stage)):
                    if since <= timestamp[:10] <= until:
                        yield Address(name, stage, timestamp)

    def find(
        self, filter: Filter | None = None, name_of: NameOf = as_recorded
    ) -> list[Located]:
        """The recordings a filter lets through, newest first."""
        found = self._listed(filter or Filter(), name_of)
        return [self._know(a) or Located(a, a.folder) for a in found]

    def _listed(self, filter: Filter, name_of: NameOf = as_recorded) -> list[Address]:
        """Those same recordings by their folders. None is read unless the
        filter asks for something that is not in their names: there can be tens
        of thousands, on a slow disk."""
        since = filter.since.isoformat() if filter.since else ""
        until = filter.until.isoformat() if filter.until else "9999"
        found = sorted(
            self._addresses(filter.category, since, until), key=lambda a: a[:2]
        )
        # The detector names every folder by the time, in as many characters.
        found.sort(key=lambda address: address.timestamp, reverse=True)
        if not (filter.stage or filter.camera or filter.individual):
            return found
        return [each for each in found if self._fits(each, filter, name_of)]

    def _fits(self, address: Address, filter: Filter, name_of: NameOf) -> bool:
        event = self._know(address)
        if filter.stage not in {None, event.stage if event else address.folder}:
            return False
        if filter.camera and not (event and filter.camera == event.camera):
            return False
        return not filter.individual or any(
            filter.kind in {None, one.kind} and name_of(one) == filter.individual
            for one in (event.individuals if event else ())
        )

    # ---- reading -------------------------------------------------------------------------

    def _metadata(self, address: Address) -> dict[str, Any]:
        text = self.path(*address, METADATA).read_text("utf-8")
        metadata = json.loads(text)
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json holds no object")
        return metadata

    def _know(self, address: Address) -> Event | None:
        if known := self._known.get(address):
            return known
        try:
            metadata = EventMetadata.model_validate(self._metadata(address))
        except (OSError, ValueError):
            # It is damaged or being written, and read again next time.
            return None
        event = self._known[address] = Event.of(address, metadata)
        return event

    def read(self, address: Address, name_of: NameOf = as_recorded) -> Recording:
        metadata = self._metadata(address)
        review = _review(metadata)
        event = EventMetadata.model_validate(metadata)
        self._damaged.discard(address)
        for individual in event.individuals or []:
            individual.name = name_of(Someone.of(individual))
        return Recording.model_validate(
            {
                **event.model_dump(),
                "id": str(address),
                "category": address.category,
                "stage": stage_of(address.folder, review),
                "review": review,
                "handling": event.handling,
                "media": sorted(self._media(address)),
            }
        )

    def _media(self, address: Address) -> Iterator[str]:
        for file in self.path(*address).iterdir():
            if file.suffix.lower() in MEDIA:
                yield file.name

    def _readable(self, address: Address, name_of: NameOf) -> Recording | None:
        try:
            return self.read(address, name_of)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            if address not in self._damaged:
                logger.warning("Recording %s cannot be read: %s", address, error)
            self._damaged.add(address)
            return None

    def page(
        self,
        filter: Filter,
        after: str | None = None,
        limit: int = 30,
        name_of: NameOf = as_recorded,
    ) -> Page:
        """The recordings after the one that a page before ended with, which
        stays right when others are added or removed meanwhile."""
        found = self._listed(filter, name_of)
        total = len(found)
        if after:
            last = self.address(after)
            # An earlier time, or at the same time a later category or stage.
            found = [
                address
                for address in found
                if (address.timestamp, last[:2]) < (last.timestamp, address[:2])
            ]
        items: list[Recording] = []
        for address in found:
            if len(items) == limit:
                break
            if recording := self._readable(address, name_of):
                items.append(recording)
        more = len(items) == limit and str(found[-1]) != items[-1].id
        return Page(
            items=items,
            total=total,
            next=items[-1].id if more else None,
            unreadable=len(self._damaged),
        )

    def events(self, since: datetime) -> list[Event]:
        """All that began since a moment, newest first, without what is
        damaged."""
        found = self.find(Filter(since=since.astimezone().date()))
        return [e for e in found if isinstance(e, Event) and e.start >= since]

    # ---- what people make of them --------------------------------------------------------

    def review(
        self, address: Address, validated: bool | None, by: Reviewer
    ) -> Recording:
        """Says what a person makes of it; None takes that back. The same event
        in another category gets the same review."""
        with self._one_at_a_time:
            self._write(self._same(address), review=_verdict(validated, by))
            return self.read(address)

    def review_event(self, event: str, validated: bool, by: Reviewer) -> bool:
        """Whether there still is a recording of this event."""
        with self._one_at_a_time:
            found = self._of_event(event)
            self._write(found, review=_verdict(validated, by))
            return bool(found)

    def handle(
        self,
        handled: Mapping[Address, Handling | None],
        validated: bool | None | Literal["as it was"] = "as it was",
    ) -> None:
        """Says what a person does about events, and with that what they make of
        them. One that was removed meanwhile is passed over."""
        parts: dict[str, ManualReview | None] = {}
        if validated != "as it was":
            parts["review"] = _verdict(validated, "web")
        with self._one_at_a_time:
            for address, handling in handled.items():
                with contextlib.suppress(FileNotFoundError):
                    self._write(self._same(address), **parts, handling=handling)

    def _same(self, address: Address) -> list[Address]:
        event = self.read(address).event_id
        return self._of_event(event) if event else [address]

    def _of_event(self, event: str) -> list[Address]:
        """Its recordings, which are all of one day."""
        for _, day in groupby(self._listed(Filter()), lambda a: a.timestamp[:10]):
            if found := [a for a in day if (e := self._know(a)) and e.id == event]:
                return found
        return []

    def _write(
        self, addresses: list[Address], **parts: Handling | ManualReview | None
    ) -> None:
        for address in addresses:
            metadata = self._metadata(address)
            _review(metadata)  # One that is not understood is not written over.
            for name, part in parts.items():
                metadata.pop(name, None)
                if part:
                    metadata[name] = part.model_dump(mode="json")
            # Who may read the file stays as the detector made it.
            replace_file(
                self.path(*address, METADATA),
                json.dumps(metadata, ensure_ascii=False).encode(),
            )
            self._known.pop(address, None)
        self._reviews += 1

    # ---- removing ------------------------------------------------------------------------

    def remove(self, address: Address) -> None:
        """One recording, with its pictures and clip."""
        with self._one_at_a_time:
            try:
                shutil.rmtree(self.path(*address))
            except FileNotFoundError:
                raise gone("recording_gone") from None
            finally:
                self._forget(address)

    def before(self, day: date) -> tuple[int, str]:
        """How many recordings are from before a day, and a word for exactly
        these, so that what goes is what a person agreed to."""
        found = self._before(day)
        listed = "\n".join(map(str, found)).encode()
        return len(found), hashlib.sha256(listed).hexdigest()

    def _before(self, day: date) -> list[Address]:
        found = self._addresses(None, "", "9999")
        return sorted(a for a in found if a.timestamp[:10] < day.isoformat())

    def remove_before(self, day: date, agreed: str) -> int:
        with self._one_at_a_time:
            count, now = self.before(day)
            if now != agreed:
                raise Problem("recordings_changed", status=409)
            for address in self._before(day):
                shutil.rmtree(self.path(*address), ignore_errors=True)
                self._forget(address)
            return count

    def _forget(self, address: Address) -> None:
        self._known.pop(address, None)
        self._damaged.discard(address)

    # ---- files ---------------------------------------------------------------------------

    def media(self, address: Address, name: str) -> tuple[Path, str]:
        """A picture or clip of a recording, and its media type."""
        file = self.path(*address, name)
        kind = MEDIA.get(file.suffix.lower())
        if not kind or not file.is_file():
            raise gone("recording_gone")
        return file, kind

    def files(self, address: Address, photos_only: bool) -> Iterator[Path]:
        """What a download of the recording holds."""
        for file in sorted(self.path(*address).iterdir()):
            wanted = (
                file.name in {"clean.jpg", METADATA}
                if photos_only
                else file.name == METADATA or file.suffix.lower() in MEDIA
            )
            if wanted and file.is_file():
                yield self.path(*address, file.name)


def _folders(directory: Path) -> list[str]:
    with contextlib.suppress(FileNotFoundError, NotADirectoryError):
        return [entry.name for entry in directory.iterdir() if entry.is_dir()]
    return []


def _review(metadata: dict[str, Any]) -> ManualReview | None:
    review = metadata.get("review")
    return None if review is None else ManualReview.model_validate(review)


def _verdict(validated: bool | None, by: Reviewer) -> ManualReview | None:
    if validated is None:
        return None
    return ManualReview(validated=validated, source=by, reviewed_at=datetime.now(UTC))


def moment(text: str) -> datetime:
    """A time as the detector writes it, by this computer's clock."""
    return datetime.fromisoformat(text).astimezone()


def detectors_of_categories(settings: Settings) -> dict[str, list[str]]:
    """The detectors that record in each category now."""
    found: dict[str, list[str]] = {}
    for id, detector in settings.detectors.items():
        for folder in dict.fromkeys(d.directory for d in detector.exporters.disk):
            if folder:
                found.setdefault(folder, []).append(id)
    return found
