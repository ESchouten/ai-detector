"""The recordings: detections/<category>/<stage>/<time>/.

The detector makes each folder once, with metadata.json as the last file. The
only thing written afterwards is a person's review, in that same file and
beside the verdict of the AI. A review never moves a recording: its folder
stays as the detector named it, and the stage people see follows the review.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import shutil
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ValidationError

from aidetector.adapters.files import replace_file
from aidetector.contract.recordings import (
    EventMetadata,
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

type NameOf = Callable[[IndividualMetadata], str | None]
"""What an individual in a recording is called now, which may have changed."""


def as_recorded(individual: IndividualMetadata) -> str | None:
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


@dataclass
class _Known:
    """What a recording is found by. Of a damaged one, only its review."""

    review: ManualReview | None = None
    event: str | None = None
    camera: str | None = None
    individuals: list[IndividualMetadata] = field(default_factory=list)


@dataclass(frozen=True)
class Located:
    address: Address
    stage: Stage


class Archive:
    def __init__(self, directory: Path):
        self.directory = directory
        self._one_at_a_time = threading.Lock()
        """For what changes recordings."""
        self._known: dict[Address, _Known] = {}
        """Of each recording read so far, which the detector never changes."""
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
        filter = filter or Filter()
        since = filter.since.isoformat() if filter.since else ""
        until = filter.until.isoformat() if filter.until else "9999"
        found = []
        for address in self._addresses(filter.category, since, until):
            known = self._know(address)
            stage = stage_of(address.folder, known.review)
            if filter.stage and filter.stage != stage:
                continue
            if filter.camera and filter.camera != known.camera:
                continue
            if filter.individual and not any(
                filter.kind in {None, one.kind} and name_of(one) == filter.individual
                for one in known.individuals
            ):
                continue
            found.append(Located(address, stage))
        found.sort(key=lambda located: located.address[:2])
        # The detector names every folder by the time, in as many characters.
        found.sort(key=lambda located: located.address.timestamp, reverse=True)
        return found

    # ---- reading -------------------------------------------------------------------------

    def _metadata(self, address: Address) -> dict[str, Any]:
        text = self.path(*address, METADATA).read_text("utf-8")
        metadata = json.loads(text)
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json holds no object")
        return metadata

    def _know(self, address: Address) -> _Known:
        if known := self._known.get(address):
            return known
        known = _Known()
        try:
            metadata = self._metadata(address)
            with contextlib.suppress(ValidationError):
                known.review = _review(metadata)
            event = EventMetadata.model_validate(metadata)
            known.event, known.camera = event.event_id, event.camera
            known.individuals = event.individuals or []
        except (OSError, ValueError):
            # It is damaged or being written, and read again next time.
            return known
        self._known[address] = known
        return known

    def read(self, address: Address, name_of: NameOf = as_recorded) -> Recording:
        metadata = self._metadata(address)
        review = _review(metadata)
        event = EventMetadata.model_validate(metadata)
        self._damaged.discard(address)
        for individual in event.individuals or []:
            individual.name = name_of(individual)
        return Recording.model_validate(
            {
                **event.model_dump(),
                "id": str(address),
                "category": address.category,
                "stage": stage_of(address.folder, review),
                "review": review,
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
        found = [located.address for located in self.find(filter, name_of)]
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

    def between(
        self, since: datetime, until: datetime, name_of: NameOf = as_recorded
    ) -> list[Recording]:
        """Those that began between two moments, newest first."""
        days = Filter(since=since.astimezone().date(), until=until.astimezone().date())
        found = [located.address for located in self.find(days)]
        read = (self._readable(address, name_of) for address in found)
        return [
            recording
            for recording in read
            if recording and since <= _moment(recording.start) <= until
        ]

    # ---- reviews -------------------------------------------------------------------------

    def review(
        self, address: Address, validated: bool | None, by: Reviewer
    ) -> Recording:
        """Says what a person makes of it; None takes that back. The same event
        in another category gets the same review."""
        with self._one_at_a_time:
            event = self.read(address).event_id
            same = self._of_event(event) if event else [address]
            self._write(same, validated, by)
            return self.read(address)

    def review_event(self, event: str, validated: bool, by: Reviewer) -> bool:
        """Whether there still is a recording of this event."""
        with self._one_at_a_time:
            found = self._of_event(event)
            self._write(found, validated, by)
            return bool(found)

    def _of_event(self, event: str) -> list[Address]:
        found = self._addresses(None, "", "9999")
        return [address for address in found if self._know(address).event == event]

    def _write(
        self, addresses: list[Address], validated: bool | None, by: Reviewer
    ) -> None:
        review = None
        if validated is not None:
            now = datetime.now(UTC)
            review = ManualReview(validated=validated, source=by, reviewed_at=now)
        for address in addresses:
            metadata = self._metadata(address)
            _review(metadata)  # One that is not understood is not written over.
            metadata.pop("review", None)
            if review:
                metadata["review"] = review.model_dump(mode="json")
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


def _moment(text: str) -> datetime:
    """A time as the detector writes it, by this computer's clock."""
    return datetime.fromisoformat(text).astimezone()


def presets_of_categories(settings: Settings) -> dict[str, str]:
    """The preset whose detectors record in each category, to show it by; none
    for a category that more presets share."""
    found: dict[str, set[str]] = {}
    for detector in settings.detectors.values():
        for disk in detector.exporters.disk:
            if disk.directory:
                followed = detector.preset.id if detector.preset else ""
                found.setdefault(disk.directory, set()).add(followed)
    return {
        category: preset
        for category, presets in found.items()
        if len(presets) == 1 and (preset := next(iter(presets)))
    }
