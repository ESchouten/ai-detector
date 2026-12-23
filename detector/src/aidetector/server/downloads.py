"""What people download: ZIPs of recordings, of named pictures, of the
settings and of diagnostics, streamed one file at a time; and what is read
back from a settings backup."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import zipfile
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aidetector.server.individuals import Individuals
from aidetector.server.logs import redact
from aidetector.server.problems import Problem
from aidetector.server.recordings import Archive, Location
from aidetector.server.settings.version_1_0 import from_version_1_0, is_version_1_0

type Entry = tuple[str, Path | str]
"""A file in the ZIP by its name: a file on disk, or text."""

CHUNK = 64 * 1024


class _Sink(io.RawIOBase):
    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        self.parts.append(bytes(data))
        return len(data)

    def take(self) -> bytes:
        taken = b"".join(self.parts)
        self.parts.clear()
        return taken


def zipped(entries: Iterable[Entry]) -> Iterator[bytes]:
    """Pictures and videos are compressed already: stored, they leave the
    processor to detecting. A file gone meanwhile is left out."""
    sink = _Sink()
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, content in entries:
            if isinstance(content, str):
                archive.writestr(name, content)
            else:
                try:
                    source = content.open("rb")
                except FileNotFoundError:
                    continue
                with source, archive.open(name, "w", force_zip64=True) as target:
                    while chunk := source.read(CHUNK):
                        target.write(chunk)
                        yield sink.take()
            yield sink.take()
    yield sink.take()


def today() -> str:
    return datetime.now().astimezone().date().isoformat()


# ---- recordings --------------------------------------------------------------------------

RECORDINGS_README = """AI Detector recordings

{count} recorded events.

Files are grouped by category, stage and recording timestamp under detections/.
clean.jpg is the original image when available; best.jpg includes annotations.
Other saved images, video clips and metadata.json are included unchanged.
Manual reviews override the original stage. In metadata.json, review records the
manual decision and its origin; validated remains the validator's original result.
Dates follow the recording dates shown in AI Detector.

An accepted event is not a verified bounding-box annotation. Review and annotate
the original images or video frames before using them to train a model.

This export does not include application settings or camera login details.
"""


def recording_files(
    archive: Archive, located: list[Location], photos_only: bool
) -> Iterator[Entry]:
    if photos_only:
        yield (
            "PHOTOS-ONLY.txt",
            "This export holds the original photos only: pictures with boxes and video clips were left out.\n",
        )
    yield "README.txt", RECORDINGS_README.format(count=len(located))
    seen: dict[tuple[str, str, str], int] = {}
    for location in located:
        key = (location.address.category, location.stage, location.address.timestamp)
        seen[key] = seen.get(key, 0) + 1
    for location in located:
        address = location.address
        # Older archives can have one moment in two stages; neither overwrites the other.
        key = (address.category, location.stage, address.timestamp)
        folder = (
            f"{address.timestamp}-{address.folder}"
            if seen[key] > 1
            else address.timestamp
        )
        try:
            files = list(archive.files(address, photos_only))
        except (FileNotFoundError, Problem):
            continue
        for file in files:
            yield (
                f"detections/{address.category}/{location.stage}/{folder}/{file.name}",
                file,
            )


# ---- named pictures ----------------------------------------------------------------------


def identity_files(individuals: Individuals, version: str) -> Iterator[Entry]:
    """The pictures of named sightings and a manifest.json of each picture and its name."""
    photos, names = [], set[str]()
    for folder in individuals.all():
        for named in folder.named():
            sighting = named.file
            for crop in range(1, sighting.crops + 1):
                file = folder.picture(sighting.id, f"crop-{crop}.jpg")
                assert file is not None
                try:
                    digest = hashlib.sha256(file.read_bytes()).hexdigest()
                except FileNotFoundError:
                    # The detector removed the sighting meanwhile.
                    continue
                name = f"photos/{sighting.id}/crop-{crop}.jpg"
                names.add(named.given.name)
                photos.append(
                    {
                        "key": f"{sighting.id}-{crop}",
                        "individual": named.given.name,
                        "kind": named.kind,
                        "label": sighting.label,
                        "t": datetime.fromisoformat(sighting.seen).timestamp(),
                        "camera": sighting.camera,
                        "track": sighting.track,
                        "source": named.given.by,
                        "confirmed": named.given.confirmed,
                        "monochrome": sighting.monochrome,
                        "visit": sighting.id,
                        "file": name,
                        "sha256": digest,
                        "outline": sighting.outlines[crop - 1]
                        if crop <= len(sighting.outlines)
                        else [],
                    }
                )
                yield name, file
    manifest = {
        "app": "AI Detector",
        "version": version,
        "created": datetime.now(UTC).isoformat(),
        "photo_key": "sighting id + '-' + picture; sha256 = hash of the jpg",
        "label": "the class the individual was tracked as; individual is its name, which means one of its kind",
        "source": "who gave the name: person, a reader by its name, such as ear-tag, or an identity provider, such as agrigate",
        "track": "per-camera tracker ID (resets after a detector restart); group by (camera, track, date), and split by day for evaluation",
        "confirmed": "true when a person answered Yes to the detector's own guess",
        "monochrome": "true when every saved crop was monochrome (e.g. night infrared), or null if unrecorded",
        "outline": "the individual in the picture, as x, y points in its pixels",
        "photos": photos,
        "individuals": sorted(names),
    }
    yield "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False)


# ---- settings ----------------------------------------------------------------------------

BACKUP_README = """AI Detector settings backup

Includes cameras, detectors and alert settings, including saved passwords and
tokens. Keep this ZIP private.

To restore it, choose Restore a backup in Settings, or in the first step of
setting up a new installation.

Recordings, models, own presets and connected devices are not included.
"""


def backup_files(settings: dict[str, Any]) -> list[Entry]:
    return [
        ("config.json", json.dumps(settings, indent=2, ensure_ascii=False) + "\n"),
        ("README.txt", BACKUP_README),
    ]


def settings_in_backup(backup: bytes) -> Any:
    """The settings in a backup, still to be checked. Version 1.0 kept them in
    two files, and some browsers unpack what they download, so config.json by
    itself is a backup too."""
    try:
        if backup[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(backup)) as archive:
                names = archive.namelist()
                config = json.loads(archive.read("config.json"))
                app = (
                    json.loads(archive.read("app.json"))
                    if "app.json" in names
                    else None
                )
        else:
            config, app = json.loads(backup), None
    except (zipfile.BadZipFile, KeyError, ValueError) as error:
        raise Problem("not_a_backup") from error
    return from_version_1_0(config, app) if is_version_1_0(config, app) else config


# ---- diagnostics -------------------------------------------------------------------------

SECRET = re.compile(
    r"^(?:key|token|password|secret|headers|authorization|chat|topic)$", re.I
)
INDIVIDUAL_FILES = re.compile(
    r"^(?:exits|places|floors|maps)\.json$|^[a-z]+\.jsonl(?:\.1)?$"
)
CONTROL = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _Redactor:
    """Hides what is secret in the settings, and the same wherever a library printed it."""

    def __init__(self, *documents: Any):
        self.secrets: set[str] = set()
        self.documents = [self._settings(document) for document in documents]
        self._ordered = sorted(self.secrets, key=len, reverse=True)

    def _settings(
        self, value: Any, sensitive: bool = False, parent: str | None = None
    ) -> Any:
        if isinstance(value, str):
            if sensitive:
                for secret in (
                    value,
                    re.sub(r"^(?:Bearer|Basic)\s+", "", value, flags=re.I),
                ):
                    if len(secret) >= 4:
                        self.secrets.add(secret)
                return "***"
            return redact(value)
        if isinstance(value, list):
            return [self._settings(item, sensitive, parent) for item in value]
        if isinstance(value, dict):
            return {
                redact(key): self._settings(
                    item,
                    # Whoever has a health check's or webhook's address can ping it;
                    # a recipient named by its chat number would show that number.
                    sensitive
                    or bool(SECRET.match(key))
                    or (parent in ("health", "webhook") and key == "url")
                    or (key == "name" and item == value.get("chat")),
                    key,
                )
                for key, item in value.items()
            }
        return value

    def text(self, text: str) -> str:
        for secret in self._ordered:
            text = text.replace(secret, "***")
        return redact(CONTROL.sub("", text))

    def value(self, item: Any) -> Any:
        if isinstance(item, str):
            return self.text(item)
        if isinstance(item, list):
            return [self.value(entry) for entry in item]
        if isinstance(item, dict):
            return {self.text(key): self.value(entry) for key, entry in item.items()}
        return item


def _document(path: Path) -> Any:
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        return {"unreadable": type(error).__name__}


def diagnostic_files(data: Path, version: str, runtime: Any) -> Iterator[Entry]:
    """Support evidence only: never pictures, device keys or the settings as they are."""
    config, app = _document(data / "config.json"), _document(data / "app.json")
    if isinstance(app, dict):
        app.pop("devices", None)
    hidden = _Redactor(config, app)
    yield (
        "README.txt",
        "AI Detector diagnostics\n\nIncludes available rotated logs, runtime details and redacted "
        "settings. No recordings are included. Review the files before sharing: logs may include "
        "local paths and camera addresses.\n",
    )
    system = {
        "version": version,
        "platform": platform.system(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "cpu": platform.processor(),
        "processors": os.cpu_count(),
        "python": platform.python_version(),
        "runtime": runtime,
    }
    yield "system.json", json.dumps(hidden.value(system), indent=2, default=str)
    for name, document in zip(
        ("config.json", "app.json"), hidden.documents, strict=True
    ):
        yield f"settings/{name}", json.dumps(document, indent=2, ensure_ascii=False)
    logs = data / "logs"
    for file in sorted(logs.iterdir()) if logs.is_dir() else []:
        if file.is_file() and re.search(r"\.log(?:\.\d+)?$", file.name):
            yield f"logs/{file.name}", hidden.text(file.read_text("utf-8", "replace"))
    yield from _individual_files(data / "individuals", hidden)


def _individual_files(individuals: Path, hidden: _Redactor) -> Iterator[Entry]:
    """How exits, shared floors and outside systems go; never pictures or sightings."""
    kinds = sorted(individuals.iterdir()) if individuals.is_dir() else []
    for file in (f for kind in kinds if kind.is_dir() for f in sorted(kind.iterdir())):
        if not INDIVIDUAL_FILES.match(file.name):
            continue
        name = f"individuals/{file.parent.name}/{file.name}"
        try:
            saved = file.read_text("utf-8")
            if file.suffix == ".json":
                yield name, json.dumps(hidden.value(json.loads(saved)), indent=2)
            else:
                lines = saved.splitlines()
                yield name, "\n".join(_line(line, hidden) for line in lines)
        except (OSError, ValueError) as error:
            yield name, json.dumps({"unreadable": type(error).__name__})


def _line(line: str, hidden: _Redactor) -> str:
    try:
        return json.dumps(hidden.value(json.loads(line)))
    except ValueError:
        return hidden.text(line)
