"""Recordings, and pictures of who is who: to look at, or to train models with."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from itertools import batched
from typing import Any

from aidetector.server.downloads.zipping import Entry, as_json
from aidetector.server.individuals import KindFolder, NamedSighting
from aidetector.server.problems import Problem
from aidetector.server.recordings import Archive, Located

RECORDINGS = """AI Detector recordings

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
PHOTOS_ONLY = """This export holds the original photos only: pictures with boxes and video clips
were left out.
"""
PICTURES = {
    "photo_key": "sighting id + '-' + picture; sha256 = hash of the jpg",
    "label": "the class the individual was tracked as; individual is its name, "
    "which means one of its kind",
    "source": "who gave the name: person, a reader by its name, such as ear-tag, "
    "or an identity provider, such as agrigate",
    "track": "per-camera tracker ID (resets after a detector restart); group by "
    "(camera, track, date), and split by day for evaluation",
    "confirmed": "true when a person answered Yes to the detector's own guess",
    "monochrome": "true when every saved crop was monochrome (e.g. night "
    "infrared), or null if unrecorded",
    "outline": "the individual in the picture, as x, y points in its pixels",
}
"""What the fields of the pictures' manifest hold."""


def recordings(
    archive: Archive, found: list[Located], photos_only: bool
) -> Iterator[Entry]:
    yield "README.txt", RECORDINGS.format(count=len(found))
    if photos_only:
        yield "PHOTOS-ONLY.txt", PHOTOS_ONLY

    def place(located: Located) -> tuple[str, str, str]:
        return located.address.category, located.stage, located.address.timestamp

    # By a review, two folders of one moment can come in the same stage.
    times = Counter(map(place, found))
    for located in found:
        category, stage, folder = place(located)
        if times[category, stage, folder] > 1:
            folder = f"{folder}-{located.address.folder}"
        try:
            files = list(archive.files(located.address, photos_only))
        except (FileNotFoundError, Problem):
            continue  # It is removed meanwhile.
        for file in files:
            yield f"detections/{category}/{stage}/{folder}/{file.name}", file


def named_pictures(folders: list[KindFolder], version: str) -> Iterator[Entry]:
    """Every picture under a name, and a manifest that says who is on each."""
    # As text, which takes the least memory: a large herd has tens of thousands.
    photos: list[str] = []
    names = set()
    for folder in folders:
        for sighting in folder.named():
            for number in range(1, sighting.file.crops + 1):
                try:
                    picture = folder.picture(sighting.file.id, f"crop-{number}.jpg")
                    digest = hashlib.sha256(picture.read_bytes()).hexdigest()
                except (FileNotFoundError, Problem):
                    continue  # It is removed meanwhile.
                file = f"photos/{sighting.file.id}/crop-{number}.jpg"
                yield file, picture
                about = _described(folder.kind, sighting, number)
                about |= {"file": file, "sha256": digest}
                photos.append(json.dumps(about, ensure_ascii=False))
                names.add(sighting.given.name)
    about = {
        "app": "AI Detector",
        "version": version,
        "created": datetime.now(UTC).isoformat(),
        **PICTURES,
        "individuals": sorted(names),
    }
    yield "manifest.json", _manifest(about, photos)


def _manifest(about: dict[str, Any], photos: list[str]) -> Iterator[str]:
    """With a line for each photo."""
    yield as_json(about).removesuffix("\n}\n") + ',\n  "photos": [\n'
    for number, some in enumerate(batched(photos, 500)):
        yield (",\n" if number else "") + ",\n".join(some)
    yield "\n]}\n"


def _described(kind: str, sighting: NamedSighting, number: int) -> dict[str, Any]:
    file, given = sighting
    outlined = number <= len(file.outlines)
    return {
        "key": f"{file.id}-{number}",
        "individual": given.name,
        "kind": kind,
        "label": file.label,
        "t": datetime.fromisoformat(file.seen).timestamp(),
        "camera": file.camera,
        "track": file.track,
        "source": given.by,
        "confirmed": given.confirmed,
        "monochrome": file.monochrome,
        "visit": file.id,
        "outline": file.outlines[number - 1] if outlined else [],
    }
