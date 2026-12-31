import logging
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from aidetector.contract.recordings import (
    CandidateMetadata,
    CropMetadata,
    EventMetadata,
    IndividualMetadata,
)
from aidetector.domain.models import EventResult

logger = logging.getLogger(__name__)


def event_metadata(result: EventResult, timestamp: str) -> EventMetadata:
    """What a recording and a webhook say of an event."""
    event = result.event
    best = event.best
    box = best.enclosing_box
    identification = result.identification
    return EventMetadata(
        timestamp=timestamp,
        event_id=result.id,
        detector=result.detector,
        kind=result.kind,
        camera=event.camera,
        validated=result.validation.validated,
        confidence=best.score,
        confidences=dict(best.confidence),
        detections=len(event.observations),
        start=event.start.isoformat(),
        end=event.end.isoformat(),
        duration=event.duration,
        crop=CropMetadata(x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2) if box else None,
        validation_error=result.validation.error,
        dino=result.validation.dino,
        individuals=None
        if identification is None or identification.error is not None
        else [
            IndividualMetadata(
                track=individual.track_id,
                kind=individual.kind,
                label=individual.label,
                sighting=individual.sighting,
                name=individual.name,
                candidates=[
                    CandidateMetadata(name=candidate.name, score=candidate.score)
                    for candidate in individual.candidates
                ],
            )
            for individual in identification.individuals
        ],
        individuals_error=identification.error if identification else None,
    )


def _iter_subdirs(directory: Path) -> list[Path]:
    return [
        entry
        for entry in directory.iterdir()
        if not entry.name.startswith(".") and entry.is_dir()
    ]


def _read_event_sightings(metadata_path: Path) -> frozenset[str] | None:
    try:
        metadata = EventMetadata.model_validate_json(metadata_path.read_bytes())
    except FileNotFoundError:
        return None
    except ValidationError as error:
        logger.warning(
            "Ignoring damaged recording metadata %s: %s", metadata_path, error
        )
        return frozenset()
    return frozenset(item.sighting for item in (metadata.individuals or ()))


def recorded_sightings(detections: Path) -> Callable[[], frozenset[str]]:
    """Return a cached reader of sighting IDs kept by saved recordings.

    Walks `detections/<category>/<stage>/<timestamp>/metadata.json`, skipping
    hidden staging folders such as `.pending`. Individuals never change after
    a recording is published, so each directory is parsed once. Unexpected
    `OSError`s propagate so callers can skip cleanup for that pass.
    """
    cached: dict[Path, frozenset[str]] = {}

    def read() -> frozenset[str]:
        try:
            categories = _iter_subdirs(detections)
        except FileNotFoundError:
            cached.clear()
            return frozenset()
        present: set[Path] = set()
        for category in categories:
            for stage in _iter_subdirs(category):
                for event_dir in _iter_subdirs(stage):
                    present.add(event_dir)
                    if event_dir in cached:
                        continue
                    sightings = _read_event_sightings(event_dir / "metadata.json")
                    if sightings is not None:
                        cached[event_dir] = sightings
        for gone in set(cached) - present:
            del cached[gone]
        return frozenset().union(*cached.values()) if cached else frozenset()

    return read
