"""Local event checks with an image model, before any external verification.

A model trained on the detector's own classes judges every box of the sampled
pictures by itself. The camera's reviewed recordings are compared through the
same model's embeddings and go first when they are clear. The archive records
whether this check actually stopped delivery, independent of later reviews or
VLM decisions.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from heapq import nlargest
from importlib import import_module
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from aidetector.adapters.exporters.archive_metadata import EventMetadata
from aidetector.adapters.exporters.disk import category
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.images import Image, decode_jpeg, observation_image
from aidetector.application.ports import camera_id
from aidetector.configuration import DinoConfig, DiskConfig
from aidetector.domain.models import (
    BoundingBox,
    DetectionEvent,
    DinoReview,
    DinoRule,
    DinoSample,
    Observation,
    ValidationResult,
    ValidationStatus,
)
from aidetector.domain.policy import score_dino

logger = logging.getLogger(__name__)
type Vector = NDArray[np.float32]


class EventModel(Protocol):
    @property
    def key(self) -> str: ...

    @property
    def names(self) -> tuple[str, ...]: ...

    @property
    def margin(self) -> float: ...

    def infer(self, images: Sequence[Image]) -> tuple[Vector, Vector | None]: ...


def _crop(image: Image, box: BoundingBox, margin: float) -> Image:
    """The same unpainted region and context for archived and live pictures."""
    h, w = image.shape[:2]
    dx = round((box.x2 - box.x1) * margin)
    dy = round((box.y2 - box.y1) * margin)
    if not (0 <= box.x1 < box.x2 <= w and 0 <= box.y1 < box.y2 <= h):
        raise MediaError("Event box outside picture")
    return image[
        max(0, box.y1 - dy) : min(h, box.y2 + dy),
        max(0, box.x1 - dx) : min(w, box.x2 + dx),
    ].copy()


def _boxes(observation: Observation) -> list[BoundingBox]:
    """The boxes that count towards the event, not those only drawn."""
    return [box for box in observation.boxes if box.label in observation.confidence]


def samples(event: DetectionEvent) -> list[Observation]:
    """The strongest picture of every class, and the first and last with a box.

    A class the detector saw only in between is judged on its best evidence,
    and a middle picture is added when those are fewer than three.
    """
    frames = [o for o in event.observations if _boxes(o)]
    if not frames:
        return []
    labels = sorted({box.label for o in frames for box in _boxes(o) if box.label})
    strongest = (
        max(frames, key=lambda o, label=label: o.confidence.get(label, 0))
        for label in labels
    )
    chosen = {o.date: o for o in (*strongest, frames[0], frames[-1])}
    if len(chosen) < 3:
        middle = frames[len(frames) // 2]
        chosen.setdefault(middle.date, middle)
    return sorted(chosen.values(), key=lambda o: o.date)


def _records(
    folders: Iterable[Path], before: datetime
) -> Iterator[tuple[Path, EventMetadata]]:
    """Bound reads to recent events. Re-read verdicts so changes and undo take effect."""
    archives = (
        path
        for folder in folders
        for stage in ("approved", "unvalidated", "rejected")
        if (folder / stage).is_dir()
        for path in (folder / stage).iterdir()
        if path.is_dir()
    )
    for path in nlargest(512, archives, key=lambda p: p.name):
        try:
            meta = EventMetadata.model_validate_json(
                (path / "metadata.json").read_bytes()
            )
        except (OSError, ValidationError):
            continue
        try:
            if datetime.fromisoformat(meta.end) < before:
                yield path, meta
        except (TypeError, ValueError):
            continue


class DinoValidator:
    """One bounded reference cache per delivery worker. No frames held between events.

    The model judges a box of a class it names and the detector raises events
    for. A box counts as real when any of those classes reaches its
    confidence, so one sign of an event taken for another still counts.

    References are reviewed events from the same camera in the folders this
    event is archived in, whatever class the detector gave them: a camera's
    false alarms repeat under different classes, and real events are rare
    enough per class to never reach the minimum.
    """

    def __init__(
        self,
        config: DinoConfig,
        model: EventModel | None,
        archive: Path,
        disks: tuple[DiskConfig, ...],
        labels: frozenset[str],
    ):
        names = model.names if model else ()
        if isinstance(config.confidence, Mapping):
            if model and (unknown := set(config.confidence) - set(names)):
                raise ValueError(
                    f"Unknown DINO classes: {', '.join(sorted(unknown))}. "
                    f"Available classes: {', '.join(sorted(names)) or 'none'}"
                )
            confidence = {
                name: config.confidence[name]
                for name in names
                if name in labels and name in config.confidence
            }
        else:
            confidence = {name: config.confidence for name in names if name in labels}
        if names and not confidence:
            # A name spelled unlike the detector's would otherwise pass unseen.
            logger.warning(
                "The DINO model judges none of the detector's classes: it names %s",
                ", ".join(names),
            )
        elif names:
            logger.info("The DINO model judges %s", ", ".join(confidence))
        self.rule = DinoRule(
            model_key=model.key if model else None,
            mode=config.mode,
            confidence=confidence,
            examples_min=config.examples_min,
            similarity_min=config.similarity_min,
            margin_min=config.margin_min,
        )
        self.model = model
        self.archive = archive
        self.disks = disks
        self.vectors: OrderedDict[str, Vector] = OrderedDict()

    def _examples(self, event: DetectionEvent) -> tuple[list[Vector], list[Vector]]:
        positive: list[Vector] = []
        negative: list[Vector] = []
        seen: set[str] = set()
        camera = camera_id(event.source)
        assert self.model is not None
        folders = {self.archive / category(disk, event) for disk in self.disks}
        for path, meta in _records(folders, event.start):
            if (
                not meta.review
                or not meta.event_id
                or not meta.crop
                or meta.camera != camera
                or meta.event_id in seen
            ):
                continue
            target = positive if meta.review.validated else negative
            if len(target) >= 32:
                continue
            seen.add(meta.event_id)
            key = meta.event_id
            if key not in self.vectors:
                box = meta.crop
                try:
                    crop = _crop(
                        decode_jpeg((path / "clean.jpg").read_bytes()),
                        BoundingBox(box.x1, box.y1, box.x2, box.y2),
                        self.model.margin,
                    )
                except (OSError, MediaError):
                    continue
                vector = self.model.infer([crop])[0][0]
                if not vector.any():
                    continue
                self.vectors[key] = vector.copy()
                if len(self.vectors) > 512:
                    self.vectors.popitem(last=False)
            self.vectors.move_to_end(key)
            target.append(self.vectors[key])
            if min(len(positive), len(negative)) >= 32:
                break
        return positive, negative

    def _review(
        self, event: DetectionEvent, selected: list[Observation], review: DinoReview
    ) -> DinoReview:
        assert self.model is not None
        boxes = [(o, box) for o in selected for box in _boxes(o)]
        images = {o.date: observation_image(o) for o in selected}
        vectors, scores = self.model.infer(
            [_crop(images[o.date], box, self.model.margin) for o, box in boxes]
        )
        if not vectors.any(axis=1).all():
            return replace(review, decision="unavailable")
        yes: Vector | None = None
        no: Vector | None = None
        # Never compare an event on only one of a picture's objects.
        if len(boxes) == len(selected):
            positive, negative = self._examples(event)
            review = replace(
                review,
                decision="learning",
                positives=len(positive),
                negatives=len(negative),
            )
            if min(len(positive), len(negative)) >= self.rule.examples_min:
                # Average the three closest independently reviewed events per side.
                yes, no = (
                    np.sort(vectors @ np.stack(bank).T, axis=1)[:, -3:].mean(axis=1)
                    for bank in (positive, negative)
                )
        columns = [self.model.names.index(name) for name in self.rule.confidence]

        def judged(row: int, box: BoundingBox) -> dict[str, float]:
            if scores is None or box.label not in self.rule.confidence:
                return {}
            values = map(float, scores[row, columns])
            return dict(zip(self.rule.confidence, values, strict=True))

        return score_dino(
            review,
            self.rule,
            tuple(
                DinoSample(
                    (o.date - event.start).total_seconds(),
                    box.label or "",
                    judged(row, box),
                    None if yes is None else float(yes[row]),
                    None if no is None else float(no[row]),
                )
                for row, (o, box) in enumerate(boxes)
            ),
        )

    def validate(self, event: DetectionEvent) -> ValidationResult:
        best = event.best.confidence
        advice = DinoReview(
            "unavailable",
            label=max(best, key=best.__getitem__, default=None),
            rule=self.rule,
        )
        selected = samples(event)
        if self.model is None or not selected:
            return ValidationResult(ValidationStatus.UNVALIDATED, dino=advice)
        ort = import_module("onnxruntime.capi.onnxruntime_pybind11_state")
        try:
            advice = self._review(
                event, selected, replace(advice, decision="uncertain")
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
            cv2.error,
            ort.Fail,
            ort.InvalidArgument,
            ort.RuntimeException,
            ort.EPFail,
        ) as error:
            logger.warning(
                "DINO event comparison unavailable (%s)", type(error).__name__
            )
        logger.info(
            "DINO check: %s by %s%s",
            advice.decision,
            advice.source or "neither the model nor reviews",
            "; alert stopped" if advice.filtered else "",
        )
        status = (
            ValidationStatus.REJECTED
            if advice.filtered
            else ValidationStatus.UNVALIDATED
        )
        return ValidationResult(status, dino=advice)
