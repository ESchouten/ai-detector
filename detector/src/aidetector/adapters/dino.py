"""Local event checks using the same embeddings as picture selection.

Only a human review supplies a reference. Scores and recommendations are kept
separate from delivery decisions so an installation can measure them first.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Iterator, Sequence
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
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.images import Image, decode_jpeg, observation_image
from aidetector.application.ports import EventValidator, camera_id
from aidetector.configuration import DinoConfig
from aidetector.domain.models import (
    BoundingBox,
    DetectionEvent,
    DinoReview,
    Observation,
    ValidationResult,
    ValidationStatus,
)

logger = logging.getLogger(__name__)
type Vector = NDArray[np.float32]


class Embedder(Protocol):
    def embed(self, images: Sequence[Image]) -> Vector: ...


def _crop(image: Image, box: BoundingBox) -> Image:
    """The same unpainted region and context for archived and live pictures."""
    h, w = image.shape[:2]
    dx = round((box.x2 - box.x1) * 0.35)
    dy = round((box.y2 - box.y1) * 0.35)
    if not (0 <= box.x1 < box.x2 <= w and 0 <= box.y1 < box.y2 <= h):
        raise MediaError("Event box outside picture")
    return image[
        max(0, box.y1 - dy) : min(h, box.y2 + dy),
        max(0, box.x1 - dx) : min(w, box.x2 + dx),
    ].copy()


def samples(event: DetectionEvent) -> list[Observation]:
    """Never suppress an event on evidence from only one of its objects."""
    frames = [o for o in event.observations if o.confidence]
    if not frames or len({key for o in frames for key in o.confidence}) != 1:
        return []
    if any(len(o.boxes) != 1 or o.boxes[0].label not in o.confidence for o in frames):
        return []
    chosen = {o.date: o for o in (event.best, frames[0], frames[-1])}
    if len(chosen) < 3:
        middle = frames[len(frames) // 2]
        chosen.setdefault(middle.date, middle)
    return list(chosen.values())


def _records(root: Path, before: datetime) -> Iterator[tuple[Path, EventMetadata]]:
    """Bound reads to recent events. Re-read verdicts so changes and undo take effect."""
    if not root.is_dir():
        return
    folders = (
        p
        for p in root.glob("*/*/*")
        if p.parent.name in {"approved", "unvalidated", "rejected"} and p.is_dir()
    )
    for path in nlargest(512, folders, key=lambda p: p.name):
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
    """One bounded reference cache per delivery worker. No frames held between events."""

    def __init__(
        self,
        config: DinoConfig,
        model: Embedder | None,
        archive: Path,
        validator: EventValidator | None = None,
    ):
        self.config = config
        self.model = model
        self.archive = archive
        self.validator = validator
        self.vectors: OrderedDict[str, Vector] = OrderedDict()

    def _examples(
        self, event: DetectionEvent, label: str
    ) -> tuple[list[Vector], list[Vector]]:
        positive: list[Vector] = []
        negative: list[Vector] = []
        seen: set[str] = set()
        camera = camera_id(event.source)
        assert self.model is not None
        for path, meta in _records(self.archive, event.start):
            if (
                not meta.review
                or not meta.event_id
                or not meta.crop
                or meta.camera != camera
                or set(meta.confidences) != {label}
                # A single best-frame label can hide an ambiguous event.
                or (
                    meta.dino is not None
                    and meta.dino.decision == "uncertain"
                    and meta.dino.label is None
                )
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
                    )
                except (OSError, MediaError):
                    continue
                vector = self.model.embed([crop])[0]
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

    def _review(self, event: DetectionEvent) -> DinoReview:
        if self.model is None:
            return DinoReview("unavailable")
        selected = samples(event)
        if not selected:
            return DinoReview("uncertain")
        label = next(iter(event.best.confidence))
        positive, negative = self._examples(event, label)
        result = DinoReview(
            "learning", label=label, positives=len(positive), negatives=len(negative)
        )
        if min(len(positive), len(negative)) < self.config.examples_min:
            return result
        vectors = self.model.embed(
            [_crop(observation_image(o), o.boxes[0]) for o in selected]
        )
        if not vectors.any(axis=1).all():
            return replace(result, decision="unavailable")

        def similarities(bank: list[Vector]) -> Vector:
            scores = vectors @ np.stack(bank).T
            # Average the three closest independently reviewed events per side.
            return np.sort(scores, axis=1)[:, -3:].mean(axis=1)

        yes, no = similarities(positive), similarities(negative)

        def supports(a: Vector, b: Vector) -> bool:
            return bool(
                (
                    (a >= self.config.similarity_min) & (a - b > self.config.margin_min)
                ).all()
            )

        result = replace(
            result,
            decision="uncertain",
            frames=len(selected),
            positive_similarity=float(yes.mean()),
            negative_similarity=float(no.mean()),
        )
        if supports(no, yes):
            return replace(result, decision="likely_false")
        if supports(yes, no):
            return replace(result, decision="likely_real")
        return result

    def validate(self, event: DetectionEvent) -> ValidationResult:
        ort = import_module("onnxruntime.capi.onnxruntime_pybind11_state")

        try:
            advice = self._review(event)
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
            advice = DinoReview("unavailable")
        if self.validator is not None:
            return replace(self.validator.validate(event), dino=advice)
        if (
            self.config.mode == "filter"
            and advice.decision == "likely_false"
            and advice.frames == 3
        ):
            return ValidationResult(
                ValidationStatus.REJECTED, dino=replace(advice, filtered=True)
            )
        return ValidationResult(ValidationStatus.UNVALIDATED, dino=advice)
