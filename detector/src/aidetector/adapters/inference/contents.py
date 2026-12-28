"""Count only the boxes in which another model finds enough, such as two cows in
that of a mounting."""

from collections.abc import Collection, Generator, Iterable
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast

import cv2
import numpy as np
from ultralytics.engine.results import Results

from aidetector.adapters.inference.loading import LoadedModel, open_model
from aidetector.adapters.inference.runtime import Runtime
from aidetector.adapters.inference.yolo import (
    SDK_SETTINGS,
    map_observations,
    resolve_classes,
)
from aidetector.application.ports import (
    Frames,
    ObjectDetector,
    ReportStatus,
    ignore_status,
)
from aidetector.configuration.detectors import ContainsConfig
from aidetector.domain.models import BoundingBox, Observation, Pixels

# How much of the smaller of two outlines in a box lies in the other when they are of
# one object that was found twice.
SAME_OBJECT = 0.5


class ContentsDetector:
    """What `detector` finds, without the boxes that hold too little. Those of the
    classes in `followed` start no events and stay."""

    def __init__(
        self,
        detector: ObjectDetector,
        model: LoadedModel,
        config: ContainsConfig,
        followed: Collection[str] = (),
    ):
        self.detector = detector
        self.model = model
        self.config = config
        self.followed = followed
        self.classes = resolve_classes(model.names, config.confidence)
        self._arguments: dict[str, Any] = {
            "conf": min(threshold for _, threshold in self.classes.values()),
            "classes": list(self.classes),
            "imgsz": config.imgsz,
            "rect": True,
            "verbose": False,
            **SDK_SETTINGS,
        }

    def detect(self, frames: Frames) -> dict[str, tuple[Observation, ...]]:
        observations = self.detector.detect(frames)
        cameras = tuple(observations)
        images = [frames[camera][-1].image for camera in cameras]
        # Asked for every picture: a model that is opened per shape is then ready
        # before the first box.
        for model, indices in self.model.by_shape(images):
            asked = [
                index
                for index in indices
                if any(map(self._checked, observations[cameras[index]][-1].boxes))
            ]
            if not asked:
                continue
            found = model.predict(
                source=[images[index] for index in asked],
                batch=len(asked),
                **self._arguments,
            )
            for index, result in zip(asked, cast(list[Results], found), strict=True):
                camera = cameras[index]
                [inside] = map_observations(
                    result,
                    frames[camera][-1:],
                    self.classes,
                    outlined=frozenset(name for name, _ in self.classes.values()),
                    # Only what has an ID gets its outline.
                    ids={position: position for position in range(len(result))},
                )
                observations[camera] = self._kept(observations[camera], inside)
        return observations

    def _checked(self, box: BoundingBox) -> bool:
        return box.label not in self.followed

    def _holds_enough(self, box: BoundingBox, found: Iterable[BoundingBox]) -> bool:
        parts: list[Pixels] = []
        for one in found:
            new = part(one, box)
            size = np.count_nonzero(new)
            if size and size >= self.config.share_min * new.size:
                twice = any(
                    np.count_nonzero(new & old)
                    >= SAME_OBJECT * min(size, np.count_nonzero(old))
                    for old in parts
                )
                if not twice:
                    parts.append(new)
        return len(parts) >= self.config.count_min

    def _kept(
        self, observations: tuple[Observation, ...], inside: Observation
    ) -> tuple[Observation, ...]:
        *context, latest = observations
        boxes = tuple(
            box
            for box in latest.boxes
            if not self._checked(box) or self._holds_enough(box, inside.boxes)
        )
        confidence = {
            name: max(scores)
            for name in latest.confidence
            if (scores := [box.confidence or 0 for box in boxes if box.label == name])
        }
        return (
            *(replace(observation, boxes=boxes) for observation in context),
            replace(latest, boxes=boxes, confidence=confidence),
        )


def part(one: BoundingBox, box: BoundingBox) -> Pixels:
    """Where in a box something is, by its outline."""
    inside: Pixels = np.zeros((box.y2 - box.y1, box.x2 - box.x1), np.uint8)
    if one.outline and inside.size:
        outline = np.asarray(one.outline, np.int32) - (box.x1, box.y1)
        cv2.drawContours(inside, [outline], -1, 1, cv2.FILLED)
    return inside


@contextmanager
def open_contents(
    detector: ObjectDetector,
    config: ContainsConfig,
    cameras: int,
    runtime: Runtime,
    report_status: ReportStatus = ignore_status,
    followed: Collection[str] = (),
) -> Generator[ContentsDetector]:
    """Prepare the model that looks inside the boxes of a detector and own it until
    shutdown."""
    with open_model(config, cameras, runtime, report_status) as model:
        yield ContentsDetector(detector, model, config, followed)
