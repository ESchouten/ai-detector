"""Cut an individual out of a picture, and show it to the models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.records import SightingRecord
from aidetector.adapters.media.images import observation_image
from aidetector.application.ports import IdentificationUnavailable
from aidetector.configuration import VisitConfig
from aidetector.domain.models import BoundingBox, Observation

Image = NDArray[np.uint8]
Outline = tuple[tuple[int, int], ...]

# The least pixels of a picture's shorter side.
SIDE_MIN = 48
# Kept pictures are shrunk to this longest side; embedding models take less.
SIDE_MAX = 512
# Pixels from the picture's edge within which a box touches it.
EDGE = 2
# Outside an outline is painted this grey for the model, as in the pictures the
# models were tested on; people see the pictures whole, with the outline drawn.
BACKGROUND = 127
# Pixels a saved outline may stray from the segmentation's.
OUTLINE_TOLERANCE = 1.0
# Pictures in infrared light carry no colour but for what JPEG rounds. The
# brighter pixels of a dark one are brought from their IR_PERCENTILE up to
# IR_TARGET, all by the same factor, so that a black coat stays black while a dim
# white one stands out from the grey background.
MONOCHROME_DIFF = 2
IR_PERCENTILE = 95
IR_DARK_MAX = 180.0
IR_TARGET = 210.0
IR_FLOOR = 30.0
IR_GAIN_MAX = 3.0


@dataclass(frozen=True)
class Seen:
    """An individual cut out of one picture."""

    moment: datetime
    picture: Image
    outline: Outline
    area: int
    # As the model that recognises sees it, once it has.
    vector: NDArray[np.float32] | None = None

    @cached_property
    def infrared(self) -> bool:
        return is_monochrome(self.picture)


def is_monochrome(picture: Image) -> bool:
    """Whether a BGR picture carries no colour, such as night infrared."""
    if picture.size == 0 or picture.ndim != 3:
        return True
    b, g, r = cv2.split(picture)
    return (
        int(cv2.absdiff(b, g).max()) <= MONOCHROME_DIFF
        and int(cv2.absdiff(g, r).max()) <= MONOCHROME_DIFF
    )


def to_gray(picture: Image) -> Image:
    """A BGR picture without its colour."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return np.asarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), np.uint8)


def ir_gain(picture: Image, mask: Image | None) -> Image:
    """Brighten a dark infrared picture by what is inside `mask`."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    pixels = gray if mask is None else gray[mask > 0]
    if pixels.size == 0:
        return picture
    p95 = float(np.percentile(pixels, IR_PERCENTILE))
    if p95 >= IR_DARK_MAX:
        return picture
    gain = min(IR_GAIN_MAX, IR_TARGET / max(p95, IR_FLOOR))
    lifted = np.clip(gray.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return np.asarray(cv2.cvtColor(lifted, cv2.COLOR_GRAY2BGR), np.uint8)


def masked(picture: Image, outline: Sequence[Sequence[int]]) -> Image:
    """What the model sees: everything outside the outline grey, so neighbours
    in the box do not count towards this individual, and one in infrared light
    not too dark."""
    inside: Image | None = None
    if outline:
        inside = np.zeros(picture.shape[:2], np.uint8)
        cv2.drawContours(inside, [np.asarray(outline, np.int32)], -1, 255, cv2.FILLED)
    if is_monochrome(picture):
        picture = ir_gain(picture, inside)
    if inside is None:
        return picture
    result = picture.copy()
    result[inside == 0] = BACKGROUND
    return result


def padded(picture: Image) -> Image:
    """A picture in a grey square, so the likeness model, which takes square
    pictures, sees the individual in its own proportions."""
    height, width = picture.shape[:2]
    side = max(height, width)
    square = np.full((side, side, 3), BACKGROUND, np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top : top + height, left : left + width] = picture
    return square


def area(box: BoundingBox) -> int:
    return (box.x2 - box.x1) * (box.y2 - box.y1)


def small(box: BoundingBox) -> bool:
    """Whether it carries too little coat for an embedding."""
    return min(box.x2 - box.x1, box.y2 - box.y1) < SIDE_MIN


def under(box: BoundingBox, others: Sequence[BoundingBox]) -> float:
    """The share of the box that lies inside the others' outlines: what of
    the picture another fills. One without an outline counts with its box.
    Boxes lie over each other long before the individuals in them do."""
    width = box.x2 - box.x1
    height = box.y2 - box.y1
    if width <= 0 or height <= 0:
        return 0.0
    overlapping = [
        other
        for other in others
        if other is not box
        and other.x2 + 1 >= box.x1
        and other.x1 - 1 < box.x2
        and other.y2 + 1 >= box.y1
        and other.y1 - 1 < box.y2
    ]
    if not overlapping:
        return 0.0
    filled = np.zeros((height, width), np.uint8)
    for other in overlapping:
        if other.outline:
            points = np.asarray(other.outline, np.int32) - (box.x1, box.y1)
            cv2.drawContours(filled, [points], -1, 1, cv2.FILLED)
        else:
            cv2.rectangle(
                filled,
                (other.x1 - box.x1, other.y1 - box.y1),
                (other.x2 - box.x1, other.y2 - box.y1),
                1,
                cv2.FILLED,
            )
    return float(np.count_nonzero(filled)) / filled.size


def edges(observation: Observation, box: BoundingBox) -> int:
    """How many edges of the picture the box touches."""
    height, width = observation_image(observation).shape[:2]
    return (
        (box.x1 <= EDGE)
        + (box.y1 <= EDGE)
        + (box.x2 >= width - EDGE)
        + (box.y2 >= height - EDGE)
    )


def hidden(
    observation: Observation, box: BoundingBox, rules: VisitConfig
) -> str | None:
    """What keeps a picture from showing the individual well, if anything. It
    may touch one edge with enough of the individual in view."""
    height, width = observation_image(observation).shape[:2]
    touched = edges(observation, box)
    if touched > 1:
        return "at two edges"
    share = area(box) / (width * height)
    if share < (rules.edge_area_min if touched else rules.area_min) or small(box):
        return "too small"
    if under(box, observation.boxes) > rules.covered_max:
        return "partly under another"
    return None


def cut(observation: Observation, box: BoundingBox) -> Seen:
    """The box's pixels, and the outline within them when a segmentation model
    gave one."""
    image = observation_image(observation)
    height, width = image.shape[:2]
    top, left = max(0, box.y1), max(0, box.x1)
    crop = image[top : min(height, box.y2), left : min(width, box.x2)].copy()
    scale = min(1.0, SIDE_MAX / max(crop.shape[:2]))
    if scale < 1:
        size = (
            max(1, round(crop.shape[1] * scale)),
            max(1, round(crop.shape[0] * scale)),
        )
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    if not box.outline:
        return Seen(observation.date, crop, (), area(box))
    points = np.rint((np.asarray(box.outline) - (left, top)) * scale).astype(np.int32)
    simple = cv2.approxPolyDP(points, OUTLINE_TOLERANCE, closed=True).reshape(-1, 2)
    outline = tuple((int(x), int(y)) for x, y in simple)
    return Seen(observation.date, crop, outline, area(box))


def kept_pictures(folder: Path, record: SightingRecord) -> list[Image]:
    """A saved sighting's pictures, whole."""
    images: list[Image] = []
    for index in range(1, record.crops + 1):
        image = cv2.imread(str(folder / f"crop-{index}.jpg"))
        if image is None:
            raise IdentificationUnavailable(
                f"Pictures of sighting {record.id} cannot be read"
            )
        images.append(np.asarray(image, np.uint8))
    return images


def shown(folder: Path, record: SightingRecord) -> list[Image]:
    """A saved sighting's pictures as the models see them."""
    images = kept_pictures(folder, record)
    outlines = record.outlines or [[]] * record.crops
    return [
        masked(image, outline) for image, outline in zip(images, outlines, strict=True)
    ]
