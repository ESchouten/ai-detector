"""Image cropping, outline masking, monochrome detection, and IR brightening."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.records import SightingRecord
from aidetector.adapters.media.images import observation_image
from aidetector.application.ports import IdentificationUnavailable
from aidetector.domain.models import BoundingBox, Observation

Image = NDArray[np.uint8]
Outline = tuple[tuple[int, int], ...]

# Smaller pictures carry too little coat for an embedding.
SIDE_MIN = 48
# Kept pictures are shrunk to this longest side; embedding models take less.
SIDE_MAX = 512
EDGE = 2
COVERED = 0.25
# Outside an outline is painted this grey for the model, as in the pictures the
# models were tested on; people see the pictures whole, with the outline drawn.
BACKGROUND = 127
# Pixels a saved outline may stray from the segmentation's.
OUTLINE_TOLERANCE = 1.0
# Monochrome infrared frames carry zero colour (allowing small JPEG rounding).
# Dark infrared foregrounds are brightened by multiplicative gain so black coats
# stay black while dim white coats separate from the grey background.
MONOCHROME_DIFF = 2
IR_PERCENTILE = 95
IR_DARK_MAX = 180.0
IR_TARGET = 210.0
IR_FLOOR = 30.0
IR_GAIN_MAX = 3.0


@dataclass(frozen=True)
class Seen:
    """One cut-out picture of a track with its outline and optional embedding."""

    area: int
    moment: datetime
    picture: Image
    outline: Outline
    vector: NDArray[np.float32] | None = None
    # Nothing was in the way: it shows the individual well enough to keep.
    clear: bool = True


@dataclass(frozen=True)
class Sighting:
    """A saved sighting's ID, embeddings, modality, and whole-picture flag."""

    id: str
    vectors: NDArray[np.float32]
    monochrome: bool = False
    whole: bool = True


def is_usable_vector(vector: NDArray[np.floating]) -> bool:
    return bool(np.isfinite(vector).all() and float(np.linalg.norm(vector)) > 0.0)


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
    """A 3-channel greyscale copy of a BGR picture, preserving grey background."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return np.asarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), np.uint8)


def ir_gain(picture: Image, mask: Image | None) -> Image:
    """Brighten a dark monochrome infrared crop inside `mask` with a
    multiplicative gain so black coats remain dark while dim white coats lift
    above the grey mask background."""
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
    in the box do not count towards this individual, and dark monochrome
    infrared foregrounds brightened by multiplicative gain."""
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


def covered(box: BoundingBox, others: Sequence[BoundingBox]) -> bool:
    area = (box.x2 - box.x1) * (box.y2 - box.y1)
    for other in others:
        if other is box:
            continue
        width = min(box.x2, other.x2) - max(box.x1, other.x1)
        height = min(box.y2, other.y2) - max(box.y1, other.y1)
        if width > 0 and height > 0 and width * height > COVERED * area:
            return True
    return False


def overlaps_any(box: BoundingBox, others: Sequence[BoundingBox]) -> bool:
    for other in others:
        if other is box:
            continue
        if min(box.x2, other.x2) > max(box.x1, other.x1) and min(
            box.y2, other.y2
        ) > max(box.y1, other.y1):
            return True
    return False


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
    area = np.zeros((height, width), np.uint8)
    for other in overlapping:
        if other.outline:
            points = np.asarray(other.outline, np.int32) - (box.x1, box.y1)
            cv2.drawContours(area, [points], -1, 1, cv2.FILLED)
        else:
            cv2.rectangle(
                area,
                (other.x1 - box.x1, other.y1 - box.y1),
                (other.x2 - box.x1, other.y2 - box.y1),
                1,
                cv2.FILLED,
            )
    return float(np.count_nonzero(area)) / area.size


def is_clear_outline(observation: Observation, box: BoundingBox) -> bool:
    """Whether `box` lies strictly inside frame edges and has at most `COVERED`
    of its area under other boxes' outlines (avoiding starving oblique
    neighbours whose boxes overlap before their bodies do)."""
    frame_height, frame_width = observation_image(observation).shape[:2]
    if (
        box.x1 <= EDGE
        or box.y1 <= EDGE
        or box.x2 >= frame_width - EDGE
        or box.y2 >= frame_height - EDGE
    ):
        return False
    if not overlaps_any(box, observation.boxes):
        return True
    return under(box, observation.boxes) <= COVERED


def cut(image: Image, box: BoundingBox) -> tuple[Image, Outline]:
    """The box's pixels, and the outline within them when a segmentation model
    gave one."""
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
        return crop, ()
    points = np.rint((np.asarray(box.outline) - (left, top)) * scale).astype(np.int32)
    simple = cv2.approxPolyDP(points, OUTLINE_TOLERANCE, closed=True).reshape(-1, 2)
    return crop, tuple((int(x), int(y)) for x, y in simple)


def raw_pictures(folder: Path, record: SightingRecord) -> list[Image]:
    images: list[Image] = []
    for index in range(1, record.crops + 1):
        image = cv2.imread(str(folder / f"crop-{index}.jpg"))
        if image is None:
            raise IdentificationUnavailable(
                f"Pictures of sighting {record.id} cannot be read"
            )
        images.append(np.asarray(image, np.uint8))
    return images


def model_pictures(folder: Path, record: SightingRecord) -> list[Image]:
    """A saved sighting's pictures as the models see them."""
    images = raw_pictures(folder, record)
    outlines = record.outlines or [[]] * record.crops
    return [
        masked(image, outline) for image, outline in zip(images, outlines, strict=True)
    ]
