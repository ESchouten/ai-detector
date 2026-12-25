"""Cut an individual out of a picture, and show it to the models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.media.images import observation_image
from aidetector.configuration.individuals import VisitConfig
from aidetector.domain.models import BoundingBox, Observation, Pixels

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
    picture: Pixels
    outline: Outline
    area: int
    # As the model that recognises sees it, once it has.
    vector: NDArray[np.float32] | None = None

    @cached_property
    def infrared(self) -> bool:
        return is_monochrome(self.picture)


def _channel_diff_exceeds(picture: Pixels, limit: int) -> bool:
    b, g, r = cv2.split(picture)
    if cv2.minMaxLoc(cv2.absdiff(b, g))[1] > limit:
        return True
    return cv2.minMaxLoc(cv2.absdiff(g, r))[1] > limit


def is_monochrome(picture: Pixels) -> bool:
    """Whether a BGR picture carries no colour, such as night infrared."""
    if picture.size == 0 or picture.ndim != 3:
        return True
    # Coarse strided check rejects colour pictures in microseconds without
    # splitting the full frame; SIMD cv2.absdiff confirms monochrome frames.
    if picture.shape[0] >= 32 and picture.shape[1] >= 32:
        sample = picture[::16, ::16]
        b, g, r = sample[:, :, 0], sample[:, :, 1], sample[:, :, 2]
        if (
            int((np.maximum(b, g) - np.minimum(b, g)).max()) > MONOCHROME_DIFF
            or int((np.maximum(g, r) - np.minimum(g, r)).max()) > MONOCHROME_DIFF
        ):
            return False
    return not _channel_diff_exceeds(picture, MONOCHROME_DIFF)


def to_gray(picture: Pixels) -> Pixels:
    """A BGR picture without its colour."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return np.asarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), np.uint8)


def _uint8_percentile(pixels: NDArray[np.uint8], percentile: float) -> float:
    """Exact linear-interpolated percentile on uint8 values via a 256-bin histogram."""
    count = pixels.size
    counts = np.bincount(pixels.ravel(), minlength=256)
    cumsum = np.cumsum(counts)
    position = (percentile / 100.0) * (count - 1)
    low = int(position)
    high = min(low + 1, count - 1)
    v_low = int(np.searchsorted(cumsum, low + 1))
    if high == low:
        return float(v_low)
    v_high = int(np.searchsorted(cumsum, high + 1))
    return v_low + (position - low) * (v_high - v_low)


def ir_gain(picture: Pixels, mask: Pixels | None) -> Pixels:
    """Brighten a dark infrared picture by what is inside `mask`."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    pixels = gray if mask is None else gray[mask > 0]
    if pixels.size == 0:
        return picture
    p95 = _uint8_percentile(pixels, IR_PERCENTILE)
    if p95 >= IR_DARK_MAX:
        return picture
    gain = min(IR_GAIN_MAX, IR_TARGET / max(p95, IR_FLOOR))
    lut = np.clip(np.arange(256, dtype=np.float32) * gain, 0, 255).astype(np.uint8)
    lifted = cv2.LUT(gray, lut)
    return np.asarray(cv2.cvtColor(lifted, cv2.COLOR_GRAY2BGR), np.uint8)


def masked(
    picture: Pixels,
    outline: Sequence[Sequence[int]],
    *,
    infrared: bool | None = None,
) -> Pixels:
    """What the model sees: everything outside the outline grey, so neighbours
    in the box do not count towards this individual, and one in infrared light
    not too dark."""
    inside: Pixels | None = None
    if outline:
        inside = np.zeros(picture.shape[:2], np.uint8)
        cv2.drawContours(inside, [np.asarray(outline, np.int32)], -1, 255, cv2.FILLED)
    if is_monochrome(picture) if infrared is None else infrared:
        picture = ir_gain(picture, inside)
    if inside is None:
        return picture
    result = picture.copy()
    result[inside == 0] = BACKGROUND
    return result


def padded(picture: Pixels) -> Pixels:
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


def under(
    box: BoundingBox,
    others: Sequence[BoundingBox],
    *,
    limit: float | None = None,
) -> float:
    """The share of the box that lies inside the others' outlines: what of
    the picture another fills. One without an outline counts with its box.
    Boxes lie over each other long before the individuals in them do."""
    bx1, by1, bx2, by2 = box.x1, box.y1, box.x2, box.y2
    width = bx2 - bx1
    height = by2 - by1
    if width <= 0 or height <= 0:
        return 0.0
    overlapping: list[BoundingBox] = []
    upper_bound = 0
    for other in others:
        if (
            other is not box
            and other.x2 + 1 >= bx1
            and other.x1 - 1 < bx2
            and other.y2 + 1 >= by1
            and other.y1 - 1 < by2
        ):
            overlapping.append(other)
            if limit is not None:
                ix = min(bx2, other.x2 + 1) - max(bx1, other.x1 - 1)
                iy = min(by2, other.y2 + 1) - max(by1, other.y1 - 1)
                if ix > 0 and iy > 0:
                    upper_bound += ix * iy
    if not overlapping:
        return 0.0
    total = width * height
    if limit is not None and upper_bound <= limit * total:
        return upper_bound / total
    filled = np.zeros((height, width), np.uint8)
    for other in overlapping:
        if other.outline:
            points = np.asarray(other.outline, np.int32) - (bx1, by1)
            cv2.drawContours(filled, [points], -1, 1, cv2.FILLED)
        else:
            cv2.rectangle(
                filled,
                (other.x1 - bx1, other.y1 - by1),
                (other.x2 - bx1, other.y2 - by1),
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
    if under(box, observation.boxes, limit=rules.covered_max) > rules.covered_max:
        return "partly under another"
    return None


def shrunk(picture: Pixels) -> tuple[Pixels, float]:
    """A picture no larger than those that are kept, and its scale."""
    height, width = picture.shape[:2]
    scale = min(1.0, SIDE_MAX / max(height, width))
    if scale < 1:
        size = max(1, round(width * scale)), max(1, round(height * scale))
        picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    return picture, scale


def cut(observation: Observation, box: BoundingBox) -> Seen:
    """The box's pixels, and the outline within them when a segmentation model
    gave one."""
    image = observation_image(observation)
    height, width = image.shape[:2]
    top, left = max(0, box.y1), max(0, box.x1)
    crop = image[top : min(height, box.y2), left : min(width, box.x2)].copy()
    crop, scale = shrunk(crop)
    if not box.outline:
        return Seen(observation.date, crop, (), area(box))
    points = np.rint((np.asarray(box.outline) - (left, top)) * scale).astype(np.int32)
    simple = cv2.approxPolyDP(points, OUTLINE_TOLERANCE, closed=True).reshape(-1, 2)
    outline = tuple((int(x), int(y)) for x, y in simple)
    return Seen(observation.date, crop, outline, area(box))
