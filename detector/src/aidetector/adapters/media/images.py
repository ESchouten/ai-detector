"""Resize, annotate, crop, and encode observation images."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from aidetector.adapters.media import MediaError
from aidetector.adapters.media.annotation import Sides, Tag, annotate
from aidetector.domain.models import (
    BoundingBox,
    Individual,
    Observation,
    Pixels,
    place_at,
)

_ASPECT_RATIO = 16 / 9
EVENT_FRAME_JPEG_QUALITY = 85


def even_width(value: int) -> int:
    return max(2, value // 2 * 2)


def shrink_image(image: Pixels, width_max: int) -> Pixels:
    height, width = image.shape[:2]
    width_max = even_width(width_max)
    if width <= width_max:
        return image
    size = (width_max, even_width(round(height * width_max / width)))
    # Halving averages each four pixels and takes a fraction of the time of
    # averaging at any other ratio, which a camera cannot spare for every
    # picture; what is left to shrink after it is less than half.
    while width >= 2 * width_max and width % 2 == 0 and height % 2 == 0:
        width, height = width // 2, height // 2
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    if (width, height) == size:
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def encode_jpeg(image: Pixels, quality: int = 95) -> bytes:
    return _encoded(image, "JPEG", cv2.IMWRITE_JPEG_QUALITY, quality)


def encode_webp(image: Pixels, quality: int = 80) -> bytes:
    """A picture that can be see-through in places, unlike a JPEG."""
    return _encoded(image, "WebP", cv2.IMWRITE_WEBP_QUALITY, quality)


def _encoded(image: Pixels, kind: str, setting: int, quality: int) -> bytes:
    try:
        success, encoded = cv2.imencode(f".{kind.lower()}", image, (setting, quality))
    except cv2.error as error:
        raise MediaError(f"{kind} encoding failed") from error
    if not success:
        raise MediaError(f"{kind} encoding failed")
    return encoded.tobytes()


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> Pixels | None:
    """A picture file, or nothing when it cannot be read. OpenCV's own reading
    cannot open a path with a letter such as é on Windows."""
    try:
        data = path.read_bytes()
        picture = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    except (OSError, cv2.error):
        return None
    return None if picture is None else np.asarray(picture, np.uint8)


def decode_jpeg(data: bytes) -> Pixels:
    buffer = np.frombuffer(data, dtype=np.uint8)
    try:
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise MediaError("JPEG decoding failed") from error
    if decoded is None:
        raise MediaError("JPEG decoding failed")
    return decoded


def observation_image(observation: Observation) -> Pixels:
    if observation.image is not None:
        return observation.image
    if observation.encoded_image is not None:
        return decode_jpeg(observation.encoded_image())
    raise MediaError("Observation has no image data")


Region = tuple[int, int, int, int]
"""The part of a picture to show: its left, top, right and bottom in pixels."""


def _shown(box: BoundingBox, region: Region) -> BoundingBox | None:
    """A box as it falls in the part shown, if any of it does."""
    left, top, right, bottom = region
    x1, y1 = max(box.x1, left) - left, max(box.y1, top) - top
    x2, y2 = min(box.x2, right - 1) - left, min(box.y2, bottom - 1) - top
    if x2 <= x1 or y2 <= y1:
        return None
    return replace(box, x1=x1, y1=y1, x2=x2, y2=y2)


def _tag(
    individual: Individual, observation: Observation, region: Region
) -> Tag | None:
    """An individual's name, or the names it resembles, where it was then in
    the part shown, if it has any of those and its middle is in that part."""
    place = place_at(individual.places, observation.date)
    if place is None or not individual.names:
        return None
    height, width = observation_image(observation).shape[:2]
    left, top, right, bottom = region
    x1, y1, x2, y2 = (
        round(at * size)
        for at, size in zip(place, (width, height, width, height), strict=True)
    )
    if not (left <= (x1 + x2) / 2 < right and top <= (y1 + y2) / 2 < bottom):
        return None
    around = (
        max(x1, left) - left,
        max(y1, top) - top,
        min(x2, right) - left,
        min(y2, bottom) - top,
    )
    return Tag(around, " / ".join(individual.names), individual.recognised)


def draw_boxes(
    observation: Observation,
    boxes: Sequence[BoundingBox] | None = None,
    individuals: Sequence[Individual] = (),
    region: Region | None = None,
    sides: Sides | None = None,
) -> Pixels:
    """The picture, or the part of it that `region` names, with the boxes and
    with each individual's name beside where it was then. `sides` are for the
    pictures of a video, one after the other."""
    image = observation_image(observation)
    if region is None:
        region = (0, 0, image.shape[1], image.shape[0])
    else:
        image = image[region[1] : region[3], region[0] : region[2]]
    tags = [
        tag
        for individual in individuals
        if (tag := _tag(individual, observation, region)) is not None
    ]
    shown = [
        placed
        for box in (observation.boxes if boxes is None else boxes)
        if (placed := _shown(box, region)) is not None
    ]
    if not shown and not tags:
        return image
    image = image.copy()
    annotate(image, shown, tags, {} if sides is None else sides)
    return image


def _centered_range(center: float, size: int, limit: int) -> tuple[int, int]:
    size = max(1, min(size, limit))
    start = max(0, min(round(center - size / 2), limit - size))
    return start, start + size


def crop_observation(
    observation: Observation,
    region: BoundingBox | None = None,
    padding: float = 0.1,
    plot: bool = True,
    plot_boxes: Sequence[BoundingBox] | None = None,
    individuals: Sequence[Individual] = (),
    sides: Sides | None = None,
) -> Pixels | None:
    region = region or observation.enclosing_box
    if region is None:
        return None
    image = observation_image(observation)
    height, width = image.shape[:2]
    pad_x = round(max(1, region.x2 - region.x1) * padding)
    pad_y = round(max(1, region.y2 - region.y1) * padding)
    x1, y1 = max(0, region.x1 - pad_x), max(0, region.y1 - pad_y)
    x2, y2 = min(width, region.x2 + pad_x), min(height, region.y2 + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    target_width, target_height = x2 - x1, y2 - y1
    if target_width / target_height < _ASPECT_RATIO:
        target_width = round(target_height * _ASPECT_RATIO)
    else:
        target_height = round(target_width / _ASPECT_RATIO)
    # Clamp each dimension independently: fitting the preferred aspect ratio
    # must not cut away part of the detection when the image is too narrow.
    x1, x2 = _centered_range((x1 + x2) / 2, target_width, width)
    y1, y2 = _centered_range((y1 + y2) / 2, target_height, height)
    if not plot:
        return image[y1:y2, x1:x2]
    # Drawn on the part itself, so that names are as large in every picture sent.
    return draw_boxes(observation, plot_boxes, individuals, (x1, y1, x2, y2), sides)


def compress_jpeg(image: Pixels, max_bytes: int) -> bytes:
    for quality in range(90, 9, -10):
        encoded = encode_jpeg(image, quality)
        if len(encoded) <= max_bytes:
            return encoded
    original_height, original_width = image.shape[:2]
    for percent in range(90, 9, -10):
        resized = cv2.resize(
            image,
            (
                max(1, original_width * percent // 100),
                max(1, original_height * percent // 100),
            ),
            interpolation=cv2.INTER_AREA,
        )
        encoded = encode_jpeg(resized, 10)
        if len(encoded) <= max_bytes:
            return encoded
    raise MediaError("JPEG cannot fit the configured size limit")
