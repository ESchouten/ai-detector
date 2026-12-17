"""Resize, annotate, crop, and encode observation images."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.media import MediaError
from aidetector.domain.models import BoundingBox, Individual, Observation

Image = NDArray[np.uint8]
_ASPECT_RATIO = 16 / 9
EVENT_FRAME_JPEG_QUALITY = 85


def even_width(value: int) -> int:
    return max(2, value // 2 * 2)


def shrink_image(image: Image, width_max: int) -> Image:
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


def encode_jpeg(image: Image, quality: int = 95) -> bytes:
    try:
        success, encoded = cv2.imencode(
            ".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, quality)
        )
    except cv2.error as error:
        raise MediaError("JPEG encoding failed") from error
    if not success:
        raise MediaError("JPEG encoding failed")
    return encoded.tobytes()


def _named(individual: Individual) -> str | None:
    """Who an individual is, or its likeliest name(s) as a question, in letters
    OpenCV can draw."""
    if individual.name is not None:
        name = individual.name
    elif individual.candidates:
        top = [candidate.name for candidate in individual.candidates[:2]]
        name = f"{'/'.join(top)}?"
    else:
        return None
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()


def decode_jpeg(data: bytes) -> Image:
    buffer = np.frombuffer(data, dtype=np.uint8)
    try:
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise MediaError("JPEG decoding failed") from error
    if decoded is None:
        raise MediaError("JPEG decoding failed")
    return decoded


def observation_image(observation: Observation) -> Image:
    if observation.image is not None:
        return observation.image
    if observation.encoded_image is not None:
        return decode_jpeg(observation.encoded_image)
    raise MediaError("Observation has no image data")


def _draw_translucent_box(
    image: Image,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    color: tuple[int, int, int],
    *,
    fill_alpha: float = 0.16,
    border_alpha: float = 0.80,
    pill_alpha: float = 0.72,
    label_position: str = "top",
) -> None:
    height, width = image.shape[:2]
    lw = max(2, round(0.002 * (height + width) / 2))

    # Translucent interior fill
    if fill_alpha > 0:
        roi = image[y1:y2, x1:x2]
        if roi.size > 0:
            tint = np.empty_like(roi)
            tint[:] = color
            cv2.addWeighted(tint, fill_alpha, roi, 1.0 - fill_alpha, 0.0, dst=roi)

    # Crisp border (solid when border_alpha >= 1.0, translucent otherwise)
    if border_alpha >= 1.0:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=lw, lineType=cv2.LINE_AA)
    else:
        border_layer = image.copy()
        cv2.rectangle(
            border_layer, (x1, y1), (x2, y2), color, thickness=lw, lineType=cv2.LINE_AA
        )
        cv2.addWeighted(
            border_layer, border_alpha, image, 1.0 - border_alpha, 0.0, dst=image
        )

    if not label:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    tf = max(1, lw - 1)
    font_scale = max(0.55, lw / 3.0)
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, tf)
    pad_x, pad_y = 6, 4
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    if label_position == "bottom":
        py1 = min(height - box_h, y2 - box_h) if (y2 + box_h > height) else y2
        py1 = max(0, py1)
    else:
        py1 = y1 - box_h if y1 - box_h >= 0 else y1
    px1 = max(0, min(width - box_w, x1))
    px2 = min(width, px1 + box_w)
    py2 = min(height, py1 + box_h)

    pill_roi = image[py1:py2, px1:px2]
    if pill_roi.size > 0:
        pill_bg = np.empty_like(pill_roi)
        pill_bg[:] = color
        cv2.addWeighted(pill_bg, pill_alpha, pill_roi, 1.0 - pill_alpha, 0.0, dst=pill_roi)
    cv2.putText(
        image,
        label,
        (px1 + pad_x, py1 + pad_y + th),
        font,
        font_scale,
        (255, 255, 255),
        thickness=tf,
        lineType=cv2.LINE_AA,
    )


def draw_boxes(
    observation: Observation,
    boxes: Sequence[BoundingBox] | None = None,
    individuals: Sequence[Individual] = (),
    extra_boxes: Sequence[BoundingBox] = (),
) -> Image:
    boxes = observation.boxes if boxes is None else boxes
    named = [
        (individual.place, label)
        for individual in individuals
        if individual.place is not None and (label := _named(individual))
    ]
    if not boxes and not extra_boxes and not named:
        return observation_image(observation)

    image = (
        observation.image.copy()
        if observation.image is not None
        else observation_image(observation).copy()
    )
    height, width = image.shape[:2]

    # 1. Primary detection boxes (translucent interior; when paired with verifier
    # `extra_boxes`, distinguish Stage-2 DINOv2 boxes in cyan from YOLO boxes in orange).
    by_track = {
        individual.track_id: label
        for individual in individuals
        if (label := _named(individual))
    }
    drawn_tracks: set[int] = set()
    two_layer = bool(extra_boxes)
    primary_color = (230, 170, 20) if two_layer else (255, 0, 0)
    primary_border_alpha = 0.80 if two_layer else 1.0
    for box in boxes:
        x1, y1 = max(0, box.x1), max(0, box.y1)
        x2, y2 = min(width - 1, box.x2), min(height - 1, box.y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if box.label is not None and box.confidence is not None:
            prefix = "DINO: " if two_layer and ":" not in box.label else ""
            label = f"{prefix}{box.label} {box.confidence:.0%}"
        else:
            label = ""
        if box.track_id is not None and box.track_id in by_track:
            cow_label = by_track[box.track_id]
            label = f"{label} | {cow_label}" if label else cow_label
            drawn_tracks.add(box.track_id)
        _draw_translucent_box(
            image,
            x1,
            y1,
            x2,
            y2,
            label,
            color=primary_color,
            fill_alpha=0.14,
            border_alpha=primary_border_alpha,
            pill_alpha=0.72,
            label_position="top",
        )

    # 2. YOLO verifier boxes (translucent warm orange/red)
    for box in extra_boxes:
        x1, y1 = max(0, box.x1), max(0, box.y1)
        x2, y2 = min(width - 1, box.x2), min(height - 1, box.y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if box.label is not None and box.confidence is not None:
            prefix = "" if ":" in box.label else "YOLO: "
            label = f"{prefix}{box.label} {box.confidence:.0%}"
        else:
            label = ""
        _draw_translucent_box(
            image,
            x1,
            y1,
            x2,
            y2,
            label,
            color=(30, 110, 255),
            fill_alpha=0.20,
            border_alpha=0.85,
            pill_alpha=0.78,
            label_position="bottom",
        )

    # 3. Recognised/suggested cow identities not already included in a detection box label
    remaining_named = [
        (individual.place, label)
        for individual in individuals
        if individual.track_id not in drawn_tracks
        and individual.place is not None
        and (label := _named(individual))
    ]
    for (left, top, right, bottom), label in remaining_named:
        x1, y1 = max(0, round(left * width)), max(0, round(top * height))
        x2 = min(width - 1, round(right * width))
        y2 = min(height - 1, round(bottom * height))
        if x2 > x1 and y2 > y1:
            _draw_translucent_box(
                image,
                x1,
                y1,
                x2,
                y2,
                label,
                color=(0, 195, 240),
                fill_alpha=0.10,
                border_alpha=0.78,
                pill_alpha=0.75,
                label_position="bottom",
            )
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
) -> Image | None:
    region = region or observation.enclosing_box
    if region is None:
        return None
    image = (
        draw_boxes(observation, plot_boxes) if plot else observation_image(observation)
    )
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
    return image[y1:y2, x1:x2]


def compress_jpeg(image: Image, max_bytes: int) -> bytes:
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
