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
        top = [candidate.name for candidate in individual.candidates[:3]]
        name = f"{' / '.join(top)}?"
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


def _near_any_box(
    cow_box: tuple[int, int, int, int],
    targets: Sequence[BoundingBox],
    width: int,
    height: int,
) -> bool:
    """Whether `cow_box` overlaps or lies close to any target YOLO box."""
    cx1, cy1, cx2, cy2 = cow_box
    margin_x = round(width * 0.10)
    margin_y = round(height * 0.10)
    for target in targets:
        tw = max(1, target.x2 - target.x1)
        th = max(1, target.y2 - target.y1)
        pad_x = max(margin_x, round(tw * 0.6))
        pad_y = max(margin_y, round(th * 0.6))
        if (
            cx2 >= target.x1 - pad_x
            and cx1 <= target.x2 + pad_x
            and cy2 >= target.y1 - pad_y
            and cy1 <= target.y2 + pad_y
        ):
            return True
    return False


def _box_distance_sq(
    cow_box: tuple[int, int, int, int],
    targets: Sequence[BoundingBox],
) -> float:
    ccx = (cow_box[0] + cow_box[2]) / 2.0
    ccy = (cow_box[1] + cow_box[3]) / 2.0
    return min(
        (ccx - (t.x1 + t.x2) / 2.0) ** 2 + (ccy - (t.y1 + t.y2) / 2.0) ** 2
        for t in targets
    )


def _draw_id_balloon(
    image: Image,
    cow_box: tuple[int, int, int, int],
    text: str,
    *,
    recognised: bool,
    placed: list[tuple[int, int, int, int]],
) -> None:
    """Draw a rounded-pill ID balloon that never overlaps YOLO boxes or other
    balloons, connected by a clean leader line to the centre of the cow."""
    height, width = image.shape[:2]
    cx1, cy1, cx2, cy2 = cow_box
    cow_cx = (cx1 + cx2) // 2
    cow_cy = (cy1 + cy2) // 2
    scale = max(0.45, min(1.35, min(width, height) / 950.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, 0.72 * scale)
    thickness = max(1, round(1.8 * scale))
    display = text[:-1] if (not recognised and text.endswith("?")) else text
    (tw, th), _ = cv2.getTextSize(display, font, font_scale, thickness)
    pad_x = max(5, round(10 * scale))
    pad_y = max(4, round(7 * scale))
    badge_w = max(th + 6, round(26 * scale))
    radius = max(4, (th + 2 * pad_y) // 2)
    pill_h = 2 * radius
    left_w = tw + 2 * pad_x
    total_w = left_w + badge_w
    gap = max(8, round(14 * scale))

    def _clamp_box(x1: int, y1: int) -> tuple[int, int, int, int]:
        x1 = max(2, min(width - total_w - 2, x1))
        y1 = max(2, min(height - pill_h - 2, y1))
        return x1, y1, x1 + total_w, y1 + pill_h

    def _overlaps(box: tuple[int, int, int, int]) -> bool:
        ax1, ay1, ax2, ay2 = box
        return any(
            ax1 < ox2 and ax2 > ox1 and ay1 < oy2 and ay2 > oy1
            for ox1, oy1, ox2, oy2 in placed
        )

    # Candidate positions around the cow: prefer just above, then sides / shifted
    # rows / below, picking the closest clear spot that does not cover any YOLO box.
    step_y = pill_h + max(6, round(8 * scale))
    step_x = total_w // 2 + max(10, round(14 * scale))
    candidates = [
        _clamp_box(cow_cx - total_w // 2, cy1 - pill_h - gap),
        _clamp_box(cow_cx - total_w // 2, cy1 + 2),
        _clamp_box(cow_cx - total_w // 2 - step_x, cy1 - pill_h - gap),
        _clamp_box(cow_cx - total_w // 2 + step_x, cy1 - pill_h - gap),
        _clamp_box(cx1 - total_w - gap, cow_cy - pill_h // 2),
        _clamp_box(cx2 + gap, cow_cy - pill_h // 2),
        _clamp_box(cow_cx - total_w // 2, cy1 - pill_h - gap - step_y),
        _clamp_box(cow_cx - total_w // 2 - step_x, cy1 - pill_h - gap - step_y),
        _clamp_box(cow_cx - total_w // 2 + step_x, cy1 - pill_h - gap - step_y),
        _clamp_box(cow_cx - total_w // 2, cy2 + gap),
        _clamp_box(cow_cx - total_w // 2 - step_x, cy2 + gap),
        _clamp_box(cow_cx - total_w // 2 + step_x, cy2 + gap),
        _clamp_box(cx1 - total_w - gap, cy1 - pill_h - gap),
        _clamp_box(cx2 + gap, cy1 - pill_h - gap),
        _clamp_box(cow_cx - total_w // 2, cy1 - pill_h - gap - 2 * step_y),
    ]
    chosen = next((cand for cand in candidates if not _overlaps(cand)), candidates[0])
    bx1, by1, bx2, by2 = chosen
    placed.append((bx1 - 4, by1 - 4, bx2 + 4, by2 + 4))

    # Colours in BGR: Tailwind blue-600 (#2563EB) vs amber-400 (#FBBF24)
    badge_color = (235, 99, 37) if recognised else (36, 191, 251)
    cy = by1 + radius
    split_x = max(bx1 + radius, min(bx2 - radius, bx1 + left_w))

    # Clean leader line from nearest point on the pill to the centre of the cow
    # (only when image is large enough that a leader line looks crisp).
    if min(width, height) >= 240:
        start_x = max(bx1 + radius, min(bx2 - radius, cow_cx))
        start_y = by2 if cow_cy >= by2 else (by1 if cow_cy <= by1 else cy)
        if (cow_cx - start_x) ** 2 + (cow_cy - start_y) ** 2 >= (10 * scale) ** 2:
            line_layer = image.copy()
            lw = max(1, round(1.8 * scale))
            # Subtle dark halo + crisp white line so it reads on both bright and dark fur
            cv2.line(
                line_layer,
                (start_x, start_y),
                (cow_cx, cow_cy),
                (20, 20, 20),
                lw + 2,
                cv2.LINE_AA,
            )
            cv2.line(
                line_layer,
                (start_x, start_y),
                (cow_cx, cow_cy),
                (255, 255, 255),
                lw,
                cv2.LINE_AA,
            )
            dot_r = max(3, round(4.5 * scale))
            cv2.circle(
                line_layer, (cow_cx, cow_cy), dot_r + 1, (255, 255, 255), -1, cv2.LINE_AA
            )
            cv2.circle(
                line_layer, (cow_cx, cow_cy), dot_r - 1, badge_color, -1, cv2.LINE_AA
            )
            cv2.addWeighted(line_layer, 0.85, image, 0.15, 0.0, dst=image)

    # Soft drop shadow behind capsule
    shadow = image.copy()
    sh_y = min(height - radius - 1, cy + max(2, round(2.5 * scale)))
    cv2.circle(shadow, (bx1 + radius, sh_y), radius, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(shadow, (bx2 - radius, sh_y), radius, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.rectangle(
        shadow,
        (bx1 + radius, sh_y - radius),
        (bx2 - radius, sh_y + radius),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(shadow, 0.28, image, 0.72, 0.0, dst=image)

    overlay = image.copy()

    # Rounded-full capsule: coloured right cap first, then white left half so the
    # vertical seam at `split_x` is razor-straight while both outer ends are round.
    cv2.circle(overlay, (bx2 - radius, cy), radius, badge_color, -1, cv2.LINE_AA)
    if bx2 - radius > split_x:
        cv2.rectangle(overlay, (split_x, by1), (bx2 - radius, by2), badge_color, -1)
    cv2.circle(overlay, (bx1 + radius, cy), radius, (255, 255, 255), -1, cv2.LINE_AA)
    if split_x > bx1 + radius:
        cv2.rectangle(overlay, (bx1 + radius, by1), (split_x, by2), (255, 255, 255), -1)

    # Blend slightly translucent so cow details remain visible behind the pill
    cv2.addWeighted(overlay, 0.92, image, 0.08, 0.0, dst=image)

    # Crisp dark number text on white pill
    text_y = by1 + (2 * radius + th) // 2
    cv2.putText(
        image,
        display,
        (bx1 + pad_x, text_y),
        font,
        font_scale,
        (30, 30, 30),
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )

    # Right badge glyph: white checkmark for recognised, dark `?` for uncertain
    mid_x = split_x + (bx2 - split_x) // 2
    mid_y = cy
    if recognised:
        r = max(3, round(5 * scale))
        p1 = (mid_x - r, mid_y)
        p2 = (mid_x - r // 3, mid_y + r)
        p3 = (mid_x + r + 1, mid_y - r)
        cv2.line(image, p1, p2, (255, 255, 255), thickness + 1, cv2.LINE_AA)
        cv2.line(image, p2, p3, (255, 255, 255), thickness + 1, cv2.LINE_AA)
    else:
        (qw, qh), _ = cv2.getTextSize("?", font, font_scale, thickness)
        cv2.putText(
            image,
            "?",
            (mid_x - qw // 2, mid_y + qh // 2),
            font,
            font_scale,
            (25, 25, 25),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )


def draw_boxes(
    observation: Observation,
    boxes: Sequence[BoundingBox] | None = None,
    individuals: Sequence[Individual] = (),
    extra_boxes: Sequence[BoundingBox] = (),
) -> Image:
    boxes = observation.boxes if boxes is None else boxes
    box_by_track = {
        box.track_id: (box.x1, box.y1, box.x2, box.y2)
        for box in boxes
        if box.track_id is not None
    }
    has_named = any(
        (individual.place is not None or individual.track_id in box_by_track)
        and _named(individual)
        for individual in individuals
    )
    if not boxes and not extra_boxes and not has_named:
        return observation_image(observation)

    image = (
        observation.image.copy()
        if observation.image is not None
        else observation_image(observation).copy()
    )
    height, width = image.shape[:2]

    # When YOLO verifier `extra_boxes` are present (two-stage DINOv2 + YOLO),
    # draw only the YOLO detection box (no bulky full-cow box) plus ID balloons
    # for the cow(s) near that YOLO box.
    if extra_boxes:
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
                fill_alpha=0.16,
                border_alpha=0.88,
                pill_alpha=0.78,
                label_position="bottom",
            )
    else:
        for box in boxes:
            x1, y1 = max(0, box.x1), max(0, box.y1)
            x2, y2 = min(width - 1, box.x2), min(height - 1, box.y2)
            if x2 <= x1 or y2 <= y1:
                continue
            if box.label is not None and box.confidence is not None:
                label = f"{box.label} {box.confidence:.0%}"
            else:
                label = ""
            _draw_translucent_box(
                image,
                x1,
                y1,
                x2,
                y2,
                label,
                color=(255, 0, 0),
                fill_alpha=0.14,
                border_alpha=1.0,
                pill_alpha=0.72,
                label_position="top",
            )

    # Resolve pixel bounding boxes for each named/candidate individual.
    cow_items: list[tuple[tuple[int, int, int, int], str, bool]] = []
    for individual in individuals:
        label = _named(individual)
        if not label:
            continue
        if individual.place is not None:
            left, top, right, bottom = individual.place
            cow_box = (
                max(0, round(left * width)),
                max(0, round(top * height)),
                min(width - 1, round(right * width)),
                min(height - 1, round(bottom * height)),
            )
        elif individual.track_id in box_by_track:
            bx1, by1, bx2, by2 = box_by_track[individual.track_id]
            cow_box = (
                max(0, bx1),
                max(0, by1),
                min(width - 1, bx2),
                min(height - 1, by2),
            )
        else:
            continue
        if cow_box[2] > cow_box[0] and cow_box[3] > cow_box[1]:
            cow_items.append((cow_box, label, individual.name is not None))

    if extra_boxes and cow_items:
        nearby = [
            item
            for item in cow_items
            if _near_any_box(item[0], extra_boxes, width, height)
        ]
        cow_items = (
            nearby
            if nearby
            else [min(cow_items, key=lambda item: _box_distance_sq(item[0], extra_boxes))]
        )

    # Reserve all YOLO verifier boxes (including their bottom label pill) so ID
    # balloons never overlap the YOLO detection box.
    placed: list[tuple[int, int, int, int]] = []
    if extra_boxes:
        label_pad = max(24, round(0.035 * height))
        for box in extra_boxes:
            placed.append(
                (
                    max(0, box.x1 - 6),
                    max(0, box.y1 - 6),
                    min(width - 1, box.x2 + 6),
                    min(height - 1, box.y2 + label_pad),
                )
            )
    for cow_box, label, recognised in sorted(cow_items, key=lambda item: item[0][1]):
        _draw_id_balloon(
            image,
            cow_box,
            label,
            recognised=recognised,
            placed=placed,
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
