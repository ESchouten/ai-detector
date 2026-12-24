"""Draw detections and names on a picture as the app shows them live.

OpenCV draws the lines; Pillow draws what holds text, once per text and size,
with the Sofia Sans that comes with the detector, so the letters of a name show
whichever alphabet it is written in that the font has.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aidetector.domain.models import BoundingBox, Pixels

Colour = tuple[int, int, int]
_FONT = Path(__file__).with_name("SofiaSansCondensed-ExtraBold.ttf")
# Text is drawn this many times too large and shrunk, for smooth edges.
_SMOOTH = 4
# Red, green and blue, as the app names them.
BOX = (228, 104, 38)
WHITE = (255, 255, 255)
INK = (20, 20, 18)
YELLOW = (255, 196, 0)


@dataclass(frozen=True)
class Tag:
    """Who an animal in the picture is, or the names it resembles as a guess,
    and where its middle is."""

    at: tuple[int, int]
    text: str
    sure: bool


def sizes(width: int) -> tuple[int, int]:
    """How high a line of text is drawn, and how far a line reaches on either
    side of its middle, for a picture this wide."""
    height = max(18, round(width * 0.035))
    return height, max(1, round(height / 34))


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(_FONT), size)


def _sprite(layer: Image.Image) -> Pixels:
    """The drawing at its real size, as RGBA."""
    size = (layer.width // _SMOOTH, layer.height // _SMOOTH)
    return np.asarray(layer.resize(size, Image.Resampling.LANCZOS))


@lru_cache(maxsize=256)
def _ear_tag(text: str, sure: bool, height: int) -> Pixels:
    """A name beside the hole of an ear tag: on yellow with a check mark in the
    hole, or on white with a question mark in it while it is a guess. Its
    measures are in those of its letters, the same as in the app."""
    em = height * _SMOOTH / 1.37
    font = _font(round(em))
    size = (round(font.getlength(text) + 1.49 * em), height * _SMOOTH)
    layer = Image.new("RGBA", size)
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle(
        (0, 0, size[0] - 1, size[1] - 1),
        0.26 * em,
        fill=YELLOW if sure else WHITE,
        outline=None if sure else INK,
        width=round(0.09 * em),
    )
    x, middle, hole = 0.6 * em, size[1] / 2, 0.39 * em
    draw.ellipse((x - hole, middle - hole, x + hole, middle + hole), fill=INK)
    if sure:
        check = [(-0.18, 0.01), (-0.05, 0.14), (0.18, -0.13)]
        line = [(x + right * em, middle + down * em) for right, down in check]
        draw.line(line, YELLOW, round(0.11 * em), joint="curve")
        for end in line[::2]:
            draw.circle(end, 0.055 * em, YELLOW)
    else:
        mark = (x, middle + 0.35 * 0.72 * em)
        draw.text(mark, "?", WHITE, _font(round(0.72 * em)), anchor="ms")
    # Numbers have no part below their line, so they stand in the middle by
    # their own height.
    draw.text((1.09 * em, middle + 0.35 * em), text, INK, font, anchor="ls")
    return _sprite(layer)


@lru_cache(maxsize=256)
def _chip(text: str, height: int) -> Pixels:
    """What a box holds and how sure the detector is, in white on the box's
    colour and within the same thin dark line."""
    scale = height * _SMOOTH
    font = _font(round(height * 0.6) * _SMOOTH)
    pad = round(scale * 0.3)
    width = pad + round(font.getlength(text)) + pad
    layer = Image.new("RGBA", (width, scale))
    draw = ImageDraw.Draw(layer)
    draw.rectangle((0, 0, width - 1, scale - 1), BOX, INK, _SMOOTH)
    draw.text((pad, scale / 2), text, font=font, fill=WHITE, anchor="lm")
    return _sprite(layer)


def _paste(image: Pixels, sprite: Pixels, x: int, y: int) -> None:
    """Lay an RGBA sprite over a BGR picture; what falls outside is left out."""
    height, width = sprite.shape[:2]
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + width, image.shape[1]), min(y + height, image.shape[0])
    if right <= left or bottom <= top:
        return
    part = sprite[top - y : bottom - y, left - x : right - x].astype(np.float32)
    cover = part[..., 3:] / 255
    under = image[top:bottom, left:right]
    under[:] = np.rint(part[..., 2::-1] * cover + under * (1 - cover))


def _fill(image: Pixels, corners: tuple[int, int, int, int], colour: Colour) -> None:
    x1, y1, x2, y2 = corners
    cv2.rectangle(image, (x1, y1), (x2, y2), colour[::-1], -1)


def _frame(image: Pixels, box: BoundingBox, reach: int, colour: Colour) -> None:
    """The four sides of a box, reaching this far on either side of each."""
    left, top = box.x1 - reach, box.y1 - reach
    right, bottom = box.x2 + reach, box.y2 + reach
    _fill(image, (left, top, box.x1 + reach, bottom), colour)
    _fill(image, (box.x2 - reach, top, right, bottom), colour)
    _fill(image, (left, top, right, box.y1 + reach), colour)
    _fill(image, (left, box.y2 - reach, right, bottom), colour)


def draw_box(image: Pixels, box: BoundingBox) -> None:
    """A box in one colour within a thin dark line and, joined to it underneath,
    what it holds and, where it was measured, how sure the detector is. That
    stands above a box at the bottom of the picture."""
    height, reach = sizes(image.shape[1])
    _frame(image, box, reach + 1, INK)
    if box.label is not None:
        text = box.label
        if box.confidence is not None:
            text = f"{text} {box.confidence:.0%}"
        chip = _chip(text, round(height * 0.8))
        below = box.y2 - reach
        if below + chip.shape[0] > image.shape[0] and box.y1 >= chip.shape[0]:
            below = box.y1 + reach + 1 - chip.shape[0]
        left = min(box.x1 - reach - 1, image.shape[1] - chip.shape[1])
        _paste(image, chip, max(0, left), below)
    _frame(image, box, reach, BOX)


# Rounds in which tags that lie apart do so. A crowd without room for everybody
# stays as it is.
_ROUNDS = 200


def _apart(tags: Sequence[Pixels], middles: np.ndarray, picture: Pixels) -> np.ndarray:
    """The middles of the tags, on those of their animals or as little beside
    them as keeps the tags in the picture and from covering each other."""
    _, gap = sizes(picture.shape[1])
    half = np.array([(tag.shape[1] / 2, tag.shape[0] / 2) for tag in tags]) + gap
    size = np.array((picture.shape[1], picture.shape[0]))

    def within(at: np.ndarray, one: int) -> np.ndarray:
        return np.maximum(np.minimum(at, size - half[one]), half[one])

    places = np.array([within(at, one) for one, at in enumerate(middles)])
    for turn in range(_ROUNDS):
        moved = False
        for other, one in combinations(range(len(tags)), 2):
            way = places[one] - places[other]
            over = half[one] + half[other] - np.abs(way)
            if over.min() < 0.01:
                continue
            # The shortest way, mostly up or down. What does not fit above each
            # other goes beside.
            axis = 0 if over[0] < over[1] or turn > _ROUNDS / 2 else 1
            push = np.zeros(2)
            push[axis] = over[axis] if way[axis] >= 0 else -over[axis]
            # Both go half the way, or the other the rest of it at the side.
            before = places[one].copy()
            places[one] = within(before + push / 2, one)
            places[other] = within(places[other] + places[one] - before - push, other)
            moved = True
        if not moved:
            break
    return places


def draw_tags(image: Pixels, tags: Sequence[Tag]) -> None:
    """The ear tag of each animal on it, the nearest animal's, which is lowest
    in the picture, on top."""
    if not tags:
        return
    height = round(sizes(image.shape[1])[0] * 1.45)
    tags = sorted(tags, key=lambda tag: tag.at[1])
    drawn = [_ear_tag(tag.text, tag.sure, height) for tag in tags]
    places = _apart(drawn, np.array([tag.at for tag in tags], float), image)
    for sprite, (x, y) in zip(drawn, places, strict=True):
        high, wide = sprite.shape[:2]
        _paste(image, sprite, round(x - wide / 2), round(y - high / 2))


def annotate(image: Pixels, boxes: Sequence[BoundingBox], tags: Sequence[Tag]) -> None:
    """Draw on the picture itself: the boxes, then the names over them."""
    for box in boxes:
        draw_box(image, box)
    draw_tags(image, tags)
