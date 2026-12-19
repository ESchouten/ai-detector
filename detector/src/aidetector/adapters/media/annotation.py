"""Draw detections and names on a picture as the web application shows them live.

OpenCV draws the lines; Pillow draws what holds text, once per text and size,
with the Inter font that comes with the detector, so the letters of a name
show whichever alphabet it is written in that the font has.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image as Picture
from PIL import ImageDraw, ImageFilter, ImageFont

from aidetector.domain.models import BoundingBox

Image = NDArray[np.uint8]
Colour = tuple[int, int, int]
_FONT = Path(__file__).with_name("Inter-SemiBold.ttf")
# Text is drawn this many times too large and shrunk, for smooth edges.
_SMOOTH = 4
# Red, green and blue, as the web application's style sheet names them.
BOX = (228, 104, 38)
WHITE = (255, 255, 255)
INK = (23, 23, 23)
NAME_INK = (38, 38, 38)
SURE = (21, 93, 252)
GUESS = (255, 185, 0)


@dataclass(frozen=True)
class Tag:
    """Who an animal in the picture is, or the names it resembles as a guess."""

    box: tuple[int, int, int, int]
    text: str
    sure: bool


def sizes(width: int) -> tuple[int, int]:
    """How high a name is drawn, and how far a line reaches on either side of
    its middle, for a picture this wide."""
    height = max(18, round(width * 0.035))
    return height, max(1, round(height / 34))


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(_FONT), size)


def _sprite(layer: Picture.Image, shadow: float = 0) -> NDArray[np.uint8]:
    """The drawing at its real size, as RGBA, over a soft shadow if any."""
    if shadow:
        blurred = layer.getchannel("A").filter(
            ImageFilter.GaussianBlur(shadow * _SMOOTH)
        )
        under = Picture.new("RGBA", layer.size)
        under.paste(
            (0, 0, 0),
            (0, round(shadow * _SMOOTH * 0.6)),
            blurred.point(lambda value: round(value * 0.45)),
        )
        layer = Picture.alpha_composite(under, layer)
    size = (layer.width // _SMOOTH, layer.height // _SMOOTH)
    return np.asarray(layer.resize(size, Picture.Resampling.LANCZOS))


@lru_cache(maxsize=256)
def _pill(text: str, sure: bool, height: int) -> tuple[NDArray[np.uint8], int]:
    """A white pill with the text, ending in a blue tick or an amber question
    mark, and the room around it that holds its shadow."""
    scale = height * _SMOOTH
    font = _font(round(height * 0.5) * _SMOOTH)
    pad, room = round(scale * 0.36), round(height * 0.25) * _SMOOTH
    mark = scale
    width = pad + round(font.getlength(text)) + round(pad * 0.8) + mark
    layer = Picture.new("RGBA", (width + 2 * room, scale + 2 * room))
    shape = (room, room, room + width, room + scale)
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle(shape, scale // 2, fill=WHITE)
    end = Picture.new("RGBA", layer.size)
    ImageDraw.Draw(end).rounded_rectangle(
        shape, scale // 2, fill=SURE if sure else GUESS
    )
    left = room + width - mark
    layer.paste(end.crop((left, 0, *layer.size)), (left, 0))
    middle = room + scale / 2
    draw.text((room + pad, middle), text, font=font, fill=NAME_INK, anchor="lm")
    centre = left + mark / 2 - scale * 0.04
    if sure:
        unit = scale * 0.42 / 24
        tick = [
            (centre + (x - 12) * unit, middle + (y - 11.5) * unit)
            for x, y in ((20, 6), (9, 17), (4, 12))
        ]
        draw.line(tick, fill=WHITE, width=round(3 * unit), joint="curve")
        for x, y in (tick[0], tick[-1]):
            end_cap = 1.5 * unit
            draw.ellipse(
                (x - end_cap, y - end_cap, x + end_cap, y + end_cap), fill=WHITE
            )
    else:
        question = _font(round(height * 0.56) * _SMOOTH)
        draw.text((centre, middle), "?", font=question, fill=INK, anchor="mm")
    return _sprite(layer, height * 0.08), room // _SMOOTH


@lru_cache(maxsize=256)
def _chip(text: str, height: int) -> NDArray[np.uint8]:
    """What a box holds and how sure the detector is, in white on the box's
    colour and within the same thin dark line."""
    scale = height * _SMOOTH
    font = _font(round(height * 0.6) * _SMOOTH)
    pad = round(scale * 0.3)
    width = pad + round(font.getlength(text)) + pad
    layer = Picture.new("RGBA", (width, scale))
    draw = ImageDraw.Draw(layer)
    draw.rectangle((0, 0, width - 1, scale - 1), BOX, INK, _SMOOTH)
    draw.text((pad, scale / 2), text, font=font, fill=WHITE, anchor="lm")
    return _sprite(layer)


def _paste(image: Image, sprite: NDArray[np.uint8], x: int, y: int) -> None:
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


def _fill(image: Image, corners: tuple[int, int, int, int], colour: Colour) -> None:
    x1, y1, x2, y2 = corners
    cv2.rectangle(image, (x1, y1), (x2, y2), colour[::-1], -1)


def _frame(image: Image, box: BoundingBox, reach: int, colour: Colour) -> None:
    """The four sides of a box, reaching this far on either side of each."""
    left, top = box.x1 - reach, box.y1 - reach
    right, bottom = box.x2 + reach, box.y2 + reach
    _fill(image, (left, top, box.x1 + reach, bottom), colour)
    _fill(image, (box.x2 - reach, top, right, bottom), colour)
    _fill(image, (left, top, right, box.y1 + reach), colour)
    _fill(image, (left, box.y2 - reach, right, bottom), colour)


def draw_box(image: Image, box: BoundingBox) -> None:
    """A box in one colour within a thin dark line and, joined to it underneath,
    what it holds and how sure the detector is. That stands above a box at the
    bottom of the picture."""
    height, reach = sizes(image.shape[1])
    _frame(image, box, reach + 1, INK)
    if box.label is not None and box.confidence is not None:
        chip = _chip(f"{box.label} {box.confidence:.0%}", round(height * 0.8))
        below = box.y2 - reach
        if below + chip.shape[0] > image.shape[0] and box.y1 >= chip.shape[0]:
            below = box.y1 + reach + 1 - chip.shape[0]
        left = min(box.x1 - reach - 1, image.shape[1] - chip.shape[1])
        _paste(image, chip, max(0, left), below)
    _frame(image, box, reach, BOX)


def draw_tag(image: Image, tag: Tag) -> None:
    """A dot on the animal and a line to its name beside it: on the left, or
    on the right where the left has no room and the right has."""
    height, reach = sizes(image.shape[1])
    pill, room = _pill(tag.text, tag.sure, height)
    wide, high = pill.shape[1] - 2 * room, pill.shape[0] - 2 * room
    x1, y1, x2, y2 = tag.box
    x = (x1 + x2) // 2
    y = min(max((y1 + y2) // 2, high // 2), image.shape[0] - high // 2)
    on_left = x1 >= wide or x2 + wide > image.shape[1]
    left = max(0, x1 - wide) if on_left else x2
    end = left + wide if on_left else left
    if (end < x) == on_left:
        _fill(image, (min(end, x), y - reach - 1, max(end, x), y + reach + 1), INK)
        _fill(image, (min(end, x), y - reach, max(end, x), y + reach), WHITE)
    dot = max(3, round(height * 0.17))
    ring = dot + 2 * reach + 1
    cv2.circle(image, (x, y), ring + 1, INK[::-1], -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), ring, WHITE, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), dot, (SURE if tag.sure else GUESS)[::-1], -1, cv2.LINE_AA)
    _paste(image, pill, left - room, y - high // 2 - room)


def annotate(image: Image, boxes: Sequence[BoundingBox], tags: Sequence[Tag]) -> None:
    """Draw on the picture itself: the boxes, then the names over them, the
    nearest animal's, which is lowest in the picture, on top."""
    for box in boxes:
        draw_box(image, box)
    for tag in sorted(tags, key=lambda tag: tag.box[1] + tag.box[3]):
        draw_tag(image, tag)
