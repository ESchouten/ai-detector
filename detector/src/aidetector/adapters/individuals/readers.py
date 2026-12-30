"""Read the name an individual carries on itself, from a camera's picture.

`TextReader` reads what is written in characters, such as the number on a
cow's ear tag, a collar or a plate, with two models. The register lets it
look at a camera's whole picture now and then: it finds the words there, reads
those that hang on an individual, and the register believes a name read alike
on several pictures.

The finder gives the corners of each word in a picture. It is a text detector
of Ultralytics, such as yolo26m-text.pt, which finds a word as a box turned
the way the word is; the inference adapters prepare and run it on this
installation's accelerator, as they do a detector's checkpoint. The
reader's model is a recognition model of PP-OCR as ONNX, such as
PP-OCRv6_medium_rec.onnx, on the processor. It takes one word, cut out upright,
as float32 BGR in -1 to 1 and 1×3×48×W, with grey to the right of a short one,
and returns 1×T×C likelihoods for each position: of nothing, of each character
its metadata lists under `character`, one per line, and of a space. The
characters are those likeliest at their position that differ from the position
before, as CTC models are read.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from math import dist
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.embedding import processor_session
from aidetector.adapters.individuals.crops import shrunk
from aidetector.configuration.individuals import ReaderConfig
from aidetector.contract.individuals import ReadCrop, ReadRecord
from aidetector.domain.models import BoundingBox, Pixels

Box = tuple[int, int, int, int]
# The corners of the words in a BGR picture, N×4×2, each word's in order around it.
Finder = Callable[[Pixels], NDArray[np.float32]]
# Whose name was read, such as that of the animal whose ear tag shows it; None
# when it is nobody's, so the read does not count.
Carrier = Callable[[str], str | None]
# What the reader's model takes: a word this high and, with grey to its right,
# at least this wide.
HEIGHT = 48
WIDTH_MIN = 192
WIDTH_MAX = 3200
# The share of a word's height shown above, below and before it, as PP-OCR's
# models are shown words.
AROUND = 0.15
# The share of a word's height shown beyond its end: the finder's box often
# stops short of a thin last character, and a number read without its last
# digit does not count. Before its start no more is shown, since what stands
# there reads as a first character.
BEYOND = 0.75
# How many heights of itself a word must have moved to count as another picture
# of a name. What a camera writes in its picture, such as the year, never moves.
MOVED = 0.5


@dataclass(frozen=True)
class Word:
    """A word the finder found: its middle in the picture, its length along
    the text and its height across it, and the way the text runs, to the right."""

    middle: tuple[float, float]
    length: float
    height: float
    along: tuple[float, float]

    @property
    def corners(self) -> NDArray[np.float32]:
        """Top left, top right and bottom left of the word with what is shown
        around it, as the text stands."""
        ax, ay = self.along
        before = self.length / 2 + AROUND * self.height
        across = self.length + (AROUND + BEYOND) * self.height
        down = self.height / 2 + AROUND * self.height
        cx, cy = self.middle
        left, top = cx - ax * before + ay * down, cy - ay * before - ax * down
        return np.array(
            [
                (left, top),
                (left + ax * across, top + ay * across),
                (left - 2 * ay * down, top + 2 * ax * down),
            ],
            np.float32,
        )

    @property
    def box(self) -> Box:
        """The upright box around the word, in the picture."""
        three = self.corners
        four = np.vstack([three, three[1] + three[2] - three[0]])
        x1, y1 = np.floor(four.min(axis=0))
        x2, y2 = np.ceil(four.max(axis=0))
        return int(x1), int(y1), int(x2), int(y2)


def word(corners: NDArray[np.float32]) -> Word:
    """The word within four corners. Its text runs along its longer side and
    to the right: an individual carries its name upright."""
    first, second = corners[1] - corners[0], corners[2] - corners[1]
    long, short = (
        (first, second)
        if np.linalg.norm(first) >= np.linalg.norm(second)
        else (second, first)
    )
    length = float(np.linalg.norm(long))
    along = long / max(length, 1e-6)
    if along[0] < 0:
        along = -along
    cx, cy = corners.mean(axis=0)
    return Word(
        (float(cx), float(cy)),
        length,
        float(np.linalg.norm(short)),
        (float(along[0]), float(along[1])),
    )


@dataclass(frozen=True)
class Reading:
    """A word in a picture: where it is, how high its characters stand there,
    its pixels as the reader's model saw them, and what it read as, with how
    sure the reader is of each character. `box` is where it is in the picture
    that is kept of it, and `middle` in the camera's."""

    box: Box
    middle: tuple[float, float]
    height: float
    crop: Pixels
    text: str
    sure: tuple[float, ...]

    @property
    def confidence(self) -> float:
        """How sure the reader is of the least sure character; nothing read is
        sure of nothing."""
        return min(self.sure, default=0.0)


class _Text:
    def __init__(self, path: str):
        self._session: Any = processor_session(path)
        self._input = self._session.get_inputs()[0].name
        characters = self._session.get_modelmeta().custom_metadata_map.get("character")
        if not characters:
            raise ValueError("The reader's metadata needs its characters")
        # Nothing, the model's characters, then a space.
        self._characters = ["", *characters.split("\n"), " "]

    def read(self, shown: Pixels) -> tuple[str, tuple[float, ...]]:
        """The characters of a word cut out at the model's height, and how
        sure the model is of each."""
        width = shown.shape[1]
        pixels = np.zeros((1, 3, HEIGHT, max(width, WIDTH_MIN)), np.float32)
        pixels[0, :, :, :width] = shown.transpose(2, 0, 1) / 127.5 - 1
        likely = self._session.run(None, {self._input: pixels})[0][0]
        best = likely.argmax(axis=1)
        new = best != 0
        new[1:] &= best[1:] != best[:-1]
        return (
            "".join(self._characters[character] for character in best[new]),
            tuple(float(value) for value in likely[new, best[new]]),
        )


class TextReader:
    """The finder, and the reader's ONNX Runtime session on the processor.

    Create it outside the inference runtime's scope: the reader's model is
    small and its words vary in width. `rules` are its numbers, from the
    configuration, and `carrier` says whose name was read: unless given, what
    was read is the name.
    """

    def __init__(
        self,
        rules: ReaderConfig,
        finder: Finder,
        reader: str,
        carrier: Carrier = str,
    ):
        self.rules = rules
        self._finder = finder
        self._text = _Text(reader)
        self._carrier = carrier

    def found(self, image: Pixels) -> list[Word]:
        """The words in a BGR picture, also those too low to read."""
        return [word(corners) for corners in self._finder(image)]

    def readable(self, found: Word) -> bool:
        """Whether a word's characters stand high enough to read."""
        return found.height >= self.rules.height_min

    def read(self, image: Pixels, found: Word) -> Reading:
        """What a word found in a BGR picture says."""
        shown = found.corners
        across, down = np.linalg.norm(shown[1:] - shown[0], axis=1)
        width = min(WIDTH_MAX, max(1, round(HEIGHT * float(across / down))))
        # The turn, stretch and shift that put the word's corners on the crop's.
        corners = np.column_stack([shown, np.ones(3)])
        placed = np.linalg.solve(corners, [(0, 0), (width, 0), (0, HEIGHT)]).T
        crop = cv2.warpAffine(
            image,
            placed,
            (width, HEIGHT),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return Reading(
            found.box, found.middle, found.height, crop, *self._text.read(crop)
        )

    def name(self, reading: Reading) -> tuple[str, float] | None:
        """The name a reading gives and how sure the reader is of it, when it
        counts: the whole of it matches the pattern, the reader is sure enough
        of the name's least sure character, and someone carries it."""
        rules = self.rules
        start, end = 0, len(reading.text)
        if rules.pattern is not None:
            match = re.fullmatch(rules.pattern, reading.text)
            if match is None:
                return None
            # The part that is the name; the reader need not be sure of the
            # rest, such as a small check digit printed after it.
            if match.re.groups:
                start, end = match.span(1)
        name = reading.text[start:end]
        sure = min(reading.sure[start:end], default=0.0)
        if not name or sure < rules.confidence:
            return None
        carried = self._carrier(name)
        return None if carried is None else (carried, sure)


@dataclass(frozen=True)
class _Sure:
    """The surest reading of a name, in the picture it was on, and on how
    many pictures the name was read at another place than before, the last time
    at `place`."""

    reading: Reading
    picture: Pixels
    score: float
    place: tuple[float, float]
    times: int = 1


class Readings:
    """What one reader read on a track's pictures. Filled on the readers'
    thread."""

    def __init__(self) -> None:
        self.words: list[Reading] = []
        self.sure: dict[str, _Sure] = {}
        self.name: str | None = None
        # The name that was last said of the track.
        self.said: str | None = None
        self.kept: datetime | None = None
        self.unkept = False

    def add(
        self,
        readings: Sequence[Reading],
        picture: Pixels,
        reader: TextReader,
    ) -> None:
        """Count the names read on one picture of the track, each once, with
        its surest reading and only when that has moved, and keep the tallest
        words, each once for as long as it is not read again. `picture` is the
        track's, in which the readings' boxes are."""
        named: dict[str, tuple[Reading, float]] = {}
        for reading in readings:
            name = reader.name(reading)
            if name is not None and name[1] > named.get(name[0], (reading, 0.0))[1]:
                named[name[0]] = (reading, name[1])
        for name, (reading, score) in named.items():
            sure = self.sure.get(name)
            if sure is None:
                self.sure[name] = _Sure(reading, picture, score, reading.middle)
                continue
            if score > sure.score:
                sure = replace(sure, reading=reading, picture=picture, score=score)
            if dist(reading.middle, sure.place) >= MOVED * reading.height:
                sure = replace(sure, place=reading.middle, times=sure.times + 1)
            self.sure[name] = sure
        new = [
            reading
            for reading in readings
            if not any(reading.crop is word.crop for word in self.words)
        ]
        if not new:
            return
        self.unkept = True
        self.words = sorted(
            [*self.words, *new], key=lambda reading: reading.height, reverse=True
        )[: reader.rules.kept_max]
        agreed = [
            name
            for name, sure in self.sure.items()
            if sure.times >= reader.rules.reads_min
        ]
        self.name = max(agreed, key=lambda name: self.sure[name].times, default=None)

    def record(self, reader: str) -> tuple[ReadRecord, dict[str, Pixels]]:
        """What to keep in the sighting's folder: the record and its pictures."""
        pictures = {
            f"read-{reader}-{index}.jpg": reading.crop
            for index, reading in enumerate(self.words, 1)
        }
        crops = [
            ReadCrop(read=reading.text, confidence=round(reading.confidence, 3))
            for reading in self.words
        ]
        if self.name is None:
            return ReadRecord(crops=crops), pictures
        sure = self.sure[self.name]
        pictures |= {
            f"read-{reader}-picture.jpg": sure.picture,
            f"read-{reader}-found.jpg": sure.reading.crop,
        }
        return ReadRecord(name=self.name, box=sure.reading.box, crops=crops), pictures


def enlarged(box: BoundingBox, factor: float) -> BoundingBox:
    """A box in a shrunk picture, as it lies in the picture that is `factor`
    times as large."""
    if factor == 1:
        return box
    return replace(
        box,
        x1=round(box.x1 * factor),
        y1=round(box.y1 * factor),
        x2=round(box.x2 * factor),
        y2=round(box.y2 * factor),
        outline=tuple((round(x * factor), round(y * factor)) for x, y in box.outline),
    )


def shown_with(
    image: Pixels, box: BoundingBox, readings: Sequence[Reading]
) -> tuple[Pixels, list[Reading]]:
    """An individual's picture, cut from a camera's so that it holds its box
    and what was read on it, as large as it is kept, and the readings with
    their place in it."""
    height, width = image.shape[:2]
    boxes = [(box.x1, box.y1, box.x2, box.y2), *(reading.box for reading in readings)]
    left = max(0, min(x1 for x1, *_ in boxes))
    top = max(0, min(y1 for _, y1, *_ in boxes))
    right = min(width, max(x2 for *_, x2, _ in boxes))
    bottom = min(height, max(y2 for *_, y2 in boxes))
    picture, scale = shrunk(image[top:bottom, left:right].copy())
    return picture, [
        replace(
            reading,
            box=(
                round((x1 - left) * scale),
                round((y1 - top) * scale),
                round((x2 - left) * scale),
                round((y2 - top) * scale),
            ),
        )
        for reading, (x1, y1, x2, y2) in zip(readings, boxes[1:], strict=True)
    ]


def wearers(
    found: Word, everyone: Sequence[BoundingBox], rules: ReaderConfig
) -> list[BoundingBox]:
    """The boxes of the one individual in a picture that a word hangs on: the
    one whose outline its middle is nearest to, deepest within counting as
    nearest. The middle is no further outside that outline than `reach` heights
    of the word, since a segmentation model may leave what hangs on an
    individual, such as a tag, out. Another outline that is at most as much
    further from it may be a neighbour's, whose tag it could be as well, and then
    it hangs on nobody; or it is of the same individual, whose head and body a
    model may outline apart, when they are together no longer than one is. An
    individual's box is its outline when it has none; beside an outline a box
    says nothing, since the box of one that stands askew holds much that is not
    its own."""
    outside = [_outside(box, found.middle) for box in everyone]
    least, limit = min(outside, default=float("inf")), rules.reach * found.height
    if least > limit:
        return []
    near = [
        box
        for box, further in zip(everyone, outside, strict=True)
        if further - least <= limit
    ]
    if len(near) > 1:
        length = max(
            max(box.x2 for box in near) - min(box.x1 for box in near),
            max(box.y2 for box in near) - min(box.y1 for box in near),
        )
        if rules.length_max is None or length > rules.length_max * found.height:
            return []
    return near


def _outside(box: BoundingBox, point: tuple[float, float]) -> float:
    """How far outside an individual's outline a point is; below zero within."""
    outline = np.asarray(box.outline, np.int32).reshape(-1, 2)
    if len(outline) < 3:
        corners = [
            (box.x1, box.y1),
            (box.x2, box.y1),
            (box.x2, box.y2),
            (box.x1, box.y2),
        ]
        outline = np.array(corners, np.int32)
    return -cv2.pointPolygonTest(outline, point, measureDist=True)
