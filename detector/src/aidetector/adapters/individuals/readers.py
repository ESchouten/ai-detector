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

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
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
    sure the reader is of each character."""

    box: Box
    height: float
    crop: Pixels
    text: str
    sure: tuple[float, ...]

    @property
    def confidence(self) -> float:
        """How sure the reader is of the least sure character; nothing read is
        sure of nothing."""
        return min(self.sure, default=0.0)


OCR_BATCH_MAX = 8


class _Text:
    def __init__(self, path: str):
        self._session: Any = processor_session(path)
        model_input = self._session.get_inputs()[0]
        self._input = model_input.name
        batch_dim = model_input.shape[0]
        self._dynamic_batch = not isinstance(batch_dim, int) or batch_dim != 1
        self._lut = (
            np.arange(256, dtype=np.float32) / np.float32(127.5) - np.float32(1.0)
        ).astype(np.float32)
        characters = self._session.get_modelmeta().custom_metadata_map.get("character")
        if not characters:
            raise ValueError("The reader's metadata needs its characters")
        # Nothing, the model's characters, then a space.
        self._characters = ["", *characters.split("\n"), " "]

    def _fill(self, target: NDArray[np.float32], shown: Pixels) -> None:
        width = shown.shape[1]
        lut = self._lut
        np.take(lut, shown[:, :, 0], out=target[0, :, :width])
        np.take(lut, shown[:, :, 1], out=target[1, :, :width])
        np.take(lut, shown[:, :, 2], out=target[2, :, :width])

    def _decode(self, likely: NDArray[np.float32]) -> tuple[str, tuple[float, ...]]:
        best = likely.argmax(axis=1)
        new = best != 0
        new[1:] &= best[1:] != best[:-1]
        return (
            "".join(self._characters[character] for character in best[new]),
            tuple(float(value) for value in likely[new, best[new]]),
        )

    def read(self, shown: Pixels) -> tuple[str, tuple[float, ...]]:
        """The characters of a word cut out at the model's height, and how
        sure the model is of each."""
        pixels = np.zeros((1, 3, HEIGHT, max(shown.shape[1], WIDTH_MIN)), np.float32)
        self._fill(pixels[0], shown)
        likely = self._session.run(None, {self._input: pixels})[0][0]
        return self._decode(likely)

    def read_many(self, crops: Sequence[Pixels]) -> list[tuple[str, tuple[float, ...]]]:
        """Batch words of similar padded widths into fewer ONNX calls when the
        recognition model accepts a dynamic batch dimension."""
        if len(crops) <= 1 or not self._dynamic_batch:
            return [self.read(crop) for crop in crops]
        order = sorted(
            range(len(crops)), key=lambda i: max(crops[i].shape[1], WIDTH_MIN)
        )
        results: list[tuple[str, tuple[float, ...]] | None] = [None] * len(crops)
        bucket: list[int] = []
        bucket_min = 0

        def flush() -> None:
            if not bucket:
                return
            width = max(max(crops[i].shape[1], WIDTH_MIN) for i in bucket)
            pixels = np.zeros((len(bucket), 3, HEIGHT, width), np.float32)
            for row, idx in enumerate(bucket):
                self._fill(pixels[row], crops[idx])
            likely = self._session.run(None, {self._input: pixels})[0]
            for row, idx in enumerate(bucket):
                results[idx] = self._decode(likely[row])
            bucket.clear()

        for idx in order:
            padded = max(crops[idx].shape[1], WIDTH_MIN)
            if bucket and (len(bucket) >= OCR_BATCH_MAX or padded > 2 * bucket_min):
                flush()
            if not bucket:
                bucket_min = padded
            bucket.append(idx)
        flush()
        return [item for item in results if item is not None]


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

    def _crop(self, image: Pixels, found: Word) -> Pixels:
        shown = found.corners
        across, down = np.linalg.norm(shown[1:] - shown[0], axis=1)
        width = min(WIDTH_MAX, max(1, round(HEIGHT * float(across / down))))
        # The turn, stretch and shift that put the word's corners on the crop's.
        corners = np.column_stack([shown, np.ones(3)])
        placed = np.linalg.solve(corners, [(0, 0), (width, 0), (0, HEIGHT)]).T
        return cv2.warpAffine(
            image,
            placed,
            (width, HEIGHT),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def read(self, image: Pixels, found: Word) -> Reading:
        """What a word found in a BGR picture says."""
        crop = self._crop(image, found)
        return Reading(found.box, found.height, crop, *self._text.read(crop))

    def read_many(self, image: Pixels, words: Sequence[Word]) -> list[Reading]:
        """Read several words from one BGR picture, batching recognition."""
        if not words:
            return []
        crops = [self._crop(image, found) for found in words]
        return [
            Reading(found.box, found.height, crop, *decoded)
            for found, crop, decoded in zip(
                words, crops, self._text.read_many(crops), strict=True
            )
        ]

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
    many pictures the name was read."""

    reading: Reading
    picture: Pixels
    score: float
    times: int = 1


class Readings:
    """What one reader read on a track's pictures. Filled on the readers'
    thread."""

    def __init__(self) -> None:
        self.words: list[Reading] = []
        self.sure: dict[str, _Sure] = {}
        self.name: str | None = None
        self.kept: datetime | None = None
        self.unkept = False

    def add(
        self,
        readings: Sequence[Reading],
        picture: Pixels,
        reader: TextReader,
    ) -> None:
        """Count the names read on one picture of the track, each once and
        with its surest reading, and keep the tallest words. `picture` is the
        track's, in which the readings' boxes are."""
        named: dict[str, tuple[Reading, float]] = {}
        for reading in readings:
            name = reader.name(reading)
            if name is not None and name[1] > named.get(name[0], (reading, 0.0))[1]:
                named[name[0]] = (reading, name[1])
        for name, (reading, score) in named.items():
            sure = self.sure.get(name)
            if sure is None:
                self.sure[name] = _Sure(reading, picture, score)
            elif score > sure.score:
                self.sure[name] = _Sure(reading, picture, score, sure.times + 1)
            else:
                self.sure[name] = replace(sure, times=sure.times + 1)
        if not readings:
            return
        self.unkept = True
        self.words = sorted(
            [*self.words, *readings], key=lambda reading: reading.height, reverse=True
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


type PreparedOutline = tuple[BoundingBox, NDArray[np.int32], int, int, int, int]


def prepare_outlines(everyone: Sequence[BoundingBox]) -> list[PreparedOutline]:
    """Pre-convert individuals' outlines and tight bounds once per picture."""
    prepared: list[PreparedOutline] = []
    for box in everyone:
        outline = np.asarray(box.outline, np.int32).reshape(-1, 2)
        if len(outline) < 3:
            outline = np.array(
                [
                    (box.x1, box.y1),
                    (box.x2, box.y1),
                    (box.x2, box.y2),
                    (box.x1, box.y2),
                ],
                np.int32,
            )
            min_x, min_y, max_x, max_y = box.x1, box.y1, box.x2, box.y2
        else:
            min_xy = outline.min(axis=0)
            max_xy = outline.max(axis=0)
            min_x, min_y = int(min_xy[0]), int(min_xy[1])
            max_x, max_y = int(max_xy[0]), int(max_xy[1])
        prepared.append((box, outline, min_x, min_y, max_x, max_y))
    return prepared


def _box_distance(px: float, py: float, x1: int, y1: int, x2: int, y2: int) -> float:
    dx = x1 - px if px < x1 else (px - x2 if px > x2 else 0.0)
    dy = y1 - py if py < y1 else (py - y2 if py > y2 else 0.0)
    return math.hypot(dx, dy)


def wearer_prepared(
    found: Word, prepared: Sequence[PreparedOutline], reach: float
) -> BoundingBox | None:
    """Exact same result as `wearer`, using pre-converted outlines and tight
    bounding-box lower-bound pruning to avoid distant pointPolygonTest calls."""
    if not prepared:
        return None
    px, py = found.middle
    limit = reach * found.height
    candidates = [
        (_box_distance(px, py, x1, y1, x2, y2), box, outline)
        for box, outline, x1, y1, x2, y2 in prepared
    ]
    candidates.sort(key=lambda item: item[0])
    if candidates[0][0] > limit:
        return None
    nearest: BoundingBox | None = None
    least = following = float("inf")
    for lower_bound, box, outline in candidates:
        # Only strictly positive box distances bound outside >= lower_bound;
        # inside the box (lower_bound == 0), outside can be negative.
        if (
            lower_bound > 0
            and least <= limit
            and (lower_bound >= following or lower_bound > least + limit)
        ):
            break
        outside = -cv2.pointPolygonTest(outline, found.middle, measureDist=True)
        if outside < least:
            nearest, least, following = box, outside, least
        else:
            following = min(following, outside)
    if least > limit or following - least <= limit:
        return None
    return nearest


def wearer(
    found: Word, everyone: Sequence[BoundingBox], reach: float
) -> BoundingBox | None:
    """The one individual in a picture that a word hangs on: the one whose
    outline its middle is nearest to, deepest within counting as nearest. The
    middle is no further outside that outline than `reach` heights of the
    word, since a segmentation model may leave what hangs on an individual,
    such as a tag, out; and every other individual's outline is more than
    `reach` heights further from it, since a tag that hangs against a
    neighbour may be either's. An individual's box is its outline when it has
    none; beside an outline a box says nothing, since the box of one that
    stands askew holds much that is not its own."""
    return wearer_prepared(found, prepare_outlines(everyone), reach)
