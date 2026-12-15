"""Read the name an individual carries on itself, from a picture of it.

A reader is anything that is shown a picture of an individual and says what
it read there and how sure it is: `Reader`. The register looks with it now
and then and believes a name read alike on several pictures.

`TextReader` reads what is written in characters, such as the number on a
cow's ear tag, a collar or a plate, with three bring-your-own ONNX models on
the processor. The finder and the lines model are detectors with their box
selection built in, as Ultralytics exports them with `nms=True`: each takes
one float32 RGB picture as 1×3×S×S in 0 to 1, with a fixed square size, and
returns 1×N×6 rows of x1, y1, x2, y2, confidence and class in that picture's
pixels. A picture is shrunk to fit, never enlarged, and sits in the top left
corner of the square. The finder is shown an individual's picture and finds
what carries the name. The lines model is shown one find, with its longer
side at half the model's size, and finds its lines of text; class 0 is the
line with the name. The reader takes that line, stretched to its fixed
1×3×H×W in -1 to 1, and returns 1×T×C scores for each position, over an end
mark followed by the characters its metadata lists under `charset`, as PARSeq
does. Of those it reads the ones the configuration allows.

Without a lines model the finds are yellow tags, read as KoeHerkenning reads
them: a find with too little yellow is no tag; the tag is straightened on its
yellow and read the four ways up, each on four strips, since its large digits
sit lowest, and the surest read of the name's length wins. In an infrared
picture, which has no colour, the finds are instead the small light patches
tags give. With the herd, a read the reader is not sure of is the animal whose
number fits its characters' likelihoods best, when that is likely enough and
far likelier than the next; and a read is `unique` when the digits the reader
is sure of fit no other animal, taking a 1 and a 7, or a 3 and an 8, for one
another. Those models may run on the accelerator: their sizes are fixed.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.crops import SIDE_MAX, Image
from aidetector.adapters.individuals.embedding import (
    _accelerator_errors,
    processor_session,
)
from aidetector.adapters.individuals.records import ReadCrop, ReadRecord
from aidetector.configuration import ReaderConfig

logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int]
# Who a read name is, such as the herd's number for an ear tag's; None when
# nobody, so the read does not count.
Herd = Callable[[str], str | None]
# The herd's numbers as tags carry them, each with the animal's number.
HerdTags = Callable[[], Mapping[str, str]]
# The grey Ultralytics pads a picture with to make it square.
PADDING = 114
# A yellow tag: its hues in OpenCV's HSV, and the share of a find that is so.
YELLOW = ((15, 45, 90), (40, 255, 255))
YELLOW_SHARE = 0.08
# A picture this grey is infrared.
INFRARED_SATURATION = 18
# The parts of a straightened tag read, top to bottom, as shares of its height.
STRIPS = ((0.0, 1.0), (0.3, 1.0), (0.4, 0.95), (0.2, 0.8))
# A read this sure ends the tries on a tag.
SURE_ENOUGH = 0.97
# The tags read on one picture, the largest first.
TAGS_MAX = 4
# A herd number fits a read this likely, and this much likelier than the next.
FITS = 0.10
FITS_BETTER = 30.0
# A character the reader is this sure of is read; others may be anything.
CHARACTER_SURE = 0.99
# Characters the reader takes for one another.
CONFUSED = {"1": "7", "7": "1", "3": "8", "8": "3"}


@dataclass(frozen=True)
class Reading:
    """One find in a picture: where it is, its pixels with a margin, and what
    it read as, with how sure the reader is of each character."""

    box: Box
    crop: Image
    text: str
    sure: tuple[float, ...]
    # Whether the reader was sure of it by itself, rather than through the
    # herd's numbers, and whether the characters it is sure of fit one
    # animal of the herd only.
    clear: bool = True
    unique: bool = False

    @property
    def confidence(self) -> float:
        """How sure the reader is of the least sure character; nothing read is
        sure of nothing."""
        return min(self.sure, default=0.0)


class Reader(Protocol):
    """What reads the name an individual carries, from a BGR picture of it.
    `rules` say how often the register looks and what it believes."""

    rules: ReaderConfig
    # With `rules.herd`, who a read is; otherwise None.
    herd: Herd | None
    # Whether it opens its models on the accelerator; then only in the
    # inference runtime's scope, at its first read.
    accelerated: bool

    def read(self, image: Image) -> list[Reading]: ...


def around(image: Image, box: Box, margin: float) -> Box:
    """The box with a margin, within the picture."""
    x1, y1, x2, y2 = box
    across, down = round(margin * (x2 - x1)), round(margin * (y2 - y1))
    height, width = image.shape[:2]
    return (
        max(0, x1 - across),
        max(0, y1 - down),
        min(width, x2 + across),
        min(height, y2 + down),
    )


def _accelerated(path: str, session: Any) -> Any:
    """A session of the model on the inference runtime's accelerator, or the
    one on the processor when the accelerator rejects it."""
    import onnxruntime as ort

    try:
        return ort.InferenceSession(path)
    except _accelerator_errors() as error:
        logger.warning(
            "Could not open %s on the accelerator (%s); reading on the processor",
            path,
            error,
        )
        return session


class _Detector:
    def __init__(self, path: str):
        self.path = path
        self._session: Any = processor_session(path)
        model_input = self._session.get_inputs()[0]
        self._input = model_input.name
        self.size = int(model_input.shape[2])

    def accelerate(self) -> None:
        self._session = _accelerated(self.path, self._session)

    def found(self, image: Image, sure: float) -> NDArray[np.float32]:
        """The rows the model is sure enough of, with boxes in the BGR
        picture's pixels."""
        height, width = image.shape[:2]
        scale = min(self.size / height, self.size / width, 1.0)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        square = np.full((self.size, self.size, 3), PADDING, np.uint8)
        square[: size[1], : size[0]] = (
            cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            if scale < 1
            else image
        )
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rows = self._session.run(None, {self._input: rgb.transpose(2, 0, 1)[None]})[0][
            0
        ]
        rows = rows[rows[:, 4] >= sure]
        rows[:, :4] /= scale
        return rows


class _Text:
    def __init__(self, path: str, margin: float, characters: str | None):
        self.path = path
        self._session: Any = processor_session(path)
        self._margin = margin
        model_input = self._session.get_inputs()[0]
        self._input = model_input.name
        self._size = (int(model_input.shape[3]), int(model_input.shape[2]))
        charset = self._session.get_modelmeta().custom_metadata_map.get("charset")
        if not charset:
            raise ValueError("The reader's metadata needs its charset")
        self._characters = characters or charset
        if unknown := set(self._characters) - set(charset):
            raise ValueError(
                f"The reader's model does not know {''.join(sorted(unknown))}"
            )
        # The end mark and the characters that may be read.
        self._read = [0, *(1 + charset.index(one) for one in self._characters)]

    def accelerate(self) -> None:
        self._session = _accelerated(self.path, self._session)

    @property
    def characters(self) -> str:
        return self._characters

    def likely(self, stretched: Image) -> NDArray[np.float64]:
        """How likely each position is the end mark (column 0) or each
        character that may be read, of a BGR picture already the reader's size."""
        rgb = cv2.cvtColor(stretched, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        pixels = ((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None]
        scores = self._session.run(None, {self._input: pixels})[0][0][:, self._read]
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def text(self, likely: NDArray[np.float64]) -> tuple[str, tuple[float, ...]]:
        """The likeliest characters up to the end mark, and how sure of each."""
        text, sure = "", []
        for position in likely:
            character = int(position.argmax())
            if character == 0:
                break
            text += self._characters[character - 1]
            sure.append(float(position[character]))
        return text, tuple(sure)

    def stretched(self, image: Image) -> Image:
        """A picture stretched over the whole of the reader's input."""
        return cv2.resize(image, self._size, interpolation=cv2.INTER_CUBIC)

    def read(
        self, image: Image, line: NDArray[np.float32]
    ) -> tuple[str, tuple[float, ...]]:
        """The characters of a line in a BGR picture, and how sure the model
        is of each."""
        x1, y1, x2, y2 = line
        across, down = self._margin * (x2 - x1), self._margin * (y2 - y1)
        width, height = self._size
        # The line with its margin, stretched over the whole of the input.
        left, top = x1 - across, y1 - down
        wider = (width - 1) / (x2 + across - left)
        taller = (height - 1) / (y2 + down - top)
        stretched = cv2.warpAffine(
            image,
            np.array([[wider, 0, -left * wider], [0, taller, -top * taller]]),
            self._size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return self.text(self.likely(stretched))


def infrared(image: Image) -> bool:
    """Whether a BGR picture is infrared: grey all over."""
    small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1]
    return float(saturation.mean()) < INFRARED_SATURATION


def _yellow(image: Image) -> NDArray[np.uint8]:
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), *YELLOW)


def yellow_share(image: Image, box: Box) -> float:
    """The share of a box in a BGR picture that is a tag's yellow."""
    x1, y1, x2, y2 = box
    part = image[max(0, y1) : y2, max(0, x1) : x2]
    return float((_yellow(part) > 0).mean()) if part.size else 0.0


def light_patches(image: Image, most: int = 3) -> list[Box]:
    """In an infrared picture, the small, bright, nearly square patches a tag
    gives, the brightest first, in the picture's pixels."""
    height, width = image.shape[:2]
    scale = min(1.0, 1280 / max(height, width))
    grey = cv2.cvtColor(
        cv2.resize(image, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    bright = cv2.morphologyEx(
        grey, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41))
    )
    _, mask = cv2.threshold(bright, 45, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    patches = []
    for label in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[label])
        if not 60 <= area <= 3000 or max(w, h) > 3 * min(w, h) or area < 0.45 * w * h:
            continue
        lightness = float(bright[labels == label].mean())
        box = tuple(
            round(value / scale) for value in (x - 2, y - 2, x + w + 2, y + h + 2)
        )
        patches.append((lightness, box))
    patches.sort(key=lambda patch: -patch[0])
    return [box for _, box in patches[:most]]  # type: ignore[misc]


def _turned_upright(image: Image, mask: NDArray[np.uint8]) -> Image | None:
    """The largest patch of a mask in a picture, turned straight and cut out."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    label = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    points = np.column_stack(np.where(labels == label))[:, ::-1].astype(np.float32)
    if len(points) < 30:
        return None
    (cx, cy), (w, h), angle = cv2.minAreaRect(points)
    turn = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    turned = cv2.warpAffine(
        image,
        turn,
        image.shape[1::-1],
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    cut = turned[
        int(max(0, cy - h / 2)) : int(cy + h / 2),
        int(max(0, cx - w / 2)) : int(cx + w / 2),
    ]
    return cut if min(cut.shape[:2]) >= 12 else None


def straightened(image: Image, box: Box) -> Image | None:
    """The tag in a box of a BGR picture, straightened and cut out: on its
    yellow, or, in infrared, on the light patch within the box; None when it
    is too small to read."""
    x1, y1, x2, y2 = box
    pad = 0.3 * max(x2 - x1, y2 - y1)
    height, width = image.shape[:2]
    left, top = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    around_tag = image[
        top : int(min(height, y2 + pad)), left : int(min(width, x2 + pad))
    ]
    if not around_tag.size:
        return None
    mask = cv2.morphologyEx(
        _yellow(around_tag), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    tag = _turned_upright(around_tag, mask)
    if tag is not None or not infrared(around_tag):
        return tag
    grey = cv2.cvtColor(around_tag, cv2.COLOR_BGR2GRAY)
    inner = grey[y1 - top : y2 - top, x1 - left : x2 - left]
    if inner.size < 60:
        return None
    _, light = cv2.threshold(
        cv2.GaussianBlur(inner, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mask = np.zeros(grey.shape, np.uint8)
    mask[y1 - top : y2 - top, x1 - left : x2 - left] = cv2.morphologyEx(
        light, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    if int((mask > 0).sum()) >= 0.25 * inner.size:
        tag = _turned_upright(around_tag, mask)
        if tag is not None:
            return tag
    inner_box = around_tag[y1 - top : y2 - top, x1 - left : x2 - left]
    return inner_box if min(inner_box.shape[:2]) >= 12 else None


class _Tags:
    """The herd's numbers as tags carry them, as character indices, kept
    until the herd changes."""

    def __init__(self, tags: HerdTags, characters: str):
        self._tags = tags
        self._characters = characters
        self._seen: Mapping[str, str] | None = None
        self.names: list[str] = []
        self.indices = np.zeros((0, 0), np.int64)

    def known(self) -> _Tags:
        tags = self._tags()
        if tags is not self._seen:
            self._seen = tags
            names = [
                tag
                for tag in tags
                if tag and all(character in self._characters for character in tag)
            ]
            length = max((len(tag) for tag in names), default=0)
            self.names = [tag for tag in names if len(tag) == length]
            self.indices = np.array(
                [[1 + self._characters.index(c) for c in tag] for tag in self.names],
                np.int64,
            ).reshape(len(self.names), length)
        return self

    def fit(self, likely: NDArray[np.float64]) -> NDArray[np.float64]:
        """How likely each tag is the read, ending where it ends."""
        length = self.indices.shape[1]
        if not len(self.names) or len(likely) <= length:
            return np.zeros(len(self.names))
        logs = np.log(likely + 1e-12)
        fits = logs[length, 0] + sum(
            logs[position, self.indices[:, position]] for position in range(length)
        )
        return np.exp(fits)

    def unique(self, tag: str, likely: NDArray[np.float64] | None) -> bool:
        """Whether the characters the reader is sure of fit this tag only, a
        character it is not sure of being anything, and one it may take for
        another being either."""
        if likely is None or tag not in self.names:
            return False
        sure = [
            float(likely[position, 1 + self._characters.index(character)])
            for position, character in enumerate(tag)
        ]
        for other in self.names:
            if other != tag and all(
                sure[position] < CHARACTER_SURE
                or CONFUSED.get(tag[position]) == other[position]
                for position in range(len(tag))
                if other[position] != tag[position]
            ):
                return False
        return True


def _best_fit(tags: _Tags, fits: NDArray[np.float64]) -> tuple[str, float] | None:
    """The herd's number that fits best, when likely enough and far likelier
    than the next."""
    if not len(fits):
        return None
    order = np.argsort(-fits)[:2]
    first = float(fits[order[0]])
    second = float(fits[order[1]]) if len(order) > 1 else 0.0
    if first >= FITS and first >= FITS_BETTER * max(second, 1e-9):
        return tags.names[int(order[0])], first
    return None


class TextReader:
    """The three ONNX Runtime sessions, on the processor, or, reading yellow
    tags, the finder and the reader on the accelerator when `accelerated`.

    Create it outside the inference runtime's scope: the models are small, and
    what they find varies in size. Reading yellow tags their sizes are fixed,
    so with `accelerated` they are opened again in the runtime's scope at the
    first read. `rules` are its numbers, from the configuration, and the
    three others the models' files; `lines` is None to read yellow tags.
    """

    def __init__(
        self,
        rules: ReaderConfig,
        finder: str,
        lines: str | None,
        reader: str,
        herd: Herd | None = None,
        tags: HerdTags | None = None,
        accelerated: bool = False,
    ):
        self.rules = rules
        self.herd = herd
        self._finder = _Detector(finder)
        self._lines = None if lines is None else _Detector(lines)
        self._text = _Text(reader, rules.line_margin, rules.characters)
        self._tags = (
            None if tags is None or herd is None else _Tags(tags, self._text.characters)
        )
        self.accelerated = accelerated and lines is None
        self._opened = not self.accelerated

    def read(self, image: Image) -> list[Reading]:
        """The finds that are high enough in a BGR picture, each with what is
        written on it; no text where its line was not found."""
        if not self._opened:
            self._opened = True
            self._finder.accelerate()
            self._text.accelerate()
        if self._lines is None:
            return self._read_tags(image)
        rules, readings = self.rules, []
        for row in self._finder.found(image, rules.finder_confidence):
            x1, y1, x2, y2 = (int(value) for value in row[:4].round())
            box = (x1, y1, x2, y2)
            if y2 - y1 < rules.height_min:
                continue
            left, top, right, bottom = around(image, box, rules.margin)
            crop = image[top:bottom, left:right].copy()
            scale = self._lines.size / 2 / max(crop.shape[:2])
            shown = cv2.resize(
                crop,
                (0, 0),
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
            )
            lines = self._lines.found(shown, rules.lines_confidence)
            lines = lines[lines[:, 5] == 0]
            text, sure = "", ()
            if len(lines):
                line = lines[lines[:, 4].argmax(), :4]
                text, sure = self._text.read(shown, line)
            readings.append(Reading(box, crop, text, sure))
        return readings

    def _read_tags(self, image: Image) -> list[Reading]:
        rules = self.rules
        if infrared(image):
            boxes = light_patches(image)
        else:
            boxes = [
                box
                for row in self._finder.found(image, rules.finder_confidence)
                if yellow_share(image, box := tuple(int(v) for v in row[:4].round()))  # type: ignore[arg-type]
                >= YELLOW_SHARE
            ]
        boxes = [box for box in boxes if box[3] - box[1] >= rules.height_min]
        boxes.sort(key=lambda box: -(box[2] - box[0]) * (box[3] - box[1]))
        tags = None if self._tags is None else self._tags.known()
        readings = []
        for box in boxes[:TAGS_MAX]:
            left, top, right, bottom = around(image, box, rules.margin)
            crop = image[top:bottom, left:right].copy()
            tag = straightened(image, box)
            if tag is None:
                readings.append(Reading(box, crop, "", ()))
                continue
            readings.append(Reading(box, crop, *self._read_tag(tag, tags)))
        return readings

    def _read_tag(
        self, tag: Image, tags: _Tags | None
    ) -> tuple[str, tuple[float, ...], bool, bool]:
        """What a straightened tag reads, how sure, whether clearly and
        whether uniquely: the surest of its tries, or else the herd's number
        that fits them best."""
        length = 0 if tags is None or not tags.names else len(tags.names[0])
        best: tuple[str, tuple[float, ...], float, NDArray[np.float64]] | None = None
        guess: tuple[str, tuple[float, ...], float] = ("", (), 0.0)
        fits = None if tags is None else np.zeros(len(tags.names))
        fitted: NDArray[np.float64] | None = None
        for turn in range(4):
            upright = np.ascontiguousarray(np.rot90(tag, turn))
            height = upright.shape[0]
            for top, bottom in STRIPS:
                strip = upright[int(height * top) : int(height * bottom)]
                likely = self._text.likely(self._text.stretched(strip))
                text, sure = self._text.text(likely)
                product = float(np.prod(sure)) if sure else 0.0
                if product > guess[2]:
                    guess = (text, sure, product)
                if tags is not None and fits is not None and len(tags.names):
                    fit = tags.fit(likely)
                    if fitted is None or fit.max() > fits.max():
                        fitted = likely
                    fits = np.maximum(fits, fit)
                if (not length or len(text) == length) and (
                    best is None or product > best[2]
                ):
                    best = (text, sure, product, likely)
            if best is not None and best[2] >= SURE_ENOUGH:
                break
        herd = self.herd
        if (
            best is not None
            and best[2] >= self.rules.confidence
            and (herd is None or herd(best[0]) is not None)
        ):
            unique = tags is not None and tags.unique(best[0], best[3])
            return best[0], best[1], True, unique
        if tags is not None and fits is not None and (fit := _best_fit(tags, fits)):
            name, likely = fit
            return name, (likely,) * len(name), False, tags.unique(name, fitted)
        # Not read: as sure as all of its characters together.
        return guess[0], (guess[2],) * len(guess[0]), True, False


@dataclass(frozen=True)
class _Sure:
    """A reading the reader was sure of, in the picture it was on."""

    reading: Reading
    picture: Image
    times: int = 1
    score: float = 0.0
    # Of those times, how often the reader was sure by itself, and how often
    # the characters it was sure of fit one animal only.
    clear: int = 0
    unique: int = 0


def _best_frame_readings(
    readings: Sequence[Reading], rules: ReaderConfig, herd: Herd | None = None
) -> dict[str, tuple[Reading, float]]:
    """Strongest qualifying reading and extracted-name score per name in one
    frame; with a herd, per the name the herd knows the read by."""
    frame_best: dict[str, tuple[Reading, float]] = {}
    for reading in readings:
        start, end = 0, len(reading.text)
        if rules.pattern is not None:
            match = re.fullmatch(rules.pattern, reading.text)
            if match is None:
                continue
            # The part that is the name; the reader need not be sure of
            # the rest, such as a small check digit printed after it.
            if match.re.groups:
                start, end = match.span(1)
        name = reading.text[start:end]
        if not name:
            continue
        score = float(min(reading.sure[start:end], default=0.0))
        # A read through the herd's numbers counts however sure the reader was.
        if score < rules.confidence and reading.clear:
            continue
        if herd is not None:
            known = herd(name)
            if known is None:
                continue
            name = known
        prev = frame_best.get(name)
        if prev is None or score > prev[1]:
            frame_best[name] = (reading, score)
    return frame_best


class Readings:
    """What one reader read on a track's pictures. Filled on the readers'
    thread."""

    def __init__(self) -> None:
        self.crops: list[Reading] = []
        self.sure: dict[str, _Sure] = {}
        self.name: str | None = None
        self.kept: datetime | None = None
        self.unkept = False

    def add(
        self,
        readings: Sequence[Reading],
        picture: Image,
        rules: ReaderConfig,
        herd: Herd | None = None,
    ) -> None:
        """Count the names the reader is sure of (at most once per picture),
        each with its surest reading, and keep the tallest finds."""
        frame = _best_frame_readings(readings, rules, herd)
        for name, (reading, score) in frame.items():
            sure = self.sure.get(name) or _Sure(reading, picture, 0, score)
            if score > sure.score:
                sure = replace(sure, reading=reading, picture=picture, score=score)
            self.sure[name] = replace(
                sure,
                times=sure.times + 1,
                clear=sure.clear + reading.clear,
                unique=sure.unique + reading.unique,
            )
        if not readings:
            return
        self.unkept = True
        self.crops = sorted(
            [*self.crops, *readings],
            key=lambda reading: reading.crop.shape[0],
            reverse=True,
        )[: rules.kept_max]
        # Reading yellow tags with the herd, as KoeHerkenning: two reads when
        # the reader was sure of one by itself, one when its sure characters
        # fit one animal only.
        tags = rules.lines is None and herd is not None
        agreed = [
            name
            for name, sure in self.sure.items()
            if sure.times >= rules.reads_min
            or (tags and sure.times >= 2 and sure.clear >= 1)
            or (tags and sure.unique >= 1)
        ]
        self.name = max(agreed, key=lambda name: self.sure[name].times, default=None)

    def record(self, reader: str) -> tuple[ReadRecord, dict[str, Image]]:
        """What to keep in the sighting's folder: the record and its pictures."""
        pictures = {
            f"read-{reader}-{index}.jpg": reading.crop
            for index, reading in enumerate(self.crops, 1)
        }
        crops = [
            ReadCrop(read=reading.text, confidence=round(reading.confidence, 3))
            for reading in self.crops
        ]
        if self.name is None:
            return ReadRecord(crops=crops), pictures
        sure = self.sure[self.name]
        scale = min(1.0, SIDE_MAX / max(sure.picture.shape[:2]))
        picture = sure.picture
        if scale < 1:
            size = (
                max(1, round(picture.shape[1] * scale)),
                max(1, round(picture.shape[0] * scale)),
            )
            picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        pictures |= {
            f"read-{reader}-picture.jpg": picture,
            f"read-{reader}-found.jpg": sure.reading.crop,
        }
        x1, y1, x2, y2 = (round(value * scale) for value in sure.reading.box)
        return ReadRecord(name=self.name, box=(x1, y1, x2, y2), crops=crops), pictures


def worn(reading: Reading, outline: NDArray[np.int32]) -> bool:
    """Whether a find is on the individual with this outline: its middle is
    within the outline or no further from it than half the find's height,
    since a segmentation model may leave what hangs on it, such as a tag, out."""
    x1, y1, x2, y2 = reading.box
    centre = ((x1 + x2) / 2, (y1 + y2) / 2)
    return cv2.pointPolygonTest(outline, centre, measureDist=True) >= (y1 - y2) / 2
