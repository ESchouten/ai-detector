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
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.crops import SIDE_MAX, Image
from aidetector.adapters.individuals.embedding import processor_session
from aidetector.adapters.individuals.records import ReadCrop, ReadRecord
from aidetector.configuration import ReaderConfig

Box = tuple[int, int, int, int]
# Who a read name is, such as the herd's number for an ear tag's; None when
# nobody, so the read does not count.
Herd = Callable[[str], str | None]
# The grey Ultralytics pads a picture with to make it square.
PADDING = 114


@dataclass(frozen=True)
class Reading:
    """One find in a picture: where it is, its pixels with a margin, and what
    it read as, with how sure the reader is of each character."""

    box: Box
    crop: Image
    text: str
    sure: tuple[float, ...]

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


class _Detector:
    def __init__(self, path: str):
        self._session: Any = processor_session(path)
        model_input = self._session.get_inputs()[0]
        self._input = model_input.name
        self.size = int(model_input.shape[2])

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
        rgb = cv2.cvtColor(stretched, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        pixels = ((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None]
        scores = self._session.run(None, {self._input: pixels})[0][0][:, self._read]
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        likely = scores / scores.sum(axis=1, keepdims=True)
        text, sure = "", []
        for position in likely:
            character = int(position.argmax())
            if character == 0:
                break
            text += self._characters[character - 1]
            sure.append(float(position[character]))
        return text, tuple(sure)


class TextReader:
    """The three ONNX Runtime sessions, on the processor.

    Create it outside the inference runtime's scope: the models are small, and
    what they find varies in size. `rules` are its numbers, from the
    configuration, and the three others the models' files.
    """

    def __init__(
        self,
        rules: ReaderConfig,
        finder: str,
        lines: str,
        reader: str,
        herd: Herd | None = None,
    ):
        self.rules = rules
        self.herd = herd
        self._finder = _Detector(finder)
        self._lines = _Detector(lines)
        self._text = _Text(reader, rules.line_margin, rules.characters)

    def read(self, image: Image) -> list[Reading]:
        """The finds that are high enough in a BGR picture, each with what is
        written on it; no text where its line was not found."""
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


@dataclass(frozen=True)
class _Sure:
    """A reading the reader was sure of, in the picture it was on."""

    reading: Reading
    picture: Image
    times: int = 1
    score: float = 0.0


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
        if score < rules.confidence:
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
            sure = self.sure.get(name)
            if sure is None:
                self.sure[name] = _Sure(reading, picture, 1, score)
            elif score > sure.score:
                self.sure[name] = _Sure(reading, picture, sure.times + 1, score)
            else:
                self.sure[name] = replace(sure, times=sure.times + 1)
        if not readings:
            return
        self.unkept = True
        self.crops = sorted(
            [*self.crops, *readings],
            key=lambda reading: reading.crop.shape[0],
            reverse=True,
        )[: rules.kept_max]
        agreed = [
            name for name, sure in self.sure.items() if sure.times >= rules.reads_min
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
