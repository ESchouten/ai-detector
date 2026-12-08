"""Recognise tracked individuals against the names people gave their sightings."""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
from bisect import bisect_left
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from math import hypot
from pathlib import Path
from threading import Event, Lock
from time import monotonic, perf_counter, sleep
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from aidetector.adapters.individuals.coat import CoatModel, Described
from aidetector.adapters.individuals.embedding import EmbeddingModel
from aidetector.adapters.individuals.floors import Floors
from aidetector.adapters.individuals.grouping import group
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import Reader, Reading, around
from aidetector.adapters.individuals.records import (
    CoatRecord,
    ExitsFile,
    Finding,
    Floor,
    FloorsFile,
    Given,
    GroupsFile,
    NamesFile,
    PlacesFile,
    ProvidedFile,
    ReadCrop,
    ReadRecord,
    ReadsRecord,
    SightingGroup,
    SightingRecord,
    Suggestion,
    Tally,
)
from aidetector.adapters.individuals.scoring import (
    Decision,
    Gallery,
    NamedSighting,
    Picture,
    decide_together,
    self_set_threshold,
    with_coat,
)
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.images import encode_jpeg
from aidetector.application.ports import IdentificationUnavailable, camera_id
from aidetector.configuration import (
    IndividualsConfig,
    PicturesConfig,
    ReaderConfig,
)
from aidetector.domain.models import (
    BoundingBox,
    Candidate,
    DetectionEvent,
    Individual,
    Observation,
    inside,
)

logger = logging.getLogger(__name__)
Image = NDArray[np.uint8]
Outline = tuple[tuple[int, int], ...]
# A box as fractions of its picture's width and height, so that detectors
# that analyse the same camera at different sizes can compare theirs.
Place = tuple[float, float, float, float]
SIGHTING_CROPS = 4
CANDIDATES = 3
# Smaller pictures carry too little coat for an embedding.
SIDE_MIN = 48
# Kept pictures are shrunk to this longest side; embedding models take less.
SIDE_MAX = 512
EDGE = 2
COVERED = 0.25
# Outside an outline is painted this grey for the model, as in the pictures the
# models were tested on; people see the pictures whole, with the outline drawn.
BACKGROUND = 127
# Pictures the likeness model is given at once.
BATCH = 16
# Pixels a saved outline may stray from the segmentation's.
OUTLINE_TOLERANCE = 1.0
# The latest unnamed sightings grouped for naming; grouping takes n² memory.
GROUPED_MAX = 1000
# Older unnamed sightings are removed; named ones are kept.
KEPT_MAX = 2 * GROUPED_MAX
# Seconds to wait before putting a sighting's folder in place again: Windows
# refuses while another program, such as a virus scanner, reads a file just
# written in it.
REFUSED = (0.05, 0.2, 0.5)
# Seconds of source time: a track is saved as a sighting once it has been seen
# this long with a whole picture, this long with only partial ones, or once it
# has been gone this long; it is forgotten after the last.
SETTLED = 4.0
PARTIAL = 15.0
GONE = 10.0
FORGOTTEN = 600.0
# Where a track was is kept every PLACED seconds, PLACES_MAX times at most, for
# the events of detectors that do not follow individuals themselves. A track is
# in such an event when at least INSIDE of its box is inside the event's boxes
# on half or more of the event's pictures with boxes that it was there for,
# going by where it was within NEARBY seconds of each, and on OFTEN of them at
# least, or on half of them all in a shorter event. So a track that was only
# there for a part of a long event counts too: the tracker may follow the same
# individual under a new number halfway.
PLACED = 0.5
PLACES_MAX = 1200
INSIDE = 0.5
NEARBY = 1.0
OFTEN = 3
# After its sighting is saved, a track goes on showing the individual from
# other sides. One picture is embedded every LATER seconds of source time, as
# long as fewer than WAITING_MAX wait for the model, and LATER_MAX at most are
# kept, thinned so they stay spread over the track's life. They are written to
# its sighting every KEEPING seconds. Once the sighting has a name they are
# compared against like its pictures; nothing is asked with them.
LATER = 2.0
LATER_MAX = 128
WAITING_MAX = 4
KEEPING = 30.0
# Sightings whose keypoints are remembered for the coat check, a few hundred
# kilobytes a picture.
DESCRIBED_MAX = 64
# Seconds between rewrites of groups.json while new sightings keep coming.
REGROUPING = 30.0
# Seconds between looks at names.json for live pictures.
LOOKING = 1.0
# With a reader, a saved track's picture is read now and then, in source time,
# when the reader has time. What it read is the track's name once the reader
# was sure of it on enough pictures, and the tallest finds are kept as
# pictures; `providers.readers` in the configuration says how often, how sure
# and how many.
# A track that came by a name is followed for a time, or until it has gone. A
# picture of it is taken every so often. The box has to cover a share of the
# frame, a larger one when it touches one edge, and never two, with little of
# it under another box. A picture that is less like those taken before it than
# `same_min`, on average, shows another individual, which the tracker went on
# with: the pictures end before it. While another box covers a share of it, or
# it of the other, no picture is taken, since a tracker may then go on with
# the other one; the first picture after has to be as like those before as
# `contact_same_min`, which asks more; with none before, the model that
# recognises says whether it is the same one when it is sure, and otherwise
# the picture has to be as like the pictures saved of the track before it had
# the name. A tracker may also lose a track and go on with it under a new number:
# a new track near where a followed one was lost moments before goes on under
# its name and with its pictures when it is as like them as after a touch. Of
# the pictures the ones are kept that are less like every picture kept under
# the name than `alike_max`, and they are saved as a sighting with the name:
# what differs teaches a model most, be it another side, another light or
# another place, and a name whose looks are all kept keeps no more, so nothing
# else limits how many are kept. Being few and unlike each other, all of them
# are compared against. How alike two pictures are says a model of its own,
# which need not know the individuals: the one that recognises them was taught
# to find one individual's pictures alike. It sees a picture as the other
# models do, grey outside the outline, but in a square of that grey instead of
# stretched to one.
# It and each of these numbers are among `pictures` in the configuration,
# which an identity preset sets.
# Who gave a name when it was a person, whose word stands above any identity
# provider's.
PERSON = "person"


@dataclass(frozen=True)
class Known:
    signature: tuple[int, int, int] | None
    names: dict[str, str]
    gallery: Gallery
    threshold: float | None
    # With a coat check: the threshold for scores with shared coat details
    # added, once it is set for these names or for the names before them.
    coat_threshold: float | None = None
    # The sightings among `names` whose name an identity provider gave.
    provided: frozenset[str] = frozenset()
    # The sightings without a name that a person threw away.
    discarded: frozenset[str] = frozenset()


_NOTHING_KNOWN = Known(None, {}, Gallery.of(()), None)
# What a sighting has for embeddings where no model recognises individuals.
_NO_VECTORS = np.empty((0, 0), np.float32)


def _mean(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)


def _ranked(
    gallery: Gallery, vectors: NDArray[np.float32], first: str | None = None
) -> list[tuple[str, float]]:
    if not gallery.names:
        return []
    scores = gallery.scores(vectors)
    order = [int(i) for i in np.argsort(-scores, kind="stable")]
    if first in gallery.names:
        given = gallery.names.index(first)
        order = [given, *(i for i in order if i != given)]
    return [(gallery.names[i], float(scores[i])) for i in order[:CANDIDATES]]


def _covered(box: BoundingBox, others: Sequence[BoundingBox]) -> bool:
    area = (box.x2 - box.x1) * (box.y2 - box.y1)
    for other in others:
        if other is box:
            continue
        width = min(box.x2, other.x2) - max(box.x1, other.x1)
        height = min(box.y2, other.y2) - max(box.y1, other.y1)
        if width > 0 and height > 0 and width * height > COVERED * area:
            return True
    return False


def _under(box: BoundingBox, others: Sequence[BoundingBox]) -> float:
    """The share of the box that lies inside the others' outlines: what of
    the picture another fills. One without an outline counts with its box.
    Boxes lie over each other long before the individuals in them do."""
    under = np.zeros((box.y2 - box.y1, box.x2 - box.x1), np.uint8)
    for other in others:
        if other is box:
            continue
        if other.outline:
            points = np.asarray(other.outline, np.int32) - (box.x1, box.y1)
            cv2.drawContours(under, [points], -1, 1, cv2.FILLED)
        else:
            cv2.rectangle(
                under,
                (other.x1 - box.x1, other.y1 - box.y1),
                (other.x2 - box.x1, other.y2 - box.y1),
                1,
                cv2.FILLED,
            )
    return float(under.mean())


def _cut(image: Image, box: BoundingBox) -> tuple[Image, Outline]:
    """The box's pixels, and the outline within them when a segmentation model
    gave one."""
    height, width = image.shape[:2]
    top, left = max(0, box.y1), max(0, box.x1)
    crop = image[top : min(height, box.y2), left : min(width, box.x2)].copy()
    scale = min(1.0, SIDE_MAX / max(crop.shape[:2]))
    if scale < 1:
        size = (
            max(1, round(crop.shape[1] * scale)),
            max(1, round(crop.shape[0] * scale)),
        )
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    if not box.outline:
        return crop, ()
    points = np.rint((np.asarray(box.outline) - (left, top)) * scale).astype(np.int32)
    simple = cv2.approxPolyDP(points, OUTLINE_TOLERANCE, closed=True).reshape(-1, 2)
    return crop, tuple((int(x), int(y)) for x, y in simple)


def _masked(picture: Image, outline: Sequence[Sequence[int]]) -> Image:
    """What the model sees: everything outside the outline grey, so neighbours
    in the box do not count towards this individual."""
    if not outline:
        return picture
    inside = np.zeros(picture.shape[:2], np.uint8)
    cv2.drawContours(inside, [np.asarray(outline, np.int32)], -1, 255, cv2.FILLED)
    masked = picture.copy()
    masked[inside == 0] = BACKGROUND
    return masked


def _padded(picture: Image) -> Image:
    """A picture in a grey square, so the likeness model, which takes square
    pictures, sees the individual in its own proportions."""
    height, width = picture.shape[:2]
    side = max(height, width)
    padded = np.full((side, side, 3), BACKGROUND, np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    padded[top : top + height, left : left + width] = picture
    return padded


def _model_pictures(folder: Path, record: SightingRecord) -> list[Image]:
    """A saved sighting's pictures as the models see them."""
    images = [
        cv2.imread(str(folder / f"crop-{index}.jpg"))
        for index in range(1, record.crops + 1)
    ]
    if any(image is None for image in images):
        raise IdentificationUnavailable(
            f"Pictures of sighting {record.id} cannot be read"
        )
    outlines = record.outlines or [[]] * record.crops
    return [
        _masked(image, outline) for image, outline in zip(images, outlines, strict=True)
    ]


class CoatCheck:
    """The coat details a saved sighting shares with pictures of named individuals.

    Keypoints are found in the pictures a sighting saved, and remembered for
    the latest DESCRIBED_MAX sightings; any thread may ask. A named sighting's
    counts are kept in its folder, so only new pairs of pictures are compared
    after a restart. Once `stopping` is set, comparisons that have not begun
    are not worth their seconds.
    """

    def __init__(self, model: CoatModel, sightings: Path):
        self.model = model
        self.sightings = sightings
        self.stopping = Event()
        self._described: OrderedDict[str, list[Described]] = OrderedDict()
        self._describing = Lock()

    def _details(self, sighting: str) -> list[Described]:
        with self._describing:
            if sighting in self._described:
                self._described.move_to_end(sighting)
                return self._described[sighting]
            folder = self.sightings / sighting
            try:
                record = SightingRecord.model_validate_json(
                    (folder / "sighting.json").read_bytes()
                )
            except OSError as error:
                raise IdentificationUnavailable(
                    f"Cannot read sighting {sighting}: {error}"
                ) from error
            except ValidationError as error:
                raise IdentificationUnavailable(
                    f"Sighting {sighting} is invalid"
                ) from error
            described = [
                self.model.describe(picture)
                for picture in _model_pictures(folder, record)
            ]
            self._described[sighting] = described
            if len(self._described) > DESCRIBED_MAX:
                self._described.popitem(last=False)
            return described

    def similarities(
        self,
        sighting: str,
        vectors: NDArray[np.float32],
        gallery: Gallery,
        shared: dict[Picture, int],
    ) -> NDArray[np.float32]:
        """A saved sighting's similarity to each name, with the coat details it
        shares with the names it resembles most: per name, those of the best
        pair of pictures. `shared` remembers the sighting's count for every
        picture it was compared with."""
        similarities = gallery.similarities(vectors)
        counts = {}
        for owner, pictures in gallery.shortlist(vectors, similarities).items():
            for picture in pictures:
                if picture not in shared:
                    other = self._details(picture[0])[picture[1]]
                    shared[picture] = max(
                        self.model.shared(own, other) for own in self._details(sighting)
                    )
            counts[owner] = max(shared[picture] for picture in pictures)
        return with_coat(similarities, counts)

    def kept(self, sighting: str) -> dict[Picture, int]:
        """The counts kept for a sighting; none before it was first compared."""
        stored = self.sightings / sighting / f"coat-{self.model.key}.json"
        try:
            record = CoatRecord.model_validate_json(stored.read_bytes())
        except FileNotFoundError:
            return {}
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot read the coat details of sighting {sighting}: {error}"
            ) from error
        except ValidationError as error:
            raise IdentificationUnavailable(
                f"The coat details of sighting {sighting} are invalid"
            ) from error
        return {
            (other, place): count
            for other, places in record.shared.items()
            for place, count in places.items()
        }

    def keep(self, sighting: str, shared: Mapping[Picture, int]) -> None:
        """Replace the counts kept for a sighting; one removed meanwhile keeps
        nothing."""
        record = CoatRecord(shared={})
        for (other, place), count in shared.items():
            record.shared.setdefault(other, {})[place] = count
        stored = self.sightings / sighting / f"coat-{self.model.key}.json"
        pending = stored.with_suffix(f".{uuid4().hex}.tmp")
        try:
            pending.write_text(record.model_dump_json(), encoding="utf-8")
            pending.replace(stored)
        except FileNotFoundError:
            return
        except OSError as error:
            pending.unlink(missing_ok=True)
            raise IdentificationUnavailable(
                f"Cannot save a sighting's coat details: {error}"
            ) from error


class _Stopping(Exception):
    """The register is closing while the coat check's threshold is being set."""


@dataclass(frozen=True)
class _Seen:
    area: int
    moment: datetime
    picture: Image
    outline: Outline
    vector: NDArray[np.float32] | None = None
    # Nothing was in the way: it shows the individual well enough to keep.
    clear: bool = True


class _Pictures:
    """A track's best pictures so far, cut out as they come, so no frame is kept.

    Whole pictures, away from the frame's edge and not largely covered by
    another box, come first, largest first and spread over time so they show
    different moments; others only make up the number. Each keeps its
    outline, when a segmentation model gave one.
    """

    def __init__(self, count: int = SIGHTING_CROPS):
        self.count = count
        self._clear: list[_Seen] = []
        self._other: list[_Seen] = []

    def add(self, observation: Observation, box: BoundingBox) -> None:
        width, height = box.x2 - box.x1, box.y2 - box.y1
        if min(width, height) < SIDE_MIN:
            return
        frame_height, frame_width = observation.image.shape[:2]
        clear = (
            box.x1 > EDGE
            and box.y1 > EDGE
            and box.x2 < frame_width - EDGE
            and box.y2 < frame_height - EDGE
            and not _covered(box, observation.boxes)
        )
        kept, room = (
            (self._clear, 2 * self.count) if clear else (self._other, self.count)
        )
        # Only the best `room` can be chosen, so only those are cut out.
        if len(kept) == room and width * height <= kept[-1].area:
            return
        kept.append(
            _Seen(width * height, observation.date, *_cut(observation.image, box))
        )
        kept.sort(key=lambda seen: seen.area, reverse=True)
        del kept[room:]

    @property
    def whole(self) -> bool:
        return bool(self._clear)

    def chosen(self) -> list[_Seen]:
        pool = sorted(self._clear, key=lambda seen: seen.moment)
        picks = np.linspace(0, len(pool) - 1, min(self.count, len(pool))).round()
        chosen = [pool[int(index)] for index in np.unique(picks)]
        return chosen + self._other[: self.count - len(chosen)]


class _Visit:
    """The pictures of a track that is followed since it came by a name, as
    they come: one every so often to keep, and while another individual is
    in the way one that only says whether the track still shows the same."""

    def __init__(self, rules: PicturesConfig) -> None:
        self.rules = rules
        self.pictures: list[_Seen] = []
        # When the last picture to keep was taken.
        self._clear: datetime | None = None
        # Its first pictures as the model sees them that says whether they
        # show one individual, which looks at each once, on the register's
        # thread.
        self._same: list[NDArray[np.float32]] = []
        # How often no picture to keep could be taken, by what was in the
        # way, for the log: it says which rule keeps an individual's pictures
        # away.
        self.missed: Counter[str] = Counter()

    def _hidden(self, observation: Observation, box: BoundingBox) -> str | None:
        """What keeps a picture from showing the individual at all, if
        anything."""
        rules = self.rules.visit
        frame_height, frame_width = observation.image.shape[:2]
        width, height = box.x2 - box.x1, box.y2 - box.y1
        edges = (
            (box.x1 <= EDGE)
            + (box.y1 <= EDGE)
            + (box.x2 >= frame_width - EDGE)
            + (box.y2 >= frame_height - EDGE)
        )
        area_min = rules.edge_area_min if edges else rules.area_min
        if edges > 1:
            return "at two edges"
        if (
            min(width, height) < SIDE_MIN
            or width * height < area_min * frame_width * frame_height
        ):
            return "too small"
        return None

    def add(self, observation: Observation, box: BoundingBox) -> None:
        """Take a picture when it is time for one: one to keep when the last
        such is old enough, and with another box in the way one that is not
        kept when the last picture of either kind is."""
        rules = self.rules.visit
        hidden = self._hidden(observation, box)
        if hidden is not None:
            self.missed[hidden] += 1
            return
        crowded = (
            "partly under another"
            if _under(box, observation.boxes) > rules.covered_max
            else None
        )
        last = self._clear
        if crowded is not None:
            self.missed[crowded] += 1
            last = self.pictures[-1].moment if self.pictures else None
        if (
            last is not None
            and (observation.date - last).total_seconds() < rules.interval
        ):
            return
        width, height = box.x2 - box.x1, box.y2 - box.y1
        self.pictures.append(
            _Seen(
                width * height,
                observation.date,
                *_cut(observation.image, box),
                clear=crowded is None,
            )
        )
        if crowded is None:
            self._clear = observation.date

    def same(
        self, see: Callable[[Sequence[Image]], NDArray[np.float32]]
    ) -> tuple[list[_Seen], NDArray[np.float32]]:
        """Its pictures so far, and how `see` sees each."""
        pictures = list(self.pictures)
        if len(pictures) > len(self._same):
            new = pictures[len(self._same) :]
            self._same.extend(
                see([_masked(seen.picture, seen.outline) for seen in new])
            )
        return pictures, np.stack(self._same[: len(pictures)])


def _tracked(
    observation: Observation, labels: frozenset[str]
) -> Iterator[tuple[int, str, BoundingBox]]:
    for box in observation.boxes:
        if box.track_id is not None and box.label is not None and box.label in labels:
            yield box.track_id, box.label, box


@dataclass(frozen=True)
class _Sighting:
    id: str
    vectors: NDArray[np.float32]


class _Later:
    """Embeddings of a track's pictures after its sighting, spread over its life.

    Filled on the register's thread; `spacing` and `unkept` are also read while
    observing.
    """

    def __init__(self) -> None:
        self.vectors: list[NDArray[np.float32]] = []
        self.spacing = LATER
        self.unkept = False

    def add(
        self,
        vector: NDArray[np.float32],
        sighting: _Sighting,
        beside: Sequence[NDArray[np.float32]],
    ) -> None:
        """Keep a picture, unless it looks more like a sighting seen beside this
        track: a tracker's number can jump to a neighbour, whose pictures must
        not count for this one. Her own other sides do count, however little
        they look like her first pictures."""
        known = np.concatenate(
            [sighting.vectors, *(kept[None] for kept in self.vectors)]
        )
        own = float((known @ vector).max())
        if any(float((other @ vector).max()) > own for other in beside):
            return
        self.vectors.append(vector)
        self.unkept = True
        if len(self.vectors) > LATER_MAX:
            del self.vectors[1::2]
            self.spacing *= 2


@dataclass(frozen=True)
class _Sure:
    """A reading the reader was sure of, in the picture it was on."""

    reading: Reading
    picture: Image
    times: int = 1


class _Readings:
    """What one reader read on a track's pictures. Filled on the readers'
    thread."""

    def __init__(self) -> None:
        self.crops: list[Reading] = []
        self.sure: dict[str, _Sure] = {}
        self.name: str | None = None
        self.kept: datetime | None = None
        self.unkept = False

    def add(
        self, readings: Sequence[Reading], picture: Image, rules: ReaderConfig
    ) -> None:
        """Count the names the reader is sure of, each with its surest
        reading, and keep the tallest finds."""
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
            if not name or min(reading.sure[start:end]) < rules.confidence:
                continue
            sure = self.sure.get(name)
            if sure is None:
                self.sure[name] = _Sure(reading, picture)
            elif reading.confidence > sure.reading.confidence:
                self.sure[name] = _Sure(reading, picture, sure.times + 1)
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


def _worn(reading: Reading, outline: NDArray[np.int32]) -> bool:
    """Whether a find is on the individual with this outline: its middle is
    within the outline or no further from it than half the find's height,
    since a segmentation model may leave what hangs on it, such as a tag, out."""
    x1, y1, x2, y2 = reading.box
    centre = ((x1 + x2) / 2, (y1 + y2) / 2)
    return cv2.pointPolygonTest(outline, centre, measureDist=True) >= (y1 - y2) / 2


def _individual(
    track_id: int,
    label: str,
    sighting: _Sighting,
    names: Sequence[str],
    decision: Decision,
    given: int | None,
) -> Individual:
    order = [
        int(i)
        for i in np.argsort(-decision.scores, kind="stable")
        if np.isfinite(decision.scores[i])
    ]
    # A name a person gave this very sighting outranks any comparison.
    if given is not None:
        order = [given, *(i for i in order if i != given)]
    candidates = tuple(
        Candidate(names[i], float(decision.scores[i])) for i in order[:CANDIDATES]
    )
    return Individual(track_id, label, sighting.id, candidates, decision.recognised)


class _Spare:
    """Work for one thread that can be skipped: no more is taken while
    WAITING_MAX jobs wait for it."""

    def __init__(self, work: ThreadPoolExecutor, report: Callable[[Future], None]):
        self._work = work
        self._report = report
        self._waiting = 0
        self._counting = Lock()

    @property
    def free(self) -> bool:
        return self._waiting < WAITING_MAX

    def submit(self, job: Callable[[], None]) -> None:
        def run() -> None:
            try:
                job()
            finally:
                with self._counting:
                    self._waiting -= 1

        with self._counting:
            self._waiting += 1
        self._work.submit(run).add_done_callback(self._report)


class Register:
    """Named individuals and saved sightings in one folder, shared by every detector.

    Names are read again whenever names.json changes, so people can name
    sightings while monitoring runs, and whenever an identity provider named
    one. Embeddings are kept per model file; a
    named sighting without one for the current model is embedded again from
    its pictures. Without a model, sightings are saved and named all the same,
    and nothing is recognised: a track goes by the name it was given itself.
    Which pictures of a named track are kept says the likeness model, which
    runs on the processor.
    Sightings are embedded and saved one at a time on the register's
    own thread, so detection never waits for the model. With a coat check, a
    second thread sets the threshold for its scores and compares the coats of
    tracks on live pictures. With readers, a third reads the names on
    tracks' pictures.
    """

    def __init__(
        self,
        directory: Path,
        model: EmbeddingModel | None,
        likeness: EmbeddingModel,
        config: IndividualsConfig,
        coat: CoatModel | None = None,
        readers: Mapping[str, Reader] | None = None,
    ):
        self.directory = directory
        self.model = model
        self.likeness = likeness
        self.coat = None if coat is None else CoatCheck(coat, self.sightings)
        self.readers = readers or {}
        self.labels = frozenset(config.labels)
        self.precision = config.precision
        self.rules = config.pictures
        labels = ", ".join(sorted(self.labels))
        if model is None:
            logger.info(
                "Following individuals of %s in tracking detectors, without a "
                "model that recognises them",
                labels,
            )
        else:
            logger.info(
                "Recognising individuals of %s in tracking detectors; model %s on %s",
                labels,
                model.key,
                ", ".join(model.providers),
            )
        logger.info(
            "Keeping the pictures of a named individual that differ, as model %s "
            "sees them, on the processor",
            likeness.key,
        )
        if coat is not None:
            logger.info("Comparing coat details too, on the processor")
        if self.readers:
            logger.info(
                "Reading names too, on the processor, with %s",
                ", ".join(self.readers),
            )
        self._lock = Lock()
        self._known = _NOTHING_KNOWN
        self._index: dict[str, tuple[str, NDArray[np.float32]]] | None = None
        # The names tracks had when their pictures were kept, oldest first;
        # read from provided.json once.
        self._provided: dict[str, Given] | None = None
        # Per source and place, how the naming at an identity provider's place goes.
        self._tallies: dict[str, dict[str, Tally]] = {}
        self._work = ThreadPoolExecutor(1, thread_name_prefix="individuals")
        # Pictures that can be skipped: a track's later ones, on the register's
        # thread, and those the readers read, on their own.
        self.sides = _Spare(self._work, _report_failure)
        self._reading = ThreadPoolExecutor(1, thread_name_prefix="individuals-read")
        self.reading = _Spare(self._reading, _report_reading_failure)
        # The later pictures of named sightings.
        self._later: dict[str, NDArray[np.float32]] = {}
        self._richer = 0
        # The coat details each named sighting shares with the others' pictures.
        self._shared: dict[str, dict[Picture, int]] = {}
        self._coats = ThreadPoolExecutor(1, thread_name_prefix="individuals-coat")
        self._grouping = Lock()
        self._ungrouped = False
        self._regrouped = monotonic()

    @property
    def sightings(self) -> Path:
        return self.directory / "sightings"

    def _vectors(
        self, model: EmbeddingModel, sighting: Path, record: SightingRecord
    ) -> NDArray[np.float32]:
        stored = sighting / f"vectors-{model.key}.npy"
        if stored.exists():
            return np.load(stored)
        vectors = model.embed(_model_pictures(sighting, record))
        np.save(stored, vectors)
        return vectors

    def _later_vectors(self, model: str, sighting: str) -> NDArray[np.float32] | None:
        """A named sighting's later pictures as embeddings, read once."""
        if sighting not in self._later:
            stored = self.sightings / sighting / f"later-{model}.npy"
            if not stored.exists():
                return None
            vectors = np.load(stored).astype(np.float32)
            self._later[sighting] = vectors / np.linalg.norm(
                vectors, axis=1, keepdims=True
            )
        return self._later[sighting]

    def _provided_names(self) -> dict[str, Given]:
        if self._provided is None:
            try:
                content = (self.directory / "provided.json").read_bytes()
            except FileNotFoundError:
                self._provided = {}
            else:
                self._provided = ProvidedFile.model_validate_json(content).names
        return self._provided

    def _load(self) -> Known:
        path = self.directory / "names.json"
        given = self._provided_names()
        try:
            status = path.stat()
        except FileNotFoundError:
            status = None
        if status is None and not given:
            return _NOTHING_KNOWN
        stamp = (0, 0) if status is None else (status.st_mtime_ns, status.st_size)
        signature = (*stamp, self._richer)
        if signature == self._known.signature:
            return self._known
        file = (
            NamesFile()
            if status is None
            else NamesFile.model_validate_json(path.read_bytes())
        )
        # A person's own name for a sighting, or none, comes before a provider's.
        provided = {
            sighting: said.name
            for sighting, said in given.items()
            if sighting not in file.names and sighting not in file.unnamed
        }
        names = provided | file.names
        discarded = frozenset(file.discarded) - names.keys()
        if discarded - self._known.discarded:
            # Removed with the old ones, when sightings are next grouped.
            with self._grouping:
                self._ungrouped = True
        model = self.model
        if model is None:
            return Known(
                signature,
                names,
                Gallery.of(()),
                None,
                provided=frozenset(provided),
                discarded=discarded,
            )
        confirmed = set(file.confirmed)
        self._later = {
            sighting: vectors
            for sighting, vectors in self._later.items()
            if sighting in names
        }
        named: list[NamedSighting] = []
        means = {
            sighting: mean for sighting, (_, mean) in self._sighting_index().items()
        }
        for sighting_id, name in names.items():
            sighting = self.sightings / sighting_id
            try:
                record = SightingRecord.model_validate_json(
                    (sighting / "sighting.json").read_bytes()
                )
            except FileNotFoundError:
                logger.warning("Named sighting %s no longer exists", sighting_id)
                continue
            vectors = self._vectors(model, sighting, record)
            named.append(
                NamedSighting(
                    sighting_id,
                    name,
                    record.seen[:10],
                    vectors,
                    self._later_vectors(model.key, sighting_id),
                    # Nor with a provider's: every visit brings more of them,
                    # and asking with them all takes too long.
                    sighting_id not in confirmed and sighting_id not in provided,
                )
            )
            means[sighting_id] = _mean(vectors)
        # The embedding adapts around every sighting kept, named or not.
        centre = np.mean(list(means.values()), axis=0) if means else None
        gallery = Gallery.of(named, centre)
        threshold = self_set_threshold(named, self.precision)
        logger.info(
            "Named individuals: %d from %d sighting(s) and %d later picture(s); "
            "naming threshold %s",
            len(gallery.names),
            len(named),
            sum(
                0 if sighting.later is None else len(sighting.later)
                for sighting in named
            ),
            "not set yet" if threshold is None else f"{threshold:.3f}",
        )
        known = Known(
            signature,
            names,
            gallery,
            threshold,
            None if threshold is None else self._known.coat_threshold,
            frozenset(provided),
            discarded,
        )
        if self.coat is not None:
            self._coats.submit(
                self._set_coat_threshold, self.coat, known, named
            ).add_done_callback(_report_coat_failure)
        return known

    def _set_coat_threshold(
        self, coat: CoatCheck, known: Known, named: Sequence[NamedSighting]
    ) -> None:
        """Set the threshold for scores with the coat check, as the plain one is
        set. Comparing every named sighting's coat takes minutes the first
        time; until then the threshold of the names before stands. The counts
        are kept as they are made, so a restart goes on where this one stopped."""
        with self._lock:
            if self._known is not known:
                # The names changed again; their own threshold follows.
                return
        self._shared = {
            sighting.id: self._shared[sighting.id]
            if sighting.id in self._shared
            else coat.kept(sighting.id)
            for sighting in named
        }

        def compare(sighting: NamedSighting, gallery: Gallery) -> NDArray[np.float32]:
            if coat.stopping.is_set():
                raise _Stopping
            shared = self._shared[sighting.id]
            before = len(shared)
            similarities = coat.similarities(
                sighting.id, sighting.vectors, gallery, shared
            )
            if len(shared) > before:
                coat.keep(sighting.id, shared)
            return similarities

        started = perf_counter()
        try:
            threshold = self_set_threshold(named, self.precision, compare=compare)
        except _Stopping:
            return
        with self._lock:
            self._known = replace(self._known, coat_threshold=threshold)
        logger.info(
            "Naming threshold with the coat check %s, after %.0fs",
            "not set yet" if threshold is None else f"{threshold:.3f}",
            perf_counter() - started,
        )

    def _refresh(self) -> Known:
        try:
            self._known = self._load()
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot read named sightings: {error}"
            ) from error
        except ValidationError as error:
            raise IdentificationUnavailable("Named sightings are invalid") from error
        return self._known

    def known(self) -> Known:
        """The named individuals; the same object until names.json changes."""
        with self._lock:
            return self._refresh()

    @property
    def latest(self) -> Known:
        """The named individuals as last read, without looking for changes."""
        return self._known

    def _sighting_index(self) -> dict[str, tuple[str, NDArray[np.float32]]]:
        """When each sighting with the current model's embeddings was seen, and
        its mean embedding; read from the folder once, then kept up to date.
        Without a model, every sighting, without embedding."""
        if self._index is None:
            self._index = {}
            folders = self.sightings.iterdir() if self.sightings.is_dir() else ()
            for folder in folders:
                if folder.name.startswith("."):
                    continue
                if self.model is None:
                    mean = _NO_VECTORS
                elif (stored := folder / f"vectors-{self.model.key}.npy").exists():
                    mean = _mean(np.load(stored))
                else:
                    continue
                record = SightingRecord.model_validate_json(
                    (folder / "sighting.json").read_bytes()
                )
                self._index[record.id] = (record.seen, mean)
        return self._index

    def _remove(self, sighting: str) -> None:
        """Take a sighting's folder away whole, so readers never see it half gone."""
        staging = self.sightings / ".pending"
        staging.mkdir(parents=True, exist_ok=True)
        removed = staging / f"removed-{sighting}"
        (self.sightings / sighting).rename(removed)
        shutil.rmtree(removed)

    def regroup(self) -> None:
        """Write groups.json from the latest unnamed sightings; remove the oldest
        unnamed ones beyond those kept, and the ones a person threw away."""
        with self._lock:
            known = self._refresh()
            try:
                index = self._sighting_index()
                unnamed = sorted(
                    (
                        (seen, sighting)
                        for sighting, (seen, _) in index.items()
                        if sighting not in known.names
                        and sighting not in known.discarded
                    ),
                    reverse=True,
                )
                removed = [sighting for _, sighting in unnamed[KEPT_MAX:]]
                unnamed = unnamed[:KEPT_MAX]
                # A sighting thrown away may be one of another model, which the
                # index leaves out, and stays listed after it is gone.
                removed += [
                    sighting
                    for sighting in known.discarded
                    if (self.sightings / sighting).is_dir()
                ]
                for sighting in removed:
                    index.pop(sighting, None)
                    self._remove(sighting)
                # A person may have taken a provider's name off one of them.
                provided = self._provided_names()
                gone = [sighting for sighting in removed if sighting in provided]
                for sighting in gone:
                    del provided[sighting]
                if gone:
                    self._keep_provided(provided)
                if (model := self.model) is None:
                    # Nothing says which look alike: each is listed on its own.
                    return
                unnamed = unnamed[:GROUPED_MAX]
                groups = []
                if unnamed:
                    vectors = np.stack([index[sighting][1] for _, sighting in unnamed])
                    for members in group(vectors):
                        groups.append(
                            SightingGroup(
                                sightings=[unnamed[i][1] for i in members],
                                suggestions=[
                                    Suggestion(name=name, score=score)
                                    for name, score in _ranked(
                                        known.gallery, vectors[members]
                                    )
                                ],
                            )
                        )
                path = self.directory / "groups.json"
                pending = path.with_suffix(f".{uuid4().hex}.tmp")
                pending.write_text(
                    GroupsFile(model=model.key, groups=groups).model_dump_json(),
                    encoding="utf-8",
                )
                pending.replace(path)
            except (OSError, ValidationError) as error:
                raise IdentificationUnavailable(
                    f"Cannot group sightings for naming: {error}"
                ) from error

    def _keep_provided(self, provided: Mapping[str, Given]) -> None:
        path = self.directory / "provided.json"
        pending = path.with_suffix(f".{uuid4().hex}.tmp")
        pending.write_text(
            ProvidedFile(names=dict(provided)).model_dump_json(), encoding="utf-8"
        )
        pending.replace(path)

    def findings(self) -> dict[str, dict[str, Finding]]:
        """Per camera source and place, what was kept of finding its exit."""
        try:
            content = (self.directory / "exits.json").read_bytes()
        except FileNotFoundError:
            return {}
        try:
            return ExitsFile.model_validate_json(content).exits
        except ValidationError:
            logger.warning(
                "What was kept of where places let their individuals out is "
                "not understood; finding it again"
            )
            return {}

    def keep_finding(self, source: str, place: str, finding: Finding) -> None:
        """Keep what is counted to find a place's exit on a camera, and the
        exit once found: for the next run, and for the web application to
        show. Only this place's is written, over the file as it is now: a
        person may have had another's taken out to have it found again."""
        path = self.directory / "exits.json"
        pending = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            exits = self.findings()
            exits.setdefault(source, {})[place] = finding
            self.directory.mkdir(parents=True, exist_ok=True)
            pending.write_text(
                ExitsFile(exits=exits).model_dump_json(), encoding="utf-8"
            )
            pending.replace(path)
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep where a place lets its individuals out: {error}"
            ) from error

    def floors(self) -> dict[str, dict[str, Floor]]:
        """Per two camera sources, what was kept of finding the floor they
        share."""
        try:
            content = (self.directory / "floors.json").read_bytes()
        except FileNotFoundError:
            return {}
        try:
            return FloorsFile.model_validate_json(content).floors
        except ValidationError:
            logger.warning(
                "What was kept of the floor cameras share is not understood; "
                "finding it again"
            )
            return {}

    def keep_floor(self, first: str, second: str, floor: Floor) -> None:
        """Keep what is counted to find the floor two cameras share, for the
        next run. Only theirs is written, over the file as it is now."""
        path = self.directory / "floors.json"
        pending = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            floors = self.floors()
            floors.setdefault(first, {})[second] = floor
            self.directory.mkdir(parents=True, exist_ok=True)
            pending.write_text(
                FloorsFile(floors=floors).model_dump_json(), encoding="utf-8"
            )
            pending.replace(path)
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep the floor cameras share: {error}"
            ) from error

    def keep_tallies(self, source: str, tallies: Mapping[str, tuple[int, int]]) -> None:
        """Write for the web application how many individuals each place on a
        camera let out and how many of them got the name, so a person sees
        whether the place is marked at the right spot."""
        self._tallies[source] = {
            place: Tally(left=left, named=named)
            for place, (left, named) in tallies.items()
        }
        path = self.directory / "places.json"
        pending = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            # The first tally comes before the first sighting makes the folder.
            self.directory.mkdir(parents=True, exist_ok=True)
            pending.write_text(
                PlacesFile(places=self._tallies).model_dump_json(), encoding="utf-8"
            )
            pending.replace(path)
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep how a place's naming goes: {error}"
            ) from error

    def alike(self, pictures: Sequence[Image]) -> NDArray[np.float32]:
        """How the likeness model sees pictures that are grey outside their
        outline, a few at a time, so a long visit takes no more memory than a
        short one."""
        return np.concatenate(
            [
                self.likeness.embed(
                    [_padded(picture) for picture in pictures[start : start + BATCH]]
                )
                for start in range(0, len(pictures), BATCH)
            ]
        )

    def same(self, pictures: Sequence[Image]) -> NDArray[np.float32]:
        """How such pictures are seen by the model that says whether two show
        one individual: the one that recognises, and without it the likeness
        model."""
        if self.model is None:
            return self.alike(pictures)
        return np.concatenate(
            [
                self.model.embed(pictures[start : start + BATCH])
                for start in range(0, len(pictures), BATCH)
            ]
        )

    def alike_of(self, sighting: str) -> NDArray[np.float32] | None:
        """A saved sighting's pictures as the likeness model sees them, which
        is kept beside the sighting once seen; None once the sighting is
        gone. On the register's thread."""
        folder = self.sightings / sighting
        try:
            record = SightingRecord.model_validate_json(
                (folder / "sighting.json").read_bytes()
            )
        except FileNotFoundError:
            return None
        stored = folder / f"likeness-{self.likeness.key}.npy"
        if not stored.exists():
            np.save(stored, self.alike(_model_pictures(folder, record)))
        return np.load(stored)

    def kept_of(self, name: str) -> list[NDArray[np.float32]]:
        """Every picture kept under a name as the likeness model sees it, per
        sighting."""
        with self._lock:
            named = [
                sighting
                for sighting, called in self._refresh().names.items()
                if called == name
            ]
        seen = (self.alike_of(sighting) for sighting in named)
        return [vectors for vectors in seen if vectors is not None]

    def provide(self, sighting: str, given: Given) -> None:
        """Give a saved sighting the name its track had."""
        with self._lock:
            try:
                provided = self._provided_names()
                provided[sighting] = given
                self._keep_provided(provided)
            except OSError as error:
                raise IdentificationUnavailable(
                    f"Cannot keep a track's name: {error}"
                ) from error
            self._richer += 1

    def unname(self, sightings: Collection[str]) -> None:
        """Take off the names these sightings were kept under; they wait to
        be named like any other."""
        with self._lock:
            provided = self._provided_names()
            named = [sighting for sighting in sightings if sighting in provided]
            if not named:
                return
            for sighting in named:
                del provided[sighting]
            try:
                self._keep_provided(provided)
            except OSError as error:
                raise IdentificationUnavailable(
                    f"Cannot take a track's name off: {error}"
                ) from error
            self._richer += 1
        with self._grouping:
            self._ungrouped = True

    def save(
        self,
        record: SightingRecord,
        images: Sequence[Image],
        vectors: NDArray[np.float32],
        given: Given | None = None,
    ) -> None:
        """Publish a sighting's folder whole, so readers never see it half
        written; with the name its track had, if it had one. Without a model
        there are no embeddings to keep."""
        model = self.model
        staging = self.sightings / ".pending"
        try:
            staging.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix="sighting-", dir=staging
            ) as pending:
                folder = Path(pending)
                for index, image in enumerate(images, start=1):
                    (folder / f"crop-{index}.jpg").write_bytes(encode_jpeg(image, 90))
                if model is not None:
                    np.save(folder / f"vectors-{model.key}.npy", vectors)
                (folder / "sighting.json").write_text(
                    record.model_dump_json(), encoding="utf-8"
                )
                for wait in (*REFUSED, None):
                    try:
                        folder.rename(self.sightings / record.id)
                        break
                    except PermissionError:
                        if wait is None:
                            raise
                        sleep(wait)
        except (OSError, MediaError) as error:
            raise IdentificationUnavailable(f"Cannot save sighting: {error}") from error
        with self._lock:
            if self._index is not None:
                self._index[record.id] = (
                    record.seen,
                    vectors if model is None else _mean(vectors),
                )
        if given is not None:
            self.provide(record.id, given)
        with self._grouping:
            self._ungrouped = True

    def keep_later(self, sighting: str, vectors: NDArray[np.float32]) -> None:
        """Replace the embeddings of a sighting's later pictures; a sighting
        removed meanwhile keeps nothing."""
        if self.model is None:
            return
        stored = self.sightings / sighting / f"later-{self.model.key}.npy"
        pending = stored.with_suffix(f".{uuid4().hex}.tmp")
        try:
            with pending.open("wb") as file:
                np.save(file, vectors.astype(np.float16))
            pending.replace(stored)
        except FileNotFoundError:
            return
        except OSError as error:
            pending.unlink(missing_ok=True)
            raise IdentificationUnavailable(
                f"Cannot save a sighting's later pictures: {error}"
            ) from error
        with self._lock:
            if sighting in self._known.names:
                self._later[sighting] = vectors
                self._richer += 1

    def keep_readings(self, sighting: str, readings: Mapping[str, _Readings]) -> None:
        """Replace what the readers read for a sighting; a sighting removed
        meanwhile keeps nothing."""
        folder = self.sightings / sighting
        records, files = {}, {}
        for reader, read in readings.items():
            records[reader], pictures = read.record(reader)
            files |= {
                name: encode_jpeg(picture, 90) for name, picture in pictures.items()
            }
        files["reads.json"] = ReadsRecord(readers=records).model_dump_json().encode()
        pending = folder / f"reads.{uuid4().hex}.tmp"
        try:
            # The record last, so it never names a picture that is not there.
            for name, content in files.items():
                pending.write_bytes(content)
                pending.replace(folder / name)
        except FileNotFoundError:
            return
        except OSError as error:
            pending.unlink(missing_ok=True)
            raise IdentificationUnavailable(
                f"Cannot save what was read for a sighting: {error}"
            ) from error

    def submit[T](self, job: Callable[[], T]) -> Future[T]:
        """Run work on the register's thread, after the work submitted before it."""
        return self._work.submit(job)

    def submit_coat[T](self, job: Callable[[], T]) -> Future[T]:
        """Compare coats on the second thread, after those submitted before."""
        return self._coats.submit(job)

    def _regroup_in_background(self) -> None:
        try:
            self.regroup()
        except IdentificationUnavailable as error:
            logger.error("Grouping sightings for naming failed: %s", error)

    def regroup_soon(self) -> None:
        """Group new sightings on the register's thread, at most every REGROUPING
        seconds; cheap enough to call for every observation."""
        with self._grouping:
            if not self._ungrouped or monotonic() - self._regrouped < REGROUPING:
                return
            self._ungrouped = False
            self._regrouped = monotonic()
        self._work.submit(self._regroup_in_background)

    def flush(self) -> None:
        """Wait for the sightings being saved, the coats being compared and
        the names being read, then group any new ones."""
        self._work.submit(lambda: None).result()
        self._coats.submit(lambda: None).result()
        self._reading.submit(lambda: None).result()
        with self._grouping:
            ungrouped, self._ungrouped = self._ungrouped, False
            self._regrouped = monotonic()
        if ungrouped:
            self.regroup()

    def close(self) -> None:
        if self.coat is not None:
            self.coat.stopping.set()
        try:
            self.flush()
        except IdentificationUnavailable as error:
            logger.error("Grouping sightings for naming failed: %s", error)
        finally:
            self._work.shutdown()
            self._coats.shutdown()
            self._reading.shutdown()


class _Track:
    """A track's pictures until its sighting is submitted, then the sighting."""

    def __init__(self, label: str, seen: datetime):
        self.label = label
        self.first = seen
        self.last = seen
        self.pictures = _Pictures()
        self.sighting: Future[_Sighting | None] | None = None
        # Where it was and when, oldest first.
        self.places: deque[tuple[datetime, Place]] = deque(maxlen=PLACES_MAX)
        self.box: BoundingBox | None = None
        # Pictures after the sighting, when the last was taken and last kept.
        self.later = _Later()
        self.asked = seen
        self.kept = seen
        # What each reader read on its pictures, and when it last looked.
        self.readings: dict[str, _Readings] = {}
        self.looked: dict[str, datetime] = {}
        # Tracks seen in the same picture: other individuals.
        self.beside: set[int] = set()
        # Who it is said to be: by a person, and by the identity provider that
        # spoke last.
        self.person: Given | None = None
        self.provided: Given | None = None
        # Its pictures since it came by its name, with when that was, while it
        # is followed, and the sightings kept of it so, on the register's thread.
        self.leaving: tuple[datetime, _Visit] | None = None
        self.named: list[str] = []
        # The sighting's similarity to each named individual, with the names it
        # was compared against.
        self.compared: tuple[Known, NDArray[np.float32]] | None = None
        # The same with the coat check, by one thread at a time: the names
        # live pictures last asked it for, its last answer, and the coat
        # details the sighting shares with every picture it was compared with.
        self.check: Known | None = None
        self.checking = Lock()
        self.checked: tuple[Known, NDArray[np.float32]] | None = None
        self.shared: dict[Picture, int] = {}

    def similarities(self, known: Known, sighting: _Sighting) -> NDArray[np.float32]:
        if self.compared is None or self.compared[0] is not known:
            self.compared = (known, known.gallery.similarities(sighting.vectors))
        return self.compared[1]

    @property
    def given(self) -> Given | None:
        """Its name: a person's word stands above a provider's."""
        return self.person or self.provided

    @property
    def saved(self) -> _Sighting | None:
        if (
            self.sighting is None
            or not self.sighting.done()
            or self.sighting.exception() is not None
        ):
            return None
        return self.sighting.result()


def _decide(
    saved: dict[int, tuple[_Track, _Sighting]],
    known: Known,
    similarities: Callable[[_Track, _Sighting], NDArray[np.float32]],
    threshold: float | None,
) -> dict[int, Individual]:
    names = known.gallery.names
    if not names:
        return {
            track_id: _called(Individual(track_id, track.label, sighting.id), track)
            for track_id, (track, sighting) in saved.items()
        }
    order = list(saved)
    position = {track_id: index for index, track_id in enumerate(order)}
    number = {name: index for index, name in enumerate(names)}
    given = []
    for track_id in order:
        track, _ = saved[track_id]
        given.append(None if track.given is None else number.get(track.given.name))
    decisions = decide_together(
        [similarities(track, sighting) for track, sighting in saved.values()],
        [
            {position[other] for other in track.beside if other in position}
            for track, _ in saved.values()
        ],
        given,
        threshold,
    )
    return {
        track_id: _called(
            _individual(track_id, track.label, sighting, names, decision, number),
            track,
        )
        for (track_id, (track, sighting)), decision, number in zip(
            saved.items(), decisions, given, strict=True
        )
    }


def _called(individual: Individual, track: _Track) -> Individual:
    """A track goes by the name it was given, also where there is nothing to
    compare it with, or that name is not yet among those compared against."""
    given = track.given
    if given is None or individual.name == given.name:
        return individual
    others = (c for c in individual.candidates if c.name != given.name)
    candidates = (Candidate(given.name, 1.0), *others)[:CANDIDATES]
    return replace(individual, candidates=candidates, recognised=True)


@dataclass(frozen=True)
class _Naming:
    """A source's saved tracks as last decided together."""

    known: Known
    together: int
    saved: frozenset[int]
    checked: int
    individuals: dict[int, Individual]


def _places(observation: Observation, boxes: Sequence[BoundingBox]) -> list[Place]:
    height, width = observation.image.shape[:2]
    return [
        (box.x1 / width, box.y1 / height, box.x2 / width, box.y2 / height)
        for box in boxes
    ]


def _share(place: Place, box: Place) -> float:
    """How much of a place lies inside a box."""
    width = min(place[2], box[2]) - max(place[0], box[0])
    height = min(place[3], box[3]) - max(place[1], box[1])
    area = (place[2] - place[0]) * (place[3] - place[1])
    return width * height / area if width > 0 and height > 0 and area > 0 else 0.0


def _place_at(places: Sequence[tuple[datetime, Place]], date: datetime) -> Place | None:
    """Where a track was nearest to a moment, if it was seen about then."""
    index = bisect_left(places, date, key=lambda place: place[0])
    near = min(
        places[max(index - 1, 0) : index + 1],
        key=lambda place: abs((place[0] - date).total_seconds()),
        default=None,
    )
    if near is None or abs((near[0] - date).total_seconds()) > NEARBY:
        return None
    return near[1]


class TrackIdentifier:
    """One detector's view of the register; its tracker's IDs mean nothing elsewhere.

    Every track of the configured classes is watched as detection goes. Once
    it has been seen for a few seconds, or has gone, its best pictures are
    saved as a sighting on the register's thread. Live pictures and
    events then compare that sighting with the named individuals; an event
    saves its tracks that are not saved yet, and waits for them. A source's
    saved tracks are decided together, since tracks seen in one picture are
    different individuals. With a coat check, the coat of a track on live
    pictures is compared on the register's second thread, and the track goes by
    its embedding until that is done; an event compares its own tracks' coats
    before it decides, and waits for no other. An event of a detector that
    follows no individuals itself gets the tracks that were inside its boxes.
    A track comes by a name in one way, `_name`, whoever says it: an identity
    provider for the track that leaves one of a source's `places`, a reader
    of the name it carries, a person who names its sighting, or another of
    the detector's cameras, on whose picture it walks in step with a named
    track over the floor both see (`floors`). Its pictures
    from then on that differ from those kept under the name are saved as a
    sighting with that name.
    """

    def __init__(
        self,
        register: Register,
        places: Mapping[str, Iterable[ProviderPlace]] | None = None,
        floors: Floors | None = None,
    ):
        self.register = register
        self._places = places or {}
        self._floors = floors
        for source, marked in self._places.items():
            if names := [place.name for place in marked]:
                logger.info(
                    "Naming the individuals that leave %s on camera %s",
                    ", ".join(names),
                    camera_id(source),
                )
        # Per source and place, what was last kept of finding its exit.
        self._findings: dict[tuple[str, str], Finding] = {}
        self._tracks: dict[str, dict[int, _Track]] = {}
        # Per source, what was last written of how its places' naming goes.
        self._tallies: dict[str, dict[str, tuple[int, int]]] = {}
        # Per source, how often its tracks have to be decided again: one was
        # first seen beside another, or came by another name.
        self._together: dict[str, int] = {}
        self._named: dict[str, _Naming] = {}
        # Per source, the names its tracks last heard what people said from.
        self._heard: dict[str, Known] = {}
        # How many coat checks are done.
        self._checked = 0
        self._lock = Lock()
        self._known = _NOTHING_KNOWN
        self._looked = -LOOKING
        self._failure: str | None = None

    def _keep(
        self,
        source: str,
        track_id: int,
        label: str,
        seen: datetime,
        pictures: Sequence[_Seen],
        event_id: str | None = None,
        given: Given | None = None,
    ) -> _Sighting | None:
        """Embed a track's pictures and save them as a sighting, on the register's
        thread; with the name the track had, if it had one."""
        if not pictures:
            return None
        model = self.register.model
        embedded = [seen.vector for seen in pictures if seen.vector is not None]
        if model is None:
            vectors = _NO_VECTORS
        elif len(embedded) == len(pictures):
            vectors = np.stack(embedded)
        else:
            vectors = model.embed(
                [_masked(seen.picture, seen.outline) for seen in pictures]
            )
        record = SightingRecord(
            id=uuid4().hex,
            camera=camera_id(source),
            label=label,
            track=track_id,
            seen=seen.isoformat(),
            event_id=event_id,
            crops=len(pictures),
            outlines=[list(seen.outline) for seen in pictures],
        )
        self.register.save(record, [seen.picture for seen in pictures], vectors, given)
        return _Sighting(record.id, vectors)

    def _unlike(self, name: str, visit: _Visit) -> Sequence[_Seen]:
        """A visit's pictures to keep that are unlike every picture kept under
        the name and every one of the visit before them that is, as the
        likeness model sees them, on the register's thread. They end before
        the first picture, kept or not, that is like none before it as
        `Register.same` sees them: the tracker went on with another
        individual."""
        if not visit.pictures:
            return []
        pictures, same = visit.same(self.register.same)
        clear = [index for index, seen in enumerate(pictures) if seen.clear]
        rules = self.register.rules
        for index in range(1, len(pictures)):
            if float((same[:index] @ same[index]).max()) < rules.visit.same_min:
                logger.info(
                    "The track of %s went on with another individual: %d of its "
                    "%d picture(s) are left out",
                    name,
                    sum(later >= index for later in clear),
                    len(clear),
                )
                clear = [earlier for earlier in clear if earlier < index]
                break
        if not clear:
            return []
        recognising = self.register.model is not None
        alike = (
            self.register.alike(
                [_masked(pictures[i].picture, pictures[i].outline) for i in clear]
            )
            if recognising
            else same[clear]
        )
        kept = self.register.kept_of(name)
        unlike: list[_Seen] = []
        for index, vector in zip(clear, alike, strict=True):
            if all(float((known @ vector).max()) < rules.alike_max for known in kept):
                seen = pictures[index]
                # What the model that recognises saw is what its sighting keeps.
                unlike.append(
                    replace(seen, vector=same[index]) if recognising else seen
                )
                kept.append(vector[None])
        return unlike

    def _save(
        self, source: str, track_id: int, track: _Track, event_id: str | None = None
    ) -> Future[_Sighting | None]:
        pictures = track.pictures.chosen()
        track.pictures = _Pictures()
        label, seen = track.label, track.first
        track.sighting = self.register.submit(
            lambda: self._keep(source, track_id, label, seen, pictures, event_id)
        )
        track.sighting.add_done_callback(_report_failure)
        track.asked = track.kept = track.last
        return track.sighting

    def _name_departures(
        self, source: str, tracks: dict[int, _Track], observation: Observation
    ) -> None:
        """Give each track that has just left a place the name an identity
        provider gave there, and start following it."""
        places = list(self._places.get(source, ()))
        if not places:
            return
        height, width = observation.image.shape[:2]
        boxes = {
            track_id: (box.x1 / width, box.y1 / height, box.x2 / width, box.y2 / height)
            for track_id, _, box in _tracked(observation, self.register.labels)
        }
        for place in places:
            departures = place.departures(observation.date, boxes)
            for track_id, name in departures.items():
                given = Given(name=name, by=place.provider.name)
                self._name(source, tracks[track_id], given, observation.date)
            finding = place.finding
            if (
                finding is not None
                and self._findings.setdefault((source, place.name), finding)
                is not finding
            ):
                self._findings[source, place.name] = finding
                self.register.submit(
                    partial(self.register.keep_finding, source, place.name, finding)
                ).add_done_callback(_report_failure)
        tallies = {place.name: place.tally() for place in places}
        if tallies != self._tallies.get(source):
            self._tallies[source] = tallies
            self.register.submit(
                lambda: self.register.keep_tallies(source, tallies)
            ).add_done_callback(_report_failure)

    def _carry(self, source: str, observation: Observation) -> None:
        """Give each track that walks in step with a named track of another
        camera, over the floor both see, the name that one was given and by
        whom, and start following it."""
        if self._floors is None:
            return
        height, width = observation.image.shape[:2]
        tracks = self._tracks[source]
        standing = {
            track_id: (
                ((box.x1 + box.x2) / 2 / width, box.y2 / height),
                tracks[track_id].given,
            )
            for track_id, _, box in _tracked(observation, self.register.labels)
        }
        walking = self._floors.watch(source, observation.date, standing)
        for (camera, track_id), given in walking.items():
            track = self._tracks.get(camera, {}).get(track_id)
            if track is not None:
                self._name(camera, track, given, observation.date)
        for first, second, floor in self._floors.kept(observation.date):
            self.register.submit(
                partial(self.register.keep_floor, first, second, floor)
            ).add_done_callback(_report_failure)

    def _name(
        self,
        source: str,
        track: _Track,
        given: Given | None,
        at: datetime,
        read: str | None = None,
    ) -> None:
        """What someone says a track is called, or with None that a person
        says nothing any more: the one way a track comes by a name, with the
        tracks locked. A person's word stands above a provider's, and a
        provider's last word above its earlier ones. When that changes the
        track's name, the sightings kept of it lose the name they were kept
        under, and its pictures from now on are kept under the new one; so is
        `read`, the sighting the name was read from."""
        before = track.given
        if given is None or given.by == PERSON:
            track.person = given
        else:
            track.provided = given
        after = track.given
        if (before and before.name) == (after and after.name):
            return
        self._together[source] = self._together.get(source, 0) + 1
        track.leaving = None if after is None else (at, _Visit(self.register.rules))

        def rename() -> None:
            named, track.named = track.named, []
            self.register.unname(named)
            if read is not None and after is not None and after is given:
                self.register.provide(read, after)
                track.named.append(read)

        self.register.submit(rename).add_done_callback(_report_failure)

    def _follow(
        self,
        source: str,
        track_id: int,
        track: _Track,
        observation: Observation | None = None,
        box: BoundingBox | None = None,
    ) -> None:
        """Take one more picture of a track that came by a name, or save those
        taken as a sighting with that name, as far as they are unlike what is
        kept under it: once the track has been followed long enough and,
        without a picture, because it has gone."""
        given = track.given
        if track.leaving is None or given is None:
            return
        left, visit = track.leaving
        rules = self.register.rules
        if (
            observation is not None
            and box is not None
            and (observation.date - left).total_seconds() < rules.visit.time_max
        ):
            visit.add(observation, box)
            return
        track.leaving = None
        label = track.label

        def keep() -> None:
            chosen = self._unlike(given.name, visit)
            missed = ", ".join(
                f"{count} {why}" for why, count in visit.missed.most_common()
            )
            logger.info(
                "Keeping %d of %d picture(s) of %s; observations without one: %s",
                len(chosen),
                sum(seen.clear for seen in visit.pictures),
                given.name,
                missed or "none",
            )
            saved = self._keep(source, track_id, label, left, chosen, given=given)
            if saved is not None:
                track.named.append(saved.id)

        self.register.submit(keep).add_done_callback(_report_failure)

    def _take_over(
        self,
        source: str,
        tracks: dict[int, _Track],
        seen: set[int],
        track: _Track,
        observation: Observation,
        box: BoundingBox,
    ) -> None:
        """Let a new track go on under the name and with the visit of a
        followed one that was lost near it moments before, when it looks like
        one of that one's pictures: a tracker gave the individual a new
        number. Not inside a place where a provider says who is, where the
        next one stands, and only with a model that recognises: the likeness
        model finds different individuals alike."""
        if self.register.model is None:
            return
        rules = self.register.rules.visit
        height, width = observation.image.shape[:2]
        x, y = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
        if any(
            place.area is not None and inside(place.area, x / width, y / height)
            for place in self._places.get(source, ())
        ):
            return
        reach = rules.lost_distance_max * hypot(width, height)
        nearest: tuple[float, _Track, tuple[datetime, _Visit]] | None = None
        for track_id, old in tracks.items():
            if (
                track_id in seen
                or old.box is None
                or old.leaving is None
                or not old.leaving[1].pictures
                or (observation.date - old.last).total_seconds() > rules.lost_max
            ):
                continue
            distance = hypot(
                x - (old.box.x1 + old.box.x2) / 2, y - (old.box.y1 + old.box.y2) / 2
            )
            if distance <= reach and (nearest is None or distance < nearest[0]):
                nearest = (distance, old, old.leaving)
        if nearest is None:
            return
        _, old, leaving = nearest
        last = old.last
        picture = _masked(*_cut(observation.image, box))

        def take_over() -> None:
            _, before = leaving[1].same(self.register.same)
            alike = float((before @ self.register.same([picture])[0]).max())
            with self._lock:
                given = old.given
                # Only while the lost one is still lost and followed, and
                # nobody named the new one meanwhile.
                same = (
                    alike >= rules.lost_same_min
                    and given is not None
                    and old.leaving is leaving
                    and old.last == last
                    and track.given is None
                )
                if same:
                    track.person, track.provided = old.person, old.provided
                    track.leaving, track.named = leaving, old.named
                    old.person = old.provided = old.leaving = None
                    old.named = []
                    self._together[source] = self._together.get(source, 0) + 1
            if given is not None:
                logger.info(
                    "A new track where %s was lost %s (likeness %.2f)",
                    given.name,
                    "goes on under its name" if same else "is not taken for it",
                    alike,
                )

        self.register.submit(take_over).add_done_callback(_report_failure)

    def _look_later(
        self,
        tracks: dict[int, _Track],
        track: _Track,
        observation: Observation,
        box: BoundingBox,
    ) -> None:
        """Embed one more picture of a saved track, when the model has time."""
        model = self.register.model
        if (
            model is None
            or min(box.x2 - box.x1, box.y2 - box.y1) < SIDE_MIN
            or not self.register.sides.free
        ):
            return
        track.asked = observation.date
        picture, outline = _cut(observation.image, box)
        others = [tracks[other] for other in track.beside if other in tracks]

        def embed() -> None:
            if (sighting := track.saved) is None:
                return
            vector = model.embed([_masked(picture, outline)])[0]
            beside = [
                saved.vectors for other in others if (saved := other.saved) is not None
            ]
            track.later.add(vector, sighting, beside)

        self.register.sides.submit(embed)

    def _read(
        self,
        source: str,
        name: str,
        reader: Reader,
        track: _Track,
        observation: Observation,
        box: BoundingBox,
    ) -> None:
        """Read one more picture of a saved track, at the size the camera gave
        it and with a margin, since a box leaves out what sticks out, such as
        ears, when the readers have time."""
        if (
            min(box.x2 - box.x1, box.y2 - box.y1) < SIDE_MIN
            or not self.register.reading.free
        ):
            return
        moment = track.looked[name] = observation.date
        left, top, right, bottom = around(
            observation.image, (box.x1, box.y1, box.x2, box.y2), reader.rules.margin
        )
        picture = observation.image[top:bottom, left:right].copy()
        outline = np.asarray(box.outline, np.int32).reshape(-1, 2) - (left, top)

        def read() -> None:
            if (sighting := track.saved) is None:
                return
            readings = track.readings.setdefault(name, _Readings())
            before = readings.name
            readings.add(
                [
                    reading
                    for reading in reader.read(picture)
                    if not len(outline) or _worn(reading, outline)
                ],
                picture,
                reader.rules,
            )
            # The name it is sure of is the track's name, as a provider's is.
            if readings.name is not None and readings.name != before:
                given = Given(name=readings.name, by=name)
                with self._lock:
                    self._name(source, track, given, moment, sighting.id)
            # A new name at once; the pictures every KEEPING seconds.
            if readings.unkept and (
                readings.name != before
                or readings.kept is None
                or (moment - readings.kept).total_seconds() >= KEEPING
            ):
                readings.unkept = False
                readings.kept = moment
                self.register.keep_readings(sighting.id, track.readings)

        self.register.reading.submit(read)

    def _look_again(
        self,
        source: str,
        tracks: dict[int, _Track],
        track: _Track,
        observation: Observation,
        box: BoundingBox,
    ) -> None:
        """Look at a saved track when it is time: at another side of it, and
        at the name it carries."""
        now = observation.date
        if (now - track.asked).total_seconds() >= track.later.spacing:
            self._look_later(tracks, track, observation, box)
        for name, reader in self.register.readers.items():
            looked = track.looked.get(name, track.first)
            if (now - looked).total_seconds() >= reader.rules.interval:
                self._read(source, name, reader, track, observation, box)

    def _keep_later(self, track: _Track) -> None:
        def keep() -> None:
            if (sighting := track.saved) is not None and track.later.unkept:
                track.later.unkept = False
                self.register.keep_later(sighting.id, np.stack(track.later.vectors))

        self.register.submit(keep).add_done_callback(_report_failure)

    def _seen_together(
        self, source: str, tracks: dict[int, _Track], seen: set[int]
    ) -> None:
        for track_id in seen:
            beside = seen - {track_id}
            if not beside <= tracks[track_id].beside:
                tracks[track_id].beside |= beside
                self._together[source] = self._together.get(source, 0) + 1

    def observe(self, source: str, observation: Observation) -> None:
        """Watch an observation's tracks; cheap enough to call for every one."""
        now = observation.date
        with self._lock:
            tracks = self._tracks.setdefault(source, {})
            tracked = list(_tracked(observation, self.register.labels))
            seen = {track_id for track_id, _, _ in tracked}
            for track_id, label, box in tracked:
                track = tracks.get(track_id)
                if track is None:
                    track = tracks[track_id] = _Track(label, now)
                    self._take_over(source, tracks, seen, track, observation, box)
                track.last = now
                track.box = box
                if (
                    not track.places
                    or (now - track.places[-1][0]).total_seconds() >= PLACED
                ):
                    track.places.append((now, _places(observation, [box])[0]))
                if track.sighting is None:
                    track.pictures.add(observation, box)
                    since = (now - track.first).total_seconds()
                    # One coming in from the edge waits for a whole picture.
                    if since >= SETTLED and (track.pictures.whole or since >= PARTIAL):
                        self._save(source, track_id, track)
                else:
                    self._look_again(source, tracks, track, observation, box)
                self._follow(source, track_id, track, observation, box)
            self._seen_together(source, tracks, seen)
            self._name_departures(source, tracks, observation)
            self._carry(source, observation)
            self._keep_up(source, tracks, now)
        self.register.regroup_soon()

    def close(self) -> None:
        """Save the pictures of the individuals still followed: the detector
        stops before their visits end."""
        with self._lock:
            for source, tracks in self._tracks.items():
                for track_id, track in tracks.items():
                    self._follow(source, track_id, track)

    def _keep_up(self, source: str, tracks: dict[int, _Track], now: datetime) -> None:
        """Save what is left of the tracks that have gone, forget those long
        gone, and keep the others' later pictures now and then."""
        for track_id, track in list(tracks.items()):
            away = (now - track.last).total_seconds()
            if away >= self.register.rules.visit.end_away:
                self._follow(source, track_id, track)
            if away >= FORGOTTEN:
                del tracks[track_id]
            elif away >= GONE and track.sighting is None:
                self._save(source, track_id, track)
            elif track.later.unkept and (now - track.kept).total_seconds() >= KEEPING:
                track.kept = now
                self._keep_later(track)

    def _latest_known(self) -> Known:
        if monotonic() - self._looked >= LOOKING:
            self._looked = monotonic()
            try:
                self._known = self.register.known()
                self._failure = None
            except IdentificationUnavailable as error:
                if str(error) != self._failure:
                    logger.warning("Live names unavailable: %s", error)
                    self._failure = str(error)
        return self._known

    def _check(
        self, coat: CoatCheck, track: _Track, known: Known, sighting: _Sighting
    ) -> None:
        """Compare a track's coat with the names it resembles most, once for
        the same names."""
        with track.checking:
            if track.checked is not None and track.checked[0] is known:
                return
            track.checked = (
                known,
                coat.similarities(
                    sighting.id, sighting.vectors, known.gallery, track.shared
                ),
            )
        with self._lock:
            self._checked += 1

    def _check_soon(self, track: _Track, known: Known, sighting: _Sighting) -> None:
        """Have the coat of a track on live pictures compared, unless that was
        asked for these names before."""
        coat = self.register.coat
        if coat is None or known.coat_threshold is None or track.check is known:
            return
        track.check = known

        def check() -> None:
            # Not worth its seconds once the names changed or the register closes.
            if track.check is known and not coat.stopping.is_set():
                self._check(coat, track, known, sighting)

        self.register.submit_coat(check).add_done_callback(_report_coat_failure)

    def _similarities(
        self, track: _Track, known: Known, sighting: _Sighting
    ) -> NDArray[np.float32]:
        """A track's similarity to each name: with the coat details of its
        last check, when there is a threshold for those and that check asked
        for the same names, and by the embedding otherwise."""
        checked = track.checked
        if (
            known.coat_threshold is not None
            and checked is not None
            and checked[0].gallery.names == known.gallery.names
        ):
            return checked[1]
        return track.similarities(known, sighting)

    def _decided(self, source: str, known: Known) -> dict[int, Individual]:
        """A source's saved tracks, compared with the named individuals and
        decided together; decided again only after something changed. What
        people said of their sightings since is heard first, from the names
        last read, so that an older `known` takes no name back."""
        with self._lock:
            tracks = dict(self._tracks.get(source, {}))
            if self._heard.get(source) is not (latest := self.register.latest):
                self._heard[source] = latest
                for track in tracks.values():
                    if (sighting := track.saved) is None:
                        continue
                    name = (
                        None
                        if sighting.id in latest.provided
                        else latest.names.get(sighting.id)
                    )
                    given = None if name is None else Given(name=name, by=PERSON)
                    self._name(source, track, given, track.last)
            together = self._together.get(source, 0)
            checked = self._checked
        saved = {
            track_id: (track, sighting)
            for track_id, track in tracks.items()
            if (sighting := track.saved) is not None
        }
        naming = self._named.get(source)
        if (
            naming is not None
            and naming.known is known
            and naming.together == together
            and naming.saved == frozenset(saved)
            and naming.checked == checked
        ):
            return naming.individuals
        individuals = _decide(
            saved,
            known,
            lambda track, sighting: self._similarities(track, known, sighting),
            known.threshold if known.coat_threshold is None else known.coat_threshold,
        )
        self._named[source] = _Naming(
            known, together, frozenset(saved), checked, individuals
        )
        return individuals

    def identity(self, source: str, track_id: int) -> Individual | None:
        """What the live pictures show for a track; None until it is saved.

        Meant for one live-picture thread: names.json is looked at once a
        second, and tracks are decided again only after something changed.
        """
        with self._lock:
            track = self._tracks.get(source, {}).get(track_id)
        if track is None or (sighting := track.saved) is None:
            return None
        known = self._latest_known()
        self._check_soon(track, known, sighting)
        return self._decided(source, known).get(track_id)

    def _event_tracks(self, event: DetectionEvent) -> dict[int, _Track]:
        """The event's tracks, in the order they appear. Those live pictures
        never showed, such as ones seen only between them, come from the event."""
        with self._lock:
            watched = set(self._tracks.get(event.source, {}))
        order: dict[int, None] = {}
        fresh: dict[int, _Track] = {}
        pictures = []
        for observation in event.observations:
            seen = set()
            for track_id, label, box in _tracked(observation, self.register.labels):
                seen.add(track_id)
                order[track_id] = None
                if track_id not in watched:
                    track = fresh.setdefault(track_id, _Track(label, observation.date))
                    track.last = observation.date
                    track.pictures.add(observation, box)
            pictures.append(seen)
        with self._lock:
            tracks = self._tracks.setdefault(event.source, {})
            for track_id, track in fresh.items():
                tracks.setdefault(track_id, track)
            for seen in pictures:
                self._seen_together(event.source, tracks, seen)
            return {track_id: tracks[track_id] for track_id in order}

    def _inside(self, event: DetectionEvent) -> dict[int, _Track]:
        """The watched tracks that were inside another detector's event, the
        ones most often inside first."""
        with self._lock:
            tracks = dict(self._tracks.get(event.source, {}))
            places = {
                track_id: tuple(track.places) for track_id, track in tracks.items()
            }
        boxed = [observation for observation in event.observations if observation.boxes]
        there = dict.fromkeys(places, 0)
        inside = dict.fromkeys(places, 0)
        for observation in boxed:
            boxes = _places(observation, observation.boxes)
            for track_id, kept in places.items():
                place = _place_at(kept, observation.date)
                if place is None:
                    continue
                there[track_id] += 1
                if max(_share(place, box) for box in boxes) >= INSIDE:
                    inside[track_id] += 1
        often = max(1, min(OFTEN, (len(boxed) + 1) // 2))
        return {
            track_id: tracks[track_id]
            for track_id, pictures in sorted(
                inside.items(), key=lambda counted: counted[1], reverse=True
            )
            if pictures >= often and 2 * pictures >= there[track_id]
        }

    def identify(self, event: DetectionEvent, event_id: str) -> tuple[Individual, ...]:
        tracks = self._event_tracks(event)
        return self._placed(
            event, tracks, self._identify(event.source, tracks, event_id)
        )

    def _placed(
        self,
        event: DetectionEvent,
        tracks: Mapping[int, _Track],
        individuals: tuple[Individual, ...],
    ) -> tuple[Individual, ...]:
        """The individuals with where each was in the event's best picture."""
        with self._lock:
            places = {
                track_id: _place_at(tuple(track.places), event.best.date)
                for track_id, track in tracks.items()
            }
        return tuple(
            replace(individual, place=places.get(individual.track_id))
            for individual in individuals
        )

    def identify_inside(
        self, event: DetectionEvent, event_id: str
    ) -> tuple[Individual, ...]:
        """The same for an event of a detector that follows no individuals,
        such as one that finds a mounting: the tracks inside its boxes."""
        tracks = self._inside(event)
        return self._placed(
            event, tracks, self._identify(event.source, tracks, event_id)
        )

    def _identify(
        self, source: str, tracks: dict[int, _Track], event_id: str
    ) -> tuple[Individual, ...]:
        started = perf_counter()
        with self._lock:
            pending = [
                (
                    track_id,
                    track.sighting or self._save(source, track_id, track, event_id),
                )
                for track_id, track in tracks.items()
            ]
        saved = {
            track_id: sighting
            for track_id, future in pending
            if (sighting := future.result()) is not None
        }
        if not saved:
            return ()
        known = self.register.known()
        if (
            coat := self.register.coat
        ) is not None and known.coat_threshold is not None:
            for track_id, sighting in saved.items():
                self._check(coat, tracks[track_id], known, sighting)
        decided = self._decided(source, known)
        individuals = tuple(decided[track_id] for track_id in saved)
        logger.info(
            "Compared %d track(s) with the named individuals in %.0fms",
            len(individuals),
            (perf_counter() - started) * 1000,
        )
        return individuals


class InsideIdentifier:
    """For a detector that follows no individuals itself, such as one that
    finds a mounting: its events carry the individuals that a detector which
    does follow them saw inside their boxes on the same source."""

    def __init__(self, followers: Mapping[str, TrackIdentifier]):
        self.followers = followers

    def identify(self, event: DetectionEvent, event_id: str) -> tuple[Individual, ...]:
        follower = self.followers.get(event.source)
        return () if follower is None else follower.identify_inside(event, event_id)


def _reporting(what: str) -> Callable[[Future], None]:
    def report(future: Future) -> None:
        error = future.exception()
        if isinstance(error, IdentificationUnavailable):
            logger.error("%s failed: %s", what, error)
        elif error is not None:
            logger.error("%s failed", what, exc_info=error)

    return report


_report_failure = _reporting("Saving a sighting")
_report_coat_failure = _reporting("Comparing coat details")
_report_reading_failure = _reporting("Reading a name")
