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
from aidetector.adapters.individuals.grouping import group
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import Reader, Reading, around
from aidetector.adapters.individuals.records import (
    CameraSeen,
    CoatRecord,
    ExitsFile,
    Finding,
    Given,
    GroupsFile,
    LastSeen,
    NamesFile,
    PlacesFile,
    ProvidedFile,
    ReadCrop,
    ReadRecord,
    ReadsRecord,
    SeenFile,
    SeenIndividual,
    SightingGroup,
    SightingRecord,
    Suggestion,
    SuspectSighting,
    Tally,
)
from aidetector.adapters.individuals.scoring import (
    Decision,
    Gallery,
    NamedSighting,
    Outlier,
    Picture,
    Suspect,
    decide_together,
    find_outliers,
    find_suspects,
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
# Monochrome infrared frames carry zero colour (allowing small JPEG rounding).
# Dark infrared foregrounds are brightened by multiplicative gain so black coats
# stay black while dim white coats separate from the grey background.
MONOCHROME_DIFF = 2
IR_PERCENTILE = 95
IR_DARK_MAX = 180.0
IR_TARGET = 210.0
IR_FLOOR = 30.0
IR_GAIN_MAX = 3.0
# On the first day, once named sightings span this many distinct hours, group
# them by hour so the threshold sets before a second calendar day arrives.
DAY_ONE_HOURS = 3
# Above this many named sightings, recompute the naming threshold off the lock.
SYNC_THRESHOLD_MAX = 120
# Source-time interval between live barn-wide seen.json snapshots when active
# tracks have not otherwise changed, and when a camera stays empty.
SEEN_INTERVAL = 5.0
SEEN_IDLE = 30.0
# Pictures the likeness model is given at once.
BATCH = 16
# Pixels a saved outline may stray from the segmentation's.
OUTLINE_TOLERANCE = 1.0
# The latest unnamed sightings grouped for naming; grouping takes n² memory.
GROUPED_MAX = 1000
# Mean-centre unnamed embeddings before grouping once at least this many
# sightings are indexed, removing shared barn background without inverting tiny
# sets.
GROUP_CENTER_MIN = 12
# Maximum `later` vectors kept in memory per named individual; older/excess rows
# are thinned evenly on load without touching disk files.
LATER_PER_NAME_MAX = 512
# Maximum suspect provider-named sightings written to seen.json for review.
SUSPECTS_MAX = 24
# Most recent `later` vectors consulted for display-only handover of a lost
# recognised track.
CARRY_LATER_MAX = 8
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
# its sighting every KEEPING seconds. While the track is live they are also
# compared with the named individuals as more sides appear; once the sighting
# has a name they are compared against like its pictures, though threshold
# cross-validation still asks only with each sighting's own pictures.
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
    # The sightings among `names` named by answering Yes to a guess.
    confirmed: frozenset[str] = frozenset()
    # The sightings without a name that a person threw away.
    discarded: frozenset[str] = frozenset()
    # Provider-named sightings that strongly resemble another individual:
    # quarantined ones are held out of matching; the rest are advisory only.
    suspects: tuple[SuspectSighting, ...] = ()


_NOTHING_KNOWN = Known(None, {}, Gallery.of(()), None)
# What a sighting has for embeddings where no model recognises individuals.
_NO_VECTORS = np.empty((0, 0), np.float32)


def _mean(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)


def _comparable(vectors: NDArray[np.floating]) -> bool:
    """Whether a sighting's embeddings can be compared: numbers a model left
    broken would spoil the adaptation and every score."""
    if not len(vectors):
        return False
    mean = vectors.mean(axis=0)
    return bool(np.isfinite(mean).all() and np.linalg.norm(mean) > 0)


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


def _is_monochrome(picture: Image) -> bool:
    """Whether a BGR picture carries no colour, such as night infrared."""
    if picture.size == 0 or picture.ndim != 3:
        return True
    b, g, r = cv2.split(picture)
    return (
        int(cv2.absdiff(b, g).max()) <= MONOCHROME_DIFF
        and int(cv2.absdiff(g, r).max()) <= MONOCHROME_DIFF
    )


def _to_gray(picture: Image) -> Image:
    """A 3-channel greyscale copy of a BGR picture, preserving grey background."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return np.asarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), np.uint8)


def _ir_gain(picture: Image, mask: Image | None) -> Image:
    """Brighten a dark monochrome infrared crop inside `mask` with a
    multiplicative gain so black coats remain dark while dim white coats lift
    above the grey mask background."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    pixels = gray if mask is None else gray[mask > 0]
    if pixels.size == 0:
        return picture
    p95 = float(np.percentile(pixels, IR_PERCENTILE))
    if p95 >= IR_DARK_MAX:
        return picture
    gain = min(IR_GAIN_MAX, IR_TARGET / max(p95, IR_FLOOR))
    lifted = np.clip(gray.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return np.asarray(cv2.cvtColor(lifted, cv2.COLOR_GRAY2BGR), np.uint8)


def _masked(picture: Image, outline: Sequence[Sequence[int]]) -> Image:
    """What the model sees: everything outside the outline grey, so neighbours
    in the box do not count towards this individual, and dark monochrome
    infrared foregrounds brightened by multiplicative gain."""
    inside: Image | None = None
    if outline:
        inside = np.zeros(picture.shape[:2], np.uint8)
        cv2.drawContours(inside, [np.asarray(outline, np.int32)], -1, 255, cv2.FILLED)
    if _is_monochrome(picture):
        picture = _ir_gain(picture, inside)
    if inside is None:
        return picture
    masked = picture.copy()
    masked[inside == 0] = BACKGROUND
    return masked


def _session_length(records: Iterable[SightingRecord]) -> int:
    """Group sightings by calendar day once they span two days; on day one,
    group by hour once they span DAY_ONE_HOURS distinct hours."""
    days: set[str] = set()
    hours: set[str] = set()
    for record in records:
        days.add(record.seen[:10])
        if len(days) >= 2:
            return 10
        hours.add(record.seen[:13])
    return 13 if len(hours) >= DAY_ONE_HOURS else 10


def _name_key(name: str) -> tuple[int, int, str]:
    """Order numeric cow numbers numerically, then other names alphabetically."""
    return (0, int(name), name) if name.isdigit() else (1, 0, name.lower())


def _thin_later(sightings: Sequence[NamedSighting]) -> list[NamedSighting]:
    """Cap in-memory `later` vectors per individual without altering disk files."""
    by_name: dict[str, list[tuple[int, NDArray[np.float32]]]] = {}
    for index, sighting in enumerate(sightings):
        if sighting.later is not None and len(sighting.later):
            by_name.setdefault(sighting.name, []).append((index, sighting.later))
    result = list(sightings)
    for entries in by_name.values():
        total = sum(len(later) for _, later in entries)
        if total <= LATER_PER_NAME_MAX:
            continue
        scale = LATER_PER_NAME_MAX / total
        budget = LATER_PER_NAME_MAX
        for pos, (index, later) in enumerate(entries):
            count = len(later)
            left = len(entries) - pos - 1
            share = min(count, max(1, round(count * scale)))
            if budget - share < 0:
                share = max(0, budget)
            elif left == 0:
                share = min(count, budget)
            budget -= share
            if share == 0:
                result[index] = replace(sightings[index], later=None)
            elif share < count:
                picks = np.linspace(0, count - 1, share).round().astype(int)
                result[index] = replace(sightings[index], later=later[np.unique(picks)])
    return result


def _to_suspect_records(suspects: Sequence[Suspect]) -> tuple[SuspectSighting, ...]:
    return tuple(
        SuspectSighting(
            id=item.id,
            given=item.given,
            suggested=item.suggested,
            quarantined=item.quarantined,
        )
        for item in suspects[:SUSPECTS_MAX]
    )


def _merge_suspects(
    primary: Sequence[SuspectSighting], extra: Sequence[SuspectSighting]
) -> tuple[SuspectSighting, ...]:
    merged: dict[str, SuspectSighting] = {}
    for item in (*primary, *extra):
        existing = merged.get(item.id)
        if existing is None or (item.quarantined and not existing.quarantined):
            merged[item.id] = item
    ordered = sorted(merged.values(), key=lambda item: not item.quarantined)
    return tuple(ordered[:SUSPECTS_MAX])


def _quarantine(
    raw: Sequence[NamedSighting], provided: Collection[str], kind: str = ""
) -> tuple[list[NamedSighting], list[Outlier]]:
    outliers = find_outliers(raw, provided)
    if not outliers:
        return list(raw), []
    dropped = {item.id for item in outliers}
    summary = ", ".join(
        f"{item.id[:8]} ({item.given}->{item.suggested})" for item in outliers[:5]
    )
    suffix = f" (+{len(outliers) - 5} more)" if len(outliers) > 5 else ""
    logger.info(
        "Held %d contradicting provider-named %ssighting(s) out of matching: %s%s",
        len(outliers),
        kind,
        summary,
        suffix,
    )
    return [sighting for sighting in raw if sighting.id not in dropped], outliers


def _centered_for_grouping(
    vectors: NDArray[np.float32],
    index: Mapping[str, tuple[str, NDArray[np.float32]]],
) -> NDArray[np.float32]:
    if len(index) < GROUP_CENTER_MIN:
        return vectors
    centre = np.mean([mean for _, mean in index.values()], axis=0, dtype=np.float64)
    moved = vectors.astype(np.float64) - centre
    norms = np.linalg.norm(moved, axis=1, keepdims=True)
    if float(norms.max()) <= 1e-12:
        return vectors
    return (moved / np.where(norms > 1e-12, norms, 1.0)).astype(np.float32)


def _save_npy(stored: Path, array: NDArray[np.floating]) -> None:
    pending = stored.with_suffix(f".{uuid4().hex}.tmp")
    try:
        with pending.open("wb") as file:
            np.save(file, array)
        pending.replace(stored)
    except OSError:
        pending.unlink(missing_ok=True)
        raise


def _padded(picture: Image) -> Image:
    """A picture in a grey square, so the likeness model, which takes square
    pictures, sees the individual in its own proportions."""
    height, width = picture.shape[:2]
    side = max(height, width)
    padded = np.full((side, side, 3), BACKGROUND, np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    padded[top : top + height, left : left + width] = picture
    return padded


def _raw_pictures(folder: Path, record: SightingRecord) -> list[Image]:
    images: list[Image] = []
    for index in range(1, record.crops + 1):
        image = cv2.imread(str(folder / f"crop-{index}.jpg"))
        if image is None:
            raise IdentificationUnavailable(
                f"Pictures of sighting {record.id} cannot be read"
            )
        images.append(np.asarray(image, np.uint8))
    return images


def _model_pictures(folder: Path, record: SightingRecord) -> list[Image]:
    """A saved sighting's pictures as the models see them."""
    images = _raw_pictures(folder, record)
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
    monochrome: bool = False


class _Later:
    """Embeddings of a track's pictures after its sighting, spread over its life.

    Filled on the register's thread; `spacing`, `unkept` and `revision` are
    also read while observing or scoring.
    """

    def __init__(self) -> None:
        self.vectors: list[NDArray[np.float32]] = []
        self.spacing = LATER
        self.unkept = False
        self.revision = 0

    def add(
        self,
        vector: NDArray[np.float32],
        sighting: _Sighting,
        beside: Sequence[NDArray[np.float32]],
    ) -> bool:
        """Keep a picture, unless it looks more like a sighting seen beside this
        track: a tracker's number can jump to a neighbour, whose pictures must
        not count for this one. Her own other sides do count, however little
        they look like her first pictures."""
        known = np.concatenate(
            [sighting.vectors, *(kept[None] for kept in self.vectors)]
        )
        own = float((known @ vector).max())
        if any(float((other @ vector).max()) > own for other in beside):
            return False
        self.vectors.append(vector)
        self.unkept = True
        if len(self.vectors) > LATER_MAX:
            del self.vectors[1::2]
            self.spacing *= 2
        self.revision += 1
        return True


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
        # The later pictures of named sightings, and parsed records/embeddings
        # cached in memory so periodic reloads avoid reading every file again.
        self._later: dict[str, NDArray[np.float32]] = {}
        self._records: dict[str, SightingRecord] = {}
        self._cached_vectors: dict[str, NDArray[np.float32]] = {}
        self._cached_gray: dict[str, tuple[NDArray[np.float32], bool]] = {}
        self._richer = 0
        # Background threshold recomputation (for large galleries) and lazy
        # greyscale gallery builds for monochrome infrared matching.
        self._thresholds = ThreadPoolExecutor(
            1, thread_name_prefix="individuals-threshold"
        )
        self._gray_lock = Lock()
        self._gray_cache: (
            tuple[tuple[int, int, int] | None, Gallery, float | None] | None
        ) = None
        self._gray_pending: tuple[int, int, int] | None = None
        # Live snapshot persisted to seen.json; read lazily once on first write.
        self._seen: SeenFile | None = None
        # The coat details each named sighting shares with the others' pictures.
        self._shared: dict[str, dict[Picture, int]] = {}
        self._coats = ThreadPoolExecutor(1, thread_name_prefix="individuals-coat")
        self._grouping = Lock()
        self._ungrouped = False
        self._regrouped = monotonic()

    @property
    def sightings(self) -> Path:
        return self.directory / "sightings"

    def _record(self, sighting_id: str) -> SightingRecord | None:
        cached = self._records.get(sighting_id)
        if cached is not None:
            return cached
        try:
            record = SightingRecord.model_validate_json(
                (self.sightings / sighting_id / "sighting.json").read_bytes()
            )
        except FileNotFoundError:
            return None
        except ValidationError:
            logger.warning("Skipping invalid sighting %s", sighting_id)
            return None
        self._records[sighting_id] = record
        return record

    def _vectors(
        self, model: EmbeddingModel, sighting: Path, record: SightingRecord
    ) -> NDArray[np.float32]:
        cached = self._cached_vectors.get(record.id)
        if cached is not None:
            return cached
        stored = sighting / f"vectors-{model.key}.npy"
        if stored.exists():
            vectors = np.load(stored)
        else:
            vectors = model.embed(_model_pictures(sighting, record))
            _save_npy(stored, vectors)
        self._cached_vectors[record.id] = vectors
        return vectors

    def _gray_vectors(
        self, model: EmbeddingModel, record: SightingRecord
    ) -> tuple[NDArray[np.float32], bool]:
        """Greyscale embeddings of a named sighting and whether its saved crops
        are natively monochrome (so its later vectors are already greyscale)."""
        with self._lock:
            cached = self._cached_gray.get(record.id)
        if cached is not None:
            return cached
        folder = self.sightings / record.id
        stored = folder / f"gray-{model.key}.npy"
        if stored.exists():
            result = (np.load(stored), False)
        else:
            images = _raw_pictures(folder, record)
            if all(_is_monochrome(image) for image in images):
                with self._lock:
                    vectors = self._vectors(model, folder, record)
                result = (vectors, True)
            else:
                outlines = record.outlines or [[]] * record.crops
                grays = [
                    _to_gray(_masked(image, outline))
                    for image, outline in zip(images, outlines, strict=True)
                ]
                vectors = np.concatenate(
                    [
                        model.embed(grays[start : start + BATCH])
                        for start in range(0, len(grays), BATCH)
                    ]
                )
                _save_npy(stored, vectors)
                result = (vectors, False)
        with self._lock:
            self._cached_gray[record.id] = result
        return result

    def _build_gray(self, known: Known) -> tuple[Gallery, float | None]:
        """Build the greyscale gallery and threshold for `known`, caller holding
        `self._gray_lock` (and never `self._lock`)."""
        model = self.model
        assert model is not None
        rows: list[tuple[str, str, SightingRecord]] = []
        with self._lock:
            for sighting_id, name in known.names.items():
                record = self._record(sighting_id)
                if record is not None:
                    rows.append((sighting_id, name, record))
        session_len = _session_length(
            record for sid, _, record in rows if sid not in known.confirmed
        )
        named: list[NamedSighting] = []
        means: list[NDArray[np.float32]] = []
        for sighting_id, name, record in rows:
            try:
                vectors, monochrome = self._gray_vectors(model, record)
            except FileNotFoundError:
                continue
            if not _comparable(vectors):
                continue
            with self._lock:
                later = (
                    self._later_vectors(model.key, sighting_id) if monochrome else None
                )
            named.append(
                NamedSighting(
                    sighting_id,
                    name,
                    record.seen[:session_len],
                    vectors,
                    later,
                    sighting_id not in known.confirmed,
                )
            )
            means.append(_mean(vectors))
        raw_named = _thin_later(named)
        clean_named, outliers = _quarantine(raw_named, known.provided, "infrared ")
        centre = np.mean(means, axis=0) if means else None
        gallery = Gallery.of(clean_named, centre)
        threshold = self_set_threshold(clean_named, self.precision)
        gray_suspects = _to_suspect_records(
            find_suspects(
                clean_named,
                known.provided,
                gallery,
                threshold,
                outliers,
                SUSPECTS_MAX,
            )
        )
        if gray_suspects:
            with self._lock:
                if self._known.signature == known.signature:
                    self._known = replace(
                        self._known,
                        suspects=_merge_suspects(self._known.suspects, gray_suspects),
                    )
        self._gray_cache = (known.signature, gallery, threshold)
        logger.info(
            "Infrared greyscale gallery: %d individual(s) from %d sighting(s); "
            "naming threshold %s",
            len(gallery.names),
            len(clean_named),
            "not set yet" if threshold is None else f"{threshold:.3f}",
        )
        return gallery, threshold

    def _refresh_gray(self, known: Known) -> None:
        with self._gray_lock:
            try:
                if self._known.signature != known.signature or (
                    self._gray_cache is not None
                    and self._gray_cache[0] == known.signature
                ):
                    return
                self._build_gray(known)
            finally:
                if self._gray_pending == known.signature:
                    self._gray_pending = None

    def gray(
        self, known: Known, *, wait: bool = True
    ) -> tuple[Gallery, float | None] | None:
        """Greyscale gallery and threshold for matching monochrome infrared
        tracks against colour and infrared sightings alike. Built lazily on
        first infrared query; for large galleries with `wait=False`, built in
        the background while callers fall back to the colour gallery."""
        if self.model is None or not known.names:
            return None
        with self._gray_lock:
            if self._gray_cache is not None and self._gray_cache[0] == known.signature:
                return self._gray_cache[1], self._gray_cache[2]
            if not wait and len(known.names) > SYNC_THRESHOLD_MAX:
                if self._gray_pending != known.signature:
                    self._gray_pending = known.signature
                    self._thresholds.submit(
                        self._refresh_gray, known
                    ).add_done_callback(_report_threshold_failure)
                return None
            return self._build_gray(known)

    def _later_vectors(self, model: str, sighting: str) -> NDArray[np.float32] | None:
        """A named sighting's later pictures as embeddings, read once."""
        if sighting not in self._later:
            stored = self.sightings / sighting / f"later-{model}.npy"
            if not stored.exists():
                return None
            try:
                vectors = np.load(stored).astype(np.float32)
            except (OSError, ValueError):
                logger.warning(
                    "Skipping unreadable later pictures of sighting %s", sighting
                )
                return None
            if vectors.ndim != 2 or not len(vectors):
                return None
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            usable = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0)
            self._later[sighting] = vectors[usable] / norms[usable]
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
        confirmed = frozenset(file.confirmed) & names.keys()
        self._later = {
            sighting: vectors
            for sighting, vectors in self._later.items()
            if sighting in names
        }
        self._records = {
            sighting: record
            for sighting, record in self._records.items()
            if sighting in names
        }
        self._cached_vectors = {
            sighting: vectors
            for sighting, vectors in self._cached_vectors.items()
            if sighting in names
        }
        self._cached_gray = {
            sighting: cached
            for sighting, cached in self._cached_gray.items()
            if sighting in names
        }
        means = {
            sighting: mean for sighting, (_, mean) in self._sighting_index().items()
        }
        rows: list[tuple[str, str, SightingRecord, NDArray[np.float32]]] = []
        for sighting_id, name in names.items():
            row = self._named_row(model, sighting_id, name)
            if row is not None:
                rows.append(row)
                means[sighting_id] = _mean(row[3])
        session_len = _session_length(
            record for sid, _, record, _ in rows if sid not in confirmed
        )
        raw_named = _thin_later(
            [
                NamedSighting(
                    sighting_id,
                    name,
                    record.seen[:session_len],
                    vectors,
                    self._later_vectors(model.key, sighting_id),
                    sighting_id not in confirmed,
                )
                for sighting_id, name, record, vectors in rows
            ]
        )
        provided_ids = frozenset(provided)
        named, outliers = _quarantine(raw_named, provided_ids)
        # The embedding adapts around every sighting kept, named or not.
        centre = np.mean(list(means.values()), axis=0) if means else None
        gallery = Gallery.of(named, centre)
        async_threshold = len(named) > SYNC_THRESHOLD_MAX
        threshold = (
            self._known.threshold
            if async_threshold
            else self_set_threshold(named, self.precision)
        )
        suspects = _to_suspect_records(
            find_suspects(
                named,
                provided_ids,
                gallery,
                None if async_threshold else threshold,
                outliers,
                SUSPECTS_MAX,
            )
        )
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
            provided_ids,
            confirmed,
            discarded,
            suspects,
        )
        if async_threshold:
            self._thresholds.submit(
                self._set_threshold, known, named, outliers
            ).add_done_callback(_report_threshold_failure)
        if self.coat is not None:
            self._coats.submit(
                self._set_coat_threshold, self.coat, known, named
            ).add_done_callback(_report_coat_failure)
        return known

    def _named_row(
        self, model: EmbeddingModel, sighting_id: str, name: str
    ) -> tuple[str, str, SightingRecord, NDArray[np.float32]] | None:
        """A named sighting with its embeddings, or None when it is gone or
        its embeddings cannot be compared."""
        record = self._record(sighting_id)
        if record is None:
            logger.warning("Named sighting %s no longer exists", sighting_id)
            return None
        vectors = self._vectors(model, self.sightings / sighting_id, record)
        if not _comparable(vectors):
            logger.warning(
                "Leaving out named sighting %s: its embeddings cannot be compared",
                sighting_id,
            )
            return None
        return sighting_id, name, record, vectors

    def _set_threshold(
        self,
        known: Known,
        named: Sequence[NamedSighting],
        outliers: Sequence[Outlier],
    ) -> None:
        """Recompute the embedding threshold off `self._lock` for large galleries."""
        with self._lock:
            if self._known.signature != known.signature:
                return
        threshold = self_set_threshold(named, self.precision)
        suspects = _to_suspect_records(
            find_suspects(
                named, known.provided, known.gallery, threshold, outliers, SUSPECTS_MAX
            )
        )
        with self._lock:
            if self._known.signature != known.signature:
                return
            self._known = replace(
                self._known,
                threshold=threshold,
                coat_threshold=None
                if threshold is None
                else self._known.coat_threshold,
                suspects=_merge_suspects(suspects, self._known.suspects),
            )
        logger.info(
            "Naming threshold updated to %s (%d sighting(s))",
            "not set yet" if threshold is None else f"{threshold:.3f}",
            len(named),
        )

    def _set_coat_threshold(
        self, coat: CoatCheck, known: Known, named: Sequence[NamedSighting]
    ) -> None:
        """Set the threshold for scores with the coat check, as the plain one is
        set. Comparing every named sighting's coat takes minutes the first
        time; until then the threshold of the names before stands. The counts
        are kept as they are made, so a restart goes on where this one stopped."""
        with self._lock:
            if self._known.signature != known.signature:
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
            if self._known.signature == known.signature:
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
                try:
                    if self.model is None:
                        mean = _NO_VECTORS
                    elif (stored := folder / f"vectors-{self.model.key}.npy").exists():
                        vectors = np.load(stored)
                        if not _comparable(vectors):
                            continue
                        mean = _mean(vectors)
                    else:
                        continue
                    record = SightingRecord.model_validate_json(
                        (folder / "sighting.json").read_bytes()
                    )
                except (FileNotFoundError, ValidationError, ValueError):
                    logger.warning("Skipping unreadable sighting %s", folder.name)
                    continue
                self._index[record.id] = (record.seen, mean)
        return self._index

    def _remove(self, sighting: str) -> None:
        """Take a sighting's folder away whole, so readers never see it half gone."""
        self._records.pop(sighting, None)
        self._cached_vectors.pop(sighting, None)
        self._cached_gray.pop(sighting, None)
        self._later.pop(sighting, None)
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
                    for members in group(_centered_for_grouping(vectors, index)):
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

    def keep_tallies(
        self,
        source: str,
        tallies: Mapping[str, tuple[int, int] | tuple[int, int, float | None]],
    ) -> None:
        """Write for the web application how many individuals each place on a
        camera let out and how many of them got the name, so a person sees
        whether the place is marked at the right spot."""
        self._tallies[source] = {
            place: Tally(
                left=entry[0],
                named=entry[1],
                clock_offset=entry[2] if len(entry) == 3 else None,
            )
            for place, entry in tallies.items()
        }
        path = self.directory / "places.json"
        pending = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            # The first tally comes before the first sighting makes the folder.
            self.directory.mkdir(parents=True, exist_ok=True)
            pending.write_text(
                PlacesFile(places=self._tallies).model_dump_json(exclude_none=True),
                encoding="utf-8",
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

    def keep_seen(
        self,
        cam: str,
        threshold: float | None,
        camera_seen: CameraSeen,
        known_names: Collection[str],
        suspects: Sequence[SuspectSighting] = (),
    ) -> None:
        """Write for the web application which recognised individuals are on
        each camera now, where each named individual was last seen, and any
        suspect provider-named sightings awaiting review."""
        path = self.directory / "seen.json"
        if self._seen is None:
            try:
                self._seen = SeenFile.model_validate_json(path.read_bytes())
            except (FileNotFoundError, OSError, ValidationError):
                self._seen = SeenFile()
        self._seen.threshold = threshold
        self._seen.cameras[cam] = camera_seen
        self._seen.suspects = list(suspects)
        for ind in camera_seen.individuals:
            previous = self._seen.last.get(ind.name)
            if previous is None or ind.seen >= previous.seen:
                self._seen.last[ind.name] = LastSeen(
                    camera=cam, seen=ind.seen, sighting=ind.sighting
                )
        active = {
            ind.name
            for snapshot in self._seen.cameras.values()
            for ind in snapshot.individuals
        }
        valid = set(known_names) | active
        self._seen.last = {
            name: entry for name, entry in self._seen.last.items() if name in valid
        }
        pending = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            pending.write_text(self._seen.model_dump_json(), encoding="utf-8")
            pending.replace(path)
        except OSError as error:
            pending.unlink(missing_ok=True)
            raise IdentificationUnavailable(
                f"Cannot keep which individuals are seen: {error}"
            ) from error

    def _person_names(self) -> set[str]:
        try:
            content = (self.directory / "names.json").read_bytes()
        except FileNotFoundError:
            return set()
        return set(NamesFile.model_validate_json(content).names)

    def discard_provided(self, sightings: Collection[str]) -> None:
        """Remove cancelled provider-named sightings (such as repeated refusal
        stubs) unless a person has since named them."""
        if not sightings:
            return
        with self._lock:
            try:
                person = self._person_names()
                provided = self._provided_names()
                drop = [
                    sighting
                    for sighting in sightings
                    if sighting in provided and sighting not in person
                ]
                if not drop:
                    return
                for sighting in drop:
                    del provided[sighting]
                    if self._index is not None:
                        self._index.pop(sighting, None)
                    if (self.sightings / sighting).is_dir():
                        self._remove(sighting)
                self._keep_provided(provided)
            except (OSError, ValidationError) as error:
                raise IdentificationUnavailable(
                    f"Cannot remove cancelled sightings: {error}"
                ) from error
            self._richer += 1
        with self._grouping:
            self._ungrouped = True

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
            if self._index is not None and (model is None or _comparable(vectors)):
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
        """Wait for the sightings being saved, the thresholds, the coats being
        compared and the names being read, then group any new ones."""
        # Wait twice so any coalesced seen.json refresh re-submitted during the
        # first pass completes before flush returns.
        self._work.submit(lambda: None).result()
        self._work.submit(lambda: None).result()
        self._thresholds.submit(lambda: None).result()
        self._coats.submit(lambda: None).result()
        self._reading.submit(lambda: None).result()
        with self._grouping:
            ungrouped, self._ungrouped = self._ungrouped, False
            self._regrouped = monotonic()
        if ungrouped:
            self.regroup()
            self._thresholds.submit(lambda: None).result()

    def close(self) -> None:
        if self.coat is not None:
            self.coat.stopping.set()
        try:
            self.flush()
        except IdentificationUnavailable as error:
            logger.error("Grouping sightings for naming failed: %s", error)
        finally:
            self._work.shutdown()
            self._thresholds.shutdown()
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
        # spoke last. `carried` is a display-only continuity name inherited from
        # a recently lost recognised track; never saved to provided.json.
        self.person: Given | None = None
        self.provided: Given | None = None
        self.carried: str | None = None
        # Its pictures since it came by its name, with when that was, while it
        # is followed, and the sightings kept of it so, on the register's thread.
        self.leaving: tuple[datetime, _Visit] | None = None
        self.named: list[str] = []
        # The sighting's similarity to each named individual, with the gallery
        # and later-vector revision it was computed against.
        self.compared: tuple[Gallery, int, NDArray[np.float32]] | None = None
        # The same with the coat check, by one thread at a time: the names
        # live pictures last asked it for, its last answer, and the coat
        # details the sighting shares with every picture it was compared with.
        self.check: Known | None = None
        self.checking = Lock()
        self.checked: tuple[Known, NDArray[np.float32]] | None = None
        self.shared: dict[Picture, int] = {}

    def similarities(
        self,
        known: Known,
        sighting: _Sighting,
        gallery: Gallery | None = None,
    ) -> NDArray[np.float32]:
        target = known.gallery if gallery is None else gallery
        revision = self.later.revision
        if (
            self.compared is None
            or self.compared[0] is not target
            or self.compared[1] != revision
        ):
            later = list(self.later.vectors)
            vectors = (
                np.concatenate([sighting.vectors, np.stack(later)])
                if later
                else sighting.vectors
            )
            self.compared = (target, revision, target.similarities(vectors))
        return self.compared[2]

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
    gallery: Gallery | None = None,
) -> dict[int, Individual]:
    names = (known.gallery if gallery is None else gallery).names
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
    individuals = {
        track_id: _called(
            _individual(track_id, track.label, sighting, names, decision, number),
            track,
        )
        for (track_id, (track, sighting)), decision, number in zip(
            saved.items(), decisions, given, strict=True
        )
    }
    return _apply_carried(individuals, saved)


def _apply_carried(
    individuals: dict[int, Individual],
    saved: Mapping[int, tuple[_Track, _Sighting]],
) -> dict[int, Individual]:
    """Keep a lost recognised track's display name on its continuation when the
    new fragment is not yet recognised on its own and no neighbour claims it."""
    claimed = {
        track_id: ind.name
        for track_id, ind in individuals.items()
        if ind.name is not None
    }
    for track_id, ind in list(individuals.items()):
        if ind.name is not None:
            continue
        track = saved[track_id][0]
        carried = track.carried
        if carried is None:
            continue
        if any(claimed.get(other) == carried for other in track.beside):
            continue
        existing = next((c.score for c in ind.candidates if c.name == carried), 0.0)
        others = (c for c in ind.candidates if c.name != carried)
        candidates = (Candidate(carried, existing), *others)[:CANDIDATES]
        individuals[track_id] = replace(ind, candidates=candidates, recognised=True)
        claimed[track_id] = carried
    return individuals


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
    gray: Gallery | None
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
    of the name it carries, or a person who names its sighting. Its pictures
    from then on that differ from those kept under the name are saved as a
    sighting with that name.
    """

    def __init__(
        self,
        register: Register,
        places: Mapping[str, Iterable[ProviderPlace]] | None = None,
    ):
        self.register = register
        self._places = places or {}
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
        self._tallies: dict[str, dict[str, tuple[int, int, float | None]]] = {}
        # Per source, old_track_id -> new_track_id after followed-track handover,
        # so repeated-refusal cancellation follows tracker breaks.
        self._handed_to: dict[str, dict[int, int]] = {}
        # Per source, how often its tracks have to be decided again: one was
        # first seen beside another, or came by another name.
        self._together: dict[str, int] = {}
        self._named: dict[str, _Naming] = {}
        # Per source, the names its tracks last heard what people said from.
        self._heard: dict[str, Known] = {}
        # Per source, coalesced state for barn-wide seen.json snapshots.
        self._seen_state: dict[
            str,
            tuple[frozenset[int], frozenset[int], int, tuple[int, int, int] | None],
        ] = {}
        self._seen_at: dict[str, datetime] = {}
        self._seen_pending: set[str] = set()
        self._seen_dirty: set[str] = set()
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
        monochrome = all(_is_monochrome(seen.picture) for seen in pictures)
        return _Sighting(record.id, vectors, monochrome)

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
            for track_id in place.take_cancelled():
                self._cancel_provided(source, tracks, track_id, place.provider.name)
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
        tallies = {
            place.name: (*place.tally(), place.clock_offset()) for place in places
        }
        if tallies != self._tallies.get(source):
            self._tallies[source] = tallies
            self.register.submit(
                lambda: self.register.keep_tallies(source, tallies)
            ).add_done_callback(_report_failure)

    def _cancel_provided(
        self, source: str, tracks: Mapping[int, _Track], track_id: int, by: str
    ) -> None:
        """Undo a repeated-refusal provider naming on `track_id` (following any
        `_take_over` handoff chain), dropping any unsaved visit and removing
        already-saved bar-stub sightings unless a person has named it."""
        links = self._handed_to.get(source, {})
        visited: set[int] = set()
        while track_id in links and track_id not in visited:
            visited.add(track_id)
            track_id = links[track_id]
        track = tracks.get(track_id)
        if track is None or track.provided is None or track.provided.by != by:
            return
        track.provided = None
        if track.person is not None:
            return
        self._together[source] = self._together.get(source, 0) + 1
        track.leaving = None

        def discard() -> None:
            named, track.named = track.named, []
            self.register.discard_provided(named)

        self.register.submit(discard).add_done_callback(_report_failure)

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
        if after is not None:
            track.carried = None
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
        new_id: int,
        track: _Track,
        observation: Observation,
        box: BoundingBox,
    ) -> None:
        """Let a new track go on under the name and with the visit of a
        followed one that was lost near it moments before, when it looks like
        one of that one's pictures: a tracker gave the individual a new
        number. When no followed track matches, carries a recently lost
        recognised track's display name without writing to `provided.json`.
        Not inside a place where a provider says who is, where the next one
        stands, and only with a model that recognises: the likeness model finds
        different individuals alike."""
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
        nearest: tuple[float, int, _Track, tuple[datetime, _Visit]] | None = None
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
                nearest = (distance, track_id, old, old.leaving)
        if nearest is None:
            self._carry_recognised(
                source, tracks, seen, track, observation, box, (x, y), reach
            )
            return
        _, old_id, old, leaving = nearest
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
                    track.carried = None
                    old.person = old.provided = old.leaving = None
                    old.named = []
                    self._handed_to.setdefault(source, {})[old_id] = new_id
                    self._together[source] = self._together.get(source, 0) + 1
            if given is not None:
                logger.info(
                    "A new track where %s was lost %s (likeness %.2f)",
                    given.name,
                    "goes on under its name" if same else "is not taken for it",
                    alike,
                )

        self.register.submit(take_over).add_done_callback(_report_failure)

    def _nearest_recognised(
        self,
        naming: _Naming,
        tracks: Mapping[int, _Track],
        seen: set[int],
        now: datetime,
        centre: tuple[float, float],
        reach: float,
    ) -> tuple[_Track, _Sighting, str] | None:
        lost_max = self.register.rules.visit.lost_max
        x, y = centre
        best: tuple[float, _Track, _Sighting, str] | None = None
        for track_id, old in tracks.items():
            if (
                track_id in seen
                or old.box is None
                or (now - old.last).total_seconds() > lost_max
            ):
                continue
            ind = naming.individuals.get(track_id)
            old_saved = old.saved
            if ind is None or ind.name is None or old_saved is None:
                continue
            if not len(old_saved.vectors):
                continue
            distance = hypot(
                x - (old.box.x1 + old.box.x2) / 2, y - (old.box.y1 + old.box.y2) / 2
            )
            if distance <= reach and (best is None or distance < best[0]):
                best = (distance, old, old_saved, ind.name)
        return None if best is None else best[1:]

    def _carry_recognised(
        self,
        source: str,
        tracks: Mapping[int, _Track],
        seen: set[int],
        track: _Track,
        observation: Observation,
        box: BoundingBox,
        centre: tuple[float, float],
        reach: float,
    ) -> None:
        """Carry a recently lost model-recognised track's name onto a close
        continuation for display only (never saved as a training label)."""
        naming = self._named.get(source)
        if naming is None:
            return
        found = self._nearest_recognised(
            naming, tracks, seen, observation.date, centre, reach
        )
        if found is None:
            return
        old, old_saved, name = found
        last = old.last
        raw_picture, outline = _cut(observation.image, box)
        if _is_monochrome(raw_picture) != old_saved.monochrome:
            return
        picture = _masked(raw_picture, outline)
        same_min = self.register.rules.visit.lost_same_min

        def carry() -> None:
            later = list(old.later.vectors[-CARRY_LATER_MAX:])
            before = (
                np.concatenate([old_saved.vectors, np.stack(later)])
                if later
                else old_saved.vectors
            )
            if float((before @ self.register.same([picture])[0]).max()) < same_min:
                return
            with self._lock:
                if old.last == last and track.given is None and track.carried is None:
                    track.carried = name
                    self._together[source] = self._together.get(source, 0) + 1

        self.register.submit(carry).add_done_callback(_report_failure)

    def _look_later(
        self,
        source: str,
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
            if _is_monochrome(picture) != sighting.monochrome:
                return
            vector = model.embed([_masked(picture, outline)])[0]
            beside = [
                saved.vectors for other in others if (saved := other.saved) is not None
            ]
            if track.later.add(vector, sighting, beside):
                with self._lock:
                    self._together[source] = self._together.get(source, 0) + 1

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
            self._look_later(source, tracks, track, observation, box)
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
                    self._take_over(
                        source, tracks, seen, track_id, track, observation, box
                    )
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
            self._keep_up(source, tracks, now)
            self._seen_soon(source, tracks, now)
        self.register.regroup_soon()

    def _seen_soon(
        self, source: str, tracks: Mapping[int, _Track], now: datetime
    ) -> None:
        """Schedule a coalesced seen.json update for `source`, holding `_lock`."""
        active = frozenset(
            track_id
            for track_id, track in tracks.items()
            if (now - track.last).total_seconds() < GONE
        )
        submitted = frozenset(
            track_id for track_id in active if tracks[track_id].sighting is not None
        )
        state = (
            active,
            submitted,
            self._together.get(source, 0),
            self.register.latest.signature,
        )
        prev = self._seen_state.get(source)
        last_at = self._seen_at.get(source)
        elapsed = None if last_at is None else (now - last_at).total_seconds()
        interval = SEEN_INTERVAL if active else SEEN_IDLE
        if state == prev and elapsed is not None and elapsed < interval:
            return
        self._seen_state[source] = state
        self._seen_at[source] = now
        if source in self._seen_pending:
            self._seen_dirty.add(source)
            return
        self._seen_pending.add(source)
        self.register.submit(partial(self._update_seen, source)).add_done_callback(
            _report_seen_failure
        )

    def _update_seen(self, source: str) -> None:
        resubmitted = False
        try:
            with self._lock:
                now = self._seen_at.get(source)
                if now is None:
                    self._seen_dirty.discard(source)
                    return
                self._seen_dirty.discard(source)
                tracks = dict(self._tracks.get(source, {}))
            known = self.register.known()
            decided = self._decided(source, known, wait_gray=False)
            by_name: dict[str, SeenIndividual] = {}
            unnamed = 0
            for track_id, track in tracks.items():
                if (now - track.last).total_seconds() >= GONE:
                    continue
                individual = decided.get(track_id)
                if individual is None or individual.name is None:
                    unnamed += 1
                    continue
                since = track.first.isoformat()
                seen = track.last.isoformat()
                existing = by_name.get(individual.name)
                if existing is None:
                    by_name[individual.name] = SeenIndividual(
                        name=individual.name,
                        sighting=individual.sighting,
                        since=since,
                        seen=seen,
                    )
                else:
                    by_name[individual.name] = SeenIndividual(
                        name=individual.name,
                        sighting=(
                            individual.sighting
                            if seen >= existing.seen
                            else existing.sighting
                        ),
                        since=min(existing.since, since),
                        seen=max(existing.seen, seen),
                    )
            individuals = sorted(by_name.values(), key=lambda ind: _name_key(ind.name))
            snapshot = CameraSeen(
                updated=now.isoformat(), individuals=individuals, unnamed=unnamed
            )
            self.register.keep_seen(
                camera_id(source),
                known.threshold,
                snapshot,
                known.names.values(),
                known.suspects,
            )
            with self._lock:
                if source in self._seen_dirty:
                    self._seen_dirty.discard(source)
                    resubmitted = True
                    self.register.submit(
                        partial(self._update_seen, source)
                    ).add_done_callback(_report_seen_failure)
        finally:
            if not resubmitted:
                with self._lock:
                    self._seen_pending.discard(source)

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
        forgot = False
        for track_id, track in list(tracks.items()):
            away = (now - track.last).total_seconds()
            if away >= self.register.rules.visit.end_away:
                self._follow(source, track_id, track)
            if away >= FORGOTTEN:
                del tracks[track_id]
                forgot = True
            elif away >= GONE and track.sighting is None:
                self._save(source, track_id, track)
            elif track.later.unkept and (now - track.kept).total_seconds() >= KEEPING:
                track.kept = now
                self._keep_later(track)
        if forgot and (links := self._handed_to.get(source)):
            self._handed_to[source] = {
                src: dst for src, dst in links.items() if dst in tracks
            }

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
        if (
            coat is None
            or known.coat_threshold is None
            or sighting.monochrome
            or track.check is known
        ):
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

    def _decided(
        self, source: str, known: Known, *, wait_gray: bool = False
    ) -> dict[int, Individual]:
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
        mono = {k: v for k, v in saved.items() if v[1].monochrome}
        gray = self.register.gray(known, wait=wait_gray) if mono else None
        gray_gallery = None if gray is None else gray[0]
        naming = self._named.get(source)
        if (
            naming is not None
            and naming.known is known
            and naming.together == together
            and naming.saved == frozenset(saved)
            and naming.checked == checked
            and naming.gray is gray_gallery
        ):
            return naming.individuals
        rgb_threshold = (
            known.threshold if known.coat_threshold is None else known.coat_threshold
        )
        if gray is None:
            individuals = _decide(
                saved,
                known,
                lambda track, sighting: self._similarities(track, known, sighting),
                rgb_threshold,
            )
        else:
            g_gallery, g_threshold = gray
            color = {k: v for k, v in saved.items() if not v[1].monochrome}
            individuals = {}
            if color:
                individuals |= _decide(
                    color,
                    known,
                    lambda track, sighting: self._similarities(track, known, sighting),
                    rgb_threshold,
                )
            individuals |= _decide(
                mono,
                known,
                lambda track, sighting: track.similarities(known, sighting, g_gallery),
                g_threshold,
                gallery=g_gallery,
            )
        self._named[source] = _Naming(
            known, together, frozenset(saved), checked, gray_gallery, individuals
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
                if not sighting.monochrome:
                    self._check(coat, tracks[track_id], known, sighting)
        decided = self._decided(source, known, wait_gray=True)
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
_report_threshold_failure = _reporting("Setting the naming threshold")
_report_seen_failure = _reporting("Updating seen individuals")
