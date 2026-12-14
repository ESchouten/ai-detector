"""Follow tracked individuals across frames and identify live tracks and events."""

from __future__ import annotations

import logging
from bisect import bisect_left
from collections import Counter, deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from math import hypot
from threading import Lock
from time import monotonic, perf_counter
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.passages import (
    PassageSnapshot,
    TrackPassages,
    new_passage_id,
)
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import Reader, Reading, around
from aidetector.adapters.individuals.records import (
    CameraSeen,
    Finding,
    Given,
    GraySeen,
    SeenIndividual,
    SightingRecord,
    SuspectSighting,
)
from aidetector.adapters.individuals.register import (
    _NOTHING_KNOWN,
    PERSON,
    SIDE_MAX,
    SIGHTING_CROPS,
    Image,
    Known,
    Outline,
    Register,
    _is_monochrome,
    _masked,
    _Readings,
    _report_failure,
    _reporting,
)
from aidetector.adapters.individuals.scoring import (
    HOLD_MARGIN,
    Decision,
    Gallery,
    decide_together,
    runner_up_margin,
    usable_rows,
)
from aidetector.application.ports import IdentificationUnavailable, camera_id
from aidetector.configuration import PicturesConfig
from aidetector.domain.models import (
    BoundingBox,
    Candidate,
    DetectionEvent,
    Individual,
    Observation,
)

logger = logging.getLogger(__name__)
# A box as fractions of its picture's width and height, so that detectors
# that analyse the same camera at different sizes can compare theirs.
Place = tuple[float, float, float, float]
CANDIDATES = 3
# Smaller pictures carry too little coat for an embedding.
SIDE_MIN = 48
EDGE = 2
COVERED = 0.25
# Source-time interval between live cross-camera seen.json snapshots when active
# tracks have not otherwise changed, and when a camera stays empty.
SEEN_INTERVAL = 5.0
SEEN_IDLE = 30.0
# Pixels a saved outline may stray from the segmentation's.
OUTLINE_TOLERANCE = 1.0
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
KEEPING = 30.0
# Place-persistence continuity for a mid-frame track appearing where a named
# track (provider-, person-, or model-named) just vanished. Reuses the new
# track's saved sighting vectors (zero extra inference), applies only to live
# previews and seen.json (never delivered events, provided.json, or visits),
# and stops after CARRY_HOPS_MAX hops.
CARRY_LOST_MAX = 30.0
CARRY_DISTANCE_MAX = 0.10
CARRY_SAME_MIN = 0.60
CARRY_MARGIN_MIN = 0.10
CARRY_TAIL_MAX = 8
CARRY_HOPS_MAX = 4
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
# it under another box. A picture whose highest similarity to those taken before
# it is below `same_min` shows another individual, which the tracker went on
# with: the pictures end before it. While another individual covers more than
# `covered_max` of it, the picture is still checked for track continuity but not
# kept. A tracker may also lose a track and go on with it under a new number:
# a new track near where a followed one was lost moments before goes on under
# its name and with its pictures when its similarity meets `lost_same_min`. Of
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

# What a sighting has for embeddings where no model recognises individuals.
_NO_VECTORS = np.empty((0, 0), np.float32)


def _is_usable_vector(vector: NDArray[np.floating]) -> bool:
    return bool(np.isfinite(vector).all() and float(np.linalg.norm(vector)) > 0.0)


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


def _overlaps_any(box: BoundingBox, others: Sequence[BoundingBox]) -> bool:
    for other in others:
        if other is box:
            continue
        if min(box.x2, other.x2) > max(box.x1, other.x1) and min(
            box.y2, other.y2
        ) > max(box.y1, other.y1):
            return True
    return False


def _is_clear_outline(observation: Observation, box: BoundingBox) -> bool:
    """Whether `box` lies strictly inside frame edges and has at most `COVERED`
    of its area under other boxes' outlines (avoiding starving oblique
    neighbours whose boxes overlap before their bodies do)."""
    frame_height, frame_width = observation.image.shape[:2]
    if (
        box.x1 <= EDGE
        or box.y1 <= EDGE
        or box.x2 >= frame_width - EDGE
        or box.y2 >= frame_height - EDGE
    ):
        return False
    if not _overlaps_any(box, observation.boxes):
        return True
    return _under(box, observation.boxes) <= COVERED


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


def _name_key(name: str) -> tuple[int, int, str]:
    """Order numeric names numerically, then other names alphabetically."""
    return (0, int(name), name) if name.isdigit() else (1, 0, name.lower())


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
        self._moments: set[datetime] = set()

    def add(self, observation: Observation, box: BoundingBox) -> None:
        width, height = box.x2 - box.x1, box.y2 - box.y1
        if min(width, height) < SIDE_MIN or observation.date in self._moments:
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
        self._moments.add(observation.date)
        kept.append(
            _Seen(width * height, observation.date, *_cut(observation.image, box))
        )
        kept.sort(key=lambda seen: seen.area, reverse=True)
        del kept[room:]

    @property
    def whole(self) -> bool:
        return bool(self._clear)

    @property
    def any(self) -> bool:
        return bool(self._clear or self._other)

    def chosen(self) -> list[_Seen]:
        pool = sorted(self._clear, key=lambda seen: seen.moment)
        picks = np.linspace(0, len(pool) - 1, min(self.count, len(pool))).round()
        chosen = [pool[int(index)] for index in np.unique(picks)]
        return chosen + self._other[: self.count - len(chosen)]


class _Visit:
    """The pictures of a track that is followed since it came by a name, as
    they come: one every so often to keep, and while another individual is
    in the way one that only says whether the track still shows the same."""

    def __init__(self, rules: PicturesConfig, track_id: int | None = None) -> None:
        self.rules = rules
        self.pictures: list[_Seen] = []
        # Track IDs belonging to this visit (initial track plus any `_take_over`
        # continuations) and co-occurring neighbour tracks seen alongside them.
        self.own_tracks: set[int] = set() if track_id is None else {track_id}
        self.beside: set[int] = set()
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
    whole: bool = True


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
        if not _is_usable_vector(vector):
            return False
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


@dataclass(frozen=True)
class _Carried:
    """Live-only identity carried from a recently vanished named track."""

    name: str
    from_given: bool
    hops: int
    chain: tuple[int, ...]
    origin_sighting: str | None = None


_CarryIdent = tuple[str, bool, int, tuple[int, ...], str | None]


class _Track:
    """A track's pictures until its sighting is submitted, then the sighting."""

    def __init__(self, label: str, seen: datetime, track_id: int | None = None):
        self.id = track_id
        self.label = label
        self.first = seen
        self.last = seen
        self.seen_count = 0
        self.pictures = _Pictures()
        self.sighting: Future[_Sighting | None] | None = None
        # Where it was and when, oldest first.
        self.places: deque[tuple[datetime, Place]] = deque(maxlen=PLACES_MAX)
        self.box: BoundingBox | None = None
        # Mid-frame birth centre (None for edge/exit births) and last centre,
        # scaled by the frame diagonal for isotropic place-persistence distance.
        self.born: tuple[float, float] | None = None
        self.last_center: tuple[float, float] | None = None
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
        # Sighting ID named by an OCR reader on this track (for explicit unname).
        self.read_sighting: str | None = None
        # Live-only identity carried from a vanished named track (never written
        # to provided.json, delivered events, or used to start a visit), and a
        # one-shot flag set when carry waited on an unsaved co-occurring rival.
        self.carried: _Carried | None = None
        self.carry_retry = False
        # Its pictures since it came by its name, with when that was, while it
        # is followed, and the sightings kept of it so, on the register's thread.
        self.leaving: tuple[datetime, _Visit] | None = None
        self.named: list[str] = []
        self.passages = TrackPassages()
        # The sighting's similarity to each named individual, with the gallery
        # and later-vector revision it was computed against.
        self.compared: tuple[Gallery, int, NDArray[np.float32]] | None = None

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
        """Its name: a person's word stands above a provider's, except that an
        independent same-name provider confirmation clears `confirmed`."""
        if self.person is None:
            return self.provided
        if (
            self.person.confirmed
            and self.provided is not None
            and self.provided.name == self.person.name
            and not self.provided.confirmed
        ):
            return self.person.model_copy(update={"confirmed": False})
        return self.person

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
    held: Mapping[int, str] | None = None,
    blocked_by_id: Mapping[int, Collection[str]] | None = None,
) -> dict[int, Individual]:
    names = (known.gallery if gallery is None else gallery).names
    if not names:
        return {
            track_id: _called(
                Individual(track_id, track.label, sighting.id), track.given
            )
            for track_id, (track, sighting) in saved.items()
        }
    number = {name: index for index, name in enumerate(names)}
    in_play: list[int] = []
    resolved: dict[int, Individual] = {}
    for track_id, (track, sighting) in saved.items():
        if track.given is not None and track.given.name not in number:
            # An externally named track whose name is not yet in the gallery
            # must never compete for or reserve another gallery identity.
            decision = Decision(runner_up_margin(similarities(track, sighting)), False)
            resolved[track_id] = _called(
                _individual(track_id, track.label, sighting, names, decision, None),
                track.given,
            )
        else:
            in_play.append(track_id)
    if in_play:
        # Sort canonically by generation timestamp, track ID and sighting ID so
        # equal-margin exclusivity never depends on dict or event ordering.
        in_play.sort(
            key=lambda tid: (
                saved[tid][0].first,
                -1 if saved[tid][0].id is None else saved[tid][0].id,
                saved[tid][1].id,
            )
        )
        position = {tid: index for index, tid in enumerate(in_play)}
        given = [
            None
            if (track_given := saved[tid][0].given) is None
            else number[track_given.name]
            for tid in in_play
        ]
        previous = [
            None
            if held is None or (prev := held.get(tid)) is None
            else number.get(prev)
            for tid in in_play
        ]
        blocked = (
            None
            if blocked_by_id is None
            else [
                {number[name] for name in blocked_by_id.get(tid, ()) if name in number}
                for tid in in_play
            ]
        )
        decisions = decide_together(
            [similarities(*saved[tid]) for tid in in_play],
            [
                {position[other] for other in saved[tid][0].beside if other in position}
                for tid in in_play
            ],
            given,
            threshold,
            held=previous,
            release=HOLD_MARGIN,
            blocked=blocked,
        )
        for tid, decision, given_index in zip(in_play, decisions, given, strict=True):
            track, sighting = saved[tid]
            resolved[tid] = _called(
                _individual(tid, track.label, sighting, names, decision, given_index),
                track.given,
            )
    return {tid: resolved[tid] for tid in saved}


def _called(individual: Individual, given: Given | None) -> Individual:
    """A track goes by the name it was given, also where there is nothing to
    compare it with, or that name is not yet among those compared against."""
    if given is None or individual.name == given.name:
        return individual
    others = (c for c in individual.candidates if c.name != given.name)
    candidates = (Candidate(given.name, 1.0), *others)[:CANDIDATES]
    return replace(individual, candidates=candidates, recognised=True)


_CarryCandidate = tuple[
    float,
    int,
    _Track,
    _CarryIdent | None,
    _Sighting,
    datetime,
    int,
    tuple[float, float],
    float,
]


def _carried_valid(
    carried: _Carried,
    tracks: Mapping[int, _Track],
    known: Known,
    known_names: Collection[str],
    model_names: Mapping[int, str],
) -> bool:
    if (
        carried.origin_sighting is not None
        and known.names.get(carried.origin_sighting) != carried.name
    ):
        return False
    if any(model_names.get(step) not in (None, carried.name) for step in carried.chain):
        return False
    origin = tracks.get(carried.chain[0])
    if carried.from_given:
        if origin is not None:
            return origin.given is not None and origin.given.name == carried.name
        return carried.name in known_names
    if carried.name not in known_names:
        return False
    if origin is None:
        return True
    return (
        origin.given is not None and origin.given.name == carried.name
    ) or model_names.get(carried.chain[0]) == carried.name


def _apply_carried(
    individuals: dict[int, Individual],
    saved: Mapping[int, tuple[_Track, _Sighting]],
    tracks: Mapping[int, _Track],
    known: Known,
    model_names: Mapping[int, str],
    beside: Mapping[int, frozenset[int]],
) -> tuple[dict[int, Individual], list[tuple[int, _Carried]]]:
    """Apply live-only carried identities to tracks that have neither a given
    name nor a confident model match, respecting `beside` exclusivity and
    current origin validity. Also returns invalid carries to clear eagerly."""
    known_names = set(known.names.values())
    pending: list[tuple[bool, int, int, _Carried]] = []
    invalid: list[tuple[int, _Carried]] = []
    for track_id, (track, _) in saved.items():
        carried = track.carried
        if carried is None or track_id not in individuals:
            continue
        if not _carried_valid(carried, tracks, known, known_names, model_names):
            invalid.append((track_id, carried))
            continue
        if individuals[track_id].name is None:
            pending.append((not carried.from_given, carried.hops, track_id, carried))
    if not pending:
        return individuals, invalid
    updated = dict(individuals)
    for _, _, track_id, carried in sorted(pending):
        if any(
            (
                (other := updated.get(other_id)) is not None
                and other.name == carried.name
            )
            or (
                (other_track := tracks.get(other_id)) is not None
                and other_track.given is not None
                and other_track.given.name == carried.name
            )
            for other_id in beside.get(track_id, ())
        ):
            continue
        individual = updated[track_id]
        others = (c for c in individual.candidates if c.name != carried.name)
        candidates = (Candidate(carried.name, 1.0), *others)[:CANDIDATES]
        updated[track_id] = replace(individual, candidates=candidates, recognised=True)
    return updated, invalid


def _carry_similarity(
    sighting: _Sighting, old: _Track, old_saved: _Sighting
) -> float | None:
    tail = old.later.vectors[-CARRY_TAIL_MAX:]
    old_vectors = (
        np.concatenate([old_saved.vectors, np.stack(tail)])
        if tail
        else old_saved.vectors
    )
    q_ok, r_ok = usable_rows(sighting.vectors), usable_rows(old_vectors)
    if not q_ok.any() or not r_ok.any():
        return None
    return float((sighting.vectors[q_ok] @ old_vectors[r_ok].T).max())


def _pick_carry(
    sighting: _Sighting, candidates: Sequence[_CarryCandidate]
) -> (
    tuple[
        float,
        int,
        _Track,
        _CarryIdent,
        _Sighting,
        datetime,
        int,
        tuple[float, float],
        float,
    ]
    | None
):
    """Select the strongest vanished candidate when it is named, clears
    `CARRY_SAME_MIN`, and beats every competing candidate (named or unnamed)
    by at least `CARRY_MARGIN_MIN`."""
    scored = [
        (alike, -cand[0], cand)
        for cand in candidates
        if (alike := _carry_similarity(sighting, cand[2], cand[4])) is not None
    ]
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_alike, _, best = scored[0]
    ident = best[3]
    if ident is None or best_alike < CARRY_SAME_MIN:
        return None
    runner_up = next(
        (
            alike
            for alike, _, cand in scored[1:]
            if cand[3] is None or cand[3][0] != ident[0]
        ),
        None,
    )
    if runner_up is not None and best_alike - runner_up < CARRY_MARGIN_MIN:
        return None
    _, old_id, old, _, old_saved, old_last, old_seen, old_center, gap = best
    return (
        best_alike,
        old_id,
        old,
        ident,
        old_saved,
        old_last,
        old_seen,
        old_center,
        gap,
    )


@dataclass(frozen=True)
class _Naming:
    """A source's saved tracks as last decided together."""

    known: Known
    together: int
    saved: frozenset[tuple[int, str, int]]
    gray: Gallery | None
    individuals: dict[int, Individual]
    live: dict[int, Individual]
    model_names: dict[int, str]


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
    different individuals. An event of a detector that follows no individuals
    itself gets the tracks that were inside its boxes.
    A track comes by a given name in one way, `_name`, whoever says it: an
    identity provider for the track that leaves one of a source's `places`, a
    reader of the name it carries, or a person who names its sighting. Its
    pictures from then on that differ from those kept under the name are saved
    as a sighting with that name. Live previews and `seen.json` may also carry
    an identity across short mid-frame tracker breaks without naming sightings
    or events.
    """

    def __init__(
        self,
        register: Register,
        places: Mapping[str, Sequence[ProviderPlace]] | None = None,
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
        self._tallies: dict[str, dict[str, tuple[int, int]]] = {}
        # Per source, old_track_id -> new_track_id after followed-track handover,
        # so repeated-refusal cancellation follows tracker breaks.
        self._handed_to: dict[str, dict[int, int]] = {}
        # Per (source, place, track_id), exact track generation and Given named
        # by that place so repeat refusals never touch an unrelated later track.
        self._place_tracks: dict[tuple[str, str, int], tuple[_Track, Given]] = {}
        # Per source, how often its tracks have to be decided again: one was
        # first seen beside another, or came by another name.
        self._together: dict[str, int] = {}
        self._named: dict[str, _Naming] = {}
        # Per source, the names its tracks last heard what people said from.
        self._heard: dict[str, Known] = {}
        # Per source, coalesced state for cross-camera seen.json snapshots.
        self._seen_state: dict[
            str,
            tuple[
                frozenset[int],
                frozenset[int],
                int,
                tuple[int, int, int] | None,
                float | None,
                GraySeen | None,
                tuple[SuspectSighting, ...],
                frozenset[str],
            ],
        ] = {}
        self._seen_at: dict[str, datetime] = {}
        self._seen_pending: set[str] = set()
        self._seen_dirty: set[str] = set()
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
        whole: bool = True,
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
        monochrome = all(_is_monochrome(seen.picture) for seen in pictures)
        record = SightingRecord(
            id=uuid4().hex,
            camera=camera_id(source),
            label=label,
            track=track_id,
            seen=seen.isoformat(),
            event_id=event_id,
            crops=len(pictures),
            outlines=[list(seen.outline) for seen in pictures],
            monochrome=monochrome,
        )
        self.register.save(record, [seen.picture for seen in pictures], vectors, given)
        return _Sighting(record.id, vectors, monochrome, whole)

    def _filter_beside(
        self,
        name: str,
        same: NDArray[np.float32],
        clear: Sequence[int],
        neighbours: Sequence[NDArray[np.float32]],
        monochrome: bool,
    ) -> list[int]:
        own = self.register.vectors_of(name, monochrome)
        kept_clear: list[int] = []
        dropped = 0
        for pos, index in enumerate(clear):
            vector = same[index]
            if pos > 0:
                own_best = max(float((known @ vector).max()) for known in own)
                other_best = max(float((other @ vector).max()) for other in neighbours)
                if other_best > own_best:
                    dropped += 1
                    continue
            own.append(vector[None])
            kept_clear.append(index)
        if dropped:
            logger.info(
                "Left out %d of %d picture(s) of %s that looked more like a neighbour",
                dropped,
                len(clear),
                name,
            )
        return kept_clear

    def _beside_vectors(
        self, others: Sequence[_Track], name: str
    ) -> dict[bool, list[NDArray[np.float32]]]:
        beside: dict[bool, list[NDArray[np.float32]]] = {}
        if not others:
            return beside
        with self._lock:
            distinct = [
                other
                for other in others
                if other.given is None or other.given.name != name
            ]
        for other in distinct:
            if (other_saved := other.saved) is None or not other_saved.whole:
                continue
            usable = usable_rows(other_saved.vectors)
            if usable.any():
                beside.setdefault(other_saved.monochrome, []).append(
                    other_saved.vectors[usable]
                )
        return beside

    def _cut_on_switch(
        self,
        name: str,
        pictures: Sequence[_Seen],
        same: NDArray[np.float32],
        same_ok: NDArray[np.bool_],
    ) -> list[int]:
        clear = [
            index
            for index, seen in enumerate(pictures)
            if seen.clear and same_ok[index]
        ]
        prior = [0] if same_ok[0] else []
        for index in range(1, len(pictures)):
            if not same_ok[index]:
                continue
            if (
                prior
                and float((same[prior] @ same[index]).max())
                < self.register.rules.visit.same_min
            ):
                logger.info(
                    "The track of %s went on with another individual: %d of its "
                    "%d picture(s) are left out",
                    name,
                    sum(later >= index for later in clear),
                    len(clear),
                )
                return [earlier for earlier in clear if earlier < index]
            prior.append(index)
        return clear

    def _unlike(
        self,
        name: str,
        visit: _Visit,
        beside: Mapping[bool, Sequence[NDArray[np.float32]]] | None = None,
    ) -> Sequence[_Seen]:
        """A visit's pictures to keep that are unlike every picture kept under
        the name and every one of the visit before them that is, as the
        likeness model sees them, on the register's thread. They end before
        the first picture, kept or not, that is like none before it as
        `Register.same` sees them: the tracker went on with another
        individual. When a recognition model is configured, pictures after the
        first that look closer to a co-occurring neighbour track's sighting than
        to this individual's own pictures are also skipped."""
        if not visit.pictures:
            return []
        pictures, same = visit.same(self.register.same)
        same_ok = usable_rows(same)
        clear = self._cut_on_switch(name, pictures, same, same_ok)
        if not clear:
            return []
        visit_mono = _is_monochrome(pictures[clear[0]].picture)
        clear = [
            index
            for index in clear
            if _is_monochrome(pictures[index].picture) == visit_mono
        ]
        recognising = self.register.model is not None
        if recognising and beside and (neighbours := beside.get(visit_mono)):
            clear = self._filter_beside(name, same, clear, neighbours, visit_mono)
            if not clear:
                return []
        alike = (
            self.register.alike(
                [_masked(pictures[i].picture, pictures[i].outline) for i in clear]
            )
            if recognising
            else same[clear]
        )
        rules = self.register.rules
        kept = self.register.kept_of(name, visit_mono)
        unlike: list[_Seen] = []
        for index, vector in zip(clear, alike, strict=True):
            if not _is_usable_vector(vector):
                continue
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
        whole = track.pictures.whole
        pictures = track.pictures.chosen()
        track.pictures = _Pictures()
        label, seen = track.label, track.first

        def save() -> _Sighting | None:
            saved = self._keep(
                source, track_id, label, seen, pictures, event_id, whole=whole
            )
            if saved is not None:
                track.passages.on_sighting_saved(
                    self._lock,
                    self.register.passages,
                    at=track.last,
                    has_model=self.register.model is not None,
                    sighting=saved,
                )
                self.register.submit(
                    partial(self._carry_over, source, track_id, track, saved)
                ).add_done_callback(_report_carry_failure)
            return saved

        track.sighting = self.register.submit(save)
        track.sighting.add_done_callback(_report_failure)
        track.asked = track.kept = track.last
        return track.sighting

    def _ensure_saved(
        self, source: str, track_id: int, track: _Track, event_id: str | None = None
    ) -> Future[_Sighting | None] | None:
        """Submit `track`'s sighting once it has at least one crop."""
        if track.sighting is not None:
            return track.sighting
        if not track.pictures.any:
            return None
        return self._save(source, track_id, track, event_id)

    def _name_departures(
        self,
        source: str,
        tracks: dict[int, _Track],
        observation: Observation,
        active: Collection[int] | None = None,
    ) -> None:
        """Give each track that has just left a place the name an identity
        provider gave there, and start following it."""
        places = self._places.get(source)
        if not places:
            return
        height, width = observation.image.shape[:2]
        tracked = [
            item
            for item in _tracked(observation, self.register.labels)
            if active is None or item[0] in active
        ]
        boxes = {
            track_id: (box.x1 / width, box.y1 / height, box.x2 / width, box.y2 / height)
            for track_id, _, box in tracked
        }
        outlines: dict[int, tuple[tuple[float, float], ...]] = {}
        for track_id, _, box in tracked:
            if box.outline:
                points = np.asarray(box.outline, dtype=np.float64)
                outlines[track_id] = tuple(
                    zip(
                        (points[:, 0] / width).tolist(),
                        (points[:, 1] / height).tolist(),
                        strict=True,
                    )
                )
        for place in places:
            departures = place.departures(observation.date, boxes, outlines)
            for track_id in place.take_cancelled():
                origin = self._place_tracks.pop((source, place.name, track_id), None)
                if origin is not None:
                    target, expected = origin
                    self._cancel_provided(
                        source,
                        tracks,
                        track_id,
                        place.provider.name,
                        target=target,
                        expected=expected,
                        at=observation.date,
                    )
            for track_id, name in departures.items():
                given = Given(name=name, by=place.provider.name)
                track = tracks[track_id]
                self._place_tracks[(source, place.name, track_id)] = (track, given)
                known = self.register.latest
                track.passages.record_provider(
                    self._lock,
                    self.register.passages,
                    self.register.submit_passage,
                    lambda k=known: self.register.cached_gray(k),
                    key=id(given),
                    snap=PassageSnapshot(
                        passage_id=new_passage_id(),
                        at=observation.date,
                        camera=camera_id(source),
                        track_id=track.id,
                        label=track.label,
                        source_kind="provider",
                        by=given.by,
                        place=place.name,
                        truth=given.name,
                        known_signature=known.signature,
                        known_sightings=frozenset(known.names),
                        colour_gallery=known.gallery,
                        colour_threshold=known.threshold,
                        gray=self.register.cached_gray(known),
                        later=tuple(track.later.vectors),
                        already_labelled=track.given is not None,
                    ),
                    has_model=self.register.model is not None,
                    sighting_future=track.sighting,
                )
                self._name(source, track, given, observation.date)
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

    def _clear_carried_from(
        self,
        source: str,
        tracks: Mapping[int, _Track],
        origin: int,
        keep: str | None = None,
        person_sighting: str | None = None,
    ) -> None:
        """Drop live carried names whose chain passes through `origin` unless
        they match `keep`, holding `_lock`."""
        for other in tracks.values():
            carried = other.carried
            if carried is None or origin not in carried.chain:
                continue
            if keep is not None and carried.name == keep:
                if origin == carried.chain[0] and (
                    not carried.from_given or carried.origin_sighting != person_sighting
                ):
                    other.carried = replace(
                        carried, from_given=True, origin_sighting=person_sighting
                    )
                    self._together[source] = self._together.get(source, 0) + 1
                continue
            other.carried = None
            self._together[source] = self._together.get(source, 0) + 1

    def _resolve_handoff_track(
        self,
        source: str,
        tracks: Mapping[int, _Track],
        track_id: int,
        target: _Track | None,
    ) -> tuple[_Track | None, int | None]:
        links = self._handed_to.get(source, {})
        visited: set[int] = set()
        current_id = track_id
        while current_id in links and current_id not in visited:
            visited.add(current_id)
            current_id = links[current_id]
        track = tracks.get(current_id)
        if target is not None and track is not target:
            active_id = next(
                (tid for tid, candidate in tracks.items() if candidate is target), None
            )
            return target, active_id
        return track, (current_id if track is not None else None)

    def _cancel_provided(
        self,
        source: str,
        tracks: Mapping[int, _Track],
        track_id: int,
        by: str,
        *,
        target: _Track | None = None,
        expected: Given | None = None,
        at: datetime | None = None,
    ) -> None:
        """Undo a repeated-refusal provider naming on `track_id` (following any
        `_take_over` handoff chain), dropping any unsaved visit and removing
        already-saved bar-stub sightings unless a person has named it."""
        track, active_id = self._resolve_handoff_track(source, tracks, track_id, target)
        if track is None:
            return
        passage_target = expected if expected is not None else track.provided
        if passage_target is not None:
            track.passages.cancel(
                self.register.passages,
                self.register.submit_passage,
                key=id(passage_target),
                at=track.last if at is None else at,
                camera=camera_id(source),
                track_id=active_id if active_id is not None else track.id,
                by=by,
            )
        if (
            track.provided is None
            or track.provided.by != by
            or (expected is not None and track.provided is not expected)
        ):
            return
        track.provided = None
        if track.person is not None:
            if active_id is not None:
                self._clear_carried_from(
                    source,
                    tracks,
                    active_id,
                    keep=track.person.name,
                    person_sighting=None if track.saved is None else track.saved.id,
                )
            if track.person.confirmed:
                # Independent provider evidence was withdrawn; mark any follow-up
                # sightings from this track confirmed-only so they cannot ask in
                # calibration (runs on the FIFO register thread after queued saves).
                self.register.submit(
                    lambda: self.register.mark_confirmed(list(track.named))
                ).add_done_callback(_report_failure)
            return
        if active_id is not None:
            self._clear_carried_from(source, tracks, active_id)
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
            track.read_sighting = read
        after = track.given
        if after is not None:
            track.carried = None
        if track.id is not None and (before is not None or after is not None):
            person_sighting = (
                None
                if track.person is None
                or track.provided is not None
                or track.saved is None
                else track.saved.id
            )
            self._clear_carried_from(
                source,
                self._tracks.get(source, {}),
                track.id,
                keep=None if after is None else after.name,
                person_sighting=person_sighting,
            )
        if (before and before.name) == (after and after.name):
            return
        self._together[source] = self._together.get(source, 0) + 1
        track.leaving = (
            None if after is None else (at, _Visit(self.register.rules, track.id))
        )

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
        tracks = self._tracks.get(source, {})
        beside_ids = (visit.beside | track.beside) - visit.own_tracks - {track_id}
        others = [tracks[other] for other in beside_ids if other in tracks]

        def keep() -> None:
            chosen = self._unlike(
                given.name, visit, self._beside_vectors(others, given.name)
            )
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

    def _over_exit(
        self, source: str, observation: Observation, box: BoundingBox
    ) -> bool:
        height, width = observation.image.shape[:2]
        left, top, right, bottom = (
            box.x1 / width,
            box.y1 / height,
            box.x2 / width,
            box.y2 / height,
        )
        return any(
            place.exit is not None
            and left <= place.exit[0] <= right
            and top <= place.exit[1] <= bottom
            for place in self._places.get(source, ())
        )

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
        number. Not over a place's exit where a provider says who comes out,
        and only with a model that recognises: the likeness model finds
        different individuals alike."""
        if self.register.model is None or self._over_exit(source, observation, box):
            return
        rules = self.register.rules.visit
        height, width = observation.image.shape[:2]
        x, y = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
        reach = rules.lost_distance_max * hypot(width, height)
        nearest: tuple[float, int, _Track, tuple[datetime, _Visit]] | None = None
        for track_id, old in tracks.items():
            gap = (observation.date - old.last).total_seconds()
            if (
                track_id in seen
                or old.box is None
                or old.leaving is None
                or not old.leaving[1].pictures
                or gap < 0.0
                or gap > rules.lost_max
            ):
                continue
            distance = hypot(
                x - (old.box.x1 + old.box.x2) / 2, y - (old.box.y1 + old.box.y2) / 2
            )
            if distance <= reach and (nearest is None or distance < nearest[0]):
                nearest = (distance, track_id, old, old.leaving)
        if nearest is None:
            return
        _, old_id, old, leaving = nearest
        last = old.last
        seen_count = old.seen_count
        raw_picture, outline = _cut(observation.image, box)
        new_mono = _is_monochrome(raw_picture)
        picture = _masked(raw_picture, outline)
        self.register.submit(
            partial(
                self._complete_take_over,
                source,
                old_id,
                old,
                new_id,
                track,
                leaving,
                last,
                seen_count,
                picture,
                new_mono,
                rules.lost_same_min,
            )
        ).add_done_callback(_report_failure)

    def _complete_take_over(
        self,
        source: str,
        old_id: int,
        old: _Track,
        new_id: int,
        track: _Track,
        leaving: tuple[datetime, _Visit],
        last: datetime,
        seen_count: int,
        picture: Image,
        new_mono: bool,
        lost_same_min: float,
    ) -> None:
        pictures, before = leaving[1].same(self.register.same)
        if not pictures or _is_monochrome(pictures[0].picture) != new_mono:
            return
        same_mod = np.fromiter(
            (_is_monochrome(seen.picture) == new_mono for seen in pictures),
            dtype=bool,
            count=len(pictures),
        )
        probe = self.register.same([picture])[0]
        usable = same_mod & usable_rows(before)
        if not usable.any() or not _is_usable_vector(probe):
            return
        alike = float((before[usable] @ probe).max())
        with self._lock:
            tracks = self._tracks.get(source, {})
            given = old.given
            # Only while the lost one is still lost and followed, and
            # nobody named the new one meanwhile.
            same = (
                alike >= lost_same_min
                and given is not None
                and tracks.get(old_id) is old
                and tracks.get(new_id) is track
                and old.leaving is leaving
                and old.last == last
                and old.seen_count == seen_count
                and track.given is None
            )
            if same:
                leaving[1].own_tracks.add(new_id)
                leaving[1].beside |= old.beside
                track.person, track.provided = old.person, old.provided
                track.read_sighting = old.read_sighting
                track.leaving, track.named = leaving, old.named
                old.passages.hand_over_to(track.passages)
                old.person = old.provided = old.read_sighting = old.leaving = None
                old.named = []
                for key, (place_track, place_given) in list(self._place_tracks.items()):
                    if key[0] == source and place_track is old:
                        self._place_tracks[key] = (track, place_given)
                self._handed_to.setdefault(source, {})[old_id] = new_id
                self._together[source] = self._together.get(source, 0) + 1
        if given is not None:
            logger.info(
                "A new track where %s was lost %s (likeness %.2f)",
                given.name,
                "goes on under its name" if same else "is not taken for it",
                alike,
            )

    @staticmethod
    def _track_identity(
        track_id: int,
        track: _Track,
        tracks: Mapping[int, _Track],
        naming: _Naming | None,
    ) -> _CarryIdent | None:
        """`(name, from_given, hops, chain, origin_sighting)` for a track
        eligible to hand on: given name first, then pure model recognition,
        then an unsuppressed carried name."""
        if (given := track.given) is not None:
            person_sighting = (
                None
                if track.person is None
                or track.provided is not None
                or track.saved is None
                else track.saved.id
            )
            return given.name, True, 0, (track_id,), person_sighting
        model_names = {} if naming is None else naming.model_names
        if (model_name := model_names.get(track_id)) is not None:
            return model_name, False, 0, (track_id,), None
        if (carried := track.carried) is None or carried.hops >= CARRY_HOPS_MAX:
            return None
        if (
            naming is not None
            and track_id in naming.live
            and naming.live[track_id].name != carried.name
        ):
            return None
        if any(
            (
                (other := tracks.get(other_id)) is not None
                and other.given is not None
                and other.given.name == carried.name
            )
            or model_names.get(other_id) == carried.name
            for other_id in track.beside
        ):
            return None
        return (
            carried.name,
            carried.from_given,
            carried.hops,
            (*carried.chain, track_id),
            carried.origin_sighting,
        )

    @staticmethod
    def _active_names(
        tracks: Mapping[int, _Track],
        naming: _Naming | None,
        since: datetime,
        exclude: int,
    ) -> set[str]:
        model_names = {} if naming is None else naming.model_names
        live = {} if naming is None else naming.live
        active: set[str] = set()
        for other_id, other in tracks.items():
            if other_id == exclude or other.last < since:
                continue
            if other.given is not None:
                active.add(other.given.name)
            elif (model_name := model_names.get(other_id)) is not None:
                active.add(model_name)
            elif other.carried is not None and (
                other_id not in live or live[other_id].name == other.carried.name
            ):
                active.add(other.carried.name)
        return active

    @staticmethod
    def _claimed_parents(tracks: Mapping[int, _Track]) -> set[int]:
        return {
            other.carried.chain[-1]
            for other in tracks.values()
            if other.carried is not None
        }

    def _carry_candidates(
        self,
        source: str,
        new_id: int,
        track: _Track,
        sighting: _Sighting,
    ) -> list[_CarryCandidate]:
        """All recently vanished saved tracks (named and unnamed) within
        `track`'s birth window and radius in the same modality, holding `_lock`."""
        if track.born is None or track.given is not None or track.carried is not None:
            return []
        bx, by = track.born
        tracks = self._tracks.get(source, {})
        handed = self._handed_to.get(source, {})
        claimed = self._claimed_parents(tracks)
        naming = self._named.get(source)
        candidates: list[_CarryCandidate] = []
        for old_id, old in tracks.items():
            if (
                old_id == new_id
                or old_id in track.beside
                or old_id in handed
                or old_id in claimed
                or old.last_center is None
                or old.last >= track.first
            ):
                continue
            gap = (track.first - old.last).total_seconds()
            if gap > CARRY_LOST_MAX:
                continue
            dist = hypot(bx - old.last_center[0], by - old.last_center[1])
            if dist > CARRY_DISTANCE_MAX:
                continue
            old_saved = old.saved
            if (
                old_saved is None
                or old_saved.monochrome != sighting.monochrome
                or not len(old_saved.vectors)
            ):
                continue
            ident = self._track_identity(old_id, old, tracks, naming)
            candidates.append(
                (
                    dist,
                    old_id,
                    old,
                    ident,
                    old_saved,
                    old.last,
                    old.seen_count,
                    old.last_center,
                    gap,
                )
            )
        return candidates

    @staticmethod
    def _carry_rivals(
        tracks: Mapping[int, _Track],
        new_id: int,
        track: _Track,
        old_id: int,
        old_last: datetime,
        old_center: tuple[float, float],
        monochrome: bool,
    ) -> tuple[bool, list[_Sighting]]:
        """Co-occurring mid-frame tracks born near where `old_id` vanished,
        holding `_lock`."""
        pending = False
        saved_rivals: list[_Sighting] = []
        for other_id in track.beside:
            if other_id == new_id or (other := tracks.get(other_id)) is None:
                continue
            if (
                other.born is None
                or other.given is not None
                or other.carried is not None
                or old_id in other.beside
                or other.first <= old_last
                or (other.first - old_last).total_seconds() > CARRY_LOST_MAX
                or hypot(other.born[0] - old_center[0], other.born[1] - old_center[1])
                > CARRY_DISTANCE_MAX
            ):
                continue
            if (other_saved := other.saved) is None:
                pending_sighting = (
                    other.sighting is not None and not other.sighting.done()
                ) or (other.sighting is None and other.pictures.any)
                if (
                    pending_sighting
                    and (track.last - other.last).total_seconds() < GONE
                ):
                    pending = True
            elif other_saved.monochrome == monochrome and len(other_saved.vectors):
                saved_rivals.append(other_saved)
        return pending, saved_rivals

    def _wake_waiting_rivals(self, source: str, track: _Track) -> None:
        with self._lock:
            tracks = self._tracks.get(source, {})
            ready: list[tuple[int, _Track, _Sighting]] = []
            for other_id in track.beside:
                other = tracks.get(other_id)
                if (
                    other is not None
                    and other.carry_retry
                    and other.given is None
                    and other.carried is None
                    and (other_saved := other.saved) is not None
                ):
                    other.carry_retry = False
                    ready.append((other_id, other, other_saved))
        for other_id, other, other_saved in ready:
            self.register.submit(
                partial(
                    self._carry_over,
                    source,
                    other_id,
                    other,
                    other_saved,
                    retry=True,
                )
            ).add_done_callback(_report_carry_failure)

    def _carry_over(
        self,
        source: str,
        new_id: int,
        track: _Track,
        sighting: _Sighting,
        *,
        retry: bool = False,
    ) -> None:
        """Carry a recently vanished named track's live identity onto `track`
        using the embeddings `_save` already computed (zero extra inference)."""
        try:
            self._try_carry_over(source, new_id, track, sighting)
        finally:
            if not retry:
                self._wake_waiting_rivals(source, track)

    def _try_carry_over(
        self,
        source: str,
        new_id: int,
        track: _Track,
        sighting: _Sighting,
    ) -> None:
        if self.register.model is None or not len(sighting.vectors):
            return
        with self._lock:
            candidates = self._carry_candidates(source, new_id, track, sighting)
        picked = _pick_carry(sighting, candidates)
        if picked is None:
            return
        (
            best_alike,
            old_id,
            old,
            ident,
            old_saved,
            old_last,
            old_seen,
            old_center,
            gap,
        ) = picked
        with self._lock:
            tracks = self._tracks.get(source, {})
            has_pending, saved_rivals = self._carry_rivals(
                tracks, new_id, track, old_id, old_last, old_center, sighting.monochrome
            )
            if has_pending:
                track.carry_retry = True
                return
        if any(
            (rival_alike := _carry_similarity(rival, old, old_saved)) is not None
            and best_alike - rival_alike < CARRY_MARGIN_MIN
            for rival in saved_rivals
        ):
            return
        carried = _Carried(ident[0], ident[1], ident[2] + 1, ident[3], ident[4])
        with self._lock:
            tracks = self._tracks.get(source, {})
            naming = self._named.get(source)
            active = self._active_names(tracks, naming, track.first, new_id)
            pending_now, rivals_now = self._carry_rivals(
                tracks, new_id, track, old_id, old_last, old_center, sighting.monochrome
            )
            if pending_now:
                track.carry_retry = True
                return
            if (
                tracks.get(new_id) is not track
                or tracks.get(old_id) is not old
                or track.given is not None
                or track.carried is not None
                or old_id in self._claimed_parents(tracks)
                or old_id in self._handed_to.get(source, {})
                or old.last != old_last
                or old.seen_count != old_seen
                or old.last_center != old_center
                or old_id in track.beside
                or self._track_identity(old_id, old, tracks, naming) != ident
                or carried.name in active
                or len(rivals_now) != len(saved_rivals)
            ):
                return
            track.carried = carried
            self._together[source] = self._together.get(source, 0) + 1
            self._seen_soon(source, tracks, track.last)
        logger.info(
            "Track %d carries name %s from lost track %d (likeness %.2f, gap %.1fs)",
            new_id,
            carried.name,
            old_id,
            best_alike,
            gap,
        )

    def _look_later(
        self,
        source: str,
        tracks: dict[int, _Track],
        track: _Track,
        observation: Observation,
        box: BoundingBox,
    ) -> None:
        """Embed one more clear picture of a saved track, when the model has time."""
        model = self.register.model
        if (
            model is None
            or min(box.x2 - box.x1, box.y2 - box.y1) < SIDE_MIN
            or not self.register.sides.free
        ):
            return
        track.asked = observation.date
        if not _is_clear_outline(observation, box):
            return
        picture, outline = _cut(observation.image, box)
        others = [tracks[other] for other in track.beside if other in tracks]

        def embed() -> None:
            if (sighting := track.saved) is None:
                return
            if _is_monochrome(picture) != sighting.monochrome:
                return
            vector = model.embed([_masked(picture, outline)])[0]
            with self._lock:
                own_name = None if track.given is None else track.given.name
                distinct = [
                    other
                    for other in others
                    if own_name is None
                    or other.given is None
                    or other.given.name != own_name
                ]
            beside = [
                saved.vectors
                for other in distinct
                if (saved := other.saved) is not None
                and saved.whole
                and saved.monochrome == sighting.monochrome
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
        pre_known = self.register.latest
        pre_gray = self.register.cached_gray(pre_known)
        pre_later = tuple(track.later.vectors)
        pre_labelled = track.given is not None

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
                    track.passages.record_reader(
                        self._lock,
                        self.register.passages,
                        self.register.submit_passage,
                        lambda k=pre_known: self.register.cached_gray(k),
                        key=id(given),
                        snap=PassageSnapshot(
                            passage_id=new_passage_id(),
                            at=moment,
                            camera=camera_id(source),
                            track_id=track.id,
                            label=track.label,
                            source_kind="reader",
                            by=given.by,
                            place=None,
                            truth=given.name,
                            known_signature=pre_known.signature,
                            known_sightings=frozenset(pre_known.names),
                            colour_gallery=pre_known.gallery,
                            colour_threshold=pre_known.threshold,
                            gray=pre_gray,
                            later=pre_later,
                            already_labelled=pre_labelled or track.given is not None,
                        ),
                        has_model=self.register.model is not None,
                        sighting=sighting,
                    )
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

    def _flush_track_data(self, source: str, track_id: int, track: _Track) -> None:
        """Flush a track's unsaved sighting, visit, and later vectors before
        retiring or forgetting it, holding `_lock`."""
        self._follow(source, track_id, track)
        if track.sighting is None:
            self._ensure_saved(source, track_id, track)
        elif track.later.unkept:
            self._keep_later(track)

    def _drop_track_refs(
        self,
        source: str,
        tracks: Mapping[int, _Track],
        track_id: int,
        *,
        clear_carried: bool,
    ) -> None:
        """Remove stale references to a retired or forgotten `track_id`, holding `_lock`."""
        for place in self._places.get(source, ()):
            place.forget(track_id)
        for other in tracks.values():
            other.beside.discard(track_id)
            if (
                clear_carried
                and other.carried is not None
                and track_id in other.carried.chain
            ):
                other.carried = None
        if links := self._handed_to.get(source):
            self._handed_to[source] = {
                src: dst
                for src, dst in links.items()
                if src != track_id and dst != track_id
            }
        if (naming := self._named.get(source)) is not None and (
            track_id in naming.model_names
            or track_id in naming.individuals
            or track_id in naming.live
        ):
            self._named[source] = replace(
                naming,
                model_names={
                    tid: name
                    for tid, name in naming.model_names.items()
                    if tid != track_id
                },
            )
        self._together[source] = self._together.get(source, 0) + 1

    def _expire_forgotten(
        self,
        source: str,
        tracks: dict[int, _Track],
        now: datetime,
        *,
        prune_places: bool = True,
    ) -> None:
        """Flush and remove tracks unseen for at least `FORGOTTEN`, holding `_lock`."""
        for track_id, track in list(tracks.items()):
            if (now - track.last).total_seconds() >= FORGOTTEN:
                self._flush_track_data(source, track_id, track)
                del tracks[track_id]
                self._drop_track_refs(source, tracks, track_id, clear_carried=False)
        if prune_places and self._place_tracks:
            place_keep = max(
                FORGOTTEN,
                max(
                    (place.rules.repeat_max for place in self._places.get(source, ())),
                    default=0.0,
                )
                + 60.0,
            )
            for key, (owner, _) in list(self._place_tracks.items()):
                if (
                    key[0] == source
                    and (now - owner.last).total_seconds() >= place_keep
                ):
                    del self._place_tracks[key]

    def _active_track(
        self,
        source: str,
        tracks: dict[int, _Track],
        seen: set[int],
        track_id: int,
        label: str,
        observation: Observation,
        box: BoundingBox,
        center: tuple[float, float],
        inside: bool,
    ) -> _Track:
        """Return the current `_Track` for `track_id`, retiring any old generation
        after a gap of at least `GONE`, holding `_lock`."""
        now = observation.date
        track = tracks.get(track_id)
        if track is not None:
            gap = (now - track.last).total_seconds()
            if gap >= GONE:
                self._flush_track_data(source, track_id, track)
                del tracks[track_id]
                self._drop_track_refs(source, tracks, track_id, clear_carried=True)
                track = None
            elif gap >= self.register.rules.visit.end_away:
                self._follow(source, track_id, track)
        if track is None:
            track = tracks[track_id] = _Track(label, now, track_id)
            if inside and not self._over_exit(source, observation, box):
                track.born = center
            self._take_over(source, tracks, seen, track_id, track, observation, box)
        return track

    def observe(self, source: str, observation: Observation) -> None:
        """Watch an observation's tracks; cheap enough to call for every one."""
        now = observation.date
        with self._lock:
            tracks = self._tracks.setdefault(source, {})
            self._expire_forgotten(source, tracks, now, prune_places=False)
            tracked = [
                item
                for item in _tracked(observation, self.register.labels)
                if (prev := tracks.get(item[0])) is None or now >= prev.last
            ]
            seen = {track_id for track_id, _, _ in tracked}
            height, width = observation.image.shape[:2]
            diag = hypot(width, height)
            active_frame: list[tuple[int, _Track, BoundingBox, bool]] = []
            for track_id, label, box in tracked:
                cx = (box.x1 + box.x2) / (2 * diag)
                cy = (box.y1 + box.y2) / (2 * diag)
                inside = (
                    box.x1 > EDGE
                    and box.y1 > EDGE
                    and box.x2 < width - EDGE
                    and box.y2 < height - EDGE
                )
                track = self._active_track(
                    source,
                    tracks,
                    seen,
                    track_id,
                    label,
                    observation,
                    box,
                    (cx, cy),
                    inside,
                )
                track.last = now
                track.seen_count += 1
                track.box = box
                track.last_center = (cx, cy) if inside else None
                if (
                    not track.places
                    or (now - track.places[-1][0]).total_seconds() >= PLACED
                ):
                    track.places.append((now, _places(observation, [box])[0]))
                was_saved = track.sighting is not None
                if not was_saved:
                    track.pictures.add(observation, box)
                    since = (now - track.first).total_seconds()
                    # One coming in from the edge waits for a whole picture.
                    if since >= SETTLED and (track.pictures.whole or since >= PARTIAL):
                        self._ensure_saved(source, track_id, track)
                active_frame.append((track_id, track, box, was_saved))
            self._seen_together(source, tracks, seen)
            for track_id, track, box, was_saved in active_frame:
                if was_saved:
                    self._look_again(source, tracks, track, observation, box)
                self._follow(source, track_id, track, observation, box)
            self._name_departures(source, tracks, observation, seen)
            self._keep_up(source, tracks, now)
            self._seen_soon(source, tracks, now)
            active_sightings = [
                saved.id
                for track in tracks.values()
                if (now - track.last).total_seconds() < GONE
                and (saved := track.saved) is not None
            ]
        if active_sightings:
            self.register.hold(active_sightings)
        self.register.tidy_soon()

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
        latest = self.register.latest
        state = (
            active,
            submitted,
            self._together.get(source, 0),
            latest.signature,
            latest.threshold,
            self.register.gray_seen(),
            latest.suspects,
            latest.quarantined,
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
            decided = self._decided(
                source, known, wait_gray=False, include_carried=True
            )
            by_name: dict[str, SeenIndividual] = {}
            unnamed = 0
            known_name_set = set(known.names.values())
            for track_id, track in tracks.items():
                if (now - track.last).total_seconds() >= GONE:
                    continue
                individual = decided.get(track_id)
                if individual is None or individual.name is None:
                    unnamed += 1
                    continue
                has_given = track.given is not None or (
                    track.carried is not None
                    and track.carried.from_given
                    and individual.name == track.carried.name
                    and track.carried.chain[0] in tracks
                )
                if not has_given and individual.name not in known_name_set:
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
                known.quarantined,
                self.register.gray_seen(),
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
        self._expire_forgotten(source, tracks, now)
        for track_id, track in list(tracks.items()):
            away = (now - track.last).total_seconds()
            if away >= self.register.rules.visit.end_away:
                self._follow(source, track_id, track)
            if away >= GONE and track.sighting is None:
                self._ensure_saved(source, track_id, track)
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

    def _clear_invalid_carried(
        self,
        source: str,
        invalid: Sequence[tuple[int, _Carried]],
        known: Known,
        heard: Known | None,
    ) -> None:
        if not invalid or known is not heard:
            return
        with self._lock:
            live_tracks = self._tracks.get(source, {})
            for track_id, carried in invalid:
                track = live_tracks.get(track_id)
                if track is not None and track.carried is carried:
                    track.carried = None

    def _sync_heard_locked(
        self, source: str, tracks: Mapping[int, _Track], latest: Known
    ) -> None:
        """Sync person names, confirmations, and explicit OCR unnames from
        `latest` onto active tracks, holding `_lock`."""
        self._heard[source] = latest
        for track in tracks.values():
            if (
                track.read_sighting is not None
                and track.read_sighting in latest.unnamed
                and track.provided is not None
                and track.provided.by in self.register.readers
            ):
                track.provided = None
                track.read_sighting = None
                if track.person is None:
                    track.leaving = None
                    if track.id is not None:
                        self._clear_carried_from(source, tracks, track.id)
                self._together[source] = self._together.get(source, 0) + 1
            if (sighting := track.saved) is None:
                continue
            name = (
                None
                if sighting.id in latest.provided
                else latest.names.get(sighting.id)
            )
            given = (
                None
                if name is None
                else Given(
                    name=name,
                    by=PERSON,
                    confirmed=sighting.id in latest.confirmed,
                )
            )
            self._name(source, track, given, track.last)

    def _decide_modalities(
        self,
        saved: dict[int, tuple[_Track, _Sighting]],
        known: Known,
        gray: tuple[Gallery, float | None] | None,
        beside: Mapping[int, frozenset[int]],
        *,
        held: Mapping[int, str] | None = None,
    ) -> dict[int, Individual]:
        """Decide colour and monochrome tracks with cross-modality veto-only
        exclusivity: monochrome given names block co-occurring colour tracks,
        and colour given or recognised names block co-occurring monochrome tracks."""
        mono = {k: v for k, v in saved.items() if v[1].monochrome}
        color = (
            saved
            if not mono
            else {k: v for k, v in saved.items() if not v[1].monochrome}
        )
        individuals: dict[int, Individual] = {}
        if color:
            blocked_color = (
                None
                if not mono
                else {
                    tid: {
                        g.name
                        for other in beside.get(tid, ())
                        if other in mono and (g := mono[other][0].given) is not None
                    }
                    for tid in color
                }
            )
            individuals |= _decide(
                color,
                known,
                lambda track, sighting: track.similarities(known, sighting),
                known.threshold,
                held=held,
                blocked_by_id=blocked_color,
            )
        if mono:
            blocked_mono = (
                None
                if not color
                else {
                    tid: {
                        ind.name
                        for other in beside.get(tid, ())
                        if (ind := individuals.get(other)) is not None
                        and ind.name is not None
                    }
                    for tid in mono
                }
            )
            if gray is None:
                individuals |= _decide(
                    mono,
                    known,
                    lambda _track, _sighting: np.empty(0, np.float32),
                    None,
                    gallery=_NOTHING_KNOWN.gallery,
                    blocked_by_id=blocked_mono,
                )
            else:
                g_gallery, g_threshold = gray
                individuals |= _decide(
                    mono,
                    known,
                    lambda track, sighting: track.similarities(
                        known, sighting, g_gallery
                    ),
                    g_threshold,
                    gallery=g_gallery,
                    blocked_by_id=blocked_mono,
                )
        return individuals

    def _decided(
        self,
        source: str,
        known: Known,
        *,
        wait_gray: bool = False,
        include_carried: bool = False,
    ) -> dict[int, Individual]:
        """A source's saved tracks, compared with the named individuals and
        decided together; decided again only after something changed. What
        people said of their sightings since is heard first, from the names
        last read, so that an older `known` takes no name back."""
        with self._lock:
            tracks = dict(self._tracks.get(source, {}))
            if self._heard.get(source) is not (latest := self.register.latest):
                self._sync_heard_locked(source, tracks, latest)
            heard = self._heard.get(source)
            beside = {tid: frozenset(track.beside) for tid, track in tracks.items()}
            together = self._together.get(source, 0)
        saved = {
            track_id: (track, sighting)
            for track_id, track in tracks.items()
            if (sighting := track.saved) is not None
        }
        cache_key = frozenset(
            (track_id, sighting.id, track.later.revision)
            for track_id, (track, sighting) in saved.items()
        )
        has_mono = any(sighting.monochrome for _, sighting in saved.values())
        gray = self.register.gray(known, wait=wait_gray) if has_mono else None
        gray_gallery = None if gray is None else gray[0]
        naming = self._named.get(source)
        if (
            naming is not None
            and naming.known is known
            and naming.together == together
            and naming.saved == cache_key
            and naming.gray is gray_gallery
        ):
            return naming.live if include_carried else naming.individuals
        individuals = self._decide_modalities(saved, known, gray, beside)
        # Live-only hysteresis for colour tracks while `known` stays unchanged;
        # delivered events (`individuals`) always require the full threshold.
        prev_colour_held = (
            naming.model_names
            if naming is not None and naming.known is known and naming.model_names
            else None
        )
        has_color = any(not sighting.monochrome for _, sighting in saved.values())
        live_base = (
            self._decide_modalities(saved, known, gray, beside, held=prev_colour_held)
            if has_color and prev_colour_held
            else individuals
        )
        model_names = {
            track_id: ind.name
            for track_id, ind in live_base.items()
            if ind.name is not None and saved[track_id][0].given is None
        }
        live, invalid = _apply_carried(
            live_base, saved, tracks, known, model_names, beside
        )
        self._clear_invalid_carried(source, invalid, known, heard)
        published = _Naming(
            known,
            together,
            cache_key,
            gray_gallery,
            individuals,
            live,
            model_names,
        )
        with self._lock:
            current_tracks = self._tracks.get(source, {})
            if self._together.get(source, 0) == together and all(
                current_tracks.get(tid) is track for tid, (track, _) in saved.items()
            ):
                self._named[source] = published
        return live if include_carried else individuals

    def identity(self, source: str, track_id: int) -> Individual | None:
        """What the live pictures show for a track; None until it is saved.

        Meant for one live-picture thread: names.json is looked at once a
        second, and tracks are decided again only after something changed.
        """
        with self._lock:
            track = self._tracks.get(source, {}).get(track_id)
        if track is None or track.saved is None:
            return None
        known = self._latest_known()
        return self._decided(source, known, include_carried=True).get(track_id)

    def _event_tracks(self, event: DetectionEvent) -> dict[int, _Track]:
        """The event's tracks, in the order they appear (preferring scored
        observations when present). Tracks live pictures never showed come from
        the event."""
        scored_only = any(obs.confidence for obs in event.observations)
        observations = [
            obs for obs in event.observations if not scored_only or obs.confidence
        ]
        with self._lock:
            watched = set(self._tracks.get(event.source, {}))
        order: dict[int, None] = {}
        fresh: dict[int, _Track] = {}
        pictures = []
        for observation in observations:
            seen = set()
            for track_id, label, box in _tracked(observation, self.register.labels):
                seen.add(track_id)
                order[track_id] = None
                if track_id not in watched:
                    track = fresh.setdefault(
                        track_id, _Track(label, observation.date, track_id)
                    )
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
        """The watched tracks that were inside another detector's event
        (using scored observations when present), most often inside first."""
        with self._lock:
            tracks = dict(self._tracks.get(event.source, {}))
            places = {
                track_id: tuple(track.places) for track_id, track in tracks.items()
            }
        scored_only = any(obs.confidence for obs in event.observations)
        boxed = [
            observation
            for observation in event.observations
            if observation.boxes and (not scored_only or observation.confidence)
        ]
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
                (track_id, future)
                for track_id, track in tracks.items()
                if (future := self._ensure_saved(source, track_id, track, event_id))
                is not None
            ]
        saved = {
            track_id: sighting
            for track_id, future in pending
            if (sighting := future.result()) is not None
        }
        if not saved:
            return ()
        self.register.hold(sighting.id for sighting in saved.values())
        known = self.register.known()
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


_report_carry_failure = _reporting("Carrying track identity")
_report_seen_failure = _reporting("Updating seen individuals")
