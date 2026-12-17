"""Follow tracked individuals across frames and identify live tracks and events."""

from __future__ import annotations

import logging
from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from math import hypot
from threading import Lock
from time import monotonic, perf_counter
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.carry import (
    CARRY_MARGIN_MIN,
    Carried,
    active_names,
    apply_carried,
    carry_candidates,
    carry_rivals,
    carry_similarity,
    claimed_parents,
    clear_carried_from,
    pick_carry,
    track_identity,
)
from aidetector.adapters.individuals.crops import (
    EDGE,
    SIDE_MIN,
    Image,
    Seen,
    Sighting,
    covered,
    cut,
    is_clear_outline,
    is_monochrome,
    is_usable_vector,
    masked,
)
from aidetector.adapters.individuals.passages import (
    PassageSnapshot,
    TrackPassages,
    new_passage_id,
)
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import (
    Reader,
    Reading,
    Readings,
    around,
    worn,
)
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
    NOTHING_KNOWN,
    PERSON,
    SIGHTING_CROPS,
    Known,
    Register,
    report_failure,
    reporting,
)
from aidetector.adapters.individuals.scoring import (
    HOLD_MARGIN,
    Decision,
    Gallery,
    decide_together,
    runner_up_margin,
)
from aidetector.adapters.individuals.visits import (
    Visit,
    beside_vectors,
    nearest_lost_visit,
    select_unlike,
    take_over_likeness,
)
from aidetector.adapters.media.images import observation_image
from aidetector.application.ports import IdentificationUnavailable, camera_id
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
# Source-time interval between live cross-camera seen.json snapshots when active
# tracks have not otherwise changed, and when a camera stays empty.
SEEN_INTERVAL = 5.0
SEEN_IDLE = 30.0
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


def _name_key(name: str) -> tuple[int, int, str]:
    """Order numeric names numerically, then other names alphabetically."""
    return (0, int(name), name) if name.isdigit() else (1, 0, name.lower())


class _Pictures:
    """A track's best pictures so far, cut out as they come, so no frame is kept.

    Whole pictures, away from the frame's edge and not largely covered by
    another box, come first, largest first and spread over time so they show
    different moments; others only make up the number. Each keeps its
    outline, when a segmentation model gave one.
    """

    def __init__(self, count: int = SIGHTING_CROPS):
        self.count = count
        self._clear: list[Seen] = []
        self._other: list[Seen] = []
        self._moments: set[datetime] = set()

    def add(self, observation: Observation, box: BoundingBox) -> None:
        width, height = box.x2 - box.x1, box.y2 - box.y1
        if min(width, height) < SIDE_MIN or observation.date in self._moments:
            return
        image = observation_image(observation)
        frame_height, frame_width = image.shape[:2]
        clear = (
            box.x1 > EDGE
            and box.y1 > EDGE
            and box.x2 < frame_width - EDGE
            and box.y2 < frame_height - EDGE
            and not covered(box, observation.boxes)
        )
        kept, room = (
            (self._clear, 2 * self.count) if clear else (self._other, self.count)
        )
        # Only the best `room` can be chosen, so only those are cut out.
        if len(kept) == room and width * height <= kept[-1].area:
            return
        self._moments.add(observation.date)
        kept.append(Seen(width * height, observation.date, *cut(image, box)))
        kept.sort(key=lambda seen: seen.area, reverse=True)
        del kept[room:]

    @property
    def whole(self) -> bool:
        return bool(self._clear)

    @property
    def any(self) -> bool:
        return bool(self._clear or self._other)

    def chosen(self) -> list[Seen]:
        pool = sorted(self._clear, key=lambda seen: seen.moment)
        picks = np.linspace(0, len(pool) - 1, min(self.count, len(pool))).round()
        chosen = [pool[int(index)] for index in np.unique(picks)]
        return chosen + self._other[: self.count - len(chosen)]


def _tracked(
    observation: Observation, labels: frozenset[str]
) -> Iterator[tuple[int, str, BoundingBox]]:
    for box in observation.boxes:
        if box.track_id is not None and box.label is not None and box.label in labels:
            yield box.track_id, box.label, box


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
        sighting: Sighting,
        beside: Sequence[NDArray[np.float32]],
    ) -> bool:
        """Keep a picture, unless it looks more like a sighting seen beside this
        track: a tracker's number can jump to a neighbour, whose pictures must
        not count for this one. Her own other sides do count, however little
        they look like her first pictures."""
        if not is_usable_vector(vector):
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


def _individual(
    track_id: int,
    label: str,
    sighting: Sighting,
    names: Sequence[str],
    decision: Decision,
    given: int | None,
) -> Individual:
    # A name that did not beat the runner-up penalty is not a useful
    # suggestion, even in a small gallery.
    scores = decision.scores
    eligible = np.flatnonzero((scores > 0) & np.isfinite(scores))
    order = eligible[np.argsort(-scores[eligible], kind="stable")][:CANDIDATES].tolist()
    # A name a person gave this very sighting outranks any comparison.
    if given is not None:
        order = [given, *(i for i in order if i != given)]
    candidates = tuple(
        Candidate(names[i], float(scores[i])) for i in order[:CANDIDATES]
    )
    return Individual(track_id, label, sighting.id, candidates, decision.recognised)


class _Track:
    """A track's pictures until its sighting is submitted, then the sighting."""

    def __init__(self, label: str, seen: datetime, track_id: int | None = None):
        self.id = track_id
        self.label = label
        self.first = seen
        self.last = seen
        self.seen_count = 0
        self.pictures = _Pictures()
        self.sighting: Future[Sighting | None] | None = None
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
        self.readings: dict[str, Readings] = {}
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
        self.carried: Carried | None = None
        self.carry_retry = False
        # Its pictures since it came by its name, with when that was, while it
        # is followed, and the sightings kept of it so, on the register's thread.
        self.leaving: tuple[datetime, Visit] | None = None
        self.named: list[str] = []
        self.passages = TrackPassages()
        # The sighting's similarity to each named individual, with the gallery
        # and later-vector revision it was computed against.
        self.compared: tuple[Gallery, int, NDArray[np.float32]] | None = None

    def similarities(
        self,
        known: Known,
        sighting: Sighting,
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
    def saved(self) -> Sighting | None:
        if (
            self.sighting is None
            or not self.sighting.done()
            or self.sighting.exception() is not None
        ):
            return None
        return self.sighting.result()


def _decide(
    saved: dict[int, tuple[_Track, Sighting]],
    known: Known,
    similarities: Callable[[_Track, Sighting], NDArray[np.float32]],
    threshold: float | None,
    gallery: Gallery | None = None,
    held: Mapping[int, str] | None = None,
    blocked_by_id: Mapping[int, Collection[str]] | None = None,
    beside: Mapping[int, Collection[int]] | None = None,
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
            row = similarities(track, sighting)
            scores = runner_up_margin(row).copy()
            scores[row <= 0] = -np.inf
            decision = Decision(scores, False)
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
                {
                    position[other]
                    for other in (
                        saved[tid][0].beside if beside is None else beside.get(tid, ())
                    )
                    if other in position
                }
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


def _places(image: Image, boxes: Sequence[BoundingBox]) -> list[Place]:
    height, width = image.shape[:2]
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


def _owner(
    reading: Reading, everyone: Sequence[BoundingBox], margin: float
) -> BoundingBox | None:
    """The one individual a find in the whole picture hangs on: worn by exactly
    one, and within no other's box with its margin, since a tag of one cow
    standing against another is within both."""
    cx = (reading.box[0] + reading.box[2]) / 2
    cy = (reading.box[1] + reading.box[3]) / 2
    wearing, near = [], 0
    for box in everyone:
        across, down = margin * (box.x2 - box.x1), margin * (box.y2 - box.y1)
        if (
            box.x1 - across <= cx < box.x2 + across
            and box.y1 - down <= cy < box.y2 + down
        ):
            near += 1
        outline = np.asarray(box.outline, np.int32).reshape(-1, 2)
        if (
            worn(reading, outline)
            if len(outline) >= 3
            else box.x1 <= cx < box.x2 and box.y1 <= cy < box.y2
        ):
            wearing.append(box)
    return wearing[0] if len(wearing) == 1 and near == 1 else None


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
        # When each reader last searched each camera's whole picture.
        self._scanned: dict[tuple[str, str], datetime] = {}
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
        self._known = NOTHING_KNOWN
        self._looked = -LOOKING
        self._failure: str | None = None

    def _keep(
        self,
        source: str,
        track_id: int,
        label: str,
        seen: datetime,
        pictures: Sequence[Seen],
        event_id: str | None = None,
        given: Given | None = None,
        whole: bool = True,
    ) -> Sighting | None:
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
                [masked(seen.picture, seen.outline) for seen in pictures]
            )
        monochrome = all(is_monochrome(seen.picture) for seen in pictures)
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
        return Sighting(record.id, vectors, monochrome, whole)

    def _save(
        self, source: str, track_id: int, track: _Track, event_id: str | None = None
    ) -> Future[Sighting | None]:
        whole = track.pictures.whole
        pictures = track.pictures.chosen()
        track.pictures = _Pictures()
        label, seen = track.label, track.first

        def save() -> Sighting | None:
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
        track.sighting.add_done_callback(report_failure)
        track.asked = track.kept = track.last
        return track.sighting

    def _ensure_saved(
        self, source: str, track_id: int, track: _Track, event_id: str | None = None
    ) -> Future[Sighting | None] | None:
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
        height, width = observation_image(observation).shape[:2]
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
                ).add_done_callback(report_failure)
        tallies = {place.name: place.tally() for place in places}
        if tallies != self._tallies.get(source):
            self._tallies[source] = tallies
            self.register.submit(
                lambda: self.register.keep_tallies(source, tallies)
            ).add_done_callback(report_failure)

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
        if clear_carried_from(tracks, origin, keep, person_sighting):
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
                ).add_done_callback(report_failure)
            return
        if active_id is not None:
            self._clear_carried_from(source, tracks, active_id)
        self._together[source] = self._together.get(source, 0) + 1
        track.leaving = None

        def discard() -> None:
            named, track.named = track.named, []
            self.register.discard_provided(named)

        self.register.submit(discard).add_done_callback(report_failure)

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
            None if after is None else (at, Visit(self.register.rules, track.id))
        )

        def rename() -> None:
            named, track.named = track.named, []
            self.register.unname(named)
            if read is not None and after is not None and after is given:
                self.register.provide(read, after)
                track.named.append(read)

        self.register.submit(rename).add_done_callback(report_failure)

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
        name = given.name
        tracks = self._tracks.get(source, {})
        beside_ids = (visit.beside | track.beside) - visit.own_tracks - {track_id}
        others = [tracks[other] for other in beside_ids if other in tracks]

        def keep() -> None:
            with self._lock:
                distinct = [
                    other
                    for other in others
                    if other.given is None or other.given.name != name
                ]
            chosen = select_unlike(
                self.register,
                name,
                visit,
                beside_vectors([other.saved for other in distinct]),
            )
            missed = ", ".join(
                f"{count} {why}" for why, count in visit.missed.most_common()
            )
            logger.info(
                "Keeping %d of %d picture(s) of %s; observations without one: %s",
                len(chosen),
                sum(seen.clear for seen in visit.pictures),
                name,
                missed or "none",
            )
            saved = self._keep(source, track_id, label, left, chosen, given=given)
            if saved is not None:
                track.named.append(saved.id)

        self.register.submit(keep).add_done_callback(report_failure)

    def _over_exit(
        self, source: str, observation: Observation, box: BoundingBox
    ) -> bool:
        height, width = observation_image(observation).shape[:2]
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
        nearest = nearest_lost_visit(tracks, seen, observation, box, rules)
        if nearest is None:
            return
        old_id, old, leaving = nearest
        last = old.last
        seen_count = old.seen_count
        raw_picture, outline = cut(observation_image(observation), box)
        new_mono = is_monochrome(raw_picture)
        picture = masked(raw_picture, outline)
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
        ).add_done_callback(report_failure)

    def _complete_take_over(
        self,
        source: str,
        old_id: int,
        old: _Track,
        new_id: int,
        track: _Track,
        leaving: tuple[datetime, Visit],
        last: datetime,
        seen_count: int,
        picture: Image,
        new_mono: bool,
        lost_same_min: float,
    ) -> None:
        alike = take_over_likeness(self.register, leaving[1], picture, new_mono)
        if alike is None:
            return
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

    def _wake_waiting_rivals(self, source: str, track: _Track) -> None:
        with self._lock:
            tracks = self._tracks.get(source, {})
            ready: list[tuple[int, _Track, Sighting]] = []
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
        sighting: Sighting,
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
        sighting: Sighting,
    ) -> None:
        if self.register.model is None or not len(sighting.vectors):
            return
        with self._lock:
            candidates = carry_candidates(
                self._tracks.get(source, {}),
                self._handed_to.get(source, {}),
                self._named.get(source),
                new_id,
                track,
                sighting,
            )
        picked = pick_carry(sighting, candidates)
        if picked is None:
            return
        cand = picked.candidate
        carried = picked.identity
        with self._lock:
            tracks = self._tracks.get(source, {})
            has_pending, saved_rivals = carry_rivals(
                tracks,
                new_id,
                track,
                cand.track_id,
                cand.last,
                cand.last_center,
                sighting.monochrome,
                GONE,
            )
            if has_pending:
                track.carry_retry = True
                return
        if any(
            (rival_alike := carry_similarity(rival, cand.track, cand.saved)) is not None
            and picked.alike - rival_alike < CARRY_MARGIN_MIN
            for rival in saved_rivals
        ):
            return
        with self._lock:
            tracks = self._tracks.get(source, {})
            naming = self._named.get(source)
            active = active_names(tracks, naming, track.first, new_id)
            pending_now, rivals_now = carry_rivals(
                tracks,
                new_id,
                track,
                cand.track_id,
                cand.last,
                cand.last_center,
                sighting.monochrome,
                GONE,
            )
            if pending_now:
                track.carry_retry = True
                return
            if (
                tracks.get(new_id) is not track
                or tracks.get(cand.track_id) is not cand.track
                or track.given is not None
                or track.carried is not None
                or cand.track_id in claimed_parents(tracks)
                or cand.track_id in self._handed_to.get(source, {})
                or cand.track.last != cand.last
                or cand.track.seen_count != cand.seen_count
                or cand.track.last_center != cand.last_center
                or cand.track_id in track.beside
                or track_identity(cand.track_id, cand.track, tracks, naming) != carried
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
            cand.track_id,
            picked.alike,
            cand.gap,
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
        if not is_clear_outline(observation, box):
            return
        picture, outline = cut(observation_image(observation), box)
        others = [tracks[other] for other in track.beside if other in tracks]

        def embed() -> None:
            if (sighting := track.saved) is None:
                return
            if is_monochrome(picture) != sighting.monochrome:
                return
            vector = model.embed([masked(picture, outline)])[0]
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
        defer: bool = False,
    ):
        """Read one more picture of a saved track, at the size the camera gave
        it and with a margin, since a box leaves out what sticks out, such as
        ears, when the readers have time.

        With `defer`, return the reading step instead of
        submitting it; it then takes the finds in the whole picture."""
        if min(box.x2 - box.x1, box.y2 - box.y1) < SIDE_MIN or (
            not defer and not self.register.reading.free
        ):
            return None
        moment = track.looked[name] = observation.date
        image = observation_image(observation)
        left, top, right, bottom = around(
            image, (box.x1, box.y1, box.x2, box.y2), reader.rules.margin
        )
        picture = image[top:bottom, left:right].copy()
        outline = np.asarray(box.outline, np.int32).reshape(-1, 2) - (left, top)
        pre_known = self.register.latest
        pre_gray = self.register.cached_gray(pre_known)
        pre_later = tuple(track.later.vectors)
        pre_labelled = track.given is not None

        def read(whole: list | None = None) -> None:
            if (sighting := track.saved) is None:
                return
            readings = track.readings.setdefault(name, Readings())
            before = readings.name
            if whole is None:
                found = reader.read(picture)
            else:
                # Finds in the whole picture, moved into this track's picture.
                found = [
                    replace(
                        reading,
                        box=(
                            reading.box[0] - left,
                            reading.box[1] - top,
                            reading.box[2] - left,
                            reading.box[3] - top,
                        ),
                    )
                    for reading in whole
                    if left <= (reading.box[0] + reading.box[2]) / 2 < right
                    and top <= (reading.box[1] + reading.box[3]) / 2 < bottom
                ]
            readings.add(
                [
                    reading
                    for reading in found
                    if not len(outline) or worn(reading, outline)
                ],
                picture,
                reader.rules,
                reader.herd,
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
        return None

    def _scan_whole(
        self,
        source: str,
        observation: Observation,
        saved: list[tuple[_Track, BoundingBox]],
        everyone: list[BoundingBox],
    ) -> None:
        """Readers with `whole_picture` look for what carries a name in the
        whole picture, every `interval` seconds per camera, when they have
        time, and give each find to the one track it hangs on."""
        now = observation.date
        for name, reader in self.register.readers.items():
            cameras = reader.rules.cameras
            if not reader.rules.whole_picture or (
                cameras is not None and source not in cameras
            ):
                continue
            last = self._scanned.get((source, name))
            if (
                not saved
                or (
                    last is not None
                    and (now - last).total_seconds() < reader.rules.interval
                )
                or not self.register.reading.free
            ):
                continue
            self._scanned[(source, name)] = now
            self.register.reading.submit(
                partial(self._scan, source, name, reader, observation, saved, everyone)
            )

    def _scan(
        self,
        source: str,
        name: str,
        reader: Reader,
        observation: Observation,
        saved: list[tuple[_Track, BoundingBox]],
        everyone: list[BoundingBox],
    ) -> None:
        """Search a whole picture, on the readers' thread; only a track a find
        hangs on gets a reading step, so the others cost nothing."""
        whole = reader.read(observation_image(observation))
        owners = [
            (reading, _owner(reading, everyone, reader.rules.margin))
            for reading in whole
        ]
        for track, box in saved:
            mine = [reading for reading, owner in owners if owner is box]
            if not mine:
                continue
            with self._lock:
                step = self._read(
                    source, name, reader, track, observation, box, defer=True
                )
            if step is not None:
                step(mine)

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
            cameras = reader.rules.cameras
            if cameras is not None and source not in cameras:
                continue
            if reader.rules.whole_picture:
                continue
            looked = track.looked.get(name, track.first)
            if (now - looked).total_seconds() >= reader.rules.interval:
                self._read(source, name, reader, track, observation, box)

    def _keep_later(self, track: _Track) -> None:
        def keep() -> None:
            if (sighting := track.saved) is not None and track.later.unkept:
                track.later.unkept = False
                self.register.keep_later(sighting.id, np.stack(track.later.vectors))

        self.register.submit(keep).add_done_callback(report_failure)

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
            image = observation_image(observation)
            height, width = image.shape[:2]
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
                    track.places.append((now, _places(image, [box])[0]))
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
            self._scan_whole(
                source,
                observation,
                [
                    (track, box)
                    for _, track, box, was_saved in active_frame
                    if was_saved
                ],
                [box for _, _, box, _ in active_frame],
            )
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
                # A change marked while this waited its turn stays marked: the
                # sightings it is about are saved by work that waits behind
                # this, so they are written by the update that follows.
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
        invalid: Sequence[tuple[int, Carried]],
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
        saved: dict[int, tuple[_Track, Sighting]],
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
                beside=beside,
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
                    gallery=NOTHING_KNOWN.gallery,
                    blocked_by_id=blocked_mono,
                    beside=beside,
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
                    beside=beside,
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
        live, invalid = apply_carried(
            live_base, saved, tracks, known, model_names, beside, CANDIDATES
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
            for box in observation.boxes:
                if box.track_id is None:
                    continue
                if box.label in self.register.labels:
                    seen.add(box.track_id)
                    order[box.track_id] = None
                    if box.track_id not in watched:
                        track = fresh.setdefault(
                            box.track_id,
                            _Track(box.label, observation.date, box.track_id),
                        )
                        track.last = observation.date
                        track.pictures.add(observation, box)
                elif box.track_id in watched:
                    # Two-stage classifier events carry the Stage-1 individual's
                    # track_id under a behaviour label (e.g. waterbag, legs, mount).
                    seen.add(box.track_id)
                    order[box.track_id] = None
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
        # Frames of one source are one size, and the best is kept as it came.
        frame = observation_image(event.best)
        for observation in boxed:
            boxes = _places(frame, observation.boxes)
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

    def _nearby_watched(self, event: DetectionEvent) -> dict[int, _Track]:
        """Watched cow tracks close to a two-stage event's best-frame boxes
        (e.g. a cow beside a calf or both cows in a mounting)."""
        best = event.best
        if not best.boxes:
            return {}
        frame = observation_image(best)
        event_places = _places(frame, best.boxes)
        if not event_places:
            return {}
        with self._lock:
            tracks = dict(self._tracks.get(event.source, {}))
            places = {
                track_id: _place_at(tuple(track.places), best.date)
                for track_id, track in tracks.items()
            }
        margin = 0.12
        nearby: dict[int, _Track] = {}
        for track_id, place in places.items():
            if place is None:
                continue
            px1, py1, px2, py2 = place
            for ex1, ey1, ex2, ey2 in event_places:
                pad_x = max(margin, (ex2 - ex1) * 0.5)
                pad_y = max(margin, (ey2 - ey1) * 0.5)
                if (
                    px2 >= ex1 - pad_x
                    and px1 <= ex2 + pad_x
                    and py2 >= ey1 - pad_y
                    and py1 <= ey2 + pad_y
                ):
                    nearby[track_id] = tracks[track_id]
                    break
        return nearby

    def identify(self, event: DetectionEvent, event_id: str) -> tuple[Individual, ...]:
        tracks = self._event_tracks(event)
        if not tracks:
            tracks = self._inside(event)
        if any(
            box.label is not None and box.label not in self.register.labels
            for box in event.best.boxes
        ):
            for track_id, track in self._nearby_watched(event).items():
                tracks.setdefault(track_id, track)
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


_report_carry_failure = reporting("Carrying track identity")
_report_seen_failure = reporting("Updating seen individuals")
