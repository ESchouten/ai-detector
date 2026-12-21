"""Followed-visit collection, switch detection, novelty selection, and handover."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from math import hypot
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.crops import (
    EDGE,
    SIDE_MIN,
    Image,
    Seen,
    Sighting,
    cut,
    is_monochrome,
    is_usable_vector,
    masked,
    under,
)
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.individuals.scoring import usable_rows
from aidetector.adapters.media.images import observation_image
from aidetector.configuration import PicturesConfig, VisitConfig
from aidetector.domain.models import BoundingBox, Observation

logger = logging.getLogger(__name__)


class Visit:
    """The pictures of a track that is followed since it came by a name, as
    they come: one every so often to keep, and while another individual is
    in the way one that only says whether the track still shows the same."""

    def __init__(self, rules: PicturesConfig, track_id: int | None = None) -> None:
        self.rules = rules
        self.pictures: list[Seen] = []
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
        frame_height, frame_width = observation_image(observation).shape[:2]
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
            if under(box, observation.boxes) > rules.covered_max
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
            Seen(
                width * height,
                observation.date,
                *cut(observation_image(observation), box),
                clear=crowded is None,
            )
        )
        if crowded is None:
            self._clear = observation.date

    def same(
        self, see: Callable[[Sequence[Image]], NDArray[np.float32]]
    ) -> tuple[list[Seen], NDArray[np.float32]]:
        """Its pictures so far, and how `see` sees each."""
        pictures = list(self.pictures)
        if len(pictures) > len(self._same):
            new = pictures[len(self._same) :]
            self._same.extend(see([masked(seen.picture, seen.outline) for seen in new]))
        return pictures, np.stack(self._same[: len(pictures)])


class _VisitTrackLike(Protocol):
    last: datetime
    box: BoundingBox | None
    leaving: tuple[datetime, Visit] | None


def beside_vectors(
    sightings: Sequence[Sighting | None],
) -> dict[bool, list[NDArray[np.float32]]]:
    """Group usable embedding matrices of whole neighbour sightings by modality."""
    beside: dict[bool, list[NDArray[np.float32]]] = {}
    for other_saved in sightings:
        if other_saved is None or not other_saved.whole:
            continue
        usable = usable_rows(other_saved.vectors)
        if usable.any():
            beside.setdefault(other_saved.monochrome, []).append(
                other_saved.vectors[usable]
            )
    return beside


def cut_on_switch(
    name: str,
    pictures: Sequence[Seen],
    same: NDArray[np.float32],
    same_ok: NDArray[np.bool_],
    same_min: float,
) -> list[int]:
    clear = [
        index for index, seen in enumerate(pictures) if seen.clear and same_ok[index]
    ]
    prior = [0] if same_ok[0] else []
    for index in range(1, len(pictures)):
        if not same_ok[index]:
            continue
        if prior and float((same[prior] @ same[index]).max()) < same_min:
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


def filter_beside(
    register: Register,
    name: str,
    same: NDArray[np.float32],
    clear: Sequence[int],
    neighbours: Sequence[NDArray[np.float32]],
    monochrome: bool,
) -> list[int]:
    own = register.vectors_of(name, monochrome)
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


def select_unlike(
    register: Register,
    name: str,
    visit: Visit,
    beside: Mapping[bool, Sequence[NDArray[np.float32]]] | None = None,
) -> Sequence[Seen]:
    """A visit's pictures to keep that are unlike every picture kept under the
    name and every one of the visit before them that is, as the likeness model
    sees them, on the register's thread. They end before the first picture,
    kept or not, that is like none before it as `Register.same` sees them: the
    tracker went on with another individual. When a recognition model is
    configured, pictures after the first that look closer to a co-occurring
    neighbour track's sighting than to this individual's own pictures are also
    skipped."""
    if not visit.pictures:
        return []
    pictures, same = visit.same(register.same)
    same_ok = usable_rows(same)
    clear = cut_on_switch(name, pictures, same, same_ok, register.rules.visit.same_min)
    if not clear:
        return []
    visit_mono = is_monochrome(pictures[clear[0]].picture)
    clear = [
        index for index in clear if is_monochrome(pictures[index].picture) == visit_mono
    ]
    recognising = register.model is not None
    if recognising and beside and (neighbours := beside.get(visit_mono)):
        clear = filter_beside(register, name, same, clear, neighbours, visit_mono)
        if not clear:
            return []
    alike = (
        register.alike(
            [masked(pictures[i].picture, pictures[i].outline) for i in clear]
        )
        if recognising
        else same[clear]
    )
    rules = register.rules
    kept = register.kept_of(name, visit_mono)
    unlike: list[Seen] = []
    for index, vector in zip(clear, alike, strict=True):
        if not is_usable_vector(vector):
            continue
        if all(float((known @ vector).max()) < rules.alike_max for known in kept):
            seen = pictures[index]
            # What the model that recognises saw is what its sighting keeps.
            unlike.append(replace(seen, vector=same[index]) if recognising else seen)
            kept.append(vector[None])
    return unlike


def nearest_lost_visit[TVisitTrack: _VisitTrackLike](
    tracks: Mapping[int, TVisitTrack],
    seen: set[int],
    observation: Observation,
    box: BoundingBox,
    rules: VisitConfig,
) -> tuple[int, TVisitTrack, tuple[datetime, Visit]] | None:
    """Nearest recently lost followed track within `rules.lost_distance_max`."""
    height, width = observation_image(observation).shape[:2]
    x, y = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    reach = rules.lost_distance_max * hypot(width, height)
    nearest: tuple[float, int, TVisitTrack, tuple[datetime, Visit]] | None = None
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
        return None
    _, old_id, old, leaving = nearest
    return old_id, old, leaving


def take_over_likeness(
    register: Register, visit: Visit, picture: Image, new_mono: bool
) -> float | None:
    """Best same-modality cosine likeness between `picture` and `visit`."""
    pictures, before = visit.same(register.same)
    if not pictures or is_monochrome(pictures[0].picture) != new_mono:
        return None
    same_mod = np.fromiter(
        (is_monochrome(seen.picture) == new_mono for seen in pictures),
        dtype=bool,
        count=len(pictures),
    )
    probe = register.same([picture])[0]
    usable = same_mod & usable_rows(before)
    if not usable.any() or not is_usable_vector(probe):
        return None
    return float((before[usable] @ probe).max())
