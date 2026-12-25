"""Which pictures of a track are taken.

At first its best ones, which are saved as the sighting that a person can name.
Once it has a name it is followed for a time, and a picture is kept when it
differs from every picture kept under that name: another side, another light or
another place. A name whose looks are all kept keeps no more, so nothing else
limits how many are.
"""

from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np

from aidetector.adapters.individuals.crops import (
    Seen,
    area,
    cut,
    edges,
    masked,
    small,
    under,
)
from aidetector.adapters.individuals.register import Register
from aidetector.configuration.individuals import PicturesConfig, VisitConfig
from aidetector.domain.models import BoundingBox, Observation, Pixels
from aidetector.individuals.names import Word
from aidetector.individuals.scoring import QUERY_PICTURES, Vectors, nearest, usable

logger = logging.getLogger(__name__)


class Best:
    """A track's best pictures so far, cut out as they come, so no frame is kept.

    Whole pictures, away from the frame's edge and with little of another in
    front, come first, largest first and spread over time so they show
    different moments; others only make up the number.
    """

    def __init__(self) -> None:
        self._whole: list[Seen] = []
        self._other: list[Seen] = []

    def _fits(self, kept: list[Seen], room: int, box_area: int) -> bool:
        return len(kept) < room or box_area > kept[-1].area

    def _bucket(
        self,
        observation: Observation,
        box: BoundingBox,
        rules: VisitConfig,
        box_area: int,
    ) -> tuple[list[Seen], int] | None:
        whole_room = 2 * QUERY_PICTURES
        want_other = len(self._whole) < QUERY_PICTURES
        fits_whole = self._fits(self._whole, whole_room, box_area)
        fits_other = want_other and self._fits(self._other, QUERY_PICTURES, box_area)
        if not fits_whole and not fits_other:
            return None
        if edges(observation, box):
            return (self._other, QUERY_PICTURES) if fits_other else None
        if under(box, observation.boxes, limit=rules.covered_max) <= rules.covered_max:
            return (self._whole, whole_room) if fits_whole else None
        return (self._other, QUERY_PICTURES) if fits_other else None

    def add(
        self, observation: Observation, box: BoundingBox, rules: VisitConfig
    ) -> None:
        if small(box):
            return
        target = self._bucket(observation, box, rules, area(box))
        if target is None:
            return
        kept, room = target
        kept.append(cut(observation, box))
        kept.sort(key=lambda seen: seen.area, reverse=True)
        del kept[room:]
        if len(self._whole) >= QUERY_PICTURES and self._other:
            self._other.clear()

    @property
    def whole(self) -> bool:
        return bool(self._whole)

    def chosen(self) -> list[Seen]:
        whole = sorted(self._whole, key=lambda seen: seen.moment)
        most = min(QUERY_PICTURES, len(whole))
        picks = np.linspace(0, len(whole) - 1, most).round().astype(int)
        chosen = [whole[index] for index in picks]
        return chosen + self._other[: QUERY_PICTURES - len(chosen)]


class Visit:
    """The pictures of one track that are kept under a name, taken in on the
    register's thread as they come."""

    def __init__(self, word: Word, since: datetime):
        self.word = word
        self.since = since
        # Whether it has ended, and whether its track went on with another
        # individual, so that no more is kept.
        self.ended = self.lost = False
        self.kept: list[Seen] = []
        # The sighting they were saved as when it ended.
        self.saved: list[str] = []
        # Its pictures so far, as the model sees them that says whether they
        # show one individual, and every picture kept under the name, as the
        # likeness model does.
        self._same: list[Vectors] = []
        self._known: list[Vectors] | None = None
        self._infrared = False
        # How often no picture was taken, by what was in the way, for the log:
        # it says which rule keeps an individual's pictures away.
        self.missed: Counter[str] = Counter()

    def take(
        self,
        seen: Seen,
        same: Vectors,
        register: Register,
        rules: PicturesConfig,
        shown_masked: Pixels | None = None,
    ) -> None:
        """One that is like none before it as the model sees them that says
        whether two show one individual shows another, which the tracker went
        on with: no more are kept then."""
        if self.lost:
            return
        if self._known is None:
            self._infrared = seen.infrared
            self._known = register.likenesses(self.word.name, seen.infrared)
        elif seen.infrared != self._infrared:
            return
        if self._same and nearest(self._same, same) < rules.visit.same_min:
            logger.info(
                "The track of %s went on with another individual", self.word.name
            )
            self.lost = True
            return
        self._same.append(same)
        look = same
        if register.sightings.model is not None:
            shown = [
                masked(seen.picture, seen.outline, infrared=seen.infrared)
                if shown_masked is None
                else shown_masked
            ]
            look = usable(register.sightings.alike(shown))
        if len(look) and nearest(self._known, look) < rules.alike_max:
            self._known.append(look)
            self.kept.append(replace(seen, vector=same[0]))

    def __str__(self) -> str:
        missed = ", ".join(f"{count} {why}" for why, count in self.missed.most_common())
        return (
            f"{len(self.kept)} of {len(self._same)} picture(s) of {self.word.name} "
            f"differ from those kept; times without one: {missed or 'none'}"
        )


@dataclass
class Collected:
    """What is taken of one track's pictures."""

    # When it was last looked at.
    looked: datetime
    # The best of its first pictures, until they are saved as its sighting.
    best: Best = field(default_factory=Best)
    saving: Future[None] | None = None
    visit: Visit | None = None
