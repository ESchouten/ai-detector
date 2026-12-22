"""Keep the pictures that teach most of an individual that came by a name.

It is followed for a time from then on, and a picture is kept when it differs
from every picture kept under the name: another side, another light or another
place. A name whose looks are all kept keeps no more, so nothing else limits
how many are.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime

from aidetector.adapters.individuals.crops import Seen, masked
from aidetector.adapters.individuals.records import Given
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.individuals.scoring import Vectors, usable

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class Word:
    """What someone said an individual is called."""

    given: Given
    # The sightings kept under it, and whether it no longer holds.
    kept: list[str] = field(default_factory=list)
    withdrawn: bool = False

    @property
    def name(self) -> str:
        return self.given.name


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

    def take(self, seen: Seen, same: Vectors, register: Register) -> None:
        """One that is like none before it as the model sees them that says
        whether two show one individual shows another, which the tracker went
        on with: no more are kept then."""
        if self.lost:
            return
        rules = register.rules
        if self._known is None:
            self._infrared = seen.infrared
            self._known = register.kept_of(self.word.name, seen.infrared)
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
        if register.model is not None:
            look = usable(register.alike([masked(seen.picture, seen.outline)]))
        if len(look) and nearest(self._known, look) < rules.alike_max:
            self._known.append(look)
            self.kept.append(replace(seen, vector=same[0]))

    def __str__(self) -> str:
        missed = ", ".join(f"{count} {why}" for why, count in self.missed.most_common())
        return (
            f"{len(self.kept)} of {len(self._same)} picture(s) of {self.word.name} "
            f"differ from those kept; times without one: {missed or 'none'}"
        )


def nearest(pictures: list[Vectors], one: Vectors) -> float:
    """How like the most alike of the pictures it is."""
    return max((float((known @ one[0]).max()) for known in pictures), default=-1.0)
