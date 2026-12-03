"""Name the tracks that leave a place where an identity provider says who is.

A place is a part of a camera's picture, such as a milking robot's box, where
something other than the camera knows which individual is: it read a
responder there. The provider names one individual at a time, so the track
that stood in the place and then leaves it is that individual.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from aidetector.domain.models import Area, inside

logger = logging.getLogger(__name__)
# Seconds a track's box centre must have been inside the place, and then
# outside it, before it has left; shorter is a box that flickers at the edge.
STAYED = 2.0
OUTSIDE = 1.0
# The provider's word counts when it is no older than RECENT, and EARLIER than
# the moment the track was last inside: who it names just then is the next one
# coming in.
RECENT = timedelta(minutes=15)
EARLIER = timedelta(seconds=0.5)
# Seconds without its box after which a track is no longer in the place, and
# after which it is forgotten.
UNSEEN = 1.5
FORGOTTEN = 30.0


class Provider(Protocol):
    """Who is at a place, from something that reads it there. Answers from
    what it already knows, and never raises."""

    # What its names are kept as given by.
    name: str

    def named(self, place: str, after: datetime, until: datetime) -> str | None: ...

    def serving(self, place: str, at: datetime) -> bool: ...


@dataclass
class _Stay:
    seen: datetime
    # Seconds inside so far, when it was last inside and since when outside.
    inside: float = 0.0
    last: datetime | None = None
    outside: datetime | None = None
    left: bool = False


class ProviderPlace:
    """One place in one camera's picture, and the tracks in and around it."""

    def __init__(self, name: str, area: Area, provider: Provider):
        self.name = name
        self.area = area
        self.provider = provider
        self._stays: dict[int, _Stay] = {}
        # What the provider said until here has named a track.
        self._named_until = datetime.min

    def _watch(self, now: datetime, centres: Mapping[int, tuple[float, float]]) -> None:
        for track_id, stay in list(self._stays.items()):
            if (now - stay.seen).total_seconds() >= FORGOTTEN:
                del self._stays[track_id]
        for track_id, centre in centres.items():
            stay = self._stays.setdefault(track_id, _Stay(now))
            # A track that was away for a while was not inside all that time.
            step = min(1.0, (now - stay.seen).total_seconds())
            stay.seen = now
            if inside(self.area, *centre):
                stay.inside += step
                stay.last, stay.outside = now, None
            elif stay.outside is None:
                stay.outside = now

    def _name(self, now: datetime, track_id: int, stay: _Stay) -> str | None:
        """Who the provider says the track that left is, unless it only stood
        in front of the place."""
        last = stay.last or now
        if any(
            other.outside is None
            and other.inside > stay.inside
            and (now - other.seen).total_seconds() < UNSEEN
            for other in self._stays.values()
        ):
            reason = "another has been inside for longer"
        elif self.provider.serving(self.name, last):
            reason = "the place was still busy with its visitor"
        else:
            name = self.provider.named(
                self.name, max(self._named_until, last - RECENT), last - EARLIER
            )
            self._named_until = last - EARLIER
            if name is not None:
                logger.info("Track %d left %s: %s", track_id, self.name, name)
                return name
            reason = "nobody was named there"
        logger.info("Track %d left %s unnamed: %s", track_id, self.name, reason)
        return None

    def departures(
        self, now: datetime, centres: Mapping[int, tuple[float, float]]
    ) -> dict[int, str]:
        """The tracks that have just left the place, with the name the provider
        gave there. `centres` are the box centres of the tracks in the picture
        taken at `now`, as fractions of its width and height."""
        self._watch(now, centres)
        named = {}
        for track_id in centres:
            stay = self._stays[track_id]
            if (
                stay.left
                or stay.inside < STAYED
                or stay.outside is None
                or (now - stay.outside).total_seconds() < OUTSIDE
            ):
                continue
            stay.left = True
            name = self._name(now, track_id, stay)
            if name is not None:
                named[track_id] = name
        return named
