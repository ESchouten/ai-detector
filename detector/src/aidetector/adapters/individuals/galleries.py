"""Keep what tracks are compared with up to date with the named sightings.

There is a gallery of the sightings taken in colour, and one of all of them in
grey, for tracks seen in infrared light, which is made once there is such a
track. Both are made on a thread of their own while the last ones serve, so
nobody who looks a name up waits for them unless they want to. Setting a large
gallery's threshold takes minutes, so another thread does that, and the last
threshold stands meanwhile, also from one run to the next.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from functools import partial
from operator import is_
from threading import Lock
from time import monotonic

from aidetector.adapters.individuals.calibration import calibrate
from aidetector.adapters.individuals.outliers import find_outliers, find_suspects
from aidetector.adapters.individuals.records import Names
from aidetector.adapters.individuals.scoring import Gallery, NamedSighting
from aidetector.adapters.individuals.work import Worker

logger = logging.getLogger(__name__)
# Above this many named sightings a gallery is large.
LARGE = 50
# By what share a large gallery's named sightings must have grown or shrunk
# before its threshold is set again, unless a person changed a name: a few
# more hardly move it.
GROWN = 0.1
# Making galleries takes at most one part in so many of a processor's time.
RESTING = 10
# Seconds an event waits for galleries that hold the latest names.
PATIENCE = 10.0


@dataclass(frozen=True)
class Compared:
    """The named individuals in one light, and from which score on a track is
    recognised as one of them."""

    gallery: Gallery = field(default_factory=lambda: Gallery.of(()))
    threshold: float | None = None
    # The provided sightings that contradict their name, each with whom it
    # looks like: the first are left out of the gallery, the others only look
    # like someone else.
    outliers: Mapping[str, str] = field(default_factory=dict)
    suspects: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Known:
    """What there is to compare with. Infrared is None until it is wanted."""

    colour: Compared = field(default_factory=Compared)
    infrared: Compared | None = None

    @property
    def outliers(self) -> dict[str, str]:
        infrared = {} if self.infrared is None else self.infrared.outliers
        return {**self.colour.outliers, **infrared}

    @property
    def suspects(self) -> dict[str, str]:
        infrared = {} if self.infrared is None else self.infrared.suspects
        return {**self.colour.suspects, **infrared}


NOTHING = Known()


@dataclass
class _Light:
    """How far the gallery in one light is."""

    # Its name in `Known`.
    name: str
    threshold: float | None
    # What it was last made of.
    sightings: Sequence[NamedSighting] = ()
    # A large one that is not reviewed yet, with its sightings and the names
    # they had; and what people had said and how many sightings there were
    # when the threshold was last set.
    waiting: tuple[Names, Sequence[NamedSighting], Gallery] | None = None
    said: object = None
    count: int = 0


class Galleries:
    """`named` gives the named sightings to compare in colour, or with True
    those to compare in grey, the same objects again while nothing about them
    changed. `thresholds` are those an earlier run set, which `keep` keeps."""

    def __init__(
        self,
        named: Callable[[Names, bool], Sequence[NamedSighting]],
        precision: float,
        thresholds: tuple[float | None, float | None],
        keep: Callable[[float | None, float | None], None],
    ):
        self._named = named
        self._precision = precision
        self._keep = keep
        self._colour = _Light("colour", thresholds[0])
        self._infrared = _Light("infrared", thresholds[1])
        self._making = Worker("individuals-gallery", "Comparing named sightings")
        self._setting = Worker("individuals-threshold", "Setting a threshold")
        self._lock = Lock()
        self._known = NOTHING
        # The names the galleries are asked for, those they were last made
        # of, and the work that has not begun.
        self._asked = self._made = Names()
        self._waiting: Future[None] | None = None
        self._rested = 0.0
        self._closing = False
        self.infrared_wanted = False

    def known(self, names: Names, patient: bool) -> Known:
        """What there is to compare with: for the patient, once it holds
        these names, and else as it is now, while newer names are taken in."""
        with self._lock:
            missing = self.infrared_wanted and self._known.infrared is None
            if self._made is not names or missing:
                self._asked = names
                if self._waiting is None and (patient or monotonic() >= self._rested):
                    self._waiting = self._making.submit(self._make)
            waiting = self._waiting
        if patient:
            if waiting is None:
                # They may still be in the making.
                waiting = self._making.submit(lambda: None)
            try:
                waiting.result(PATIENCE)
            except TimeoutError:
                logger.warning("Going by the names of before; the new ones take long")
        return self._known

    def _make(self) -> None:
        started = monotonic()
        with self._lock:
            names, self._waiting = self._asked, None
            self._made = names
            infrared_wanted = self.infrared_wanted
        self._compare(self._colour, self._named(names, False), names)
        if infrared_wanted:
            left_out = self._known.colour.outliers
            grey = [s for s in self._named(names, True) if s.id not in left_out]
            self._compare(self._infrared, grey, names)
        ended = monotonic()
        self._rested = ended + (RESTING - 1) * (ended - started)

    def _compare(
        self, light: _Light, sightings: Sequence[NamedSighting], names: Names
    ) -> None:
        last = getattr(self._known, light.name)
        if (
            last is not None
            and len(sightings) == len(light.sightings)
            and all(map(is_, sightings, light.sightings))
        ):
            return
        last = last or Compared()
        light.sightings = sightings
        outliers = find_outliers(sightings)
        if outliers.keys() - last.outliers.keys():
            logger.info(
                "Leaving out named sightings that contradict their name: %s",
                ", ".join(
                    f"{one[:8]} looks like {who}" for one, who in outliers.items()
                ),
            )
        clean = [sighting for sighting in sightings if sighting.id not in outliers]
        gallery = Gallery.of(clean)
        large = len(clean) > LARGE
        suspects = last.suspects
        if not large:
            self._set(light, clean, lambda: False)
            suspects = find_suspects(clean, gallery, light.threshold)
        logger.info(
            "Comparing in %s with %d individual(s), in %d picture(s) of %d sighting(s)",
            light.name,
            len(gallery.names),
            len(gallery.vectors),
            len(clean),
        )
        with self._lock:
            compared = Compared(gallery, light.threshold, outliers, suspects)
            self._known = replace(self._known, **{light.name: compared})
            if large:
                light.waiting = names, clean, gallery
        if large:
            self._setting.submit(partial(self._review, light))

    def _set(
        self,
        light: _Light,
        sightings: Sequence[NamedSighting],
        stopped: Callable[[], bool],
    ) -> None:
        calibration = calibrate(sightings, self._precision, stopped)
        if not stopped():
            light.threshold = calibration.threshold
            logger.info("The naming threshold in %s is %s", light.name, calibration)

    def _review(self, light: _Light) -> None:
        """Set the threshold of the last large gallery that was made when that
        is due, and find its suspects. It is given up when a person changes a
        name meanwhile, which asks for another."""
        with self._lock:
            waiting, light.waiting = light.waiting, None
        if waiting is None or self._closing:
            return
        names, sightings, gallery = waiting
        count = len(sightings)
        if names.said != light.said or abs(count - light.count) >= GROWN * light.count:
            light.said, light.count = names.said, count
            self._set(
                light,
                sightings,
                lambda: self._closing or self._asked.said != names.said,
            )
            self._keep(self._colour.threshold, self._infrared.threshold)
        suspects = find_suspects(sightings, gallery, light.threshold)
        with self._lock:
            compared = replace(
                getattr(self._known, light.name),
                threshold=light.threshold,
                suspects=suspects,
            )
            self._known = replace(self._known, **{light.name: compared})

    def flush(self) -> None:
        """Wait for the galleries and thresholds in the making."""
        self._making.flush()
        self._setting.flush()

    def close(self) -> None:
        self._closing = True
        self._making.close()
        self._setting.close()
