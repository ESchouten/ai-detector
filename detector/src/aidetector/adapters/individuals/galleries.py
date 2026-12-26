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
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from functools import partial
from operator import is_
from threading import Lock
from time import monotonic, sleep

from aidetector.adapters.individuals.folder import Folder
from aidetector.adapters.individuals.records import Basis, ThresholdsFile
from aidetector.adapters.individuals.work import Worker
from aidetector.individuals.calibration import calibrate
from aidetector.individuals.names import Names
from aidetector.individuals.outliers import find_outliers, find_suspects
from aidetector.individuals.scoring import (
    NOTHING,
    Compared,
    Gallery,
    Known,
    NamedSighting,
)

logger = logging.getLogger(__name__)
# Above this many named sightings a gallery is large.
LARGE = 50
# By what share a large gallery's named sightings must have grown or shrunk
# before its threshold is set again, unless a person changed a name: a few
# more hardly move it.
GROWN = 0.1
# Seconds nobody must have changed a name before a large gallery's threshold is
# set again: whoever changes one often changes more, and each asks for another.
QUIET = 30.0
# Making galleries takes at most one part in so many of a processor's time.
RESTING = 10
# Seconds an event waits for galleries that hold the latest names.
PATIENCE = 10.0


@dataclass
class _Light:
    """How far the gallery in one light is."""

    # Its name in `Known`.
    name: str
    threshold: float | None
    # What the threshold was set from; nothing in a small gallery, which sets
    # it each time.
    basis: Basis
    # What it was last made of.
    sightings: Sequence[NamedSighting] = ()
    # A large one that is not reviewed yet, with its sightings and the names
    # they had.
    waiting: tuple[Names, Sequence[NamedSighting], Gallery] | None = None


class Galleries:
    """`named` gives the named sightings to compare in colour, or with True
    those to compare in grey, the same objects again while nothing about them
    changed. The thresholds an earlier run set with this `model` and precision
    are in the `folder`; another `version` of the application sets them again."""

    def __init__(
        self,
        named: Callable[[Names, bool], Sequence[NamedSighting]],
        folder: Folder,
        model: str,
        precision: float,
        version: str,
    ):
        self._named = named
        self._folder = folder
        self._model = model
        self._precision = precision
        self._version = version
        kept = folder.noted(ThresholdsFile, "thresholds.json")
        if (kept.model, kept.precision) != (model, precision):
            kept = ThresholdsFile()
        self._colour = _Light("colour", kept.colour, kept.colour_from)
        self._infrared = _Light("infrared", kept.infrared, kept.infrared_from)
        self._making = Worker("individuals-gallery", "Comparing named sightings")
        self._setting = Worker("individuals-threshold", "Setting a threshold")
        self._lock = Lock()
        self._known = NOTHING
        # The names the galleries are asked for, those they were last made
        # of, and the work that has not begun.
        self._asked = self._made = Names()
        self._waiting: Future[None] | None = None
        # When a person last changed a name.
        self._said_at = 0.0
        self._rested = 0.0
        self._closing = False
        self.infrared_wanted = False

    def known(self, names: Names, patient: bool) -> Known:
        """What there is to compare with: for the patient, once it holds
        these names, and else as it is now, while newer names are taken in."""
        with self._lock:
            missing = self.infrared_wanted and self._known.infrared is None
            if self._made is not names or missing:
                if names.said != self._asked.said:
                    self._said_at = monotonic()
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
            self._set(light, clean, Basis(), lambda: False)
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
        basis: Basis,
        stopped: Callable[[], bool],
    ) -> None:
        calibration = calibrate(sightings, self._precision, stopped)
        if not stopped():
            light.threshold, light.basis = calibration.threshold, basis
            logger.info("The naming threshold in %s is %s", light.name, calibration)

    def _review(self, light: _Light) -> None:
        """Set the threshold of the last large gallery that was made when that
        is due, and find its suspects. It is given up once there is a newer one
        in which a person changed a name, which asks for another."""
        with self._lock:
            waiting, light.waiting = light.waiting, None
        if waiting is None or self._closing:
            return
        names, sightings, gallery = waiting
        last = light.basis
        basis = Basis(version=self._version, said=names.said, count=len(sightings))
        grown = abs(basis.count - last.count) >= GROWN * last.count
        due = (basis.version, basis.said) != (last.version, last.said) or grown

        def outdated() -> bool:
            newer = light.waiting
            return self._closing or (newer is not None and newer[0].said != names.said)

        if due:
            while (
                light.threshold is not None
                and monotonic() < self._said_at + QUIET
                and not outdated()
            ):
                sleep(0.1)
            if not outdated():
                self._set(light, sightings, basis, outdated)
            if outdated():
                return
        suspects = find_suspects(sightings, gallery, light.threshold)
        with self._lock:
            compared = replace(
                getattr(self._known, light.name),
                threshold=light.threshold,
                suspects=suspects,
            )
            self._known = replace(self._known, **{light.name: compared})
        if due:
            self._folder.write(
                "thresholds.json",
                ThresholdsFile(
                    model=self._model,
                    precision=self._precision,
                    colour=self._colour.threshold,
                    infrared=self._infrared.threshold,
                    colour_from=self._colour.basis,
                    infrared_from=self._infrared.basis,
                ),
            )

    def flush(self) -> None:
        """Wait for the galleries and thresholds in the making."""
        self._making.flush()
        self._setting.flush()

    def close(self) -> None:
        self._closing = True
        self._making.close()
        self._setting.close()
