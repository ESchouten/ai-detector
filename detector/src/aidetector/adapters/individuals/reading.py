"""Let readers read the names that the tracks on a camera's pictures carry, on a
thread of their own."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from math import dist
from weakref import WeakKeyDictionary

from aidetector.adapters.individuals.readers import (
    Reading,
    Readings,
    TextReader,
    enlarged,
    shown_with,
    wearers,
)
from aidetector.adapters.individuals.sightings import Sightings
from aidetector.adapters.individuals.work import Worker
from aidetector.adapters.media.images import observation_image
from aidetector.contract.individuals import Given
from aidetector.domain.models import BoundingBox, Observation, Pixels
from aidetector.individuals.names import Word
from aidetector.individuals.tracks import Track

logger = logging.getLogger(__name__)
# What the readers read on a track is written at most every so many seconds.
KEEPING = 30.0
# A word that has moved less than so many heights of itself since it was read is
# not read again: what a camera writes in its picture is there every time.
STILL = 0.2
# How reading goes on a camera is in the log at most every so many seconds.
TELLING = 300.0


@dataclass
class _Tally:
    """How reading went on a camera since the log last told: the looks at a
    followed track, the words on one, how high the highest stood, and the names."""

    since: datetime
    looks: int = 0
    words: int = 0
    highest: float = 0.0
    names: int = 0


class Readers:
    """`cameras` gives the readers of each camera by their names. Whom a reader
    is sure of is `believed`."""

    def __init__(
        self,
        cameras: Mapping[str, Mapping[str, TextReader]],
        sightings: Sightings,
        believed: Callable[[Track, Word], None],
    ):
        self.worker = Worker("individuals-read", "Reading a name")
        self._cameras = cameras
        self._sightings = sightings
        self._believed = believed
        # When each reader last read a camera's picture.
        self._read_at: dict[tuple[str, str], datetime] = {}
        self._tallies: dict[tuple[str, str], _Tally] = {}
        # What each read on a camera's picture before.
        self._before: dict[tuple[str, str], list[Reading]] = {}
        # What each read on a track, for as long as that is known.
        self._readings: WeakKeyDictionary[Track, dict[str, Readings]] = (
            WeakKeyDictionary()
        )

    def see(
        self,
        camera: str,
        observation: Observation,
        seen: Mapping[Track, BoundingBox],
        original: Pixels | None,
    ) -> None:
        """Let each reader whose time it is read the picture when there is time
        and it shows a track: the `original` the camera gave, since what they
        read is small, or else the observation's own."""
        now = observation.date
        due = [
            name
            for name, reader in self._cameras[camera].items()
            if (last := self._read_at.get((camera, name))) is None
            or (now - last).total_seconds() >= reader.rules.interval
        ]
        if not due or not seen:
            return
        image = observation_image(observation)
        if original is not None:
            larger = original.shape[1] / image.shape[1]
            seen = {track: enlarged(box, larger) for track, box in seen.items()}
            image = original
        for name in due:
            if not self.worker.free:
                return
            self._read_at[camera, name] = now
            self.worker.submit(
                partial(
                    self._read,
                    camera,
                    name,
                    self._cameras[camera][name],
                    image,
                    now,
                    seen,
                )
            )

    def _read(
        self,
        camera: str,
        name: str,
        reader: TextReader,
        image: Pixels,
        now: datetime,
        seen: Mapping[Track, BoundingBox],
    ) -> None:
        """Read the words in a picture that hang on one of its tracks: a word on
        nobody is not read at all."""
        tally = self._tally(camera, name, reader, now)
        tally.looks += 1
        everyone = list(seen.values())
        before = self._before.get((camera, name), [])
        reads = []
        for word in reader.found(image):
            wearing = wearers(word, everyone, reader.rules)
            if not wearing:
                continue
            tally.words += 1
            tally.highest = max(tally.highest, word.height)
            if reader.readable(word):
                still = (
                    reading
                    for reading in before
                    if dist(reading.middle, word.middle) < STILL * word.height
                )
                reads.append((next(still, None) or reader.read(image, word), wearing))
        self._before[camera, name] = [reading for reading, _ in reads]
        for track, box in seen.items():
            read = [reading for reading, wearing in reads if box in wearing]
            if read:
                picture, words = shown_with(image, box, read)
                every = self._readings.setdefault(track, {})
                every.setdefault(name, Readings()).add(words, picture, reader)
            self._say(track, name, now)

    def _tally(
        self, camera: str, name: str, reader: TextReader, now: datetime
    ) -> _Tally:
        """What is counted of a reader's looks at a camera, after telling the log
        of those before every so often."""
        tally = self._tallies.get((camera, name))
        if tally is not None and (now - tally.since).total_seconds() < TELLING:
            return tally
        if tally is not None:
            logger.info(
                "Reader %s on camera %s: %d look(s) at who is there; %d word(s) on "
                "them, the highest %.0f px (%d needed); %d name(s) read",
                name,
                camera,
                tally.looks,
                tally.words,
                tally.highest,
                reader.rules.height_min,
                tally.names,
            )
        tally = self._tallies[camera, name] = _Tally(now)
        return tally

    def _say(self, track: Track, name: str, now: datetime) -> None:
        """Once a track is saved, the name a reader is sure of is the track's
        name, as a provider's is, and that of its sighting. What it read before
        counts no more."""
        every = self._readings.get(track, {})
        readings = every.get(name)
        if readings is None or track.sighting is None:
            return
        sighting = track.sighting.id
        renamed = readings.name != readings.said
        if readings.name is not None and renamed:
            readings.said = readings.name
            self._tallies[track.camera, name].names += 1
            self._believed(track, Word(Given(name=readings.name, by=name), [sighting]))
        # A new name at once; the pictures every KEEPING seconds.
        if readings.unkept and (
            renamed
            or readings.kept is None
            or (now - readings.kept).total_seconds() >= KEEPING
        ):
            readings.unkept = False
            readings.kept = now
            self._sightings.keep_readings(sighting, every)
