"""Let readers read the names that the tracks on a camera's pictures carry, on a
thread of their own."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from weakref import WeakKeyDictionary

from aidetector.adapters.individuals.readers import (
    Reading,
    Readings,
    TextReader,
    enlarged,
    prepare_outlines,
    shown_with,
    wearer_prepared,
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
        and it shows a saved track: the `original` the camera gave, since what
        they read is small, or else the observation's own."""
        now = observation.date
        due = [
            name
            for name, reader in self._cameras[camera].items()
            if (last := self._read_at.get((camera, name))) is None
            or (now - last).total_seconds() >= reader.rules.interval
        ]
        if not due or all(track.sighting is None for track in seen):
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
        """Read the words in a picture that hang on one of its saved tracks: a
        word on nobody, or on a track not saved yet, is not read at all."""
        tally = self._tally(camera, name, reader, now)
        tally.looks += 1
        prepared = prepare_outlines(list(seen.values()))
        worn = [
            (word, wearer_prepared(word, prepared, reader.rules.reach))
            for word in reader.found(image)
        ]
        grouped = []
        all_words = []
        for track, box in seen.items():
            if track.sighting is None:
                continue
            words = [word for word, by in worn if by is box]
            tally.words += len(words)
            tally.highest = max([tally.highest, *(word.height for word in words)])
            words = [word for word in words if reader.readable(word)]
            if words:
                grouped.append((track, track.sighting.id, box, len(words)))
                all_words.extend(words)
        if not all_words:
            return
        readings = reader.read_many(image, all_words)
        offset = 0
        for track, sighting_id, box, count in grouped:
            read = readings[offset : offset + count]
            offset += count
            self._take(
                track,
                sighting_id,
                name,
                reader,
                now,
                shown_with(image, box, read),
            )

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

    def _take(
        self,
        track: Track,
        sighting: str,
        name: str,
        reader: TextReader,
        now: datetime,
        read: tuple[Pixels, Sequence[Reading]],
    ) -> None:
        """Take in what a reader read on one picture of a track: the name it
        is sure of is the track's name, as a provider's is, and that of the
        track's sighting. What it read before counts no more."""
        every = self._readings.setdefault(track, {})
        readings = every.setdefault(name, Readings())
        before = readings.name
        picture, words = read
        readings.add(words, picture, reader)
        if readings.name is not None and readings.name != before:
            self._tallies[track.camera, name].names += 1
            self._believed(track, Word(Given(name=readings.name, by=name), [sighting]))
        # A new name at once; the pictures every KEEPING seconds.
        if readings.unkept and (
            readings.name != before
            or readings.kept is None
            or (now - readings.kept).total_seconds() >= KEEPING
        ):
            readings.unkept = False
            readings.kept = now
            self._sightings.keep_readings(sighting, every)
