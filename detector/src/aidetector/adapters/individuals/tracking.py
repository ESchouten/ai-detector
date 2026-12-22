"""Follow the individuals that a detector's cameras see, and say who each is.

Every track of the configured classes is watched as detection goes. Once it has
been seen for a few seconds, or has gone, its best pictures are saved as a
sighting, which a person can name. From then on it is looked at now and then,
since it goes on showing its individual from other sides, and all its pictures
together say who it is.

A track comes by a name in one way (`_say`), whoever says it: an identity
provider for one that leaves its place, a reader of the name it carries, or a
person who names its sighting. It is followed from then on, and the pictures
that differ from those kept under the name are saved as a sighting with that
name (`visits.py`). Tracks that show the same individual are joined
(`tracks.py`), and what is known of one then holds for all: one goes on where
another was lost, or is at the same places as one on another camera and looks
like it (`floors.py`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import Future, wait
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import partial
from math import hypot
from threading import Lock
from time import perf_counter
from uuid import uuid4

import numpy as np

from aidetector.adapters.individuals.crops import (
    Image,
    Seen,
    cut,
    edges,
    hidden,
    masked,
)
from aidetector.adapters.individuals.floors import Floors, Found
from aidetector.adapters.individuals.galleries import Known
from aidetector.adapters.individuals.maps import Maps
from aidetector.adapters.individuals.naming import Asked, decide
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import (
    Reading,
    Readings,
    TextReader,
    enlarged,
    shown_with,
    wearer,
)
from aidetector.adapters.individuals.records import (
    CameraSeen,
    Finding,
    Given,
    Names,
    SightingRecord,
)
from aidetector.adapters.individuals.register import PERSON, Register
from aidetector.adapters.individuals.scoring import Vectors, usable
from aidetector.adapters.individuals.tracks import (
    PLACED,
    Evidence,
    Sighting,
    Someone,
    Track,
    goes_on_with,
    join,
    part,
)
from aidetector.adapters.individuals.visits import Visit, Word, nearest
from aidetector.adapters.media.images import observation_image
from aidetector.application.ports import camera_id
from aidetector.domain.models import (
    NEARBY,
    BoundingBox,
    DetectionEvent,
    Individual,
    Observation,
    Place,
    place_at,
)

logger = logging.getLogger(__name__)
# Seconds of source time: a track is saved as a sighting once it has been seen
# this long with a whole picture, this long with only partial ones, or once it
# has been gone this long; it is forgotten after the last.
SETTLED = 4.0
PARTIAL = 15.0
GONE = 10.0
FORGOTTEN = 600.0
# Seconds of source time between two looks at a saved track: this long at
# first, and then a 32nd of how long it is followed, so that the looks stay
# spread over a long track and do not become ever more.
LOOKING = 2.0
LOOKS = 32
# A tracker's number may be on a neighbour once it is where that was lost: at
# least so much of either place is inside the other. After so many looks it is
# whom it looks like most.
SPOT = 0.5
DOUBTS = 3
# What the readers read on a track is written at most every so many seconds.
KEEPING = 30.0
# Seconds of source time between two times it is written who is on a camera,
# with someone on it and without.
SHOWING = 5.0
SHOWING_NOBODY = 30.0
# A track is in an event of a detector that follows nobody itself when at least
# INSIDE of its box is inside the event's boxes on half or more of the event's
# pictures with boxes that it was there for, going by where it was about then
# (`place_at`), and on OFTEN of them at least, or on half of them all in a
# shorter event. So a track that was only there for a part of a long event
# counts too: the tracker may follow the same individual under a new number
# halfway.
INSIDE = 0.5
OFTEN = 3


@dataclass(eq=False)
class _Camera:
    """What a detector follows on one camera."""

    source: str
    places: Sequence[ProviderPlace[Track]]
    readers: Mapping[str, TextReader]
    # Those seen lately, oldest first, and the last of each number.
    tracks: list[Track] = field(default_factory=list)
    numbered: dict[int, Track] = field(default_factory=dict)
    # When each reader last read its picture.
    read: dict[str, datetime] = field(default_factory=dict)
    # Per place, what was last kept of how its naming goes and of its exit.
    tallies: dict[str, tuple[int, int]] = field(default_factory=dict)
    findings: dict[str, Finding | None] = field(default_factory=dict)
    # Goes up whenever its tracks may turn out to be others, and who they were
    # as last decided, from which names and at which count.
    changes: int = 0
    decided: tuple[Known, int, dict[Track, Individual]] | None = None
    shown: datetime = datetime.min
    # Its picture's width and height as fractions of the diagonal.
    size: tuple[float, float] = (0.0, 0.0)


class TrackIdentifier:
    """One detector's view of the register: a tracker's numbers mean nothing
    elsewhere. `places` are the places marked on each source, `reading` the
    readers that read its pictures, all of them unless given, `floors` what its
    cameras both see and `maps` how that is drawn. Its tracks belong to the
    lock; whatever takes time runs on the register's threads without it."""

    def __init__(
        self,
        register: Register,
        places: Mapping[str, Sequence[ProviderPlace[Track]]] | None = None,
        reading: Mapping[str, Collection[str]] | None = None,
        floors: Floors | None = None,
        maps: Maps | None = None,
    ):
        self.register = register
        self._places = places or {}
        self._reading = reading
        self._floors = floors
        self._maps = maps
        self._finding: Future[None] | None = None
        self._cameras: dict[str, _Camera] = {}
        self._names = Names()
        self._lock = Lock()
        for source, marked in self._places.items():
            logger.info(
                "Naming the individuals that leave %s on camera %s",
                ", ".join(place.name for place in marked),
                camera_id(source),
            )

    # Watching

    def observe(
        self, source: str, observation: Observation, original: Image | None = None
    ) -> None:
        """Watch an observation's tracks; cheap enough to call for every one.
        `original` is its picture as the camera gave it, when the source kept
        that: the readers read it, since what they read is small."""
        now = observation.date
        with self._lock:
            camera = self._camera(source)
            seen = {
                self._track(camera, observation, box.track_id, box.label, box): box
                for box in observation.boxes
                if box.track_id is not None
                and box.label is not None
                and box.label in self.register.labels
            }
            for track in seen:
                self._see_beside(track, seen.keys() - track.beside - {track})
            self._leave(camera, now)
            self._come_out(camera, observation, seen)
            self._walk(camera, observation, seen)
            for track, box in seen.items():
                self._take(track, observation, box)
            self._read_soon(camera, observation, seen, original)
            showing = SHOWING if seen else SHOWING_NOBODY
            if (now - camera.shown).total_seconds() >= showing:
                camera.shown = now
                self.register.worker.submit(partial(self._show, camera, now))

    def _see_beside(self, track: Track, others: Collection[Track]) -> None:
        """Take in that a track was seen in one picture with others: they are
        different individuals, also when it was taken for one of them that had
        gone and is back."""
        for other in others:
            track.beside.add(other)
            self._changed(track.someone)
            if other.someone is track.someone:
                self._part(max(track, other, key=lambda one: one.first))

    def _part(self, track: Track) -> Someone:
        """Take a track to show another individual than those it was joined
        with. What was kept of it under their name shows that other one, and
        what people said of its sighting was of that one alone."""
        self._changed(track.someone)
        alone, visit = part(track), track.visit
        if visit is not None and visit.word is not alone.word:
            visit.ended = True
            self.register.worker.submit(partial(self.register.withdraw, visit.saved))
        self._names = Names()
        return alone

    def _changed(self, someone: Someone) -> None:
        """Have the individual decided on again, wherever it is seen."""
        for source in {track.camera for track in someone.tracks}:
            self._cameras[source].changes += 1

    def _camera(self, source: str) -> _Camera:
        camera = self._cameras.get(source)
        if camera is None:
            readers = {
                name: reader
                for name, reader in self.register.readers.items()
                if self._reading is None or name in self._reading.get(source, ())
            }
            camera = _Camera(source, self._places.get(source, ()), readers)
            self._cameras[source] = camera
        return camera

    def _track(
        self,
        camera: _Camera,
        observation: Observation,
        number: int,
        label: str,
        box: BoundingBox,
    ) -> Track:
        """The track a box belongs to: a new one for a new number, and for one
        that comes back after it had gone."""
        now = observation.date
        [place] = _places(observation, [box])
        height, width = observation_image(observation).shape[:2]
        diagonal = hypot(width, height)
        camera.size = width / diagonal, height / diagonal
        middle = (
            None
            if edges(observation, box)
            else ((box.x1 + box.x2) / 2 / diagonal, (box.y1 + box.y2) / 2 / diagonal)
        )
        track = camera.numbered.get(number)
        if track is None or (now - track.last).total_seconds() >= GONE:
            track = camera.numbered[number] = Track(camera.source, number, label, now)
            camera.tracks.append(track)
            # Who comes out of a place says the place.
            if not any(place_.over(place) for place_ in camera.places):
                track.born = middle
        track.last = now
        track.where = middle
        if not track.places or (now - track.places[-1][0]).total_seconds() >= PLACED:
            track.places.append((now, place))
        return track

    def _leave(self, camera: _Camera, now: datetime) -> None:
        """Save what is left of the tracks that have gone, and forget those
        long gone."""
        for track in list(camera.tracks):
            away = (now - track.last).total_seconds()
            if away >= self.register.rules.visit.end_away:
                self._end_visit(track)
            if away >= GONE:
                self._keep(track)
                if track.saving is None:
                    # Nobody will ever know who that was.
                    track.born = track.where = None
            if away >= FORGOTTEN:
                self._forget(camera, track)

    def _forget(self, camera: _Camera, track: Track) -> None:
        camera.tracks.remove(track)
        if camera.numbered.get(track.number) is track:
            del camera.numbered[track.number]
        for other in track.beside:
            other.beside.discard(track)
        track.someone.tracks.remove(track)
        camera.changes += 1

    def _take(self, track: Track, observation: Observation, box: BoundingBox) -> None:
        """Take from a picture what more it says of a track: the best pictures
        for its sighting until that is saved, and then, or once it has a name,
        another side of it now and then."""
        now = observation.date
        rules = self.register.rules.visit
        if track.saving is None:
            track.pictures.add(observation, box, rules)
            since = (now - track.first).total_seconds()
            # One coming in from the edge waits for a whole picture.
            if since >= SETTLED and (track.pictures.whole or since >= PARTIAL):
                self._keep(track)
        visit = self._visit(track, now)
        if visit is not None:
            every = rules.interval
        elif track.saving is None or self.register.model is None:
            return
        else:
            every = max(LOOKING, (now - track.first).total_seconds() / LOOKS)
        if track.doubtful:
            every = min(every, LOOKING)
        waited = (now - track.looked).total_seconds() >= every
        if not waited or not self.register.worker.free:
            return
        reason = hidden(observation, box, rules)
        if reason is not None:
            if visit is not None:
                visit.missed[reason] += 1
            return
        whole = not edges(observation, box)
        if whole or visit is not None:
            track.looked = now
            self.register.worker.submit(
                partial(self._look, track, visit, cut(observation, box), whole)
            )

    def _visit(self, track: Track, now: datetime) -> Visit | None:
        """The visit that a track's pictures are kept in, which begins when it
        comes by a name, and for a time."""
        word, visit = track.someone.word, track.visit
        if visit is None or visit.word is not word:
            self._end_visit(track)
            visit = track.visit = None if word is None else Visit(word, now)
        elif (now - visit.since).total_seconds() >= self.register.rules.visit.time_max:
            self._end_visit(track)
        return None if visit is None or visit.ended else visit

    def _look(self, track: Track, visit: Visit | None, seen: Seen, whole: bool) -> None:
        """See another side of a track, unless it looks more like another
        individual that was seen beside it: a tracker's number can jump to a
        neighbour, whose pictures must not count for this one. Its own other
        sides do count, however little they look like its first."""
        look = usable(self.register.same([masked(seen.picture, seen.outline)]))
        if not len(look):
            return
        with self._lock:
            if track.infrared not in (None, seen.infrared):
                return
            others = [
                other.sighting.vectors
                for other in track.beside
                if other.sighting is not None
                and other.sighting.whole
                and other.infrared == seen.infrared
                and (
                    other.someone.name is None
                    or other.someone.name != track.someone.name
                )
            ]
            if self._doubt(track, look, seen, whole):
                return
            if track.looks and nearest(others, look) > nearest(track.looks, look):
                return
            track.infrared = seen.infrared
            if whole:
                track.looks.append(look)
                self._changed(track.someone)
            self._go_on(track.camera)
        if visit is not None:
            visit.take(seen, look, self.register)

    def _doubt(self, track: Track, look: Vectors, seen: Seen, whole: bool) -> bool:
        """Take in a look at a track that is where a neighbour was lost, and
        say whether it is one: the tracker's number may be on that neighbour
        now. After a few of them it is on the one they look like most."""
        lost = [
            other
            for other in track.beside
            if other.looks
            and other.infrared == seen.infrared
            and not any(
                one.camera == track.camera and one.last >= seen.moment
                for one in other.someone.tracks
            )
            and track.settled.get(other) != other.last
            and _at_the_spot(track, other)
        ]
        if not lost or not track.looks:
            # It came back by itself, so this is still who it was.
            track.looks += track.doubtful
            track.doubtful.clear()
            return False
        if whole:
            track.doubtful.append(look)
        if len(track.doubtful) < DOUBTS:
            return True
        likeness = {
            one: sum(nearest(one.looks, doubtful) for doubtful in track.doubtful)
            for one in (track, *lost)
        }
        likest = max(likeness, key=likeness.__getitem__)
        track.settled |= {other: other.last for other in lost}
        looks, track.doubtful = track.doubtful, []
        if likest is not track:
            self._change_places(track, likest, seen.moment)
        likest.looks += looks
        self._changed(likest.someone)
        return True

    def _change_places(self, track: Track, other: Track, now: datetime) -> None:
        """Take a track's number to be on another since that was lost, and that
        one's number to be the track's if it is seen again."""
        camera, lost = self._cameras[track.camera], other.last
        if camera.numbered.get(track.number) is not track:
            return
        logger.info(
            "Number %d on camera %s went to the individual of number %d",
            track.number,
            camera_id(track.camera),
            other.number,
        )
        track.number, other.number = other.number, track.number
        camera.numbered |= {track.number: track, other.number: other}
        other.where = track.where
        while track.places and track.places[-1][0] > lost:
            other.places.append(track.places.pop())
        moved = sorted(other.places, key=lambda place: place[0])
        other.places.clear()
        other.places.extend(moved)
        if track.places:
            x1, y1, x2, y2 = track.places[-1][1]
            across, down = camera.size
            track.where = (x1 + x2) / 2 * across, (y1 + y2) / 2 * down
        # Who came beside the number since was beside the other.
        for new in [one for one in track.beside if one.first > lost]:
            track.beside.discard(new)
            new.beside.discard(track)
            if new is not other:
                self._see_beside(other, [new])
                new.beside.add(other)
        track.last, other.last = lost, now
        track.settled[other] = other.settled[track] = lost
        self._changed(track.someone)
        self._changed(other.someone)
        rules = self.register.rules.visit
        for new in camera.tracks:
            if (
                new.first > lost
                and new.looks
                and goes_on_with(new, camera.tracks, rules) is track
                and join(track, new)
            ):
                new.born = None
                self._changed(new.someone)

    def _go_on(self, source: str) -> None:
        """Join the new tracks on a camera with those that were lost where
        they were first seen, while that was not long ago."""
        rules = self.register.rules.visit
        if self.register.model is None:
            return
        tracks = self._cameras[source].tracks
        for track in tracks:
            if (
                track.born is None
                or not track.looks
                or (track.last - track.first).total_seconds() > rules.lost_max
            ):
                continue
            lost = goes_on_with(track, tracks, rules)
            if lost is not None and join(lost, track):
                track.born = None
                self._end_visit(lost)
                self._changed(track.someone)
                logger.info(
                    "Track %d on camera %s goes on where %d was lost",
                    track.number,
                    camera_id(source),
                    lost.number,
                )

    # Sightings

    def _keep(self, track: Track) -> None:
        """Save a track's pictures as its sighting, once."""
        if track.saving is None and (pictures := track.pictures.chosen()):
            track.saving = self.register.worker.submit(
                partial(self._save_track, track, pictures, track.pictures.whole)
            )
            track.looked = track.last

    def _save_track(self, track: Track, pictures: Sequence[Seen], whole: bool) -> None:
        vectors = None
        if self.register.model is not None:
            vectors = self.register.same(
                [masked(seen.picture, seen.outline) for seen in pictures]
            )
        saved = self._save(track, track.first, pictures, vectors)
        vectors = np.empty((0, 0), np.float32) if vectors is None else usable(vectors)
        infrared = all(seen.infrared for seen in pictures)
        with self._lock:
            track.sighting = Sighting(saved, vectors, whole)
            if track.infrared is None:
                track.infrared = infrared
            if track.infrared == infrared and len(vectors):
                track.looks.append(vectors)
            track.someone.sightings.append(saved)
            self._changed(track.someone)
            self._go_on(track.camera)

    def _save(
        self,
        track: Track,
        since: datetime,
        pictures: Sequence[Seen],
        vectors: Vectors | None,
        given: Given | None = None,
    ) -> str:
        record = SightingRecord(
            id=uuid4().hex,
            camera=camera_id(track.camera),
            label=track.label,
            track=track.number,
            seen=since.isoformat(),
            crops=len(pictures),
            outlines=[list(seen.outline) for seen in pictures],
            monochrome=all(seen.infrared for seen in pictures),
        )
        self.register.save(record, [seen.picture for seen in pictures], vectors, given)
        return record.id

    def _end_visit(self, track: Track) -> None:
        """Save what was kept of a track since it came by its name."""
        visit = track.visit
        if visit is None or visit.ended:
            return
        visit.ended = True

        def save() -> None:
            logger.info("%s", visit)
            if visit.kept and not visit.word.withdrawn:
                vectors = [
                    seen.vector for seen in visit.kept if seen.vector is not None
                ]
                saved = self._save(
                    track, visit.since, visit.kept, np.stack(vectors), visit.word.given
                )
                visit.saved.append(saved)
                visit.word.kept.append(saved)

        self.register.worker.submit(save)

    def close(self) -> None:
        """Save the pictures of the individuals still followed: the detector
        stops before their visits end."""
        with self._lock:
            for camera in self._cameras.values():
                for track in camera.tracks:
                    self._end_visit(track)

    # Names

    def _say(self, track: Track, word: Word) -> None:
        """What an identity provider or reader calls a track. Its last word
        stands: what was said of this very track before was wrong if it was
        another name, and if other tracks of its individual go by another, it
        shows someone else. Only a person's word on it stands above that."""
        if track.provided is not None and track.provided.name != word.name:
            self._withdraw(track.provided)
        if track.someone.name not in (None, word.name) and not self._called(track):
            self._part(track)
        track.provided = track.someone.provided = word
        self._changed(track.someone)

    def _called(self, track: Track) -> str | None:
        """What a person called this very track."""
        saved = track.sighting
        return None if saved is None else self._names.person(saved.id)

    def _withdraw(self, word: Word, discard: bool = False) -> None:
        """Take back what someone said, also of what was kept under it."""
        word.withdrawn = True
        for someone in self._everyone():
            if word not in (someone.person, someone.provided):
                continue
            if someone.person is word:
                someone.person = None
            else:
                someone.provided = None
            for track in someone.tracks:
                if track.provided is word:
                    track.provided = None
            self._changed(someone)
        self.register.worker.submit(
            lambda: self.register.withdraw(word.kept, discard=discard)
        )

    def _everyone(self) -> list[Someone]:
        """The individuals on all cameras, each once."""
        return list(
            dict.fromkeys(
                track.someone
                for camera in self._cameras.values()
                for track in camera.tracks
            )
        )

    def _hear(self, names: Names) -> None:
        """Take in what people said since of the sightings of these tracks."""
        if names is self._names:
            return
        self._names = names
        everyone = self._everyone()
        for someone in everyone:
            said = [
                (name, sighting in names.confirmed)
                for sighting in someone.sightings
                if (name := names.person(sighting)) is not None
            ]
            name, confirmed = said[-1] if said else (None, False)
            for track in list(someone.tracks):
                # Two of its tracks that a person calls differently.
                if self._called(track) not in (None, name):
                    everyone.append(self._part(track))
            person, provided = someone.person, someone.provided
            if person is not None and person.name != name:
                self._withdraw(person)
            if provided is not None and (
                name not in (None, provided.name)
                or names.unnamed.intersection(provided.kept)
            ):
                self._withdraw(provided)
            if name is not None and someone.person is None:
                given = Given(name=name, by=PERSON, confirmed=confirmed)
                someone.person = Word(given)
        for camera in self._cameras.values():
            camera.changes += 1

    def _come_out(
        self,
        camera: _Camera,
        observation: Observation,
        seen: Mapping[Track, BoundingBox],
    ) -> None:
        """Name the tracks that have just come out of a place."""
        if not camera.places:
            return
        height, width = observation_image(observation).shape[:2]
        boxes = dict(zip(seen, _places(observation, seen.values()), strict=True))
        outlines = {
            track: tuple((x / width, y / height) for x, y in box.outline)
            for track, box in seen.items()
        }
        submit = self.register.worker.submit
        for place in camera.places:
            words, withdrawn = place.departures(observation.date, boxes, outlines)
            if withdrawn is not None:
                self._withdraw(withdrawn, discard=True)
            for track, word in words.items():
                self._say(track, word)
            finding = place.finding
            if finding is None:
                continue
            if camera.findings.setdefault(place.name, finding) is not finding:
                camera.findings[place.name] = finding
                submit(
                    partial(
                        self.register.keep_finding, camera.source, place.name, finding
                    )
                )
        tallies = {place.name: place.tally() for place in camera.places}
        if tallies != camera.tallies:
            camera.tallies = tallies
            submit(partial(self.register.keep_tallies, camera.source, tallies))

    def _read_soon(
        self,
        camera: _Camera,
        observation: Observation,
        seen: Mapping[Track, BoundingBox],
        original: Image | None,
    ) -> None:
        """Let each reader whose time it is read the picture when the readers
        have time and it shows a saved track: the `original` the camera gave,
        or else the observation's own."""
        now = observation.date
        due = [
            name
            for name, reader in camera.readers.items()
            if name not in camera.read
            or (now - camera.read[name]).total_seconds() >= reader.rules.interval
        ]
        if not due or all(track.sighting is None for track in seen):
            return
        image = observation_image(observation)
        if original is not None:
            larger = original.shape[1] / image.shape[1]
            seen = {track: enlarged(box, larger) for track, box in seen.items()}
            image = original
        for name in due:
            if not self.register.reading.free:
                return
            camera.read[name] = now
            self.register.reading.submit(
                partial(self._read, name, camera.readers[name], image, now, seen)
            )

    def _read(
        self,
        name: str,
        reader: TextReader,
        image: Image,
        now: datetime,
        seen: Mapping[Track, BoundingBox],
    ) -> None:
        """Read the words in a picture that hang on one of its saved tracks,
        on the readers' thread: a word on nobody, or on a track not saved yet,
        is not read at all."""
        everyone = list(seen.values())
        worn = [
            (word, wearer(word, everyone, reader.rules.reach))
            for word in reader.found(image)
        ]
        for track, box in seen.items():
            words = [word for word, by in worn if by is box]
            if words and track.sighting is not None:
                read = [reader.read(image, word) for word in words]
                self._believe(
                    track,
                    track.sighting.id,
                    name,
                    reader,
                    now,
                    shown_with(image, box, read),
                )

    def _believe(
        self,
        track: Track,
        sighting: str,
        name: str,
        reader: TextReader,
        now: datetime,
        read: tuple[Image, Sequence[Reading]],
    ) -> None:
        """Take in what a reader read on one picture of a track: the name it
        is sure of is the track's name, as a provider's is, and that of the
        track's sighting. What it read before counts no more."""
        readings = track.readings.setdefault(name, Readings())
        before = readings.name
        picture, words = read
        readings.add(words, picture, reader)
        if readings.name is not None and readings.name != before:
            word = Word(Given(name=readings.name, by=name), [sighting])
            with self._lock:
                self._say(track, word)
                self.register.worker.submit(
                    partial(self.register.provide, sighting, word.given)
                )
        # A new name at once; the pictures every KEEPING seconds.
        if readings.unkept and (
            readings.name != before
            or readings.kept is None
            or (now - readings.kept).total_seconds() >= KEEPING
        ):
            readings.unkept = False
            readings.kept = now
            self.register.keep_readings(sighting, track.readings)

    def _walk(
        self,
        camera: _Camera,
        observation: Observation,
        seen: Mapping[Track, BoundingBox],
    ) -> None:
        """Join the tracks that are the same individual as one on another
        camera."""
        if self._floors is None:
            return
        if self._maps is not None:
            self._maps.look(camera.source, observation)
        places = dict(zip(seen, _places(observation, seen.values()), strict=True))
        for one, other in self._floors.watch(camera.source, observation.date, places):
            if join(one, other):
                self._changed(one.someone)
                logger.info(
                    "Track %d on camera %s is the same as %d on camera %s",
                    one.number,
                    camera_id(one.camera),
                    other.number,
                    camera_id(other.camera),
                )
        if self._finding is None or self._finding.done():
            due = self._floors.due()
            if due is not None:
                self._finding = self.register.worker.submit(
                    partial(self._find_floor, *due)
                )

    def _find_floor(
        self, sources: tuple[str, str], find: Callable[[], Found | None]
    ) -> None:
        """Look for the floor of two cameras, and once that was done for all,
        draw them."""
        found = find()
        with self._lock:
            assert self._floors is not None
            floor = self._floors.learn(sources, found)
            waiting = self._floors.waiting
            places, met = self._floors.places(), self._floors.met()
        if floor is not None:
            self.register.keep_floor(*floor)
        if self._maps is None:
            return
        if floor is not None and floor[2] is None:
            self._maps.forget(*floor[:2])
        if not waiting:
            for drawn, picture in self._maps.draw(places, met):
                self.register.keep_map(drawn, picture)

    # Who they are

    def _decided(
        self, camera: _Camera, latest: bool = False
    ) -> dict[Track, Individual]:
        """Who a camera's saved tracks are, all of them together, and by the
        `latest` names if that is asked."""
        known = self.register.known(latest)
        names = self.register.names()
        with self._lock:
            self._hear(names)
            changes = camera.changes
            if camera.decided is not None:
                by, at, individuals = camera.decided
                if by is known and at == changes:
                    return individuals
            # With who was seen beside them on another camera.
            everyone = dict.fromkeys(track.someone for track in camera.tracks)
            everyone |= dict.fromkeys(
                other.someone
                for someone in everyone
                for track in someone.tracks
                for other in track.beside
            )
            tracks = [track for someone in everyone for track in someone.tracks]
        self._compare(tracks, known)
        with self._lock:
            asked = {track.someone: Asked.of(track.someone, known) for track in tracks}
            for track in tracks:
                asked[track.someone].beside |= {
                    asked[other.someone]
                    for other in track.beside
                    if other.someone in asked
                }
            decide(asked.values())
            for someone, one in asked.items():
                if one.called is None:
                    someone.recognised = one.name
            individuals = {
                track: asked[track.someone].individual(track, track.sighting.id)
                for track in tracks
                if track.camera == camera.source and track.sighting is not None
            }
            camera.decided = known, changes, individuals
        return individuals

    def _compare(self, tracks: Iterable[Track], known: Known) -> None:
        """Add up how alike the tracks' pictures are to the named individuals,
        for those that are new since."""
        for infrared, light in (False, known.colour), (True, known.infrared):
            if light is None or not light.gallery.names:
                continue
            gallery = light.gallery
            with self._lock:
                waiting = []
                for track in tracks:
                    before = track.evidence
                    if before is None or before.gallery is not gallery:
                        before = Evidence(gallery, 0, 0, 0)
                    new = track.looks[before.looks :]
                    if new and track.infrared == infrared:
                        waiting.append((track, before, np.concatenate(new), len(new)))
            alike = gallery.similarities([pictures for _, _, pictures, _ in waiting])
            with self._lock:
                for (track, before, pictures, looks), own in zip(
                    waiting, alike, strict=True
                ):
                    track.evidence = Evidence(
                        gallery,
                        before.alike + own * len(pictures),
                        before.pictures + len(pictures),
                        before.looks + looks,
                    )

    def _show(self, camera: _Camera, now: datetime) -> None:
        """Write who is on a camera now, for the web application."""
        decided = self._decided(camera)
        with self._lock:
            here = [
                track
                for track in camera.tracks
                if (now - track.last).total_seconds() < GONE
            ]
            who = [decided.get(track) for track in here]
            names = [one.name for one in who if one is not None and one.name]
            held = [track.sighting.id for track in here if track.sighting is not None]
        self.register.hold(held)
        self.register.keep_seen(
            camera_id(camera.source),
            CameraSeen(
                updated=now.isoformat(),
                names=sorted(set(names)),
                unnamed=len(here) - len(names),
            ),
        )

    def identity(self, source: str, track_id: int) -> Individual | None:
        """What the live pictures show for a track; None until it is saved."""
        with self._lock:
            camera = self._cameras.get(source)
            track = None if camera is None else camera.numbered.get(track_id)
        if camera is None or track is None or track.sighting is None:
            return None
        return self._decided(camera).get(track)

    def identify(self, event: DetectionEvent) -> tuple[Individual, ...]:
        """Who an event's tracks are, in the order they appear, going by its
        scored pictures when it has any."""
        numbers = dict.fromkeys(
            box.track_id
            for observation in _scored(event)
            for box in observation.boxes
            if box.label in self.register.labels
        )
        with self._lock:
            camera = self._cameras.get(event.source)
            if camera is None:
                return ()
            tracks = [
                track
                for number in numbers
                for track in camera.tracks
                if track.number == number
                and track.first <= event.end
                and event.start <= track.last
            ]
        return self._identify(camera, tracks, event)

    def identify_inside(self, event: DetectionEvent) -> tuple[Individual, ...]:
        """The same for an event of a detector that follows no individuals,
        such as one that finds a mounting: the tracks inside its boxes, those
        most often inside first."""
        with self._lock:
            camera = self._cameras.get(event.source)
            if camera is None:
                return ()
            tracks = {track: tuple(track.places) for track in camera.tracks}
        observations = [
            (observation.date, _places(event.best, observation.boxes))
            for observation in _scored(event)
            if observation.boxes
        ]
        often = max(1, min(OFTEN, (len(observations) + 1) // 2))
        inside = {}
        for track, places in tracks.items():
            shares = [
                max(_share(place, box) for box in boxes)
                for date, boxes in observations
                if (place := place_at(places, date)) is not None
            ]
            times = sum(share >= INSIDE for share in shares)
            if times >= often and 2 * times >= len(shares):
                inside[track] = times
        return self._identify(
            camera, sorted(inside, key=inside.__getitem__, reverse=True), event
        )

    def _identify(
        self, camera: _Camera, tracks: Sequence[Track], event: DetectionEvent
    ) -> tuple[Individual, ...]:
        """Who the tracks are, with where each was during the event."""
        started = perf_counter()
        with self._lock:
            for track in tracks:
                self._keep(track)
        wait([track.saving for track in tracks if track.saving is not None])
        sightings = [
            track.sighting.id for track in tracks if track.sighting is not None
        ]
        if not sightings:
            return ()
        self.register.hold(sightings)
        decided = self._decided(camera, latest=True)
        near = timedelta(seconds=NEARBY)
        with self._lock:
            individuals = tuple(
                replace(
                    decided[track],
                    places=tuple(
                        place
                        for place in track.places
                        if event.start - near <= place[0] <= event.end + near
                    ),
                )
                for track in tracks
                if track in decided
            )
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

    def identify(self, event: DetectionEvent) -> tuple[Individual, ...]:
        follower = self.followers.get(event.source)
        return () if follower is None else follower.identify_inside(event)


def _scored(event: DetectionEvent) -> list[Observation]:
    """An event's observations that were scored, or all when none was."""
    scored = [seen for seen in event.observations if seen.confidence]
    return scored or list(event.observations)


def _places(observation: Observation, boxes: Iterable[BoundingBox]) -> list[Place]:
    """Boxes as fractions of the picture."""
    height, width = observation_image(observation).shape[:2]
    return [
        (box.x1 / width, box.y1 / height, box.x2 / width, box.y2 / height)
        for box in boxes
    ]


def _at_the_spot(track: Track, other: Track) -> bool:
    """Whether a track was where another was lost, soon after that."""
    if not other.places:
        return False
    spot = other.places[-1][1]
    for date, place in reversed(track.places):
        if date <= other.last:
            return False
        if (
            (date - other.last).total_seconds() < GONE
            and _share(place, spot) >= SPOT
            and _share(spot, place) >= SPOT
        ):
            return True
    return False


def _share(place: Place, box: Place) -> float:
    """How much of a place lies inside a box."""
    width = min(place[2], box[2]) - max(place[0], box[0])
    height = min(place[3], box[3]) - max(place[1], box[1])
    area = (place[2] - place[0]) * (place[3] - place[1])
    return width * height / area if width > 0 and height > 0 and area > 0 else 0.0
