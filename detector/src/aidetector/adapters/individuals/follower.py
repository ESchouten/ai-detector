"""Follow the individuals of one kind on all cameras, and say who each is.

Every track of its classes is watched as detection goes. Once it has been seen
for a few seconds, or has gone, its best pictures are saved as a sighting, which
a person can name. From then on it is looked at now and then, since it goes on
showing its individual from other sides, and all its pictures together say who
it is. That is made out by the scene (`aidetector.individuals`); here is what
takes pictures, models, files and threads.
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
from weakref import WeakKeyDictionary

import numpy as np

from aidetector.adapters.individuals.collecting import Best, Collected, Visit
from aidetector.adapters.individuals.crops import (
    Seen,
    cut,
    edges,
    hidden,
    masked,
)
from aidetector.adapters.individuals.maps import Maps
from aidetector.adapters.individuals.readers import TextReader
from aidetector.adapters.individuals.reading import Readers
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.media.images import observation_image
from aidetector.configuration.individuals import IndividualsConfig
from aidetector.contract.individuals import CameraSeen, Finding, Given, SightingFile
from aidetector.domain.models import (
    NEARBY,
    BoundingBox,
    DetectionEvent,
    Individual,
    Observation,
    Pixels,
    Place,
)
from aidetector.individuals.floors import Floors, Found
from aidetector.individuals.names import Word
from aidetector.individuals.naming import answer
from aidetector.individuals.places import ProviderPlace
from aidetector.individuals.scene import Scene, Shown
from aidetector.individuals.scoring import Vectors, usable
from aidetector.individuals.tracks import GONE, Sighting, Track, inside_boxes

logger = logging.getLogger(__name__)
# Seconds of source time: a track is saved as a sighting once it has been seen
# this long with a whole picture, or this long with only partial ones.
SETTLED = 4.0
PARTIAL = 15.0
# Seconds of source time between two looks at a saved track: this long at
# first, and then a 32nd of how long it is followed, so that the looks stay
# spread over a long track and do not become ever more.
LOOKING = 2.0
LOOKS = 32
# Seconds of source time between two times it is written who is on a camera,
# with someone on it and without.
SHOWING = 5.0
SHOWING_NOBODY = 30.0


@dataclass(frozen=True)
class Watched:
    """What individuals are named by on a camera: the places marked on it, and
    the readers that read its pictures."""

    places: Sequence[ProviderPlace[Track]] = ()
    readers: Mapping[str, TextReader] = field(default_factory=dict)


@dataclass
class _Written:
    """What was last written of a camera: when who is on it, and per place how
    its naming goes and what is known of its exit."""

    shown: datetime = datetime.min
    tallies: dict[str, tuple[int, int]] = field(default_factory=dict)
    findings: dict[str, Finding | None] = field(default_factory=dict)


class Follower:
    """`floors` is what the cameras both see and `maps` how that is drawn. The
    scene and what is collected belong to the lock, since each detector has a
    thread of its own; whatever takes time runs on the register's thread
    without it."""

    def __init__(
        self,
        kind: str,
        config: IndividualsConfig,
        register: Register,
        cameras: Mapping[str, Watched],
        floors: Floors | None = None,
        maps: Maps | None = None,
    ):
        self.labels = frozenset(config.labels)
        self._rules = config.pictures
        self._register = register
        self._notes = register.notes
        self._cameras = cameras
        self._written = {camera: _Written() for camera in cameras}
        self._readers = Readers(
            {camera: watched.readers for camera, watched in cameras.items()},
            register.sightings,
            self._believe,
        )
        self._recognising = register.sightings.model is not None
        self._floors = floors
        self._maps = maps
        self._finding: Future[None] | None = None
        self._closing = False
        self._scene = Scene(
            kind,
            {camera: watched.places for camera, watched in cameras.items()},
            config.pictures.visit,
            self._recognising,
            self,
            floors,
        )
        # What is taken of each track's pictures, for as long as that is known.
        self._collected: WeakKeyDictionary[Track, Collected] = WeakKeyDictionary()
        self._lock = Lock()

    # Watching

    def observe(
        self, camera: str, observation: Observation, original: Pixels | None = None
    ) -> None:
        """Watch an observation's tracks; cheap enough to call for every one.
        `original` is its picture as the camera gave it, when that was kept."""
        now = observation.date
        need_outline = bool(self._cameras[camera].places)
        boxes, shown = _tracked(observation, self.labels, need_outline=need_outline)
        with self._lock:
            seen = dict(zip(self._scene.see(camera, now, shown), boxes, strict=True))
            self._leave(camera, now)
            for track, box in seen.items():
                self._take(track, observation, box)
            self._readers.see(camera, observation, seen, original)
            self._write(camera, now, bool(seen))
            self._find_floors()
            if self._maps is not None and self._maps.due(camera, now):
                self._register.worker.submit(
                    partial(self._maps.look, camera, observation)
                )

    def _leave(self, camera: str, now: datetime) -> None:
        """Save what is left of the tracks that have gone."""
        for track in self._scene.tracks(camera):
            away = (now - track.last).total_seconds()
            if away >= self._rules.visit.end_away:
                self._end_visit(track)
            if away >= GONE:
                self._keep(track)
                if self._of(track).saving is None:
                    self._scene.never_seen(track)
        self._scene.forget(camera, now)

    def _of(self, track: Track) -> Collected:
        collected = self._collected.get(track)
        if collected is None:
            collected = self._collected[track] = Collected(track.first)
        return collected

    def _take(self, track: Track, observation: Observation, box: BoundingBox) -> None:
        """Take from a picture what more it says of a track: the best pictures
        for its sighting until that is saved, and then, or once it has a name,
        another side of it now and then."""
        now = observation.date
        rules = self._rules.visit
        collected = self._of(track)
        if collected.saving is None:
            collected.best.add(observation, box, rules)
            since = (now - track.first).total_seconds()
            # One coming in from the edge waits for a whole picture.
            if since >= SETTLED and (collected.best.whole or since >= PARTIAL):
                self._keep(track)
        visit = self._visit(track, now)
        if visit is not None:
            every = rules.interval
        elif collected.saving is None or not self._recognising:
            return
        else:
            every = max(LOOKING, (now - track.first).total_seconds() / LOOKS)
        if track.strange:
            every = min(every, LOOKING)
        waited = (now - collected.looked).total_seconds() >= every
        if not waited or not self._register.worker.free:
            return
        reason = hidden(observation, box, rules)
        if reason is not None:
            if visit is not None:
                visit.missed[reason] += 1
            return
        whole = not edges(observation, box)
        if whole or visit is not None:
            collected.looked = now
            self._register.worker.submit(
                partial(self._look, track, visit, cut(observation, box), whole)
            )

    def _look(self, track: Track, visit: Visit | None, seen: Seen, whole: bool) -> None:
        """See another side of a track."""
        if self._closing and visit is None:
            return
        shown_masked = masked(seen.picture, seen.outline, infrared=seen.infrared)
        look = usable(self._register.sightings.same([shown_masked]))
        if not len(look):
            return
        with self._lock:
            counts = self._scene.look(track, look, seen.infrared, seen.moment, whole)
        if counts and visit is not None:
            visit.take(seen, look, self._register, self._rules, shown_masked)

    def _find_floors(self) -> None:
        """Look for the next floor of two cameras, one at a time."""
        if self._floors is None or not (self._finding is None or self._finding.done()):
            return
        due = self._floors.due()
        if due is not None:
            self._finding = self._register.worker.submit(partial(self._find, *due))

    def _find(self, cameras: tuple[str, str], find: Callable[[], Found | None]) -> None:
        """Look for the floor of two cameras, and once that was done for all,
        draw them."""
        found = find()
        with self._lock:
            assert self._floors is not None
            floor = self._floors.learn(cameras, found)
            waiting = self._floors.waiting
            places, met = self._floors.places(), self._floors.met()
        if floor is not None:
            self._notes.keep_floor(*floor)
        if self._maps is None:
            return
        if floor is not None and floor[2] is None:
            self._maps.forget(*floor[:2])
        if not waiting:
            for drawn, picture in self._maps.draw(places, met):
                self._notes.keep_map(drawn, picture)

    # Sightings

    def _keep(self, track: Track) -> None:
        """Save a track's first pictures as its sighting, once."""
        collected = self._of(track)
        if collected.saving is None and (pictures := collected.best.chosen()):
            collected.saving = self._register.worker.submit(
                partial(
                    self._save_track,
                    track,
                    pictures,
                    collected.best.whole,
                    self._scene.observed(track.camera),
                )
            )
            collected.looked = track.last
            # Its pictures are not held for as long as the track is known.
            collected.best = Best()

    def _save_track(
        self, track: Track, pictures: Sequence[Seen], whole: bool, moment: datetime
    ) -> None:
        vectors = None
        # Once it stops nobody asks who a track is, and what the model sees of a
        # sighting is made when it has a name.
        if self._recognising and not self._closing:
            vectors = self._register.sightings.same(
                [
                    masked(seen.picture, seen.outline, infrared=seen.infrared)
                    for seen in pictures
                ]
            )
        saved = self._save(track, track.first, pictures, vectors)
        vectors = np.empty((0, 0), np.float32) if vectors is None else usable(vectors)
        infrared = all(seen.infrared for seen in pictures)
        with self._lock:
            self._scene.saved(track, Sighting(saved, vectors, whole), infrared, moment)

    def _save(
        self,
        track: Track,
        since: datetime,
        pictures: Sequence[Seen],
        vectors: Vectors | None,
        given: Given | None = None,
    ) -> str:
        record = SightingFile(
            id=uuid4().hex,
            camera=track.camera,
            label=track.label,
            track=track.number,
            seen=since.isoformat(),
            crops=len(pictures),
            outlines=[list(seen.outline) for seen in pictures],
            monochrome=all(seen.infrared for seen in pictures),
        )
        self._register.save(record, [seen.picture for seen in pictures], vectors, given)
        return record.id

    # What is kept under a name

    def _visit(self, track: Track, now: datetime) -> Visit | None:
        """The visit that a track's pictures are kept in, which begins when it
        comes by a name, and for a time."""
        collected, word = self._of(track), track.someone.word
        visit = collected.visit
        if visit is None or visit.word is not word:
            self._end_visit(track)
            visit = collected.visit = None if word is None else Visit(word, now)
        elif (now - visit.since).total_seconds() >= self._rules.visit.time_max:
            self._end_visit(track)
        return None if visit is None or visit.ended else visit

    def _end_visit(self, track: Track) -> None:
        """Save what was kept of a track since it came by its name."""
        visit = self._of(track).visit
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
            visit.kept.clear()

        self._register.worker.submit(save)

    def goes_on(self, lost: Track) -> None:
        self._end_visit(lost)

    def shows_another(self, track: Track) -> None:
        """What was kept of it under the name of those it was joined with shows
        that other one."""
        visit = self._of(track).visit
        if visit is not None and visit.word is not track.someone.word:
            visit.ended = True
            self._register.worker.submit(partial(self._register.withdraw, visit.saved))

    def withdrawn(self, word: Word, discard: bool) -> None:
        self._register.worker.submit(
            partial(self._register.withdraw, word.kept, discard=discard)
        )

    def _believe(self, track: Track, word: Word) -> None:
        """What a reader is sure of is the name of the track, and of the
        sighting it was read for."""
        [sighting] = word.kept
        with self._lock:
            self._scene.say(track, word)
            self._register.worker.submit(
                partial(self._register.provide, sighting, word.given)
            )

    # Who they are

    def _decided(self, camera: str, latest: bool = False) -> Mapping[Track, Individual]:
        """Who a camera's saved tracks are, by the `latest` names if that is
        asked."""
        known = self._register.known(latest)
        names = self._register.names()
        with self._lock:
            self._scene.hear(names)
            individuals = self._scene.who(camera, known)
            if individuals is not None:
                return individuals
            asking = self._scene.ask(camera, known)
        answers = answer(asking.unanswered)
        with self._lock:
            return self._scene.decide(asking, answers)

    def identity(self, camera: str, track_id: int) -> Individual | None:
        """What the live pictures show for a track; None until it is saved."""
        if camera not in self._cameras:
            return None
        with self._lock:
            track = self._scene.track(camera, track_id)
        if track is None or track.sighting is None:
            return None
        return self._decided(camera).get(track)

    def identify(self, event: DetectionEvent) -> tuple[Individual, ...]:
        """Who was in an event, whatever detector it is of: the tracks inside
        its boxes, with where each was meanwhile. It goes by the event's scored
        pictures when it has any."""
        if event.camera not in self._cameras:
            return ()
        started = perf_counter()
        observations = [seen for seen in event.observations if seen.confidence]
        boxes = [
            (seen.date, _places(event.best, seen.boxes))
            for seen in observations or event.observations
            if seen.boxes
        ]
        start = event.start - timedelta(seconds=NEARBY)
        end = event.end + timedelta(seconds=NEARBY)
        with self._lock:
            places = {
                track: [place for place in track.places if start <= place[0] <= end]
                for track in self._scene.tracks(event.camera)
                if track.first <= end and start <= track.last
            }
        tracks = inside_boxes(places, boxes)
        with self._lock:
            for track in tracks:
                self._keep(track)
            saving = [self._of(track).saving for track in tracks]
        wait([one for one in saving if one is not None])
        sightings = [track.sighting.id for track in tracks if track.sighting]
        if not sightings:
            return ()
        self._register.hold(sightings)
        decided = self._decided(event.camera, latest=True)
        individuals = tuple(
            replace(decided[track], places=tuple(places[track]))
            for track in tracks
            if track in decided
        )
        logger.info(
            "Compared %d track(s) with the named individuals in %.0fms",
            len(individuals),
            (perf_counter() - started) * 1000,
        )
        return individuals

    # What is written of it

    def _write(self, camera: str, now: datetime, anyone: bool) -> None:
        """Write how it goes on a camera, for the web application, as far as
        that changed."""
        submit, written = self._register.worker.submit, self._written[camera]
        places = self._cameras[camera].places
        for place in places:
            finding = place.finding
            if finding is None:
                continue
            if written.findings.setdefault(place.name, finding) is not finding:
                written.findings[place.name] = finding
                submit(partial(self._notes.keep_finding, camera, place.name, finding))
        tallies = {place.name: place.tally() for place in places}
        if tallies != written.tallies:
            written.tallies = tallies
            submit(partial(self._notes.keep_tallies, camera, tallies))
        every = SHOWING if anyone else SHOWING_NOBODY
        if (now - written.shown).total_seconds() >= every:
            written.shown = now
            submit(partial(self._show, camera, now))

    def _show(self, camera: str, now: datetime) -> None:
        """Write who is on a camera now."""
        decided = self._decided(camera)
        with self._lock:
            here = [
                track
                for track in self._scene.tracks(camera)
                if (now - track.last).total_seconds() < GONE
            ]
        who = [decided.get(track) for track in here]
        names = [one.name for one in who if one is not None and one.name]
        self._register.hold(track.sighting.id for track in here if track.sighting)
        self._notes.keep_seen(
            camera,
            CameraSeen(
                updated=now.isoformat(),
                names=sorted(set(names)),
                unnamed=len(here) - len(names),
            ),
            self._register.known(),
            self._register.names(),
        )
        self._register.tidy()

    def flush(self) -> None:
        """Wait for what is read, saved and compared."""
        self._readers.worker.flush()
        self._register.flush()

    def close(self) -> None:
        """Save the pictures of the individuals still followed: the detector
        stops before their visits end."""
        self._closing = True
        self._readers.worker.close()
        with self._lock:
            for camera in self._cameras:
                for track in self._scene.tracks(camera):
                    self._end_visit(track)
        self._register.close()


def _tracked(
    observation: Observation, labels: Collection[str], *, need_outline: bool = True
) -> tuple[list[BoundingBox], list[Shown]]:
    """The boxes of a picture that are followed, and what each shows."""
    height, width = observation_image(observation).shape[:2]
    diagonal = hypot(width, height)
    inv_w, inv_h = 1.0 / width, 1.0 / height
    boxes, shown = [], []
    for box in observation.boxes:
        if box.track_id is None or box.label is None or box.label not in labels:
            continue
        place = (box.x1 * inv_w, box.y1 * inv_h, box.x2 * inv_w, box.y2 * inv_h)
        outline = (
            tuple((x * inv_w, y * inv_h) for x, y in box.outline)
            if need_outline and box.outline
            else ()
        )
        middle = (box.x1 + box.x2) / 2 / diagonal, (box.y1 + box.y2) / 2 / diagonal
        whole = not edges(observation, box)
        boxes.append(box)
        shown.append(
            Shown(box.track_id, box.label, place, outline, middle if whole else None)
        )
    return boxes, shown


def _places(observation: Observation, boxes: Iterable[BoundingBox]) -> list[Place]:
    """Boxes as fractions of the picture."""
    height, width = observation_image(observation).shape[:2]
    return [
        (box.x1 / width, box.y1 / height, box.x2 / width, box.y2 / height)
        for box in boxes
    ]
