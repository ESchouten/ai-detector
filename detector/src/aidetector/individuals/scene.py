"""What all cameras see of one kind of individual, taken together.

Each camera has a tracker of its own, whose numbers mean nothing elsewhere and
move from one individual to another. Here the tracks of all cameras come
together. Tracks that show the same individual are joined (`tracks.py`), and
what is known of one then holds for all: one goes on where another was lost, or
is at the same places as one on another camera and looks like it (`floors.py`).

A track comes by a name in one way (`say`), whoever says it: an identity
provider for one that leaves its place (`places.py`), a reader of the name it
carries, or a person who names its sighting (`hear`). Who the others are is
decided for all individuals on a camera together, by how alike their pictures
are to the named ones (`naming.py`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from typing import Protocol

from aidetector.configuration.individuals import VisitConfig
from aidetector.contract.individuals import Given
from aidetector.domain.models import Area, Individual, Place, Point
from aidetector.individuals.floors import Floors
from aidetector.individuals.names import PERSON, Names, Word
from aidetector.individuals.naming import Asked, Unanswered, decide, unanswered
from aidetector.individuals.places import ProviderPlace
from aidetector.individuals.scoring import Known, Vectors, nearest
from aidetector.individuals.tracks import (
    GONE,
    PLACED,
    TOGETHER,
    Evidence,
    Met,
    Sighting,
    Someone,
    Track,
    goes_on_with,
    join,
    part,
    took_over,
)

logger = logging.getLogger(__name__)
# Seconds of source time out of sight after which a track is forgotten.
FORGOTTEN = 600.0
# After so many looks in a row that show a neighbour which is not in the picture
# itself, a tracker's number is on that one.
MOVED = 3


class Keeper(Protocol):
    """Who keeps the pictures of the tracks. It is told while the scene changes,
    so it only takes note."""

    def goes_on(self, lost: Track) -> None:
        """Another track goes on where this one was lost."""
        ...

    def shows_another(self, track: Track) -> None:
        """A track shows another individual than it was taken for."""
        ...

    def withdrawn(self, word: Word, discard: bool) -> None:
        """A word no longer holds, so nothing is kept under it any more; with
        `discard` the pictures show nobody who is known."""
        ...


@dataclass(frozen=True)
class Shown:
    """What a tracker follows in one picture: where it is, as fractions of the
    picture, and its middle as fractions of the picture's diagonal, None when it
    touches an edge."""

    number: int
    label: str
    place: Place
    outline: Area
    middle: Point | None


@dataclass(eq=False)
class _Camera:
    """What is followed on one camera."""

    places: Sequence[ProviderPlace[Track]]
    # Those seen lately, oldest first, and the last of each number.
    tracks: list[Track] = field(default_factory=list)
    numbered: dict[int, Track] = field(default_factory=dict)
    # When its last picture was taken.
    observed: datetime = datetime.min
    # Goes up whenever its tracks may turn out to be others, and who they were
    # as last decided, from which names and at which count.
    changes: int = 0
    decided: tuple[Known, int, dict[Track, Individual]] | None = None


@dataclass(frozen=True)
class Asking:
    """Who the tracks on a camera are, before that is decided: those that have a
    say in it, and what is still to be compared with the named individuals."""

    camera: str
    known: Known
    changes: int
    tracks: Sequence[Track]
    unanswered: Sequence[Unanswered]


class Scene:
    """`cameras` gives the places marked on each camera, and `floors` what they
    both see. Without a model that recognises (`recognising`) no track goes on
    where another was lost. Not made for use by two threads at a time."""

    def __init__(
        self,
        kind: str,
        cameras: Mapping[str, Sequence[ProviderPlace[Track]]],
        rules: VisitConfig,
        recognising: bool,
        keeper: Keeper,
        floors: Floors | None = None,
    ):
        self.kind = kind
        self.floors = floors
        self._rules = rules
        self._recognising = recognising
        self._keeper = keeper
        self._cameras = {camera: _Camera(places) for camera, places in cameras.items()}
        self._names = Names()

    def tracks(self, camera: str) -> list[Track]:
        """The tracks seen lately on a camera, oldest first."""
        return self._cameras[camera].tracks

    def observed(self, camera: str) -> datetime:
        """When the last picture of a camera was taken."""
        return self._cameras[camera].observed

    def track(self, camera: str, number: int) -> Track | None:
        """The last that a tracker gave a number."""
        return self._cameras[camera].numbered.get(number)

    # What is seen

    def see(self, camera: str, now: datetime, shown: Sequence[Shown]) -> list[Track]:
        """Take in a picture of a camera; the track of each that is shown."""
        here = self._cameras[camera]
        seen = [self._track(camera, one, now) for one in shown]
        since = (now - here.observed).total_seconds()
        here.observed = now
        for one, other in combinations(dict.fromkeys(seen), 2):
            self._see_together(one, other, now, since)
        boxes = {track: one.place for track, one in zip(seen, shown, strict=True)}
        outlines = {track: one.outline for track, one in zip(seen, shown, strict=True)}
        self._come_out(here, now, boxes, outlines)
        self._walk(camera, now, boxes)
        return seen

    def _track(self, camera: str, shown: Shown, now: datetime) -> Track:
        """The track that is shown: a new one for a new number, and for one that
        comes back after it had gone."""
        here = self._cameras[camera]
        track = here.numbered.get(shown.number)
        if track is None or (now - track.last).total_seconds() >= GONE:
            track = Track(camera, shown.number, shown.label, now)
            here.numbered[shown.number] = track
            here.tracks.append(track)
            # Who comes out of a place says the place.
            if not any(place.over(shown.place) for place in here.places):
                track.born = shown.middle
        track.last = now
        track.where = shown.middle
        if not track.places or (now - track.places[-1][0]).total_seconds() >= PLACED:
            track.places.append((now, shown.place))
        return track

    def _see_together(
        self, one: Track, other: Track, now: datetime, seconds: float
    ) -> None:
        """Take in that two tracks are in one picture, `seconds` after the one
        before. After a time they are different individuals, also when one was
        taken for the other that had gone and is back."""
        met = one.met.get(other)
        if met is None:
            one.met[other] = other.met[one] = Met(now)
        else:
            before, met.seconds = met.seconds, met.seconds + seconds
            if not before < TOGETHER <= met.seconds:
                return
            if one.someone is other.someone:
                self._part(max(one, other, key=lambda track: track.first))
        self._changed(one.someone)
        self._changed(other.someone)

    def _part(self, track: Track) -> Someone:
        """Take a track to show another individual than those it was joined
        with. What people said of its sighting was of that one alone."""
        self._changed(track.someone)
        alone = part(track)
        self._keeper.shows_another(track)
        self._names = Names()
        return alone

    def _changed(self, someone: Someone) -> None:
        """Have the individual decided on again, wherever it is seen."""
        for camera in {track.camera for track in someone.tracks}:
            self._cameras[camera].changes += 1

    def forget(self, camera: str, now: datetime) -> None:
        """Forget the tracks of a camera that are long gone."""
        here = self._cameras[camera]
        for track in list(here.tracks):
            if (now - track.last).total_seconds() < FORGOTTEN:
                continue
            here.tracks.remove(track)
            if here.numbered.get(track.number) is track:
                del here.numbered[track.number]
            for other in track.met:
                del other.met[track]
            track.someone.tracks.remove(track)
            here.changes += 1

    def _come_out(
        self,
        camera: _Camera,
        now: datetime,
        boxes: Mapping[Track, Place],
        outlines: Mapping[Track, Area],
    ) -> None:
        """Name the tracks that have just come out of a place."""
        for place in camera.places:
            words, withdrawn = place.departures(now, boxes, outlines)
            if withdrawn is not None:
                self._withdraw(withdrawn, discard=True)
            for track, word in words.items():
                self.say(track, word)

    def _walk(self, camera: str, now: datetime, boxes: Mapping[Track, Place]) -> None:
        """Join the tracks that are the same individual as one on another
        camera."""
        if self.floors is None:
            return
        for one, other in self.floors.watch(camera, now, boxes):
            if join(one, other):
                self._changed(one.someone)
                logger.info(
                    "Track %d on camera %s is the same as %d on camera %s",
                    one.number,
                    one.camera,
                    other.number,
                    other.camera,
                )

    # How it looks

    def saved(
        self, track: Track, sighting: Sighting, infrared: bool, moment: datetime
    ) -> None:
        """Take in a track's first pictures, as they were at `moment`."""
        track.sighting = sighting
        if track.infrared is None:
            track.infrared = infrared
        if track.infrared == infrared and len(sighting.vectors):
            track.looks.append(sighting.vectors)
        track.someone.sightings.append(sighting.id)
        self._changed(track.someone)
        self._go_on(track.camera, moment)

    def never_seen(self, track: Track) -> None:
        """Take in that a track has gone without a picture: nobody will ever
        know who that was."""
        track.born = track.where = None

    def look(
        self, track: Track, look: Vectors, infrared: bool, moment: datetime, whole: bool
    ) -> bool:
        """Take in how another picture of a track looks, unless that is more
        like another individual that was seen beside it: a tracker's number can
        move to a neighbour, whose pictures must not count for this one. Its own
        other sides do count, however little they look like its first. Says
        whether it counts; one that is not `whole` only shows that the track is
        still itself."""
        if track.infrared not in (None, infrared):
            return False
        others = {
            other: nearest([other.sighting.vectors], look)
            for other in track.met
            if other.sighting is not None
            and other.sighting.whole
            and other.infrared == infrared
            and (other.someone.name is None or other.someone.name != track.someone.name)
        }
        likest = max(others, key=others.__getitem__, default=None)
        if track.looks and likest and others[likest] > nearest(track.looks, look):
            self._doubt(track, likest, moment)
            return False
        track.sure = moment
        track.strange.clear()
        track.infrared = infrared
        if whole:
            track.looks.append(look)
            self._changed(track.someone)
        self._go_on(track.camera, moment)
        return True

    def _doubt(self, track: Track, other: Track, moment: datetime) -> None:
        """Take in that a track looks like a neighbour. That says little while
        the neighbour is in the picture: the two may lie side by side. When it
        is not, the tracker's number is on another now. On the neighbour, when
        that was lost before the track first looked so and the track came where
        it was lost. Then the two change numbers: the tracker often finds the
        first again under the neighbour's. Otherwise on somebody else, whom a
        new track follows."""
        track.strange.append(moment)
        there = max(
            one.last for one in other.someone.tracks if one.camera == track.camera
        )
        numbered = self._cameras[track.camera].numbered
        if (
            sum(seen > there for seen in track.strange) < MOVED
            or numbered.get(track.number) is not track
        ):
            return
        moved = took_over(track, other, track.strange[0])
        logger.info(
            "Number %d on camera %s went to %s",
            track.number,
            track.camera,
            f"the individual of number {other.number}" if moved else "another",
        )
        if moved:
            self._exchange(track, other)
            other.last = max(other.last, moment)
        else:
            del numbered[track.number]
            _since(track, track.strange[0])
            self._apart(track)

    def _exchange(self, track: Track, other: Track) -> None:
        """Give each the other's number, and the other where the first was since
        that was seen to be another."""
        other.places.extend(_since(track, track.strange[0]))
        track.number, other.number = other.number, track.number
        for one in track, other:
            self._cameras[one.camera].numbered[one.number] = one
            self._apart(one, track, other)

    def _apart(self, track: Track, *but: Track) -> None:
        """Take back whom a track met since its number was on another."""
        for near, met in list(track.met.items()) if track.strange else ():
            if met.since > track.sure and near not in but:
                del track.met[near], near.met[track]
        track.strange.clear()
        self._changed(track.someone)

    def _go_on(self, camera: str, moment: datetime) -> None:
        """Join the new tracks on a camera with those that were lost where
        they were first seen, while that was not long before `moment`."""
        if not self._recognising:
            return
        tracks = self._cameras[camera].tracks
        for track in tracks:
            lived = (min(track.last, moment) - track.first).total_seconds()
            if track.born is None or not track.looks or lived > self._rules.lost_max:
                continue
            lost = goes_on_with(track, tracks, self._rules)
            if lost is not None and join(lost, track):
                track.born = None
                self._keeper.goes_on(lost)
                self._changed(track.someone)
                logger.info(
                    "Track %d on camera %s goes on where %d was lost",
                    track.number,
                    camera,
                    lost.number,
                )

    # What it is called

    def say(self, track: Track, word: Word) -> None:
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
        self._keeper.withdrawn(word, discard)

    def _everyone(self) -> list[Someone]:
        """The individuals on all cameras, each once."""
        return list(
            dict.fromkeys(
                track.someone
                for camera in self._cameras.values()
                for track in camera.tracks
            )
        )

    def hear(self, names: Names) -> None:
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

    # Who it is

    def who(self, camera: str, known: Known) -> Mapping[Track, Individual] | None:
        """Who a camera's saved tracks are by these named individuals; None when
        that is to be decided anew."""
        here = self._cameras[camera]
        if here.decided is not None:
            by, changes, individuals = here.decided
            if by is known and changes == here.changes:
                return individuals
        return None

    def ask(self, camera: str, known: Known) -> Asking:
        """What it takes to decide who a camera's tracks are. Answering what is
        unanswered can take long, and nothing here changes by it."""
        here = self._cameras[camera]
        # With who was seen beside them on another camera.
        everyone = dict.fromkeys(track.someone for track in here.tracks)
        everyone |= dict.fromkeys(
            other.someone
            for someone in everyone
            for track in someone.tracks
            for other in track.beside
        )
        tracks = [track for someone in everyone for track in someone.tracks]
        return Asking(camera, known, here.changes, tracks, unanswered(tracks, known))

    def decide(
        self, asking: Asking, answers: Mapping[Track, Evidence]
    ) -> Mapping[Track, Individual]:
        """Who a camera's saved tracks are, all of them together."""
        for track, evidence in answers.items():
            track.evidence = evidence
        asked = {
            track.someone: Asked.of(track.someone, asking.known)
            for track in asking.tracks
        }
        for track in asking.tracks:
            asked[track.someone].beside |= {
                asked[other.someone]
                for other, met in track.met.items()
                if other.someone in asked
                and (met.seconds >= TOGETHER or other.last == track.last)
            }
        decide(asked.values())
        for someone, one in asked.items():
            if one.called is None:
                someone.recognised = one.name
        individuals = {
            track: asked[track.someone].individual(self.kind, track, track.sighting.id)
            for track in asking.tracks
            if track.camera == asking.camera and track.sighting is not None
        }
        self._cameras[asking.camera].decided = (
            asking.known,
            asking.changes,
            individuals,
        )
        return individuals


def _since(track: Track, moment: datetime) -> list[tuple[datetime, Place]]:
    """Take out where a track was from a moment on."""
    kept = [place for place in track.places if place[0] < moment]
    taken = list(track.places)[len(kept) :]
    track.places.clear()
    track.places.extend(kept)
    return taken
