"""Who the tracks on all cameras are, without a picture, a model or a file."""

from datetime import datetime, timedelta
from itertools import count

import pytest

from aidetector.configuration.individuals import DepartureConfig, VisitConfig
from aidetector.contract.individuals import Given
from aidetector.individuals.names import Names, Word
from aidetector.individuals.naming import answer
from aidetector.individuals.places import ProviderPlace
from aidetector.individuals.scene import FORGOTTEN, Scene, Shown
from aidetector.individuals.scoring import NOTHING, Compared, Gallery, Known
from aidetector.individuals.tracks import Sighting
from tests.individuals.helpers import direction, embedded
from tests.support.individuals import cow

RULES = VisitConfig(**cow()["pictures"]["visit"])
RED, GREEN, BLUE = direction(1, 0, 0), direction(0, 1, 0), direction(0, 0, 1)
# A red one from its other side.
TURNED = direction(1, 0.3, 0)
HERD = Known(
    Compared(
        Gallery.of(
            [
                embedded(name, day, look)
                for day in (1, 2)
                for name, look in (("412", RED), ("233", GREEN), ("87", BLUE))
            ]
        ),
        threshold=0.5,
    )
)
STALL, BARN = "stall", "barn"
LEFT, MIDDLE, RIGHT = (0.1, 0.4, 0.3, 0.6), (0.4, 0.4, 0.6, 0.6), (0.7, 0.4, 0.9, 0.6)


def at(second):
    return datetime(2026, 10, 1, 12) + timedelta(seconds=second)


class Stage:
    """A scene of two cameras, which notes what its keeper is told."""

    def __init__(self, places=(), recognising=True):
        self.scene = Scene(
            "cow", {STALL: places, BARN: ()}, RULES, recognising, keeper=self
        )
        self.told = []
        self._sightings = count(1)

    def goes_on(self, lost):
        self.told.append(("goes on", lost.number))

    def shows_another(self, track):
        self.told.append(("shows another", track.number))

    def withdrawn(self, word, discard):
        self.told.append(("withdrawn", word.name, discard))

    def show(self, seconds, places, camera=STALL):
        """A picture a second of what is where, by the tracker's numbers; the
        tracks of the last."""
        tracks = []
        for second in seconds:
            tracks = self.scene.see(
                camera,
                at(second),
                [
                    Shown(
                        number,
                        "cow",
                        (left, top, right, bottom),
                        ((left, top), (right, top), (right, bottom), (left, bottom)),
                        (left, top),
                    )
                    for number, (left, top, right, bottom) in places.items()
                ],
            )
        return tracks

    def save(self, track, look, second):
        """Its first pictures, that were ready when it was as at `second`."""
        sighting = Sighting(str(next(self._sightings)), look[None], whole=True)
        self.scene.saved(track, sighting, False, at(second))

    def look(self, track, look, *seconds):
        return [
            self.scene.look(track, look[None], False, at(second), True)
            for second in seconds
        ]

    def names(self, known=NOTHING, camera=STALL):
        """What each number on a camera is called."""
        asking = self.scene.ask(camera, known)
        decided = self.scene.decide(asking, answer(asking.unanswered))
        return {one.track_id: one.name for one in decided.values()}


def test_a_number_that_moves_takes_where_it_was_since_along():
    stage = Stage()
    first, second = stage.show(range(5), {1: LEFT, 2: RIGHT})
    stage.save(first, RED, 4)
    stage.save(second, GREEN, 4)
    assert stage.names(HERD) == {1: "412", 2: "233"}

    # The tracker loses the second, and goes on with it under number 1.
    stage.show(range(5, 9), {1: RIGHT})
    assert stage.look(first, GREEN, 6, 7) == [False, False]
    assert (first.number, second.number) == (1, 2)
    assert stage.look(first, GREEN, 8) == [False]
    assert (first.number, second.number) == (2, 1)
    assert stage.scene.track(STALL, 1) is second
    assert stage.names(HERD) == {1: "233", 2: "412"}
    # Only since it first looked otherwise: before that it may have been either.
    assert [moment for moment, _ in first.places] == [at(s) for s in range(6)]
    assert [moment for moment, place in second.places if place == RIGHT] == [
        at(s) for s in (0, 1, 2, 3, 4, 6, 7, 8)
    ]


def test_looks_like_a_neighbour_that_is_there_and_looks_like_itself_say_little():
    stage = Stage()
    first, second = stage.show(range(5), {1: LEFT, 2: MIDDLE})
    stage.save(first, RED, 4)
    stage.save(second, GREEN, 4)
    stage.show(range(5, 20), {1: LEFT, 2: MIDDLE})
    assert not any(stage.look(first, GREEN, *range(5, 20)))
    assert (first.number, second.number) == (1, 2)


@pytest.mark.parametrize("place", [MIDDLE, RIGHT])
def test_a_number_that_moves_to_nobody_that_was_just_lost_starts_anew(place):
    stage = Stage()
    first, second = stage.show(range(5), {1: LEFT, 2: RIGHT})
    stage.save(first, RED, 4)
    stage.save(second, GREEN, 4)
    # It looked like the second before that was lost, or is not where that was.
    beside = {1: RIGHT, 2: RIGHT} if place == RIGHT else {1: MIDDLE}
    stage.show(range(5, 7), beside)
    assert stage.look(first, GREEN, 6) == [False]
    stage.show(range(7, 10), {1: place})
    stage.look(first, GREEN, 7, 8)
    assert stage.names(HERD) == {1: "412", 2: "233"}
    stage.look(first, GREEN, 9)
    assert stage.scene.track(STALL, 1) is None
    assert stage.scene.track(STALL, 2) is second
    # Where the number was since, nobody says.
    assert [moment for moment, _ in first.places] == [at(s) for s in range(6)]
    [new] = stage.show(range(10, 15), {1: place})
    stage.save(new, BLUE, 14)
    assert stage.names(HERD)[1] == "87"


def lost_and_back(stage):
    """One is lost, and soon there is one with a new number in its place."""
    [lost] = stage.show(range(6), {1: LEFT})
    stage.save(lost, RED, 4)
    [new] = stage.show(range(8, 13), {2: LEFT})
    return lost, new


def test_one_that_goes_on_where_another_was_lost_is_the_same():
    stage = Stage()
    lost, new = lost_and_back(stage)
    # Its pictures are worked out late, while the camera goes on.
    stage.show(range(13, 30), {2: LEFT})
    stage.save(new, TURNED, 12)
    assert new.someone is lost.someone
    assert stage.told == [("goes on", 1)]


def test_one_whose_pictures_came_much_later_is_not_taken_for_the_one_lost():
    stage = Stage()
    lost, new = lost_and_back(stage)
    stage.show(range(13, 30), {2: LEFT})
    stage.save(new, TURNED, 29)
    assert new.someone is not lost.someone
    assert stage.told == []


@pytest.mark.parametrize("recognising", [True, False])
def test_one_that_went_without_a_picture_is_nobody_that_was_lost(recognising):
    stage = Stage(recognising=recognising)
    [lost] = stage.show(range(6), {1: LEFT})
    if recognising:
        stage.scene.never_seen(lost)
    [new] = stage.show(range(8, 13), {2: LEFT})
    stage.save(lost, RED, 12)
    stage.save(new, RED, 12)
    assert new.someone is not lost.someone


def test_two_that_are_together_for_a_time_are_two():
    stage = Stage()
    lost, new = lost_and_back(stage)
    stage.save(new, TURNED, 12)
    stage.scene.hear(Names({"1": "412"}))
    assert stage.names() == {1: "412", 2: "412"}
    # The tracker finds the first again, beside the other.
    stage.show(range(13, 23), {1: MIDDLE, 2: LEFT})
    assert new.someone is lost.someone
    stage.show([23], {1: MIDDLE, 2: LEFT})
    assert stage.told[1:] == [("shows another", 2)]
    # The name was said of the first.
    stage.scene.hear(Names({"1": "412"}))
    assert stage.names() == {1: "412", 2: None}


class Robot:
    name = "robot"

    def __init__(self):
        self.outs = []

    def named(self, place, after, until):
        return None

    def serving(self, place, moment):
        return False

    def left(self, place, after):
        return [out for out in self.outs if out[0] > after]

    def identified(self, place, after):
        return None


def test_the_last_word_on_a_track_stands_and_a_persons_above_all():
    robot = Robot()
    departure = DepartureConfig(**cow()["places"]["departure"])
    place = ProviderPlace("Robot 1", robot, departure, (0.2, 0.5))
    stage = Stage([place])
    robot.outs.append((at(4), "412", "refused"))
    stage.show([0], {})
    [track] = stage.show(range(5, 9), {1: LEFT})
    stage.save(track, RED, 8)
    assert stage.names() == {1: "412"}

    # A reader that reads another name on it.
    stage.scene.say(track, Word(Given(name="233", by="ear-tag"), ["1"]))
    assert stage.names() == {1: "233"}
    assert stage.told == [("withdrawn", "412", False)]
    # A person says otherwise, and then takes that back.
    stage.scene.hear(Names({"1": "87"}))
    assert stage.names() == {1: "87"}
    assert stage.told[1:] == [("withdrawn", "233", False)]
    stage.scene.hear(Names())
    assert stage.names() == {1: None}


def test_one_that_gets_a_moved_number_did_not_come_out_of_the_place_then():
    robot = Robot()
    departure = DepartureConfig(**cow()["places"]["departure"])
    stage = Stage([ProviderPlace("Robot 1", robot, departure, (0.2, 0.5))])
    first, second = stage.show(range(5), {1: MIDDLE, 2: RIGHT})
    stage.save(first, RED, 4)
    stage.save(second, GREEN, 4)
    stage.show(range(5, 60), {1: MIDDLE, 2: RIGHT})
    robot.outs.append((at(60), "412", "visit_ended"))
    # The second is lost where the first goes by, and walks past the exit under
    # the first's number.
    stage.show([60], {1: RIGHT})
    stage.show(range(61, 64), {1: LEFT})
    assert stage.look(first, GREEN, 61, 62, 63) == [False] * 3
    assert stage.show(range(64, 80), {1: LEFT}) == [second]
    assert stage.names() == {1: None, 2: None}
    # The name is still there for the one that comes out.
    stage.save(stage.show(range(80, 84), {3: LEFT})[0], BLUE, 83)
    assert stage.names() == {1: None, 2: None, 3: "412"}


def test_who_is_there_is_decided_again_only_when_something_changed():
    stage = Stage()
    first, _ = stage.show(range(5), {1: LEFT, 2: RIGHT})
    stage.save(first, RED, 4)
    assert stage.scene.who(STALL, HERD) is None
    assert stage.names(HERD) == {1: "412"}
    decided = stage.scene.who(STALL, HERD)
    assert decided is not None
    # What is on another camera does not matter to it, nor does where they are.
    [other] = stage.show(range(5), {1: LEFT}, BARN)
    stage.save(other, BLUE, 4)
    stage.show([5], {1: MIDDLE, 2: RIGHT})
    assert stage.scene.who(STALL, HERD) is decided
    # Other named individuals do.
    assert stage.scene.who(STALL, NOTHING) is None

    # What changes while that is being decided counts for the next time.
    asking = stage.scene.ask(STALL, HERD)
    stage.look(first, TURNED, 5)
    stage.scene.decide(asking, answer(asking.unanswered))
    assert stage.scene.who(STALL, HERD) is None


def test_a_track_is_forgotten_a_while_after_it_was_seen():
    stage = Stage()
    first, second = stage.show(range(5), {1: LEFT, 2: RIGHT})
    stage.show(range(5, int(FORGOTTEN), 5), {2: RIGHT})
    stage.scene.forget(STALL, at(FORGOTTEN))
    assert stage.scene.tracks(STALL) == [first, second]
    stage.scene.forget(STALL, at(4 + FORGOTTEN))
    assert stage.scene.tracks(STALL) == [second]
    assert stage.scene.track(STALL, 1) is None
    assert not second.met
