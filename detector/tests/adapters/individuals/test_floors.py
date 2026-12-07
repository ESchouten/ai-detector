from datetime import datetime, timedelta

from aidetector.adapters.individuals.floors import Floors
from aidetector.adapters.individuals.records import Given
from aidetector.configuration import CamerasConfig
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12, 0, 0)
RULES = CamerasConfig(**cow()["providers"]["cameras"])
# Two cameras that look at one walkway from its two ends.
NEAR, FAR = "rtsp://near.invalid/stream", "rtsp://far.invalid/stream"
ROBOT = Given(name="412", by="robot")
# Seconds a cow takes to walk the walkway, a step a second.
WALK = 17


def walk(floors, begin, near, far, seconds=WALK):
    """Show both cameras a picture a second while cows walk the walkway, from
    `begin` seconds on: per camera and track, the name it was given and how
    many seconds after `begin` it sets off. The near camera sees a cow go
    from left to right, the far one from right to left and higher up. Which
    tracks took which name."""
    pictures = (
        (NEAR, near, lambda along: (along, 0.5)),
        (
            FAR,
            far,
            lambda along: (1 - along, 0.6),
        ),
    )
    named = {}
    late = max(late for tracks in (near, far) for _, late in tracks.values())
    for second in range(seconds + late):
        now = START + timedelta(seconds=begin + second)
        for source, tracks, where in pictures:
            standing = {
                track: (where(0.1 + 0.05 * (second - late)), given)
                for track, (given, late) in tracks.items()
                if 0 <= second - late < seconds
            }
            named |= floors.watch(source, now, standing)
    return named


def found(floors, cows=13, far=lambda cow: {100 + cow: (None, 0)}):
    """Cows walk the walkway one after the other, seen by both cameras."""
    for one in range(cows):
        assert walk(floors, 30 * one, {one: (None, 0)}, far(one)) == {}
    return 30 * cows


def test_a_track_takes_the_name_of_the_track_it_walks_in_step_with_on_another_camera():
    floors = Floors(RULES, {})
    # Before the cameras have seen enough cows walk, nobody says that the
    # two see the same floor.
    assert walk(floors, 0, {1: (ROBOT, 0)}, {101: (None, 0)}) == {}
    begin = 30 + found(floors)

    assert walk(floors, begin, {50: (ROBOT, 0)}, {150: (None, 0)}) == {
        (FAR, 150): ROBOT
    }
    # And the other way round: whichever of the two has the name.
    assert walk(floors, begin + 30, {51: (None, 0)}, {151: (ROBOT, 0)}) == {
        (NEAR, 51): ROBOT
    }
    # Two that both have a name keep their own.
    other = Given(name="233", by="person")
    assert walk(floors, begin + 60, {52: (ROBOT, 0)}, {152: (other, 0)}) == {}


def test_nobody_takes_a_name_where_two_walk_together():
    floors = Floors(RULES, {})
    begin = found(floors)

    # The far camera sees one cow where the near camera sees two, one named:
    # nobody says which of the two she is.
    assert walk(floors, begin, {50: (ROBOT, 0), 51: (None, 0)}, {150: (None, 0)}) == {}
    # One that walks a few seconds behind her is another.
    assert walk(floors, begin + 30, {52: (ROBOT, 0)}, {152: (None, 5)}) == {}


def test_cameras_whose_cows_only_walk_at_the_same_times_share_no_floor():
    floors = Floors(RULES, {})
    # On the far camera cows walk past one behind the other all the time: a
    # step there is taken as often ten seconds before or after a step on the
    # near camera as together with it.
    begin = found(
        floors,
        far=lambda cow: {1000 * cow + late: (None, late) for late in (0, 10, 20)},
    )

    assert walk(floors, begin, {50: (ROBOT, 0)}, {150: (None, 0)}) == {}


def test_what_is_counted_of_a_shared_floor_is_kept_for_the_next_run():
    floors = Floors(RULES, {})
    begin = found(floors)
    [(first, second, floor)] = floors.kept(START + timedelta(seconds=begin))
    # The two cameras in order, and nothing to keep again until more is
    # counted.
    assert (first, second) == (FAR, NEAR)
    assert floors.kept(START + timedelta(seconds=begin + 120)) == []

    again = Floors(RULES, {first: {second: floor}})
    assert walk(again, begin, {50: (ROBOT, 0)}, {150: (None, 0)}) == {(FAR, 150): ROBOT}

    # Counts for a picture laid out otherwise are counted anew.
    other = RULES.model_copy(update={"columns": 16})
    anew = Floors(other, {first: {second: floor}})
    assert walk(anew, begin, {50: (ROBOT, 0)}, {150: (None, 0)}) == {}
