from datetime import datetime, timedelta

from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.configuration import DepartureConfig
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12, 0, 0)
# The left half of the picture is the place.
AREA = ((0, 0), (0.5, 0), (0.5, 1), (0, 1))
INSIDE, OUTSIDE = (0.25, 0.5), (0.75, 0.5)
RULES = DepartureConfig(**cow()["providers"]["departure"])


def at(second):
    return START + timedelta(seconds=second)


class Robot:
    """A provider that names whoever it was told, at the seconds it was told."""

    def __init__(self, named=(), visits=()):
        self.said = [(at(second), name) for second, name in named]
        self.visits = [(at(start), at(end)) for start, end in visits]

    def named(self, place, after, until):
        assert place == "Robot 1"
        names = [name for moment, name in self.said if after < moment <= until]
        return names[-1] if names else None

    def serving(self, place, at):
        return any(start <= at < end for start, end in self.visits)


def walk(place, steps, start=0):
    """Show one picture a second, each with tracks' centres; what left when."""
    left = {}
    for second, centres in enumerate(steps, start):
        for track, name in place.departures(at(second), centres).items():
            left[track] = (second, name)
    return left


def test_a_track_that_stood_in_a_place_and_leaves_it_is_who_the_provider_named():
    place = ProviderPlace("Robot 1", AREA, Robot(named=[(0, "73")]), RULES)
    steps = [{1: INSIDE}] * 5 + [{1: OUTSIDE}] * 3
    # A second outside, so a box that flickers at the edge has not left.
    assert walk(place, steps) == {1: (6, "73")}
    # It left once, however long it stays in view.
    assert walk(place, [{1: OUTSIDE}] * 3, start=8) == {}


def test_a_track_that_only_crossed_a_place_or_never_left_it_has_no_name():
    place = ProviderPlace("Robot 1", AREA, Robot(named=[(0, "73")]), RULES)
    crossing = [{1: OUTSIDE}, {1: INSIDE}, {1: OUTSIDE}, {1: OUTSIDE}, {1: OUTSIDE}]
    assert walk(place, crossing) == {}
    flicker = [{2: INSIDE}] * 4 + [{2: OUTSIDE}] + [{2: INSIDE}] * 4
    assert walk(place, flicker, start=10) == {}


def test_a_track_seen_again_after_a_while_was_not_inside_all_that_time():
    place = ProviderPlace("Robot 1", AREA, Robot(named=[(0, "73")]), RULES)
    place.departures(at(0), {1: INSIDE})
    place.departures(at(20), {1: INSIDE})
    assert walk(place, [{1: OUTSIDE}] * 3, start=21) == {}


def test_each_word_of_the_provider_names_one_track():
    robot = Robot(named=[(0, "73"), (20, "412")])
    place = ProviderPlace("Robot 1", AREA, robot, RULES)
    assert walk(place, [{1: INSIDE}] * 5 + [{1: OUTSIDE}] * 3) == {1: (6, "73")}
    # Nobody was named since, so the next to leave is not 73 too.
    assert walk(place, [{2: INSIDE}] * 5 + [{2: OUTSIDE}] * 3, start=8) == {}
    assert walk(place, [{3: INSIDE}] * 5 + [{3: OUTSIDE}] * 3, start=21) == {
        3: (27, "412")
    }


def test_who_is_named_as_a_track_leaves_is_the_next_one_coming_in():
    # 412 is read at the very second 73 was last seen inside.
    robot = Robot(named=[(0, "73"), (4, "412")])
    place = ProviderPlace("Robot 1", AREA, robot, RULES)
    assert walk(place, [{1: INSIDE}] * 5 + [{1: OUTSIDE}] * 3) == {1: (6, "73")}


def test_a_word_from_long_before_names_nobody():
    place = ProviderPlace("Robot 1", AREA, Robot(named=[(0, "73")]), RULES)
    steps = [{1: INSIDE}] * 5 + [{1: OUTSIDE}] * 3
    assert walk(place, steps, start=16 * 60) == {}


def test_a_track_that_leaves_while_another_stays_inside_longer_stood_in_front():
    place = ProviderPlace("Robot 1", AREA, Robot(named=[(0, "73")]), RULES)
    steps = (
        [{1: INSIDE}] * 3
        + [{1: INSIDE, 2: INSIDE}] * 3
        + [{1: INSIDE, 2: OUTSIDE}] * 3
        + [{1: OUTSIDE}] * 3
    )
    # Track 2 leaves first and unnamed; the name is still there for track 1.
    assert walk(place, steps) == {1: (10, "73")}


def test_a_track_that_leaves_while_the_place_is_busy_only_walked_past():
    robot = Robot(named=[(0, "73")], visits=[(1, 30)])
    place = ProviderPlace("Robot 1", AREA, robot, RULES)
    assert walk(place, [{2: INSIDE}] * 5 + [{2: OUTSIDE}] * 3, start=5) == {}
    # The one that leaves after the visit is who was named.
    assert walk(place, [{1: INSIDE}] * 5 + [{1: OUTSIDE}] * 3, start=28) == {
        1: (34, "73")
    }
