from datetime import datetime, timedelta

from aidetector.configuration.individuals import DepartureConfig, FindingConfig
from aidetector.contract.individuals import Finding, LetOut
from aidetector.individuals.exits import ExitFinder
from aidetector.individuals.places import ProviderPlace
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12, 0, 0)
DEPARTURE = DepartureConfig(**cow()["places"]["departure"])
# After ten let-outs instead of the preset's, for fewer minutes to walk through.
FINDING = FindingConfig(**cow()["places"]["finding"] | {"let_out_min": 10})
# Where the robot's gate is in the picture, and a walkway far from it.
GATE, WALKWAY = (0.45, 0.4), (0.8, 0.8)


def at(second):
    return START + timedelta(seconds=second)


def box(point, size=0.2):
    x, y = point
    return (x - size / 2, y - size / 2, x + size / 2, y + size / 2)


class Robot:
    """A provider whose one place lets a cow out half a minute into every
    minute and identifies the next twenty seconds later."""

    name = "robot"

    def __init__(self):
        self.now = START

    def named(self, place, after, until):
        return None

    def serving(self, place, at):
        return False

    def left(self, place, after):
        minute = int((max(after, START) - START).total_seconds() // 60)
        outs = [
            (at(60 * visit + 30), str(visit), "visit_ended")
            for visit in range(minute - 1, 90)
        ]
        return [out for out in outs if max(after, START) < out[0] <= self.now]

    def identified(self, place, after):
        return next(
            moment for visit in range(90) if (moment := at(60 * visit + 50)) > after
        )


def minute(visit, out=GATE, other=None):
    """The boxes in each second of a minute: the cow the robot lets out is
    first seen at `out` a second later and followed for six seconds, and
    another walks past at `other` ten seconds before the robot lets her out."""
    boxes = [{} for _ in range(60)]
    for second in range(31, 37):
        if out is not None:
            boxes[second][visit] = box(out)
    for second in range(20, 26):
        if other is not None:
            boxes[second][1000 + visit] = box(other)
    return boxes


def watch(places, minutes, start=0):
    """Show the places a picture a second; who was named when, by track."""
    named = {}
    for visit, boxes in enumerate(minutes, start):
        for second, shown in enumerate(boxes):
            now = at(60 * visit + second)
            outlines = {
                track: ((left, top), (right, top), (right, bottom), (left, bottom))
                for track, (left, top, right, bottom) in shown.items()
            }
            for place in places:
                place.provider.now = now
                words, _ = place.departures(now, shown, outlines)
                for track, word in words.items():
                    named[track] = (60 * visit + second, word.name)
    return named


def unmarked(kept=None):
    provider = Robot()
    saved = (kept or {}).get("Robot 1")
    finder = ExitFinder("Robot 1", provider, FINDING, DEPARTURE.early_max, saved)
    return [ProviderPlace("Robot 1", provider, DEPARTURE, None, finder)]


def test_a_place_nobody_marked_finds_where_its_cows_come_out_and_names_them():
    places = unmarked()
    # Twelve cows are let out and first seen at the gate, unnamed: the exit
    # is found once they are first seen there often enough against the rest
    # of the time, after the eleventh, and counts once it is found there
    # again after the twelfth. The next cow the place lets out, first seen
    # there, is the one.
    assert watch(places, [minute(visit) for visit in range(13)]) == {
        12: (60 * 12 + 33, "12")
    }
    [place] = places
    assert place.name == "Robot 1"
    # The middle of the cells around the gate.
    assert place.exit == (14.5 / 32, 9.5 / 24)
    assert place.finding.exit == place.exit


def test_tally_starts_once_an_auto_found_exit_is_discovered():
    places = unmarked()
    watch(places, [minute(visit) for visit in range(16)])
    [place] = places
    assert place.exit == (14.5 / 32, 9.5 / 24)
    # Visits 0..11 happened during search and must not count against the tally;
    # visits 12..15 were all named after discovery.
    assert place.tally() == (4, 4)


def test_an_exit_is_found_where_cows_walk_off_that_were_followed_in_the_place():
    places = unmarked()
    stall = box((0.1, 0.4))
    minutes = [
        [{visit: stall} for _ in range(31)] + minute(visit)[31:] for visit in range(13)
    ]
    assert watch(places, minutes) == {12: (60 * 12 + 33, "12")}
    [place] = places
    assert place.exit == (14.5 / 32, 9.5 / 24)


def test_an_exit_is_found_where_cows_first_seen_in_different_spots_all_pass():
    places = unmarked()
    # One by one they are first seen somewhere else, a second before the gate.
    spots = [(0.45, 0.1), (0.75, 0.4), (0.45, 0.7), (0.15, 0.4)]
    minutes = [minute(visit) for visit in range(13)]
    for visit, boxes in enumerate(minutes):
        boxes[30] = {visit: box(spots[visit % 4])}
    assert watch(places, minutes) == {12: (60 * 12 + 33, "12")}
    [place] = places
    assert place.exit == (14.5 / 32, 9.5 / 24)


def test_a_cow_counts_at_the_gate_from_when_she_comes_to_it():
    places = unmarked()
    # First seen elsewhere before the robot may be letting her out, and at the
    # gate from five seconds before it says so.
    minutes = [minute(visit) for visit in range(13)]
    for visit, boxes in enumerate(minutes):
        for second in range(23, 31):
            boxes[second] = {visit: box(WALKWAY if second < 25 else GATE)}
    watch(places, minutes)
    [place] = places
    assert place.exit == (14.5 / 32, 9.5 / 24)


def test_no_exit_is_found_before_a_place_has_let_out_enough():
    places = unmarked()
    watch(places, [minute(visit) for visit in range(10)])
    [place] = places
    assert place.exit is None and len(place.finding.let_outs) == 9
    assert place.finding.seen is None


def test_an_exit_found_once_does_not_count_until_it_is_found_there_again():
    places = unmarked()
    watch(places, [minute(visit) for visit in range(12)])
    [place] = places
    assert place.exit is None
    assert (place.finding.seen, place.finding.times) == ((14.5 / 32, 9.5 / 24), 1)
    watch(places, [minute(12)], start=12)
    assert place.exit == (14.5 / 32, 9.5 / 24)


def test_an_exit_found_elsewhere_than_the_time_before_starts_again_from_there():
    places = unmarked()
    watch(places, [minute(visit) for visit in range(12)])
    [place] = places
    elsewhere = place.finding.model_copy(update={"seen": (0.8, 0.8)})
    places = unmarked(kept={"Robot 1": elsewhere})
    watch(places, [minute(12), minute(13)], start=12)
    [place] = places
    assert place.exit is None
    assert (place.finding.seen, place.finding.times) == ((14.5 / 32, 9.5 / 24), 1)


def test_no_exit_is_found_where_cows_are_first_seen_as_often_at_other_times():
    places = unmarked()
    watch(places, [minute(visit, other=GATE) for visit in range(12)])
    [place] = places
    assert place.exit is None and len(place.finding.let_outs) == 11


def test_no_exit_is_found_where_fewer_than_half_of_the_cows_are_first_seen():
    places = unmarked()
    spots = [GATE if visit % 3 == 0 else None for visit in range(24)]
    watch(places, [minute(visit, out) for visit, out in enumerate(spots)])
    [place] = places
    assert place.exit is None and len(place.finding.let_outs) == 23


def test_a_walkway_where_cows_pass_all_the_time_is_not_the_exit():
    places = unmarked()
    watch(places, [minute(visit, other=WALKWAY) for visit in range(13)])
    [place] = places
    assert place.exit == (14.5 / 32, 9.5 / 24)


def test_the_cows_in_view_as_the_pictures_start_are_not_first_seen_there():
    places = unmarked()
    standing = {900: box(WALKWAY)}
    minutes = [
        [{**shown, **standing} for shown in minute(visit)] for visit in range(11)
    ]
    watch(places, minutes)
    [place] = places
    cell = 19 * 32 + 25
    assert not any(
        cell in let_out.inside or cell in let_out.outside
        for let_out in place.finding.let_outs
    )


def test_an_exit_shows_in_the_last_cows_let_out_after_a_night_that_showed_none():
    places = unmarked()
    # Forty cows are let out that the camera does not see come out, as in the
    # dark, and then cows it sees: half of the last thirty are after fifteen,
    # and again after the next.
    night = [minute(visit, out=None) for visit in range(40)]
    day = [minute(visit) for visit in range(40, 57)]
    assert watch(places, night + day) == {56: (60 * 56 + 33, "56")}
    [place] = places
    assert place.exit == (14.5 / 32, 9.5 / 24)


def test_what_each_let_out_counted_is_kept_for_the_last_of_them():
    places = unmarked()
    watch(places, [minute(visit, out=None) for visit in range(40)])
    [place] = places
    assert len(place.finding.let_outs) == 30
    watch(places, [minute(40), minute(41)], start=40)
    around = [row * 32 + column for row in (8, 9, 10) for column in (13, 14, 15)]
    last = place.finding.let_outs[-1]
    assert last.hits == around and last.inside == dict.fromkeys(around, 1)


def test_what_was_counted_goes_on_in_the_next_run_and_a_found_exit_is_kept():
    first = unmarked()
    watch(first, [minute(visit) for visit in range(6)])
    [place] = first
    kept = place.finding
    assert len(kept.let_outs) == 5 and kept.exit is None

    second = unmarked(kept={"Robot 1": kept})
    watch(second, [minute(visit) for visit in range(6, 16)], start=6)
    [place] = second
    assert place.exit == (14.5 / 32, 9.5 / 24)

    third = unmarked(kept={"Robot 1": place.finding})
    [place] = third
    assert place.exit == (14.5 / 32, 9.5 / 24)
    assert watch(third, [minute(16)], start=16) == {16: (60 * 16 + 33, "16")}


def test_an_exit_moves_once_it_is_found_elsewhere_and_not_before():
    def found(before, minutes):
        kept = Finding(columns=32, rows=24, exit=before)
        places = unmarked(kept={"Robot 1": kept})
        watch(places, minutes)
        return places[0].exit

    beside, close = (0.55, 0.45), (0.47, 0.42)
    seen = [minute(visit) for visit in range(13)]
    assert found(beside, seen[:12]) == beside
    assert found(beside, seen) == (14.5 / 32, 9.5 / 24)
    # Not for a cell more or less, nor while nobody is seen coming out.
    assert found(close, seen) == close
    assert found(beside, [minute(visit, out=None) for visit in range(40)]) == beside


def test_what_was_counted_on_another_grid_is_counted_anew():
    kept = Finding(columns=4, rows=3, exit=GATE, let_outs=[LetOut(hits=[5])] * 40)
    [place] = unmarked(kept={"Robot 1": kept})
    assert place.finding.let_outs == [] and place.exit == GATE


def test_no_exit_is_found_between_two_spots_where_cows_are_first_seen():
    places = unmarked()
    both = []
    for visit in range(14):
        other = box((0.2, 0.8))
        both.append(
            [shown and {**shown, 900 + visit: other} for shown in minute(visit)]
        )
    watch(places, both)
    [place] = places
    assert place.exit is None and place.finding.seen is None
