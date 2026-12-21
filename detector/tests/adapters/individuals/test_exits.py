from datetime import datetime, timedelta

from aidetector.adapters.individuals.exits import ExitFinder
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.records import Finding
from aidetector.configuration import DepartureConfig, FindingConfig
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12, 0, 0)
DEPARTURE = DepartureConfig(**cow()["providers"]["departure"])
FINDING = FindingConfig(**cow()["providers"]["finding"])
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

    def __init__(self, names=(("Robot 1", "10.4.1.101"),)):
        self.names = list(names)

    def named(self, place, after, until):
        return None

    def serving(self, place, at):
        return False

    def left(self, place, after):
        minute = int((after - START).total_seconds() // 60)
        outs = [
            (at(60 * visit + 30), str(visit), "visitEnded")
            for visit in range(minute - 1, 90)
        ]
        return [out for out in outs if out[0] > after and out[0] > START]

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
                words, _ = place.departures(now, shown, outlines)
                for track, word in words.items():
                    named[track] = (60 * visit + second, word.name)
    return named


def unmarked(robot=None, kept=None):
    provider = robot or Robot()
    saved = (kept or {}).get("Robot 1")
    if saved is not None and saved.exit is not None:
        return [ProviderPlace("Robot 1", provider, DEPARTURE, saved.exit)]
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
    # What each let-out counted is kept no longer.
    assert place.finding.recent == []


def test_tally_starts_once_an_auto_found_exit_is_discovered():
    class LiveRobot(Robot):
        def __init__(self):
            super().__init__()
            self.now = START

        def left(self, place, after):
            return [out for out in super().left(place, after) if out[0] <= self.now]

    robot = LiveRobot()
    places = unmarked(robot)
    for visit in range(16):
        boxes = minute(visit)
        for second, shown in enumerate(boxes):
            now = at(60 * visit + second)
            robot.now = now
            outlines = {
                track: ((left, top), (right, top), (right, bottom), (left, bottom))
                for track, (left, top, right, bottom) in shown.items()
            }
            for place in places:
                place.departures(now, shown, outlines)
        if visit == 11:
            # Still searching before the 12th window closes.
            [place] = places
            assert place.exit is None
    [place] = places
    assert place.exit == (14.5 / 32, 9.5 / 24)
    # Visits 0..11 happened during search and must not count against the tally;
    # visits 12..15 were all named after discovery.
    assert place.tally() == (4, 4)


def test_no_exit_is_found_before_a_place_has_let_out_enough():
    places = unmarked()
    watch(places, [minute(visit) for visit in range(10)])
    [place] = places
    assert place.exit is None and place.finding.windows == 9
    assert place.finding.seen is None


def test_the_log_says_how_far_finding_an_exit_is(caplog):
    caplog.set_level("INFO")
    watch(unmarked(), [minute(visit) for visit in range(12)])
    # Each time the place has let one out, until its exit counts.
    assert caplog.messages[1] == (
        "Looking for where an individual comes out of Robot 1: it let out 2, "
        "at most 2 of them were first seen at one spot, and a point showed "
        "0 time(s) in a row"
    )
    assert caplog.messages[-1] == (
        "Looking for where an individual comes out of Robot 1: it let out 11, "
        "at most 11 of them were first seen at one spot, and a point showed "
        "1 time(s) in a row"
    )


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
    assert place.exit is None and place.finding.windows == 11


def test_no_exit_is_found_where_fewer_than_half_of_the_cows_are_first_seen():
    places = unmarked()
    spots = [GATE if visit % 3 == 0 else None for visit in range(24)]
    watch(places, [minute(visit, out) for visit, out in enumerate(spots)])
    [place] = places
    assert place.exit is None and place.finding.windows == 23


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
    assert place.finding.inside[cell] == place.finding.outside[cell] == 0


def test_an_exit_shows_in_the_last_cows_let_out_after_a_night_that_showed_none():
    places = unmarked()
    # Thirty cows are let out that the camera does not see come out, as in
    # the dark, and then cows it sees. Of all that was counted fewer than
    # half were first seen at the gate until thirty more are; of the last
    # twenty-two, half are after eleven, and again after the next.
    night = [minute(visit, out=None) for visit in range(30)]
    day = [minute(visit) for visit in range(30, 43)]
    assert watch(places, night + day) == {42: (60 * 42 + 33, "42")}
    [place] = places
    assert place.exit == (14.5 / 32, 9.5 / 24)


def test_no_exit_shows_in_fewer_of_the_last_cows_let_out_than_asked():
    places = unmarked()
    # Cows are first seen at the gate at other times too while twelve are
    # let out, and only as they are let out for the next twelve: those
    # twelve alone would show an exit, but twenty are asked.
    busy = [minute(visit, other=GATE) for visit in range(12)]
    watch(places, busy + [minute(visit) for visit in range(12, 24)])
    [place] = places
    assert place.exit is None and place.finding.seen is None


def test_what_each_let_out_counted_is_kept_for_the_last_of_them():
    places = unmarked()
    watch(places, [minute(visit, out=None) for visit in range(70)])
    [place] = places
    assert place.finding.windows == 69
    assert [counted.windows for counted in place.finding.recent] == [1] * 60
    watch(places, [minute(70), minute(71)], start=70)
    around = {row * 32 + column: 1 for row in (8, 9, 10) for column in (13, 14, 15)}
    assert place.finding.recent[-1].hits == around
    assert place.finding.recent[-1].inside == around


def test_what_was_counted_goes_on_in_the_next_run_and_a_found_exit_is_kept():
    first = unmarked()
    watch(first, [minute(visit) for visit in range(6)])
    [place] = first
    kept = place.finding
    assert kept.windows == 5 and kept.exit is None

    second = unmarked(kept={"Robot 1": kept})
    watch(second, [minute(visit) for visit in range(6, 16)], start=6)
    [place] = second
    assert place.exit == (14.5 / 32, 9.5 / 24)

    third = unmarked(kept={"Robot 1": place.finding})
    [place] = third
    assert place.exit == (14.5 / 32, 9.5 / 24)
    assert watch(third, [minute(16)], start=16) == {16: (60 * 16 + 33, "16")}


def test_what_was_counted_on_another_grid_is_counted_anew():
    places = unmarked(kept={"Robot 1": Finding(windows=40, hits=[40] * 12)})
    [place] = places
    assert place.finding.windows == 0


def test_exit_finder_logs_slow_down_when_nothing_shows(caplog):
    caplog.set_level("INFO")
    watch(unmarked(), [minute(visit, out=None) for visit in range(70)])
    looking = [m for m in caplog.messages if m.startswith("Looking for where")]
    # Logs each of the first let_out_min (10), then every 10 up to recent_max
    # (60), then every 60 — far fewer than one line per let-out.
    assert len(looking) == 15
    assert "it let out 10," in looking[9]
    assert "it let out 20," in looking[10]
    assert "it let out 60," in looking[14]


def test_disconnected_qualifying_clusters_abstain_instead_of_taking_midpoint():
    from aidetector.adapters.individuals.exits import _exit

    cells = FINDING.columns * FINDING.rows
    counts = Finding(
        windows=20,
        hits=[0] * cells,
        inside=[0] * cells,
        outside=[0] * cells,
        seconds_inside=100.0,
        seconds_outside=1000.0,
    )
    # Two far-apart qualifying cells must not place an exit in empty space between them.
    left_cell = 4 * FINDING.columns + 4
    right_cell = 18 * FINDING.columns + 26
    for cell in (left_cell, right_cell):
        counts.hits[cell] = 15
        counts.inside[cell] = 15
    assert _exit(counts, FINDING) is None

    # A single 8-connected cluster (including diagonal neighbours) still yields its midpoint.
    counts.hits[right_cell] = counts.inside[right_cell] = 0
    diag_cell = 5 * FINDING.columns + 5
    counts.hits[diag_cell] = 15
    counts.inside[diag_cell] = 15
    assert _exit(counts, FINDING) == (5.0 / FINDING.columns, 5.0 / FINDING.rows)
