"""Finding the floor two cameras share, and who walks in step on it."""

from datetime import datetime, timedelta
from random import Random

import pytest

from aidetector.adapters.individuals.floors import Floors
from aidetector.adapters.individuals.records import Floor
from aidetector.application.ports import source_key
from aidetector.configuration import CamerasConfig
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12)
RULES = CamerasConfig(**cow()["cameras"])
# Two cameras that look at one walkway from its two ends.
NEAR, FAR = "rtsp://near.invalid/stream", "rtsp://far.invalid/stream"
# Seconds a cow takes to walk the walkway, a step a second.
WALK = 17


def at(second):
    return START + timedelta(seconds=second)


def between(floor=None, rules=RULES):
    kept = {} if floor is None else {source_key(FAR): {source_key(NEAR): floor}}
    return Floors(rules, (NEAR, FAR), kept)


def walk(floors, begin, near, far, seconds=WALK):
    """Show both cameras a picture a second while cows walk the walkway, from
    `begin` seconds on: per camera and track, how many seconds later it sets
    off. The near camera sees a cow go from left to right, the far one from
    right to left and higher up. Which tracks walked in step."""
    pictures = (
        (NEAR, near, lambda along: (along, 0.5)),
        (FAR, far, lambda along: (1 - along, 0.6)),
    )
    walked = set()
    for second in range(seconds + max((*near.values(), *far.values()))):
        for source, tracks, where in pictures:
            standing = {
                track: where(0.1 + 0.05 * (second - late))
                for track, late in tracks.items()
                if 0 <= second - late < seconds
            }
            for pair in floors.watch(source, at(begin + second), standing):
                walked.add(frozenset(pair))
    return walked


def found(floors, cows=14, far=lambda cow: {f"far {cow}": 0}):
    """Cows walk the walkway one after the other, seen by both cameras; when
    the last has gone."""
    for one in range(cows):
        walk(floors, 30 * one, {f"near {one}": 0}, far(one))
    return 30 * cows


def both(near, far):
    return {frozenset((near, far))}


def test_two_tracks_that_walk_in_step_on_the_floor_both_cameras_see_are_one():
    floors = between()
    # Before the cameras have seen enough cows walk, nobody says that the
    # two see the same floor.
    assert walk(floors, 0, {"a": 0}, {"b": 0}) == set()
    begin = 30 + found(floors)
    assert walk(floors, begin, {"c": 0}, {"d": 0}) == both("c", "d")


def test_nobody_says_who_walks_with_whom_where_two_walk_together():
    floors = between()
    begin = found(floors)
    # The far camera sees one cow where the near camera sees two.
    assert walk(floors, begin, {"a": 0, "b": 0}, {"c": 0}) == set()
    # One that walks a few seconds behind her is another.
    assert walk(floors, begin + 30, {"d": 0}, {"e": 5}) == set()


def test_cameras_whose_cows_only_walk_at_the_same_times_share_no_floor():
    floors = between()
    # On the far camera cows walk past one behind the other all the time: a
    # step there is taken as often ten seconds before or after a step on the
    # near camera as together with it.
    begin = found(
        floors,
        far=lambda cow: {f"far {cow} {late}": late for late in (0, 10, 20)},
    )
    assert walk(floors, begin, {"a": 0}, {"b": 0}) == set()


def test_what_is_counted_is_kept_for_the_next_run():
    floors = between()
    begin = found(floors)
    [(first, second, floor)] = floors.changes(at(begin))
    # By their hashed names: a camera's address can hold its password.
    assert (first, second) == (source_key(FAR), source_key(NEAR))
    # Nothing to keep again until more is counted.
    assert floors.changes(at(begin + 120)) == []
    assert floors.changes() == []

    kept = Floor.model_validate_json(floor.model_dump_json())
    assert walk(between(kept), begin, {"a": 0}, {"b": 0}) == both("a", "b")


@pytest.mark.parametrize("columns, rows", [(16, 24), (24, 32)])
def test_a_picture_laid_out_otherwise_is_counted_anew(columns, rows):
    floors = between()
    begin = found(floors)
    [(_, _, floor)] = floors.changes()
    other = RULES.model_copy(update={"columns": columns, "rows": rows})
    anew = between(floor, other)
    assert walk(anew, begin, {"a": 0}, {"b": 0}, seconds=3) == set()
    [(_, _, counted)] = anew.changes()
    assert sum(counted.first) == sum(counted.second) == 2


def test_only_new_steps_count_after_a_camera_was_away():
    floors = between()
    begin = found(floors)
    # One step together is not enough, and the pictures stop after it. What
    # comes after is not the second half of it.
    for offset in (0, 5, 10):
        assert walk(floors, begin + offset, {"a": 0}, {"b": 0}, seconds=2) == set()
    assert walk(floors, begin + 40, {"c": 0}, {"d": 0}) == both("c", "d")


def test_a_track_that_was_not_seen_for_a_while_did_not_step_there():
    floors = between()
    for source in (NEAR, FAR):
        floors.watch(source, at(0), {"a": (0.25, 0.5)})
    # The near camera loses the track and the far one sends no pictures.
    for second in range(1, 5):
        floors.watch(NEAR, at(second), {})
    for source in (NEAR, FAR):
        floors.watch(source, at(5), {"a": (0.75, 0.5)})
    assert floors.changes() == []
    for source in (NEAR, FAR):
        floors.watch(source, at(6), {"a": (0.8, 0.5)})
    [(_, _, floor)] = floors.changes()
    assert sum(floor.first) == sum(floor.second) == 1


def test_steps_a_while_apart_are_counted_too_when_a_track_has_gone():
    floors = between()
    for second in range(12):
        near = {"a": (0.3 if second == 0 else 0.4, 0.5)} if second < 2 else {}
        floors.watch(NEAR, at(second), near)
        floors.watch(FAR, at(second), {"b": (0.6 if second < 11 else 0.7, 0.5)})
    [(_, _, floor)] = floors.changes()
    assert floor.together == []
    assert [count for _, _, count in floor.apart] == [1]


@pytest.mark.parametrize(
    "together",
    [
        # Ten steps into each cell of two walkways, of which two together
        # with any one cell across: with those beside it they would be enough.
        [(a, b, 2) for a in range(4, 18) for b in range(4, 18) if abs(a - b) <= 1],
        # Eight cells of one camera on only four of the other.
        [(a, a // 2, 5) for a in range(8)],
    ],
    ids=["too few together", "too few cells"],
)
def test_a_floor_takes_enough_steps_together_on_enough_cells(together):
    counts = [10] * (RULES.columns * RULES.rows)
    many = [(a, a, 5) for a in range(8)]
    for steps, shared in ((together, False), (many, True)):
        floors = between(
            Floor(
                columns=RULES.columns,
                rows=RULES.rows,
                first=counts,
                second=counts,
                together=steps,
            )
        )
        # Along the cells of the top row.
        walked = []
        for second, column in enumerate((2.5, 4.5, 6.5)):
            where = {"a": (column / RULES.columns, 0.01)}
            floors.watch(NEAR, at(second), where)
            where = {"b": (column / RULES.columns, 0.01)}
            walked += floors.watch(FAR, at(second), where)
        assert bool(walked) == shared


def test_walkways_with_as_much_traffic_that_are_not_the_same_share_no_floor(caplog):
    caplog.set_level("INFO")
    # One cow on each walkway every 30 seconds, that comes at its own time,
    # speed and side, with jitter and 5 % missing boxes at 10 pictures a
    # second.
    random = Random(76)
    floors = between()
    for passage in range(40):
        paths = (
            (NEAR, random.uniform(2, 7), random.uniform(11, 16), random.random() > 0.5),
            (FAR, random.uniform(0, 12), random.uniform(11, 16), random.random() > 0.5),
        )
        for tick in range(300):
            for source, arrival, duration, reverse in paths:
                along = (tick / 10 - arrival) / duration
                visible = {}
                if 0 <= along <= 1 and random.random() >= 0.05:
                    x = 0.1 + 0.8 * (1 - along if reverse else along)
                    y = 0.52 if source == NEAR else 0.69
                    visible[passage] = (
                        x + random.gauss(0, 0.002),
                        y + random.gauss(0, 0.001),
                    )
                moment = at(30 * passage + tick / 10)
                assert floors.watch(source, moment, visible) == []
    assert "the same floor" not in caplog.text
