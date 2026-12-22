"""Finding the floor two cameras share, and who walks together on it."""

from datetime import datetime, timedelta
from random import Random

import numpy as np
import pytest

from aidetector.adapters.individuals.floors import Floors, fitted
from aidetector.application.ports import source_key
from aidetector.configuration import CamerasConfig
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12)
RULES = CamerasConfig(**cow()["cameras"])
# Two cameras that look at one floor from its two ends.
NEAR, FAR = "rtsp://near.invalid/stream", "rtsp://far.invalid/stream"
# Seconds a cow takes to cross the floor.
WALK = 15


def at(second):
    return START + timedelta(seconds=second)


def between(floor=None):
    kept = {} if floor is None else {source_key(FAR): {source_key(NEAR): floor}}
    return Floors(RULES, (NEAR, FAR), kept)


def from_there(place):
    """Where the far camera sees what the near one sees at a place: what is
    left is right, and what is close by is far away and small."""
    x, y = place[0] - 0.5, place[1] - 0.5
    return 0.5 - x / (1 + y / 2), 0.4 - y / (1 + y / 2) / 2


def known():
    """That floor, as it is kept."""
    near = np.array([(x / 4, y / 4) for x in range(5) for y in range(5)])
    far = np.array([from_there(place) for place in near])
    return np.stack([fitted(far, near), fitted(near, far)]).ravel().tolist()


def crossing(random):
    """Where a cow is in each second as she crosses the floor."""
    (x0, x1), (y0, y1) = [(random.random(), random.random()) for _ in "xy"]
    if abs(x1 - x0) < 0.6:
        x0, x1 = random.choice([(0.05, 0.95), (0.95, 0.05)])
    return [
        (x0 + (x1 - x0) * along / WALK, y0 + (y1 - y0) * along / WALK)
        for along in range(WALK)
    ]


def walk(floors, begin, near, far):
    """Show both cameras a picture a second, with who walks where; which
    tracks walked together."""
    walked = set()
    for second in range(WALK):
        for source, tracks in ((NEAR, near), (FAR, far)):
            standing = {track: places[second] for track, places in tracks.items()}
            for pair in floors.watch(source, at(begin + second), standing):
                walked.add(frozenset(pair))
        look(floors)
    return walked


def look(floors):
    """Look for the floor when it is time to; what is kept of it."""
    if (due := floors.due()) is None:
        return None
    sources, find = due
    return floors.learn(sources, find())


def crowd(floors, begin, times, near=lambda place: place, far=from_there, seed=1):
    """Three cows at a time cross the floor that both cameras see."""
    random = Random(seed)
    for time in range(times):
        ways = {f"{begin} {time} {n}": crossing(random) for n in range(3)}
        walk(
            floors,
            begin + 20 * time,
            {track: [near(place) for place in way] for track, way in ways.items()},
            {track: [far(place) for place in way] for track, way in ways.items()},
        )
    return begin + 20 * times


def strangers(floors, begin, times, seed=1):
    """Three cows at a time cross the floor each camera sees, at the same
    times, but not the same cows; which were taken for one another."""
    random = Random(seed)
    walked = set()
    for time in range(times):
        near, far = (
            {f"{begin} {time} {n}": crossing(random) for n in range(3)} for _ in "nf"
        )
        walked |= walk(floors, begin + 20 * time, near, far)
    return walked


def both(near, far):
    return {frozenset((near, far))}


WAY = [(0.1 + 0.055 * second, 0.3 + 0.02 * second) for second in range(WALK)]
THERE = [from_there(place) for place in WAY]


def test_two_tracks_that_walk_together_on_the_floor_both_cameras_see_are_one(caplog):
    caplog.set_level("INFO")
    floors = between()
    # Before the cameras have seen enough cows walk, nobody says that the
    # two see the same floor.
    assert walk(floors, 0, {"a": WAY}, {"b": THERE}) == set()
    begin = crowd(floors, 20, 20)
    assert "see the same floor" in caplog.text
    assert walk(floors, begin, {"c": WAY}, {"d": THERE}) == both("c", "d")


def test_nobody_says_who_walks_with_whom_where_two_walk_side_by_side():
    floors = between()
    begin = crowd(floors, 0, 20)
    beside = [(x, y + 0.03) for x, y in WAY]
    # The far camera sees one cow where the near camera sees two.
    assert walk(floors, begin, {"a": WAY, "b": beside}, {"c": THERE}) == set()
    # One that walks a few steps behind her is another.
    behind = [THERE[0]] * 4 + THERE[:-4]
    assert walk(floors, begin + 30, {"d": WAY}, {"e": behind}) == set()
    # One she only comes past, however close, does not stand in the way.
    past = [WAY[7]] * WALK
    assert walk(floors, begin + 60, {"f": WAY, "g": past}, {"h": THERE}) == both(
        "f", "h"
    )


@pytest.mark.parametrize("seed", range(3))
def test_cameras_whose_cows_only_walk_at_the_same_times_share_no_floor(caplog, seed):
    caplog.set_level("INFO")
    assert strangers(between(), 0, 60, seed) == set()
    assert "the same floor" not in caplog.text


def test_cows_on_one_straight_walkway_say_where_it_lies_too():
    floors = between()
    along = [(x, 0.5) for x, _ in WAY]
    back = [(1 - x, 0.6) for x, _ in WAY]
    for time in range(14):
        walk(floors, 30 * time, {f"near {time}": along}, {f"far {time}": back})
    assert walk(floors, 500, {"a": along}, {"b": back}) == both("a", "b")


def in_strip(random):
    """Where a cow is as she crosses a strip far from both cameras."""
    begin, end = random.choice([(0.6, 0.95), (0.95, 0.6)])
    y = random.uniform(0.05, 0.25)
    return [(begin + (end - begin) * along / WALK, y) for along in range(WALK)]


@pytest.mark.parametrize("seed", range(3))
def test_a_thin_strip_far_away_is_a_floor_two_cameras_share_too(seed):
    random = Random(seed)
    floors = between()
    for time in range(60):
        # Both see one cow cross the strip, but only roughly where, and each
        # sees another elsewhere that sets off in her own time.
        shared = in_strip(random)
        x, y = random.gauss(0, 0.03), random.gauss(0, 0.03)
        roughly = [(there[0] + x, there[1] + y) for there in map(from_there, shared)]
        ways = [
            (source, track, begin, way)
            for source, strip in ((NEAR, shared), (FAR, roughly))
            for track, begin, way in (
                ("strip", 0, strip),
                (time, random.randint(0, 8), crossing(random)),
            )
        ]
        for second in range(WALK + 8):
            for source in (NEAR, FAR):
                standing = {
                    track: way[second - begin]
                    for camera, track, begin, way in ways
                    if camera == source and 0 <= second - begin < WALK
                }
                floors.watch(source, at(30 * time + second), standing)
            look(floors)
    here = in_strip(random)
    there = [from_there(place) for place in here]
    assert walk(floors, 1800, {"a": here}, {"b": there}) == both("a", "b")


def test_the_floor_is_kept_for_the_next_run():
    floors = between()
    random = Random(1)
    kept = []
    for time in range(20):
        way = crossing(random)
        for second, place in enumerate(way):
            for source, where in ((NEAR, place), (FAR, from_there(place))):
                floors.watch(source, at(20 * time + second), {time: where})
        kept += filter(None, [look(floors)])
    # By their hashed names: a camera's address can hold its password.
    [(first, second, floor)] = kept
    assert (first, second) == (source_key(FAR), source_key(NEAR))
    assert walk(between(floor), 0, {"a": WAY}, {"b": THERE}) == both("a", "b")


def test_the_floor_of_a_camera_that_was_turned_is_found_again():
    floors = between()
    begin = crowd(floors, 0, 20)
    assert walk(floors, begin, {"a": WAY}, {"b": THERE}) == both("a", "b")
    begin = crowd(floors, begin + 20, 70, far=lambda place: (place[1], place[0]))
    assert walk(floors, begin, {"c": WAY}, {"d": THERE}) == set()
    turned = [(y, x) for x, y in WAY]
    assert walk(floors, begin + 20, {"e": WAY}, {"f": turned}) == both("e", "f")


def test_a_floor_two_cameras_no_longer_share_goes_when_enough_say_so(caplog):
    caplog.set_level("INFO")
    # Few cows say little about one that is known.
    floors = between(known())
    strangers(floors, 0, 15)
    assert walk(floors, 400, {"a": WAY}, {"b": THERE}) == both("a", "b")
    strangers(floors, 500, 60)
    assert "no longer see the same floor" in caplog.text
    assert walk(floors, 5000, {"c": WAY}, {"d": THERE}) == set()


def test_only_steps_in_a_row_count():
    floors = between()
    begin = crowd(floors, 0, 20)
    # Out of sight for a while after every step: whoever comes back may be
    # another.
    for second, (here, there) in enumerate(zip(WAY, THERE, strict=True)):
        for source, place in ((NEAR, here), (FAR, there)):
            moment = at(begin + 5 * second)
            assert floors.watch(source, moment, {"a": place}) == []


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
        look(floors)
    assert "the same floor" not in caplog.text
