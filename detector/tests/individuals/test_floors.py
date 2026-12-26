"""Finding the floor two cameras share, and who is who on it."""

from datetime import datetime, timedelta
from random import Random

import numpy as np
import pytest

from aidetector.configuration.individuals import FloorConfig
from aidetector.individuals.floors import Floors, Found, fitted
from aidetector.individuals.tracks import Track
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12)
RULES = FloorConfig(**cow()["floor"])
# Two cameras that look at one floor from its two ends.
NEAR, FAR = "near", "far"
# Seconds between two pictures, and in the time after which a floor is looked
# for.
PICTURE = 4
LOOKING = 640


def between(floor=None):
    kept = {} if floor is None else {FAR: {NEAR: floor}}
    return Floors(RULES, (NEAR, FAR), kept)


def as_seen(place):
    """Where the near camera sees what is at a place."""
    return place


def from_there(place):
    """Where the far camera sees it: what is left is right, and what is close
    by is far away and small."""
    x, y = place[0] - 0.5, place[1] - 0.5
    return 0.5 - x / (1 + y / 2), 0.4 - y / (1 + y / 2) / 2


def known():
    """That floor, as it is kept."""
    near = np.array([(x / 4, y / 4) for x in range(5) for y in range(5)])
    far = np.array([from_there(place) for place in near])
    return np.stack([fitted(far, near), fitted(near, far)]).ravel().tolist()


def box(place, side=0.12):
    x, y = place
    return x - side / 2, y - side / 2, x + side / 2, y + side / 2


class Cow:
    """One that rests somewhere for a time and then walks to somewhere else."""

    def __init__(self, seed):
        self._random = Random(seed)
        self.coat = np.random.default_rng(seed).normal(size=32)
        self.place = self._goal = self._somewhere()
        self._rests = self._random.uniform(0, 100)

    def _somewhere(self):
        return self._random.uniform(0.1, 0.9), self._random.uniform(0.1, 0.9)

    def goes_on(self):
        self._rests -= PICTURE
        if self._rests < 0:
            x, y = (goal - at for goal, at in zip(self._goal, self.place, strict=True))
            step = min(1, 0.1 / max(np.hypot(x, y), 1e-9))
            self.place = self.place[0] + step * x, self.place[1] + step * y
            if step == 1:
                self._goal = self._somewhere()
                self._rests = self._random.uniform(20, 100)


class Barn:
    """What two cameras see of cows, whom each shows under its own number."""

    def __init__(self, floors, cows=14, seed=0, far=from_there, strangers=False):
        self.floors = floors
        self.here = [Cow(100 * seed + number) for number in range(cows)]
        self.there = (
            [Cow(100 * seed + 50 + number) for number in range(cows)]
            if strangers
            else self.here
        )
        self.far = far
        self.second = 0
        self.kept = []

    def tracks(self):
        """New ones for all cows, as after a while out of sight."""
        random = np.random.default_rng(self.second)
        tracks = []
        for camera, cows in ((NEAR, self.here), (FAR, self.there)):
            # What a camera shows of every cow has its own light in it.
            light = np.random.default_rng(len(camera)).normal(size=32)
            for number, cow_ in enumerate(cows):
                track = Track(camera, number, "cow", START)
                look = cow_.coat + 2 * light + random.normal(size=32) / 2
                track.looks.append((look / np.linalg.norm(look))[None])
                tracks.append(track)
        return tracks[: len(self.here)], tracks[len(self.here) :]

    def show(self, near, far):
        """A picture on both cameras; who is held to be whom."""
        moment = START + timedelta(seconds=self.second)
        self.second += PICTURE
        same = [
            pair
            for camera, standing in ((NEAR, near), (FAR, far))
            for pair in self.floors.watch(camera, moment, standing)
        ]
        if (due := self.floors.due()) is not None:
            sources, find = due
            self.kept += filter(None, [self.floors.learn(sources, find())])
        return {frozenset(pair) for pair in same}

    def live(self, seconds):
        """Who are held to be the same while the cows go about."""
        near, far = self.tracks()
        same = set()
        for _ in range(seconds // PICTURE):
            for one in {*self.here, *self.there}:
                one.goes_on()
            same |= self.show(
                {
                    track: box(one.place)
                    for track, one in zip(near, self.here, strict=True)
                },
                {
                    track: box(self.far(one.place))
                    for track, one in zip(far, self.there, strict=True)
                },
            )
        numbers = [
            sorted(pair, key=lambda track: track.camera != NEAR) for pair in same
        ]
        return {(one.number, other.number) for one, other in numbers}


@pytest.mark.parametrize("seed", range(3))
def test_the_same_cow_on_two_cameras_that_see_one_floor_is_one(caplog, seed):
    caplog.set_level("INFO")
    barn = Barn(between(), seed=seed)
    # Nobody says so before the floor is found.
    assert barn.live(LOOKING - 60) == set()
    barn.live(60)
    assert "see the same floor" in caplog.text
    same = barn.live(400)
    assert {one for one, other in same if one == other} == set(range(14))
    assert all(one == other for one, other in same)


@pytest.mark.parametrize("seed", range(3))
def test_cameras_that_show_other_cows_share_no_floor(caplog, seed):
    caplog.set_level("INFO")
    barn = Barn(between(), seed=seed, strangers=True)
    for _ in range(6):
        assert barn.live(LOOKING) == set()
    assert "the same floor" not in caplog.text


def test_no_camera_sees_the_floor_of_another_as_in_a_mirror(caplog):
    caplog.set_level("INFO")
    barn = Barn(between(), far=lambda place: (1 - place[0], place[1]))
    assert barn.live(3 * LOOKING) == set()
    assert "the same floor" not in caplog.text


def test_cows_that_lie_in_three_places_do_not_say_how_a_floor_lies(caplog):
    caplog.set_level("INFO")
    barn = Barn(between())
    for number, one in enumerate(barn.here):
        one.place = [(0.2, 0.2), (0.7, 0.3), (0.4, 0.8)][number % 3]
        one.goes_on = lambda: None
    # Again and again they are lost for a while.
    for _ in range(12):
        assert barn.live(LOOKING // 6) == set()
    assert "the same floor" not in caplog.text


def test_the_floor_is_kept_for_the_next_run():
    barn = Barn(between())
    barn.live(LOOKING)
    # By their hashed names: a camera's address can hold its password.
    [(first, second, floor)] = barn.kept
    assert (first, second) == (FAR, NEAR)
    assert Barn(between(floor)).live(400)


def test_where_two_cameras_showed_the_same_cows_is_known_with_their_floor():
    floors = between()
    barn = Barn(floors)
    assert floors.met() == {}
    barn.live(LOOKING)
    # The far camera is the first of the two: by their addresses.
    [((first, second), rows)] = floors.met().items()
    assert (first, second) == (FAR, NEAR)
    seen = np.array([from_there(place) for place in rows[:, 3:5]])
    assert np.median(np.abs(rows[:, :2] - seen)) < 0.01
    assert floors.places()[NEAR].shape[1] == 3

    # At night there may be too few to say it anew, and a camera can be moved.
    floor = np.array(known()).reshape(2, 3, 3)
    looks = {None: np.zeros(32)}
    for found, left in ((floor, rows.tolist()), (None, None)):
        few = Found(found, (looks, looks), 0, 1, rows[:3])
        floors.learn((FAR, NEAR), few)
        met = floors.met().get((FAR, NEAR))
        assert (None if met is None else met.tolist()) == left


def test_a_floor_that_is_known_stays_while_there_is_nobody_to_find_it_by():
    floors = between(known())
    Barn(floors, cows=3, strangers=True).live(3 * LOOKING)
    assert Barn(floors, cows=3, seed=1).live(400) == {(0, 0), (1, 1), (2, 2)}


def test_a_floor_that_cameras_no_longer_share_is_forgotten(caplog):
    caplog.set_level("INFO")
    barn = Barn(between(known()), strangers=True)
    for _ in range(6):
        barn.live(LOOKING)
    [(*_, floor)] = barn.kept
    assert floor is None
    assert "no longer see one floor" in caplog.text


def test_the_floor_of_a_camera_that_was_turned_is_found_again():
    floors = between(known())
    barn = Barn(floors, far=lambda place: (place[1], 1 - place[0]))
    assert barn.live(300) == set()
    barn.live(2 * LOOKING)
    assert barn.live(400) == {(number, number) for number in range(14)}


# Who stands where, on a floor that is known and without pictures yet.


PLACES = [(0.2 + 0.1 * step, 0.3 + 0.05 * step) for step in range(6)]


def standing(near, far):
    """Who are held to be the same when these go from place to place, each a
    list of places as the near camera would see them."""
    barn = Barn(between(known()), cows=1)
    tracks = [
        {
            Track(camera, number, "cow", START): ways
            for number, ways in enumerate(side, start)
        }
        for camera, side, start in ((NEAR, near, 0), (FAR, far, 10))
    ]
    same = set()
    for step in range(len(PLACES)):
        here, there = (
            {track: box(seen(way[step])) for track, way in side.items() if way[step]}
            for side, seen in zip(tracks, (as_seen, from_there), strict=True)
        )
        same |= barn.show(here, there)
    return {frozenset(track.number for track in pair) for pair in same}


def beside(way, away):
    return [(x, y + away) for x, y in way]


def test_two_that_go_from_place_to_place_together_are_one():
    assert standing([PLACES], [PLACES]) == {frozenset((0, 10))}


def test_one_place_does_not_say_who_is_who():
    assert standing([[PLACES[0]] * 6], [[PLACES[0]] * 6]) == set()


def test_nobody_says_who_is_who_where_the_other_camera_misses_one_of_two():
    # The far camera shows one cow where the near one shows two.
    assert standing([PLACES, beside(PLACES, 0.04)], [PLACES]) == set()
    # Each has her own place where it shows both.
    apart = beside(PLACES, 0.12)
    assert standing([PLACES, apart], [PLACES, apart]) == {
        frozenset((0, 10)),
        frozenset((1, 11)),
    }


def test_one_that_goes_somewhere_else_is_another():
    away = [*PLACES[:2], *beside(PLACES[2:], 0.3)]
    assert standing([PLACES], [away]) == set()
