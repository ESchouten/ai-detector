"""Working out how cameras hang from the individuals they show."""

import numpy as np
import pytest

from aidetector.individuals.views import (
    FOCAL,
    ROLL,
    TILT,
    TURN,
    in_picture,
    on_floor,
    views,
)
from tests.support.barn import (
    FLOOR,
    LEVEL,
    RATIO,
    SIZE,
    camera,
    met_on,
    shown_on,
    standing,
)

CAMERAS = {
    "a": camera(tilt=35, height=3.5, x=-1, y=-1, turn=35),
    "b": camera(focal=1.4, bend=0.9, tilt=25, roll=-12, x=15, y=0, turn=145),
    "c": camera(focal=1.0, tilt=45, height=4, x=13, y=10, turn=-130),
}


def halves(rows):
    """As `views` measures rows of a middle and size."""
    x, y, size = np.moveaxis(rows.reshape(-1, 3), 1, 0)
    columns = 2 * x - 1, (2 * y - 1) * RATIO, 2 * size * np.sqrt(RATIO)
    return np.stack(columns, 1).reshape(rows.shape)


def straight_on(view, seed=0, junk=0.4):
    """Rows of where a camera shows both ends of things that run along the
    walls or upright, and of some that run any way."""
    random = np.random.default_rng(seed)
    count = 300
    ways = np.eye(3)[random.integers(0, 3, count)]
    any_way = random.normal(size=(count, 3))
    any_way /= np.linalg.norm(any_way, axis=1, keepdims=True)
    ways = np.where(random.random((count, 1)) < junk, any_way, ways)
    middles = random.uniform((0, 0, 0.3), (*FLOOR, 1.5), (count, 3))
    ends = np.stack([middles - ways * 0.3, middles + ways * 0.3], 1)
    rows = np.array(
        [[in_picture(view, end[:2], end[2]) for end in thing] for thing in ends]
    )
    rows += random.normal(0, 0.001, rows.shape)
    return rows[(np.abs(rows) < (1, RATIO)).all((1, 2))].reshape(-1, 4)


def nothing_even(name, view):
    return np.empty((0, 4))


def test_a_place_is_where_the_picture_shows_it():
    """The web application puts them on the map with the same sums: see
    `barn-map.test.ts`."""
    view = camera(focal=1.2, bend=0.8, tilt=30, roll=10, height=3, x=2, y=5, turn=40)
    points = np.array([[0.0, 0.0], [0.5, 0.3], [-0.6, -0.1]])

    places, _ = on_floor(view, points, 0.8)

    assert places == pytest.approx(
        np.array([[4.919, 7.449], [2.919, 7.894], [6.429, 5.579]]), abs=1e-3
    )
    assert in_picture(view, places, 0.8) == pytest.approx(points)


def test_a_camera_shows_nothing_of_what_is_behind_it():
    view = camera(tilt=30, x=5, y=5, turn=0)

    assert np.isnan(in_picture(view, np.array([[0.0, 5.0]]), LEVEL)).all()


@pytest.mark.parametrize("seed", range(3))
def test_cameras_are_found_where_they_hang(seed):
    cows = standing(300, seed)
    pairs = ("a", "b"), ("b", "c")

    found = views(
        {name: halves(shown_on(view, cows, seed)) for name, view in CAMERAS.items()},
        {
            (one, other): halves(met_on(CAMERAS[one], CAMERAS[other], cows, seed))
            for one, other in pairs
        },
        dict.fromkeys(CAMERAS, np.empty((0, 4))),
        nothing_even,
        SIZE,
    )

    # Where the first hangs says nothing: what counts is how others hang to it.
    middle = np.array([[7.0, 4.5]])
    for one, other in (("a", "b"), ("b", "c"), ("a", "c")):
        true, away = (
            np.hypot(*(cameras[other][5:7] - cameras[one][5:7]))
            for cameras in (CAMERAS, found)
        )
        assert away == pytest.approx(true, 0.07)
        there, _ = on_floor(
            found[other], in_picture(CAMERAS[other], middle, LEVEL), LEVEL
        )
        here, _ = on_floor(found[one], in_picture(CAMERAS[one], middle, LEVEL), LEVEL)
        assert there == pytest.approx(here, abs=0.3)


@pytest.mark.parametrize("seed", range(3))
def test_what_is_straight_in_a_barn_says_how_a_camera_looks(seed):
    cameras = {
        "a": camera(
            focal=0.95, bend=1.1, tilt=45, roll=5, height=3.5, x=-1, y=-1, turn=35
        ),
        "b": camera(focal=1.4, bend=0.9, tilt=20, roll=-25, x=15, y=0, turn=145),
    }
    cows = standing(300, seed)

    found = views(
        {name: halves(shown_on(view, cows, seed)) for name, view in cameras.items()},
        {("a", "b"): halves(met_on(*cameras.values(), cows, seed))},
        {name: straight_on(view, seed) for name, view in cameras.items()},
        nothing_even,
        SIZE,
    )

    turns = []
    for name, view in cameras.items():
        assert np.exp(found[name][FOCAL]) == pytest.approx(np.exp(view[FOCAL]), 0.07)
        assert np.degrees(found[name][[TILT, ROLL]]) == pytest.approx(
            np.degrees(view[[TILT, ROLL]]), abs=1.5
        )
        turns.append(np.degrees(found[name][TURN] - view[TURN]))
    # The walls run along x and y, whichever is which.
    assert turns[1] == pytest.approx(turns[0], abs=1.5)
    assert turns[0] / 90 == pytest.approx(round(turns[0] / 90), abs=0.02)


@pytest.mark.parametrize("seed", range(3))
def test_cameras_straight_above_a_floor_show_it_as_large_as_it_is(seed):
    cameras = {
        "a": camera(focal=0.75, bend=1, tilt=90, height=5, x=2, y=4),
        "b": camera(focal=0.75, bend=1, tilt=87, roll=3, height=5, x=10, y=5, turn=95),
    }
    cows = standing(400, seed)

    found = views(
        {name: halves(shown_on(view, cows, seed)) for name, view in cameras.items()},
        {("a", "b"): halves(met_on(*cameras.values(), cows, seed))},
        {name: straight_on(view, seed) for name, view in cameras.items()},
        nothing_even,
        SIZE,
    )

    for name, view in cameras.items():
        four_metres = view[5:7] + np.array([[-2, 0], [2, 0]])
        there, _ = on_floor(found[name], in_picture(view, four_metres, 0), 0)
        assert np.hypot(*(there[1] - there[0])) == pytest.approx(4, 0.07)


@pytest.mark.parametrize("seed", range(3))
def test_what_repeats_evenly_is_as_far_apart_on_every_camera(seed):
    cameras = {name: CAMERAS[name] for name in ("a", "b")}
    cows = standing(300, seed)
    places = {
        name: halves(shown_on(view, cows, seed)) for name, view in cameras.items()
    }
    # Smaller ones than elsewhere walk before this camera.
    places["b"][:, 2] *= 0.6

    def four_slats(name, view):
        left = np.random.default_rng(seed).uniform((3, 2), (11, 7), (20, 2))
        ends = np.stack([left, left + (0.7, 0)], 1)
        return in_picture(cameras[name], ends, 0.0).reshape(-1, 4)

    found = views(
        places,
        {("a", "b"): halves(met_on(*cameras.values(), cows, seed))},
        {name: straight_on(view, seed) for name, view in cameras.items()},
        four_slats,
        SIZE,
    )

    wide = {}
    for name, view in cameras.items():
        metre = in_picture(view, np.array([[6.5, 4.5], [7.5, 4.5]]), 0.0)
        [left, right], _ = on_floor(found[name], metre, 0.0)
        wide[name] = np.hypot(*(right - left))
    assert wide["a"] == pytest.approx(wide["b"], 0.02)
