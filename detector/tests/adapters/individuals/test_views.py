"""Working out how cameras hang from the individuals they show."""

import numpy as np
import pytest

from aidetector.adapters.individuals.views import in_picture, on_floor, views
from tests.support.barn import LEVEL, RATIO, SIZE, camera, met_on, shown_on, standing

CAMERAS = {
    "a": camera(tilt=35, height=3.5, x=-1, y=-1, turn=35),
    "b": camera(focal=1.4, bend=-0.3, tilt=25, roll=-12, x=15, y=0, turn=145),
    "c": camera(focal=1.0, tilt=45, height=4, x=13, y=10, turn=-130),
}


def halves(rows):
    """As `views` measures rows of a middle and size."""
    x, y, size = np.moveaxis(rows.reshape(-1, 3), 1, 0)
    columns = 2 * x - 1, (2 * y - 1) * RATIO, 2 * size * np.sqrt(RATIO)
    return np.stack(columns, 1).reshape(rows.shape)


def test_a_place_is_where_the_picture_shows_it():
    """The web application puts them on the map with the same sums: see
    `barn-map.spec.ts`."""
    view = camera(focal=1.2, bend=-0.2, tilt=30, roll=10, height=3, x=2, y=5, turn=40)
    points = np.array([[0.0, 0.0], [0.5, 0.3], [-0.6, -0.1]])

    places, _ = on_floor(view, points, 0.8)

    assert places == pytest.approx(
        np.array([[4.919, 7.449], [2.928, 7.892], [6.419, 5.592]]), abs=1e-3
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
        SIZE,
    )

    # Where the first hangs says nothing: what counts is how others hang to it.
    middle = np.array([[7.0, 4.5]])
    for one, other in (("a", "b"), ("b", "c"), ("a", "c")):
        true, away = (
            np.hypot(*(cameras[other][5:7] - cameras[one][5:7]))
            for cameras in (CAMERAS, found)
        )
        assert away == pytest.approx(true, abs=1)
        there, _ = on_floor(
            found[other], in_picture(CAMERAS[other], middle, LEVEL), LEVEL
        )
        here, _ = on_floor(found[one], in_picture(CAMERAS[one], middle, LEVEL), LEVEL)
        assert there == pytest.approx(here, abs=0.3)
