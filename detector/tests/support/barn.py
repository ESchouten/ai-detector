"""A made-up barn floor, 14 by 9 metres, with cameras that look at it."""

import numpy as np

from aidetector.adapters.individuals.views import in_picture, on_floor

# How large its cows are, in metres, and how high their middles.
SIZE = 1.6
LEVEL = SIZE / 2
FLOOR = 14, 9
# Of every camera's picture, the height for its width.
RATIO = 3 / 4


def camera(focal=1.15, bend=0.7, tilt=30, roll=0, height=3, x=0, y=0, turn=0):
    """The numbers of a camera; angles in degrees."""
    tilt, roll, turn = np.radians([tilt, roll, turn])
    return np.array([np.log(focal), bend, tilt, roll, np.log(height), x, y, turn])


def standing(count, seed=0):
    """The places of so many cows."""
    return np.random.default_rng(seed).uniform((0, 0), FLOOR, (count, 2))


def _shown(view, cows, seed):
    """Per cow where a camera shows it and how large, not quite the same for
    each, as fractions of the picture, and whether that is in it."""
    random = np.random.default_rng(seed)
    points = in_picture(view, cows, LEVEL)
    _, far = on_floor(view, points, LEVEL)
    size = SIZE * np.exp(view[0] + random.normal(0, 0.15, len(cows))) / far
    points += random.normal(0, 0.1, points.shape) * size[:, None]
    x, y = points.T
    rows = np.stack([x / 2, y / 2 / RATIO, size / 2 / np.sqrt(RATIO)], 1)
    seen = (np.abs(rows[:, :2]) < 0.5).all(1)
    return rows + (0.5, 0.5, 0), seen


def shown_on(view, cows, seed=0):
    """Rows of a middle and size, of the cows that a camera shows."""
    rows, seen = _shown(view, cows, seed)
    return rows[seen]


def met_on(one, other, cows, seed=0):
    """Rows of those that two cameras show, in the picture of each."""
    here, seen = _shown(one, cows, seed)
    there, seen_there = _shown(other, cows, seed + 1)
    return np.hstack([here, there])[seen & seen_there]


def picture_of(view, painted, width=320, level=0.0):
    """What a camera shows of a floor at this level on which `painted` gives the
    colour of each place, and black where that is not floor."""
    height = round(width * RATIO)
    points = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1)
    points = (points + 0.5 - (width / 2, height / 2)) / (width / 2)
    places, _ = on_floor(view, points, level)
    inside = ((places >= 0) & (places < FLOOR)).all(-1)
    return np.where(inside[..., None], painted(places), 0).astype(np.uint8)
