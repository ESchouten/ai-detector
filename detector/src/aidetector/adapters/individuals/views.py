"""How the cameras of a detector hang above the floor they share, worked out
from the individuals they show.

Individuals of one kind are about as large, so how large one is in a picture
says how far it is from the camera, and how that changes over the picture says
how the camera looks at the floor. Where two cameras show the same individual
says how they hang to each other. The eight numbers of each camera are those
that fit all of this best, for all cameras together.

Points of a picture are measured from its middle, in halves of its width, with
y down; places on the floor in metres, seen from above, with y down too.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import count

import numpy as np
from numpy.typing import NDArray

Numbers = NDArray[np.floating]
# A camera's numbers: the logarithm of its focal length in halves of the
# picture's width, how much its lens bends lines, how far it looks down and how
# far it hangs askew, the logarithm of its height, where it hangs, and which
# way it looks.
FOCAL, BEND, TILT, ROLL, HEIGHT, X, Y, TURN = range(8)
# What a camera is like before anything is known of it, and how far others are
# from that.
USUAL = np.array([np.log(1.15), -0.15, 0.5, 0.0])
USUAL_SPREAD = np.array([0.2, 0.2, 0.26, 0.26])
# How much the size of one individual differs from that of another, as a
# logarithm, and how far its middle is from that of its box, in its sizes. What
# is much further off counts for less.
SIZE_SPREAD = 0.3
PLACE_SPREAD = 0.3
# So many places say as much as any larger number: they are of few individuals.
PLACES_COUNT = 60
STEPS_MAX = 60
# How far off, in halves of a picture's width, what a camera has behind it is.
NOWHERE = 5.0
# Below the horizon by at least this much, a camera sees the floor.
DOWN_MIN = 0.02


def on_floor(view: Numbers, points: Numbers, level: float) -> tuple[Numbers, Numbers]:
    """Where something is that a camera shows at these points, `level` metres
    above the floor, and how far it is in the direction the camera looks."""
    straight = points / (1 + view[BEND] * (points**2).sum(-1, keepdims=True))
    right, below = turned(straight / np.exp(view[FOCAL]), -view[ROLL])
    ahead = np.cos(view[TILT]) - np.sin(view[TILT]) * below
    down = np.sin(view[TILT]) + np.cos(view[TILT]) * below
    far = (np.exp(view[HEIGHT]) - level) / np.maximum(down, DOWN_MIN)
    x, y = turned(np.stack([ahead * far, right * far], -1), view[TURN])
    return np.stack([x + view[X], y + view[Y]], -1), far


def in_picture(view: Numbers, places: Numbers, level: float) -> Numbers:
    """Where a camera shows what is at these places, `level` metres above the
    floor; nowhere for what is behind it."""
    ahead, right = turned(places - view[[X, Y]], -view[TURN])
    down = np.exp(view[HEIGHT]) - level
    far = ahead * np.cos(view[TILT]) + down * np.sin(view[TILT])
    below = down * np.cos(view[TILT]) - ahead * np.sin(view[TILT])
    across = np.stack(turned(np.stack([right, below], -1), view[ROLL]), -1)
    far = np.where(far > 0, far, np.nan)[..., None]
    straight = across * np.exp(view[FOCAL]) / far
    bent = 1 - 4 * view[BEND] * (straight**2).sum(-1, keepdims=True)
    return 2 * straight / (1 + np.sqrt(np.maximum(bent, 0)))


def turned(points: Numbers, angle: float) -> tuple[Numbers, Numbers]:
    """Their x and their y, after turning them about the origin."""
    x, y = np.moveaxis(points, -1, 0)
    cos, sin = np.cos(angle), np.sin(angle)
    return x * cos - y * sin, x * sin + y * cos


def apart(one: Numbers, other: Numbers, met: Numbers, level: float) -> Numbers:
    """How far two cameras put what both show from each other, in each picture:
    x and y in sizes of the box there. Rows of `met` are of where the first
    shows it and how large, and then the second."""
    here, there = met[:, :3], met[:, 3:]
    ways = ((one, here, other, there), (other, there, one, here))
    return np.concatenate(
        [
            np.nan_to_num(
                in_picture(to, on_floor(view, points[:, :2], level)[0], level)
                - shown[:, :2],
                nan=NOWHERE,
            )
            / shown[:, 2:]
            for view, points, to, shown in ways
        ]
    )


def views(
    places: Mapping[str, Numbers],
    met: Mapping[tuple[str, str], Numbers],
    size: float,
) -> dict[str, Numbers]:
    """The numbers of each camera, from rows of where its individuals were and
    how large, and rows of where two cameras showed the same one. `met` holds
    enough of the cameras' pairs to get from each to every other."""
    names = list(places)
    start = _start(places, met, size)
    level = size / 2

    def misfit(all_views: Numbers) -> Numbers:
        by_name = dict(zip(names, all_views, strict=True))
        parts = [((all_views[:, :4] - USUAL) / USUAL_SPREAD).ravel()]
        for name, rows in places.items():
            view = by_name[name]
            _, far = on_floor(view, rows[:, :2], level)
            larger = np.log(rows[:, 2] * far / np.exp(view[FOCAL]) / size)
            parts.append(_counted(larger[:, None] / SIZE_SPREAD))
        for (one, other), rows in met.items():
            away = apart(by_name[one], by_name[other], rows, level)
            parts.append(_counted(away / PLACE_SPREAD))
        return np.concatenate(parts)

    # Where the first camera hangs and which way it looks is up to us.
    free = np.array([[row, one] for row in range(len(names)) for one in range(8)])
    free = free[(free[:, 0] > 0) | (free[:, 1] < X)]
    best = _least(misfit, np.stack([start[name] for name in names]), free.T)
    return dict(zip(names, best, strict=True))


def _counted(off: Numbers) -> Numbers:
    """Rows of how far off something is, in its usual spread: what is further
    than that counts by its distance rather than by its square."""
    distance = np.linalg.norm(off, axis=1, keepdims=True)
    less = np.sqrt(np.maximum(2 * distance - 1, 1)) / np.maximum(distance, 1)
    return (off * less).ravel() * min(1, np.sqrt(PLACES_COUNT / len(off)))


def _least(misfit, start: Numbers, free: Numbers) -> Numbers:
    """The numbers near `start` with the least misfit (Levenberg-Marquardt)."""
    numbers, off, careful = start, misfit(start), 1e-2
    rows, columns = free
    for _ in range(STEPS_MAX):
        slopes = np.empty((len(off), len(rows)))
        for index, (row, column) in enumerate(free.T):
            moved = numbers.copy()
            moved[row, column] += 1e-5
            slopes[:, index] = (misfit(moved) - off) / 1e-5
        square, across = slopes.T @ slopes, slopes.T @ off
        for tries in count():
            damped = square + careful * np.diag(np.diag(square) + 1e-9)
            tried = numbers.copy()
            tried[rows, columns] -= np.linalg.solve(damped, across)
            now = misfit(tried)
            if now @ now < off @ off:
                break
            if tries == 20:
                return numbers
            careful *= 4
        less = 1 - (now @ now) / (off @ off)
        numbers, off, careful = tried, now, careful / 4
        if less < 1e-5:
            break
    return numbers


def _start(
    places: Mapping[str, Numbers],
    met: Mapping[tuple[str, str], Numbers],
    size: float,
) -> dict[str, Numbers]:
    """Every camera as they usually are, at the height that makes individuals
    as large as they are, and beside the one it shares most places with."""
    level = size / 2
    found = {}
    for name, rows in places.items():
        view = np.array([*USUAL, 0.0, 0.0, 0.0, 0.0])
        _, far = on_floor(view, rows[:, :2], level)
        higher = size * np.exp(view[FOCAL]) / rows[:, 2] / far * (1 - level) + level
        view[HEIGHT] = np.log(np.clip(np.median(higher), 2 * level, 20))
        found[name] = view
    placed = {next(iter(places))}
    while len(placed) < len(places):
        one, other = max(
            (pair for pair in met if len(placed & set(pair)) == 1),
            key=lambda pair: len(met[pair]),
        )
        rows = met[one, other]
        if one not in placed:
            one, other, rows = other, one, rows[:, [3, 4, 5, 0, 1, 2]]
        there, _ = on_floor(found[one], rows[:, :2], level)
        here, _ = on_floor(found[other], rows[:, 3:5], level)
        found[other][[X, Y, TURN]] = _beside(here, there)
        placed.add(other)
    return found


def _beside(here: Numbers, there: Numbers) -> Numbers:
    """The shift and turn that best take places `here` to those `there`, by
    ever less of those they do not."""
    weights = np.ones(len(here))
    for _ in range(30):
        weights /= weights.sum()
        one, other = weights @ here, weights @ there
        x, y = np.moveaxis(here - one, -1, 0)
        u, v = np.moveaxis(there - other, -1, 0)
        turn = np.arctan2(weights @ (x * v - y * u), weights @ (x * u + y * v))
        shift = other - np.stack(turned(one, turn))
        away = np.stack(turned(here, turn), -1) + shift - there
        weights = 1 / np.maximum(np.linalg.norm(away, axis=1), 0.3)
    return np.array([*shift, turn])
