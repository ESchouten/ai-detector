"""How cameras hang above the floor they share, worked out from the individuals
they show.

Individuals of one kind are about as large, so how large one is in a picture
says how far it is from the camera, and how that changes over the picture says
how the camera looks at the floor. Where two cameras show the same individual
says how they hang to each other. And most of what is straight in a barn, such
as a slat, a rail or a post, runs along one of its walls or upright. What
repeats evenly on a floor, such as its slats, is as far apart everywhere. The
eight numbers of each camera are those that fit all of this best, for all
cameras together.

Points of a picture are measured from its middle, in halves of its width, with
y down; places on the floor in metres, seen from above, with y down too.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import count

import numpy as np
from numpy.typing import NDArray

Numbers = NDArray[np.floating]
# A camera's numbers: the logarithm of its focal length in halves of the
# picture's width, how much its lens bends lines (what it shows at r from the
# middle, one that does not bend them shows at tan(bend * r) / bend), how far it
# looks down and how far it hangs askew, the logarithm of its height, where it
# hangs, and which way it looks.
FOCAL, BEND, TILT, ROLL, HEIGHT, X, Y, TURN = range(8)
# What a camera is like before anything is known of it, and how far others are
# from that.
USUAL = np.array([np.log(1.15), 0.7, 0.5, 0.0])
USUAL_SPREAD = np.array([0.2, 0.4, 0.26, 0.26])
# How much the size of one individual differs from that of another, as a
# logarithm, and how far its middle is from that of its box, in its sizes. What
# is much further off counts for less.
SIZE_SPREAD = 0.3
PLACE_SPREAD = 0.3
# How far what runs along a wall or upright is turned from that as the camera
# sees it, in radians, and how far the picture shows each end of it from where
# it is.
WALL_SPREAD = 0.01
END_SPREAD = 0.0015
# How much longer or shorter than elsewhere what repeats evenly is found to be,
# as a logarithm. Where it repeats is seen better the better it is known how the
# cameras hang, so both are worked out so many times, in turn.
EVEN_SPREAD = 0.02
EVEN_ROUNDS = 3
# So many places say as much as any larger number: they are of few individuals.
# So do as many straight things, which are parts of few.
PLACES_COUNT = 60
# This many times further off than usual, it is wrong, and no more so further.
WRONG = 10
STEPS_MAX = 60
# How far the middle of an individual is above the floor, in its sizes: where
# several stand and others lie, a little under half of one.
MIDDLE = 0.4
# How far off, in halves of a picture's width, what a camera has behind it is.
NOWHERE = 5.0
# Below the horizon by at least this much, a camera sees the floor.
DOWN_MIN = 0.02
# A lens shows nothing further from where it looks than about this, in radians.
BENT_MAX = 1.5


def on_floor(view: Numbers, points: Numbers, level: float) -> tuple[Numbers, Numbers]:
    """Where something is that a camera shows at these points, `level` metres
    above the floor, and how far it is in the direction the camera looks."""
    x, y, down = np.moveaxis(_towards(view, points), -1, 0)
    far = (np.exp(view[HEIGHT]) - level) / np.maximum(down, DOWN_MIN)
    return np.stack([x * far + view[X], y * far + view[Y]], -1), far


def _towards(view: Numbers, points: Numbers) -> Numbers:
    """How far along x, along y and down what a camera shows at these points is
    from it, for each metre in the direction it looks."""
    out = np.linalg.norm(points, axis=-1, keepdims=True)
    bent = np.clip(view[BEND] * out, 1e-6, BENT_MAX)
    straight = points * np.tan(bent) / bent / np.exp(view[FOCAL])
    right, below = turned(straight, -view[ROLL])
    ahead = np.cos(view[TILT]) - np.sin(view[TILT]) * below
    down = np.sin(view[TILT]) + np.cos(view[TILT]) * below
    return np.stack([*turned(np.stack([ahead, right], -1), view[TURN]), down], -1)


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
    out = np.linalg.norm(straight, axis=-1, keepdims=True)
    bent = np.maximum(view[BEND] * out, 1e-6)
    return straight * np.arctan(bent) / bent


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
    straight: Mapping[str, Numbers],
    even: Callable[[str, Numbers], Numbers],
    size: float,
) -> dict[str, Numbers]:
    """The numbers of each camera, from rows of where its individuals were and
    how large, rows of where two cameras showed the same one, and rows of where
    both ends of straight things are in its picture. `even` finds what repeats
    evenly along x or y on the floor of a camera that hangs like this, as rows
    of where both ends of so many steps are in its picture. `met` holds enough
    of the cameras' pairs to get from each to every other. If anything is
    straight, the walls run along x and y."""
    names = list(places)
    level = MIDDLE * size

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

    def off_walls(all_views: Numbers) -> Numbers:
        by_name = zip(names, all_views, strict=True)
        return np.concatenate(
            [_off_walls(view, straight[name]) for name, view in by_name]
        )

    # Where the first camera hangs is up to us, and so is which way it looks
    # until it is known which way the walls run.
    free = np.argwhere(np.ones((len(names), 8)))
    turning = free[(free[:, 0] > 0) | ((free[:, 1] != X) & (free[:, 1] != Y))]
    free = turning[(turning[:, 0] > 0) | (turning[:, 1] != TURN)]
    start = _start(places, met, size)
    best = np.stack([start[name] for name in names])
    best = _least(misfit, best, free.T)
    if any(map(len, straight.values())):
        ways = (_turned_by(best, turn) for turn in np.radians(range(90)))
        best = min(ways, key=lambda way: (off_walls(way) ** 2).sum())
        best = _least(
            lambda now: np.concatenate([misfit(now), off_walls(now)]),
            best,
            turning.T,
        )
        for _ in range(EVEN_ROUNDS):
            steps = [even(name, view) for name, view in zip(names, best, strict=True)]
            if not any(map(len, steps)):
                break
            best = _least(
                lambda now, steps=steps: np.concatenate(
                    [misfit(now), off_walls(now), _uneven(now, steps)]
                ),
                best,
                turning.T,
            )
    return dict(zip(names, best, strict=True))


def _turned_by(all_views: Numbers, turn: float) -> Numbers:
    """The same cameras, all turned about the origin."""
    all_views = all_views.copy()
    all_views[:, [X, Y]] = np.stack(turned(all_views[:, [X, Y]], turn), -1)
    all_views[:, TURN] += turn
    return all_views


def _off_walls(view: Numbers, straight: Numbers) -> Numbers:
    """How far straight things are turned from running along x, along y or
    upright, whichever is least, from rows of where a camera shows both their
    ends."""
    ends = _towards(view, straight.reshape(-1, 2, 2))
    ends /= np.linalg.norm(ends, axis=-1, keepdims=True)
    middle = ends.sum(1)
    middle /= np.linalg.norm(middle, axis=1, keepdims=True)
    # Across the plane through the camera and both ends. What nearly points at
    # the camera, such as a post right below it, is never far out of any such
    # plane, so that says less of how it is turned.
    across = np.cross(ends[:, 0], ends[:, 1])
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    turned_by = np.abs(across) / np.sqrt(np.maximum(1 - middle**2, 1e-6))
    shown = np.linalg.norm(straight[:, 2:] - straight[:, :2], axis=1)
    spread = np.hypot(WALL_SPREAD, END_SPREAD / shown)
    return _counted((turned_by.min(1) / spread)[:, None])


def _uneven(all_views: Numbers, steps: Sequence[Numbers]) -> Numbers:
    """How much longer or shorter than usual the steps are of what repeats
    evenly on each camera's floor."""
    lengths = []
    for view, rows in zip(all_views, steps, strict=True):
        ends, _ = on_floor(view, rows.reshape(-1, 2, 2), 0.0)
        lengths.append(np.log(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)))
    length = np.concatenate(lengths)
    return _counted((length - np.median(length))[:, None] / EVEN_SPREAD)


def _counted(off: Numbers) -> Numbers:
    """Rows of how far off something is, in its usual spread: what is further
    than that counts by its distance rather than by its square."""
    distance = np.linalg.norm(off, axis=1, keepdims=True)
    less = np.sqrt(np.maximum(2 * np.minimum(distance, WRONG) - 1, 1))
    less /= np.maximum(distance, 1)
    return (off * less).ravel() * np.sqrt(PLACES_COUNT / max(len(off), PLACES_COUNT))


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
    level = MIDDLE * size
    found = {}
    for name, rows in places.items():
        view = np.array([*USUAL, 0.0, 0.0, 0.0, 0.0])
        _, far = on_floor(view, rows[:, :2], level)
        higher = size * np.exp(view[FOCAL]) / rows[:, 2] / far * (1 - level) + level
        view[HEIGHT] = np.log(np.clip(np.median(higher), size, 20))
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
