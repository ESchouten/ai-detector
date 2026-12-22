"""Draw the floor that a detector's cameras share from above, as the cameras
see it while nobody is there."""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from datetime import datetime

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.crops import Image, is_monochrome
from aidetector.adapters.individuals.records import CameraView, FloorMap
from aidetector.adapters.individuals.views import (
    FOCAL,
    HEIGHT,
    TURN,
    Numbers,
    X,
    Y,
    apart,
    in_picture,
    on_floor,
    turned,
    views,
)
from aidetector.adapters.media.images import shrink_image
from aidetector.application.ports import camera_id, source_key
from aidetector.configuration import CamerasConfig
from aidetector.domain.models import Observation

logger = logging.getLogger(__name__)
# Seconds between two pictures from which the empty floor is kept, how wide,
# and by how much each brings it nearer to itself. So a pixel ends up where as
# many are lighter as darker, which is not who stood there unseen for a while.
# Somebody who lies there for hours is missed now and then, so a pixel is free
# after so many pictures in a row without anybody.
LOOKING = 10.0
WIDTH = 960
STEP = 2
FREE = 30
# A camera is placed by at most so many of the last places where individuals
# were, and to another by at most so many that they share, the clearest.
PLACES_MAX = 600
# And its lens and angles by so many of the longest straight things it shows.
STRAIGHT_MAX = 300
# A map is right when of the places that each two cameras share it puts at
# least this share together: no further apart than `near_max`. It is made anew
# with this many times the places it was made from, or when it is not right
# any more.
TOGETHER = 0.5
MORE = 2
# Metres around where individuals were that are on the map, and over which it
# fades out where no camera sees further; and pixels to a metre, for the
# largest maps fewer.
AROUND = 1.5
FADING = 0.4
SCALE = 50
SIDE_MAX = 1400
# What a camera shows in fewer pixels to a metre is only streaks.
SCALE_MIN = 10
# Barns are dark: half of a map is at least so light, of 255.
LIGHT = 110
# How far the middles of individuals may be above the floor, in their sizes,
# and how much less alike two cameras may show it there for each size away from
# half of one, squared. Marks on it are compared that are between so many
# metres wide, in pictures of so many pixels to a metre.
LEVELS = np.arange(0.2, 1.1, 0.025)
LEVEL_UNUSUAL = 0.1
MARKS = 0.16, 0.5
MARKS_SCALE = 12


class EmptyFloor:
    """What a camera sees while nobody is there, from its pictures in colour."""

    def __init__(self) -> None:
        # See-through where it was never free.
        self.picture: Image | None = None
        self._free = np.zeros((0, 0), np.uint8)
        self._looked = datetime.min

    def look(self, observation: Observation) -> None:
        if (observation.date - self._looked).total_seconds() < LOOKING:
            return
        image = observation.image
        if image is None or is_monochrome(image):
            return
        self._looked = observation.date
        picture = cv2.cvtColor(shrink_image(image, WIDTH), cv2.COLOR_BGR2BGRA)
        free = np.ones(picture.shape[:2], np.uint8)
        scale = picture.shape[1] / image.shape[1]
        for box in observation.boxes:
            corners = [
                (box.x1, box.y1),
                (box.x2, box.y1),
                (box.x2, box.y2),
                (box.x1, box.y2),
            ]
            around = np.array(box.outline or corners) * scale
            cv2.drawContours(free, [around.astype(np.int32)], -1, 0, cv2.FILLED)
        free = cv2.erode(free, np.ones((9, 9), np.uint8))
        before = self.picture
        if before is None or before.shape != picture.shape:
            before = np.zeros_like(picture)
            self._free = np.zeros_like(free)
        self._free = (np.minimum(self._free, FREE) + 1) * free
        picture[..., 3] = np.where(self._free >= FREE, 255, 0)
        now = np.where(picture[..., 3:] > 0, picture, before)
        steps = np.where(before[..., 3:] > 0, STEP, 255).astype(np.uint8)
        lighter = np.minimum(cv2.subtract(now, before), steps)
        darker = np.minimum(cv2.subtract(before, now), steps)
        self.picture = cv2.subtract(cv2.add(before, lighter), darker)


class Maps:
    """The maps of the floors that a detector's cameras share, and the empty
    floor that each sees. `kept` are the maps as they were drawn before, with
    their pictures."""

    def __init__(
        self,
        rules: CamerasConfig,
        kept: Collection[tuple[FloorMap, Image | None]],
    ):
        self._size = rules.size
        self._near_max = rules.near_max
        self._kept = [one for one in kept if one[0].size == rules.size]
        self._empty: dict[str, EmptyFloor] = {}

    def look(self, source: str, observation: Observation) -> None:
        self._empty.setdefault(source, EmptyFloor()).look(observation)

    def forget(self, one: str, other: str) -> None:
        """Two cameras, by their source keys, no longer share a floor: one was
        moved, and sees another now."""
        self._kept = [
            kept for kept in self._kept if not {one, other} <= kept[0].cameras.keys()
        ]
        for source in list(self._empty):
            if source_key(source) in (one, other):
                del self._empty[source]

    def draw(
        self,
        places: Mapping[str, Numbers],
        met: Mapping[tuple[str, str], Numbers],
    ) -> Iterator[tuple[FloorMap, Image]]:
        """The map of each group of cameras that share a floor, with its
        picture. From rows of where individuals were on each camera and how
        large, and of where two cameras showed the same one, as fractions of
        their pictures."""
        for group in _groups(met):
            empty = {
                source: picture
                for source in group
                if source in self._empty
                and (picture := self._empty[source].picture) is not None
            }
            if len(empty) < len(group):
                continue
            here = {
                source: _halves(places[source][-PLACES_MAX:], picture.shape)
                for source, picture in empty.items()
            }
            shared = {
                (one, other): np.hstack(
                    [
                        _halves(rows[:PLACES_MAX, :3], empty[one].shape),
                        _halves(rows[:PLACES_MAX, 3:], empty[other].shape),
                    ]
                )
                for (one, other), rows in met.items()
                if one in group
            }
            names = set(map(source_key, group))
            drawn, before = next(
                (kept for kept in self._kept if names <= kept[0].cameras.keys()),
                (None, None),
            )
            right = drawn is not None and self._right(
                _views(drawn, group), shared, drawn.level
            )
            if right and len(drawn.cameras) > len(group):
                # Nothing was heard of the others since the start.
                continue
            known = sum(map(len, shared.values()))
            if not right or known >= MORE * drawn.places:
                straight = {
                    source: _straight(picture) for source, picture in empty.items()
                }
                found = views(here, shared, straight, self._size)
                if not self._right(found, shared, self._size / 2):
                    logger.info(
                        "No map of cameras %s: none fits what they show",
                        ", ".join(map(camera_id, group)),
                    )
                    continue
                hung = {
                    source: view
                    for kept, _ in self._kept
                    for source, view in kept.cameras.items()
                }
                level = _level(found, shared, empty, self._size)
                drawn = _laid(found, here, self._size, level, known, hung)
                before = None
            picture = _picture(drawn, empty, before)
            self._kept = [
                kept for kept in self._kept if names.isdisjoint(kept[0].cameras)
            ]
            self._kept.append((drawn, picture))
            yield drawn, picture

    def _right(
        self,
        found: Mapping[str, Numbers],
        met: Mapping[tuple[str, str], Numbers],
        level: float,
    ) -> bool:
        def together(pair: tuple[str, str], rows: Numbers) -> float:
            away = apart(found[pair[0]], found[pair[1]], rows, level)
            furthest = np.linalg.norm(away, axis=1).reshape(2, -1).max(0)
            return (furthest < self._near_max).mean()

        return all(together(pair, rows) >= TOGETHER for pair, rows in met.items())


def _groups(met: Collection[tuple[str, str]]) -> list[list[str]]:
    """The cameras that share a floor with each other, directly or through
    others."""
    groups: list[set[str]] = []
    for pair in met:
        joined = [group for group in groups if group & set(pair)]
        groups = [group for group in groups if group not in joined]
        groups.append(set(pair).union(*joined))
    return [sorted(group) for group in groups]


def _halves(rows: Numbers, shape: Sequence[int]) -> Numbers:
    """Rows of a middle and a size as fractions of a picture, measured from its
    middle in halves of its width."""
    ratio = shape[0] / shape[1]
    x, y, size = rows.T
    return np.stack([2 * x - 1, (2 * y - 1) * ratio, 2 * size * np.sqrt(ratio)], 1)


def _straight(picture: Image) -> Numbers:
    """Rows of both ends of the longest straight things in a picture of the
    empty floor, measured from its middle in halves of its width."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGRA2GRAY)
    found = cv2.createLineSegmentDetector().detect(grey)[0]
    if found is None:
        return np.empty((0, 4))
    ends = np.reshape(found, (-1, 2, 2))
    # Where it is not known how the floor looks, its picture has an edge too.
    known = cv2.erode(picture[..., 3], np.ones((9, 9), np.uint8))
    columns, rows = np.moveaxis(ends.astype(int), -1, 0)
    ends = ends[(known[rows, columns] > 0).all(1)]
    length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    ends = ends[np.argsort(-length)[:STRAIGHT_MAX]]
    height, width = grey.shape
    # Pixels are counted by their middles.
    ends = ends + 0.5 - np.array([width, height]) / 2
    return (ends / (width / 2)).reshape(-1, 4)


def _views(drawn: FloorMap, sources: Iterable[str]) -> dict[str, Numbers]:
    return {source: _numbers(drawn.cameras[source_key(source)]) for source in sources}


def _numbers(view: CameraView) -> Numbers:
    numbers = np.array(list(view.model_dump().values()))
    numbers[[FOCAL, HEIGHT]] = np.log(numbers[[FOCAL, HEIGHT]])
    return numbers


def _kept_view(numbers: Numbers) -> CameraView:
    numbers[[FOCAL, HEIGHT]] = np.exp(numbers[[FOCAL, HEIGHT]])
    return CameraView(
        **dict(zip(CameraView.model_fields, numbers.tolist(), strict=True))
    )


def _sharp(view: Numbers, places: Numbers) -> Numbers:
    """In how many pixels a camera shows a metre of the floor, the way it shows
    it in the fewest."""
    focal, high = np.exp(view[[FOCAL, HEIGHT]])
    away = ((places - view[[X, Y]]) ** 2).sum(-1) + high**2
    return focal * high / away * WIDTH / 2


def _laid(
    found: Mapping[str, Numbers],
    places: Mapping[str, Numbers],
    size: float,
    level: float,
    known: int,
    hung: Mapping[str, CameraView],
) -> FloorMap:
    """The map of cameras that see it like this, around where individuals were
    and the cameras hang, with its walls along its sides: turned as the one
    before was, on which the cameras `hung`, or else so that it is wide. Their
    middles are at `level`, and half a size above where the views have the
    floor."""
    seen = []
    for source, view in found.items():
        there, _ = on_floor(view, places[source][:, :2], size / 2)
        seen.append(there[_sharp(view, there) >= SCALE_MIN])
    spots = np.concatenate(seen)
    across, down = np.ptp(np.percentile(spots, [1, 99], axis=0), axis=0)
    turn = 0.0 if across >= down else np.pi / 2
    looked = [
        view[TURN] - hung[key].turn
        for source, view in found.items()
        if (key := source_key(source)) in hung
    ]
    if len(looked) == len(found):
        quarters = np.arange(4) * np.pi / 2
        turn = max(quarters, key=lambda quarter: np.cos(looked + quarter).sum())
    spots = np.stack(turned(spots, turn), 1)
    hang = np.array([[*turned(view[[X, Y]], turn)] for view in found.values()])
    low, high = np.percentile(spots, [1, 99], axis=0)
    left_top = np.minimum(low - AROUND, hang.min(0) - AROUND / 2)
    right_bottom = np.maximum(high + AROUND, hang.max(0) + AROUND / 2)
    cameras = {}
    for (source, view), at in zip(found.items(), hang - left_top, strict=True):
        high = np.log(np.exp(view[HEIGHT]) - size / 2 + level)
        cameras[source_key(source)] = _kept_view(
            np.array([*view[:HEIGHT], high, *at, view[TURN] + turn])
        )
    width, height = (right_bottom - left_top).tolist()
    return FloorMap(
        cameras=cameras,
        width=width,
        height=height,
        size=size,
        level=level,
        places=known,
    )


def _level(
    found: Mapping[str, Numbers],
    met: Mapping[tuple[str, str], Numbers],
    empty: Mapping[str, Image],
    size: float,
) -> float:
    """How far the middles of individuals are above the floor: so far that the
    cameras that share it show it most alike. The views have them at half a
    size, whatever it is."""

    def marks(
        source: str, spots: Numbers, level: float
    ) -> tuple[Numbers, NDArray[np.bool_]]:
        view = found[source]
        seen = _from_above(empty[source], view, spots, size / 2 - level)
        there = (seen[..., 3] == 255) & (_sharp(view, spots) >= MARKS_SCALE)
        weight = there.astype(np.float32)
        # The light differs between cameras by a factor.
        light = np.log(cv2.cvtColor(seen, cv2.COLOR_BGRA2GRAY) + np.float32(8))
        fine, coarse = (
            cv2.GaussianBlur(light * weight, (0, 0), width * MARKS_SCALE)
            / np.maximum(cv2.GaussianBlur(weight, (0, 0), width * MARKS_SCALE), 1e-3)
            for width in MARKS
        )
        return fine - coarse, there

    alike = -LEVEL_UNUSUAL * (LEVELS - 0.5) ** 2
    for (one, other), places in met.items():
        shared, _ = on_floor(found[one], places[:, :2], size / 2)
        low, high = np.percentile(shared, [1, 99], axis=0) + [[-AROUND], [AROUND]]
        columns, rows = np.ceil((high - low) * MARKS_SCALE)
        spots = np.stack(np.meshgrid(np.arange(columns), np.arange(rows)), -1)
        spots = low + spots / MARKS_SCALE
        for index, level in enumerate(LEVELS * size):
            here, seen = marks(one, spots, level)
            there, also = marks(other, spots, level)
            here, there = here[seen & also], there[seen & also]
            size_of_both = np.sqrt((here @ here) * (there @ there))
            alike[index] += here @ there / max(size_of_both, 1e-9) / len(met)
    return float(LEVELS[alike.argmax()] * size)


def _from_above(picture: Image, view: Numbers, spots: Numbers, level: float) -> Image:
    """What a camera shows at these spots, `level` metres above the floor;
    see-through where it shows nothing."""
    rows, columns = picture.shape[:2]
    shown = in_picture(view, spots, level) * columns / 2
    shown += np.array([columns - 1, rows - 1]) / 2
    # What is behind the camera is beside its picture.
    shown = np.nan_to_num(shown, nan=-columns).astype(np.float32)
    return cv2.remap(picture, shown, None, cv2.INTER_LINEAR)


def _picture(
    drawn: FloorMap, empty: Mapping[str, Image], before: Image | None
) -> Image:
    """The empty floor from above: every spot by the camera that shows it best,
    and as it was `before` where none does now."""
    scale = min(SCALE, SIDE_MAX / max(drawn.width, drawn.height))
    width, height = round(drawn.width * scale), round(drawn.height * scale)
    spots = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1)
    spots = (spots + 0.5) / scale
    colour = np.zeros((height, width, 3))
    total = np.zeros((height, width, 1))
    for source, view in _views(drawn, empty).items():
        seen = _from_above(empty[source], view, spots, 0.0)
        sharp = _sharp(view, spots)
        weight = np.where(sharp >= SCALE_MIN, sharp, 0)[..., None] ** 8
        weight = weight * seen[..., 3:]
        colour += seen[..., :3] * weight
        total += weight
    known = total[..., 0] > 0
    colour /= np.maximum(total, 1e-9) * 255
    half = np.median(colour[known]) if known.any() else 1
    colour **= min(1, np.log(LIGHT / 255) / np.log(np.clip(half, 0.01, 0.99)))
    inside = cv2.distanceTransform(known.astype(np.uint8), cv2.DIST_L2, 3)
    solid = np.minimum(inside / (FADING * scale), 1)
    picture = (np.dstack([colour, solid]) * 255).round().astype(np.uint8)
    if before is None or before.shape != picture.shape:
        return picture
    return np.where(picture[..., 3:] < before[..., 3:], before, picture)
