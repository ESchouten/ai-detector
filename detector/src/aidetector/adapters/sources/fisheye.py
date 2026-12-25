"""Make a picture from above of the round one of a fisheye that looks down.

Such a camera shows everything around it as a disc on black, bent more the
further out it is. Laid out flat, what is straight on the floor is straight in
the picture and as large everywhere, as on a map.
"""

import logging
from datetime import datetime, timedelta

import cv2
import numpy as np

from aidetector.domain.models import Frame, Pixels

logger = logging.getLogger(__name__)
# How much of its view the picture from above shows, as an angle: what is further
# out is stretched too much to see anything in.
VIEW = np.radians(130)
# It shows what is right below as large as the disc does, but is no wider than
# this: it takes time for each picture.
WIDTH_MAX = 1920
# How often a picture is looked at for whether it is such a disc: at night, its
# edge cannot be seen.
LOOKING = timedelta(seconds=10)
# That is done at about this many pixels across, where text on the black is so
# thin that it is taken away.
ACROSS = 128
THIN = np.ones((5, 5), np.uint8)
# Black is no lighter than this, and along so much of the edge of a disc it is
# lighter inside by more than this. There, a disc ends at once: it gets darker by so
# many times as much as over the same distance further in, where what a camera
# lights itself fades evenly. So much of its edge is in the picture at least, and it
# is so large in shorter sides of that.
DARK = 14
EDGE_MIN = 0.75
SHARP = 1.5
SEEN_MIN = 0.15
RADIUS_MIN = 0.45
# A camera taken for a fisheye is not one after so many looks in a row that show no
# disc while half of what is not black is at least this light: the edge of a real
# one can be seen then.
LOOKS = 3
LIGHT = 60


class FromAbove:
    """The frames of one camera, laid out flat for as long as they show it to be a
    fisheye."""

    def __init__(self, camera: str, width_max: int | None = WIDTH_MAX):
        self.camera = camera
        self._width_max = WIDTH_MAX if width_max is None else width_max
        self._shape: tuple[int, ...] = ()
        self._places: tuple[Pixels, Pixels] | None = None
        self._looks_at = datetime.min
        self._looks_without = 0

    def __call__(self, frame: Frame) -> Frame:
        if frame.image.shape != self._shape:
            self._shape = frame.image.shape
            self._places, self._looks_at = None, datetime.min
        if frame.date >= self._looks_at:
            self._looks_at = frame.date + LOOKING
            self._look(frame.image)
        if self._places is None:
            return frame
        return Frame(
            frame.date, cv2.remap(frame.image, *self._places, cv2.INTER_LINEAR)
        )

    def _look(self, image: Pixels) -> None:
        if disc := _disc(image):
            self._looks_without = 0
            if self._places is None:
                logger.info("Camera %s is a fisheye: shown from above", self.camera)
                self._places = _flat(*disc, self._width_max)
        elif self._places is not None and _is_light(image):
            self._looks_without += 1
            if self._looks_without == LOOKS:
                logger.info("Camera %s is no fisheye: shown as it is", self.camera)
                self._places = None


def _is_light(image: Pixels) -> bool:
    light = image[::8, ::8].max(2)
    lit = light[light > DARK]
    return lit.size > 0 and bool(np.median(lit) >= LIGHT)


def _disc(image: Pixels) -> tuple[float, float, float] | None:
    """The middle and the radius, in pixels, of the disc on black that a picture
    is, if it is one."""
    step = max(1, min(image.shape[:2]) // ACROSS)
    light = image[::step, ::step].max(2).astype(np.int16)
    size = light.shape[::-1]
    lit = cv2.morphologyEx((light > DARK).astype(np.uint8), cv2.MORPH_OPEN, THIN)
    parts, _ = cv2.findContours(lit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not parts:
        return None
    middle, radius = cv2.minEnclosingCircle(max(parts, key=cv2.contourArea))
    if radius < RADIUS_MIN * min(size):
        return None
    turn = np.radians(np.arange(360))
    edge = np.stack([np.cos(turn), np.sin(turn)], 1) * radius
    rings = [np.rint(middle + edge * way).astype(int) for way in (0.89, 0.96, 1.03)]
    seen = ((rings[-1] >= 0) & (rings[-1] < size)).all(1)
    if seen.mean() < SEEN_MIN:
        return None
    further_in, inside, outside = (
        light[y, x] for x, y in (ring[seen].T for ring in rings)
    )
    ends = inside - outside
    if (ends > DARK).mean() < EDGE_MIN:
        return None
    if np.median(ends) < SHARP * np.median(further_in - inside):
        return None
    return middle[0] * step, middle[1] * step, radius * step


def _flat(
    x: float, y: float, radius: float, width_max: int = WIDTH_MAX
) -> tuple[Pixels, Pixels]:
    """Where in the disc each pixel of the picture from above is, for OpenCV. The
    edge of the disc is a quarter turn from straight down, and what is in
    between lies in proportion."""
    a_radian = radius / (np.pi / 2)
    reach = np.tan(VIEW / 2)
    width = min(round(reach * a_radian) * 2, width_max)
    beside = ((np.arange(width) + 0.5) / width * 2 - 1) * reach
    across, down = np.meshgrid(beside, beside)
    out = np.hypot(across, down)
    closer = np.arctan(out) * a_radian / out
    return cv2.convertMaps(
        (x + across * closer).astype(np.float32),
        (y + down * closer).astype(np.float32),
        cv2.CV_16SC2,
    )
