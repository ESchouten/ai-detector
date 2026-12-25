import math
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from aidetector.adapters.sources import streams
from aidetector.adapters.sources.files import FileSource
from aidetector.adapters.sources.fisheye import FromAbove
from aidetector.domain.models import Frame

START = datetime(2026, 1, 1)
RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)


def disc(height=480, width=480, radius=240, light=120):
    """What a fisheye gives: grey, with a red mark 45 degrees off straight down at
    the top, a green one there at the right and a blue one 60 degrees off at the
    bottom."""
    image = np.zeros((height, width, 3), np.uint8)
    x, y = width // 2, height // 2
    cv2.circle(image, (x, y), radius, (light,) * 3, -1)
    for colour, across, down in ((RED, 0, -1 / 2), (GREEN, 1 / 2, 0), (BLUE, 0, 2 / 3)):
        mark = (round(x + across * radius), round(y + down * radius))
        cv2.circle(image, mark, radius // 40, colour, -1)
    return image


def named(image):
    cv2.putText(image, "2026-01-01 12:00", (6, 20), 0, 0.5, (255,) * 3)
    return image


def place(image, colour):
    """Where the middle of a mark is, in shares of the width and the height."""
    down, across = np.nonzero((np.abs(image.astype(int) - colour) < 60).all(2))
    return across.mean() / image.shape[1], down.mean() / image.shape[0]


@pytest.mark.parametrize(
    "image",
    [
        disc(),
        disc(width=854),
        disc(height=360),
        disc(light=50),
        named(disc(width=854)),
    ],
    ids=["square", "wide", "cut off", "dusk", "with text"],
)
def test_a_fisheye_shows_the_floor_as_it_lies_from_above(image):
    above = FromAbove("barn")(Frame(START, image)).image
    height, width = above.shape[:2]
    assert height == width > 480
    # As far from the middle as on the floor, for each metre that it hangs high.
    red, green, blue = (place(above, colour) for colour in (RED, GREEN, BLUE))
    metre = 0.5 - red[1]
    assert 4 < 1 / metre < 4.5
    assert red == pytest.approx((0.5, 0.5 - metre), abs=0.01)
    assert green == pytest.approx((0.5 + metre, 0.5), abs=0.01)
    assert blue == pytest.approx((0.5, 0.5 + math.sqrt(3) * metre), abs=0.01)


def plain(light=120, shape=(480, 640, 3)):
    return np.full(shape, light, np.uint8)


def lit_by_itself():
    """Ever darker towards the corners, as a camera with its own light sees."""
    fades = cv2.getGaussianKernel(640, 90)
    return cv2.merge([cv2.normalize(fades @ fades.T, None, 0, 200, 32, cv2.CV_8U)] * 3)


def lit_nearby():
    """What is near is light all over, and it is black around it."""
    down, across = np.mgrid[:360, :640]
    away = np.hypot(across - 320, down - 180)
    return cv2.merge([np.clip((290 - away) * 2, 0, 200).astype(np.uint8)] * 3)


@pytest.mark.parametrize(
    "image",
    [
        plain(),
        plain(light=0),
        cv2.circle(plain(light=0), (300, 200), 60, (255,) * 3, -1),
        cv2.copyMakeBorder(plain(), 80, 80, 0, 0, cv2.BORDER_CONSTANT),
        lit_by_itself(),
        lit_nearby(),
    ],
    ids=["filled", "black", "lamp", "bars", "own light", "own light nearby"],
)
def test_the_picture_of_any_other_camera_stays_as_it_is(image):
    frame = Frame(START, image)
    assert FromAbove("barn")(frame) is frame


def test_a_fisheye_is_recognised_once_there_is_light_and_stays_so():
    from_above = FromAbove("barn")
    laid_out = []
    for minute, light in enumerate((5, 5, 120, 5)):
        frame = Frame(START + timedelta(minutes=minute), disc(light=light))
        laid_out.append(from_above(frame) is not frame)
    assert laid_out == [False, False, True, True]


def test_a_camera_wrongly_taken_for_a_fisheye_is_soon_shown_as_it_is():
    from_above = FromAbove("barn")
    half_black = plain()
    half_black[:, 400:] = 0
    laid_out = []
    for look, image in enumerate([disc(width=640), plain(5), *[half_black] * 4]):
        frame = Frame(START + timedelta(seconds=10 * look), image)
        laid_out.append(from_above(frame) is not frame)
    assert laid_out == [True, True, True, True, False, False]


def test_everything_after_a_live_camera_gets_the_picture_from_above(monkeypatch):
    class Camera:
        def isOpened(self):
            return True

        def grab(self):
            return True

        def retrieve(self):
            return True, disc()

        def release(self):
            pass

    monkeypatch.setattr(streams.cv2, "VideoCapture", lambda *_: Camera())
    pool = streams.StreamPool()
    source = pool.subscribe({"barn": "0"}, 240, retention=1, interval=0, whole=["barn"])
    with pool.open():
        batch = next(batch for batch in source.batches() if batch.frames)
    assert batch.frames["barn"][0].image.shape == (240, 240, 3)
    assert batch.originals["barn"].shape[1] > 480


def test_everything_after_a_file_gets_the_picture_from_above(tmp_path):
    path = tmp_path / "round.png"
    assert cv2.imwrite(str(path), disc())
    source = FileSource({"barn": str(path)}, width=240, interval=0, whole=["barn"])
    batch = next(source.batches())
    assert batch.frames["barn"][0].image.shape == (240, 240, 3)
    assert batch.originals["barn"].shape[1] > 480


def test_fisheye_caps_output_width_when_no_subscriber_asks_for_whole(monkeypatch):
    above = FromAbove("barn", width_max=320)(Frame(START, disc(960, 960, 480))).image
    assert above.shape == (320, 320, 3)
    red, green = (place(above, colour) for colour in (RED, GREEN))
    metre = 0.5 - red[1]
    assert 4 < 1 / metre < 4.5
    assert green == pytest.approx((0.5 + metre, 0.5), abs=0.015)

    class Camera:
        def isOpened(self):
            return True

        def grab(self):
            return True

        def retrieve(self):
            return True, disc(960, 960, 480)

        def release(self):
            pass

    requested_caps = []
    real_from_above = streams.FromAbove

    def spy_from_above(camera, *, width_max=None):
        requested_caps.append((camera, width_max))
        return real_from_above(camera, width_max=width_max)

    monkeypatch.setattr(streams, "FromAbove", spy_from_above)
    monkeypatch.setattr(streams.cv2, "VideoCapture", lambda *_: Camera())
    pool = streams.StreamPool()
    source = pool.subscribe({"barn": "0"}, 320, retention=1, interval=0)
    with pool.open():
        batch = next(batch for batch in source.batches() if batch.frames)
    assert batch.frames["barn"][0].image.shape == (320, 320, 3)
    assert requested_caps == [("barn", 320)]
