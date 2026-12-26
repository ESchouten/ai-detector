import base64
import gc
import weakref
from datetime import datetime

import numpy as np
import pytest

from aidetector.adapters.live_view import LiveView
from aidetector.adapters.media.images import decode_jpeg
from aidetector.adapters.sources.streams import CapturedFrame
from aidetector.domain.models import (
    BoundingBox,
    Candidate,
    Frame,
    Individual,
    Observation,
)


class Newest(dict):
    """What is sent when its turn comes: the newest under each key."""

    def send(self, key, message):
        self[key] = message

    def take(self):
        sent = [message().model_dump(mode="json") for message in self.values()]
        self.clear()
        return sent


@pytest.fixture
def newest():
    return Newest()


@pytest.fixture
def view(newest):
    return LiveView(newest.send)


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = 100.0

    monkeypatch.setattr("aidetector.adapters.live_view.monotonic", lambda: Clock.now)
    return Clock


def observation(track_id=17, outline=()):
    return Observation(
        datetime(2026, 1, 1),
        np.zeros((16, 24, 3), dtype=np.uint8),
        {"cow": 0.9},
        (BoundingBox(1, 2, 10, 12, "cow", 0.9, track_id, outline),),
    )


def test_nothing_is_made_of_a_camera_until_someone_watches_it_or_after(
    view, newest, clock
):
    show = view.observer("detector-1", 1)
    show("camera", observation())
    assert newest.take() == []
    view.watch(["other"], ["camera"])
    show("other", observation())
    assert newest.take() == []
    show("camera", observation())
    assert [frame["camera"] for frame in newest.take()] == ["camera"]
    view.watch(["camera"], [])
    clock.now += 1
    show("camera", observation())
    assert newest.take() == []


def test_each_detectors_boxes_go_with_the_size_of_the_picture_and_the_newest_wins(
    view, newest, clock
):
    view.watch([], ["camera"])
    first = view.observer("detector-1", 1)
    second = view.observer("detector-2", 60)
    first("camera", observation(20))
    second("camera", observation(80))
    clock.now += 0.125
    first("camera", observation(120))
    # Sooner than eight a second is not shown.
    clock.now += 0.05
    first("camera", observation(121))
    assert newest.take() == [
        {
            "type": "frame",
            "camera": "camera",
            "detector": detector,
            "valid_for": valid_for,
            "image": {"width": 24, "height": 16},
            "boxes": [
                {
                    "x1": 1,
                    "y1": 2,
                    "x2": 10,
                    "y2": 12,
                    "label": "cow",
                    "confidence": 0.9,
                    "track_id": track_id,
                    "outline": [],
                    "identity": None,
                }
            ],
        }
        for detector, track_id, valid_for in (
            ("detector-1", 120, 15.0),
            ("detector-2", 80, 185.0),
        )
    ]


class Register:
    def __init__(self):
        self.asked = []

    def identity(self, camera, track_id):
        self.asked.append((camera, track_id))
        if track_id != 7:
            return None
        return Individual(
            7,
            "cow",
            "cow",
            "a" * 32,
            (Candidate("412", 0.61), Candidate("233", 0.2)),
            True,
        )


def test_tracked_boxes_carry_who_they_are_when_they_are_sent(view, newest, clock):
    register = Register()
    view.watch([], ["camera"])
    show = view.observer("detector-1", 1, register)
    show("camera", observation(7))
    assert register.asked == []
    [frame] = newest.take()
    assert frame["boxes"][0]["identity"] == {
        "kind": "cow",
        "sighting": "a" * 32,
        "name": "412",
        "candidates": [
            {"name": "412", "score": 0.61},
            {"name": "233", "score": 0.2},
        ],
    }
    clock.now += 1
    show("camera", observation(None))
    [untracked] = newest.take()
    assert untracked["boxes"][0]["identity"] is None
    assert register.asked == [("camera", 7)]


def test_outlines_are_drawn_with_fewer_points(view, newest):
    # A square traced pixel by pixel along its sides.
    square = (
        *((x, 2) for x in range(2, 12)),
        *((12, y) for y in range(2, 12)),
        *((x, 12) for x in range(12, 2, -1)),
        *((2, y) for y in range(12, 2, -1)),
    )
    view.watch([], ["camera"])
    view.observer("detector-1", 1)("camera", observation(outline=square))
    [frame] = newest.take()
    outline = frame["boxes"][0]["outline"]
    assert sorted(outline) == [[2, 2], [2, 12], [12, 2], [12, 12]]


def test_pictures_of_watched_cameras_are_shown_eight_a_second(view, newest):
    frame = CapturedFrame(
        Frame(datetime(2026, 1, 1), np.zeros((960, 1920, 3), np.uint8))
    )
    view.give(["watched", "unwatched"])
    assert newest.take() == [{"type": "cameras", "cameras": ["unwatched", "watched"]}]
    view.watch(["watched"], ["unwatched"])
    assert view.wants("watched", 1.0)
    assert not view.wants("unwatched", 1.0)
    view.show("watched", frame, 1.0)
    view.show("unwatched", frame, 1.0)
    assert not view.wants("watched", 1.1)
    assert view.wants("watched", 1.125)
    [picture] = newest.take()
    assert (picture["type"], picture["camera"]) == ("picture", "watched")
    assert decode_jpeg(base64.b64decode(picture["jpeg"])).shape == (480, 960, 3)


def test_live_view_does_not_retain_observation_images_until_sent(view, newest):
    view.watch([], ["camera"])
    show = view.observer("detector-1", 1)
    obs = observation(7)
    ref = weakref.ref(obs.image)
    show("camera", obs)
    del obs
    gc.collect()
    assert ref() is None
    [frame] = newest.take()
    assert frame["image"] == {"width": 24, "height": 16}
    assert frame["boxes"][0]["track_id"] == 7
