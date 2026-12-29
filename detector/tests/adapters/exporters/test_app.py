import base64
from datetime import datetime, timedelta

import cv2
import numpy as np

from aidetector.adapters.exporters.app import CLIP_MAX, AppExporter
from aidetector.adapters.media.event_media import EventMedia
from aidetector.domain.models import (
    BoundingBox,
    DetectionEvent,
    EventResult,
    Observation,
    ValidationResult,
    ValidationStatus,
)

AT = datetime(2026, 12, 29, 6, 30)


def an_event(seconds, best, a_second=16):
    """Something is in the right half of a busy picture, best seen after so
    many seconds."""
    barn = np.random.default_rng(1).integers(0, 255, (360, 640, 3), dtype=np.uint8)

    def seen(number):
        after = number / a_second
        return Observation(
            AT + timedelta(seconds=after),
            np.roll(barn, number, axis=1),
            {"cow": 0.9 if after == best else 0.5},
            (BoundingBox(400, 100, 600, 300, "cow", 0.5),),
        )

    observations = tuple(map(seen, range(seconds * a_second + 1)))
    return EventResult(
        DetectionEvent("barn", observations),
        ValidationResult(ValidationStatus.APPROVED),
        id="a" * 32,
        detector="heat",
    )


def told(result):
    messages = []
    AppExporter(messages.append, EventMedia()).export(result)
    return messages


def played(mp4, tmp_path):
    file = tmp_path / "clip.mp4"
    file.write_bytes(base64.b64decode(mp4))
    clip = cv2.VideoCapture(str(file))
    frames = clip.get(cv2.CAP_PROP_FRAME_COUNT)
    return frames, frames / clip.get(cv2.CAP_PROP_FPS), clip.read()[1]


def test_phones_get_the_best_picture_and_then_a_clip_that_is_small(tmp_path):
    alert, clip = told(an_event(seconds=20, best=15))
    assert alert.event.event_id == clip.event_id == "a" * 32
    assert (alert.event.detector, alert.event.camera) == ("heat", "barn")
    jpeg = np.frombuffer(base64.b64decode(alert.jpeg), dtype=np.uint8)
    height, width = cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape[:2]
    # Of the picture only what is around the cow.
    assert (width, height) == (569, 320)
    assert len(base64.b64decode(clip.mp4)) <= CLIP_MAX
    frames, seconds, _ = played(clip.mp4, tmp_path)
    assert frames <= 64 and 7 < seconds < 9


def test_a_short_event_is_shown_whole(tmp_path):
    _, clip = told(an_event(seconds=2, best=0))
    frames, seconds, _ = played(clip.mp4, tmp_path)
    assert (frames, round(seconds)) == (33, 2)
