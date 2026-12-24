import gc
import subprocess
import sys
from datetime import datetime, timedelta
from unittest.mock import Mock
from weakref import ref

import cv2
import numpy as np
import pytest

from aidetector.adapters.media import MediaError
from aidetector.adapters.media.annotation import BOX, WHITE, YELLOW
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.media.images import (
    compress_jpeg,
    crop_observation,
    decode_jpeg,
    draw_boxes,
    encode_jpeg,
    observation_image,
    shrink_image,
)
from aidetector.adapters.media.video import encode_video
from aidetector.domain.models import (
    BoundingBox,
    Candidate,
    DetectionEvent,
    Individual,
    Observation,
)


def observation(*boxes):
    return Observation(
        datetime(2026, 1, 1),
        np.zeros((100, 160, 3), dtype=np.uint8),
        {"cow": 0.9},
        boxes=boxes,
    )


def coloured(image, colour):
    """Where a picture has exactly this red, green and blue."""
    return np.argwhere(np.all(image == colour[::-1], axis=2))


def event(color=0):
    image = np.full((8, 8, 3), color, dtype=np.uint8)
    return DetectionEvent("camera", (Observation(datetime(2026, 1, 1), image, {}),))


@pytest.fixture
def cropped_event():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    best = Observation(
        datetime(2026, 1, 1),
        image,
        {"cow": 0.9},
        (BoundingBox(10, 10, 40, 40, "cow", 0.9),),
    )
    return DetectionEvent("camera", (best,))


def test_crop_union_and_plot_preserve_the_original_pixels():
    original = observation(BoundingBox(10, 20, 30, 40), BoundingBox(50, 5, 80, 70))
    assert original.enclosing_box == BoundingBox(10, 5, 80, 70)
    crop = crop_observation(original, padding=0, plot=False)
    assert crop.shape == (65, 116, 3)
    plotted = draw_boxes(original)
    assert np.any(plotted != original.image)
    assert not np.any(original.image)


@pytest.mark.parametrize(
    "label, confidence, labelled",
    [
        ("cow", 0.934, True),
        ("Ярославна", 0.9, True),
        (None, 0.9, False),
        ("cow", None, True),
    ],
)
def test_a_box_is_drawn_in_its_colour_joined_to_what_it_holds(
    label, confidence, labelled
):
    original = observation(BoundingBox(10, 20, 80, 60, label, confidence))
    original.image.flags.writeable = False

    rendered = draw_boxes(original)

    assert rendered.shape == original.image.shape
    assert rendered.dtype == original.image.dtype
    assert not np.any(original.image)
    # Its sides in the box's colour, within a thin dark line.
    assert len(coloured(rendered[:, :9], BOX)) == 0
    assert len(coloured(rendered[30:50, 9:12], BOX)) == 60
    assert np.any(rendered[30:50, 8]) and np.any(rendered[30:50, 12])
    # Only what the detector named has a label, under the box.
    assert bool(np.any(rendered[63:])) == labelled
    assert not np.any(rendered[:18])


def test_a_label_stands_above_a_box_at_the_bottom_of_the_picture():
    rendered = draw_boxes(observation(BoundingBox(10, 40, 80, 95, "cow", 0.9)))
    assert np.any(rendered[25:38, 10:40])
    assert not np.any(draw_boxes(observation(BoundingBox(10, 40, 80, 95)))[:38])


@pytest.mark.parametrize(
    "box, clipped",
    [
        (BoundingBox(-10, -20, 30, 40), BoundingBox(0, 0, 30, 40)),
        (BoundingBox(150, 80, 180, 120), BoundingBox(150, 80, 159, 99)),
    ],
)
def test_annotations_clip_boxes_to_image_bounds(box, clipped):
    assert np.array_equal(
        draw_boxes(observation(box)), draw_boxes(observation(clipped))
    )


def named(track, name, place, *others, sure=False, date=datetime(2026, 1, 1)):
    candidates = tuple(Candidate(each, 0.4) for each in (name, *others))
    return Individual(
        track, "cow", "cow", f"{track:032x}", candidates, sure, ((date, place),)
    )


def dot(picture, colour):
    """Where the line of the only name with this colour ends: the farthest from
    that name, as (x, y)."""
    pixels = coloured(picture, colour)[:, ::-1]
    name = np.median(pixels, axis=0)
    return pixels[np.argmax(np.hypot(*(pixels - name).T))]


def free(*individuals):
    """A picture in which names have room beside whom they are of."""
    large = np.zeros((400, 640, 3), dtype=np.uint8)
    seen = Observation(datetime(2026, 1, 1), large, {})
    return draw_boxes(seen, individuals=individuals)


def test_a_picture_shows_the_name_of_each_individual_beside_it_with_a_line_to_it():
    original = observation(BoundingBox(10, 10, 150, 90, "mounting", 0.9))
    plain = draw_boxes(original)
    unnamed = Individual(
        1, "cow", "cow", "a" * 32, places=((original.date, (0.1, 0.2, 0.5, 0.8)),)
    )
    elsewhere = Individual(3, "cow", "cow", "c" * 32, (Candidate("233", 0.9),), True)
    # Nobody named yet, or not seen about then: nothing more is drawn.
    assert np.array_equal(draw_boxes(original, individuals=(unnamed, elsewhere)), plain)

    # A name it has is on yellow, and a guess on white. It leaves the individual
    # in sight, but for the line.
    place = (0.3, 0.4, 0.7, 0.9)
    sure = free(named(2, "Dörte", place, sure=True))
    assert dot(sure, YELLOW) == pytest.approx((320, 220), abs=6)
    body = np.any(sure[160:360, 192:448], axis=2)
    assert 0 < body.mean() < 0.02
    guess = free(named(2, "412", place, "87", "233"))
    assert dot(guess, WHITE) == pytest.approx((320, 220), abs=6)
    assert not len(coloured(guess, YELLOW))
    # Every name that it resembles takes more room.
    one = free(named(2, "412", place))
    assert np.ptp(coloured(guess, WHITE)[:, 1]) > np.ptp(coloured(one, WHITE)[:, 1])
    # Without room above, it goes to another side.
    high = free(named(2, "412", (0.3, 0, 0.7, 0.5), sure=True))
    assert not np.any(high[:40, 200:440])


def test_a_name_goes_where_it_covers_nobody_else():
    below = named(1, "412", (0.4, 0.5, 0.6, 0.9), sure=True)
    above = named(2, "87", (0.3, 0.05, 0.7, 0.45), sure=True)
    picture = np.any(free(above, below), axis=2)
    for left, top, right, bottom in ((192, 20, 448, 180), (256, 200, 384, 360)):
        # Only a line and its dot are on them.
        assert picture[top:bottom, left:right].mean() < 0.04


def test_names_stay_in_the_picture_and_do_not_cover_each_other():
    # Who is mounted is in the same place as who mounts it.
    pair = (
        named(1, "412", (0.2, 0.2, 0.8, 1), sure=True),
        named(2, "87", (0.25, 0.25, 0.85, 1)),
    )
    together = free(*pair)
    for colour, one in zip((YELLOW, WHITE), pair, strict=True):
        shown, whole = (len(coloured(p, colour)) for p in (together, free(one)))
        assert shown > 0.9 * whole
    corner = free(named(1, "412", (-0.1, -0.1, 0.1, 0.1), sure=True))
    cornered, wide = (
        np.ptp(coloured(p, YELLOW)[:, 1]) for p in (corner, free(pair[0]))
    )
    assert cornered >= wide


def test_a_part_of_a_picture_shows_the_names_whose_middle_is_in_it():
    original = observation(BoundingBox(80, 20, 150, 90, "mounting", 0.9))
    inside = named(1, "412", (0.6, 0.3, 0.8, 0.7), sure=True)
    outside = named(2, "87", (0.0, 0.3, 0.3, 0.8))
    part = draw_boxes(original, individuals=(inside, outside), region=(60, 0, 160, 100))
    assert part.shape == (100, 100, 3)
    # Where it is in the part, not in the whole picture.
    assert len(coloured(part, YELLOW)) and not len(coloured(part, WHITE))
    large = Observation(original.date, np.zeros((400, 640, 3), dtype=np.uint8), {})
    part = draw_boxes(large, individuals=(inside, outside), region=(240, 0, 640, 400))
    assert dot(part, YELLOW) == pytest.approx((448 - 240, 168), abs=6)
    # A crop is such a part, and one that is not drawn on shows no names.
    crop = crop_observation(original, padding=0, individuals=(inside, outside))
    assert crop.shape == (70, 124, 3)
    assert len(coloured(crop, YELLOW)) and not len(coloured(crop, WHITE))
    assert not np.any(
        crop_observation(original, padding=0, plot=False, individuals=(inside,))
    )


def test_a_name_follows_its_individual_between_the_moments_it_was_seen():
    started = datetime(2026, 1, 1)
    seen = Individual(
        1,
        "cow",
        "cow",
        "a" * 32,
        (Candidate("412", 0.9),),
        True,
        (
            (started, (0.3, 0.2, 0.5, 0.6)),
            (started + timedelta(seconds=0.5), (0.5, 0.2, 0.7, 0.6)),
        ),
    )

    def tag(seconds):
        picture = Observation(
            started + timedelta(seconds=seconds),
            np.zeros((400, 640, 3), dtype=np.uint8),
            {},
        )
        drawn = draw_boxes(picture, individuals=(seen,))
        return dot(drawn, YELLOW)[0] if len(coloured(drawn, YELLOW)) else None

    assert [tag(0), tag(0.25), tag(0.5), tag(1.5)] == pytest.approx(
        [256, 320, 384, 384], abs=6
    )
    assert tag(2) is None


def test_empty_reversed_and_fully_outside_boxes_leave_pixels_unchanged():
    original = observation(
        BoundingBox(20, 20, 20, 40),
        BoundingBox(40, 40, 20, 20),
        BoundingBox(-20, -20, -1, -1),
        BoundingBox(170, 110, 190, 130),
    )
    assert np.array_equal(draw_boxes(original), original.image)


def test_images_without_boxes_do_not_import_inference_or_copy_pixels(tmp_path):
    script = """
import sys
from datetime import datetime
import numpy as np
from aidetector.adapters.media.images import draw_boxes
from aidetector.domain.models import Observation
image = np.zeros((8, 8, 3), dtype=np.uint8)
assert draw_boxes(Observation(datetime(2026, 1, 1), image, {})) is image
assert 'ultralytics' not in sys.modules
assert 'torch' not in sys.modules
"""
    process = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert process.returncode == 0, process.stderr


def test_shrink_does_not_upscale_and_uses_even_dimensions():
    image = np.zeros((101, 401, 3), dtype=np.uint8)
    shrunk = shrink_image(image, 200)
    assert shrunk.shape == (50, 200, 3)
    assert shrink_image(shrunk, 400) is shrunk


def test_shrinking_to_half_averages_each_four_pixels_and_any_size_is_reached():
    image = np.random.default_rng(7).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    halved = image.reshape(48, 2, 64, 2, 3).mean(axis=(1, 3))
    assert np.abs(shrink_image(image, 64) - halved).max() <= 0.5
    quartered = image.reshape(24, 4, 32, 4, 3).mean(axis=(1, 3))
    assert np.abs(shrink_image(image, 32) - quartered).max() <= 1
    # Neither a whole number of times smaller, nor less than twice.
    for width, shape in ((70, (52, 70, 3)), (50, (38, 50, 3))):
        shrunk = shrink_image(image, width)
        assert shrunk.shape == shape
        # A flat picture stays flat however it is shrunk.
        assert np.all(shrink_image(np.full_like(image, 90), width) == 90)


def test_video_with_identical_timestamps_is_encodable(tmp_path):
    encoded = encode_video(
        (observation(), observation()), width=None, crf=28, padding=0.1
    )
    path = tmp_path / "event.mp4"
    path.write_bytes(encoded)
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FPS) == 1
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 2
    finally:
        capture.release()


def test_video_boxes_move_between_evaluated_frames(monkeypatch):
    drawn = []

    def record(observation, *, plot_boxes, **_options):
        drawn.append([(box.x1, box.x2, box.label) for box in plot_boxes])
        return observation.image

    monkeypatch.setattr("aidetector.adapters.media.video.crop_observation", record)
    started = datetime(2026, 1, 1)
    first = BoundingBox(0, 0, 10, 10, "cow", 0.9)
    second = BoundingBox(40, 0, 50, 10, "cow", 0.8)
    other = BoundingBox(100, 0, 110, 10, "calf", 0.7)

    def frame(seconds, *boxes, scored=True):
        return Observation(
            started + timedelta(seconds=seconds),
            np.zeros((20, 160, 3), dtype=np.uint8),
            {"cow": 0.9} if scored else {},
            boxes=boxes,
        )

    # Frames between evaluations carry the boxes of the next evaluated frame.
    # A frame whose evaluation found nothing carries none.
    encode_video(
        (
            frame(0, first, scored=False),
            frame(0.25, first),
            frame(0.4, scored=False),
            frame(0.5, second, other, scored=False),
            frame(1, second, other),
            frame(1.5, scored=False),
        ),
        width=None,
        crf=28,
        padding=0,
    )
    assert drawn == [
        [(0, 10, "cow")],
        [(0, 10, "cow")],
        [],
        [(13, 23, "cow"), (100, 110, "calf")],
        [(40, 50, "cow"), (100, 110, "calf")],
        [],
    ]


def test_video_bridges_a_short_gap_with_the_object_in_the_same_place(monkeypatch):
    drawn = []

    def record(observation, *, plot_boxes, **_options):
        drawn.append([(box.x1, box.label, box.confidence) for box in plot_boxes])
        return observation.image

    monkeypatch.setattr("aidetector.adapters.media.video.crop_observation", record)
    started = datetime(2026, 1, 1)
    here = BoundingBox(0, 0, 10, 10, "cow", 0.9)
    near = BoundingBox(4, 0, 14, 10, "cow", 0.8)
    away = BoundingBox(40, 0, 50, 10, "cow", 0.8)

    def frame(seconds, *boxes):
        return Observation(
            started + timedelta(seconds=seconds),
            np.zeros((20, 160, 3), dtype=np.uint8),
            {"cow": 0.9} if boxes else {},
            boxes=boxes,
        )

    # A gap of a second in the same place shows the box without a score; a
    # longer one, or one after which the cow is elsewhere, shows none.
    encode_video(
        (
            frame(0, here),
            frame(0.5),
            frame(1, near),
            frame(1.5),
            frame(3, near),
            frame(3.5),
            frame(4, away),
        ),
        width=None,
        crf=28,
        padding=0,
    )
    assert drawn == [
        [(0, "cow", 0.9)],
        [(2, "cow", None)],
        [(4, "cow", 0.8)],
        [],
        [(4, "cow", 0.8)],
        [],
        [(40, "cow", 0.8)],
    ]


def test_impossible_image_size_is_an_explicit_error():
    with pytest.raises(MediaError, match="cannot fit"):
        compress_jpeg(observation().image, 1)


def test_ffmpeg_that_cannot_start_is_a_media_error(monkeypatch):
    monkeypatch.setattr(
        "aidetector.adapters.media.video.get_ffmpeg_exe", lambda: "/nonexistent/ffmpeg"
    )
    with pytest.raises(MediaError, match="could not finish"):
        encode_video((observation(),), width=None, crf=28, padding=0.1)


def test_ffmpeg_discovery_failure_is_a_media_error(monkeypatch):
    def unavailable():
        raise RuntimeError("No ffmpeg exe could be found")

    monkeypatch.setattr("aidetector.adapters.media.video.get_ffmpeg_exe", unavailable)
    with pytest.raises(MediaError, match="FFmpeg is unavailable") as error:
        encode_video((observation(),), width=None, crf=28, padding=0.1)
    assert isinstance(error.value.__cause__, RuntimeError)


def test_preferred_aspect_ratio_never_cuts_off_the_detected_region():
    original = observation(BoundingBox(20, 0, 140, 100))
    crop = crop_observation(original, padding=0, plot=False)
    assert crop.shape == (100, 160, 3)


def _stand_in_for_ffmpeg(monkeypatch, script, *arguments):
    """Start this script wherever FFmpeg would start, with FFmpeg's command after it."""
    children = []
    start = subprocess.Popen

    def start_script(command, **options):
        process = start([sys.executable, "-c", script, *arguments, *command], **options)
        children.append(process)
        return process

    monkeypatch.setattr(
        "aidetector.adapters.media.video.subprocess.Popen", start_script
    )
    return children


def _clip(count):
    started = datetime(2026, 1, 1)
    return tuple(
        Observation(
            started + timedelta(seconds=index),
            np.full((240, 320, 3), index * 20, dtype=np.uint8),
            {},
        )
        for index in range(count)
    )


@pytest.mark.parametrize("limit", [600, 1])
def test_video_size_limit_feeds_every_attempt_the_whole_clip_and_bounds_attempts(
    monkeypatch, tmp_path, limit
):
    # Keeps what it is fed and answers with a file three bytes per pixel of width.
    script = """
import sys
from pathlib import Path
records, *command = sys.argv[1:]
scale = command[command.index("-vf") + 1]
width = int(scale.split("=")[1].split(":")[0])
fed = sys.stdin.buffer.read()
attempt = len(list(Path(records).iterdir()))
(Path(records) / f"{attempt:02d}-{width}").write_bytes(fed)
Path(command[-1]).write_bytes(b"x" * (width * 3))
"""
    _stand_in_for_ffmpeg(monkeypatch, script, str(tmp_path))
    clip = _clip(2)
    if limit == 1:
        with pytest.raises(MediaError, match="cannot fit"):
            encode_video(clip, width=None, crf=28, padding=0.1, data_max=limit)
    else:
        assert (
            len(encode_video(clip, width=None, crf=28, padding=0.1, data_max=limit))
            <= limit
        )
    records = sorted(tmp_path.iterdir())
    attempts = [int(record.name.split("-")[1]) for record in records]
    assert 1 < len(attempts) < 20
    assert attempts[-1] < attempts[0]
    whole = b"".join(frame.image.tobytes() for frame in clip)
    assert all(record.read_bytes() == whole for record in records)


def test_ffmpeg_that_refuses_the_clip_reports_its_own_diagnostic():
    with pytest.raises(MediaError, match="FFmpeg encoding failed: .*crf"):
        encode_video(_clip(3), width=None, crf=-5, padding=0.1)


def test_ffmpeg_that_stops_reading_is_stopped_at_the_time_limit(monkeypatch):
    children = _stand_in_for_ffmpeg(monkeypatch, "import time; time.sleep(60)")
    monkeypatch.setattr("aidetector.adapters.media.video.ENCODING_TIMEOUT", 0.2)
    with pytest.raises(MediaError, match="could not finish"):
        # More than a pipe holds, so feeding waits on the reader.
        encode_video(_clip(8), width=None, crf=28, padding=0.1)
    assert len(children) == 1 and children[0].returncode


def test_frame_that_cannot_be_prepared_stops_ffmpeg_and_is_the_error(monkeypatch):
    # Reads the whole clip and would then keep the event waiting.
    children = _stand_in_for_ffmpeg(
        monkeypatch, "import sys, time; sys.stdin.buffer.read(); time.sleep(60)"
    )
    unreadable = Observation(
        datetime(2026, 1, 1, 0, 0, 9), None, {}, encoded_image=b"not-a-jpeg"
    )
    with pytest.raises(MediaError, match="JPEG decoding failed"):
        encode_video((*_clip(1), unreadable), width=None, crf=28, padding=0.1)
    assert len(children) == 1 and children[0].returncode


def test_video_temporary_storage_errors_are_media_failures(monkeypatch):
    def unavailable(**kwargs):
        raise PermissionError("Temporary storage is read-only")

    monkeypatch.setattr(
        "aidetector.adapters.media.video.tempfile.TemporaryDirectory", unavailable
    )
    with pytest.raises(MediaError, match="Cannot prepare or read video data") as error:
        encode_video((observation(),), width=None, crf=28, padding=0.1)
    assert isinstance(error.value.__cause__, PermissionError)


def test_media_cache_does_not_keep_a_completed_event_or_its_pixels_alive():
    media = EventMedia()
    current = event()
    event_reference = ref(current)
    image_reference = ref(current.best.image)
    assert media.original(current).startswith(b"\xff\xd8")

    del current
    gc.collect()

    assert event_reference() is None
    assert image_reference() is None


def test_encodings_are_shared_within_an_event_and_replaced_for_the_next_one(
    monkeypatch,
):
    encodings = []

    def encode(image):
        encodings.append(int(image[0, 0, 0]))
        return bytes([image[0, 0, 0]])

    monkeypatch.setattr("aidetector.adapters.media.event_media.encode_jpeg", encode)
    media = EventMedia()
    first, second = event(10), event(20)
    assert media.original(first) == media.original(first) == b"\x0a"
    assert media.original(second) == b"\x14"
    del first
    gc.collect()
    assert media.original(second) == b"\x14"
    assert encodings == [10, 20]


def test_crops_keep_padding_and_annotation_variants_distinct(
    monkeypatch, cropped_event
):
    encoder = Mock(wraps=encode_jpeg)
    monkeypatch.setattr("aidetector.adapters.media.event_media.encode_jpeg", encoder)
    media = EventMedia()
    variants = [(0.1, True), (0.3, True), (0.3, False)]
    images = [
        media.crop(cropped_event, padding, plot=plot) for padding, plot in variants
    ]
    assert len(set(images)) == 3
    for (padding, plot), image in zip(variants, images, strict=True):
        assert media.crop(cropped_event, padding, plot=plot) == image
    assert encoder.call_count == 3


def test_video_cache_reuses_compatible_limits_and_changes_with_the_event(monkeypatch):
    encoder = Mock(side_effect=[b"first", b"second"])
    monkeypatch.setattr("aidetector.adapters.media.event_media.encode_video", encoder)
    media = EventMedia()
    settings = {"width": 1280, "crf": 28, "padding": 0.1}
    first, second = event(10), event(20)
    assert (
        media.video(first, **settings)
        == media.video(first, **settings, data_max=10)
        == b"first"
    )
    assert media.video(second, **settings) == b"second"
    del first
    gc.collect()
    assert media.video(second, **settings, data_max=10) == b"second"
    assert encoder.call_count == 2


def test_compressed_observations_render_images_and_video(tmp_path):
    started = datetime(2026, 1, 1)
    first_raw = np.full((64, 96, 3), 30, dtype=np.uint8)
    best_raw = np.full((64, 96, 3), 180, dtype=np.uint8)
    last_raw = np.full((64, 96, 3), 230, dtype=np.uint8)

    box_a = BoundingBox(10, 10, 40, 40, "cow", 0.9)
    box_b = BoundingBox(50, 10, 80, 50, "cow", 0.85)
    observations = (
        Observation(
            started,
            None,
            {},
            boxes=(box_a,),
            encoded_image=encode_jpeg(first_raw, quality=85),
        ),
        Observation(started + timedelta(seconds=1), best_raw, {"cow": 0.95}, (box_a,)),
        Observation(
            started + timedelta(seconds=2),
            None,
            {"cow": 0.8},
            boxes=(box_b,),
            encoded_image=encode_jpeg(last_raw, quality=85),
        ),
    )
    mixed = DetectionEvent("camera", observations)
    media = EventMedia()
    assert media.original(mixed).startswith(b"\xff\xd8")
    assert media.annotated(mixed).startswith(b"\xff\xd8")
    assert media.crop(mixed, 0.1) is not None

    encoded_only = DetectionEvent("camera", (observations[0],))
    assert media.original(encoded_only).startswith(b"\xff\xd8")

    video_bytes = encode_video(observations, width=None, crf=28, padding=0.1)
    path = tmp_path / "mixed.mp4"
    path.write_bytes(video_bytes)
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(1.0, abs=0.05)
    finally:
        capture.release()


def test_decode_jpeg_and_missing_observation_image_raise_media_error():
    with pytest.raises(MediaError, match="JPEG decoding failed"):
        decode_jpeg(b"not-a-jpeg")
    empty = Observation(datetime(2026, 1, 1), None, {"cow": 0.9})
    with pytest.raises(MediaError, match="no image data"):
        observation_image(empty)
