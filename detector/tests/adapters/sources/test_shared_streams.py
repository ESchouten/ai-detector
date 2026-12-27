import json
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from queue import Queue
from threading import Event, Semaphore

import cv2
import numpy as np
import pytest

from aidetector.adapters.exporters.disk import DiskExporter
from aidetector.adapters.media.images import shrink_image
from aidetector.adapters.sources import streams
from aidetector.adapters.sources.streams import CapturedFrame, StreamPool, StreamSource
from aidetector.bootstrap import run_application
from aidetector.configuration.settings import Config
from aidetector.domain.models import Frame
from tests.support.onnx_model import write_detection_model

STARTED = datetime(2026, 1, 1)


class Camera:
    """Drive a capture with explicit frames and barriers, without timing sleeps."""

    def __init__(self):
        self.inputs = Queue()
        self.opened = Event()
        self.opens = 0
        self.releases = 0
        self.retrieved = []
        self._decoded = None

    def isOpened(self):
        return True

    def grab(self):
        item = self.inputs.get(timeout=5)
        while isinstance(item, Event):
            item.set()
            item = self.inputs.get(timeout=5)
        if isinstance(item, Exception):
            raise item
        self._decoded = item
        return item is not None

    def retrieve(self):
        self.retrieved.append(int(self._decoded[0, 0, 0]))
        return True, self._decoded

    def release(self):
        self.releases += 1

    def send(self, value):
        self.inputs.put(np.full((64, 64, 3), value, dtype=np.uint8))

    def flush(self):
        reached = Event()
        self.inputs.put(reached)
        assert reached.wait(3), "Capture did not publish the preceding frames"

    def finish(self):
        self.inputs.put(None)


@pytest.fixture
def cameras(monkeypatch):
    devices = {str(index): Camera() for index in range(3)}

    def open_camera(source, *args):
        camera = devices[str(source)]
        camera.opens += 1
        camera.opened.set()
        return camera

    monkeypatch.setattr(
        "aidetector.adapters.sources.streams.cv2.VideoCapture", open_camera
    )
    return devices


@contextmanager
def running(streams, cameras):
    with streams.open():
        try:
            yield
        finally:
            for camera in cameras.values():
                camera.finish()


def captured(instant=0, size=64, value=0):
    image = np.full((size, size, 3), value, dtype=np.uint8)
    return CapturedFrame(Frame(STARTED + timedelta(seconds=instant), image))


def pixels(batch, source):
    return [int(frame.image[0, 0, 0]) for frame in batch.frames[source]]


def test_capture_status_tracks_decoded_frames_and_disconnects(cameras):
    reports = []
    offline = Event()

    def report(event):
        reports.append(event)
        if event.kind == "offline":
            offline.set()

    streams = StreamPool(report)
    streams.subscribe({"0": "0"}, width=1280, retention=15, interval=0)
    with running(streams, cameras):
        camera = cameras["0"]
        camera.send(1)
        camera.flush()
        assert reports[0].kind == "frame"
        assert reports[0].camera == "0"
        camera.send(2)
        camera.flush()
        assert reports[1].detail == "64 × 64"
        camera.finish()
        assert offline.wait(3), "A failed capture read did not report disconnection"
        assert reports[-1].kind == "offline"


def test_frames_no_subscription_keeps_are_decoded_but_not_converted(
    cameras, monkeypatch
):
    now = [0.0]
    monkeypatch.setattr("aidetector.adapters.sources.streams.monotonic", lambda: now[0])
    streams = StreamPool()
    sampled = streams.subscribe({"0": "0"}, width=1280, retention=1, interval=2.5)
    batches = sampled.batches()
    camera = cameras["0"]
    with running(streams, cameras):
        for second, value in enumerate(range(1, 6)):
            now[0] = float(second)
            camera.send(value)
            camera.flush()
        assert pixels(next(batches), "0") == [4]
    assert camera.retrieved == [1, 4]


class Viewer:
    def __init__(self, every):
        self.every = every
        self.shown = []

    def wants(self, source, sampled_at):
        return sampled_at % self.every == 0

    def show(self, source, frame, sampled_at):
        if self.wants(source, sampled_at):
            self.shown.append((source, int(frame.original.image[0, 0, 0])))


def test_a_viewer_gets_the_frames_it_wants_besides_a_detectors_samples(
    cameras, monkeypatch
):
    now = [0.0]
    monkeypatch.setattr("aidetector.adapters.sources.streams.monotonic", lambda: now[0])
    viewer = Viewer(every=2)
    streams = StreamPool(viewer=viewer)
    streams.subscribe({"0": "0"}, width=1280, retention=1, interval=3)
    assert streams.cameras == ("0",)
    camera = cameras["0"]
    with running(streams, cameras):
        for second, value in enumerate(range(1, 6)):
            now[0] = float(second)
            camera.send(value)
            camera.flush()
    assert viewer.shown == [("0", 1), ("0", 3), ("0", 5)]
    assert camera.retrieved == [1, 3, 4, 5]


def test_one_camera_feeds_fast_and_slow_detectors_without_consuming_each_others_frames(
    cameras, monkeypatch
):
    # A batch that takes long thins out the frames for the next, also when it is
    # the computer that stalls.
    monkeypatch.setattr("aidetector.adapters.sources.streams.monotonic", lambda: 0.0)
    streams = StreamPool()
    fast = streams.subscribe({"0": "0"}, width=1280, retention=2, interval=0)
    slow = streams.subscribe({"0": "0"}, width=1280, retention=3, interval=0)
    fast_batches, slow_batches = fast.batches(), slow.batches()
    camera = cameras["0"]
    with running(streams, cameras):
        for value in range(1, 6):
            camera.send(value)
            camera.flush()
            assert pixels(next(fast_batches), "0") == [value]
        assert pixels(next(slow_batches), "0") == [3, 4, 5]
        fast.close()
        camera.send(6)
        camera.flush()
        assert pixels(next(slow_batches), "0") == [6]
        assert list(fast_batches) == []
        assert camera.opens == 1
        assert camera.releases == 0
    assert camera.releases == 1
    assert list(slow_batches) == []


def test_overlapping_source_groups_open_each_camera_once_and_share_read_only_pixels(
    cameras,
):
    streams = StreamPool()
    first = streams.subscribe(
        {"0": "0", "1": "1"}, width=1280, retention=15, interval=0
    )
    second = streams.subscribe(
        {"1": "1", "2": "2"}, width=1280, retention=15, interval=0
    )
    with running(streams, cameras):
        for source, camera in cameras.items():
            camera.send(int(source))
            camera.flush()
        left, right = next(first.batches()), next(second.batches())
        assert set(left.frames) == {"0", "1"}
        assert set(right.frames) == {"1", "2"}
        assert left.frames["1"][0].image is right.frames["1"][0].image
        assert left.frames["1"][0].date == right.frames["1"][0].date
        with pytest.raises(ValueError, match="read-only"):
            left.frames["1"][0].image[0, 0, 0] = 99
        assert pixels(right, "1") == [1]
        assert [camera.opens for camera in cameras.values()] == [1, 1, 1]
    assert [camera.releases for camera in cameras.values()] == [1, 1, 1]


def test_each_subscription_keeps_its_own_sampling_resolution_and_retention():
    fast = StreamSource(("0",), width=32, retention=3, interval=0)
    slow = StreamSource(("0",), width=16, retention=2, interval=1)
    for instant in (0, 0.5, 1, 1.5, 2):
        frame = captured(instant)
        fast.publish("0", frame, instant)
        slow.publish("0", frame, instant)
    fast_frames = next(fast.batches()).frames["0"]
    slow_frames = next(slow.batches()).frames["0"]
    assert [(frame.date - STARTED).total_seconds() for frame in fast_frames] == [
        1,
        1.5,
        2,
    ]
    assert [(frame.date - STARTED).total_seconds() for frame in slow_frames] == [
        1.5,
        2,
    ]
    assert all(frame.image.shape == (32, 32, 3) for frame in fast_frames)
    assert all(frame.image.shape == (16, 16, 3) for frame in slow_frames)
    assert all(
        not frame.image.flags.writeable for frame in (*fast_frames, *slow_frames)
    )


def test_a_subscription_also_gives_a_sample_as_the_camera_gave_it_where_asked():
    source = StreamSource(("0", "1"), width=16, retention=2, interval=1, whole=("0",))
    batches = source.batches()

    def publish(camera, instant):
        frame = captured(instant, value=int(instant * 10))
        source.publish(camera, frame, instant)
        return frame.original.image

    publish("0", 0.5)
    sampled = publish("0", 1)
    publish("1", 1)
    batch = next(batches)
    # The shrunk frames as before, and the sample itself whole, of the one
    # camera it was asked of.
    assert [frame.image.shape for frame in batch.frames["0"]] == [(16, 16, 3)] * 2
    assert set(batch.originals) == {"0"}
    assert batch.originals["0"] is sampled
    assert batch.frames["0"][-1].image[0, 0, 0] == sampled[0, 0, 0] == 10
    # It is given once: the next batch has only what came since.
    publish("1", 2)
    assert next(batches).originals == {}
    source.close()


def test_an_interval_keeps_frames_between_samples_for_a_smooth_video():
    source = StreamSource(("0",), width=1280, retention=4, interval=1)
    batches = source.batches()

    def publish(*instants):
        for instant in instants:
            _publish_at(source, "0", instant)

    def seconds(batch):
        return [(frame.date - STARTED).total_seconds() for frame in batch.frames["0"]]

    publish(0)
    assert seconds(next(batches)) == [0]
    # Evenly spread over the interval; the frame after the sample waits for the next.
    publish(0.1, 0.25, 0.5, 0.75, 1, 1.25)
    assert seconds(next(batches)) == [0.25, 0.5, 0.75, 1]
    publish(1.5, 1.75, 2)
    assert seconds(next(batches)) == [1.25, 1.5, 1.75, 2]
    source.close()


def test_sampling_one_camera_does_not_suppress_another_camera():
    source = StreamSource(("0", "1"), width=1280, retention=15, interval=2)
    frame = captured()
    source.publish("0", frame, 0)
    source.publish("0", frame, 1)
    source.publish("1", frame, 1)
    batch = next(source.batches())
    assert set(batch.frames) == {"0", "1"}
    assert len(batch.frames["0"]) == len(batch.frames["1"]) == 1


def _publish_at(source: StreamSource, camera: str, instant: float) -> None:
    source.publish(camera, captured(instant, size=8), instant)


def test_a_slow_batch_spreads_the_frames_kept_for_the_next(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("aidetector.adapters.sources.streams.monotonic", lambda: now[0])
    source = StreamSource(("0",), width=1280, retention=4, interval=0)
    batches = source.batches()
    source.publish("0", captured(), 0.0)
    assert pixels(next(batches), "0") == [0]
    for expected in ([7, 8, 9, 10], [13, 15, 18, 20]):
        for _ in range(10):
            now[0] += 0.1
            index = round(now[0] * 10)
            source.publish("0", captured(now[0], value=index), now[0])
        assert pixels(next(batches), "0") == expected


def test_a_slow_batch_does_not_hold_up_the_only_frame_that_is_kept(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("aidetector.adapters.sources.streams.monotonic", lambda: now[0])
    source = StreamSource(("0",), width=8, retention=1, interval=0.1)
    batches = source.batches()
    _publish_at(source, "0", 0.0)
    next(batches)
    now[0] = 2.0
    for instant in (2.0, 2.1, 2.2):
        assert source.wants("0", instant)
        _publish_at(source, "0", instant)
        next(batches)


def test_cameras_are_sampled_at_the_same_moments_whatever_their_phase():
    source = StreamSource(("0", "1"), width=8, retention=1, interval=0.2)
    sampled: dict[str, list[float]] = {"0": [], "1": []}
    batches = source.batches()
    # Two cameras at 15 frames a second, a third of a frame apart.
    for step in range(45):
        for camera, phase in (("0", 0.01), ("1", 0.033)):
            _publish_at(source, camera, phase + step / 15)
        if step % 5 == 4:
            batch = next(batches)
            for camera, frames in batch.frames.items():
                sampled[camera] += [
                    (frame.date - STARTED).total_seconds() for frame in frames
                ]
    # Each sample is the first frame on or after a multiple of the interval.
    for camera in sampled:
        assert all(
            0 <= instant - 0.2 * math.floor(instant / 0.2 + 1e-9) < 1 / 15
            for instant in sampled[camera]
        ), (camera, sampled[camera])
    assert len(sampled["0"]) == len(sampled["1"]) == 9
    source.close()


def test_a_batch_waits_briefly_for_the_other_cameras_due_at_the_same_moment(
    monkeypatch,
):
    monkeypatch.setattr(streams, "GATHER_SECONDS", 50)
    source = StreamSource(("0", "1"), width=8, retention=1, interval=100)
    batches = source.batches()
    _publish_at(source, "0", 0)
    _publish_at(source, "1", 0)
    assert set(next(batches).frames) == {"0", "1"}
    _publish_at(source, "0", 100)
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(lambda: next(batches))
        # Camera 1 delivers its sample for the same moment while the batch
        # waits; without waiting it would go to inference on its own.
        _publish_at(source, "1", 101)
        assert set(waiting.result(timeout=40).frames) == {"0", "1"}
    source.close()


def test_a_wait_that_ends_without_any_sample_gives_an_empty_batch(monkeypatch):
    waits = []

    def wait_for(predicate, timeout=None):
        # The wait for a first sample times out with nothing delivered.
        waits.append(timeout)
        return predicate()

    source = StreamSource(("0", "1"), width=8, retention=1, interval=0.2)
    monkeypatch.setattr(source._condition, "wait_for", wait_for)
    batch = next(source.batches())
    assert batch.frames == {}
    assert waits == [0.5]
    source.close()


def test_a_camera_that_missed_two_moments_does_not_hold_the_others_up(monkeypatch):
    monkeypatch.setattr(streams, "GATHER_SECONDS", 3600)
    source = StreamSource(("0", "1"), width=8, retention=3, interval=100)
    batches = source.batches()
    _publish_at(source, "0", 0)
    _publish_at(source, "1", 0)
    next(batches)
    for instant in (100, 200, 300):
        _publish_at(source, "0", instant)
    with ThreadPoolExecutor(1) as pool:
        assert set(pool.submit(lambda: next(batches)).result(timeout=20).frames) == {
            "0"
        }
    source.close()


def test_resized_frames_are_shared_by_width_without_changing_pixels(cameras):
    streams = StreamPool()
    subscribers = [
        streams.subscribe({"0": "0"}, width=width, retention=15, interval=0)
        for width in (32, 33, 16)
    ]
    batches = [source.batches() for source in subscribers]
    image = np.random.default_rng(42).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    with running(streams, cameras):
        cameras["0"].inputs.put(image)
        cameras["0"].flush()
        frames = [next(batch).frames["0"][0] for batch in batches]
        assert frames[0] is frames[1]
        for frame, width in zip(frames, (32, 33, 16), strict=True):
            np.testing.assert_array_equal(frame.image, shrink_image(image, width))
            assert not frame.image.flags.writeable
        cameras["0"].send(123)
        cameras["0"].flush()
        updated = next(batches[0]).frames["0"][0]
        assert updated is not frames[0]
        assert np.all(updated.image == 123)
        np.testing.assert_array_equal(frames[0].image, shrink_image(image, 32))


def test_skipped_samples_do_not_resize_and_same_width_resizes_only_once(monkeypatch):
    resize = cv2.resize
    sizes = []

    def record_resize(image, size, **kwargs):
        sizes.append(size)
        return resize(image, size, **kwargs)

    monkeypatch.setattr(cv2, "resize", record_resize)
    subscribers = [
        StreamSource(("0",), width=32, retention=15, interval=1) for _ in range(2)
    ]
    # Frames closer together than the interval spread over the retention are skipped.
    for instant in (0, 0.05, 1):
        frame = captured()
        for source in subscribers:
            source.publish("0", frame, instant)
    assert sizes == [(32, 32), (32, 32)]
    for source in subscribers:
        source.close()
        source.publish("0", captured(), 2)
    assert len(sizes) == 2


def test_one_camera_does_not_wait_while_another_camera_is_shrunk(monkeypatch):
    resize = cv2.resize
    shrinking, shrunk = Event(), Event()

    def slow_resize(image, size, **kwargs):
        shrinking.set()
        assert shrunk.wait(10)
        return resize(image, size, **kwargs)

    monkeypatch.setattr(cv2, "resize", slow_resize)
    source = StreamSource(("large", "small"), width=32, retention=15, interval=0)
    large, small = captured(), captured(size=32)
    batches = source.batches()
    with ThreadPoolExecutor(max_workers=2) as workers:
        slow = workers.submit(source.publish, "large", large, 1)
        assert shrinking.wait(10)
        try:
            workers.submit(source.publish, "small", small, 1).result(timeout=10)
            assert set(next(batches).frames) == {"small"}
        finally:
            shrunk.set()
        slow.result(timeout=10)
    assert set(next(batches).frames) == {"large"}


def test_shared_capture_failure_reaches_every_subscriber(cameras):
    streams = StreamPool()
    first = streams.subscribe({"0": "0"}, width=1280, retention=15, interval=0)
    second = streams.subscribe({"0": "0"}, width=1280, retention=15, interval=0)
    with running(streams, cameras), ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(next, source.batches()) for source in (first, second)]
        cameras["0"].inputs.put(TypeError("Decoder failed unexpectedly"))
        for task in tasks:
            with pytest.raises(TypeError, match="Decoder failed unexpectedly"):
                task.result(timeout=3)
    assert cameras["0"].opens == cameras["0"].releases == 1


def test_reconnection_is_shared_by_subscribers(cameras, caplog):
    caplog.set_level("INFO")
    streams = StreamPool()
    first = streams.subscribe({"0": "0"}, width=1280, retention=15, interval=0)
    second = streams.subscribe({"0": "0"}, width=1280, retention=15, interval=0)
    left, right = first.batches(), second.batches()
    camera = cameras["0"]
    with running(streams, cameras):
        camera.send(1)
        camera.flush()
        assert pixels(next(left), "0") == pixels(next(right), "0") == [1]
        camera.finish()
        camera.send(2)
        camera.flush()
        assert pixels(next(left), "0") == pixels(next(right), "0") == [2]
        assert camera.opens == 2
    assert camera.releases == 2
    openings = [
        message
        for message in caplog.messages
        if "opening 0 for 2 detector(s)" in message
    ]
    assert len(openings) == 2
    assert "attempt=1" in openings[0]
    assert "attempt=2" in openings[1]
    assert (
        sum(
            "receiving 64x64 frames; dtype=uint8" in message
            for message in caplog.messages
        )
        == 2
    )


@pytest.mark.parametrize("use_yolo", [False, True])
def test_application_shares_capture_across_detectors_and_archives_for_both(
    tmp_path, monkeypatch, cameras, use_yolo
):
    stop = Event()
    delivered = {label: Event() for label in ("first", "second")}
    original_export = DiskExporter.export

    def record_export(exporter, result):
        original_export(exporter, result)
        delivered[exporter.config.directory].set()

    monkeypatch.setattr(DiskExporter, "export", record_export)
    inferred = Semaphore(0)

    def report(event):
        if event.kind == "inference":
            inferred.release()

    model = tmp_path / "model.onnx"
    if use_yolo:
        write_detection_model(model)
    config = Config.model_validate(
        {
            "cameras": {"0": {"source": "0"}},
            "detectors": {
                label: {
                    "cameras": {"0": {}},
                    "yolo": {
                        "model": str(model),
                        "imgsz": 64,
                        "frames_min": 1,
                        "timeout": 0.01,
                        "tracking": True,
                    }
                    if use_yolo
                    else None,
                    "exporters": {"disk": {"directory": label}},
                }
                for label in delivered
            },
            "onnx": {"provider": "CPUExecutionProvider"},
        }
    )
    with ThreadPoolExecutor(max_workers=1) as workers:
        task = workers.submit(run_application, config, tmp_path, tmp_path, stop, report)
        try:
            # Both real models and first-use SDK imports finish before capture starts.
            assert cameras["0"].opened.wait(30)
            cameras["0"].send(50)
            if use_yolo:
                # The tracker shows an object from its second picture, so both
                # detectors take the first before the second comes.
                assert all(inferred.acquire(timeout=30) for _ in delivered)
                cameras["0"].send(50)
            assert all(event.wait(3) for event in delivered.values())
        finally:
            stop.set()
            cameras["0"].finish()
        stats = task.result(timeout=5)
    assert [item.events for item in stats] == [1, 1]
    assert cameras["0"].opens == cameras["0"].releases == 1
    for label in delivered:
        [metadata] = (tmp_path / "detections" / label).glob(
            "unvalidated/*/metadata.json"
        )
        assert json.loads(metadata.read_text())["detections"] == 1
        assert metadata.with_name("best.jpg").stat().st_size > 0
