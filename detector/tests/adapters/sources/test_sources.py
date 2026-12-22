import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Barrier, Event, Thread
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from aidetector.adapters.sources.files import FileSource
from aidetector.adapters.sources.streams import StreamPool, StreamSource
from aidetector.bootstrap import _publisher, build_source
from aidetector.configuration import Config, SourceConfig
from aidetector.following import read_sources
from tests.support.individuals import READER_RULES, cow
from tests.support.media import write_video


@pytest.mark.parametrize(
    "value", ["rtsp://camera/live.mp4", "0", "https://camera/stream"]
)
def test_live_source_classification_is_independent_of_the_url_suffix(tmp_path, value):
    config = SourceConfig.model_validate({"source": value})
    source = build_source(config, tmp_path, StreamPool())
    assert isinstance(source, StreamSource)
    assert source.sources == (value,)


def test_relative_file_paths_resolve_from_config_without_changing_cwd(tmp_path):
    config = SourceConfig.model_validate({"source": "clips/video.mp4"})
    source = build_source(config, tmp_path, StreamPool())
    assert isinstance(source, FileSource)
    assert source.sources == (str(tmp_path / "clips/video.mp4"),)


@pytest.mark.parametrize(
    "name",
    [
        "camera#1.png",
        pytest.param(
            "camera?1.png",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows filenames cannot contain '?'"
            ),
        ),
    ],
)
def test_local_image_names_are_not_parsed_as_urls(tmp_path, name):
    path = tmp_path / name
    assert cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))
    config = SourceConfig.model_validate({"source": name})
    source = build_source(config, tmp_path, StreamPool())
    batches = list(source.batches())
    assert list(batches[0].frames) == [str(path)]
    assert batches[1].finished_sources == (str(path),)


@pytest.mark.parametrize(("address", "raises"), [("rtsp://camera", False), ("0", True)])
def test_closing_wakes_a_reader_whose_camera_cannot_be_opened(
    monkeypatch, address, raises
):
    attempted = Event()

    def unavailable(*args):
        attempted.set()
        if raises:
            raise cv2.error("camera backend unavailable")
        return SimpleNamespace(isOpened=lambda: False, release=lambda: None)

    monkeypatch.setattr(
        "aidetector.adapters.sources.streams.cv2.VideoCapture", unavailable
    )
    streams = StreamPool()
    source = streams.subscribe((address,), width=1280, retention=15, interval=0)
    with streams.open(), ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(lambda: list(source.batches()))
        try:
            assert attempted.wait(2)
        finally:
            source.close()
        assert task.result(timeout=2) == []


def test_partial_capture_startup_stops_the_threads_that_already_started(monkeypatch):
    threads = []

    def unavailable(*args):
        raise cv2.error("camera backend unavailable")

    def cannot_start():
        raise RuntimeError("Cannot start another capture thread")

    def create_thread(**kwargs):
        thread = Thread(**kwargs)
        if threads:
            monkeypatch.setattr(thread, "start", cannot_start)
        threads.append(thread)
        return thread

    monkeypatch.setattr(
        "aidetector.adapters.sources.streams.cv2.VideoCapture", unavailable
    )
    monkeypatch.setattr("aidetector.adapters.sources.streams.Thread", create_thread)
    streams = StreamPool()
    source = streams.subscribe(
        ("rtsp://first", "rtsp://second"), width=1280, retention=15, interval=0
    )
    with pytest.raises(RuntimeError, match="Cannot start another capture thread"):
        with streams.open():
            next(source.batches())
    assert not threads[0].is_alive(), "Partial startup left a capture thread alive"


def test_concurrent_capture_failures_are_all_reported(monkeypatch, caplog):
    started = Barrier(2)

    def broken_capture(source):
        started.wait(timeout=5)
        raise TypeError(f"Capture {source} failed")

    monkeypatch.setattr(
        "aidetector.adapters.sources.streams.cv2.VideoCapture", broken_capture
    )
    streams = StreamPool()
    source = streams.subscribe(("0", "1"), width=1280, retention=15, interval=0)
    with pytest.raises(TypeError, match="Capture [01] failed"), streams.open():
        next(source.batches())
    assert "Capture 0 failed" in caplog.text
    assert "Capture 1 failed" in caplog.text


def test_file_sampling_uses_media_time_instead_of_sleeping(tmp_path):
    video = tmp_path / "input.avi"
    write_video(video, frames=12, fps=10)
    source = FileSource(
        (str(video),), width=1280, interval=0.5, started_at=datetime(2026, 1, 1)
    )
    dates = [
        batch.frames[str(video)][0].date for batch in source.batches() if batch.frames
    ]
    assert [date.isoformat() for date in dates] == [
        "2026-01-01T00:00:00",
        "2026-01-01T00:00:00.500000",
        "2026-01-01T00:00:01",
    ]


def test_sampling_at_the_frame_rate_does_not_drop_frames_to_rounding(tmp_path):
    video = tmp_path / "input.avi"
    write_video(video, frames=12, fps=10)
    source = FileSource((str(video),), width=1280, interval=0.1)
    assert len([batch for batch in source.batches() if batch.frames]) == 12


def test_a_file_source_also_gives_a_picture_as_it_is_in_the_file_where_asked(tmp_path):
    video, other = tmp_path / "input.avi", tmp_path / "other.avi"
    write_video(video, frames=2)
    write_video(other, frames=2)
    source = FileSource(
        (str(video), str(other)), width=32, interval=0, whole=(str(video),)
    )
    batches = [batch for batch in source.batches() if batch.frames]
    assert [
        {name: frames[0].image.shape for name, frames in batch.frames.items()}
        for batch in batches
    ] == [{str(video): (24, 32, 3)}] * 2 + [{str(other): (24, 32, 3)}] * 2
    assert [
        {name: image.shape for name, image in batch.originals.items()}
        for batch in batches
    ] == [{str(video): (48, 64, 3)}] * 2 + [{}] * 2


def test_a_detector_gets_whole_pictures_of_the_cameras_a_reader_reads(tmp_path):
    reader = {"finder": "words.pt", "reader": "reader.onnx", **READER_RULES}
    follows = {"model": "seg.pt", "task": "segment", "tracking": True}

    def read(cameras):
        tag = reader if cameras is None else reader | {"cameras": cameras}
        config = Config.model_validate(
            {
                "individuals": cow(providers={"readers": {"ear-tag": tag}}),
                "detectors": [
                    {"detection": {"source": ["pen.mp4", "yard.mp4"]}, "yolo": follows},
                    # It follows no individuals, so nothing is read from its pictures.
                    {"detection": {"source": ["yard.mp4"]}, "yolo": {"model": "a.pt"}},
                ],
            }
        )
        return [
            read_sources(config.individuals, detector) for detector in config.detectors
        ]

    assert read(["yard.mp4"]) == [["yard.mp4"], []]
    assert read(None) == [["pen.mp4", "yard.mp4"], []]
    assert read([]) == [[], []]

    # A file's pictures are asked of it where it was found.
    detection = SourceConfig.model_validate({"source": ["pen.mp4", "yard.mp4"]})
    source = build_source(detection, tmp_path, StreamPool(), whole=["yard.mp4"])
    assert source.whole == {str(tmp_path / "yard.mp4")}
    cameras = SourceConfig.model_validate({"source": ["rtsp://pen", "rtsp://yard"]})
    live = build_source(cameras, tmp_path, StreamPool(), whole=["rtsp://yard"])
    assert live.whole == {"rtsp://yard"}

    # And whoever follows the individuals is handed them.
    handed = []
    follower = SimpleNamespace(observe=lambda *given: handed.append(given))
    publish = _publisher(None, "detector-1", ["rtsp://yard"], follower)
    publish("rtsp://yard", "observation", "picture")
    assert handed == [("rtsp://yard", "observation", "picture")]
