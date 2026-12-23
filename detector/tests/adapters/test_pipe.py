import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

import pytest

from aidetector.adapters.exporters.telegram import Wording
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.pipe import Pipe, follow
from aidetector.application.ports import StatusEvent
from aidetector.bootstrap import build_destinations
from aidetector.configuration.settings import Config
from aidetector.contract.messages import LiveCameras, Stop, Watch
from tests.support.managed import messages


class Output(BytesIO):
    """What an application read, which can take its time."""

    def __init__(self):
        super().__init__()
        self.reading = Event()
        self.writing = Event()
        self.reading.set()

    def write(self, line):
        self.writing.set()
        assert self.reading.wait(5)
        return super().write(line)

    def sent(self, kind="status"):
        return messages(self.getvalue().decode(), kind)


@pytest.fixture
def output():
    return Output()


@pytest.fixture
def pipe(output):
    return Pipe(output)


def test_a_status_is_told_at_once_and_what_every_picture_says_once_a_second(
    pipe, output
):
    with pipe.open():
        for _ in range(30):
            pipe.report(StatusEvent("frame", "camera"))
        pipe.report(StatusEvent("delivery", "camera"))
    records = output.sent()
    assert [record["event"] for record in records] == ["frame", "delivery"]
    assert all(record["camera"] == "camera" for record in records)


def test_concurrent_workers_send_intact_records_of_each_camera(pipe, output):
    with pipe.open(), ThreadPoolExecutor(max_workers=4) as workers:
        list(
            workers.map(
                lambda camera: pipe.report(StatusEvent("frame", str(camera))),
                range(100),
            )
        )
    records = output.sent()
    assert len(records) == 100
    assert len({record["camera"] for record in records}) == 100


def test_a_shared_camera_does_not_throttle_one_detectors_inference_behind_another(
    pipe, output
):
    with pipe.open():
        pipe.report(StatusEvent("inference", "camera", detector="detector-1"))
        pipe.report(StatusEvent("inference", "camera", detector="detector-2"))
        pipe.report(
            StatusEvent(
                "delivery_failed", "camera", detector="detector-1", destination="disk-2"
            )
        )
    records = output.sent()
    assert [record["detector"] for record in records] == [
        "detector-1",
        "detector-2",
        "detector-1",
    ]
    assert records[-1]["destination"] == "disk-2"


def test_queue_wait_is_throttled_per_detector_without_delaying_resume(pipe, output):
    with pipe.open():
        for _ in range(30):
            pipe.report(StatusEvent("waiting_delivery", detector="detector-1"))
            pipe.report(StatusEvent("waiting_delivery", detector="detector-2"))
        pipe.report(StatusEvent("processing_resumed", detector="detector-1"))
    assert [(item["event"], item["detector"]) for item in output.sent()] == [
        ("waiting_delivery", "detector-1"),
        ("waiting_delivery", "detector-2"),
        ("processing_resumed", "detector-1"),
    ]


def test_an_application_that_reads_slowly_holds_nobody_up_and_misses_only_what_is_old(
    pipe, output
):
    made = []

    def cameras(name):
        def make():
            made.append(name)
            return LiveCameras(cameras=[name])

        return make

    output.reading.clear()
    with pipe.open():
        pipe.send_newest("camera", cameras("first"))
        assert output.writing.wait(5)
        for name in ("second", "third", "last"):
            pipe.send_newest("camera", cameras(name))
            pipe.send_newest("other", cameras(f"other-{name}"))
        for camera in ("one", "two"):
            pipe.report(StatusEvent("delivery", camera))
        output.reading.set()
        while len(output.sent("cameras")) < 3:
            assert output.writing.wait(5)
    # What must not be missed goes before the newest of the rest.
    lines = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [line["type"] for line in lines] == ["cameras"] + 2 * ["status"] + 2 * [
        "cameras"
    ]
    assert made == ["first", "last", "other-last"]


def test_a_picture_that_cannot_be_made_does_not_end_the_connection(
    pipe, output, caplog
):
    def broken():
        raise ValueError("No picture")

    with pipe.open():
        pipe.send_newest("camera", broken)
        while "A live picture could not be made" not in caplog.text:
            Event().wait(0.01)
        pipe.report(StatusEvent("ready"))
    assert [record["event"] for record in output.sent()] == ["ready"]


def test_an_application_that_is_gone_does_not_keep_the_detector(caplog):
    class Closed(BytesIO):
        def write(self, line):
            raise BrokenPipeError("Nobody reads this")

    pipe = Pipe(Closed())
    with pipe.open():
        pipe.report(StatusEvent("ready"))
        pipe.report(StatusEvent("delivery", "camera"))
    assert caplog.text.count("The application can no longer be told") == 1


STOP = '{"type": "stop"}\n'
WATCH = '{"type": "watch", "pictures": ["barn"], "frames": []}\n'


@pytest.mark.parametrize(
    "asked, watched, reason",
    [
        ([STOP, WATCH], [], "asked"),
        ([], [], "is gone"),
        ([WATCH], [Watch(pictures=["barn"], frames=[])], "is gone"),
        (["stop\n", '{"type": "dance"}\n', STOP], [], "asked"),
    ],
)
def test_commands_are_obeyed_until_the_application_asks_to_stop_or_is_gone(
    asked, watched, reason, caplog
):
    caplog.set_level(logging.INFO)
    obeyed = []
    follow(asked, obeyed.append)
    assert obeyed == [*watched, Stop()]
    assert reason in caplog.text
    assert caplog.text.count("something unknown") == (2 if len(asked) == 3 else 0)


def test_only_messages_go_to_the_output_also_when_a_library_prints(tmp_path):
    script = """
import os
from aidetector.adapters.pipe import Pipe, own_output
from aidetector.application.ports import StatusEvent
print("before")
pipe = Pipe(own_output())
with pipe.open():
    print("from Python")
    os.write(1, b"from a library\\n")
    pipe.report(StatusEvent("ready"))
"""
    process = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert process.returncode == 0, process.stderr
    before, status = process.stdout.splitlines()
    assert before == "before"
    assert json.loads(status)["event"] == "ready"
    assert set(process.stderr.splitlines()) >= {"from Python", "from a library"}


def test_a_status_can_name_every_destination_that_settings_have(tmp_path, pipe, output):
    config = Config.model_validate(
        {
            "cameras": {"barn": {"source": "0"}},
            "recipients": {"farmer": {"token": "token", "chat": "412"}},
            "alarm": {"topic": "farm-alarm"},
            "detectors": {
                "mounts": {
                    "cameras": {"barn": {}},
                    "exporters": {
                        "disk": [{}, {}],
                        "telegram": {"recipient": "farmer"},
                        "alarm": True,
                        "webhook": {"url": "https://example.test"},
                    },
                }
            },
        }
    )
    names = [
        destination.name
        for destination in build_destinations(
            config, "mounts", tmp_path, EventMedia(), Wording()
        )
    ]
    with pipe.open():
        for name in names:
            pipe.report(
                StatusEvent("delivery", "barn", detector="mounts", destination=name)
            )
    assert names == ["disk-1", "disk-2", "telegram-1", "alarm", "webhook-1"]
    assert [record["destination"] for record in output.sent()] == names
