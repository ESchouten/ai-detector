from concurrent.futures import ThreadPoolExecutor
from io import StringIO

from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.operational_status import JsonStatusReporter
from aidetector.application.ports import StatusEvent
from aidetector.bootstrap import build_destinations
from aidetector.configuration.settings import Config
from tests.support.status import status_records


def test_protocol_is_versioned_and_throttles_frame_traffic():
    output = StringIO()
    report = JsonStatusReporter(output)
    for _ in range(30):
        report(StatusEvent("frame", "camera"))
    report(StatusEvent("delivery", "camera"))
    records = status_records(output.getvalue())
    assert [record["event"] for record in records] == ["frame", "delivery"]
    assert all(record["version"] == 1 for record in records)
    assert all(record["camera"] == "camera" for record in records)


def test_concurrent_workers_emit_intact_independent_camera_records():
    output = StringIO()
    report = JsonStatusReporter(output)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(
            workers.map(
                lambda camera: report(StatusEvent("frame", str(camera))), range(100)
            )
        )
    records = status_records(output.getvalue())
    assert len(records) == 100
    assert len({record["camera"] for record in records}) == 100


def test_shared_camera_does_not_throttle_one_rules_inference_behind_another():
    output = StringIO()
    report = JsonStatusReporter(output)
    report(StatusEvent("inference", "camera", detector="detector-1"))
    report(StatusEvent("inference", "camera", detector="detector-2"))
    report(
        StatusEvent(
            "delivery_failed", "camera", detector="detector-1", destination="disk-2"
        )
    )
    records = status_records(output.getvalue())
    assert [record["detector"] for record in records] == [
        "detector-1",
        "detector-2",
        "detector-1",
    ]
    assert records[-1]["destination"] == "disk-2"


def test_queue_wait_is_throttled_per_rule_without_delaying_resume():
    output = StringIO()
    report = JsonStatusReporter(output)
    for _ in range(30):
        report(StatusEvent("waiting_delivery", detector="detector-1"))
        report(StatusEvent("waiting_delivery", detector="detector-2"))
    report(StatusEvent("processing_resumed", detector="detector-1"))
    records = status_records(output.getvalue())
    assert [(item["event"], item["detector"]) for item in records] == [
        ("waiting_delivery", "detector-1"),
        ("waiting_delivery", "detector-2"),
        ("processing_resumed", "detector-1"),
    ]


def test_the_status_line_can_name_every_destination_that_settings_have(tmp_path):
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
        for destination in build_destinations(config, "mounts", tmp_path, EventMedia())
    ]
    output = StringIO()
    report = JsonStatusReporter(output)
    for name in names:
        report(StatusEvent("delivery", "barn", detector="mounts", destination=name))
    assert names == ["disk-1", "disk-2", "telegram-1", "alarm", "webhook-1"]
    sent = [record["destination"] for record in status_records(output.getvalue())]
    assert sent == names
