"""How far the detector is, from its status records alone."""

from datetime import UTC, datetime, timedelta

from aidetector.contract.messages import StatusRecord
from aidetector.server.progress import Progress
from aidetector.server.settings.form import normalized
from aidetector.server.status import Behind, Issue

NOW = datetime(2026, 9, 22, 12, tzinfo=UTC)
T = NOW.timestamp()
CAMERAS = {
    "barn": {"name": "Barn", "source": "rtsp://farmer:secret@camera.example.test/live"}
}


def progress(detectors=None):
    detectors = detectors or {
        "detector-1": {"exporters": {"disk": {}}, "yolo": {"model": "model.onnx"}}
    }
    settings = normalized(
        {
            "cameras": CAMERAS,
            "detectors": {
                id: {"cameras": {"barn": {}}, **d} for id, d in detectors.items()
            },
        }
    )
    return Progress(settings)


def record(state, event, reason=None, after=0.0, **about):
    state.take(
        StatusRecord(
            event=event,
            at=NOW + timedelta(seconds=after),
            camera=about.pop("camera", "barn"),
            reason=reason,
            detector=about.pop("detector", "detector-1"),
            destination=about.pop("destination", "disk-1"),
            **about,
        )
    )


def readiness(state, after=0.0):
    return state.snapshot(T + after)[1]


def camera(state, after=0.0):
    return state.snapshot(T + after)[0][0]


def test_a_camera_is_monitored_once_its_pictures_are_processed_and_recordings_are_apart():
    state = progress()
    assert readiness(state) == "preparing"
    record(state, "ready")
    assert readiness(state) == "connecting"
    record(state, "frame")
    assert camera(state).state == "receiving"
    record(state, "inference")
    assert readiness(state) == "monitoring"
    assert camera(state).id == "barn"
    assert "secret" not in str(state.snapshot(T))
    record(state, "delivery_failed")
    assert readiness(state) == "degraded"
    assert (camera(state).state, camera(state).recording_failed) == (
        "monitoring",
        ["detector-1"],
    )
    assert state.issues() == []
    record(state, "delivery")
    assert readiness(state) == "monitoring"
    assert camera(state).recording_failed == []


def test_a_failed_preparation_fails_the_run_and_keeps_its_reason():
    state = progress()
    record(state, "preparing", "downloading_model")
    assert (state.preparation.reason, state.preparation.detector) == (
        "downloading_model",
        "detector-1",
    )
    record(state, "preparation_failed", "model_unreachable")
    assert readiness(state) == "failed"
    assert state.preparation_failure.reason == "model_unreachable"


def test_an_offline_camera_needs_a_new_picture_and_an_old_batch_does_not_bring_it_back():
    state = progress()
    record(state, "frame")
    record(state, "inference")
    record(state, "offline", "disconnected")
    record(state, "inference")
    assert (camera(state).state, camera(state).offline) == ("offline", "disconnected")
    record(state, "frame")
    assert camera(state).state == "receiving"
    record(state, "inference")
    assert readiness(state) == "monitoring"
    assert readiness(state, 16) == "degraded"
    assert (camera(state, 16).state, camera(state, 16).offline) == (
        "offline",
        "no_frames",
    )


def test_processing_that_stopped_shows_while_fresh_pictures_arrive():
    state = progress()
    record(state, "frame")
    record(state, "inference")
    record(state, "frame", after=16)
    assert readiness(state, 16) == "degraded"
    assert camera(state, 16).state == "receiving"
    assert camera(state, 16).behind == Behind(
        detector="detector-1", waiting_delivery=False
    )


def test_a_stall_waits_for_readiness_and_fresh_pictures_and_is_no_offline_camera():
    state = progress()
    record(state, "frame")
    record(state, "frame", after=121)
    assert state.stalled(T + 121) is None, "preparing a model may take long"
    record(state, "ready")
    assert state.stalled(T + 121) == "detector-1"
    record(state, "inference", after=121)
    assert state.stalled(T + 121) is None
    assert state.stalled(T + 300) is None, "without recent pictures the camera recovers"
    record(state, "frame", after=300)
    record(state, "offline")
    assert state.stalled(T + 300) is None


def test_a_ready_detector_silent_for_a_minute_is_frozen_and_one_without_cameras_still_reports():
    state = progress()
    record(state, "preparing", "downloading_model")
    assert not state.silent(T + 600), "preparing a model may take long"
    record(state, "ready")
    assert not state.silent(T + 60)
    assert state.silent(T + 61)
    record(state, "offline", "unreachable", after=55)
    assert not state.silent(T + 115)
    assert state.silent(T + 116)


def test_checks_and_deliveries_that_failed_show_until_that_connection_succeeds():
    state = progress()
    record(state, "frame")
    record(state, "inference")
    record(state, "backend", detail="ENGINE on cuda:0")
    record(state, "validation_failed")
    record(state, "delivery_failed", destination="telegram-1")
    assert readiness(state) == "degraded"
    assert len(state.issues()) == 2
    assert [(e.detector, e.engine) for e in state.engine_list()] == [
        ("detector-1", "ENGINE on cuda:0")
    ]
    record(state, "validation")
    assert state.issues() == [Issue(detector="detector-1", destination="telegram-1")]
    record(state, "delivery", destination="telegram-1")
    assert readiness(state) == "monitoring"


def test_waiting_for_a_delivery_keeps_the_worker_alive_without_claiming_work_done():
    state = progress()
    record(state, "ready")
    record(state, "frame")
    record(state, "inference")
    record(state, "waiting_delivery", after=180)
    record(state, "frame", after=180)
    assert state.stalled(T + 180) is None
    assert camera(state, 180).behind == Behind(
        detector="detector-1", waiting_delivery=True
    )
    record(state, "processing_resumed", after=181)
    assert state.stalled(T + 182) is None
    assert camera(state, 182).behind.waiting_delivery is False
    record(state, "frame", after=303)
    assert state.stalled(T + 303) == "detector-1"


def test_waiting_of_another_detector_does_not_hide_a_stall():
    state = progress()
    record(state, "ready")
    record(state, "frame")
    record(state, "waiting_delivery")
    record(state, "waiting_delivery", after=180, detector="detector-99")
    record(state, "frame", after=180)
    assert state.stalled(T + 180) == "detector-1"


def test_a_camera_that_is_not_watched_makes_no_monitoring():
    state = progress()
    record(state, "inference", camera="another")
    assert readiness(state) == "preparing"


def test_every_detector_must_process_the_camera_and_one_cannot_hide_another_that_stalled():
    state = progress(
        {"detector-1": {"name": "Calving"}, "detector-2": {"name": "Mounts"}}
    )
    record(state, "frame")
    record(state, "inference")
    assert camera(state).state == "receiving"
    record(state, "inference", detector="detector-2")
    assert readiness(state) == "monitoring"
    record(state, "frame", after=16)
    record(state, "inference", after=16)
    assert readiness(state, 16) == "degraded"
    assert camera(state, 16).behind.detector == "detector-2"


def test_a_failed_recording_stays_with_its_detector_and_destination_until_that_one_succeeds():
    state = progress(
        {
            "detector-1": {"name": "Calving", "exporters": {"disk": [{}, {}]}},
            "detector-2": {"name": "Mounts", "exporters": {"disk": {}}},
        }
    )
    record(state, "frame")
    record(state, "processed")
    record(state, "processed", detector="detector-2")
    record(state, "delivery_failed")
    record(state, "delivery", detector="detector-2")
    record(state, "delivery", destination="disk-2")
    assert readiness(state) == "degraded"
    assert camera(state).recording_failed == ["detector-1"]
    record(state, "delivery")
    assert readiness(state) == "monitoring"
