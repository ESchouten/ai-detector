"""How far the detector is, by its status records alone."""

from datetime import UTC, datetime, timedelta

from aidetector.contract.messages import StatusRecord
from aidetector.server.monitoring.progress import Progress
from aidetector.server.settings.model import read

NOW = datetime(2026, 9, 22, 12, tzinfo=UTC)


class Run:
    """A run of the detector, and what it tells some seconds after the start."""

    def __init__(self, detectors=None, cameras=("barn",)):
        disk = {"exporters": {"disk": {}}}
        detectors = detectors or {"detector-1": disk}
        self.progress = Progress(
            read(
                {
                    "cameras": {c: {"source": f"rtsp://a:secret@{c}"} for c in cameras},
                    "detectors": {
                        id: {"cameras": {c: {} for c in cameras}, **detector}
                        for id, detector in detectors.items()
                    },
                }
            )
        )

    def tell(self, *events, after=0.0, camera="barn", detector="detector-1", **about):
        for event in events:
            at = NOW + timedelta(seconds=after)
            self.progress.take(
                StatusRecord(
                    event=event, at=at, camera=camera, detector=detector, **about
                )
            )

    def cameras(self, after=0.0):
        return self.progress.cameras(NOW.timestamp() + after)

    def camera(self, after=0.0):
        return self.cameras(after)[0]

    def state(self, after=0.0):
        return self.progress.state(self.cameras(after))

    def stuck(self, after):
        return self.progress.stuck(NOW.timestamp() + after)


def test_a_camera_is_watched_once_its_pictures_are_processed():
    run = Run()
    assert run.state() == "preparing"
    run.tell("ready")
    assert run.state() == "connecting"
    run.tell("frame")
    assert (run.state(), run.camera().state) == ("connecting", "connecting")
    run.tell("inference")
    assert (run.state(), run.camera().state) == ("watching", "watched")
    assert "secret" not in str(run.cameras())


def test_how_large_the_picture_of_a_camera_is_stays_known():
    run = Run()
    run.tell("ready", "frame")
    assert run.camera().picture is None
    run.tell("frame", detail="640 × 360")
    run.tell("frame", "inference")
    assert run.camera().picture == "640 × 360"


def test_a_recording_that_was_not_saved_shows_at_its_camera_until_one_is():
    run = Run()
    run.tell("ready", "frame", "inference")
    run.tell("delivery_failed", destination="disk-1")
    assert run.state() == "degraded"
    camera = run.camera()
    assert (camera.state, camera.not_recording) == ("watched", ["detector-1"])
    assert run.progress.undelivered == []
    # Another folder of the same detector does not make up for it.
    run.tell("delivery", destination="disk-2")
    assert run.state() == "degraded"
    run.tell("delivery", destination="disk-1")
    assert run.state() == "watching"


def test_a_failed_preparation_keeps_its_reason():
    run = Run()
    run.tell("preparing", reason="downloading_model")
    assert run.progress.preparing.step == "downloading_model"
    run.tell("preparation_failed", reason="model_missing")
    assert run.state() == "failed"
    assert run.progress.failure.reason == "model_missing"


def test_an_offline_camera_needs_a_new_picture_to_come_back():
    run = Run()
    run.tell("ready", "frame", "inference")
    run.tell("offline", after=1, reason="disconnected")
    assert (run.state(1), run.camera(1).offline) == ("degraded", "disconnected")
    # An old picture that is finished does not bring it back.
    run.tell("processed", after=2)
    assert run.camera(2).state == "offline"
    run.tell("frame", after=3)
    assert run.camera(3).state == "connecting"
    run.tell("inference", after=4)
    assert run.camera(4).state == "watched"
    late = run.camera(19)
    assert (late.state, late.offline) == ("offline", "no_pictures")


def test_a_detector_that_does_not_keep_up_shows_and_whether_it_waits_for_someone():
    run = Run()
    run.tell("ready", "frame", "inference")
    run.tell("frame", after=16)
    behind = run.camera(16).behind
    assert (behind.detector, behind.waiting) == ("detector-1", False)
    assert run.state(16) == "degraded"
    run.tell("waiting_delivery", after=17, camera=None)
    assert run.camera(17).behind.waiting
    run.tell("processing_resumed", after=18, camera=None)
    run.tell("processed", after=18)
    assert run.camera(18).behind is None


def test_a_detector_that_looks_seldom_is_given_the_time():
    run = Run({"detector-1": {"detection": {"interval": 30}}})
    run.tell("ready", "frame", "inference")
    run.tell("frame", after=90)
    assert run.camera(90).behind is None
    run.tell("frame", after=96)
    assert run.camera(96).behind


def test_a_detector_that_finishes_nothing_while_pictures_come_is_stuck():
    run = Run()
    run.tell("frame", "inference")
    run.tell("frame", after=130)
    assert run.stuck(130) is None  # It is not ready yet.
    run.tell("ready", after=130)
    assert "detector-1" in run.stuck(130)
    # A camera that is offline is another matter, and so is waiting for an answer.
    run.tell("waiting_delivery", after=131, camera=None)
    assert run.stuck(131) is None
    run.tell("offline", after=260)
    assert run.stuck(260) is None


def test_a_detector_that_says_nothing_for_a_minute_is_stuck():
    run = Run()
    run.tell("ready", camera=None)
    assert run.stuck(60) is None
    assert run.stuck(61)
    # Without an answer of any camera it still reports.
    run.tell("offline", after=61)
    assert run.stuck(62) is None


def test_alerts_and_checks_that_failed_show_until_that_one_succeeds():
    run = Run()
    run.tell("ready", "frame", "inference")
    run.tell("validation_failed", "validation_failed")
    run.tell("delivery_failed", destination="telegram-1")

    def undelivered():
        return [(u.detector, u.to) for u in run.progress.undelivered]

    assert undelivered() == [("detector-1", "ai"), ("detector-1", "telegram-1")]
    assert run.state() == "degraded"
    run.tell("delivery", destination="telegram-2")
    run.tell("validation")
    assert undelivered() == [("detector-1", "telegram-1")]
    run.tell("delivery", destination="telegram-1")
    assert run.state() == "watching"


def test_every_detector_has_to_process_a_camera_for_it_to_be_watched():
    run = Run({"detector-1": {}, "detector-2": {}})
    run.tell("ready", "frame", "inference")
    assert run.camera().state == "connecting"
    run.tell("inference", detector="detector-2")
    assert run.camera().state == "watched"
    run.tell("frame", "processed", after=20)
    assert run.camera(20).behind.detector == "detector-2"
    # One that waits does not hide that another is stuck.
    run.tell("ready", "frame", "processed", after=130)
    run.tell("waiting_delivery", after=130, camera=None)
    assert "detector-2" in run.stuck(130)


def test_a_detector_of_which_a_camera_was_removed_is_not_missed():
    run = Run()
    run.tell("frame", "inference", camera="gone")
    assert [camera.id for camera in run.cameras()] == ["barn"]
