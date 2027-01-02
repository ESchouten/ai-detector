"""How far one run of the detector is, by its status records alone: neither
what it logs nor that its process lives says that it watches."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from aidetector.contract.messages import StatusRecord
from aidetector.server.monitoring.status import (
    Behind,
    CameraStatus,
    Notice,
    Preparing,
    State,
    Undelivered,
)
from aidetector.server.settings.model import Settings

NO_PICTURES = 15.0
"""Seconds without a picture after which a camera is offline."""
STALLED = 120.0
"""Seconds in which a detector finished nothing while pictures came."""
SILENT = 60.0
"""It says something every eleven seconds, also when no camera answers."""


@dataclass
class _Work:
    """What one detector does with the pictures of one camera."""

    slow: float
    """Seconds after which it is behind."""
    done: float | None = None
    """When it last finished a picture, since the camera last came back."""
    alive: float = 0.0
    """When it last said that it waits for an answer or a delivery."""
    waiting: bool = False
    unsaved: set[str] = field(default_factory=set)
    """Where its latest recording could not be saved."""


@dataclass
class _Camera:
    work: dict[str, _Work] = field(default_factory=dict)
    back: float = 0.0
    """When its pictures last began to come."""
    picture: datetime | None = None
    size: str | None = None
    offline: StatusRecord | None = None

    def since(self, work: _Work) -> float:
        return self.back if work.done is None else work.done


def _to_disk(record: StatusRecord) -> bool:
    """A recording, which belongs to its camera; others are deliveries."""
    return (record.destination or "").startswith("disk-")


class Progress:
    def __init__(self, settings: Settings | None = None):
        self.ready = False
        self.failure: StatusRecord | None = None
        """Why it could not get ready."""
        self.preparing: Preparing | None = None
        self.notice: Notice | None = None
        self.advice: Notice | None = None
        """What a person can do about it, which goes before what is only so."""
        self.engines: dict[str, str] = {}
        self._undelivered: set[tuple[str, str]] = set()
        self._last: float | None = None
        self._cameras: dict[str, _Camera] = {}
        for id, detector in settings.detectors.items() if settings else ():
            slow = max(15.0, detector.detection.interval * 3 + 5)
            for camera in detector.cameras:
                watched = self._cameras.setdefault(camera, _Camera())
                watched.work[id] = _Work(slow)

    # ---- what the detector tells ---------------------------------------------------------

    def take(self, record: StatusRecord) -> None:
        self._last = record.at.timestamp()
        if camera := self._cameras.get(record.camera or ""):
            self._of_camera(camera, record)
        if record.detector:
            self._of_detector(record.detector, record)
        match record.event:
            case "preparing" if record.reason:
                self.preparing = Preparing(step=record.reason, detector=record.detector)
            case "preparation_failed":
                self.failure = record
            case "ready":
                self.ready, self.preparing = True, None
            case "notice":
                self.notice = record.reason

    def _of_camera(self, camera: _Camera, record: StatusRecord) -> None:
        at = record.at.timestamp()
        work = camera.work.get(record.detector or "")
        match record.event:
            case "frame":
                if camera.picture is None or camera.offline:
                    camera.back = at
                    for each in camera.work.values():
                        each.done = None
                camera.picture, camera.offline = record.at, None
                camera.size = record.detail or camera.size
            case "offline":
                camera.offline = record
            case "inference" | "processed" if work and not camera.offline:
                # An old picture that is finished does not bring a camera back.
                work.done = at
            case "delivery" | "delivery_failed" if work and _to_disk(record):
                saved = record.event == "delivery"
                (work.unsaved.discard if saved else work.unsaved.add)(
                    record.destination or ""
                )

    def _of_detector(self, detector: str, record: StatusRecord) -> None:
        match record.event:
            case "backend" if record.detail:
                self.engines[detector] = record.detail
            case "waiting_delivery" | "processing_resumed":
                for work in self._work_of(detector):
                    work.alive = record.at.timestamp()
                    work.waiting = record.event == "waiting_delivery"
            case "validation" | "delivery" if not _to_disk(record):
                self._undelivered.discard((detector, record.destination or "ai"))
            case "validation_failed" | "delivery_failed" if not _to_disk(record):
                self._undelivered.add((detector, record.destination or "ai"))

    def _work_of(self, detector: str) -> list[_Work]:
        cameras = self._cameras.values()
        return [c.work[detector] for c in cameras if detector in c.work]

    # ---- what that says ------------------------------------------------------------------

    @property
    def undelivered(self) -> list[Undelivered]:
        failed = sorted(self._undelivered)
        return [Undelivered(detector=detector, to=to) for detector, to in failed]

    def cameras(self, now: float) -> list[CameraStatus]:
        return [self._status(id, camera, now) for id, camera in self._cameras.items()]

    def _status(self, id: str, camera: _Camera, now: float) -> CameraStatus:
        unsaved = [detector for detector, work in camera.work.items() if work.unsaved]
        found = CameraStatus(
            id=id,
            state="connecting",
            seen=camera.picture,
            picture=camera.size,
            not_recording=unsaved,
        )
        if camera.offline:
            reason = camera.offline.reason or "unreachable"
            return found.model_copy(update={"state": "offline", "offline": reason})
        if not camera.picture:
            return found
        if now - camera.picture.timestamp() > NO_PICTURES:
            missing = {"state": "offline", "offline": "no_pictures"}
            return found.model_copy(update=missing)
        for detector, work in camera.work.items():
            if now - camera.since(work) > work.slow:
                waiting = work.waiting and now - work.alive < 15
                behind = Behind(detector=detector, waiting=waiting)
                return found.model_copy(update={"behind": behind})
        if all(work.done is not None for work in camera.work.values()):
            return found.model_copy(update={"state": "watched"})
        return found

    def state(self, cameras: list[CameraStatus]) -> State:
        if self.failure:
            return "failed"
        if self._undelivered or any(
            c.state == "offline" or c.behind or c.not_recording for c in cameras
        ):
            return "degraded"
        if cameras and all(camera.state == "watched" for camera in cameras):
            return "watching"
        return (
            "connecting" if self.ready or any(c.seen for c in cameras) else "preparing"
        )

    def stuck(self, now: float) -> str | None:
        """Why the detector has to be started again, if it has to."""
        if not self.ready or self._last is None:
            return None
        if now - self._last > SILENT:
            return "the detector said nothing for a minute"
        for camera in self._cameras.values():
            if not camera.picture or camera.offline:
                continue
            if now - camera.picture.timestamp() > NO_PICTURES:
                continue
            for detector, work in camera.work.items():
                last = max(camera.since(work), work.alive)
                if now - last > max(STALLED, work.slow * 3):
                    return f"{detector} finished no pictures while new ones came"
        return None
