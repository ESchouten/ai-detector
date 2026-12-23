"""How far the detector is, from its status records alone: never from log
text or from its process having started."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from aidetector.contract.messages import StatusRecord
from aidetector.server.settings.form import Json
from aidetector.server.status import (
    Behind,
    CameraState,
    CameraStatus,
    Engine,
    Issue,
    Offline,
    Preparation,
    Readiness,
)

OFFLINE_AFTER = 15.0
"""Seconds without a camera's frames before it counts as offline."""


@dataclass
class _DetectorProgress:
    timeout: float
    last_processed: float | None = None
    worker_activity: float | None = None
    waiting_delivery: bool = False
    failed_recordings: dict[str, bool] = field(default_factory=dict)


@dataclass
class _CameraProgress:
    id: str
    detectors: dict[str, _DetectorProgress] = field(default_factory=dict)
    connected: float | None = None
    last_frame: float | None = None
    last_frame_at: datetime | None = None
    offline: Offline | None = None


def _seconds(at: datetime) -> float:
    return at.timestamp()


def _is_connection(record: StatusRecord) -> bool:
    """A delivery to disk is a recording, which belongs to its camera."""
    return record.event in {"backend", "validation", "validation_failed"} or (
        record.event.startswith("delivery")
        and not (record.destination or "").startswith("disk-")
    )


class Progress:
    """One attempt to monitor, as its status records tell it."""

    def __init__(self, settings: Json | None = None):
        self.prepared = False
        self.last_record: float | None = None
        self.cameras: dict[str, _CameraProgress] = {}
        self.failures: set[tuple[str, str]] = set()
        self.engines: dict[str, str] = {}
        self.preparation: Preparation | None = None
        self.preparation_failure: StatusRecord | None = None
        self.notice: StatusRecord | None = None
        if settings:
            for id, detector in settings["detectors"].items():
                interval = (detector.get("detection") or {}).get("interval") or 0
                for camera in detector["cameras"]:
                    progress = self.cameras.setdefault(camera, _CameraProgress(camera))
                    progress.detectors[id] = _DetectorProgress(
                        timeout=max(15.0, interval * 3 + 5),
                        failed_recordings={
                            f"disk-{n}": False
                            for n, _ in enumerate(detector["exporters"]["disk"], 1)
                        },
                    )

    def take(self, record: StatusRecord) -> None:
        at = _seconds(record.at)
        self.last_record = at
        match record.event:
            case "preparing":
                self.preparation = Preparation(
                    reason=record.reason, detector=record.detector
                )
                return
            case "preparation_failed":
                self.preparation_failure = record
                return
            case "ready":
                self.prepared = True
                self.preparation = None
                return
            case "notice":
                self.notice = record
                return
            case "waiting_delivery" | "processing_resumed":
                for camera in self.cameras.values():
                    if detector := camera.detectors.get(record.detector or ""):
                        detector.worker_activity = at
                        detector.waiting_delivery = record.event == "waiting_delivery"
                return
        if _is_connection(record):
            self._connection(record)
        elif camera := self.cameras.get(record.camera or ""):
            self._camera(camera, record, at)

    def _connection(self, record: StatusRecord) -> None:
        if not record.detector:
            return
        if record.event == "backend":
            if record.detail:
                self.engines[record.detector] = record.detail
            return
        destination = (
            "ai" if record.event.startswith("validation") else record.destination
        )
        if not destination:
            return
        key = (record.detector, destination)
        if record.event.endswith("_failed"):
            self.failures.add(key)
        else:
            self.failures.discard(key)

    def _camera(self, camera: _CameraProgress, record: StatusRecord, at: float) -> None:
        if record.event == "frame":
            if camera.connected is None or camera.offline:
                camera.connected = at
                for detector in camera.detectors.values():
                    detector.last_processed = None
            camera.last_frame, camera.last_frame_at, camera.offline = (
                at,
                record.at,
                None,
            )
        elif record.event == "offline":
            camera.offline = record.reason or "unreachable"
        elif detector := camera.detectors.get(record.detector or ""):
            if record.event in {"inference", "processed"}:
                # Completing an old batch cannot recover a disconnected camera.
                if not camera.offline:
                    detector.last_processed = at
            elif record.destination in detector.failed_recordings and record.event in {
                "delivery",
                "delivery_failed",
            }:
                failed = record.event == "delivery_failed"
                detector.failed_recordings[record.destination] = failed

    def _status(self, camera: _CameraProgress, now: float) -> CameraStatus:
        failed = sorted(
            id
            for id, d in camera.detectors.items()
            if any(d.failed_recordings.values())
        )

        def status(
            state: CameraState,
            offline: Offline | None = None,
            behind: Behind | None = None,
        ) -> CameraStatus:
            return CameraStatus(
                id=camera.id,
                state=state,
                last_frame_at=camera.last_frame_at,
                offline=offline,
                behind=behind,
                recording_failed=failed,
            )

        if camera.last_frame is None:
            return (
                status("offline", camera.offline)
                if camera.offline
                else status("connecting")
            )
        if now - camera.last_frame > OFFLINE_AFTER:
            return status("offline", "no_frames")
        if camera.offline:
            return status("offline", camera.offline)
        for id, detector in camera.detectors.items():
            since = (
                detector.last_processed
                if detector.last_processed is not None
                else camera.connected
            )
            if since is not None and now - since > detector.timeout:
                waiting = (
                    detector.waiting_delivery
                    and detector.worker_activity is not None
                    and now - detector.worker_activity < 15
                )
                return status(
                    "receiving", behind=Behind(detector=id, waiting_delivery=waiting)
                )
        done = all(d.last_processed is not None for d in camera.detectors.values())
        return status("monitoring" if done else "receiving")

    def stalled(self, now: float) -> str | None:
        """A detector with fresh pictures and no work done: a stall, not an offline camera."""
        if not self.prepared:
            return None
        for camera in self.cameras.values():
            if camera.offline or camera.last_frame is None or camera.connected is None:
                continue
            if now - camera.last_frame > OFFLINE_AFTER:
                continue
            for id, detector in camera.detectors.items():
                last = max(
                    detector.last_processed
                    if detector.last_processed is not None
                    else camera.connected,
                    detector.worker_activity or 0,
                )
                if now - last > max(120.0, detector.timeout * 3):
                    return id
        return None

    def silent(self, now: float) -> bool:
        """A detector that reaches no camera still reports every 11 seconds; a
        silent minute is a freeze."""
        return (
            self.prepared
            and self.last_record is not None
            and now - self.last_record > 60
        )

    def issues(self) -> list[Issue]:
        return [Issue(detector=d, destination=to) for d, to in sorted(self.failures)]

    def engine_list(self) -> list[Engine]:
        return [Engine(detector=d, engine=e) for d, e in sorted(self.engines.items())]

    def snapshot(self, now: float) -> tuple[list[CameraStatus], Readiness]:
        cameras = [self._status(camera, now) for camera in self.cameras.values()]
        if self.preparation_failure:
            return cameras, "failed"
        if self.failures or any(
            c.state == "offline" or c.recording_failed or c.behind for c in cameras
        ):
            return cameras, "degraded"
        if cameras and all(c.state == "monitoring" for c in cameras):
            return cameras, "monitoring"
        started = self.prepared or any(c.last_frame_at for c in cameras)
        return cameras, "connecting" if started else "preparing"
