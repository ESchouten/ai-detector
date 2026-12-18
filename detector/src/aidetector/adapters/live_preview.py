"""Publish bounded latest observations for viewers through the shared data folder."""

import json
import logging
import re
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, sleep, time
from uuid import uuid4

import cv2
import numpy as np

from aidetector.application import ports
from aidetector.domain.models import Individual, Observation

logger = logging.getLogger(__name__)
_FRAME_NAME = re.compile(r"[a-f0-9]{64}\.detector-[1-9]\d*\.(?:json|[a-f0-9]{32}\.tmp)")
_PICTURE_NAME = re.compile(r"[a-f0-9]{64}\.(?:jpg|[a-f0-9]{32}\.tmp)")
# Pixels an outline may stray from the segmentation's, to draw it with fewer points.
OUTLINE_TOLERANCE = 2.0
PREVIEW_PICTURE_WIDTH = 640
PREVIEW_PICTURE_QUALITY = 78
PREVIEW_PICTURE_INTERVAL = 0.35


def _identity(individual: Individual | None) -> dict | None:
    if individual is None:
        return None
    return {
        "sighting": individual.sighting,
        "name": individual.name,
        "candidates": [
            {"name": candidate.name, "score": round(candidate.score, 3)}
            for candidate in individual.candidates
        ],
    }


def _outline(points: tuple[tuple[int, int], ...]) -> list[list[int]]:
    if not points:
        return []
    simple = cv2.approxPolyDP(
        np.asarray(points, np.int32), OUTLINE_TOLERANCE, closed=True
    )
    return simple.reshape(-1, 2).tolist()


def _replace_with_retry(temporary: Path, path: Path) -> None:
    """Replace path with temporary, retrying briefly on Windows reader-lock collisions."""
    for attempt in range(4):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 3:
                raise
            sleep(0.01)


def _atomic_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(record, separators=(",", ":")), encoding="utf-8"
        )
        _replace_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        _replace_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class LivePreview:
    """Own one publishing thread; inference only replaces pending immutable observations."""

    def __init__(self, directory: Path, interval: float = 0.125):
        self.directory = directory
        self.interval = interval
        self.run_id = uuid4().hex
        self._sources: dict[str, str] = {}
        self._pending: dict[tuple[str, str], tuple[str, Observation]] = {}
        self._identities: dict[str, ports.TrackIdentities] = {}
        self._active: set[str] = set()
        self._lock = Lock()
        self._stop = Event()
        self._failure: str | None = None
        self._heartbeat = 0.0
        self._last_picture: dict[str, float] = {}

    def observer(
        self,
        rule_id: str,
        sources: Sequence[str],
        identities: ports.TrackIdentities | None = None,
    ) -> ports.PublishObservation:
        """Register configured sources before open(); return a nonblocking callback.

        With identities, tracked boxes carry who they are, looked up as each
        picture is written.
        """
        source_keys = {source: ports.source_key(source) for source in sources}
        self._sources.update(source_keys)
        if identities is not None:
            self._identities[rule_id] = identities

        def publish(source: str, observation: Observation) -> None:
            source_key = source_keys[source]
            with self._lock:
                if source_key in self._active:
                    self._pending[(source_key, rule_id)] = (source, observation)

        return publish

    @contextmanager
    def open(self) -> Generator[None]:
        thread = Thread(target=self._supervise, name="live-preview")
        thread.start()
        try:
            yield
        finally:
            self._stop.set()
            thread.join()

    def _supervise(self) -> None:
        try:
            frames = self.directory / "frames"
            frames.mkdir(parents=True, exist_ok=True)
            for file in frames.iterdir():
                if _FRAME_NAME.fullmatch(file.name):
                    file.unlink(missing_ok=True)
            pictures = self.directory / "pictures"
            pictures.mkdir(parents=True, exist_ok=True)
            for file in pictures.iterdir():
                if _PICTURE_NAME.fullmatch(file.name):
                    file.unlink(missing_ok=True)
            while not self._stop.is_set():
                try:
                    self._poll()
                except OSError as error:
                    self._report_failure(error)
                self._stop.wait(self.interval)
        except Exception:
            logger.exception(
                "Live detection preview stopped; event detection continues"
            )
        finally:
            with self._lock:
                self._active.clear()
                self._pending.clear()
            self._remove_session()

    def _report_failure(self, error: Exception) -> None:
        message = str(error)
        if message != self._failure:
            logger.warning("Live detection preview unavailable: %s", message)
            self._failure = message

    def _remove_session(self) -> None:
        path = self.directory / "session.json"
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(session, dict) and session.get("runId") == self.run_id:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            logger.exception("Could not remove live preview session")

    def _poll(self) -> None:
        active = {key for key in self._sources.values() if self._has_viewer(key)}
        with self._lock:
            self._active = active
            ready = {
                key: pending
                for key, pending in self._pending.items()
                if key[0] in active
            }
            self._pending.clear()
        now = monotonic()
        if now - self._heartbeat >= 1.0:
            _atomic_json(
                self.directory / "session.json",
                {
                    "version": 1,
                    "runId": self.run_id,
                    "updatedAt": datetime.now(UTC).isoformat(),
                },
            )
            self._heartbeat = now
        for (source_key, rule_id), (source, observation) in ready.items():
            if self._stop.is_set():
                break
            try:
                self._write_frame(source_key, rule_id, source, observation)
                self._failure = None
            except OSError as error:
                self._report_failure(error)

    def _has_viewer(self, source_key: str) -> bool:
        try:
            lease = json.loads(
                (self.directory / "leases" / f"{source_key}.json").read_text(
                    encoding="utf-8"
                )
            )
            return (
                isinstance(lease, dict)
                and lease.get("version") == 1
                and isinstance(lease.get("expiresAt"), (int, float))
                and time() < lease["expiresAt"] <= time() + 30
            )
        except (FileNotFoundError, ValueError):
            return False

    def _write_frame(
        self, source_key: str, rule_id: str, source: str, observation: Observation
    ) -> None:
        assert observation.image is not None
        height, width = observation.image.shape[:2]
        identities = self._identities.get(rule_id)
        record = {
            "version": 1,
            "runId": self.run_id,
            "sourceKey": source_key,
            "ruleId": rule_id,
            "publishedAt": datetime.now(UTC).isoformat(),
            "image": {"width": width, "height": height},
            "boxes": [
                {
                    "x1": box.x1,
                    "y1": box.y1,
                    "x2": box.x2,
                    "y2": box.y2,
                    "label": box.label,
                    "confidence": box.confidence,
                    "trackId": box.track_id,
                    "outline": _outline(box.outline),
                    "identity": _identity(
                        identities.identity(source, box.track_id)
                        if identities is not None and box.track_id is not None
                        else None
                    ),
                }
                for box in observation.boxes
            ],
        }
        # The poll read the leases before taking the lock; a viewer can leave and
        # a frame arrive in between.
        if self._has_viewer(source_key):
            _atomic_json(
                self.directory / "frames" / f"{source_key}.{rule_id}.json", record
            )
            self._maybe_write_picture(source_key, observation.image)

    def _maybe_write_picture(self, source_key: str, image: np.ndarray) -> None:
        """Share a small JPEG of the already-decoded frame so the Web UI needs no extra FFmpeg."""
        now = monotonic()
        if now - self._last_picture.get(source_key, 0.0) < PREVIEW_PICTURE_INTERVAL:
            return
        height, width = image.shape[:2]
        if width > PREVIEW_PICTURE_WIDTH:
            new_height = max(2, int(round(height * (PREVIEW_PICTURE_WIDTH / width))))
            small = cv2.resize(
                image,
                (PREVIEW_PICTURE_WIDTH, new_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = image
        ok, encoded = cv2.imencode(
            ".jpg",
            small,
            [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_PICTURE_QUALITY],
        )
        if not ok:
            return
        _atomic_bytes(
            self.directory / "pictures" / f"{source_key}.jpg", encoded.tobytes()
        )
        self._last_picture[source_key] = now
