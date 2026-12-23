"""Publish bounded latest observations for viewers through the shared data folder."""

import logging
import re
from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, time
from uuid import uuid4

import cv2
import numpy as np
from pydantic import ValidationError

from aidetector.adapters.files import replace_file
from aidetector.adapters.media.images import encode_jpeg
from aidetector.adapters.sources.streams import CapturedFrame, next_moment
from aidetector.application.ports import TrackIdentities
from aidetector.contract.live import (
    LiveBox,
    LiveCandidate,
    LiveFrame,
    LiveIdentity,
    LiveImage,
    LiveLease,
    LiveSession,
)
from aidetector.domain.models import Individual, Observation

logger = logging.getLogger(__name__)
# What a run before this one left there, also under what a camera was called then.
_LEFT = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)?\.(?:json|jpg|[a-f0-9]{32}\.tmp)")
# A watched camera's pictures, as the web app showed them from its own
# connection to the camera: about eight a second, 960 pixels wide.
PICTURE_INTERVAL = 1 / 8
PICTURE_WIDTH = 960
PICTURE_QUALITY = 80
# Pixels an outline may stray from the segmentation's, to draw it with fewer points.
OUTLINE_TOLERANCE = 2.0


def _identity(individual: Individual | None) -> LiveIdentity | None:
    if individual is None:
        return None
    return LiveIdentity(
        sighting=individual.sighting,
        name=individual.name,
        candidates=[
            LiveCandidate(name=candidate.name, score=round(candidate.score, 3))
            for candidate in individual.candidates
        ],
    )


def _outline(points: tuple[tuple[int, int], ...]) -> list[tuple[int, int]]:
    if not points:
        return []
    simple = cv2.approxPolyDP(
        np.asarray(points, np.int32), OUTLINE_TOLERANCE, closed=True
    )
    return [(x, y) for x, y in simple.reshape(-1, 2).tolist()]


class LivePreview:
    """Own one publishing thread; inference only replaces pending immutable observations.

    It also shows the pictures of the cameras it captures, so the web app does
    not open a second connection to a camera the detector already reads.
    """

    def __init__(self, directory: Path, interval: float = 0.125):
        self.directory = directory
        self.interval = interval
        self.run_id = uuid4().hex
        self._cameras: set[str] = set()
        self._pending: dict[tuple[str, str], Observation] = {}
        self._identities: dict[str, TrackIdentities] = {}
        self._active: set[str] = set()
        self._lock = Lock()
        self._stop = Event()
        self._failure: str | None = None
        self._heartbeat = 0.0
        self._pictured: frozenset[str] = frozenset()
        self._pictures: dict[str, np.ndarray] = {}
        self._next_picture: dict[str, float] = {}

    def wants(self, camera: str, sampled_at: float) -> bool:
        with self._lock:
            return (
                camera in self._active
                and camera in self._pictured
                and sampled_at >= self._next_picture.get(camera, 0.0)
            )

    def show(self, camera: str, frame: CapturedFrame, sampled_at: float) -> None:
        if not self.wants(camera, sampled_at):
            return
        # Shrunk on the camera's thread, and only once when a detector keeps
        # the same width; encoded and written on the publishing thread.
        image = frame.at_width(PICTURE_WIDTH).image
        with self._lock:
            self._next_picture[camera] = next_moment(sampled_at, PICTURE_INTERVAL)
            self._pictures[camera] = image

    def observer(
        self,
        detector: str,
        cameras: Collection[str],
        identities: TrackIdentities | None = None,
    ) -> Callable[[str, Observation], None]:
        """Register a detector's cameras before open(); return a nonblocking callback.

        With identities, tracked boxes carry who they are, looked up as each
        picture is written.
        """
        self._cameras.update(cameras)
        if identities is not None:
            self._identities[detector] = identities

        def publish(camera: str, observation: Observation) -> None:
            with self._lock:
                if camera in self._active:
                    self._pending[camera, detector] = observation

        return publish

    @contextmanager
    def open(self, pictured: Collection[str] = ()) -> Generator[None]:
        """Publish until closed, with the pictures of the `pictured` cameras."""
        self._pictured = frozenset(pictured)
        thread = Thread(target=self._supervise, name="live-preview")
        thread.start()
        try:
            yield
        finally:
            self._stop.set()
            thread.join()

    def _supervise(self) -> None:
        try:
            for name in ("frames", "pictures"):
                folder = self.directory / name
                folder.mkdir(parents=True, exist_ok=True)
                for file in folder.iterdir():
                    if _LEFT.fullmatch(file.name):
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
                self._pictures.clear()
            self._remove_session()

    def _report_failure(self, error: Exception) -> None:
        message = str(error)
        if message != self._failure:
            logger.warning("Live detection preview unavailable: %s", message)
            self._failure = message

    def _remove_session(self) -> None:
        path = self.directory / "session.json"
        try:
            session = LiveSession.model_validate_json(path.read_bytes())
            if session.run_id == self.run_id:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            logger.exception("Could not remove live preview session")

    def _poll(self) -> None:
        active = {camera for camera in self._cameras if self._has_viewer(camera)}
        with self._lock:
            self._active = active
            ready = {
                key: pending
                for key, pending in self._pending.items()
                if key[0] in active
            }
            self._pending.clear()
            pictures = {
                camera: image
                for camera, image in self._pictures.items()
                if camera in active
            }
            self._pictures.clear()
        now = monotonic()
        if now - self._heartbeat >= 1.0:
            session = LiveSession(
                run_id=self.run_id,
                updated_at=datetime.now(UTC),
                pictures=sorted(self._pictured),
            )
            replace_file(
                self.directory / "session.json", session.model_dump_json().encode()
            )
            self._heartbeat = now
        for (camera, detector), observation in ready.items():
            if self._stop.is_set():
                break
            try:
                self._write_frame(camera, detector, observation)
                self._failure = None
            except OSError as error:
                self._report_failure(error)
        for camera, image in pictures.items():
            if self._stop.is_set():
                break
            try:
                replace_file(
                    self.directory / "pictures" / f"{camera}.jpg",
                    encode_jpeg(image, quality=PICTURE_QUALITY),
                )
                self._failure = None
            except PermissionError:
                # Windows refuses to replace a picture the web app reads at that
                # moment; the next one follows an eighth of a second later.
                continue
            except OSError as error:
                self._report_failure(error)

    def _has_viewer(self, camera: str) -> bool:
        try:
            lease = LiveLease.model_validate_json(
                (self.directory / "leases" / f"{camera}.json").read_bytes()
            )
        except (FileNotFoundError, ValidationError):
            return False
        return time() < lease.expires_at <= time() + 30

    def _write_frame(
        self, camera: str, detector: str, observation: Observation
    ) -> None:
        assert observation.image is not None
        height, width = observation.image.shape[:2]
        identities = self._identities.get(detector)
        frame = LiveFrame(
            run_id=self.run_id,
            camera=camera,
            detector=detector,
            published_at=datetime.now(UTC),
            image=LiveImage(width=width, height=height),
            boxes=[
                LiveBox(
                    x1=box.x1,
                    y1=box.y1,
                    x2=box.x2,
                    y2=box.y2,
                    label=box.label,
                    confidence=box.confidence,
                    track_id=box.track_id,
                    outline=_outline(box.outline),
                    identity=_identity(
                        identities.identity(camera, box.track_id)
                        if identities is not None and box.track_id is not None
                        else None
                    ),
                )
                for box in observation.boxes
            ],
        )
        # The poll read the leases before taking the lock; a viewer can leave and
        # a frame arrive in between.
        if self._has_viewer(camera):
            replace_file(
                self.directory / "frames" / f"{camera}.{detector}.json",
                frame.model_dump_json().encode(),
            )
