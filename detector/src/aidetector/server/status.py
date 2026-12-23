"""How monitoring goes, as the app is told it: states and reasons, never sentences."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from aidetector.application.ports import StatusReason

Phase = Literal["stopped", "checking", "starting", "running", "stopping", "failed"]
Readiness = Literal[
    "idle", "preparing", "connecting", "monitoring", "degraded", "failed"
]
CameraState = Literal[
    "connecting", "receiving", "monitoring", "offline", "failed", "paused"
]
Offline = StatusReason | Literal["no_frames"]
"""Why a camera is offline: as the detector said, or no pictures for a while."""


class Model(BaseModel):
    model_config = ConfigDict(frozen=True)


class Trouble(Model):
    """What went wrong, as a code the app words, with what the words need."""

    code: str
    params: dict[str, str | int | float] = {}


class Behind(Model):
    """A detector that has not finished a picture of a camera for too long."""

    detector: str
    waiting_delivery: bool
    """It waits for an AI check or a delivery to finish."""


class CameraStatus(Model):
    id: str
    state: CameraState
    last_frame_at: datetime | None = None
    offline: Offline | None = None
    """Why it is offline."""
    behind: Behind | None = None
    recording_failed: list[str] = []
    """The detectors whose recordings of it could not be saved."""


class Issue(Model):
    """A detector that could not deliver an event or have it checked."""

    detector: str
    destination: str
    """`telegram-1`, `webhook-2`, `alarm` or `ai`."""


class Engine(Model):
    detector: str
    engine: str


class Preparation(Model):
    reason: StatusReason | None
    detector: str | None = None


class RuntimeStatus(Model):
    phase: Phase
    readiness: Readiness
    monitoring: bool
    """Switched on: also while it prepares, restarts or cannot start."""
    trouble: Trouble | None = None
    """Why it stopped, or cannot start."""
    failing: bool = False
    """It failed five times in a row and has not been ready since."""
    restart_at: datetime | None = None
    cameras: list[CameraStatus] = []
    preparation: Preparation | None = None
    getting_ready: str | None = None
    """What the server does before the detector can start, such as
    `nvidia_download`."""
    notice: StatusReason | None = None
    issues: list[Issue] = []
    engines: list[Engine] = []
    storage_low: int | None = None
    """The bytes left where recordings go, when that is almost nothing."""
