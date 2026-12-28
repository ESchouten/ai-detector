"""How monitoring goes, as the app is told it: states and codes, no sentences."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from aidetector.application.ports import StatusReason
from aidetector.server.problems import Code

State = Literal[
    "paused", "preparing", "connecting", "watching", "degraded", "stopping", "failed"
]
CameraState = Literal["unwatched", "connecting", "watched", "offline"]
Notice = StatusReason | Literal["nvidia_driver_old"]


class Told(BaseModel):
    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)


class Trouble(Told):
    """What went wrong: a code the app words, and what its words need."""

    code: Code
    params: dict[str, str | int | float] = {}


class Behind(Told):
    detector: str
    waiting: bool
    """It waits until an AI answered or an alert was sent."""


class CameraStatus(Told):
    id: str
    state: CameraState
    seen: datetime | None = None
    """When its latest picture was taken."""
    picture: str | None = None
    """How large that is, such as `640 × 360`."""
    offline: StatusReason | Literal["no_pictures"] | None = None
    behind: Behind | None = None
    """A detector that does not keep up with its pictures."""
    not_recording: list[str] = []
    """The detectors whose recordings of it could not be saved."""


class Undelivered(Told):
    """A detector whose latest alert, or check by an AI, failed."""

    detector: str
    to: str
    """`telegram-1`, `webhook-2`, `alarm`, or `ai`."""


class OutOfReach(Told):
    """What tells who individuals are, and has not been there for a while: a
    connected system, or what that has it from itself."""

    name: str | None
    """None for the connected system."""
    refused: bool
    """It is there, but does not accept the login."""


class Preparing(Told):
    step: str
    """A reason of the detector, or `nvidia_...` for a step of the server's own."""
    detector: str | None = None


class Status(Told):
    state: State
    on: bool
    """Switched on, also while it cannot start or waits to start again."""
    trouble: Trouble | None = None
    failing: bool = False
    """It failed five times or more in a row."""
    again_at: datetime | None = None
    """When it is started again after it failed."""
    preparing: Preparing | None = None
    notice: Notice | None = None
    """What detection goes on without, such as acceleration or a newer driver."""
    cameras: list[CameraStatus] = []
    undelivered: list[Undelivered] = []
    out_of_reach: list[OutOfReach] = []
    engines: dict[str, str] = {}
    """What runs the model of each detector."""
    storage_low: int | None = None
    """The bytes left for recordings, when that is almost nothing."""
