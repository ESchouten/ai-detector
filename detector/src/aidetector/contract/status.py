"""What a detector tells the program that started it, a line each on its output."""

from typing import Literal

from pydantic import AwareDatetime, Field

from aidetector.application.ports import StatusKind
from aidetector.configuration.common import Id
from aidetector.contract.shape import Shape

STATUS_PREFIX = "AIDETECTOR_STATUS "
"""What such a line begins with; everything else is a log for people."""


class StatusRecord(Shape):
    """A line of the detector's output after `STATUS_PREFIX`."""

    version: Literal[1] = 1
    event: StatusKind
    at: AwareDatetime
    camera: Id | None = None
    message: str | None = None
    detector: Id | None = None
    destination: str | None = Field(
        default=None, pattern=r"^(?:alarm|(?:disk|telegram|webhook)-[1-9]\d*)$"
    )
