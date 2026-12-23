"""What a detector tells the program that started it, a line each on its output."""

from typing import Literal

from pydantic import AwareDatetime, Field

from aidetector.application.ports import StatusKind
from aidetector.contract.shape import LiveShape, SourceKey

STATUS_PREFIX = "AIDETECTOR_STATUS "
"""What such a line begins with; everything else is a log for people."""


class StatusRecord(LiveShape):
    """A line of the detector's output after `STATUS_PREFIX`."""

    version: Literal[1] = 1
    event: StatusKind
    at: AwareDatetime
    source_key: SourceKey | None = None
    message: str | None = None
    rule_id: str | None = Field(default=None, pattern=r"^detector-[1-9]\d*$")
    destination_id: str | None = Field(
        default=None, pattern=r"^(?:disk|telegram|webhook)-[1-9]\d*$"
    )
