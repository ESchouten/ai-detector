"""app.json: what the server notes about this computer.

What a person sets is in config.json. These notes stay with the installation,
so a backup does not hold them and restoring one leaves them alone. A note
that cannot be read is as good as none.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)

from aidetector.server.files import read_json, write_json

logger = logging.getLogger(__name__)


def _or_none(value: Any, read: ValidatorFunctionWrapHandler) -> Any:
    try:
        return read(value)
    except ValidationError:
        return None


type Note[T] = Annotated[T | None, WrapValidator(_or_none)]


class Subscription(BaseModel):
    """Where a phone takes messages, wherever it is, and what only it can read
    them with (RFC 8291)."""

    model_config = ConfigDict(frozen=True)

    endpoint: Annotated[str, Field(pattern=r"^https://[^/]", max_length=2000)]
    p256dh: Annotated[str, Field(pattern=r"^[\w-]{87}$")]
    auth: Annotated[str, Field(pattern=r"^[\w-]{22}$")]


class PairedDevice(BaseModel):
    """A device that may open the app. Only the hash of its key is kept."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    hash: str
    created: float
    """In milliseconds since the epoch, as versions 1.0 and 2.0 noted it, and
    so is `expires`."""
    expires: float
    push: Subscription | None = None
    """For who wants alerts on this phone."""
    language: str | None = None
    """What that asked for them in."""


class Noted(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    monitoring: Note[bool] = None
    """Whether monitoring goes on when the server starts."""
    port: Note[int] = None
    """The port the server moved to when another program had its own."""
    devices: Note[list[PairedDevice]] = None
    push_key: Note[str] = None
    """What alerts to phones are signed with."""
    outages: Note[dict[str, AwareDatetime]] = None
    """The cameras people were warned about, and since when each is not watched."""


class Notes:
    def __init__(self, path: Path):
        self.path = path
        self._one_at_a_time = Lock()

    def read(self) -> Noted:
        try:
            saved = read_json(self.path)
        except json.JSONDecodeError:
            logger.warning("app.json is damaged: devices have to pair again")
            saved = None
        return Noted.model_validate(saved if isinstance(saved, dict) else {})

    def change(self, change: Callable[[Noted], dict[str, Any]]) -> None:
        """`change` gives the notes that differ, by name. Pairing, monitoring
        and warnings each change their own at any time."""
        with self._one_at_a_time:
            noted = self.read()
            changed = noted.model_copy(update=change(noted))
            if changed != noted:
                self._write(changed)

    def note(self, **notes: Any) -> None:
        """What the server notes for its next start. It goes on without on a
        disk that is full."""
        try:
            self.change(lambda _: {name: note or None for name, note in notes.items()})
        except OSError as error:
            logger.warning("Could not note %s: %s", ", ".join(notes), error)

    def _write(self, noted: Noted) -> None:
        write_json(self.path, noted.model_dump(mode="json", exclude_none=True))

    def keep_only_notes(self, camera_now: Callable[[str], str]) -> None:
        """Takes the settings of version 1.0 out of the file, which held them
        too. `camera_now` gives the ID that a camera has now."""
        with self._one_at_a_time:
            noted = self.read()
            kept = noted.model_dump(include=set(Noted.model_fields))
            kept["outages"] = {
                camera_now(id): since for id, since in (noted.outages or {}).items()
            } or None
            self._write(Noted.model_validate(kept))
