"""app.json: what the server notes about this computer.

Everything a person sets is in config.json. These notes stay with the
installation, so a backup and restoring one leave them alone. A note that
cannot be read is no note at all.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from aidetector.server.jsonfiles import read_json, write_json

logger = logging.getLogger(__name__)


class PairedDevice(BaseModel):
    """A device that may open the app: only the hash of its key is kept."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    hash: str
    created: float
    """Seconds since the epoch, as `expires`."""
    expires: float


def _note[T](value: Any, kind: type[T] | Any) -> T | None:
    try:
        return TypeAdapter(kind).validate_python(value)
    except ValidationError:
        return None


class Notes:
    """One change of the file at a time: the settings, the detector and
    pairing all make notes."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = Lock()

    def _saved(self) -> dict[str, Any]:
        try:
            saved = read_json(self.path, {})
        except json.JSONDecodeError:
            logger.warning("app.json is damaged; devices must pair again")
            return {}
        return saved if isinstance(saved, dict) else {}

    @property
    def monitoring(self) -> bool:
        """Whether monitoring resumes when the server starts."""
        return _note(self._saved().get("monitoring"), bool) is True

    @property
    def outages(self) -> dict[str, datetime]:
        """The cameras people were warned about, by ID, and since when each
        is not watched."""
        return _note(self._saved().get("outages"), dict[str, datetime]) or {}

    @property
    def port(self) -> int | None:
        """Where the desktop app moved when another program had its port."""
        return _note(self._saved().get("port"), int)

    @property
    def devices(self) -> list[PairedDevice]:
        return _note(self._saved().get("devices"), list[PairedDevice]) or []

    def _change(self, key: str, change: Callable[[Any], Any]) -> None:
        with self._lock:
            saved = self._saved()
            value = change(saved.get(key))
            if value == saved.get(key):
                # In particular a new installation gets no file for "off".
                return
            if value is None:
                saved.pop(key, None)
            else:
                saved[key] = value
            write_json(self.path, saved)

    def set_monitoring(self, enabled: bool) -> None:
        self._change("monitoring", lambda _: enabled or None)

    def set_outages(self, outages: dict[str, datetime]) -> None:
        self._change(
            "outages",
            lambda _: (
                {camera: since.isoformat() for camera, since in outages.items()} or None
            ),
        )

    def set_port(self, port: int | None) -> None:
        self._change("port", lambda _: port)

    def change_devices(
        self, change: Callable[[list[PairedDevice]], list[PairedDevice]]
    ) -> None:
        def changed(saved: Any) -> Any:
            devices = change(_note(saved, list[PairedDevice]) or [])
            return [device.model_dump() for device in devices] or None

        self._change("devices", changed)

    def keep_only_notes(self, convert_camera: Callable[[str], str]) -> None:
        """Leaves only the notes in the file, which held settings too up to
        version 1.0."""
        with self._lock:
            saved = self._saved()
            kept: dict[str, Any] = {
                key: saved[key]
                for key in ("monitoring", "port", "devices")
                if key in saved
            }
            outages = _note(saved.get("outages"), dict[str, str]) or {}
            if outages:
                kept["outages"] = {
                    convert_camera(id): since for id, since in outages.items()
                }
            write_json(self.path, kept)
