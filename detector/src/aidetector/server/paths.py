"""Where an installation keeps what it knows."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


def data_directory(packaged: bool) -> Path:
    """The data folder: `AIDETECTOR_DATA_DIR`, the working folder of a source
    checkout, or the system's place for an application's data."""
    if chosen := os.environ.get("AIDETECTOR_DATA_DIR"):
        return Path(chosen).expanduser().resolve()
    if not packaged:
        return Path.cwd()
    home = Path.home()
    if sys.platform == "win32":
        return (
            Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
            / "AI Detector"
        )
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "AI Detector"
    return (
        Path(os.environ.get("XDG_DATA_HOME", home / ".local" / "share")) / "ai-detector"
    )


@dataclass(frozen=True)
class Paths:
    data: Path

    @property
    def config(self) -> Path:
        """Everything a person sets."""
        return self.data / "config.json"

    @property
    def notes(self) -> Path:
        """What the server notes about this computer, never backed up."""
        return self.data / "app.json"

    @property
    def detections(self) -> Path:
        return self.data / "detections"

    @property
    def individuals(self) -> Path:
        return self.data / "individuals"

    @property
    def history(self) -> Path:
        return self.data / "history"

    @property
    def logs(self) -> Path:
        return self.data / "logs"

    @property
    def presets(self) -> Path:
        """A folder of presets of one's own, beside the settings."""
        return self.data / "presets"

    @property
    def camera_checks(self) -> Path:
        return self.data / ".camera-checks"
