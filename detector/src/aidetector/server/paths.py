"""Where an installation keeps what it knows."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def data_directory(packaged: bool) -> Path:
    """`AIDETECTOR_DATA_DIR`, else where this system keeps the data of
    programs, and for a checkout the working folder."""
    if chosen := os.environ.get("AIDETECTOR_DATA_DIR"):
        return Path(chosen).expanduser().resolve()
    if not packaged:
        return Path.cwd()
    home = Path.home()
    match sys.platform:
        case "win32":
            local = os.environ.get("LOCALAPPDATA", home / "AppData" / "Local")
            return Path(local) / "AI Detector"
        case "darwin":
            return home / "Library" / "Application Support" / "AI Detector"
        case _:
            share = os.environ.get("XDG_DATA_HOME", home / ".local" / "share")
            return Path(share) / "ai-detector"


class Paths:
    def __init__(self, data: Path):
        self.data = data
        self.config = data / "config.json"
        """All that a person sets."""
        self.notes = data / "app.json"
        """What the server notes about this computer."""
        self.presets = data / "presets"
        """The installation's own presets."""
        self.detections = data / "detections"
        self.individuals = data / "individuals"
        self.history = data / "history"
        self.models = data / "models"
        self.logs = data / "logs"
        self.camera_checks = data / ".camera-checks"
