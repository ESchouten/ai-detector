"""The settings, to keep and to bring back."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

from aidetector.server.downloads.zipping import Entry, as_json
from aidetector.server.problems import Problem
from aidetector.server.settings.model import Settings, written

README = """AI Detector settings backup

Includes cameras, detectors and alert settings, including saved passwords and
tokens. Keep this ZIP private.

To restore it, choose Restore a backup in Settings, or in the first step of
setting up a new installation.

Recordings, models, own presets and connected devices are not included.
"""


def backup(settings: Settings) -> list[Entry]:
    return [("config.json", as_json(written(settings))), ("README.txt", README)]


def in_backup(contents: bytes) -> tuple[Any, Any]:
    """config.json, and app.json of version 1.0, which had settings in both.
    Some browsers unpack what they save, so config.json by itself will do."""
    try:
        if not zipfile.is_zipfile(io.BytesIO(contents)):
            return json.loads(contents), None
        with zipfile.ZipFile(io.BytesIO(contents)) as archive:
            app = "app.json" in archive.namelist() and archive.read("app.json")
            config = json.loads(archive.read("config.json"))
            return config, json.loads(app) if app else None
    except (zipfile.BadZipFile, KeyError, ValueError):
        raise Problem("not_a_backup") from None
