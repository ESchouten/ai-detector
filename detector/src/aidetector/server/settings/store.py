"""config.json on disk, one change at a time.

Every read checks the file anew, since a person may edit it. The last valid
settings are kept beside it, to go back to when it cannot be read.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aidetector.server.files import read_json, write_json
from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings.following import note_changes, refitted
from aidetector.server.settings.model import (
    Json,
    Settings,
    checked,
    new_settings,
    read,
    written,
)
from aidetector.server.settings.presets import Presets
from aidetector.server.settings.version_1_0 import (
    camera_then,
    from_version_1_0,
    is_version_1_0,
)

logger = logging.getLogger(__name__)


class SettingsStore:
    def __init__(self, config: Path, notes: Notes, presets: Presets):
        self.config = config
        self.notes = notes
        self.presets = presets
        self.snapshot = config.with_name(f"{config.name}.last-valid")
        self._remembered: Json | None = None
        self._one_at_a_time = asyncio.Lock()

    # ---- the files -----------------------------------------------------------------------

    def _json(self, path: Path) -> Any:
        try:
            return read_json(path)
        except json.JSONDecodeError:
            raise Problem("settings_damaged", file=str(path)) from None

    def _present_form(self, config: Any, app: Any) -> Any:
        if not is_version_1_0(config, app):
            return config
        return from_version_1_0(config, app, self.presets.kind_of)

    def _files(self) -> tuple[Any, Any]:
        """config.json, and app.json when that can hold settings too."""
        config = self._json(self.config)
        old = config is None or is_version_1_0(config, None)
        return config, self._json(self.notes.path) if old else None

    def _load(self) -> Settings:
        config, app = self._files()
        if config is None and not is_version_1_0(None, app):
            if self._json(self.snapshot) is not None:
                raise Problem("settings_missing")
            return new_settings()
        try:
            settings = read(self._present_form(config, app))
        except Problem as problem:
            wrong = problem.params.get("detail")
            raise Problem(
                "settings_damaged", file=str(self.config), detail=wrong
            ) from None
        if written(settings) != self._remembered:
            settings = note_changes(settings, self._before())
        if is_version_1_0(config, app):
            self._save_converted(settings)
        self._remember(settings)
        return settings

    def _save_converted(self, settings: Settings) -> None:
        """Those of version 1.0, in the present form, with its files beside them."""
        try:
            self._set_aside("version-1.0")
            write_json(self.config, written(settings))
            self.notes.keep_only_notes(camera_then)
        except OSError:
            # Settings that can be read hold, also on a disk that is full or read-only.
            logger.exception("Could not save the settings in their new form")

    def _remember(self, settings: Settings) -> None:
        contents = written(settings)
        if contents == self._remembered:
            return
        try:
            write_json(self.snapshot, contents)
            self._remembered = contents
        except OSError:
            logger.exception("Could not keep the last valid settings")

    def _last_valid(self) -> Settings | None:
        saved = self._json(self.snapshot)
        if saved is None:
            return None
        if isinstance(saved, dict) and "config" in saved:
            # Up to version 1.0 it held both files under their names.
            saved = self._present_form(saved["config"], saved.get("app"))
        return read(saved)

    def _before(self) -> Settings | None:
        """The last valid settings, which tell what was changed in the file since."""
        try:
            return self._last_valid()
        except Problem:
            # Without them the present ones hold all the same.
            logger.exception("Could not read the last valid settings")
            return None

    def _save(self, settings: Settings) -> None:
        write_json(self.config, written(settings))
        self._remember(settings)

    def _set_aside(self, reason: str) -> None:
        """Copies the files as they are before they are replaced."""
        for path in (self.config, self.notes.path):
            copy = path.with_name(f"{path.name}.{reason}")
            if path.is_file():
                shutil.copyfile(path, copy)
                copy.chmod(0o600)

    def _replace(self, settings: Settings, reason: str) -> Settings:
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S.%fZ")
        self._set_aside(f"{now}.{reason}")
        self._save(settings)
        return settings

    # ---- what the server does with them --------------------------------------------------

    async def read(self) -> Settings:
        async with self._one_at_a_time:
            return self._load()

    async def update[T](
        self, change: Callable[[Settings], tuple[Settings, T]]
    ) -> tuple[Settings, T]:
        """Changes the settings. `change` gives them with what it wants to tell."""
        async with self._one_at_a_time:
            present = self._load()
            settings, told = change(present)
            settings = checked(settings)
            if written(settings) != written(present):
                self._save(settings)
            return settings, told

    def recoverable(self) -> bool:
        try:
            return self._last_valid() is not None
        except Problem:
            return False

    async def recover(self) -> Settings:
        """Goes back to the last valid settings, when these cannot be read."""
        async with self._one_at_a_time:
            settings = self._last_valid()
            if settings is None:
                raise Problem("no_valid_settings", status=404)
            return self._replace(settings, "invalid")

    async def restore(self, config: Any, app: Any = None) -> Settings:
        """Takes the settings of a backup, whether these can be read or not."""
        async with self._one_at_a_time:
            settings = note_changes(read(self._present_form(config, app)))
            return self._replace(settings, "replaced")

    async def replace(self, edited: Json, opened: Json) -> Settings:
        """All settings as a person edited them, `opened` being those they
        started from."""
        async with self._one_at_a_time:
            present = self._load()
            if written(present) != opened:
                raise Problem("settings_changed_meanwhile", status=409)
            settings = note_changes(read(edited), present)
            self._save(settings)
            return settings

    async def refit(self) -> Settings | None:
        """Settings that a newer version cannot read, with every kind of
        individual as its preset has that now; None when that is not it."""
        async with self._one_at_a_time:
            try:
                self._load()
                return None
            except Problem:
                pass
            config, app = self._files()
            settings = refitted(
                self._present_form(config, app), self.presets.identities.valid()
            )
            try:
                return settings and self._replace(settings, "invalid")
            except OSError:
                logger.exception("Could not save the settings as their presets are now")
                return None
