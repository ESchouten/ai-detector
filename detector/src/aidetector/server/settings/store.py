"""The settings of an installation, and everything that may change them.

Changes run one at a time: read, change, check, save, then apply to the
running detector. `SettingsFiles` owns the file and the snapshot of the last
valid settings; callers go through the store, so every change stays in that
one sequence.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from aidetector.server.jsonfiles import read_json, write_json
from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings.form import Json, check, empty, normalized
from aidetector.server.settings.presets import (
    IdentityPreset,
    forget_changed,
    refit_identity,
)
from aidetector.server.settings.version_1_0 import (
    from_version_1_0,
    is_version_1_0,
    noted_camera,
)

logger = logging.getLogger(__name__)


class Runtime(Protocol):
    """What the store tells the detector it watches over."""

    async def apply(self) -> None:
        """Its settings changed: start it again with them."""

    async def stop(self) -> None:
        """There is no detector left to run."""

    def saved(self, settings: Json) -> None:
        """Names or the language changed, for which it runs on."""

    def fail(self, error: BaseException) -> None:
        """Applying failed after the settings were saved."""


def dated(reason: str) -> str:
    """The ending of a copy made for a reason that can come more than once."""
    return f"{datetime.now(UTC).strftime('%Y-%m-%dT%H-%M-%S.%f')[:-3]}Z.{reason}"


class SettingsFiles:
    """config.json, and the snapshot of the last valid settings beside it."""

    def __init__(self, config: Path, notes: Notes):
        self.config = config
        self.notes = notes
        self.snapshot = config.with_name(f"{config.name}.last-valid")
        self._remembered = ""

    def _read(self, path: Path) -> Any:
        try:
            return read_json(path)
        except json.JSONDecodeError:
            raise Problem("settings_damaged", file=str(path)) from None

    def saved(self) -> tuple[Any, bool]:
        """The settings as saved, in the present form but unchecked, and
        whether the files held them as version 1.0 did. None without a file."""
        config = self._read(self.config)
        app = None
        if config is None or is_version_1_0(config, None):
            app = self._read(self.notes.path)
        old = is_version_1_0(config, app)
        return (from_version_1_0(config, app) if old else config), old

    def load(self) -> Json:
        """The settings, checked, which become the snapshot to recover from.
        Those of version 1.0 are saved in the present form, the files as they
        were kept beside them."""
        settings, old = self.saved()
        if settings is None:
            if self._read(self.snapshot) is not None:
                raise Problem("settings_missing")
            return empty()
        try:
            form = forget_changed(normalized(settings))
        except Problem as problem:
            raise Problem(
                "settings_invalid",
                file=str(self.config),
                detail=problem.params.get("detail"),
            ) from None
        if old:
            try:
                self.set_aside("version-1.0")
                self.write(form)
                self.notes.keep_only_notes(noted_camera)
            except OSError:
                # Read-only or full storage must not make valid settings unreadable.
                logger.exception("Could not save the settings in their new form")
        self.remember(form)
        return form

    def write(self, settings: Json) -> None:
        write_json(self.config, settings)

    def remember(self, settings: Json) -> None:
        contents = json.dumps(settings, sort_keys=True)
        if contents == self._remembered:
            return
        try:
            write_json(self.snapshot, settings)
            self._remembered = contents
        except OSError:
            logger.exception("Could not save the settings recovery snapshot")

    def last_valid(self) -> Json | None:
        saved = self._read(self.snapshot)
        if saved is None:
            return None
        # Up to version 1.0 it held the two files under their names.
        if isinstance(saved, dict) and "config" in saved:
            return normalized(from_version_1_0(saved.get("config"), saved.get("app")))
        return normalized(saved)

    def set_aside(self, reason: str) -> None:
        """Copies the present files aside, with this ending, before they are replaced."""
        for path in (self.config, self.notes.path):
            copy_to = path.with_name(f"{path.name}.{reason}")
            try:
                shutil.copyfile(path, copy_to)
                copy_to.chmod(0o600)
            except FileNotFoundError:
                pass


def _monitors(settings: Json) -> bool:
    return bool(settings["detectors"])


def for_detector(settings: Json) -> Json:
    """What the detector uses of the settings: it starts again only when that changed."""
    detectors: list[Json] = [
        {
            **detector,
            "id": id,
            # The alarm tells which detector rings it.
            "name": detector["name"] if detector["exporters"]["alarm"] else "",
            "preset": None,
        }
        for id, detector in settings["detectors"].items()
    ]

    def used(entries: Json, ids: set[str]) -> list[Json]:
        return [
            {**entry, "id": id, "name": "", "onvif": None, "device": None}
            for id, entry in entries.items()
            if id in ids
        ]

    return {
        **settings,
        "language": None,
        "detectors": detectors,
        "cameras": used(
            settings["cameras"], {c for d in detectors for c in d["cameras"]}
        ),
        "recipients": used(
            settings["recipients"],
            {a["recipient"] for d in detectors for a in d["exporters"]["telegram"]},
        ),
        "ai_connections": used(
            settings["ai_connections"],
            {q.get("connection") for d in detectors for q in d["vlm"]} - {None},
        ),
        "alarm": (settings.get("alarm") or {}).get("topic"),
        "individuals": [
            {**individuals, "kind": kind, "preset": None}
            for kind, individuals in settings["individuals"].items()
        ],
    }


class SettingsStore:
    def __init__(self, files: SettingsFiles, runtime: Runtime | None = None):
        self.files = files
        self.runtime = runtime
        self._lock = asyncio.Lock()
        self.requested_language: Callable[[], str | None] = lambda: None
        """The language of whoever is answered, for an installation that has none yet."""

    def _load(self) -> Json:
        settings = self.files.load()
        if self.runtime:
            self.runtime.saved(settings)
        return settings

    def _save(self, settings: Json) -> None:
        self.files.write(settings)
        self.files.remember(settings)
        if self.runtime:
            self.runtime.saved(settings)

    def _keep_language(self, settings: Json) -> None:
        """An installation takes the language of whoever first saves settings
        in it, so setup needs no language question."""
        if not settings.get("language") and (language := self.requested_language()):
            settings["language"] = language

    async def read(self) -> Json:
        async with self._lock:
            return self._load()

    def recovery_available(self) -> bool:
        try:
            return self.files.last_valid() is not None
        except Problem:
            return False

    async def _apply(self, settings: Json) -> None:
        if not self.runtime:
            return
        try:
            if _monitors(settings):
                await self.runtime.apply()
            else:
                await self.runtime.stop()
        except Exception as error:
            # The settings are saved. The failure shows in the monitoring
            # status, so a client does not retry an already saved camera.
            self.runtime.fail(error)

    async def _persist(
        self, previous: Json, changed: Json, restart: bool = False
    ) -> None:
        settings = normalized(changed)
        self._keep_language(settings)
        applies = restart or for_detector(previous) != for_detector(settings)
        if previous != settings:
            self._save(settings)
        if applies:
            await self._apply(settings)

    async def update[T](self, change: Callable[[Json], T], restart: bool = False) -> T:
        """Changes the settings with `change`, which returns what the caller is
        told. With `restart` the detector starts again also when nothing
        changed for it."""
        async with self._lock:
            previous = self._load()
            settings = copy.deepcopy(previous)
            result = change(settings)
            await self._persist(previous, settings, restart)
            return result

    async def _replace_all(self, settings: Json, reason: str) -> None:
        check(settings)
        self.files.set_aside(dated(reason))
        self._save(settings)
        await self._apply(settings)

    async def recover(self) -> None:
        """Goes back to the last valid settings, when these cannot be read."""
        async with self._lock:
            settings = self.files.last_valid()
            if settings is None:
                raise Problem("no_valid_settings", status=404)
            await self._replace_all(settings, "invalid")

    async def restore(self, backup: object) -> None:
        """Takes over the settings of a backup, whether these can be read or not."""
        async with self._lock:
            settings = forget_changed(normalized(backup))
            self._keep_language(settings)
            await self._replace_all(settings, "replaced")

    async def replace(self, settings: object, opened: object) -> None:
        """All settings, `opened` as they were read, replaced by those a person made of them."""
        async with self._lock:
            current = self._load()
            if current != opened:
                raise Problem("settings_changed_meanwhile", status=409)
            await self._persist(current, forget_changed(normalized(settings)))

    async def refit_identity(self, presets: list[IdentityPreset]) -> bool:
        """When the saved settings cannot be read, gives identities that follow
        one of `presets` its settings again; says whether that helped. The
        files as they were are kept beside them."""
        async with self._lock:
            try:
                self._load()
                return False
            except Problem:
                pass
            saved, old = self.files.saved()
            settings = refit_identity(saved, presets)
            if settings is None:
                return False
            self.files.set_aside("version-1.0" if old else dated("invalid"))
            self._save(settings)
            return True
