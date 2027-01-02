"""What helps to find out why something does not work: logs, this computer and
the settings, without pictures, devices and secrets."""

from __future__ import annotations

import json
import os
import platform
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from aidetector.server.downloads.zipping import Entry, as_json
from aidetector.server.logs import redact, without_colours
from aidetector.server.paths import Paths

README = """AI Detector diagnostics

Includes available rotated logs, runtime details and redacted settings. No
recordings are included. Review the files before sharing: logs may include
local paths and camera addresses.
"""
HIDDEN = "***"
SECRET = re.compile(
    r"key|token|password|secret|headers|authorization|chat|topic", re.IGNORECASE
)
"""Settings that hold one. Who knows the address of a health check or a webhook
can use it too."""
ADDRESSES = {"health", "webhook"}
LOG = re.compile(r".+\.log(\.\d+)?")
ABOUT_INDIVIDUALS = re.compile(r"(exits|places|floors|maps)\.json|[a-z]+\.jsonl(\.1)?")
"""How places, shared floors and outside systems go. The rest is about who was seen."""


class _Secrets:
    """Takes secrets out of the settings, and out of whatever repeats them."""

    def __init__(self) -> None:
        self._found: set[str] = set()

    def taken_from(self, settings: Any, within: str = "", secret: bool = False) -> Any:
        match settings:
            case str() if secret:
                bare = re.sub(r"^(bearer|basic)\s+", "", settings, flags=re.IGNORECASE)
                # A shorter one would take ordinary words out of the logs.
                self._found.update(s for s in (settings, bare) if len(s) >= 4)
                return HIDDEN
            case str():
                return redact(settings)
            case list():
                return [self.taken_from(each, within, secret) for each in settings]
            case dict():
                # A recipient without a name can be called by its number.
                chat = settings.get("chat")
                return {
                    redact(name): self.taken_from(
                        value,
                        name,
                        secret
                        or SECRET.fullmatch(name) is not None
                        or (name == "url" and within in ADDRESSES)
                        or (name == "name" and value == chat),
                    )
                    for name, value in settings.items()
                }
        return settings

    def hidden(self, text: str) -> str:
        for secret in sorted(self._found, key=len, reverse=True):
            text = text.replace(secret, HIDDEN)
        return redact(without_colours(text))

    def hidden_in(self, value: Any) -> Any:
        match value:
            case str():
                return self.hidden(value)
            case list():
                return [self.hidden_in(each) for each in value]
            case dict():
                return {self.hidden(k): self.hidden_in(v) for k, v in value.items()}
        return value


def _json_in(path: Path) -> Any:
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        return {"unreadable": type(error).__name__}


def diagnostics(paths: Paths, version: str, runtime: Any) -> Iterator[Entry]:
    """`runtime` is what the detector said of the hardware it uses."""
    secrets = _Secrets()
    notes = _json_in(paths.notes)
    if isinstance(notes, dict):
        for secret in ("devices", "push_key"):
            notes.pop(secret, None)
    settings = {
        paths.config.name: secrets.taken_from(_json_in(paths.config)),
        paths.notes.name: secrets.taken_from(notes),
    }
    yield "README.txt", README
    for name, value in settings.items():
        yield f"settings/{name}", as_json(value)
    system = {
        "version": version,
        "platform": platform.system(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "cpu": platform.processor(),
        "processors": os.cpu_count(),
        "python": platform.python_version(),
        "runtime": runtime,
    }
    yield "system.json", as_json(secrets.hidden_in(system))
    for log in _files(paths.logs, LOG):
        yield f"logs/{log.name}", secrets.hidden(log.read_text("utf-8", "replace"))
    kinds = sorted(paths.individuals.iterdir()) if paths.individuals.is_dir() else []
    for kind in kinds:
        for file in _files(kind, ABOUT_INDIVIDUALS):
            name = f"individuals/{kind.name}/{file.name}"
            if file.suffix == ".json":
                yield name, as_json(secrets.hidden_in(_json_in(file)))
            else:
                yield name, _lines(file, secrets.hidden_in)


def _files(directory: Path, wanted: re.Pattern[str]) -> list[Path]:
    if not directory.is_dir():
        return []
    files = sorted(directory.iterdir())
    return [file for file in files if file.is_file() and wanted.fullmatch(file.name)]


def _lines(file: Path, hidden_in: Callable[[Any], Any]) -> str:
    """A file with a JSON value on each line, of which one can be damaged."""

    def line(text: str) -> str:
        try:
            return json.dumps(hidden_in(json.loads(text)), ensure_ascii=False)
        except ValueError:
            return str(hidden_in(text))

    lines = file.read_text("utf-8", "replace").splitlines()
    return "".join(f"{line(text)}\n" for text in lines)
