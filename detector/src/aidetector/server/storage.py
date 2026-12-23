"""Disk space, and what can be cleared to free it."""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aidetector.server.settings.presets import identity_models

GIB = 1024**3


@dataclass(frozen=True)
class Space:
    available: int
    total: int

    @property
    def low(self) -> bool:
        return self.available < max(2 * GIB, self.total * 0.05)


def disk_space(directory: Path) -> Space:
    """Where recordings go; before the first one, the folder they will be made in."""
    while not directory.exists() and directory.parent != directory:
        directory = directory.parent
    usage = shutil.disk_usage(directory)
    return Space(usage.free, usage.total)


def folder_size(directory: Path) -> int | None:
    """The bytes of all files under it, without what links point to; None without the folder."""
    if not directory.is_dir():
        return None
    total = 0
    for root, _, files in os.walk(directory):
        for name in files:
            try:
                total += (Path(root) / name).lstat().st_size
            except FileNotFoundError:
                continue
    return total


def clear_model_cache(data: Path, settings: dict[str, Any]) -> None:
    """Only while monitoring is paused. Models the settings name stay."""
    models = data / "models"
    named = [
        model
        for detector in settings.get("detectors", {}).values()
        for model in (
            (detector.get("yolo") or {}).get("model"),
            (detector.get("dino") or {}).get("model"),
        )
        if isinstance(model, str) and model
    ] + [
        model
        for individuals in settings.get("individuals", {}).values()
        for model in identity_models(individuals)
    ]
    kept = set()
    for model in named:
        kept.add(hashlib.sha256(model.encode()).hexdigest()[:16])
        try:
            kept.add((data / model).resolve().relative_to(models.resolve()).parts[0])
        except (ValueError, IndexError):
            pass
    if not models.is_dir():
        return
    for entry in models.iterdir():
        if entry.is_symlink() or entry.name in kept or not entry.is_dir():
            continue
        if entry.name == "prepared" or (
            len(entry.name) == 16 and all(c in "0123456789abcdef" for c in entry.name)
        ):
            shutil.rmtree(entry, ignore_errors=True)
