"""Disk space."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3


@dataclass(frozen=True)
class Space:
    free: int
    total: int

    @property
    def low(self) -> bool:
        return self.free < max(2 * GIB, self.total * 0.05)


def space_for(directory: Path) -> Space:
    """On the disk it is on, or will be once it is made."""
    while not directory.exists():
        directory = directory.parent
    usage = shutil.disk_usage(directory)
    return Space(usage.free, usage.total)


def size_of(directory: Path) -> int:
    """The bytes of all files in it, links not followed."""
    total = 0
    for root, _, files in os.walk(directory):
        for name in files:
            # The detector can remove one meanwhile.
            path = Path(root, name)
            total += path.lstat().st_size if path.is_symlink() or path.exists() else 0
    return total
