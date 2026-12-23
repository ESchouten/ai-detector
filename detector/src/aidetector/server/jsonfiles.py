"""JSON files that are replaced whole, readable only by their owner."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4


def read_json(path: Path, missing: Any = None) -> Any:
    """The file's value, or `missing` when there is no file. A file that is
    not JSON raises `json.JSONDecodeError`."""
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError):
        return missing
    return json.loads(text)


def write_json(path: Path, value: Any) -> None:
    """Whoever reads the file sees it as it was or as it is now."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        descriptor = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, indent=2, ensure_ascii=False)
            output.write("\n")
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
