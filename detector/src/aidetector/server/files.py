"""JSON files that only their owner can read, replaced as a whole."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4


def read_json(path: Path) -> Any:
    """The file's value, None without a file. What is not JSON raises
    `json.JSONDecodeError`."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError):
        return None


def write_json(path: Path, value: Any) -> None:
    """Whoever reads the file meanwhile sees it as it was or as it is now."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        descriptor = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with open(descriptor, "wb") as output:
            output.write(text.encode())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
