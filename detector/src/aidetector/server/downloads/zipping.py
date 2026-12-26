"""A ZIP that is sent while it is made, whatever its size."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

type Entry = tuple[str, Path | str | Iterator[str]]
"""A file in the ZIP by its name: a file on disk, a text, or a text in pieces."""

CHUNK = 256 * 1024


class _Made(io.RawIOBase):
    """Holds what is made of the ZIP until it is sent."""

    def __init__(self) -> None:
        self._parts: list[bytes] = []

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        self._parts.append(bytes(data))
        return len(data)

    def taken(self) -> bytes:
        parts, self._parts = self._parts, []
        return b"".join(parts)


def zipped(entries: Iterable[Entry]) -> Iterator[bytes]:
    """Pictures and clips are small as they are, so nothing is compressed and
    the processor stays free for the detector. A file that is removed
    meanwhile is left out."""
    made = _Made()
    with zipfile.ZipFile(made, "w", zipfile.ZIP_STORED) as archive:
        for name, content in entries:
            if isinstance(content, str):
                archive.writestr(name, content)
                continue
            if not isinstance(content, Path):
                with archive.open(name, "w", force_zip64=True) as target:
                    for piece in content:
                        target.write(piece.encode())
                        yield made.taken()
                continue
            try:
                source = content.open("rb")
            except FileNotFoundError:
                continue
            with source, archive.open(name, "w", force_zip64=True) as target:
                while chunk := source.read(CHUNK):
                    target.write(chunk)
                    yield made.taken()
            yield made.taken()
    yield made.taken()


def as_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"
