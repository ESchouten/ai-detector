"""Files that another program may be reading at the same moment."""

from pathlib import Path
from uuid import uuid4


def replace_file(path: Path, content: bytes) -> None:
    """Write a file whole: whoever reads it sees it as it was or as it is."""
    pending = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        pending.write_bytes(content)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
