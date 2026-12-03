"""What the bundled Cow preset sets for individuals, for tests to build on:
the detector has no numbers of its own."""

import json
from pathlib import Path

_COW = Path(__file__).resolve().parents[3] / "config" / "identity" / "cow.json"
# No bundled preset reads tags; these are the numbers its reader was tried with.
TAG_RULES = {
    "interval": 2,
    "height_min": 40,
    "tag_confidence": 0.25,
    "line_confidence": 0.1,
    "tag_margin": 0.15,
    "line_margin": 0.08,
    "confidence": 0.9,
    "reads_min": 2,
    "kept_max": 16,
}


def _over(settings: dict, changes: dict) -> dict:
    for name, value in changes.items():
        both = isinstance(value, dict) and isinstance(settings.get(name), dict)
        settings[name] = _over(settings[name], value) if both else value
    return settings


def cow(**changes) -> dict:
    """The Cow preset's `individuals`, with `changes` over them."""
    cow = json.loads(_COW.read_text(encoding="utf-8"))["individuals"]
    return _over(cow, changes)
