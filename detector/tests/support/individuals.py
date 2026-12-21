"""What the bundled Cow preset sets for individuals, for tests to build on:
the detector has no numbers of its own."""

import json
from pathlib import Path

_COW = Path(__file__).resolve().parents[3] / "config" / "identity" / "cow.json"
# No bundled preset has a reader; these are what one that reads the four
# digits on an ear tag was tried with, but for the height: the tests' pictures
# are small.
READER_RULES = {
    "size": 1600,
    "pattern": r"(\d{4})\d?",
    "interval": 2,
    "height_min": 10,
    "reach": 2,
    "finder_confidence": 0.1,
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
    """The Cow preset's `individuals` without its reader, with `changes` over
    them."""
    cow = json.loads(_COW.read_text(encoding="utf-8"))["individuals"]
    del cow["providers"]["readers"]
    return _over(cow, changes)
