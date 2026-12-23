"""Which version this is, as the release page names it."""

import re

from aidetector.version import PREVIEW, REF_NAME

VERSION = re.sub(r"^v(?=\d)", "", REF_NAME)

__all__ = ["PREVIEW", "VERSION"]
