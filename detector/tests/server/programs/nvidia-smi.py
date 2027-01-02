#!python
"""nvidia-smi in place of the real one: it tells of the card in card.txt beside it."""

import sys
from pathlib import Path

print((Path(sys.argv[0]).parent / "card.txt").read_text())
