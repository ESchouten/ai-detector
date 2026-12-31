"""What the detector keeps in the folder of a kind of individuals for itself,
beside the files it shares with the web application (`contract/individuals.py`).

```text
individuals/<kind>/
├── floors.json                per two cameras, how the floor both see lies in their pictures
├── thresholds.json            the naming thresholds it last set for a large gallery
├── <system>.jsonl             what an outside system said of its places and when, for diagnostics
└── sightings/<sighting ID>/
    ├── vectors-<model>.npy    the embeddings of its pictures, per model file
    ├── gray-<model>.npy       their embeddings in grey, to compare with infrared pictures
    └── likeness-<model>.npy   as the model sees them that says which pictures differ
```
"""

from typing import Annotated, Literal

from pydantic import Field

from aidetector.configuration.common import Id
from aidetector.contract.shape import Shape

# Where a place in one camera's picture is in another's, and the way back: two
# homographies, row after row, of places from the picture's middle, as fractions
# of it.
Floor = Annotated[list[float], Field(min_length=18, max_length=18)]


class FloorsFile(Shape):
    """Per two cameras, how the floor both see lies in their
    pictures; None when it no longer does."""

    version: Literal[1] = 1
    floors: dict[Id, dict[Id, Floor | None]] = {}


class Basis(Shape):
    """What a naming threshold was calculated from."""

    version: str | None = None
    """The version of the application."""
    said: tuple[int, int] | None = None
    """Which names.json: when it was changed, and its size."""
    count: int = 0
    """How many named sightings."""


class ThresholdsFile(Shape):
    """The naming thresholds last calculated for a large gallery, with the
    model and precision they hold for. A run starts with them, and calculates
    one again only once what it was calculated from has changed."""

    version: Literal[1] = 1
    model: str | None = None
    precision: float | None = None
    colour: float | None = None
    infrared: float | None = None
    colour_from: Basis = Basis()
    infrared_from: Basis = Basis()
