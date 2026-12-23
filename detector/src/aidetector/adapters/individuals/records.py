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

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import Field

from aidetector.configuration.common import Id
from aidetector.contract.individuals import Given, NamesFile
from aidetector.contract.shape import Shape

# Where a place in one camera's picture is in another's, and the way back: two
# homographies, row after row, of places from the picture's middle, as fractions
# of it.
Floor = Annotated[list[float], Field(min_length=18, max_length=18)]


class FloorsFile(Shape):
    """Per two cameras of one detector, how the floor both see lies in their
    pictures; None when it no longer does."""

    version: Literal[1] = 1
    floors: dict[Id, dict[Id, Floor | None]] = {}


class ThresholdsFile(Shape):
    """The naming thresholds last calculated for a large gallery, with the
    model and precision they hold for. A run starts with them."""

    version: Literal[1] = 1
    model: str
    precision: float
    colour: float | None = None
    infrared: float | None = None


@dataclass(frozen=True)
class Names:
    """What the sightings are called: what a person said in `NamesFile`, and
    else what a provider did."""

    called: Mapping[str, str] = field(default_factory=dict)
    # Those among them that a provider named, or that a Yes did.
    provided: frozenset[str] = frozenset()
    confirmed: frozenset[str] = frozenset()
    # Those a person took a provider's name off, and those thrown away.
    unnamed: frozenset[str] = frozenset()
    discarded: frozenset[str] = frozenset()
    # Which names.json it was: when it was changed, and its size.
    said: tuple[int, int] | None = None

    @classmethod
    def of(
        cls,
        said: tuple[int, int] | None,
        file: NamesFile,
        provided: Mapping[str, Given],
    ) -> "Names":
        own = {
            sighting: given
            for sighting, given in provided.items()
            if sighting not in file.names and sighting not in file.unnamed
        }
        called = {sighting: given.name for sighting, given in own.items()} | file.names
        yes = {sighting for sighting, given in own.items() if given.confirmed}
        return cls(
            called,
            frozenset(own),
            frozenset(called.keys() & (yes | set(file.confirmed))),
            frozenset(file.unnamed),
            frozenset(file.discarded) - called.keys(),
            said,
        )

    def person(self, sighting: str) -> str | None:
        """What a person called it."""
        return None if sighting in self.provided else self.called.get(sighting)
