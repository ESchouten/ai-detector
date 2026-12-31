"""What individuals are called, and who said so."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from aidetector.contract.individuals import Given, NamesFile, Renumbered

# What `Given.by` says when it was a person.
PERSON = "person"


@dataclass(eq=False)
class Word:
    """What someone said an individual is called."""

    given: Given
    # The sightings kept under it, and whether it no longer holds.
    kept: list[str] = field(default_factory=list)
    withdrawn: bool = False

    @property
    def name(self) -> str:
        return self.given.name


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
        renumbered: Mapping[str, Renumbered] | None = None,
    ) -> "Names":
        own = {
            sighting: given
            for sighting, given in provided.items()
            if sighting not in file.names and sighting not in file.unnamed
        }
        called = {sighting: given.name for sighting, given in own.items()} | file.names
        for sighting, name in (renumbered or {}).items():
            if called.get(sighting) == name.was:
                called[sighting] = name.now
        yes = {sighting for sighting, given in own.items() if given.confirmed}
        return cls(
            called,
            frozenset(own),
            frozenset(called.keys() & (yes | set(file.confirmed))),
            frozenset(file.unnamed),
            frozenset(file.discarded).difference(called),
            said,
        )

    def person(self, sighting: str) -> str | None:
        """What a person called it."""
        return None if sighting in self.provided else self.called.get(sighting)
