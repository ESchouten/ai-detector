"""What is written down of how the following goes, in the folder of a kind of
individual: for the web application to show, and for the next run to go on
with."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2

from aidetector.adapters.individuals.crops import Image
from aidetector.adapters.individuals.folder import Folder
from aidetector.adapters.individuals.records import Floor, FloorsFile
from aidetector.adapters.media.images import encode_webp
from aidetector.contract.individuals import (
    CameraSeen,
    ExitsFile,
    Finding,
    FloorMap,
    GraySeen,
    LastSeen,
    MapsFile,
    PlacesFile,
    SeenFile,
    SuspectSighting,
    Tally,
)
from aidetector.individuals.names import Names
from aidetector.individuals.scoring import Known


class Notes:
    def __init__(self, folder: Folder):
        self._folder = folder
        self._tallies = PlacesFile()

    # Who is where

    def keep_seen(
        self, camera: str, snapshot: CameraSeen, known: Known, names: Names
    ) -> None:
        """Say who is on a camera now, and with that where each named
        individual was last seen and which names to look at."""
        seen = self._folder.noted(SeenFile, "seen.json")
        seen.threshold = known.colour.threshold
        seen.gray = (
            None
            if known.infrared is None
            else GraySeen(threshold=known.infrared.threshold)
        )
        seen.cameras[camera] = snapshot
        seen.suspects = [
            SuspectSighting(
                id=sighting, given=names.called[sighting], suggested=suggested
            )
            for doubted in (known.outliers, known.suspects)
            for sighting, suggested in doubted.items()
            if sighting in names.provided
        ]
        for name in snapshot.names:
            seen.last[name] = LastSeen(camera=camera, seen=snapshot.updated)
        here = {name for each in seen.cameras.values() for name in each.names}
        named = here | set(names.called.values())
        seen.last = {name: last for name, last in seen.last.items() if name in named}
        self._folder.write("seen.json", seen)

    # Places

    def keep_tallies(self, camera: str, tallies: Mapping[str, tuple[int, int]]) -> None:
        """Say how many individuals each place on a camera let out and how
        many of them got the name, so a person sees whether the place is
        marked at the right spot."""
        self._tallies.places[camera] = {
            place: Tally(left=left, named=named)
            for place, (left, named) in tallies.items()
        }
        self._folder.write("places.json", self._tallies)

    def findings(self) -> dict[str, dict[str, Finding]]:
        """Per camera and place, what was kept of finding its exit."""
        return self._folder.noted(ExitsFile, "exits.json").exits

    def keep_finding(self, camera: str, place: str, finding: Finding) -> None:
        """Keep what is counted to find a place's exit on a camera, and the
        exit once found. Only this place's is written, over the file as it is
        now: a person may have had another's taken out to have it found again."""
        exits = self.findings()
        exits.setdefault(camera, {})[place] = finding
        self._folder.write("exits.json", ExitsFile(exits=exits))

    # Floors

    def floors(self) -> dict[str, dict[str, Floor | None]]:
        """Per two cameras, how the floor both see lies in their pictures."""
        return self._folder.noted(FloorsFile, "floors.json").floors

    def keep_floor(
        self, first: str, second: str, floor: Sequence[float] | None
    ) -> None:
        """A map on which two cameras share a floor goes when they do not."""
        floors = self.floors()
        floors.setdefault(first, {})[second] = None if floor is None else [*floor]
        self._folder.write("floors.json", FloorsFile(floors=floors))
        if floor is None:
            maps = {
                name: drawn
                for name, drawn in self._maps().items()
                if not {first, second} <= drawn.cameras.keys()
            }
            self._folder.write("maps.json", MapsFile(maps=maps))

    def maps(self) -> list[tuple[FloorMap, Image | None]]:
        """The maps of the floors that cameras share, with their pictures."""
        return [
            (
                drawn,
                cv2.imread(
                    str(self._folder.path / _picture(name)), cv2.IMREAD_UNCHANGED
                ),
            )
            for name, drawn in self._maps().items()
        ]

    def keep_map(self, drawn: FloorMap, picture: Image) -> None:
        """Keep a map for the web application to show, instead of any other
        with one of its cameras."""
        name = min(drawn.cameras)
        others = {
            other: one
            for other, one in self._maps().items()
            if one.cameras.keys().isdisjoint(drawn.cameras)
        }
        self._folder.write(_picture(name), encode_webp(picture))
        self._folder.write("maps.json", MapsFile(maps={**others, name: drawn}))

    def _maps(self) -> dict[str, FloorMap]:
        return self._folder.noted(MapsFile, "maps.json").maps


def _picture(name: str) -> str:
    return f"map-{name}.webp"
