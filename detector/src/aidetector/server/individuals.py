"""What is kept of the individuals: individuals/<kind>/, which the detector
writes (see aidetector/contract/individuals.py).

The server writes only names.json, whole and one change at a time, and takes
a place out of exits.json to have its exit found again.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from pydantic import BaseModel, ValidationError

from aidetector.contract.individuals import (
    ExitsFile,
    FloorMap,
    Given,
    MapsFile,
    NamesFile,
    PlacesFile,
    ProvidedFile,
    ReadsFile,
    SeenFile,
    SightingFile,
    Tally,
)
from aidetector.contract.recordings import IndividualMetadata
from aidetector.server.jsonfiles import read_json, write_json
from aidetector.server.problems import Problem

PICTURES_SHOWN = 12
SUSPECTS_SHOWN = 24
SIGHTING = re.compile(r"^[a-f0-9]{32}$")
MAP_PICTURE = re.compile(r"^map-[a-f0-9]{64}\.webp$")
PICTURE = re.compile(r"^(crop-[1-9]\d*|read-[a-z][a-z0-9-]*-(picture|found))\.jpg$")


def natural(text: str) -> list[object]:
    """Sorts 9 before 10, as people count."""
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", text)
    ]


def spelled(wanted: str, existing: list[str]) -> str:
    """A name in the spelling it already has where it differs only by case."""
    if wanted in existing:
        return wanted
    same = sorted(name for name in existing if name.casefold() == wanted.casefold())
    return same[0] if same else wanted


class Sighting(BaseModel):
    """A sighting as the app shows it."""

    kind: str
    id: str
    seen: str
    crops: int
    outlines: list[list[tuple[int, int]]]


class Read(BaseModel):
    reader: str
    name: str
    box: tuple[int, int, int, int]


class SightingDetail(Sighting):
    name: str | None
    reads: list[Read]


class NamedIndividual(BaseModel):
    """An individual by its name, with its latest sightings first."""

    name: str
    ids: list[str]
    shown: list[Sighting]
    days: int
    provided: bool
    """Whether an outside system or a reader gave the name."""


class Overview(BaseModel):
    named: list[NamedIndividual]
    colour: bool
    """Whether any of the pictures is in colour."""


class Suspect(BaseModel):
    given: str
    suggested: str
    sighting: Sighting


class Map(FloorMap):
    kind: str
    picture: str
    drawn: float


@dataclass
class NamedSighting:
    """A named sighting as the detector saved it, to train a model with."""

    kind: str
    file: SightingFile
    given: Given


@dataclass
class _Names:
    own: dict[str, str]
    provided: dict[str, Given]
    confirmed: set[str]
    unnamed: set[str]
    discarded: set[str]

    @property
    def given(self) -> dict[str, Given]:
        """What each is called now: by a person, else as it came unless a
        person took that off."""
        given = {
            id: name for id, name in self.provided.items() if id not in self.unnamed
        }
        for id, name in self.own.items():
            given[id] = Given(name=name, by="person", confirmed=id in self.confirmed)
        return given


class Folder:
    """One kind's folder, which need not be there yet."""

    def __init__(self, directory: Path, kind: str):
        self.kind = kind
        self.directory = directory / kind
        self._lock = threading.Lock()
        self._summaries: dict[str, tuple[str, bool | None]] = {}

    def _written[T: BaseModel](self, model: type[T], *names: str) -> T | None:
        """A file the detector writes; one it would not understand itself says nothing."""
        try:
            value = read_json(self.directory.joinpath(*names))
            return None if value is None else model.model_validate(value)
        except (json.JSONDecodeError, ValidationError, OSError):
            return None

    def tallies(self) -> dict[str, dict[str, Tally]]:
        file = self._written(PlacesFile, "places.json")
        return file.places if file else {}

    def exits(self) -> ExitsFile:
        return self._written(ExitsFile, "exits.json") or ExitsFile()

    def forget_exit(self, camera: str, place: str) -> None:
        """The detector, started again, finds the place's exit anew."""
        exits = self.exits()
        if exits.exits.get(camera, {}).pop(place, None) is not None:
            write_json(self.directory / "exits.json", exits.model_dump(mode="json"))

    def maps(self) -> list[Map]:
        """The floors that cameras share; one whose picture is gone the detector draws again."""
        file = self._written(MapsFile, "maps.json")
        found = []
        for name, floor in (file.maps if file else {}).items():
            picture = f"map-{name}.webp"
            try:
                drawn = (self.directory / picture).stat().st_mtime
            except FileNotFoundError:
                continue
            found.append(
                Map(**floor.model_dump(), kind=self.kind, picture=picture, drawn=drawn)
            )
        return found

    def map_picture(self, picture: str) -> Path | None:
        return self.directory / picture if MAP_PICTURE.match(picture) else None

    def seen(self) -> SeenFile:
        return self._written(SeenFile, "seen.json") or SeenFile()

    def _ids(self) -> set[str]:
        try:
            ids = {entry.name for entry in (self.directory / "sightings").iterdir()}
        except FileNotFoundError:
            ids = set()
        ids = {id for id in ids if SIGHTING.match(id)}
        for id in set(self._summaries) - ids:
            del self._summaries[id]
        return ids

    def _sighting(self, id: str) -> SightingFile | None:
        return self._written(SightingFile, "sightings", id, "sighting.json")

    def _summary(self, id: str) -> tuple[str, bool | None] | None:
        """When it was seen and whether in colour: a sighting never changes."""
        if id not in self._summaries:
            file = self._sighting(id)
            if file is None:
                return None
            self._summaries[id] = (file.seen, file.monochrome)
        return self._summaries[id]

    def _shown(self, id: str) -> Sighting | None:
        file = self._sighting(id)
        if file is None:
            return None
        return Sighting(
            kind=self.kind,
            id=id,
            seen=file.seen,
            crops=file.crops,
            outlines=file.outlines,
        )

    def _names(self) -> _Names:
        names = self._written(NamesFile, "names.json") or NamesFile()
        provided = self._written(ProvidedFile, "provided.json") or ProvidedFile()
        return _Names(
            own=dict(names.names),
            provided=dict(provided.names),
            confirmed=set(names.confirmed),
            unnamed=set(names.unnamed),
            discarded=set(names.discarded),
        )

    def name_of(self) -> Callable[[str], str | None | bool]:
        """A sighting's name: None for one without, False once it is gone."""
        ids, names = self._ids(), self._names()
        given = names.given

        def of(id: str) -> str | None | bool:
            if id not in ids or id in names.discarded:
                return False
            found = given.get(id)
            return found.name if found else None

        return of

    def names(self) -> list[str]:
        return sorted(
            {given.name for given in self._names().given.values()}, key=natural
        )

    def counts(self) -> tuple[int, int]:
        """How many sightings have a name, and how many not."""
        ids, given = self._ids(), self._names().given
        named = len(ids & set(given))
        return named, len(ids) - named

    def overview(self) -> Overview:
        ids, names = self._ids(), self._names()
        seen = []
        for id, given in names.given.items():
            summary = self._summary(id) if id in ids else None
            if summary:
                seen.append((given.name, summary[0], id, summary[1]))
        seen.sort(key=lambda item: natural(item[0]))
        named = []
        for name, group in groupby(seen, key=lambda item: item[0]):
            own = sorted(group, key=lambda item: item[1], reverse=True)
            shown = [self._shown(id) for _, _, id, _ in own[:PICTURES_SHOWN]]
            named.append(
                NamedIndividual(
                    name=name,
                    ids=[id for _, _, id, _ in own],
                    shown=[sighting for sighting in shown if sighting],
                    days=len({when[:10] for _, when, _, _ in own}),
                    provided=any(
                        (given := names.provided.get(id)) is not None
                        and given.name == name
                        and given.by != "person"
                        for _, _, id, _ in own
                    ),
                )
            )
        return Overview(
            named=named, colour=any(monochrome is False for *_, monochrome in seen)
        )

    def suspects(self) -> list[Suspect]:
        """The doubted names nobody looked at yet."""
        names = self._names()
        given = names.given
        found = []
        for suspect in self.seen().suspects:
            if suspect.id not in given or suspect.id in names.own:
                continue
            sighting = self._shown(suspect.id)
            if sighting:
                found.append(
                    Suspect(
                        given=suspect.given,
                        suggested=suspect.suggested,
                        sighting=sighting,
                    )
                )
            if len(found) == SUSPECTS_SHOWN:
                break
        return found

    def named(self) -> list[NamedSighting]:
        """Every named sighting, without doubted names a person did not look at."""
        names = self._names()
        doubted = {s.id for s in self.seen().suspects if s.id not in names.own}
        found = []
        for id, given in names.given.items():
            file = None if id in doubted else self._sighting(id)
            if file:
                found.append(NamedSighting(self.kind, file, given))
        return found

    def sighting(self, id: str) -> SightingDetail | None:
        shown = self._shown(id) if SIGHTING.match(id) else None
        if shown is None:
            return None
        reads = self._written(ReadsFile, "sightings", id, "reads.json") or ReadsFile()
        given = self._names().given.get(id)
        return SightingDetail(
            **shown.model_dump(),
            name=given.name if given else None,
            reads=[
                Read(reader=reader, name=read.name, box=read.box)
                for reader, read in reads.readers.items()
                if read.name and read.box
            ],
        )

    def _change[T](self, update: Callable[[_Names, set[str]], T]) -> T:
        with self._lock:
            names, ids = self._names(), self._ids()
            result = update(names, ids)
            # Only a sighting that came with a name can have that taken off, and
            # only one without a name is thrown away, listed until the detector removed it.
            off = [
                id
                for id in names.unnamed
                if id in names.provided and id not in names.own
            ]

            def has_name(id: str) -> bool:
                return id in names.own or (id in names.provided and id not in off)

            write_json(
                self.directory / "names.json",
                NamesFile(
                    names=names.own,
                    confirmed=sorted(names.confirmed),
                    unnamed=sorted(off),
                    discarded=sorted(
                        id for id in names.discarded if id in ids and not has_name(id)
                    ),
                ).model_dump(mode="json"),
            )
            return result

    def name(self, sightings: list[str], name: str, confirmed: bool = False) -> str:
        """Gives sightings one name; `confirmed` when it was a Yes to the detector's guess."""
        name = name.strip()
        if not name:
            raise Problem("name_missing")

        def change(names: _Names, ids: set[str]) -> str:
            if not set(sightings) <= ids:
                raise Problem("sighting_gone", status=404)
            others = [
                given.name for id, given in names.given.items() if id not in sightings
            ]
            chosen = spelled(name, others)
            for id in sightings:
                names.own[id] = chosen
                (names.confirmed.add if confirmed else names.confirmed.discard)(id)
            return chosen

        return self._change(change)

    def unname(self, sightings: list[str]) -> None:
        def change(names: _Names, _: set[str]) -> None:
            for id in sightings:
                names.own.pop(id, None)
                names.confirmed.discard(id)
                names.unnamed.add(id)

        self._change(change)

    def discard(self, sightings: list[str]) -> None:
        """Throws away sightings without a name."""

        def change(names: _Names, _: set[str]) -> None:
            names.discarded.update(id for id in sightings if id not in names.given)

        self._change(change)

    def remove(self, name: str | None) -> None:
        """Deletes an individual, or all with None, and the pictures under the name."""

        def change(names: _Names, _: set[str]) -> None:
            for id, given in names.given.items():
                if name is not None and given.name != name:
                    continue
                names.own.pop(id, None)
                names.confirmed.discard(id)
                names.unnamed.add(id)
                names.discarded.add(id)

        self._change(change)

    def picture(self, sighting: str, picture: str) -> Path | None:
        if SIGHTING.match(sighting) and PICTURE.match(picture):
            return self.directory / "sightings" / sighting / picture
        return None


class Individuals:
    def __init__(self, directory: Path):
        self.directory = directory
        self._folders: dict[str, Folder] = {}

    def of(self, kind: str) -> Folder:
        if not re.match(r"^[a-z][a-z0-9-]*$", kind):
            raise Problem("kind_gone", status=404)
        return self._folders.setdefault(kind, Folder(self.directory, kind))

    def all(self) -> list[Folder]:
        try:
            kinds = sorted(
                entry.name for entry in self.directory.iterdir() if entry.is_dir()
            )
        except FileNotFoundError:
            return []
        return [self.of(kind) for kind in kinds if re.match(r"^[a-z][a-z0-9-]*$", kind)]

    def name_of(self) -> Callable[[IndividualMetadata], str | None]:
        """The name of an individual of a recording now, to filter recordings
        by; what the recording says when the sighting is gone or unnamed."""
        lookups = {folder.kind: folder.name_of() for folder in self.all()}

        def of(individual: IndividualMetadata) -> str | None:
            lookup = lookups.get(individual.kind)
            found = lookup(individual.sighting) if lookup else False
            if found is False:
                return None
            return found if isinstance(found, str) else individual.name

        return of
