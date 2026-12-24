"""Who there are, by the pictures the detector keeps: individuals/<kind>/.

aidetector/contract/individuals.py describes these files, which the detector
writes. The server writes the names that people give, and has a place's exit
found again by taking it out of exits.json.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, TypeAdapter, ValidationError

from aidetector.configuration.common import Id
from aidetector.contract.individuals import (
    CameraSeen,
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
from aidetector.server.files import read_json, write_json
from aidetector.server.problems import Problem, gone

PICTURES_SHOWN = 12
DOUBTS_SHOWN = 24
NOW_IS = timedelta(minutes=2)
"""What the detector wrote longer ago does not say who is there now."""
PERSON = "person"
SIGHTING = re.compile(r"[a-f0-9]{32}")
PICTURE = re.compile(r"(crop-[1-9]\d*|read-[a-z][a-z0-9-]*-(picture|found))\.jpg")
KIND = TypeAdapter(Id)


# ---- as the app shows them --------------------------------------------------------------


class Sighting(BaseModel):
    """One time that someone was seen, with pictures crop-1.jpg and onwards."""

    id: str
    seen: datetime
    pictures: int


class Reading(BaseModel):
    """A name that was read on a picture, and where."""

    reader: str
    name: str
    box: tuple[int, int, int, int]


class SightingDetail(Sighting):
    name: str | None
    outlines: list[list[tuple[int, int]]]
    """Around the individual in each picture, in its pixels."""
    readings: list[Reading]


class Last(BaseModel):
    camera: str
    at: datetime


class Individual(BaseModel):
    name: str
    sightings: list[str]
    """Every sighting under this name, the latest first."""
    shown: list[Sighting]
    """The latest of those."""
    days: int
    """On how many days it was seen; from three on it is recognised well."""
    provided: bool
    """Another system or a reader gives this name, so changing it does not last."""
    last: Last | None
    """Where it was seen last."""


class Someone(BaseModel):
    """Someone with a name, and where it was seen last."""

    kind: str
    name: str
    last: Last | None


class OnCamera(BaseModel):
    camera: str
    names: list[str]
    unnamed: int


class Doubt(BaseModel):
    """A name that another system gave to who looks like someone else."""

    given: str
    suggested: str
    sighting: Sighting


class Overview(BaseModel):
    individuals: list[Individual]
    cameras: list[OnCamera]
    """Who is there now, on each camera that says so."""
    doubts: list[Doubt]
    only_suggested: Literal["always", "by_day", "at_night"] | None
    """When names are suggested and not given, for want of pictures."""


class Map(FloorMap):
    picture: str
    """The file of the floor from above."""
    drawn: float


# ---- names ------------------------------------------------------------------------------


def natural(text: str) -> list[tuple[int, int | str]]:
    """Orders names as people count: 9 before 10."""
    parts = re.split(r"(\d+)", text)
    return [(0, int(p)) if p.isdecimal() else (1, p.casefold()) for p in parts if p]


def spelled(wanted: str, existing: Iterable[str]) -> str:
    """The name as it is written already, whatever its capitals."""
    same = {name for name in existing if name.casefold() == wanted.casefold()}
    return wanted if wanted in same or not same else min(same)


@dataclass
class _Names:
    """What each sighting is called: by a person, or else as it came."""

    by_people: dict[str, str]
    confirmed: set[str]
    unnamed: set[str]
    discarded: set[str]
    provided: dict[str, Given]

    @classmethod
    def of(cls, names: NamesFile, provided: ProvidedFile) -> _Names:
        return cls(
            dict(names.names),
            set(names.confirmed),
            set(names.unnamed),
            set(names.discarded),
            dict(provided.names),
        )

    @property
    def given(self) -> dict[str, Given]:
        came = {id: g for id, g in self.provided.items() if id not in self.unnamed}
        return came | {
            id: Given(name=name, by=PERSON, confirmed=id in self.confirmed)
            for id, name in self.by_people.items()
        }

    def give(self, id: str, name: str, confirmed: bool) -> None:
        self.by_people[id] = name
        self.unnamed.discard(id)
        self.confirmed.discard(id)
        if confirmed:
            self.confirmed.add(id)

    def take_off(self, id: str) -> None:
        self.by_people.pop(id, None)
        self.confirmed.discard(id)
        if id in self.provided:
            self.unnamed.add(id)

    def file(self, there: Collection[str]) -> NamesFile:
        """What the detector reads. It lists a sighting that is thrown away
        until the detector removed it."""
        thrown = (self.discarded & set(there)) - self.given.keys()
        return NamesFile(
            names=self.by_people,
            confirmed=sorted(self.confirmed),
            unnamed=sorted(self.unnamed & self.provided.keys()),
            discarded=sorted(thrown),
        )


class NamedSighting(NamedTuple):
    file: SightingFile
    given: Given


class _Brief(NamedTuple):
    """What is kept of each sighting, which never changes."""

    seen: str
    pictures: int
    monochrome: bool | None


class KindFolder:
    """What is kept of one kind, if there is anything yet."""

    def __init__(self, directory: Path):
        self.kind = directory.name
        self.directory = directory
        self._one_at_a_time = threading.Lock()
        """For the names."""
        self._briefs: dict[str, _Brief] = {}

    def _read[T: BaseModel](self, model: type[T], *parts: str) -> T | None:
        """A file of the detector; none is as good as one that is damaged."""
        with contextlib.suppress(json.JSONDecodeError, ValidationError, OSError):
            if (value := read_json(self.directory.joinpath(*parts))) is not None:
                return model.model_validate(value)
        return None

    def changed(self) -> int:
        """When anything of what the app shows last did."""
        shown = ("names", "provided", "seen", "exits", "places", "maps")
        found = [0]
        for name in ("sightings", *(f"{file}.json" for file in shown)):
            with contextlib.suppress(FileNotFoundError):
                found.append((self.directory / name).stat().st_mtime_ns)
        return max(found)

    # ---- sightings -----------------------------------------------------------------------

    def _ids(self) -> set[str]:
        ids = set()
        with contextlib.suppress(FileNotFoundError):
            folders = (self.directory / "sightings").iterdir()
            ids = {folder.name for folder in folders if SIGHTING.fullmatch(folder.name)}
        for id in self._briefs.keys() - ids:
            del self._briefs[id]
        return ids

    def _file(self, id: str) -> SightingFile | None:
        return self._read(SightingFile, "sightings", id, "sighting.json")

    def _brief(self, id: str) -> _Brief | None:
        if id not in self._briefs and (file := self._file(id)):
            self._briefs[id] = _Brief(file.seen, file.crops, file.monochrome)
        return self._briefs.get(id)

    def _shown(self, id: str) -> Sighting | None:
        brief = self._brief(id)
        return brief and Sighting(
            id=id, seen=_moment(brief.seen), pictures=brief.pictures
        )

    def sighting(self, id: str) -> SightingDetail:
        file = self._file(id) if SIGHTING.fullmatch(id) else None
        if not file:
            raise gone("sighting_gone")
        given = self._names().given.get(id)
        reads = self._read(ReadsFile, "sightings", id, "reads.json") or ReadsFile()
        return SightingDetail(
            id=id,
            seen=_moment(file.seen),
            pictures=file.crops,
            name=given.name if given else None,
            outlines=file.outlines,
            readings=[
                Reading(reader=reader, name=read.name, box=read.box)
                for reader, read in reads.readers.items()
                if read.name and read.box
            ],
        )

    def picture(self, sighting: str, name: str) -> Path:
        if not SIGHTING.fullmatch(sighting) or not PICTURE.fullmatch(name):
            raise gone("sighting_gone")
        file = self.directory / "sightings" / sighting / name
        if not file.is_file():
            raise gone("sighting_gone")
        return file

    # ---- who there are -------------------------------------------------------------------

    def _names(self) -> _Names:
        return _Names.of(
            self._read(NamesFile, "names.json") or NamesFile(),
            self._read(ProvidedFile, "provided.json") or ProvidedFile(),
        )

    def names(self) -> list[str]:
        """The names there are, to choose from."""
        return sorted({g.name for g in self._names().given.values()}, key=natural)

    def overview(self, now: datetime | None = None) -> Overview:
        now = now or datetime.now().astimezone()
        ids, names, seen = self._ids(), self._names(), self.seen()
        under: defaultdict[str, list[tuple[_Brief, str]]] = defaultdict(list)
        for id, given in names.given.items():
            if id in ids and (brief := self._brief(id)):
                under[given.name].append((brief, id))
        for its in under.values():
            its.sort(key=lambda each: each[0].seen, reverse=True)
        individuals = [
            self._individual(name, under[name], names, seen)
            for name in sorted(under, key=natural)
        ]
        briefs = [brief for each in under.values() for brief, _ in each]
        return Overview(
            individuals=individuals,
            cameras=[
                OnCamera(camera=id, names=camera.names, unnamed=camera.unnamed)
                for id, camera in _now(seen, now).items()
            ],
            doubts=self._doubts(names, seen),
            only_suggested=_only_suggested(briefs, seen),
        )

    def _individual(
        self, name: str, its: list[tuple[_Brief, str]], names: _Names, seen: SeenFile
    ) -> Individual:
        came = [names.provided.get(id) for _, id in its if id not in names.by_people]
        return Individual(
            name=name,
            sightings=[id for _, id in its],
            shown=[s for _, id in its[:PICTURES_SHOWN] if (s := self._shown(id))],
            days=len({brief.seen[:10] for brief, _ in its}),
            provided=any(given and given.by != PERSON for given in came),
            last=_last(seen, name),
        )

    def everyone(self) -> list[Someone]:
        """Everyone with a name, also who has no pictures yet and is there now."""
        seen, names = self.seen(), set(self.names())
        for camera in _now(seen, datetime.now().astimezone()).values():
            names.update(camera.names)
        return [
            Someone(kind=self.kind, name=name, last=_last(seen, name))
            for name in sorted(names, key=natural)
        ]

    def _doubts(self, names: _Names, seen: SeenFile) -> list[Doubt]:
        """Those that no person looked at yet."""
        given, found = names.given, []
        for suspect in seen.suspects:
            if suspect.id not in given or suspect.id in names.by_people:
                continue
            if sighting := self._shown(suspect.id):
                found.append(
                    Doubt(
                        given=suspect.given,
                        suggested=suspect.suggested,
                        sighting=sighting,
                    )
                )
        return found[:DOUBTS_SHOWN]

    def name_of(self) -> Callable[[IndividualMetadata], str | None]:
        """What an individual in a recording is called now: as the recording
        has it while its sighting has no name, and nothing once that is gone."""
        ids, names = self._ids(), self._names()
        given = names.given

        def name(individual: IndividualMetadata) -> str | None:
            id = individual.sighting
            if id not in ids or id in names.discarded:
                return None
            return given[id].name if id in given else individual.name

        return name

    def unnamed(self) -> Callable[[IndividualMetadata], bool]:
        """Whether an individual in a recording has no name, and still has
        pictures to give it one by."""
        ids, names = self._ids(), self._names()
        kept = ids - names.given.keys() - names.discarded
        return lambda individual: individual.sighting in kept and not individual.name

    def counts(self) -> tuple[int, int]:
        """How many sightings have a name, and how many have none."""
        ids = self._ids()
        named = len(ids & self._names().given.keys())
        return named, len(ids) - named

    def named(self) -> list[NamedSighting]:
        """To train a model with, so without names that are in doubt."""
        names = self._names()
        doubted = {s.id for s in self.seen().suspects} - names.by_people.keys()
        return [
            NamedSighting(file, given)
            for id, given in names.given.items()
            if id not in doubted and (file := self._file(id))
        ]

    # ---- naming --------------------------------------------------------------------------

    def _change[T](self, change: Callable[[_Names, set[str]], T]) -> T:
        with self._one_at_a_time:
            names, ids = self._names(), self._ids()
            told = change(names, ids)
            file = names.file(ids).model_dump(mode="json")
            write_json(self.directory / "names.json", file)
            return told

    def name(self, sightings: Collection[str], name: str, confirmed: bool) -> str:
        """Gives sightings a name, and says how it is spelled. `confirmed` is a
        Yes to what the detector guessed."""
        name = name.strip()
        if not name:
            raise Problem("name_needed")

        def give(names: _Names, ids: set[str]) -> str:
            if not ids.issuperset(sightings):
                raise gone("sighting_gone")
            others = {g.name for id, g in names.given.items() if id not in sightings}
            chosen = spelled(name, others)
            for id in sightings:
                names.give(id, chosen, confirmed)
            return chosen

        return self._change(give)

    def unname(self, sightings: Collection[str]) -> None:
        def take_off(names: _Names, _: set[str]) -> None:
            for id in sightings:
                names.take_off(id)

        self._change(take_off)

    def discard(self, sightings: Collection[str]) -> None:
        """Throws away sightings that have no name."""

        def throw(names: _Names, _: set[str]) -> None:
            names.discarded.update(set(sightings) - names.given.keys())

        self._change(throw)

    def remove(self, name: str | None) -> None:
        """Forgets an individual with its pictures; None forgets them all."""

        def forget(names: _Names, _: set[str]) -> None:
            for id, given in names.given.items():
                if name in {None, given.name}:
                    names.take_off(id)
                    names.discarded.add(id)

        self._change(forget)

    # ---- cameras, places and floors ------------------------------------------------------

    def seen(self) -> SeenFile:
        return self._read(SeenFile, "seen.json") or SeenFile()

    def exits(self) -> ExitsFile:
        return self._read(ExitsFile, "exits.json") or ExitsFile()

    def tallies(self) -> dict[str, dict[str, Tally]]:
        return (self._read(PlacesFile, "places.json") or PlacesFile()).places

    def find_again(self, camera: str, place: str) -> None:
        """Has the detector, once it starts again, find a place's exit anew."""
        exits = self.exits()
        if exits.exits.get(camera, {}).pop(place, None):
            write_json(self.directory / "exits.json", exits.model_dump(mode="json"))

    def maps(self) -> list[Map]:
        """The floors that cameras share, as far as they are drawn."""
        file = self._read(MapsFile, "maps.json") or MapsFile()
        found = []
        for name, floor in file.maps.items():
            picture = f"map-{name}.webp"
            with contextlib.suppress(FileNotFoundError):
                drawn = (self.directory / picture).stat().st_mtime
                floor_map = Map(**floor.model_dump(), picture=picture, drawn=drawn)
                found.append(floor_map)
        return found

    def map_picture(self, name: str) -> Path:
        if name not in {floor.picture for floor in self.maps()}:
            raise gone("map_gone")
        return self.directory / name


def _moment(text: str) -> datetime:
    """A time as the detector writes it, by this computer's clock."""
    return datetime.fromisoformat(text).astimezone()


def _now(seen: SeenFile, now: datetime) -> dict[str, CameraSeen]:
    """The cameras of which it is known who is there now."""
    return {
        id: camera
        for id, camera in seen.cameras.items()
        if now - _moment(camera.updated) <= NOW_IS
    }


def _last(seen: SeenFile, name: str) -> Last | None:
    last = seen.last.get(name)
    return Last(camera=last.camera, at=_moment(last.seen)) if last else None


def _only_suggested(
    briefs: list[_Brief], seen: SeenFile
) -> Literal["always", "by_day", "at_night"] | None:
    by_day = seen.threshold is not None
    at_night = seen.gray is not None and seen.gray.threshold is not None
    if not by_day and not at_night:
        return "always" if briefs else None
    if not by_day:
        in_colour = any(not brief.monochrome for brief in briefs)
        return "by_day" if in_colour else None
    return "at_night" if seen.gray and not at_night else None


class Individuals:
    """The folders of every kind."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._folders: dict[str, KindFolder] = {}

    def of(self, kind: str) -> KindFolder:
        try:
            KIND.validate_python(kind)
        except ValidationError:
            raise gone("kind_gone") from None
        if kind not in self._folders:
            self._folders[kind] = KindFolder(self.directory / kind)
        return self._folders[kind]

    def all(self) -> list[KindFolder]:
        """Of each kind of which something is kept."""
        found = []
        with contextlib.suppress(FileNotFoundError):
            for entry in sorted(self.directory.iterdir()):
                with contextlib.suppress(Problem):
                    if entry.is_dir():
                        found.append(self.of(entry.name))
        return found

    def revision(self) -> str:
        """Another text once anything of what the app shows changed."""
        return str(max((folder.changed() for folder in self.all()), default=0))

    def unnamed(self) -> Callable[[IndividualMetadata], bool]:
        by_kind = {folder.kind: folder.unnamed() for folder in self.all()}
        return lambda one: one.kind in by_kind and by_kind[one.kind](one)

    def name_of(self) -> Callable[[IndividualMetadata], str | None]:
        """What an individual in a recording is called now."""
        by_kind = {folder.kind: folder.name_of() for folder in self.all()}

        def name(individual: IndividualMetadata) -> str | None:
            named = by_kind.get(individual.kind)
            return named(individual) if named else None

        return name
