"""The named individuals and saved sightings in one folder, shared by every
detector (see `records.py`)."""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from uuid import uuid4

import cv2
import numpy as np
from pydantic import BaseModel, ValidationError

from aidetector.adapters.individuals.crops import (
    Image,
    is_monochrome,
    kept_pictures,
    padded,
    shown,
    to_gray,
)
from aidetector.adapters.individuals.embedding import EmbeddingModel
from aidetector.adapters.individuals.galleries import NOTHING, Galleries, Known
from aidetector.adapters.individuals.readers import Readings, TextReader
from aidetector.adapters.individuals.records import (
    CameraSeen,
    ExitsFile,
    Finding,
    Floor,
    FloorMap,
    FloorsFile,
    Given,
    GraySeen,
    LastSeen,
    MapsFile,
    Names,
    NamesFile,
    PlacesFile,
    ProvidedFile,
    ReadsRecord,
    SeenFile,
    SightingRecord,
    SuspectSighting,
    Tally,
    ThresholdsFile,
)
from aidetector.adapters.individuals.scoring import NamedSighting, Vectors, usable
from aidetector.adapters.individuals.work import Worker
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.images import encode_jpeg, encode_webp
from aidetector.application.ports import IdentificationUnavailable
from aidetector.configuration import IndividualsConfig

logger = logging.getLogger(__name__)
# Pictures a model is given at once, so a long visit takes no more memory than
# a short one.
BATCH = 16
# Seconds to wait before putting a sighting's folder in place again: Windows
# refuses while another program, such as a virus scanner, reads a file just
# written in it.
REFUSED = (0.05, 0.2, 0.5)
# Seconds between two looks at names.json for who can go by an older one.
LOOKING = 1.0
# Seconds a sighting without a name is kept after its individual was last seen,
# so a person who is naming it, or a recording that is still being written,
# finds it. Also after a start, for what an earlier run saved.
GRACE = 1800.0
# Seconds between two times those are cleaned up.
TIDYING = 300.0
# What `Given.by` says when it was a person.
PERSON = "person"


class Register:
    """Without a model, sightings are saved and named all the same and nothing
    is recognised: a track goes by the name it was given itself. Which
    pictures of a named track are kept says the likeness model, which runs on
    the processor. Sightings are embedded and saved one at a time on a thread
    of the register's own, so detection never waits for the model; another
    reads the names on pictures, with `readers`. `recorded` gives the
    sightings that recordings show.
    """

    def __init__(
        self,
        directory: Path,
        model: EmbeddingModel | None,
        likeness: EmbeddingModel,
        config: IndividualsConfig,
        readers: Mapping[str, TextReader] | None = None,
        recorded: Callable[[], Collection[str]] = frozenset,
    ):
        self.directory = directory
        self.sightings = directory / "sightings"
        self.model = model
        self.likeness = likeness
        self.readers = readers or {}
        self.labels = frozenset(config.labels)
        self.rules = config.pictures
        self.worker = Worker("individuals", "Keeping a sighting")
        self.reading = Worker("individuals-read", "Reading a name")
        self._recorded = recorded
        self._precision = config.precision
        self._lock = Lock()
        self._names = Names()
        self._looked = -LOOKING
        self._failure: str | None = None
        # What people said and when that was changed, as read last, and the
        # names tracks had when their pictures were kept, oldest first.
        self._said: tuple[tuple[int, int] | None, NamesFile] = None, NamesFile()
        self._provided: dict[str, Given] | None = None
        self._galleries = Galleries(
            self._named, config.precision, self._thresholds(), self._keep_thresholds
        )
        # The named sightings as last compared with, in colour and in grey.
        self._compared: tuple[dict[tuple, NamedSighting | None], ...] = ({}, {})
        self._places: dict[str, dict[str, Tally]] = {}
        self._seen: SeenFile | None = None
        # Until when each sighting without a name is kept.
        self._held: dict[str, float] = {}
        self._tidy_from = monotonic() + GRACE
        logger.info(
            "Following individuals of %s; %s; model %s says which pictures differ",
            ", ".join(sorted(self.labels)),
            "without a model that recognises them"
            if model is None
            else f"model {model.key} recognises them on {', '.join(model.providers)}",
            likeness.key,
        )
        if self.readers:
            logger.info("Reading names too, with %s", ", ".join(self.readers))

    # Names

    def names(self, latest: bool = False) -> Names:
        """What the sightings are called, looked up again once a second, or at
        once for the `latest`: the same object until something changed."""
        with self._lock:
            now = monotonic()
            if latest or now - self._looked >= LOOKING:
                self._looked = now
                try:
                    self._look()
                    self._failure = None
                except IdentificationUnavailable as error:
                    if latest:
                        raise
                    if str(error) != self._failure:
                        logger.warning("Going by the names of before: %s", error)
                        self._failure = str(error)
            return self._names

    def _look(self) -> None:
        try:
            if self._provided is None:
                self._provided = self._read(ProvidedFile, "provided.json").names
                self._merge()
            try:
                status = (self.directory / "names.json").stat()
                said = (status.st_mtime_ns, status.st_size)
            except FileNotFoundError:
                said = None
            if said != self._said[0]:
                self._said = said, self._read(NamesFile, "names.json")
                before = self._names.discarded
                self._merge()
                if self._names.discarded - before:
                    self.worker.submit(self.tidy)
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot read named sightings: {error}"
            ) from error
        except ValidationError as error:
            raise IdentificationUnavailable("Named sightings are invalid") from error

    def _merge(self) -> None:
        names = Names.of(*self._said, self._provided or {})
        if names != self._names:
            self._names = names

    def _read[T: BaseModel](self, kind: type[T], name: str) -> T:
        """A file of the folder, or an empty one when there is none."""
        try:
            return kind.model_validate_json((self.directory / name).read_bytes())
        except FileNotFoundError:
            return kind()

    def _write(self, name: str, content: BaseModel) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        _replace(self.directory / name, content.model_dump_json().encode())

    def provide(self, sighting: str, given: Given) -> None:
        """Give a saved sighting the name its track had."""
        self._change_provided(lambda provided: provided.update({sighting: given}))

    def withdraw(self, sightings: Collection[str], discard: bool = False) -> None:
        """Take off the names these sightings were kept under, and with
        `discard` throw them away, unless a person has named them since."""

        def withdrawn(provided: dict[str, Given]) -> None:
            for sighting in sightings:
                provided.pop(sighting, None)

        self._change_provided(withdrawn)
        self.hold(sightings)
        if discard:
            called = self.names(latest=True).called
            for sighting in sightings:
                if sighting not in called:
                    self._remove(sighting)

    def _change_provided(self, change: Callable[[dict[str, Given]], None]) -> None:
        self.names(latest=True)
        with self._lock:
            provided = dict(self._provided or {})
            change(provided)
            if provided == self._provided:
                return
            try:
                self._write("provided.json", ProvidedFile(names=provided))
            except OSError as error:
                raise IdentificationUnavailable(
                    f"Cannot keep the names of tracks: {error}"
                ) from error
            self._provided = provided
            self._merge()

    # What tracks are compared with

    def known(self, latest: bool = False) -> Known:
        """What there is to compare tracks with. For the `latest` it holds
        every name that was given; otherwise it may lag behind."""
        if self.model is None:
            return NOTHING
        return self._galleries.known(self.names(latest), latest)

    def _named(self, names: Names, grey: bool) -> list[NamedSighting]:
        """The named sightings with embeddings that can be compared: those
        taken in colour, or all of them in grey."""
        before = self._compared[grey]
        now: dict[tuple, NamedSighting | None] = {}
        for sighting, name in names.called.items():
            asks = sighting not in names.confirmed
            key = sighting, name, asks, sighting in names.provided
            now[key] = before[key] if key in before else self._load(*key, grey)
        self._compared[grey].clear()
        self._compared[grey].update(now)
        return [sighting for sighting in now.values() if sighting is not None]

    def _load(
        self, sighting: str, name: str, asks: bool, provided: bool, grey: bool
    ) -> NamedSighting | None:
        folder = self.sightings / sighting
        try:
            record = self._record(folder)
            infrared = self._infrared(folder, record)
            if infrared and not grey:
                return None
            vectors = usable(
                self._embeddings(
                    folder, record, "vectors" if infrared or not grey else "gray"
                )
            )
        except FileNotFoundError:
            logger.warning("Named sighting %s no longer exists", sighting)
            return None
        except (IdentificationUnavailable, ValidationError) as error:
            logger.warning("Leaving out named sighting %s: %s", sighting, error)
            return None
        if not len(vectors):
            logger.warning(
                "Leaving out named sighting %s: its embeddings cannot be compared",
                sighting,
            )
            return None
        return NamedSighting(
            sighting, name, record.seen, vectors, asks, provided, infrared
        )

    @staticmethod
    def _record(folder: Path) -> SightingRecord:
        return SightingRecord.model_validate_json(
            (folder / "sighting.json").read_bytes()
        )

    @staticmethod
    def _infrared(folder: Path, record: SightingRecord) -> bool:
        if record.monochrome is not None:
            return record.monochrome
        return all(map(is_monochrome, kept_pictures(folder, record)))

    def _embeddings(self, folder: Path, record: SightingRecord, kind: str) -> Vectors:
        """A saved sighting's pictures as a model sees them, which is kept
        beside them: `vectors` and `gray` as the one that recognises does, and
        `likeness` as the one that says which differ."""
        model = self.likeness if kind == "likeness" else self.model
        assert model is not None
        stored = folder / f"{kind}-{model.key}.npy"
        try:
            return np.load(stored).astype(np.float32)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, EOFError):
            logger.warning("Making the unreadable %s again", stored)
        pictures = shown(folder, record)
        if kind == "gray":
            pictures = [to_gray(picture) for picture in pictures]
        vectors = self.alike(pictures) if kind == "likeness" else self.same(pictures)
        _keep_vectors(stored, vectors)
        return vectors

    def alike(self, pictures: Sequence[Image]) -> Vectors:
        """How the likeness model sees pictures that are grey outside their
        outline."""
        return _seen(self.likeness, [padded(picture) for picture in pictures])

    def same(self, pictures: Sequence[Image]) -> Vectors:
        """How such pictures are seen by the model that says whether two show
        one individual: the one that recognises, and without it the likeness
        model."""
        return (
            self.alike(pictures) if self.model is None else _seen(self.model, pictures)
        )

    def kept_of(self, name: str, infrared: bool) -> list[Vectors]:
        """The pictures kept under a name in colour or in infrared light, as
        the likeness model sees them, per sighting. Not those that contradict
        their name."""
        outliers = self.known().outliers
        kept = []
        for sighting, called in self.names().called.items():
            if called != name or sighting in outliers:
                continue
            folder = self.sightings / sighting
            try:
                record = self._record(folder)
                if self._infrared(folder, record) == infrared:
                    kept.append(usable(self._embeddings(folder, record, "likeness")))
            except (OSError, IdentificationUnavailable, ValidationError) as error:
                logger.warning("Leaving out named sighting %s: %s", sighting, error)
        return kept

    def _thresholds(self) -> tuple[float | None, float | None]:
        """Those an earlier run set with this model and precision."""
        try:
            kept = self._read(ThresholdsFile, "thresholds.json")
        except (OSError, ValidationError):
            return None, None
        key = None if self.model is None else self.model.key
        if (kept.model, kept.precision) != (key, self._precision):
            return None, None
        return kept.colour, kept.infrared

    def _keep_thresholds(self, colour: float | None, infrared: float | None) -> None:
        assert self.model is not None
        try:
            self._write(
                "thresholds.json",
                ThresholdsFile(
                    model=self.model.key,
                    precision=self._precision,
                    colour=colour,
                    infrared=infrared,
                ),
            )
        except OSError as error:
            logger.warning("Cannot keep the naming thresholds: %s", error)

    # Sightings

    def save(
        self,
        record: SightingRecord,
        images: Sequence[Image],
        vectors: Vectors | None,
        given: Given | None = None,
    ) -> None:
        """Publish a sighting's folder whole, so readers never see it half
        written; with the name its track had, if it had one. Without a model
        there are no embeddings to keep."""
        staging = self.sightings / ".pending"
        self.hold((record.id,))
        try:
            staging.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix="sighting-", dir=staging
            ) as pending:
                folder = Path(pending)
                for index, image in enumerate(images, start=1):
                    (folder / f"crop-{index}.jpg").write_bytes(encode_jpeg(image, 90))
                if self.model is not None and vectors is not None:
                    np.save(folder / f"vectors-{self.model.key}.npy", vectors)
                (folder / "sighting.json").write_text(
                    record.model_dump_json(), encoding="utf-8"
                )
                for wait in (*REFUSED, None):
                    try:
                        folder.rename(self.sightings / record.id)
                        break
                    except PermissionError:
                        if wait is None:
                            raise
                        sleep(wait)
        except (OSError, MediaError) as error:
            raise IdentificationUnavailable(f"Cannot save sighting: {error}") from error
        if record.monochrome:
            self._galleries.infrared_wanted = True
        if given is not None:
            self.provide(record.id, given)

    def keep_readings(self, sighting: str, readings: Mapping[str, Readings]) -> None:
        """Replace what the readers read for a sighting; a sighting removed
        meanwhile keeps nothing."""
        folder = self.sightings / sighting
        records, files = {}, {}
        for reader, read in readings.items():
            records[reader], pictures = read.record(reader)
            files |= {
                name: encode_jpeg(picture, 90) for name, picture in pictures.items()
            }
        files["reads.json"] = ReadsRecord(readers=records).model_dump_json().encode()
        try:
            # The record last, so it never names a picture that is not there.
            for name, content in files.items():
                _replace(folder / name, content)
        except FileNotFoundError:
            return
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot save what was read for a sighting: {error}"
            ) from error

    def hold(self, sightings: Iterable[str]) -> None:
        """Keep sightings without a name for `GRACE` seconds from now."""
        until = monotonic() + GRACE
        with self._lock:
            self._held |= dict.fromkeys(sightings, until)

    def tidy(self) -> None:
        """Remove the sightings that were thrown away, and those without a
        name that nobody holds and no recording shows."""
        try:
            names = self.names(latest=True)
            saved = {
                folder.name
                for folder in self.sightings.glob("*")
                if not folder.name.startswith(".")
            }
            removed = saved & names.discarded
            if (now := monotonic()) >= self._tidy_from:
                self._tidy_from = now + TIDYING
                # Read after the folders: a sighting is held before it is there.
                with self._lock:
                    self._held = {
                        sighting: until
                        for sighting, until in self._held.items()
                        if until > now
                    }
                    kept = names.called.keys() | self._held.keys()
                removed |= saved - kept - set(self._recorded())
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot clean up sightings: {error}"
            ) from error
        for sighting in removed:
            self._remove(sighting)
        # A person may have taken a provider's name off one of them.
        self.withdraw(removed)

    def _remove(self, sighting: str) -> None:
        """Take a sighting's folder away whole, so readers never see it half gone."""
        staging = self.sightings / ".pending"
        removed = staging / f"removed-{sighting}"
        try:
            staging.mkdir(parents=True, exist_ok=True)
            (self.sightings / sighting).rename(removed)
            shutil.rmtree(removed)
        except FileNotFoundError:
            return
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot remove a sighting: {error}"
            ) from error

    # Files for the web application

    def keep_seen(self, camera: str, snapshot: CameraSeen) -> None:
        """Say who is on a camera now, and with that where each named
        individual was last seen and which names to look at."""
        if self._seen is None:
            try:
                self._seen = self._read(SeenFile, "seen.json")
            except (OSError, ValidationError):
                self._seen = SeenFile()
        seen, known, names = self._seen, self.known(), self.names()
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
        try:
            self._write("seen.json", seen)
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep which individuals are seen: {error}"
            ) from error
        if monotonic() >= self._tidy_from:
            self.tidy()

    def keep_tallies(self, source: str, tallies: Mapping[str, tuple[int, int]]) -> None:
        """Say how many individuals each place on a camera let out and how
        many of them got the name, so a person sees whether the place is
        marked at the right spot."""
        self._places[source] = {
            place: Tally(left=left, named=named)
            for place, (left, named) in tallies.items()
        }
        try:
            self._write("places.json", PlacesFile(places=self._places))
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep how a place's naming goes: {error}"
            ) from error

    def findings(self) -> dict[str, dict[str, Finding]]:
        """Per camera source and place, what was kept of finding its exit."""
        try:
            return self._read(ExitsFile, "exits.json").exits
        except ValidationError:
            logger.warning(
                "What was kept of where places let their individuals out is "
                "not understood; finding it again"
            )
            return {}

    def keep_finding(self, source: str, place: str, finding: Finding) -> None:
        """Keep what is counted to find a place's exit on a camera, and the
        exit once found: for the next run, and for the web application to
        show. Only this place's is written, over the file as it is now: a
        person may have had another's taken out to have it found again."""
        try:
            exits = self.findings()
            exits.setdefault(source, {})[place] = finding
            self._write("exits.json", ExitsFile(exits=exits))
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep where a place lets its individuals out: {error}"
            ) from error

    def floors(self) -> dict[str, dict[str, Floor | None]]:
        """Per two cameras, how the floor both see lies in their pictures."""
        try:
            return self._read(FloorsFile, "floors.json").floors
        except ValidationError:
            logger.warning(
                "What was kept of the floors that cameras share is not "
                "understood; finding them again"
            )
            return {}

    def keep_floor(self, first: str, second: str, floor: Floor | None) -> None:
        """Keep what a detector found, over the file as it is now: others
        write theirs. A map on which they share one goes when they do not."""
        try:
            floors = self.floors()
            floors.setdefault(first, {})[second] = floor
            self._write("floors.json", FloorsFile(floors=floors))
            if floor is None:
                maps = {
                    name: drawn
                    for name, drawn in self._maps().items()
                    if not {first, second} <= drawn.cameras.keys()
                }
                self._write("maps.json", MapsFile(maps=maps))
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep the floors that cameras share: {error}"
            ) from error

    def maps(self) -> list[tuple[FloorMap, Image | None]]:
        """The maps of the floors that cameras share, with their pictures."""
        return [
            (drawn, cv2.imread(str(self._map_picture(name)), cv2.IMREAD_UNCHANGED))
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
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            _replace(self._map_picture(name), encode_webp(picture))
            self._write("maps.json", MapsFile(maps={**others, name: drawn}))
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep the map of a floor: {error}"
            ) from error

    def _maps(self) -> dict[str, FloorMap]:
        try:
            return self._read(MapsFile, "maps.json").maps
        except ValidationError:
            logger.warning(
                "What was kept of the maps is not understood; drawing them again"
            )
            return {}

    def _map_picture(self, name: str) -> Path:
        return self.directory / f"map-{name}.webp"

    def flush(self) -> None:
        """Wait for what is read, saved and compared."""
        self.reading.flush()
        self.worker.flush()
        self._galleries.flush()

    def close(self) -> None:
        self.reading.close()
        self.worker.close()
        self._galleries.close()


def _seen(model: EmbeddingModel, pictures: Sequence[Image]) -> Vectors:
    return np.concatenate(
        [
            model.embed(pictures[start : start + BATCH])
            for start in range(0, len(pictures), BATCH)
        ]
    )


def _keep_vectors(path: Path, vectors: Vectors) -> None:
    content = BytesIO()
    np.save(content, vectors)
    _replace(path, content.getvalue())


def _replace(path: Path, content: bytes) -> None:
    """Write a file whole: whoever reads it sees it as it was or as it is."""
    pending = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        pending.write_bytes(content)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
