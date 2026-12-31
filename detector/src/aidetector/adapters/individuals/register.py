"""What is remembered of one kind of individual, in a folder that is shared with
the web application (see `contract/individuals.py`): its sightings, what each is
called, and what tracks are compared with."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path
from threading import Lock
from time import monotonic

from pydantic import ValidationError

from aidetector.adapters.embedding import EmbeddingModel
from aidetector.adapters.individuals.folder import Folder
from aidetector.adapters.individuals.galleries import Galleries
from aidetector.adapters.individuals.notes import Notes
from aidetector.adapters.individuals.sightings import Sightings
from aidetector.adapters.individuals.work import Worker
from aidetector.application.ports import IdentificationUnavailable
from aidetector.contract.individuals import (
    Given,
    NamesFile,
    NumbersFile,
    ProvidedFile,
    SightingFile,
)
from aidetector.domain.models import Pixels
from aidetector.individuals.names import Names
from aidetector.individuals.scoring import NOTHING, Known, Vectors

logger = logging.getLogger(__name__)
# Seconds between two looks at names.json for who can go by an older one.
LOOKING = 1.0
# Seconds a sighting without a name is kept after its individual was last seen,
# so a person who is naming it, or a recording that is still being written,
# finds it. Also after a start, for what an earlier run saved.
GRACE = 1800.0
# Seconds between two times those are cleaned up.
TIDYING = 300.0


class Register:
    """Without a model, sightings are saved and named all the same and nothing
    is recognised: a track goes by the name it was given itself. `recorded`
    gives the sightings that recordings show. What takes time is done one after
    the other by the `worker`, so detection never waits for it.
    """

    def __init__(
        self,
        directory: Path,
        model: EmbeddingModel | None,
        likeness: EmbeddingModel,
        precision: float,
        version: str,
        recorded: Callable[[], Collection[str]] = frozenset,
    ):
        self.folder = Folder(directory)
        self.sightings = Sightings(directory / "sightings", model, likeness)
        self.notes = Notes(self.folder)
        self.worker = Worker("individuals", "Keeping a sighting")
        self._recorded = recorded
        self._galleries = (
            None
            if model is None
            else Galleries(
                self.sightings.named, self.folder, model.key, precision, version
            )
        )
        self._lock = Lock()
        self._names = Names()
        self._looked = -LOOKING
        self._failure: str | None = None
        # What people said and when that was changed, as read last, and the
        # names tracks had when their pictures were kept, oldest first.
        self._said: tuple[tuple[int, int] | None, NamesFile] = None, NamesFile()
        self._provided: dict[str, Given] | None = None
        # Which sightings are of one that got another number, as read last.
        self._numbers: tuple[tuple[int, int] | None, NumbersFile] = None, NumbersFile()
        # Until when each sighting without a name is kept.
        self._held: dict[str, float] = {}
        self._tidy_from = monotonic() + GRACE

    # What sightings are called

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
                self._provided = self.folder.read(ProvidedFile, "provided.json").names
                self._merge()
            numbers = self._changed("numbers.json")
            if numbers != self._numbers[0]:
                self._numbers = numbers, self.folder.noted(NumbersFile, "numbers.json")
                self._merge()
            said = self._changed("names.json")
            if said != self._said[0]:
                self._said = said, self.folder.read(NamesFile, "names.json")
                before = self._names.discarded
                self._merge()
                if self._names.discarded - before:
                    self.worker.submit(self._tidy)
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot read named sightings: {error}"
            ) from error
        except ValidationError as error:
            raise IdentificationUnavailable("Named sightings are invalid") from error

    def _changed(self, name: str) -> tuple[int, int] | None:
        """When a file was changed, and its size; None while there is none."""
        try:
            status = (self.folder.path / name).stat()
        except FileNotFoundError:
            return None
        return status.st_mtime_ns, status.st_size

    def _merge(self) -> None:
        names = Names.of(*self._said, self._provided or {}, self._numbers[1].renumbered)
        if names != self._names:
            self._names = names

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
                    self.sightings.remove(sighting)

    def _change_provided(self, change: Callable[[dict[str, Given]], None]) -> None:
        self.names(latest=True)
        with self._lock:
            provided = dict(self._provided or {})
            change(provided)
            if provided == self._provided:
                return
            self.folder.write("provided.json", ProvidedFile(names=provided))
            self._provided = provided
            self._merge()

    # What tracks are compared with

    def known(self, latest: bool = False) -> Known:
        """What there is to compare tracks with. For the `latest` it holds
        every name that was given; otherwise it may lag behind."""
        names = self.names(latest)
        return (
            NOTHING if self._galleries is None else self._galleries.known(names, latest)
        )

    def likenesses(self, name: str, infrared: bool) -> list[Vectors]:
        """The pictures kept under a name in colour or in infrared light, as
        the likeness model sees them, per sighting. Not those that contradict
        their name."""
        outliers = self.known().outliers
        return self.sightings.likenesses(
            [
                sighting
                for sighting, called in self.names().called.items()
                if called == name and sighting not in outliers
            ],
            infrared,
        )

    # Which sightings there are

    def save(
        self,
        record: SightingFile,
        pictures: Sequence[Pixels],
        vectors: Vectors | None,
        given: Given | None = None,
    ) -> None:
        """Save a sighting, with the name its track had, if it had one."""
        self.hold((record.id,))
        self.sightings.save(record, pictures, vectors)
        if record.monochrome and self._galleries is not None:
            self._galleries.infrared_wanted = True
        if given is not None:
            self.provide(record.id, given)

    def hold(self, sightings: Iterable[str]) -> None:
        """Keep sightings without a name for `GRACE` seconds from now."""
        until = monotonic() + GRACE
        with self._lock:
            self._held |= dict.fromkeys(sightings, until)

    def tidy(self) -> None:
        """Now and then, remove the sightings without a name that nobody holds
        and no recording shows."""
        if monotonic() >= self._tidy_from:
            self._tidy()

    def _tidy(self) -> None:
        """And those that were thrown away."""
        names = self.names(latest=True)
        saved = self.sightings.saved()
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
            try:
                removed |= saved - kept - set(self._recorded())
            except OSError as error:
                raise IdentificationUnavailable(
                    f"Cannot read which sightings recordings show: {error}"
                ) from error
        for sighting in removed:
            self.sightings.remove(sighting)
        # A person may have taken a provider's name off one of them.
        self.withdraw(removed)

    def flush(self) -> None:
        """Wait for what is saved and compared."""
        self.worker.flush()
        if self._galleries is not None:
            self._galleries.flush()

    def close(self) -> None:
        self.worker.close()
        if self._galleries is not None:
            self._galleries.close()
