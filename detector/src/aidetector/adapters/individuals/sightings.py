"""The sightings that were saved, each in a folder of its own (see
`contract/individuals.py`), and how the models see their pictures."""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Collection, Mapping, Sequence
from io import BytesIO
from pathlib import Path
from time import sleep
from typing import Literal

import cv2
import numpy as np
from pydantic import ValidationError

from aidetector.adapters.embedding import EmbeddingModel
from aidetector.adapters.files import replace_file
from aidetector.adapters.individuals.crops import (
    is_monochrome,
    masked,
    padded,
    to_gray,
)
from aidetector.adapters.individuals.readers import Readings
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.images import encode_jpeg
from aidetector.application.ports import IdentificationUnavailable
from aidetector.contract.individuals import ReadsFile, SightingFile
from aidetector.domain.models import Pixels
from aidetector.individuals.names import Names
from aidetector.individuals.scoring import NamedSighting, Vectors, usable

logger = logging.getLogger(__name__)
# Pictures a model is given at once. A session on the processor keeps the memory
# its largest batch took: 160 MB less than with 16 at once for the model that says
# which pictures differ, and each picture takes a tenth more time.
BATCH = 4
# Seconds to wait before putting a sighting's folder in place again: Windows
# refuses while another program, such as a virus scanner, reads a file just
# written in it.
REFUSED = (0.05, 0.2, 0.5)

# How a model sees a sighting's pictures: the one that recognises, that one
# with the pictures in grey, or the one that says which pictures differ.
Sight = Literal["vectors", "gray", "likeness"]


class Sightings:
    """`model` recognises individuals, if there is one, and `likeness` says how
    alike two pictures are."""

    def __init__(
        self, directory: Path, model: EmbeddingModel | None, likeness: EmbeddingModel
    ):
        self.directory = directory
        self.model = model
        self.likeness = likeness
        # The named sightings as last compared with, in colour and in grey.
        self._compared: tuple[dict[tuple, NamedSighting | None], ...] = ({}, {})
        # Cached (monochrome, likeness vectors) per sighting ID to avoid repeated
        # JSON + .npy disk reads whenever a named individual starts a visit.
        self._likeness_cache: dict[str, tuple[bool, Vectors]] = {}

    # How pictures are seen, grey outside their outline

    def alike(self, pictures: Sequence[Pixels]) -> Vectors:
        """By the likeness model."""
        return _seen(self.likeness, [padded(picture) for picture in pictures])

    def same(self, pictures: Sequence[Pixels]) -> Vectors:
        """By the model that says whether two show one individual: the one that
        recognises, and without it the likeness model."""
        return (
            self.alike(pictures) if self.model is None else _seen(self.model, pictures)
        )

    # Saving

    def save(
        self, record: SightingFile, pictures: Sequence[Pixels], vectors: Vectors | None
    ) -> None:
        """Publish a sighting's folder whole, so readers never see it half
        written. Without a model there are no embeddings to keep."""
        staging = self.directory / ".pending"
        try:
            staging.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix="sighting-", dir=staging
            ) as pending:
                folder = Path(pending)
                for index, picture in enumerate(pictures, start=1):
                    (folder / f"crop-{index}.jpg").write_bytes(encode_jpeg(picture, 90))
                if self.model is not None and vectors is not None:
                    np.save(folder / f"vectors-{self.model.key}.npy", vectors)
                (folder / "sighting.json").write_text(
                    record.model_dump_json(), encoding="utf-8"
                )
                for wait in (*REFUSED, None):
                    try:
                        folder.rename(self.directory / record.id)
                        break
                    except PermissionError:
                        if wait is None:
                            raise
                        sleep(wait)
        except (OSError, MediaError) as error:
            raise IdentificationUnavailable(f"Cannot save sighting: {error}") from error

    def keep_readings(self, sighting: str, readings: Mapping[str, Readings]) -> None:
        """Replace what the readers read for a sighting; a sighting removed
        meanwhile keeps nothing."""
        folder = self.directory / sighting
        records, files = {}, {}
        for reader, read in readings.items():
            records[reader], pictures = read.record(reader)
            files |= {
                name: encode_jpeg(picture, 90) for name, picture in pictures.items()
            }
        files["reads.json"] = ReadsFile(readers=records).model_dump_json().encode()
        try:
            # The record last, so it never names a picture that is not there.
            for name, content in files.items():
                replace_file(folder / name, content)
        except FileNotFoundError:
            return
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot save what was read for a sighting: {error}"
            ) from error

    def saved(self) -> set[str]:
        try:
            return {
                folder.name
                for folder in self.directory.glob("*")
                if not folder.name.startswith(".")
            }
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot list sightings: {error}"
            ) from error

    def remove(self, sighting: str) -> None:
        """Take a sighting's folder away whole, so readers never see it half gone."""
        staging = self.directory / ".pending"
        removed = staging / f"removed-{sighting}"
        try:
            staging.mkdir(parents=True, exist_ok=True)
            (self.directory / sighting).rename(removed)
            shutil.rmtree(removed)
            self._likeness_cache.pop(sighting, None)
        except FileNotFoundError:
            self._likeness_cache.pop(sighting, None)
            return
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot remove a sighting: {error}"
            ) from error

    # Comparing

    def named(self, names: Names, grey: bool) -> list[NamedSighting]:
        """The named sightings that can be compared: those taken in colour, or
        all of them in grey."""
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
        try:
            record = self._record(sighting)
            infrared = self._infrared(record)
            if infrared and not grey:
                return None
            vectors = self._vectors(
                record, "vectors" if infrared or not grey else "gray"
            )
        except FileNotFoundError:
            logger.warning("Named sighting %s no longer exists", sighting)
            return None
        except (OSError, IdentificationUnavailable, ValidationError) as error:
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

    def likenesses(self, sightings: Collection[str], infrared: bool) -> list[Vectors]:
        """The pictures of these sightings that were taken in infrared light or
        in colour, as the likeness model sees them, per sighting."""
        seen = []
        for sighting in sightings:
            cached = self._likeness_cache.get(sighting)
            if cached is not None:
                if cached[0] == infrared:
                    seen.append(cached[1])
                continue
            try:
                record = self._record(sighting)
                mono = self._infrared(record)
                if mono == infrared:
                    vectors = self._vectors(record, "likeness")
                    self._likeness_cache[sighting] = (mono, vectors)
                    seen.append(vectors)
            except (OSError, IdentificationUnavailable, ValidationError) as error:
                logger.warning("Leaving out named sighting %s: %s", sighting, error)
        return seen

    def _record(self, sighting: str) -> SightingFile:
        return SightingFile.model_validate_json(
            (self.directory / sighting / "sighting.json").read_bytes()
        )

    def _infrared(self, record: SightingFile) -> bool:
        if record.monochrome is not None:
            return record.monochrome
        return all(map(is_monochrome, self._pictures(record)))

    def _pictures(self, record: SightingFile) -> list[Pixels]:
        """A saved sighting's pictures, whole."""
        pictures: list[Pixels] = []
        for index in range(1, record.crops + 1):
            file = self.directory / record.id / f"crop-{index}.jpg"
            picture = cv2.imread(str(file))
            if picture is None:
                raise IdentificationUnavailable(
                    f"Pictures of sighting {record.id} cannot be read"
                )
            pictures.append(np.asarray(picture, np.uint8))
        return pictures

    def _vectors(self, record: SightingFile, sight: Sight) -> Vectors:
        """How a model sees a saved sighting's pictures, which is kept beside
        them; without those it gave no direction."""
        model = self.likeness if sight == "likeness" else self.model
        assert model is not None
        stored = self.directory / record.id / f"{sight}-{model.key}.npy"
        try:
            return usable(np.load(stored).astype(np.float32))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, EOFError):
            logger.warning("Making the unreadable %s again", stored)
        outlines = record.outlines or [[]] * record.crops
        pictures = [
            masked(picture, outline)
            for picture, outline in zip(self._pictures(record), outlines, strict=True)
        ]
        if sight == "gray":
            pictures = [to_gray(picture) for picture in pictures]
        vectors = self.alike(pictures) if sight == "likeness" else self.same(pictures)
        content = BytesIO()
        np.save(content, vectors)
        replace_file(stored, content.getvalue())
        return usable(vectors)


def _seen(model: EmbeddingModel, pictures: Sequence[Pixels]) -> Vectors:
    # On CPU keep batch size at 1 so peak activation memory stays small;
    # on GPU/TensorRT batch up to BATCH (the model splits fixed-b1 itself).
    step = 1 if model.providers == ("CPUExecutionProvider",) else BATCH
    return np.concatenate(
        [
            model.embed(pictures[start : start + step])
            for start in range(0, len(pictures), step)
        ]
    )
