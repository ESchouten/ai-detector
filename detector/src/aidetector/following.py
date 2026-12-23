"""Put together what follows the individuals of each kind: its models, its
register, and per camera the places and readers that name them."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path

from aidetector.adapters.exporters.metadata import recorded_sightings
from aidetector.adapters.individuals.crops import Image
from aidetector.adapters.individuals.embedding import (
    EmbeddingModel,
    input_size,
    model_key,
)
from aidetector.adapters.individuals.follower import Follower, Watched
from aidetector.adapters.individuals.maps import Maps
from aidetector.adapters.individuals.notes import Notes
from aidetector.adapters.individuals.outside import OutsideSystems
from aidetector.adapters.individuals.readers import Carrier, Finder, TextReader
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.inference.model_assets import resolve_model_path
from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.application.ports import ReportStatus, StatusEvent
from aidetector.configuration.individuals import IndividualsConfig
from aidetector.configuration.settings import Config
from aidetector.domain.models import DetectionEvent, Individual, Observation
from aidetector.individuals.exits import ExitFinder
from aidetector.individuals.floors import Floors
from aidetector.individuals.places import ProviderPlace
from aidetector.individuals.scoring import QUERY_PICTURES

logger = logging.getLogger(__name__)

# Opens a reader's finder from its file, its pictures' size and its confidence.
type OpenFinder = Callable[[str, int, float], AbstractContextManager[Finder]]
# The embedding models on the processor, by their file and pictures' size, so
# that one used in several places is opened once.
type Embeddings = dict[tuple[str, int | None], EmbeddingModel | None]


@dataclass(frozen=True)
class IdentityModels:
    """What one kind is recognised with: the model that says how alike pictures
    are, the file of the one that recognises, when one is configured, and of
    each reader its two files: its finder's and its reader's."""

    rules: IndividualsConfig
    likeness: EmbeddingModel
    recognising: str | None
    readers: Mapping[str, tuple[str, str]]

    @classmethod
    def resolve(
        cls,
        config: Config,
        rules: IndividualsConfig,
        directory: Path,
        cache: Path,
        report_status: ReportStatus,
        embeddings: Embeddings,
    ) -> IdentityModels:
        def file(model: str) -> str:
            path = resolve_model_path(model, directory, cache, report_status)
            if not Path(path).is_file():
                message = (
                    "A model for recognising individuals was not found. Check its path."
                )
                report_status(StatusEvent("preparation_failed", message=message))
                raise RuntimeError(message)
            return path

        # Opened before the inference runtime: it runs on the processor.
        pictures = rules.pictures
        likeness = embeddings.get((pictures.model, pictures.size))
        if likeness is None:
            path = file(pictures.model)
            likeness = EmbeddingModel(
                path, model_key(path), pictures.size, processor=True
            )
            embeddings[pictures.model, pictures.size] = likeness
        return cls(
            rules,
            likeness,
            None if rules.model is None else file(rules.model),
            {
                name: (file(reader.finder), file(reader.reader))
                for name, reader in rules.readers.items()
                if any(name in camera.readers for camera in config.cameras.values())
            },
        )

    def requirements(self) -> list[ModelRequirements]:
        """What runs on the accelerator; a finder looks at one picture at a
        time."""
        recognising = (
            []
            if self.recognising is None
            else [
                ModelRequirements(
                    self.recognising, input_size(self.recognising), QUERY_PICTURES
                )
            ]
        )
        return recognising + [
            ModelRequirements(finder, self.rules.readers[name].size, 1)
            for name, (finder, _) in self.readers.items()
        ]


def open_follower(
    kind: str,
    models: IdentityModels,
    config: Config,
    data_directory: Path,
    open_finder: OpenFinder,
    outside: OutsideSystems | None,
    resources: ExitStack,
) -> Follower:
    """Who follows the individuals of one kind, on every camera where they are
    followed."""
    rules, floor, path = models.rules, models.rules.floor, models.recognising
    model = None if path is None else EmbeddingModel(path, model_key(path))
    register = Register(
        data_directory / "individuals" / kind,
        model,
        models.likeness,
        rules.precision,
        recorded_sightings(data_directory / "detections"),
    )
    carrier = str if outside is None else partial(outside.carrying, kind)
    readers = open_readers(models, open_finder, carrier, resources)
    cameras = {
        camera: Watched(
            open_places(camera, kind, config, register.notes, outside),
            {
                name: reader
                for name, reader in readers.items()
                if name in config.cameras[camera].readers
            },
        )
        for camera in followed(config)
    }
    follower = Follower(
        kind,
        rules,
        register,
        cameras,
        None if floor is None else Floors(floor, cameras, register.notes.floors()),
        None if floor is None else Maps(floor, register.notes.maps()),
    )
    # Registered before the detectors, so it saves the last sightings after them.
    resources.callback(follower.close)
    logger.info(
        "Following individuals of the kind %s, detected as %s; %s; model %s says "
        "which pictures differ",
        kind,
        ", ".join(sorted(follower.labels)),
        "without a model that recognises them"
        if model is None
        else f"model {model.key} recognises them on {', '.join(model.providers)}",
        models.likeness.key,
    )
    return follower


@dataclass(frozen=True)
class Following:
    """The individuals of every kind, to one detector: who is in its events, and
    who its tracks are on the cameras where it is the one that follows them."""

    kinds: Sequence[Follower]
    cameras: Collection[str]

    def observe(
        self, camera: str, observation: Observation, original: Image | None
    ) -> None:
        if camera in self.cameras:
            for kind in self.kinds:
                kind.observe(camera, observation, original)

    def identity(self, camera: str, track_id: int) -> Individual | None:
        if camera not in self.cameras:
            return None
        known = (kind.identity(camera, track_id) for kind in self.kinds)
        return next((one for one in known if one is not None), None)

    def identify(self, event: DetectionEvent) -> tuple[Individual, ...]:
        return tuple(chain.from_iterable(kind.identify(event) for kind in self.kinds))


def open_following(
    models: Mapping[str, IdentityModels],
    config: Config,
    data_directory: Path,
    open_finder: OpenFinder,
    outside: OutsideSystems | None,
    resources: ExitStack,
) -> dict[str, Following]:
    """The individuals to each detector that finds objects on a camera where
    they are followed."""
    kinds = [
        open_follower(
            kind, one, config, data_directory, open_finder, outside, resources
        )
        for kind, one in models.items()
    ]
    cameras = followed(config)
    return {
        name: Following(
            kinds, {camera for camera, follows in cameras.items() if follows == name}
        )
        for name, detector in config.detectors.items()
        if detector.yolo is not None and cameras.keys() & detector.cameras.keys()
    }


def followed(config: Config) -> dict[str, str]:
    """The cameras on which individuals are followed, each with the detector
    whose tracks are theirs: the first that follows what it sees there."""
    cameras: dict[str, str] = {}
    for name, detector in config.detectors.items():
        if detector.follows_individuals:
            for camera in detector.cameras:
                cameras.setdefault(camera, name)
    return cameras if config.individuals else {}


def read_cameras(config: Config, detector: str) -> list[str]:
    """The detector's cameras whose pictures a reader reads. What is read is
    small, so a reader gets those pictures as the camera gave them."""
    readers = {name for rules in config.individuals.values() for name in rules.readers}
    return [
        camera
        for camera, follows in followed(config).items()
        if follows == detector
        and not readers.isdisjoint(config.cameras[camera].readers)
    ]


def open_readers(
    models: IdentityModels,
    open_finder: OpenFinder,
    carrier: Carrier,
    resources: ExitStack,
) -> dict[str, TextReader]:
    readers = {}
    for name, (found, reader) in models.readers.items():
        rules = models.rules.readers[name]
        finder = open_finder(found, rules.size, rules.finder_confidence)
        opened = resources.enter_context(finder)
        readers[name] = TextReader(rules, opened, reader, carrier)
    if readers:
        logger.info("Reading names too, with %s", ", ".join(readers))
    return readers


def open_places(
    camera: str,
    kind: str,
    config: Config,
    notes: Notes,
    outside: OutsideSystems | None,
) -> list[ProviderPlace]:
    """The places marked on a camera whose system is connected: those with an
    exit, or with `"auto"`, whose exit is found and kept."""
    rules = config.individuals[kind].places
    if rules is None or outside is None:
        return []
    kept = notes.findings().get(camera, {})
    connected = {system for system, settings in config.providers if settings}
    places = []
    for system, marked in config.cameras[camera].exits.items():
        if system not in connected:
            continue
        says = outside.places(system, kind)
        everywhere = {
            name
            for other in config.cameras.values()
            for name in other.exits.get(system, {})
        }
        for name, exit in marked.items():
            finder = None
            if exit == "auto":
                saved = kept.get(name)
                point = None if saved is None else saved.exit
                if point is None:
                    late = rules.departure.early_max
                    finder = ExitFinder(name, says, rules.finding, late, saved)
            else:
                point = exit[0], exit[1]
            places.append(
                ProviderPlace(name, says, rules.departure, point, finder, everywhere)
            )
    if places:
        logger.info(
            "Naming the individuals that leave %s on camera %s",
            ", ".join(place.name for place in places),
            camera,
        )
    return places
