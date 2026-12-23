"""Put together what follows the individuals of each kind: its models, its
register, the places that name them, and who follows them on each detector's
cameras."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
from aidetector.adapters.individuals.exits import ExitFinder
from aidetector.adapters.individuals.floors import Floors
from aidetector.adapters.individuals.maps import Maps
from aidetector.adapters.individuals.outside import OutsideSystems
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import Carrier, Finder, TextReader
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.individuals.scoring import QUERY_PICTURES
from aidetector.adapters.individuals.tracking import InsideIdentifier, TrackIdentifier
from aidetector.adapters.inference.model_assets import resolve_model_path
from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.application.ports import EventIdentifier, ReportStatus, StatusEvent
from aidetector.configuration.detectors import DetectorConfig
from aidetector.configuration.individuals import IndividualsConfig
from aidetector.configuration.settings import Config
from aidetector.domain.models import DetectionEvent, Individual, Observation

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


class Following:
    """Who follows the individuals of one kind on each camera, and who names
    them in the events of its detectors."""

    def __init__(
        self,
        kind: str,
        models: IdentityModels,
        config: Config,
        data_directory: Path,
        open_finder: OpenFinder,
        outside: OutsideSystems | None,
        resources: ExitStack,
    ):
        self._rules = models.rules
        self._config = config
        self._outside = outside
        self._resources = resources
        self.register = Register(
            kind,
            data_directory / "individuals" / kind,
            None
            if models.recognising is None
            else EmbeddingModel(models.recognising, model_key(models.recognising)),
            models.likeness,
            models.rules,
            open_readers(
                models,
                open_finder,
                str if outside is None else partial(outside.carrying, kind),
                resources,
            ),
            recorded=recorded_sightings(data_directory / "detections"),
        )
        # Registered before the detectors, so it saves their last sightings after them.
        resources.callback(self.register.close)
        self._followed = {
            camera
            for settings in config.detectors.values()
            if settings.follows_individuals
            for camera in settings.cameras
        }
        self._followers: dict[str, TrackIdentifier] = {}

    def on(
        self, settings: DetectorConfig
    ) -> tuple[TrackIdentifier | None, EventIdentifier | None]:
        """Who follows a detector's live tracks and who names the individuals
        in its events."""
        if settings.yolo is None:
            return None, None
        if not settings.follows_individuals:
            if self._followed.isdisjoint(settings.cameras):
                return None, None
            return None, InsideIdentifier(self._followers)
        floor = self._rules.floor
        follower = TrackIdentifier(
            self.register,
            {
                camera: places
                for camera in settings.cameras
                if (
                    places := open_places(
                        camera, self._config, self._rules, self.register, self._outside
                    )
                )
            },
            {
                camera: self._config.cameras[camera].readers
                for camera in settings.cameras
            },
            None
            if floor is None
            else Floors(floor, settings.cameras, self.register.floors()),
            None if floor is None else Maps(floor, self.register.maps()),
        )
        for camera in settings.cameras:
            self._followers.setdefault(camera, follower)
        # After the register's own closing was registered, so before it runs.
        self._resources.callback(follower.close)
        if settings.yolo.followed:
            return follower, InsideIdentifier(dict.fromkeys(settings.cameras, follower))
        return follower, follower


@dataclass(frozen=True)
class Followers:
    """Who follows the individuals on one detector's cameras, kind by kind."""

    each: Sequence[TrackIdentifier]

    def observe(
        self, camera: str, observation: Observation, original: Image | None
    ) -> None:
        for one in self.each:
            one.observe(camera, observation, original)

    def identity(self, camera: str, track_id: int) -> Individual | None:
        known = (one.identity(camera, track_id) for one in self.each)
        return next((one for one in known if one is not None), None)


@dataclass(frozen=True)
class Identifiers:
    """Who names the individuals in one detector's events, kind by kind."""

    each: Sequence[EventIdentifier]

    def identify(self, event: DetectionEvent) -> tuple[Individual, ...]:
        return tuple(chain.from_iterable(one.identify(event) for one in self.each))


def follow(
    kinds: Sequence[Following], settings: DetectorConfig
) -> tuple[Followers | None, Identifiers | None]:
    """Who follows a detector's live tracks and who names the individuals in
    its events, of every kind."""
    both = [kind.on(settings) for kind in kinds]
    followers = [follower for follower, _ in both if follower is not None]
    identifiers = [identifier for _, identifier in both if identifier is not None]
    return (
        Followers(followers) if followers else None,
        Identifiers(identifiers) if identifiers else None,
    )


def read_cameras(config: Config, settings: DetectorConfig) -> list[str]:
    """The detector's cameras whose pictures a reader reads. What is read is
    small, so a reader gets those pictures as the camera gave them."""
    if not settings.follows_individuals:
        return []
    readers = {name for rules in config.individuals.values() for name in rules.readers}
    return [
        camera
        for camera in settings.cameras
        if not readers.isdisjoint(config.cameras[camera].readers)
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
    return readers


def open_places(
    camera: str,
    config: Config,
    rules: IndividualsConfig,
    register: Register,
    outside: OutsideSystems | None,
) -> list[ProviderPlace]:
    """The places marked on a camera whose system is connected: those with an
    exit, or with `"auto"`, whose exit is found and kept."""
    if rules.places is None or outside is None:
        return []
    departure, finding = rules.places.departure, rules.places.finding
    kept = register.findings().get(camera, {})
    connected = {system for system, settings in config.providers if settings}
    places = []
    for system, marked in config.cameras[camera].exits.items():
        if system not in connected:
            continue
        says = outside.places(system, register.kind)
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
                    finder = ExitFinder(name, says, finding, departure.early_max, saved)
            else:
                point = exit[0], exit[1]
            places.append(
                ProviderPlace(name, says, departure, point, finder, everywhere)
            )
    return places
