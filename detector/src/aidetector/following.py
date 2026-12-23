"""Put together what follows the individuals: their models, the register, the
places that name them, and who follows them on each detector's cameras."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from pathlib import Path

from aidetector.adapters.exporters.archive_metadata import recorded_sightings
from aidetector.adapters.individuals.agrigate import Agrigate, Herd
from aidetector.adapters.individuals.embedding import (
    EmbeddingModel,
    input_size,
    model_key,
)
from aidetector.adapters.individuals.exits import ExitFinder
from aidetector.adapters.individuals.floors import Floors
from aidetector.adapters.individuals.maps import Maps
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import Finder, TextReader
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.individuals.scoring import QUERY_PICTURES
from aidetector.adapters.individuals.tracking import InsideIdentifier, TrackIdentifier
from aidetector.adapters.inference.model_assets import resolve_model_path
from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.application.ports import ReportStatus, StatusEvent
from aidetector.configuration.detectors import DetectorConfig
from aidetector.configuration.individuals import IndividualsConfig
from aidetector.configuration.settings import Config, ProvidersConfig

# The places marked on a camera.
type Places = Callable[[str], list[ProviderPlace]]
# Opens a reader's finder from its file, its pictures' size and its confidence.
type OpenFinder = Callable[[str, int, float], AbstractContextManager[Finder]]


@dataclass(frozen=True)
class IdentityModels:
    """The model that says how alike pictures are, the file of the one that
    recognises, when one is configured, and of each reader its two files: its
    finder's and its reader's."""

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
        pictures = file(rules.pictures.model)
        return cls(
            rules,
            EmbeddingModel(
                pictures, model_key(pictures), rules.pictures.size, processor=True
            ),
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
    """Who follows the individuals on each camera, and who names them in the
    events of its detectors."""

    def __init__(
        self,
        models: IdentityModels,
        config: Config,
        data_directory: Path,
        open_finder: OpenFinder,
        resources: ExitStack,
    ):
        self._rules = models.rules
        self._cameras = config.cameras
        self._resources = resources
        self.register = Register(
            data_directory / "individuals",
            None
            if models.recognising is None
            else EmbeddingModel(models.recognising, model_key(models.recognising)),
            models.likeness,
            models.rules,
            open_readers(models, config.providers, open_finder, resources),
            recorded=recorded_sightings(data_directory / "detections"),
        )
        # Registered before the detectors, so it saves their last sightings after them.
        resources.callback(self.register.close)
        self._places = open_places(config, models.rules, self.register, resources)
        self._followed = {
            camera
            for settings in config.detectors.values()
            if settings.follows_individuals
            for camera in settings.cameras
        }
        self._followers: dict[str, TrackIdentifier] = {}

    def on(
        self, settings: DetectorConfig
    ) -> tuple[TrackIdentifier | None, TrackIdentifier | InsideIdentifier | None]:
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
                if (places := self._places(camera))
            },
            {camera: self._cameras[camera].readers for camera in settings.cameras},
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


def read_cameras(config: Config, settings: DetectorConfig) -> list[str]:
    """The detector's cameras whose pictures a reader reads. What is read is
    small, so a reader gets those pictures as the camera gave them."""
    if config.individuals is None or not settings.follows_individuals:
        return []
    readers = config.individuals.readers.keys()
    return [
        camera
        for camera in settings.cameras
        if not readers.isdisjoint(config.cameras[camera].readers)
    ]


def open_readers(
    models: IdentityModels,
    providers: ProvidersConfig,
    open_finder: OpenFinder,
    resources: ExitStack,
) -> dict[str, TextReader]:
    # With Agrigate a reader names an individual as its places do: by the
    # number of the animal in the herd that carries what was read.
    farm = providers.agrigate
    carrier = None if farm is None or not models.readers else Herd(farm).named
    readers = {}
    for name, (found, reader) in models.readers.items():
        rules = models.rules.readers[name]
        finder = open_finder(found, rules.size, rules.finder_confidence)
        opened = resources.enter_context(finder)
        readers[name] = TextReader(rules, opened, reader, carrier)
    return readers


def open_places(
    config: Config, rules: IndividualsConfig, register: Register, resources: ExitStack
) -> Places:
    """Open the farm service once and return each camera's places: those with
    an exit marked on it, or with `"auto"`, whose exit is found and kept."""
    farm, places = config.providers.agrigate, rules.places
    exits = {
        camera: settings.exits.get("agrigate", {})
        for camera, settings in config.cameras.items()
    }
    if farm is None or places is None:
        return lambda camera: []
    provider = Agrigate(farm, register.directory)
    resources.enter_context(provider.following())
    everywhere = {name for marked in exits.values() for name in marked}
    kept = register.findings()

    def place(camera: str, name: str) -> ProviderPlace:
        marked = exits[camera][name]
        finder = None
        if marked == "auto":
            saved = kept.get(camera, {}).get(name)
            exit = None if saved is None else saved.exit
            if exit is None:
                early_max = places.departure.early_max
                finder = ExitFinder(name, provider, places.finding, early_max, saved)
        else:
            x, y = marked
            exit = x, y
        return ProviderPlace(name, provider, places.departure, exit, finder, everywhere)

    return lambda camera: [place(camera, name) for name in exits[camera]]
