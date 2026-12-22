"""Put together what follows the individuals: their models, the register, the
places that name them, and who follows them on each detector's cameras."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
from aidetector.configuration import DetectorConfig, IndividualsConfig

# The places marked on a camera, by its configured and its resolved source.
type Places = Callable[[str, str], list[ProviderPlace]]
# Opens a reader's finder from its file, its pictures' size and its confidence.
type OpenFinder = Callable[[str, int, float], AbstractContextManager[Finder]]


@dataclass(frozen=True)
class IdentityModels:
    """The model that says how alike pictures are, the file of the one that
    recognises, when one is configured, and of each reader its two files: its
    finder's and its reader's."""

    config: IndividualsConfig
    likeness: EmbeddingModel
    recognising: str | None
    readers: Mapping[str, tuple[str, str]]

    @classmethod
    def resolve(
        cls,
        config: IndividualsConfig,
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
        pictures = file(config.pictures.model)
        return cls(
            config,
            EmbeddingModel(
                pictures, model_key(pictures), config.pictures.size, processor=True
            ),
            None if config.model is None else file(config.model),
            {
                name: (file(rules.finder), file(rules.reader))
                for name, rules in config.providers.readers.items()
                # One that reads no camera needs no models.
                if rules.cameras is None or rules.cameras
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
            ModelRequirements(finder, self.config.providers.readers[name].size, 1)
            for name, (finder, _) in self.readers.items()
        ]


class Following:
    """Who follows the individuals on each camera, and who names them in the
    events of its detectors."""

    def __init__(
        self,
        models: IdentityModels,
        detectors: Sequence[DetectorConfig],
        data_directory: Path,
        open_finder: OpenFinder,
        resources: ExitStack,
    ):
        config = self._config = models.config
        self._resources = resources
        self.register = Register(
            data_directory / "individuals",
            None
            if models.recognising is None
            else EmbeddingModel(models.recognising, model_key(models.recognising)),
            models.likeness,
            config,
            open_readers(models, open_finder, resources),
            recorded=recorded_sightings(data_directory / "detections"),
        )
        # Registered before the detectors, so it saves their last sightings after them.
        resources.callback(self.register.close)
        self._places = open_places(config, self.register, resources)
        self._followed = {
            source
            for settings in detectors
            if _follows(settings)
            for source in settings.detection.source
        }
        self._followers: dict[str, TrackIdentifier] = {}

    def on(
        self, settings: DetectorConfig, sources: Sequence[str]
    ) -> tuple[TrackIdentifier | None, TrackIdentifier | InsideIdentifier | None]:
        """Who follows a detector's live tracks and who names the individuals
        in its events, with its `sources` as they were resolved."""
        if settings.yolo is None:
            return None, None
        if not _follows(settings):
            if self._followed.isdisjoint(settings.detection.source):
                return None, None
            return None, InsideIdentifier(self._followers)
        cameras = list(zip(settings.detection.source, sources, strict=True))
        readers = self._config.providers.readers
        shared = self._config.cameras
        follower = TrackIdentifier(
            self.register,
            {
                source: marked
                for configured, source in cameras
                if (marked := self._places(configured, source))
            },
            {
                source: [name for name in readers if readers[name].reads(configured)]
                for configured, source in cameras
            },
            None if shared is None else Floors(shared, sources, self.register.floors()),
            None if shared is None else Maps(shared, self.register.maps()),
        )
        for source in sources:
            self._followers.setdefault(source, follower)
        # After the register's own closing was registered, so before it runs.
        self._resources.callback(follower.close)
        if settings.yolo.followed:
            return follower, InsideIdentifier(dict.fromkeys(sources, follower))
        return follower, follower


def _follows(settings: DetectorConfig) -> bool:
    return settings.yolo is not None and settings.yolo.outlines_tracks


def read_sources(
    config: IndividualsConfig | None, settings: DetectorConfig
) -> list[str]:
    """The detector's cameras whose pictures a reader reads. What is read is
    small, so a reader gets those pictures as the camera gave them."""
    if config is None or not _follows(settings):
        return []
    return [
        source
        for source in settings.detection.source
        if any(rules.reads(source) for rules in config.providers.readers.values())
    ]


def open_readers(
    models: IdentityModels,
    open_finder: OpenFinder,
    resources: ExitStack,
) -> dict[str, TextReader]:
    # With Agrigate a reader names an individual as its places do: by the
    # number of the animal in the herd that carries what was read.
    providers = models.config.providers
    farm = providers.agrigate
    carrier = None if farm is None or not models.readers else Herd(farm).named
    readers = {}
    for name, (found, reader) in models.readers.items():
        rules = providers.readers[name]
        finder = open_finder(found, rules.size, rules.finder_confidence)
        opened = resources.enter_context(finder)
        readers[name] = TextReader(rules, opened, reader, carrier)
    return readers


def open_places(
    config: IndividualsConfig, register: Register, resources: ExitStack
) -> Places:
    """Open the farm service once and return each camera's places: those with
    an exit configured on it, or with `"auto"`, whose exit is found and kept."""
    farm, rules = config.providers.agrigate, config.providers.departure
    finding = config.providers.finding
    if farm is None or rules is None or finding is None:
        return lambda configured, source: []
    provider = Agrigate(farm, register.directory)
    resources.enter_context(provider.following())
    everywhere = {name for names in farm.exits.values() for name in names}
    kept = register.findings()

    def place(name: str, configured: str, source: str) -> ProviderPlace:
        marked = farm.exits[configured][name]
        if marked != "auto":
            x, y = marked
            return ProviderPlace(name, provider, rules, (x, y), None, everywhere)
        saved = kept.get(source, {}).get(name)
        exit = None if saved is None else saved.exit
        finder = (
            ExitFinder(name, provider, finding, rules.early_max, saved)
            if exit is None
            else None
        )
        return ProviderPlace(name, provider, rules, exit, finder, everywhere)

    return lambda configured, source: [
        place(name, configured, source) for name in farm.exits.get(configured, {})
    ]
