import logging
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

from aidetector.adapters.diagnostics import log_detector_configuration
from aidetector.adapters.exporters.archive_metadata import recorded_sightings
from aidetector.adapters.exporters.disk import DiskExporter
from aidetector.adapters.exporters.telegram import TelegramExporter
from aidetector.adapters.exporters.webhook import WebhookExporter
from aidetector.adapters.health import Healthcheck
from aidetector.adapters.individuals.agrigate import Agrigate
from aidetector.adapters.individuals.coat import CoatModel
from aidetector.adapters.individuals.embedding import (
    EmbeddingModel,
    input_size,
    model_key,
)
from aidetector.adapters.individuals.places import Places, ProviderPlace
from aidetector.adapters.individuals.readers import Reader, TextReader
from aidetector.adapters.individuals.register import (
    SIGHTING_CROPS,
    InsideIdentifier,
    Register,
    TrackIdentifier,
)
from aidetector.adapters.inference.model_assets import resolve_model_path
from aidetector.adapters.inference.onnx import ModelRequirements, inference_runtime
from aidetector.adapters.live_preview import LivePreview
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.sources.files import FileSource
from aidetector.adapters.sources.streams import StreamPool, StreamSource
from aidetector.application.delivery import Destination, EventDelivery
from aidetector.application.pipeline import DetectionPipeline
from aidetector.application.ports import (
    EventValidator,
    ObjectDetector,
    PublishObservation,
    ReportStatus,
    StatusEvent,
    ignore_observation,
    ignore_status,
)
from aidetector.configuration import (
    Area,
    Config,
    DetectorConfig,
    ExportersConfig,
    IndividualsConfig,
    OnnxConfig,
    Point,
    SourceConfig,
    source_kind,
)
from aidetector.domain.models import Observation
from aidetector.domain.policy import Cooldown, EventPolicy, ExportPolicy
from aidetector.runtime import DetectorWorker, RunStats, run_detectors
from aidetector.version import TYPE

logger = logging.getLogger(__name__)


def _rule_reporter(report_status: ReportStatus, rule_id: str) -> ReportStatus:
    def report(event: StatusEvent) -> None:
        if event.kind in {"preparing", "preparation_failed"}:
            logger.log(
                logging.ERROR if event.kind == "preparation_failed" else logging.INFO,
                "%s: %s",
                rule_id,
                event.message,
            )
        report_status(replace(event, rule_id=rule_id))

    return report


def build_source(
    settings: SourceConfig,
    directory: Path,
    streams: StreamPool,
    report_status: ReportStatus = ignore_status,
) -> FileSource | StreamSource:
    if source_kind(settings.source[0]) != "stream":
        return FileSource(
            _resolved_sources(settings, directory),
            width=settings.frames_width,
            interval=settings.interval,
            report_status=report_status,
        )
    return streams.subscribe(
        settings.source,
        width=settings.frames_width,
        retention=settings.frame_retention,
        interval=settings.interval,
    )


def _resolved_sources(settings: SourceConfig, directory: Path) -> tuple[str, ...]:
    if source_kind(settings.source[0]) == "stream":
        return settings.source
    return tuple(
        source
        if urlsplit(source).scheme in {"http", "https"}
        else str((directory / Path(source).expanduser()).resolve())
        for source in settings.source
    )


def build_destinations(
    config: ExportersConfig, directory: Path, media: EventMedia
) -> tuple[Destination, ...]:
    destinations: list[Destination] = []
    for index, settings in enumerate(config.disk):
        destinations.append(
            Destination(
                f"disk-{index + 1}",
                DiskExporter(settings, directory / "detections", media),
                ExportPolicy(
                    settings.confidence,
                    settings.export_rejected,
                    archive_failed_validation=True,
                ),
            )
        )
    for index, settings in enumerate(config.telegram):
        destinations.append(
            Destination(
                f"telegram-{index + 1}",
                TelegramExporter(settings, media),
                ExportPolicy(settings.confidence, settings.export_rejected),
            )
        )
    for index, settings in enumerate(config.webhook):
        destinations.append(
            Destination(
                f"webhook-{index + 1}",
                WebhookExporter(settings, media),
                ExportPolicy(settings.confidence, settings.export_rejected),
            )
        )
    return tuple(destinations)


def _individuals_models(
    config: IndividualsConfig | None,
    config_directory: Path,
    data_directory: Path,
    report_status: ReportStatus,
) -> tuple[str | None, EmbeddingModel | None, CoatModel | None, dict[str, Reader]]:
    """The file of the model that recognises, when configured, and the model
    that says how alike pictures are, the coat check and the readers."""
    if config is None:
        return None, None, None, {}

    def file(model: str) -> str:
        path = resolve_model_path(
            model, config_directory, data_directory / "models", report_status
        )
        if not Path(path).is_file():
            message = (
                "A model for recognising individuals was not found. Check its path."
            )
            report_status(StatusEvent("preparation_failed", message=message))
            raise RuntimeError(message)
        return path

    # Opened before the inference runtime: they run on the processor.
    pictures = file(config.pictures.model)
    likeness = EmbeddingModel(
        pictures, model_key(pictures), config.pictures.size, processor=True
    )
    coat = (
        None
        if config.coat is None
        else CoatModel(file(config.coat.keypoints), file(config.coat.matcher))
    )
    readers: dict[str, Reader] = {
        name: TextReader(
            rules, file(rules.finder), file(rules.lines), file(rules.reader)
        )
        for name, rules in config.providers.readers.items()
    }
    model = None if config.model is None else file(config.model)
    return model, likeness, coat, readers


def _model_requirements(
    config: Config, individuals_model: str | None
) -> tuple[ModelRequirements, ...]:
    models = tuple(
        ModelRequirements(
            settings.yolo.model, settings.yolo.imgsz, len(settings.detection.source)
        )
        for settings in config.detectors
        if settings.yolo is not None
    )
    if individuals_model is None:
        return models
    return (
        *models,
        ModelRequirements(
            individuals_model, input_size(individuals_model), SIGHTING_CROPS
        ),
    )


def _open_register(
    config: IndividualsConfig | None,
    model: str | None,
    likeness: EmbeddingModel | None,
    coat: CoatModel | None,
    readers: dict[str, Reader],
    data_directory: Path,
    resources: ExitStack,
) -> Register | None:
    if config is None or likeness is None:
        return None
    register = Register(
        data_directory / "individuals",
        None if model is None else EmbeddingModel(model, model_key(model)),
        likeness,
        config,
        coat,
        readers,
        recorded=recorded_sightings(data_directory / "detections"),
    )
    # Registered before the detectors, so it saves their last sightings after them.
    resources.callback(register.close)
    return register


def _open_places(
    config: IndividualsConfig | None, register: Register | None, resources: ExitStack
) -> Callable[[str, str], Places | None]:
    """The places in a source's picture where an identity provider says who
    is, watched anew for every detector that follows the source's tracks: the
    ones marked on the source as it is configured, and the others by the exit
    that was or will be found for them on the source as it is watched."""
    if config is None or register is None:
        return lambda configured, source: None
    providers = config.providers
    if (
        providers.agrigate is None
        or providers.departure is None
        or providers.finding is None
    ):
        return lambda configured, source: None
    settings = providers.agrigate
    rules = providers.departure
    finding = providers.finding
    provider = Agrigate(settings)
    resources.enter_context(provider.following())
    exits = settings.exits
    active_exits: dict[str, dict[str, Point | Area]] = {
        cam: {name: value for name, value in mapping.items() if value is not False}
        for cam, mapping in exits.items()
    }
    active_places: dict[str, dict[str, Area]] = {
        cam: {
            name: area
            for name, area in mapping.items()
            if exits.get(cam, {}).get(name) is not False
        }
        for cam, mapping in settings.places.items()
    }
    marked_anywhere = [
        name
        for mapping in (active_places, active_exits)
        for names in mapping.values()
        for name in names
    ]
    kept = register.findings()
    return lambda configured, source: Places(
        [
            ProviderPlace(
                name,
                active_places.get(configured, {}).get(name),
                provider,
                rules,
                _exit(active_exits.get(configured, {}).get(name)),
                peers=marked_anywhere,
            )
            for name in active_places.get(configured, {})
            | active_exits.get(configured, {})
        ],
        provider,
        rules,
        finding,
        kept.get(source, {}),
        skip=(
            *marked_anywhere,
            *(
                name
                for name, value in exits.get(configured, {}).items()
                if value is False
            ),
        ),
    )


def _exit(marked: Point | Area | None) -> tuple[float, float] | None:
    """The point where an individual comes out of a place: as marked, or the
    middle of the area an earlier version marked."""
    if marked is None:
        return None
    corners = [corner for corner in marked if isinstance(corner, tuple)] or [
        tuple(number for number in marked if not isinstance(number, tuple))
    ]
    xs, ys = zip(*corners, strict=True)
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _identifier(
    register: Register | None,
    settings: DetectorConfig,
    sources: Sequence[str],
    followers: dict[str, TrackIdentifier],
    followed: frozenset[str],
    places: Callable[[str, str], Places | None],
    resources: ExitStack,
) -> TrackIdentifier | InsideIdentifier | None:
    """Who names a detector's events: the detector itself when it follows
    individuals, and otherwise one that follows them on a source they share,
    for the individuals inside the events' boxes."""
    if register is None or settings.yolo is None:
        return None
    if settings.yolo.outlines_tracks:
        follower = TrackIdentifier(
            register,
            {
                resolved: marked
                for configured, resolved in zip(
                    settings.detection.source, sources, strict=True
                )
                if (marked := places(configured, resolved)) is not None
            },
        )
        for source in sources:
            followers.setdefault(source, follower)
        # After the register's own closing was registered, so before it runs.
        resources.callback(follower.close)
        return follower
    if followed.intersection(settings.detection.source):
        return InsideIdentifier(followers)
    return None


def _publisher(
    preview: LivePreview | None,
    rule_id: str,
    sources: Sequence[str],
    identifier: TrackIdentifier | None,
) -> PublishObservation:
    """Live pictures for viewers, and every track for recognising individuals."""
    show = (
        preview.observer(rule_id, sources, identifier)
        if preview is not None
        else ignore_observation
    )
    if identifier is None:
        return show

    def publish(source: str, observation: Observation) -> None:
        identifier.observe(source, observation)
        show(source, observation)

    return publish


def _build_type(
    onnx: OnnxConfig, models: tuple[ModelRequirements, ...]
) -> tuple[str, OnnxConfig]:
    if TYPE != "cuda" or not models:
        return TYPE, onnx
    from aidetector.adapters.inference.prepared_engines import gpu_available

    if gpu_available():
        return TYPE, onnx
    # A container started without a GPU detects as the CPU builds do: through
    # ONNX Runtime, which is faster on the processor than PyTorch.
    logger.warning(
        "No NVIDIA GPU is available to this process; detection runs on the CPU "
        "through ONNX Runtime"
    )
    if onnx.provider is None:
        onnx = onnx.model_copy(update={"provider": "CPUExecutionProvider"})
    return "default", onnx


def run_application(
    config: Config,
    config_directory: Path,
    data_directory: Path,
    stop_requested: Event | None = None,
    report_status: ReportStatus = ignore_status,
    live_preview: bool = False,
    prefer_tensorrt: bool = False,
) -> tuple[RunStats, ...]:
    """Construct workers and own their shared captures, models and providers."""
    for index, settings in enumerate(config.detectors, start=1):
        log_detector_configuration(
            index, settings, _resolved_sources(settings.detection, config_directory)
        )
    individuals_model, likeness, coat, readers = _individuals_models(
        config.individuals, config_directory, data_directory, report_status
    )
    models = _model_requirements(config, individuals_model)
    build_type, onnx = _build_type(config.onnx, models)
    with ExitStack() as resources:
        report_status(
            StatusEvent("preparing", message="Preparing detection on this computer…")
        )
        options = resources.enter_context(
            inference_runtime(
                onnx,
                models,
                build_type,
                report_status,
                data_directory / "models" / "prepared",
            )
        )
        engines = None
        if prefer_tensorrt and build_type == "cuda":
            from aidetector.adapters.inference.prepared_engines import (
                EnginePreparation,
            )

            engines = EnginePreparation(
                data_directory / "models" / "prepared",
                stop_requested,
                report_status,
            )
        register = _open_register(
            config.individuals,
            individuals_model,
            likeness,
            coat,
            readers,
            data_directory,
            resources,
        )
        places = _open_places(config.individuals, register, resources)
        followed = frozenset(
            configured
            for rule in config.detectors
            if rule.yolo is not None and rule.yolo.outlines_tracks
            for configured in rule.detection.source
        )
        followers: dict[str, TrackIdentifier] = {}
        streams = StreamPool(report_status)
        preview = LivePreview(data_directory / "live") if live_preview else None
        workers: list[DetectorWorker] = []
        for index, settings in enumerate(config.detectors, start=1):
            logger.info(
                "Preparing detector-%d: %d source(s), %.2fs sampling interval, object detection %s",
                index,
                len(settings.detection.source),
                settings.detection.interval,
                "enabled" if settings.yolo is not None else "disabled",
            )
            rule_status = _rule_reporter(report_status, f"detector-{index}")
            source = build_source(
                settings.detection, config_directory, streams, report_status
            )
            resources.callback(source.close)
            detector: ObjectDetector | None = None
            event_policy = EventPolicy()
            if settings.yolo is not None:
                from aidetector.adapters.inference.yolo import open_detector

                report_status(
                    StatusEvent(
                        "preparing",
                        message=f"Opening detection rule {index}…",
                    )
                )
                model_settings = settings.yolo.model_copy(
                    update={
                        "model": resolve_model_path(
                            settings.yolo.model,
                            config_directory,
                            data_directory / "models",
                            rule_status,
                        )
                    }
                )
                detector = resources.enter_context(
                    open_detector(
                        model_settings,
                        onnx,
                        source.sources,
                        build_type,
                        options,
                        cache_directory=data_directory / "models" / "prepared",
                        report_status=rule_status,
                        engines=engines,
                        outlined=register.labels
                        if register is not None
                        else frozenset(),
                        areas={
                            resolved: settings.detection.areas[configured]
                            for configured, resolved in zip(
                                settings.detection.source, source.sources, strict=True
                            )
                            if configured in settings.detection.areas
                        },
                    )
                )
                event_policy = EventPolicy(
                    min_frames=settings.yolo.frames_min,
                    max_duration=settings.yolo.time_max,
                    inactivity_timeout=settings.yolo.timeout,
                    trailing_time=settings.yolo.include_trailing_time,
                )
            media = EventMedia()
            validator: EventValidator | None = None
            if settings.active_vlm:
                from aidetector.adapters.vlm import VlmValidator

                validator = VlmValidator(settings.active_vlm, media)
            identifier = _identifier(
                register,
                settings,
                source.sources,
                followers,
                followed,
                places,
                resources,
            )
            destinations = build_destinations(settings.exporters, data_directory, media)
            # A live detector without destinations or validation (such as the
            # identities follower) has nothing to deliver, so do not retain full
            # frames in event windows for `yolo.time_max`.
            pipeline = DetectionPipeline(
                detector,
                event_policy,
                rule_status,
                _publisher(
                    preview,
                    f"detector-{index}",
                    source.sources,
                    identifier if isinstance(identifier, TrackIdentifier) else None,
                ),
                assemble_events=bool(
                    destinations
                    or validator is not None
                    or source_kind(settings.detection.source[0]) != "stream"
                ),
            )
            delivery = EventDelivery(
                destinations,
                Cooldown(
                    settings.yolo.cooldown if settings.yolo is not None else 0,
                    min_frames=event_policy.min_frames,
                ),
                validator,
                rule_status,
                identifier,
            )
            logger.info(
                "Detector-%d ready: validation %s; destinations: %s",
                index,
                "enabled" if validator is not None else "disabled",
                ", ".join(destination.name for destination in delivery.destinations)
                or "none",
            )
            workers.append(
                DetectorWorker(
                    source,
                    pipeline,
                    delivery,
                    name=f"detector-{index}",
                    report_status=rule_status,
                )
            )
        health = Healthcheck(config.health) if config.health is not None else None
        if preview is not None:
            resources.enter_context(preview.open())
        resources.enter_context(streams.open())
        report_status(StatusEvent("ready"))
        if engines is not None:
            resources.enter_context(engines.running())
        return run_detectors(tuple(workers), health, stop_requested)
