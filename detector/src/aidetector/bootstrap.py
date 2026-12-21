import logging
from collections.abc import Callable, Collection, Sequence
from contextlib import ExitStack
from dataclasses import replace
from functools import cache, partial
from importlib import import_module
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from aidetector.adapters.diagnostics import log_detector_configuration
from aidetector.adapters.dino import DinoValidator
from aidetector.adapters.exporters.archive_metadata import recorded_sightings
from aidetector.adapters.exporters.disk import DiskExporter
from aidetector.adapters.exporters.telegram import TelegramExporter
from aidetector.adapters.exporters.webhook import WebhookExporter
from aidetector.adapters.health import Healthcheck
from aidetector.adapters.individuals.agrigate import Agrigate, Herd
from aidetector.adapters.individuals.embedding import (
    EmbeddingModel,
    input_size,
    model_key,
)
from aidetector.adapters.individuals.exits import ExitFinder
from aidetector.adapters.individuals.floors import Floors
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import TextReader
from aidetector.adapters.individuals.register import SIGHTING_CROPS, Register
from aidetector.adapters.individuals.tracking import InsideIdentifier, TrackIdentifier
from aidetector.adapters.inference.model_assets import resolve_model_path
from aidetector.adapters.inference.onnx import (
    InferenceOptions,
    ModelRequirements,
    inference_runtime,
)
from aidetector.adapters.live_preview import LivePreview
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.media.images import (
    EVENT_FRAME_JPEG_QUALITY,
    Image,
    encode_jpeg,
)
from aidetector.adapters.sources.files import FileSource
from aidetector.adapters.sources.streams import StreamPool, StreamSource
from aidetector.application.delivery import Destination, EventDelivery
from aidetector.application.pipeline import DetectionPipeline, VerificationPipeline
from aidetector.application.ports import (
    ObjectDetector,
    PublishObservation,
    ReportStatus,
    StatusEvent,
    ignore_observation,
    ignore_status,
)
from aidetector.configuration import (
    CamerasConfig,
    Config,
    DetectorConfig,
    ExportersConfig,
    IndividualsConfig,
    OnnxConfig,
    SourceConfig,
    YoloConfig,
    source_kind,
)
from aidetector.domain.models import Observation
from aidetector.domain.policy import Cooldown, EventPolicy, ExportPolicy
from aidetector.runtime import DetectorWorker, RunStats, run_detectors
from aidetector.version import TYPE

if TYPE_CHECKING:
    from aidetector.adapters.inference.prepared_engines import EnginePreparation
    from aidetector.adapters.inference.yolo import YoloDetector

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
    whole: Collection[str] = (),
) -> FileSource | StreamSource:
    """The sources in `whole` also give their pictures as the camera gave
    them, before they were shrunk to `frames_width`."""
    if source_kind(settings.source[0]) != "stream":
        resolved = _resolved_sources(settings, directory)
        return FileSource(
            resolved,
            width=settings.frames_width,
            interval=settings.interval,
            report_status=report_status,
            whole=[
                source
                for configured, source in zip(settings.source, resolved, strict=True)
                if configured in whole
            ],
        )
    return streams.subscribe(
        settings.source,
        width=settings.frames_width,
        retention=settings.frame_retention,
        interval=settings.interval,
        whole=whole,
    )


def _read_sources(
    individuals: IndividualsConfig | None, settings: DetectorConfig
) -> list[str]:
    """The detector's cameras whose pictures a reader reads. What is read is
    small, so a reader gets those pictures as the camera gave them."""
    if (
        individuals is None
        or settings.yolo is None
        or not settings.yolo.outlines_tracks
    ):
        return []
    readers = individuals.providers.readers.values()
    return [
        source
        for source in settings.detection.source
        if any(rules.reads(source) for rules in readers)
    ]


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
) -> tuple[str | None, EmbeddingModel | None, dict[str, tuple[str, str]]]:
    """The file of the model that recognises, when configured, the model that
    says how alike pictures are, and each reader's two files: its finder's and
    its reader's."""
    if config is None:
        return None, None, {}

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

    # Opened before the inference runtime: it runs on the processor.
    pictures = file(config.pictures.model)
    likeness = EmbeddingModel(
        pictures, model_key(pictures), config.pictures.size, processor=True
    )
    # A reader that reads no camera needs no models.
    readers = {
        name: (file(rules.finder), file(rules.reader))
        for name, rules in config.providers.readers.items()
        if rules.cameras is None or rules.cameras
    }
    model = None if config.model is None else file(config.model)
    return model, likeness, readers


def _model_requirements(
    config: Config, individuals_model: str | None, readers: dict[str, tuple[str, str]]
) -> tuple[ModelRequirements, ...]:
    models = [
        ModelRequirements(
            settings.yolo.model, settings.yolo.imgsz, len(settings.detection.source)
        )
        for settings in config.detectors
        if settings.yolo is not None
    ]
    if individuals_model is not None:
        models.append(
            ModelRequirements(
                individuals_model, input_size(individuals_model), SIGHTING_CROPS
            )
        )
    if config.individuals is not None:
        # A reader's finder looks at one picture at a time.
        models += [
            ModelRequirements(
                finder, config.individuals.providers.readers[name].size, 1
            )
            for name, (finder, _) in readers.items()
        ]
    return tuple(models)


def _open_readers(
    config: IndividualsConfig | None,
    files: dict[str, tuple[str, str]],
    onnx: OnnxConfig,
    build_type: str,
    options: InferenceOptions,
    cache_directory: Path,
    report_status: ReportStatus,
    engines: "EnginePreparation | None",
    resources: ExitStack,
) -> dict[str, TextReader]:
    """The readers, their models opened on this installation's accelerator."""
    if config is None or not files:
        return {}
    from aidetector.adapters.inference.text import open_finder

    # With Agrigate a reader names an individual as its places do: by the
    # number of the animal in the herd that carries what was read.
    farm = config.providers.agrigate
    carrier = None if farm is None else Herd(farm).named
    readers = {}
    for name, (finder, reader) in files.items():
        rules = config.providers.readers[name]
        readers[name] = TextReader(
            rules,
            resources.enter_context(
                open_finder(
                    finder,
                    rules.size,
                    rules.finder_confidence,
                    onnx,
                    build_type,
                    options,
                    cache_directory,
                    report_status,
                    engines,
                )
            ),
            reader,
            carrier,
        )
    return readers


def _open_register(
    config: IndividualsConfig | None,
    model: str | None,
    likeness: EmbeddingModel | None,
    readers: dict[str, TextReader],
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
        readers,
        recorded=recorded_sightings(data_directory / "detections"),
    )
    # Registered before the detectors, so it saves their last sightings after them.
    resources.callback(register.close)
    return register


def _open_places(
    config: IndividualsConfig | None, register: Register | None, resources: ExitStack
) -> Callable[[str, str], list[ProviderPlace]]:
    """Open the farm service once and return each camera's whitelisted places:
    only places configured under `exits` for that camera are watched, with
    `"auto"` finding and keeping the exit point on that camera."""
    if config is None or register is None:
        return lambda configured, source: []
    providers = config.providers
    if (
        providers.agrigate is None
        or providers.departure is None
        or providers.finding is None
    ):
        return lambda configured, source: []
    settings = providers.agrigate
    rules = providers.departure
    finding = providers.finding
    log_directory = getattr(register, "directory", None)
    provider = Agrigate(
        settings,
        log_directory=log_directory if isinstance(log_directory, Path) else None,
    )
    resources.enter_context(provider.following())
    exits = settings.exits
    whitelisted_anywhere = list(
        dict.fromkeys(name for names in exits.values() for name in names)
    )
    kept = register.findings()

    def build(name: str, configured: str, source: str) -> ProviderPlace:
        marked = exits[configured][name]
        if marked == "auto":
            saved = kept.get(source, {}).get(name)
            if saved is not None and saved.exit is not None:
                exit_point, finder = saved.exit, None
            else:
                exit_point = None
                finder = ExitFinder(name, provider, finding, rules.early_max, saved)
        else:
            x, y = marked
            exit_point, finder = (x, y), None
        return ProviderPlace(
            name,
            provider,
            rules,
            exit_point,
            finder,
            peers=whitelisted_anywhere,
        )

    return lambda configured, source: [
        build(name, configured, source) for name in exits.get(configured, {})
    ]


def _identifiers(
    register: Register | None,
    settings: DetectorConfig,
    sources: Sequence[str],
    followers: dict[str, TrackIdentifier],
    followed: frozenset[str],
    places: Callable[[str, str], list[ProviderPlace]],
    overlap: CamerasConfig | None,
    resources: ExitStack,
) -> tuple[TrackIdentifier | None, TrackIdentifier | InsideIdentifier | None]:
    """Choose who follows live tracks and who names individuals in events."""
    if register is None or settings.yolo is None:
        return None, None
    if settings.yolo.outlines_tracks:
        cameras = list(zip(settings.detection.source, sources, strict=True))
        follower = TrackIdentifier(
            register,
            {
                resolved: marked
                for configured, resolved in cameras
                if (marked := places(configured, resolved))
            },
            {
                resolved: [
                    name
                    for name, reader in register.readers.items()
                    if reader.rules.reads(configured)
                ]
                for configured, resolved in cameras
            },
            floors=Floors(overlap, register.floors())
            if overlap is not None and len(set(sources)) > 1
            else None,
        )
        for source in sources:
            followers.setdefault(source, follower)
        # After the register's own closing was registered, so before it runs.
        resources.callback(follower.close)
        if settings.yolo.followed:
            return follower, InsideIdentifier(dict.fromkeys(sources, follower))
        return follower, follower
    if followed.intersection(settings.detection.source):
        return None, InsideIdentifier(followers)
    return None, None


def _publisher(
    preview: LivePreview | None,
    rule_id: str,
    sources: Sequence[str],
    identifier: TrackIdentifier | None,
) -> PublishObservation:
    """Live pictures for viewers, and every track for recognising individuals."""
    show = (
        preview.observer(rule_id, sources, identifier) if preview is not None else None
    )
    if identifier is None and show is None:
        return ignore_observation

    def publish(source: str, observation: Observation, original: Image | None) -> None:
        if identifier is not None:
            identifier.observe(source, observation, original)
        if show is not None:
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


def _dino_models(
    config: Config,
    config_directory: Path,
    data_directory: Path,
    likeness: EmbeddingModel | None,
    report_status: ReportStatus,
) -> dict[tuple[str, int | None], EmbeddingModel | None]:
    # All event workers and picture selection share one CPU session per model and size.
    embeddings: dict[tuple[str, int | None], EmbeddingModel | None] = {}
    if config.individuals is not None:
        pictures = config.individuals.pictures
        embeddings[pictures.model, pictures.size] = likeness
    for rule in config.detectors:
        if rule.dino is None:
            continue
        key = (rule.dino.model, rule.dino.size)
        if key in embeddings:
            continue
        ort = import_module("onnxruntime.capi.onnxruntime_pybind11_state")

        try:
            path = resolve_model_path(
                rule.dino.model,
                config_directory,
                data_directory / "models",
                report_status,
            )
            embeddings[key] = EmbeddingModel(
                path, model_key(path), rule.dino.size, processor=True
            )
        except (
            OSError,
            ValueError,
            RuntimeError,
            ort.Fail,
            ort.InvalidArgument,
            ort.InvalidGraph,
            ort.InvalidProtobuf,
            ort.RuntimeException,
            ort.NoSuchFile,
            ort.NotImplemented,
            ort.EPFail,
        ) as error:
            logger.warning(
                "DINO could not start (%s: %s). Continuing with the configured detection rules.",
                type(error).__name__,
                error,
            )
            embeddings[key] = None
    return embeddings


def _per_class[T](value: T | dict[str, T], label: str | None, default: T) -> T:
    """A setting's value for a class; a class a map leaves out has the default."""
    if not isinstance(value, dict):
        return value
    return default if label is None else value.get(label, default)


def _event_policies(
    settings: YoloConfig, detector: "YoloDetector"
) -> tuple[EventPolicy, Callable[[str], EventPolicy] | None]:
    """The detector's event policy and, when a setting is given per class, the
    policy of each class."""
    base = EventPolicy(trailing_time=settings.include_trailing_time)

    def policy(label: str | None) -> EventPolicy:
        return replace(
            base,
            min_frames=_per_class(settings.frames_min, label, base.min_frames),
            max_duration=_per_class(settings.time_max, label, base.max_duration),
            inactivity_timeout=_per_class(
                settings.timeout, label, base.inactivity_timeout
            ),
        )

    maps = [
        value
        for value in (settings.frames_min, settings.time_max, settings.timeout)
        if isinstance(value, dict)
    ]
    if not maps:
        return policy(None), None
    classes = {name for name, _ in detector.classes.values()}
    if unknown := {label for value in maps for label in value} - classes:
        raise ValueError(
            f"Unknown YOLO classes: {', '.join(sorted(unknown))}. "
            f"Available classes: {', '.join(sorted(classes))}"
        )
    return policy(None), cache(policy)


def _event_labels(settings: DetectorConfig, detector: "YoloDetector") -> frozenset[str]:
    """The classes a detector raises events for, which its local check judges."""
    if settings.dino is None or settings.yolo is None:
        return frozenset()
    names = frozenset(name for name, _ in detector.classes.values())
    return names - settings.yolo.followed


def _verification(
    settings: DetectorConfig,
    media: EventMedia,
    embeddings: dict[tuple[str, int | None], EmbeddingModel | None],
    data_directory: Path,
    labels: frozenset[str],
) -> VerificationPipeline:
    dino = None
    if settings.dino is not None:
        dino = DinoValidator(
            settings.dino,
            embeddings[settings.dino.model, settings.dino.size],
            data_directory / "detections",
            settings.exporters.disk,
            labels,
        )
    vlm = None
    if settings.active_vlm:
        from aidetector.adapters.vlm import VlmValidator

        vlm = VlmValidator(settings.active_vlm, media)
    return VerificationPipeline(dino=dino, vlm=vlm)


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
    individuals_model, likeness, reader_files = _individuals_models(
        config.individuals, config_directory, data_directory, report_status
    )
    embeddings = _dino_models(
        config, config_directory, data_directory, likeness, report_status
    )
    models = _model_requirements(config, individuals_model, reader_files)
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
            _open_readers(
                config.individuals,
                reader_files,
                onnx,
                build_type,
                options,
                data_directory / "models" / "prepared",
                report_status,
                engines,
                resources,
            ),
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
        preview = LivePreview(data_directory / "live") if live_preview else None
        streams = StreamPool(report_status, preview)
        compress_frame = partial(encode_jpeg, quality=EVENT_FRAME_JPEG_QUALITY)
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
                settings.detection,
                config_directory,
                streams,
                report_status,
                _read_sources(config.individuals, settings),
            )
            resources.callback(source.close)
            detector: ObjectDetector | None = None
            event_labels: frozenset[str] = frozenset()
            event_policy, class_policy = EventPolicy(), None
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
                event_labels = _event_labels(settings, detector)
                event_policy, class_policy = _event_policies(settings.yolo, detector)
            media = EventMedia()
            verification = _verification(
                settings, media, embeddings, data_directory, event_labels
            )
            follower, identifier = _identifiers(
                register,
                settings,
                source.sources,
                followers,
                followed,
                places,
                config.individuals.providers.cameras if config.individuals else None,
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
                    follower,
                ),
                assemble_events=bool(
                    destinations
                    or verification.enabled
                    or source_kind(settings.detection.source[0]) != "stream"
                ),
                compress_image=compress_frame,
                followed=settings.yolo.followed if settings.yolo else frozenset(),
                class_policy=class_policy,
            )
            delivery = EventDelivery(
                destinations,
                Cooldown(
                    settings.yolo.cooldown if settings.yolo is not None else 0,
                    min_frames=event_policy.min_frames
                    if class_policy is None
                    else lambda name, policy=class_policy: policy(name).min_frames,
                ),
                verification,
                rule_status,
                identifier,
            )
            logger.info(
                "Detector-%d ready: validation %s; destinations: %s",
                index,
                "enabled" if verification.enabled else "disabled",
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
            resources.enter_context(preview.open(streams.sources))
        resources.enter_context(streams.open())
        report_status(StatusEvent("ready"))
        if engines is not None:
            resources.enter_context(engines.running())
        return run_detectors(tuple(workers), health, stop_requested)
