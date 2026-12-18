import logging
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlsplit

from aidetector.adapters.diagnostics import log_detector_configuration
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
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import Reader, TextReader
from aidetector.adapters.individuals.register import SIGHTING_CROPS, Register
from aidetector.adapters.individuals.tracking import InsideIdentifier, TrackIdentifier
from aidetector.adapters.inference.model_assets import resolve_model_path
from aidetector.adapters.inference.onnx import ModelRequirements, inference_runtime
from aidetector.adapters.live_preview import LivePreview
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.media.images import EVENT_FRAME_JPEG_QUALITY, encode_jpeg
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
    Config,
    DetectorConfig,
    ExportersConfig,
    IndividualsConfig,
    OnnxConfig,
    SourceConfig,
    source_kind,
)
from aidetector.domain.models import DetectionEvent, Observation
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
        source_intervals=settings.source_intervals or None,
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
    config: ExportersConfig,
    directory: Path,
    media: EventMedia,
    fingerprint_provider: Callable[[DetectionEvent], dict | None] | None = None,
) -> tuple[Destination, ...]:
    destinations: list[Destination] = []
    for index, settings in enumerate(config.disk):
        destinations.append(
            Destination(
                f"disk-{index + 1}",
                DiskExporter(
                    settings,
                    directory / "detections",
                    media,
                    fingerprint_provider=fingerprint_provider,
                ),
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
) -> tuple[str | None, EmbeddingModel | None, dict[str, Reader]]:
    """The file of the model that recognises, when configured, and the model
    that says how alike pictures are and the readers."""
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

    # Opened before the inference runtime: they run on the processor, but for
    # readers of yellow tags, which open again on the accelerator.
    pictures = file(config.pictures.model)
    likeness = EmbeddingModel(
        pictures, model_key(pictures), config.pictures.size, processor=True
    )
    farm = config.providers.agrigate
    herd = (
        Herd(farm)
        if farm is not None
        and any(rules.herd for rules in config.providers.readers.values())
        else None
    )
    readers: dict[str, Reader] = {
        name: TextReader(
            rules,
            file(rules.finder),
            None if rules.lines is None else file(rules.lines),
            file(rules.reader),
            herd.name_of if herd is not None and rules.herd else None,
            herd.tags if herd is not None and rules.herd else None,
            accelerated=True,
        )
        for name, rules in config.providers.readers.items()
    }
    model = None if config.model is None else file(config.model)
    return model, likeness, readers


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


def _identifier(
    register: Register | None,
    settings: DetectorConfig,
    sources: Sequence[str],
    followers: dict[str, TrackIdentifier],
    followed: frozenset[str],
    places: Callable[[str, str], list[ProviderPlace]],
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
                if (marked := places(configured, resolved))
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
    try:
        import cv2

        cv2.setNumThreads(2)
    except Exception:
        pass
    try:
        import torch

        torch.set_num_threads(2)
    except Exception:
        pass
    for index, settings in enumerate(config.detectors, start=1):
        log_detector_configuration(
            index, settings, _resolved_sources(settings.detection, config_directory)
        )
    individuals_model, likeness, readers = _individuals_models(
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
        compress_frame = partial(encode_jpeg, quality=EVENT_FRAME_JPEG_QUALITY)
        shared_classifiers: dict[str, object] = {}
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
            identifier = _identifier(
                register,
                settings,
                source.sources,
                followers,
                followed,
                places,
                resources,
            )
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
                if settings.classifier:
                    from aidetector.adapters.inference.classifier import (
                        AsyncObservationHook,
                        TwoStageDetector,
                        open_classifier,
                    )

                    source_map = dict(
                        zip(settings.detection.source, source.sources, strict=True)
                    )
                    stages = []
                    for clf_cfg in settings.classifier:
                        classifier_path = resolve_model_path(
                            clf_cfg.model,
                            config_directory,
                            data_directory / "models",
                            rule_status,
                        )
                        shared = shared_classifiers.get(classifier_path)
                        if shared is None:
                            shared = open_classifier(
                                classifier_path,
                                prefer_tensorrt=prefer_tensorrt and build_type == "cuda",
                                cache_directory=data_directory
                                / "models"
                                / "prepared"
                                / "classifiers",
                            )
                            shared_classifiers[classifier_path] = shared
                        src_filter = (
                            frozenset(source_map[s] for s in clf_cfg.sources)
                            if clf_cfg.sources
                            else None
                        )
                        stages.append((shared, clf_cfg, src_filter))
                    preview_publish = (
                        preview.observer(
                            f"detector-{index}",
                            source.sources,
                            identifier if isinstance(identifier, TrackIdentifier) else None,
                        )
                        if preview is not None
                        else None
                    )
                    async_stage1 = (
                        AsyncObservationHook(
                            identifier.observe,
                            name=f"detector-{index}-identities",
                        )
                        if isinstance(identifier, TrackIdentifier)
                        else None
                    )
                    if async_stage1 is not None:
                        resources.callback(async_stage1.close)
                    detector = TwoStageDetector(
                        detector,
                        stages,
                        on_stage1=async_stage1,
                        on_preview=preview_publish,
                        overlap_stage2=True,
                    )
                    resources.callback(detector.close)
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
            fingerprint_provider: Callable[[DetectionEvent], dict | None] | None = None
            if settings.verifier is not None:
                from aidetector.adapters.inference.classifier import TwoStageDetector
                from aidetector.adapters.inference.verifier import (
                    CompositeEventValidator,
                    FingerprintBank,
                    YoloEventValidator,
                )

                fp_bank: FingerprintBank | None = None
                if isinstance(detector, TwoStageDetector):
                    fp_bank = FingerprintBank(
                        data_directory / "detections",
                        data_directory / "fingerprints_status.json",
                        detector.stage_for_label,
                    )
                    fp_bank.sync(force=True)
                    fp_stop = Event()

                    def _sync_fingerprints(bank=fp_bank, stopped=fp_stop) -> None:
                        while not stopped.wait(5.0):
                            try:
                                bank.sync(force=False)
                            except Exception:
                                logger.exception("FingerprintBank background sync failed")

                    fp_thread = Thread(
                        target=_sync_fingerprints,
                        name=f"detector-{index}-fingerprints",
                        daemon=True,
                    )
                    fp_thread.start()
                    resources.callback(fp_stop.set)
                    fingerprint_provider = fp_bank.get_for_export

                yolo_val: YoloEventValidator | None = None
                if settings.verifier.yolo:
                    resolved_models = {
                        rule.model: resolve_model_path(
                            rule.model,
                            config_directory,
                            data_directory / "models",
                            rule_status,
                        )
                        for rule in settings.verifier.yolo
                    }
                    yolo_val = YoloEventValidator(settings.verifier.yolo, resolved_models)

                validator = CompositeEventValidator(
                    settings.verifier,
                    fp_bank,
                    yolo_val,
                    fallback=validator,
                )
            destinations = build_destinations(
                settings.exporters,
                data_directory,
                media,
                fingerprint_provider=fingerprint_provider,
            )
            # A live detector without destinations or validation (such as the
            # identities follower) has nothing to deliver, so do not retain full
            # frames in event windows for `yolo.time_max`.
            pipeline = DetectionPipeline(
                detector,
                event_policy,
                rule_status,
                ignore_observation
                if settings.classifier
                else _publisher(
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
                compress_image=compress_frame,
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
