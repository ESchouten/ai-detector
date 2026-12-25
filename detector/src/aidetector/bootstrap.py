"""Put a run together out of its settings, and own what its detectors share."""

import logging
from collections.abc import Mapping
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

from aidetector.adapters.diagnostics import log_detector_configuration
from aidetector.adapters.dino import DinoValidator
from aidetector.adapters.embedding import EmbeddingModel, model_key
from aidetector.adapters.exporters.disk import DiskExporter
from aidetector.adapters.exporters.telegram import TelegramExporter, Wording
from aidetector.adapters.exporters.webhook import WebhookExporter, phone_alarm
from aidetector.adapters.health import Healthcheck
from aidetector.adapters.individuals.outside import OutsideSystems
from aidetector.adapters.individuals.readers import Finder
from aidetector.adapters.inference.half_precision import half_precision
from aidetector.adapters.inference.model_assets import resolve_model_path
from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.adapters.inference.prepared_models import PreparedModels
from aidetector.adapters.inference.runtime import Runtime, inference_runtime
from aidetector.adapters.live_view import LiveView
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.media.images import (
    EVENT_FRAME_JPEG_QUALITY,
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
from aidetector.configuration.detectors import DetectorConfig, YoloConfig
from aidetector.configuration.settings import CameraConfig, Config
from aidetector.domain.models import Observation, Pixels
from aidetector.domain.policy import (
    Cooldown,
    EventPolicy,
    ExportPolicy,
    PolicyOf,
    default_policy,
)
from aidetector.following import (
    Embeddings,
    Following,
    IdentityModels,
    OpenFinder,
    open_following,
    read_cameras,
)
from aidetector.runtime import DetectorWorker, RunStats, run_detectors
from aidetector.version import REF_NAME, TYPE

logger = logging.getLogger(__name__)


def _reporter(report_status: ReportStatus, detector: str) -> ReportStatus:
    return lambda event: report_status(replace(event, detector=detector))


def _addresses(
    config: Config, settings: DetectorConfig, directory: Path
) -> dict[str, str]:
    """Where to find each of the detector's cameras, by its ID."""

    def address(camera: CameraConfig) -> str:
        if camera.live or urlsplit(camera.source).scheme in {"http", "https"}:
            return camera.source
        return str((directory / Path(camera.source).expanduser()).resolve())

    return {camera: address(config.cameras[camera]) for camera in settings.cameras}


def build_source(
    config: Config,
    name: str,
    directory: Path,
    streams: StreamPool,
    report_status: ReportStatus = ignore_status,
) -> FileSource | StreamSource:
    """The pictures of the detector's cameras: all of them live, or all files."""
    settings = config.detectors[name]
    cameras = _addresses(config, settings, directory)
    detection = settings.detection
    whole = read_cameras(config, name)
    if not any(config.cameras[camera].live for camera in cameras):
        return FileSource(
            cameras,
            width=detection.frames_width,
            interval=detection.interval,
            report_status=report_status,
            whole=whole,
        )
    return streams.subscribe(
        cameras,
        width=detection.frames_width,
        retention=detection.frame_retention,
        interval=detection.interval,
        whole=whole,
    )


def build_destinations(
    config: Config, name: str, directory: Path, media: EventMedia, wording: Wording
) -> tuple[Destination, ...]:
    """Everything that this detector's events go to."""
    detector = config.detectors[name]
    exporters = detector.exporters
    destinations: list[Destination] = []
    for index, settings in enumerate(exporters.disk):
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
    for index, settings in enumerate(exporters.telegram):
        recipient = config.recipients[settings.recipient]
        destinations.append(
            Destination(
                f"telegram-{index + 1}",
                TelegramExporter(settings, recipient, media, wording, detector.facts),
                ExportPolicy(settings.confidence, settings.export_rejected),
            )
        )
    if exporters.alarm and config.alarm is not None:
        alarm = phone_alarm(config.alarm.topic, detector.name or name)
        destinations.append(
            Destination("alarm", WebhookExporter(alarm, media), ExportPolicy())
        )
    for index, settings in enumerate(exporters.webhook):
        destinations.append(
            Destination(
                f"webhook-{index + 1}",
                WebhookExporter(settings, media),
                ExportPolicy(settings.confidence, settings.export_rejected),
            )
        )
    return tuple(destinations)


def _publisher(
    view: LiveView | None,
    detector: str,
    interval: float,
    following: Following | None,
) -> PublishObservation:
    """Live pictures for viewers, and every track for recognising individuals."""
    show = view.observer(detector, interval, following) if view is not None else None
    if following is None and show is None:
        return ignore_observation

    def publish(camera: str, observation: Observation, original: Pixels | None) -> None:
        if following is not None:
            following.observe(camera, observation, original)
        if show is not None:
            show(camera, observation)

    return publish


def _open_dino_models(
    config: Config,
    config_directory: Path,
    model_cache: Path,
    embeddings: Embeddings,
    report_status: ReportStatus,
) -> None:
    """Add the models of the local checks. A detector goes on without one that
    does not open."""
    for settings in config.detectors.values():
        if settings.dino is None:
            continue
        key = (settings.dino.model, settings.dino.size)
        if key in embeddings:
            continue
        try:
            path = resolve_model_path(
                settings.dino.model, config_directory, model_cache, report_status
            )
            embeddings[key] = EmbeddingModel(
                path, model_key(path), settings.dino.size, processor=True
            )
        except (OSError, ValueError, RuntimeError) as error:
            logger.warning(
                "DINO could not start (%s: %s). Continuing with the configured detection rules.",
                type(error).__name__,
                error,
            )
            embeddings[key] = None


def _per_class[T](value: T | dict[str, T], label: str, default: T) -> T:
    """A setting's value for a class; a class a map leaves out has the default."""
    return value.get(label, default) if isinstance(value, dict) else value


def _event_policy(settings: YoloConfig) -> PolicyOf:
    """When a class makes an event, by settings that can be given per class."""
    base = EventPolicy(trailing_time=settings.include_trailing_time)

    @cache
    def policy(label: str) -> EventPolicy:
        return replace(
            base,
            min_frames=_per_class(settings.frames_min, label, base.min_frames),
            max_duration=_per_class(settings.time_max, label, base.max_duration),
            inactivity_timeout=_per_class(
                settings.timeout, label, base.inactivity_timeout
            ),
        )

    return policy


def _open_recognising(runtime: Runtime, path: str) -> EmbeddingModel:
    """The model that recognises individuals, in half precision where the models
    that detect are too. What it sees stays named after the original."""
    lighter = runtime.half and runtime.checkpoints != "core-ml"
    file = half_precision(path, runtime.models) if lighter else path
    return EmbeddingModel(file, model_key(path))


def _prepare_engines(
    config: Config,
    yolo: Mapping[str, YoloConfig],
    individuals: Mapping[str, IdentityModels],
    runtime: Runtime,
    report_status: ReportStatus,
) -> None:
    """Every engine before a model opens: on a Jetson the open models would take
    the memory that building one needs."""
    from aidetector.adapters.inference.tensorrt import prepare_engine
    from aidetector.adapters.inference.text import TextCheckpoint

    for name, one in yolo.items():
        if one.model.endswith(".pt"):
            cameras = len(config.detectors[name].cameras)
            prepare_engine(one, cameras, runtime, _reporter(report_status, name))
    for one in individuals.values():
        for name, (finder, _) in one.readers.items():
            if finder.endswith(".pt"):
                checkpoint = TextCheckpoint(finder, one.rules.readers[name].size)
                prepare_engine(checkpoint, 1, runtime, report_status)


def _finder_opener(runtime: Runtime, report_status: ReportStatus) -> OpenFinder:
    """Opens the finder of a reader; only that takes PyTorch."""

    def opened(
        file: str, size: int, confidence: float
    ) -> AbstractContextManager[Finder]:
        from aidetector.adapters.inference.text import open_finder

        return open_finder(file, size, confidence, runtime, report_status)

    return opened


def _verification(
    config: Config,
    settings: DetectorConfig,
    media: EventMedia,
    embeddings: Embeddings,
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
    if questions := config.questions(settings):
        from aidetector.adapters.vlm import VlmValidator

        vlm = VlmValidator(questions, media)
    return VerificationPipeline(dino=dino, vlm=vlm)


@dataclass(frozen=True)
class _Run:
    """What the detectors of a run share."""

    config: Config
    config_directory: Path
    data_directory: Path
    report_status: ReportStatus
    view: LiveView | None
    # Per detector that finds objects, its settings with its model as a file here.
    yolo: Mapping[str, YoloConfig]
    embeddings: Embeddings
    runtime: Runtime
    following: Mapping[str, Following]
    streams: StreamPool
    wording: Wording
    resources: ExitStack


def _open_worker(run: _Run, name: str) -> DetectorWorker:
    config, settings, yolo = run.config, run.config.detectors[name], run.yolo.get(name)
    report_status = _reporter(run.report_status, name)
    source = build_source(
        config, name, run.config_directory, run.streams, report_status
    )
    run.resources.callback(source.close)
    detector: ObjectDetector | None = None
    labels: frozenset[str] = frozenset()
    followed: frozenset[str] = frozenset()
    policy = default_policy
    if yolo is not None:
        from aidetector.adapters.inference.yolo import open_detector

        opened = run.resources.enter_context(
            open_detector(
                yolo,
                tuple(settings.cameras),
                run.runtime,
                report_status,
                areas={
                    camera: watched.area
                    for camera, watched in settings.cameras.items()
                    if watched.area is not None
                },
                outlined=frozenset().union(
                    *(rules.labels for rules in config.individuals.values())
                ),
            )
        )
        detector = opened
        labels, followed = opened.labels, yolo.followed
        policy = _event_policy(yolo)
    media = EventMedia()
    verification = _verification(
        config, settings, media, run.embeddings, run.data_directory, labels - followed
    )
    destinations = build_destinations(
        config, name, run.data_directory, media, run.wording
    )
    following = run.following.get(name)
    pipeline = DetectionPipeline(
        detector,
        policy,
        report_status,
        _publisher(run.view, name, settings.detection.interval, following),
        # A live detector that delivers nothing, as one that only follows
        # individuals, keeps no pictures for events.
        assemble_events=bool(
            destinations or verification.enabled or isinstance(source, FileSource)
        ),
        compress_image=partial(encode_jpeg, quality=EVENT_FRAME_JPEG_QUALITY),
        followed=followed,
    )
    delivery = EventDelivery(
        name,
        destinations,
        Cooldown(0 if yolo is None else yolo.cooldown, policy),
        verification,
        report_status,
        following,
        settings.kind,
    )
    logger.info(
        "%s ready: %d camera(s), %.2fs sampling interval, object detection %s, "
        "validation %s; destinations: %s",
        name,
        len(settings.cameras),
        settings.detection.interval,
        "disabled" if yolo is None else "enabled",
        "enabled" if verification.enabled else "disabled",
        ", ".join(destination.name for destination in destinations) or "none",
    )
    return DetectorWorker(
        source, pipeline, delivery, name=name, report_status=report_status
    )


def run_application(
    config: Config,
    config_directory: Path,
    data_directory: Path,
    stop_requested: Event | None = None,
    report_status: ReportStatus = ignore_status,
    view: LiveView | None = None,
    outside: OutsideSystems | None = None,
    wording: Wording | None = None,
    prefer_tensorrt: bool = False,
) -> tuple[RunStats, ...]:
    """Run every detector until it ends. `view` shows live pictures, `outside`
    holds what other systems say and `wording` what messages to people do: they
    are for the application that started this detector."""
    for name, settings in config.detectors.items():
        log_detector_configuration(
            config, name, _addresses(config, settings, config_directory)
        )
    model_cache = data_directory / "models"
    yolo = {
        name: settings.yolo.model_copy(
            update={
                "model": resolve_model_path(
                    settings.yolo.model,
                    config_directory,
                    model_cache,
                    _reporter(report_status, name),
                )
            }
        )
        for name, settings in config.detectors.items()
        if settings.yolo is not None
    }
    embeddings: Embeddings = {}
    individuals = {
        kind: IdentityModels.resolve(
            config, rules, config_directory, model_cache, report_status, embeddings
        )
        for kind, rules in config.individuals.items()
    }
    _open_dino_models(config, config_directory, model_cache, embeddings, report_status)
    required = (
        *(
            ModelRequirements(one.model, one.imgsz, len(config.detectors[name].cameras))
            for name, one in yolo.items()
        ),
        *(needed for one in individuals.values() for needed in one.requirements()),
    )
    if individuals and outside is None:
        logger.info("Without the web application no other system names individuals")
    with ExitStack() as resources:
        models = PreparedModels(
            model_cache / "prepared", report_status, stop_requested, REF_NAME
        )
        resources.callback(models.close)
        runtime = resources.enter_context(
            inference_runtime(
                config.onnx, required, TYPE, models, report_status, prefer_tensorrt
            )
        )
        if runtime.tensorrt:
            _prepare_engines(config, yolo, individuals, runtime, report_status)
        following = open_following(
            individuals,
            config,
            data_directory,
            partial(_open_recognising, runtime),
            _finder_opener(runtime, report_status),
            outside,
            resources,
        )
        streams = StreamPool(report_status, view)
        run = _Run(
            config,
            config_directory,
            data_directory,
            report_status,
            view,
            yolo,
            embeddings,
            runtime,
            following,
            streams,
            wording or Wording(),
            resources,
        )
        workers = tuple(_open_worker(run, name) for name in config.detectors)
        if view is not None:
            view.give(streams.cameras)
        resources.enter_context(streams.open())
        report_status(StatusEvent("ready"))
        models.start()
        return run_detectors(
            workers,
            None if config.health is None else Healthcheck(config.health),
            stop_requested,
        )
