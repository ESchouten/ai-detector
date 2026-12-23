import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import replace
from functools import cache, partial
from importlib import import_module
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from aidetector.adapters.diagnostics import log_detector_configuration
from aidetector.adapters.dino import DinoValidator
from aidetector.adapters.exporters.disk import DiskExporter
from aidetector.adapters.exporters.telegram import TelegramExporter
from aidetector.adapters.exporters.webhook import WebhookExporter, phone_alarm
from aidetector.adapters.health import Healthcheck
from aidetector.adapters.individuals.embedding import EmbeddingModel, model_key
from aidetector.adapters.individuals.outside import OutsideSystems
from aidetector.adapters.individuals.readers import Finder
from aidetector.adapters.inference.model_assets import resolve_model_path
from aidetector.adapters.inference.onnx import ModelRequirements, inference_runtime
from aidetector.adapters.live_view import LiveView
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
from aidetector.configuration.detectors import DetectorConfig, YoloConfig
from aidetector.configuration.settings import CameraConfig, Config, OnnxConfig
from aidetector.domain.models import Observation
from aidetector.domain.policy import Cooldown, EventPolicy, ExportPolicy
from aidetector.following import (
    Embeddings,
    Followers,
    Following,
    IdentityModels,
    OpenFinder,
    follow,
    read_cameras,
)
from aidetector.runtime import DetectorWorker, RunStats, run_detectors
from aidetector.version import TYPE

if TYPE_CHECKING:
    from aidetector.adapters.inference.yolo import YoloDetector

logger = logging.getLogger(__name__)


def _reporter(report_status: ReportStatus, detector: str) -> ReportStatus:
    def report(event: StatusEvent) -> None:
        if event.kind in {"preparing", "preparation_failed"}:
            logger.log(
                logging.ERROR if event.kind == "preparation_failed" else logging.INFO,
                "%s: %s",
                detector,
                event.message,
            )
        report_status(replace(event, detector=detector))

    return report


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
    settings: DetectorConfig,
    directory: Path,
    streams: StreamPool,
    report_status: ReportStatus = ignore_status,
) -> FileSource | StreamSource:
    """The pictures of the detector's cameras: all of them live, or all files."""
    cameras = _addresses(config, settings, directory)
    detection = settings.detection
    whole = read_cameras(config, settings)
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
    config: Config, name: str, directory: Path, media: EventMedia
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
                TelegramExporter(settings, recipient, media),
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
    followers: Followers | None,
) -> PublishObservation:
    """Live pictures for viewers, and every track for recognising individuals."""
    show = view.observer(detector, interval, followers) if view is not None else None
    if followers is None and show is None:
        return ignore_observation

    def publish(camera: str, observation: Observation, original: Image | None) -> None:
        if followers is not None:
            followers.observe(camera, observation, original)
        if show is not None:
            show(camera, observation)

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


def _open_dino_models(
    config: Config,
    config_directory: Path,
    model_cache: Path,
    embeddings: Embeddings,
    report_status: ReportStatus,
) -> None:
    for rule in config.detectors.values():
        if rule.dino is None:
            continue
        key = (rule.dino.model, rule.dino.size)
        if key in embeddings:
            continue
        ort = import_module("onnxruntime.capi.onnxruntime_pybind11_state")

        try:
            path = resolve_model_path(
                rule.dino.model, config_directory, model_cache, report_status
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


def _finder_opener(**runtime: Any) -> OpenFinder:
    """Opens the finder of a reader; only that takes PyTorch."""

    def opened(
        file: str, size: int, confidence: float
    ) -> AbstractContextManager[Finder]:
        from aidetector.adapters.inference.text import open_finder

        return open_finder(file, size, confidence, **runtime)

    return opened


def _event_labels(settings: DetectorConfig, detector: "YoloDetector") -> frozenset[str]:
    """The classes a detector raises events for, which its local check judges."""
    if settings.dino is None or settings.yolo is None:
        return frozenset()
    names = frozenset(name for name, _ in detector.classes.values())
    return names - settings.yolo.followed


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


def run_application(
    config: Config,
    config_directory: Path,
    data_directory: Path,
    stop_requested: Event | None = None,
    report_status: ReportStatus = ignore_status,
    view: LiveView | None = None,
    outside: OutsideSystems | None = None,
    prefer_tensorrt: bool = False,
) -> tuple[RunStats, ...]:
    """Construct workers and own their shared captures, models and providers.
    `view` shows live pictures and `outside` holds what other systems say:
    both need the application that started this detector."""
    for name, settings in config.detectors.items():
        log_detector_configuration(
            config, name, _addresses(config, settings, config_directory)
        )
    model_cache = data_directory / "models"
    prepared = model_cache / "prepared"
    embeddings: Embeddings = {}
    individuals = {
        kind: IdentityModels.resolve(
            config, rules, config_directory, model_cache, report_status, embeddings
        )
        for kind, rules in config.individuals.items()
    }
    _open_dino_models(config, config_directory, model_cache, embeddings, report_status)
    models = (
        *(
            ModelRequirements(rule.yolo.model, rule.yolo.imgsz, len(rule.cameras))
            for rule in config.detectors.values()
            if rule.yolo is not None
        ),
        *(needed for one in individuals.values() for needed in one.requirements()),
    )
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
                prepared,
            )
        )
        engines = None
        if prefer_tensorrt and build_type == "cuda":
            from aidetector.adapters.inference.prepared_engines import (
                EnginePreparation,
            )

            engines = EnginePreparation(
                prepared,
                stop_requested,
                report_status,
            )
        if individuals and outside is None:
            logger.info("Without the web application no other system names individuals")
        find = _finder_opener(
            onnx=onnx,
            build_type=build_type,
            options=options,
            cache_directory=prepared,
            report_status=report_status,
            engines=engines,
        )
        following = [
            Following(kind, one, config, data_directory, find, outside, resources)
            for kind, one in individuals.items()
        ]
        streams = StreamPool(report_status, view)
        workers: list[DetectorWorker] = []
        for name, settings in config.detectors.items():
            logger.info(
                "Preparing %s: %d camera(s), %.2fs sampling interval, object detection %s",
                name,
                len(settings.cameras),
                settings.detection.interval,
                "enabled" if settings.yolo is not None else "disabled",
            )
            detector_status = _reporter(report_status, name)
            source = build_source(
                config, settings, config_directory, streams, report_status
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
                        message=f"Opening {name}…",
                    )
                )
                model_settings = settings.yolo.model_copy(
                    update={
                        "model": resolve_model_path(
                            settings.yolo.model,
                            config_directory,
                            model_cache,
                            detector_status,
                        )
                    }
                )
                detector = resources.enter_context(
                    open_detector(
                        model_settings,
                        onnx,
                        tuple(settings.cameras),
                        build_type,
                        options,
                        cache_directory=prepared,
                        report_status=detector_status,
                        engines=engines,
                        outlined=frozenset().union(
                            *(kind.register.labels for kind in following)
                        ),
                        areas={
                            camera: watched.area
                            for camera, watched in settings.cameras.items()
                            if watched.area is not None
                        },
                    )
                )
                event_labels = _event_labels(settings, detector)
                event_policy, class_policy = _event_policies(settings.yolo, detector)
            media = EventMedia()
            verification = _verification(
                config, settings, media, embeddings, data_directory, event_labels
            )
            follower, identifier = follow(following, settings)
            destinations = build_destinations(config, name, data_directory, media)
            # A live detector without destinations or validation (such as the
            # identities follower) has nothing to deliver, so do not retain full
            # frames in event windows for `yolo.time_max`.
            pipeline = DetectionPipeline(
                detector,
                event_policy,
                detector_status,
                _publisher(
                    view,
                    name,
                    settings.detection.interval,
                    follower,
                ),
                assemble_events=bool(
                    destinations
                    or verification.enabled
                    or isinstance(source, FileSource)
                ),
                compress_image=partial(encode_jpeg, quality=EVENT_FRAME_JPEG_QUALITY),
                followed=settings.yolo.followed if settings.yolo else frozenset(),
                class_policy=class_policy,
            )
            delivery = EventDelivery(
                name,
                destinations,
                Cooldown(
                    settings.yolo.cooldown if settings.yolo is not None else 0,
                    min_frames=event_policy.min_frames
                    if class_policy is None
                    else lambda name, policy=class_policy: policy(name).min_frames,
                ),
                verification,
                detector_status,
                identifier,
            )
            logger.info(
                "%s ready: validation %s; destinations: %s",
                name,
                "enabled" if verification.enabled else "disabled",
                ", ".join(destination.name for destination in delivery.destinations)
                or "none",
            )
            workers.append(
                DetectorWorker(
                    source,
                    pipeline,
                    delivery,
                    name=name,
                    report_status=detector_status,
                )
            )
        if view is not None:
            view.give(streams.cameras)
        resources.enter_context(streams.open())
        report_status(StatusEvent("ready"))
        if engines is not None:
            resources.enter_context(engines.running())
        return run_detectors(
            tuple(workers),
            None if config.health is None else Healthcheck(config.health),
            stop_requested,
        )
