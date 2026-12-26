"""Put a run together out of its settings, and own what its detectors share."""

import gc
import logging
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path
from threading import BoundedSemaphore, Event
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
from aidetector.adapters.inference import runtime as inference_mod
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
from aidetector.domain.models import CompressImage, Observation, Pixels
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
from aidetector.individuals.scoring import QUERY_PICTURES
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


def _resolve_dino_paths(
    config: Config,
    config_directory: Path,
    model_cache: Path,
    report_status: ReportStatus,
) -> dict[tuple[str, int], str | None]:
    """Resolve local check model files before opening or preparing engines."""
    resolved: dict[tuple[str, int], str | None] = {}
    for settings in config.detectors.values():
        if settings.dino is None:
            continue
        key = (settings.dino.model, settings.dino.size)
        if key in resolved:
            continue
        try:
            resolved[key] = resolve_model_path(
                settings.dino.model, config_directory, model_cache, report_status
            )
        except (OSError, ValueError, RuntimeError) as error:
            logger.warning(
                "DINO could not start (%s: %s). Continuing with the configured detection rules.",
                type(error).__name__,
                error,
            )
            resolved[key] = None
    return resolved


def _open_embedding(
    runtime: Runtime,
    resources: ExitStack,
    report_status: ReportStatus,
    path: str,
    size: int | None,
    max_batch: int,
    *,
    accelerator: bool,
) -> EmbeddingModel:
    """Open an ONNX embedding model on TensorRT when prepared, else on ONNX Runtime."""
    key = model_key(path)
    if runtime.tensorrt:
        from aidetector.adapters.inference.tensorrt import open_onnx_engine

        session = open_onnx_engine(path, size, max_batch, runtime, report_status)
        if session is not None:
            model = EmbeddingModel(path, key, size, session=session)
            resources.callback(model.close)
            return model
    if accelerator:
        lighter = runtime.half and runtime.checkpoints != "core-ml"
        file = half_precision(path, runtime.models) if lighter else path
        model = EmbeddingModel(file, key, size)
    else:
        model = EmbeddingModel(path, key, size, processor=True)
    resources.callback(model.close)
    return model


def _open_likeness(
    runtime: Runtime,
    embeddings: Embeddings,
    resources: ExitStack,
    report_status: ReportStatus,
    path: str,
    size: int | None,
) -> EmbeddingModel:
    """Shared likeness model (deduplicated by resolved file and size)."""
    cache_key = (path, size)
    cached = embeddings.get(cache_key)
    if cached is not None:
        return cached
    model = _open_embedding(
        runtime, resources, report_status, path, size, 1, accelerator=False
    )
    embeddings[cache_key] = model
    return model


def _open_dino_models(
    dino_paths: Mapping[tuple[str, int], str | None],
    runtime: Runtime,
    embeddings: Embeddings,
    resources: ExitStack,
    report_status: ReportStatus,
) -> Embeddings:
    """Open the models of the local checks. A detector goes on without one that
    does not open."""
    opened: Embeddings = {}
    for (spec, size), path in dino_paths.items():
        if path is None:
            opened[spec, size] = None
            continue
        cache_key = (path, size)
        if cache_key in embeddings:
            opened[spec, size] = embeddings[cache_key]
            continue
        try:
            model = _open_embedding(
                runtime, resources, report_status, path, size, 4, accelerator=False
            )
            embeddings[cache_key] = model
            opened[spec, size] = model
        except (OSError, ValueError, RuntimeError) as error:
            logger.warning(
                "DINO could not start (%s: %s). Continuing with the configured detection rules.",
                type(error).__name__,
                error,
            )
            embeddings[cache_key] = None
            opened[spec, size] = None
    return opened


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


def _open_recognising(
    runtime: Runtime,
    resources: ExitStack,
    report_status: ReportStatus,
    path: str,
) -> EmbeddingModel:
    """The model that recognises individuals: on TensorRT when prepared, else
    in half precision on ONNX Runtime where the models that detect are too.
    What it sees stays named after the original."""
    return _open_embedding(
        runtime,
        resources,
        report_status,
        path,
        None,
        QUERY_PICTURES,
        accelerator=True,
    )


def _onnx_engine_targets(
    individuals: Mapping[str, IdentityModels],
    dino_paths: Mapping[tuple[str, int], str | None],
) -> list[tuple[str, int | None, int]]:
    targets: dict[tuple[str, int | None], int] = {}
    for one in individuals.values():
        if one.recognising is not None:
            targets[one.recognising, None] = max(
                targets.get((one.recognising, None), 0), QUERY_PICTURES
            )
        targets[one.likeness_path, one.likeness_size] = max(
            targets.get((one.likeness_path, one.likeness_size), 0), 1
        )
    for (_, size), path in dino_paths.items():
        if path is not None:
            targets[path, size] = max(targets.get((path, size), 0), 4)
    return [(path, size, batch) for (path, size), batch in targets.items()]


def _prepare_engines(
    config: Config,
    yolo: Mapping[str, YoloConfig],
    individuals: Mapping[str, IdentityModels],
    dino_paths: Mapping[tuple[str, int], str | None],
    runtime: Runtime,
    report_status: ReportStatus,
) -> set[str]:
    """Every engine before a model opens: on a Jetson the open models would take
    the memory that building one needs. Returns ONNX paths that already have a
    prepared TensorRT engine so ONNX Runtime CUDA need not be loaded for them."""
    from aidetector.adapters.inference.tensorrt import (
        prepare_engine,
        prepare_onnx_engine,
    )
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
    return {
        path
        for path, size, batch in _onnx_engine_targets(individuals, dino_paths)
        if prepare_onnx_engine(path, size, batch, runtime, report_status) is not None
    }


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
    compress_image: CompressImage
    wording: Wording
    resources: ExitStack


def _compressor(resources: ExitStack) -> CompressImage:
    """Compresses the kept pictures of events beside detection, which waits while
    eight are not done: one of 2560 wide takes 11 MB until it is."""
    pool = resources.enter_context(ThreadPoolExecutor(2, "pictures"))
    room = BoundedSemaphore(8)

    def compress(image: Pixels) -> Callable[[], bytes]:
        room.acquire()
        jpeg = pool.submit(encode_jpeg, image, EVENT_FRAME_JPEG_QUALITY)
        jpeg.add_done_callback(lambda _: room.release())
        return jpeg.result

    return compress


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
                kinds=[rules.labels for rules in config.individuals.values()],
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
        compress_image=run.compress_image,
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
    individuals = {
        kind: IdentityModels.resolve(
            config, rules, config_directory, model_cache, report_status
        )
        for kind, rules in config.individuals.items()
    }
    dino_paths = _resolve_dino_paths(
        config, config_directory, model_cache, report_status
    )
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
        prepared_onnx: set[str] = set()
        if (
            prefer_tensorrt
            and TYPE == "cuda"
            and required
            and inference_mod.nvidia_gpu()
        ):
            from aidetector.adapters.inference.tensorrt import reset_workspace

            resources.callback(reset_workspace)
            pre_runtime = Runtime(
                "torch", True, config.onnx.opset, models, tensorrt=True
            )
            prepared_onnx = _prepare_engines(
                config, yolo, individuals, dino_paths, pre_runtime, report_status
            )
        runtime_required = tuple(
            model for model in required if model.path not in prepared_onnx
        )
        runtime = resources.enter_context(
            inference_runtime(
                config.onnx,
                runtime_required,
                TYPE,
                models,
                report_status,
                prefer_tensorrt,
            )
        )
        embeddings: Embeddings = {}
        following = open_following(
            individuals,
            config,
            data_directory,
            partial(_open_recognising, runtime, resources, report_status),
            partial(_open_likeness, runtime, embeddings, resources, report_status),
            _finder_opener(runtime, report_status),
            outside,
            resources,
        )
        dino_models = _open_dino_models(
            dino_paths, runtime, embeddings, resources, report_status
        )
        streams = StreamPool(report_status, view)
        run = _Run(
            config,
            config_directory,
            data_directory,
            report_status,
            view,
            yolo,
            dino_models,
            runtime,
            following,
            streams,
            _compressor(resources),
            wording or Wording(),
            resources,
        )
        workers = tuple(_open_worker(run, name) for name in config.detectors)
        gc.collect()
        if runtime.checkpoints == "torch":
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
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
