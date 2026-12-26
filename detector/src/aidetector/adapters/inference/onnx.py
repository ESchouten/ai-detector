"""Choose what ONNX Runtime runs models on, and make every session use it."""

import faulthandler
import hashlib
import json
import logging
import os
import shutil
import sys
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from aidetector.adapters.inference.compiled_models import compiled, picture_heights
from aidetector.adapters.inference.prepared_models import PreparedModels
from aidetector.adapters.inference.provider_probe import probe_provider
from aidetector.adapters.inference.windows_ml import WEBGPU_PROVIDER, prepare_windows_ml
from aidetector.application.ports import ReportStatus, StatusEvent
from aidetector.configuration.settings import OnnxConfig

logger = logging.getLogger(__name__)
REGISTRATION_TRACE_DELAY = 150.0
# Only used when asked for. WebGPU is experimental. TensorRT builds an engine of the
# whole model in this process again at every start: over a minute for a model that
# recognises individuals, and more memory than a Jetson has beside its detectors.
ON_REQUEST = {WEBGPU_PROVIDER, "TensorrtExecutionProvider"}


@dataclass(frozen=True)
class ModelRequirements:
    """A model that will run, for how large pictures and how many at a time."""

    path: str
    image_size: int
    batch_size: int


@dataclass(frozen=True)
class ProviderSelection:
    names: tuple[str, ...]
    devices: tuple[Any, ...] = ()

    @property
    def half(self) -> bool:
        """Whether models for it are in half precision."""
        return self.names[0] not in {
            "CPUExecutionProvider",
            "OpenVINOExecutionProvider",
            "AzureExecutionProvider",
        }


def _register_windows_ml(
    resources: ExitStack, ort: Any, requested: str | None, report_status: ReportStatus
) -> dict[str, str]:
    logger.info("Initializing Windows ML runtime")
    report_status(StatusEvent("preparing", reason="checking_hardware"))
    libraries = prepare_windows_ml(requested)
    registered: dict[str, str] = {}
    failed = False
    for name, library_path in libraries.items():
        report_status(StatusEvent("preparing", reason="loading_hardware"))
        with ExitStack() as provider_resources:
            # A native DLL load has no cancellation API. Preserve evidence if it stalls.
            faulthandler.dump_traceback_later(REGISTRATION_TRACE_DELAY)
            try:
                if sys.platform == "win32":
                    provider_resources.enter_context(
                        os.add_dll_directory(str(Path(library_path).parent))
                    )
                logger.info(
                    "Registering Windows ML provider %s: %s", name, library_path
                )
                started = perf_counter()
                ort.register_execution_provider_library(name, library_path)
                logger.info(
                    "Windows ML provider %s registered in %.2fs",
                    name,
                    perf_counter() - started,
                )
            except Exception as error:
                # ONNX Runtime's own errors share no narrower base.
                if requested is not None:
                    raise
                logger.warning("Windows ML provider %s unavailable: %s", name, error)
                failed = True
                continue
            finally:
                faulthandler.cancel_dump_traceback_later()
            provider_resources.callback(ort.unregister_execution_provider_library, name)
            resources.enter_context(provider_resources.pop_all())
        registered[name] = library_path
    if failed and not registered:
        raise RuntimeError("No Windows ML execution provider could be prepared")
    logger.info("Registered Windows ML providers: %s", sorted(registered))
    return registered


def select_devices(devices: list[Any]) -> list[Any]:
    """Prefer GPUs to CPUs, with DirectML after vendor GPU providers."""
    selected: dict[str, Any] = {}
    for device in devices:
        if device.ep_name not in selected or str(device.device.type).endswith("GPU"):
            selected[device.ep_name] = device
    names = sorted(
        selected,
        key=lambda name: (
            str(selected[name].device.type).endswith("CPU"),
            name == "DmlExecutionProvider",
            name == "OpenVINOExecutionProvider",
            name,
        ),
    )
    return [selected[name] for name in names]


def select_providers(
    available: list[str], devices: list[Any], requested: str | None
) -> ProviderSelection:
    """Choose from installed providers and registered Windows ML devices."""
    if requested is not None:
        devices = [device for device in devices if device.ep_name == requested]
        if requested not in available and not devices:
            raise ValueError(f"Configured ONNX provider is unavailable: {requested}")
        available = [requested]
    else:
        available = [name for name in available if name not in ON_REQUEST]
        devices = [device for device in devices if device.ep_name not in ON_REQUEST]
    selected = select_devices(devices)
    names = [device.ep_name for device in selected] or available
    if "DmlExecutionProvider" in names:
        # DirectML shares a session only with CPU: it leads alone or is left out.
        if names[0] == "DmlExecutionProvider":
            cpu = {"DmlExecutionProvider", "CPUExecutionProvider"}
            names = [name for name in names if name in cpu]
        else:
            names = [name for name in names if name != "DmlExecutionProvider"]
        selected = [device for device in selected if device.ep_name in names]
    return ProviderSelection(tuple(names), tuple(selected))


def tensorrt_profiles(models: tuple[ModelRequirements, ...]) -> dict[str, str]:
    sizes = [model.image_size for model in models]
    batch = max(model.batch_size for model in models)
    min_size, max_size = min(sizes), max(sizes)
    # Stride-32 bounds covering 16:9, 4:3, portrait and panoramic rectangular
    # YOLO inputs; optimise for the common 16:9 letterbox height.
    min_side = min(min_size, max(32, (min_size // 4 // 32) * 32))
    opt_height = min(max_size, min(picture_heights(max_size)))
    return {
        "nv_profile_min_shapes": f"images:1x3x{min_side}x{min_side}",
        "nv_profile_opt_shapes": f"images:{batch}x3x{opt_height}x{max_size}",
        "nv_profile_max_shapes": f"images:{batch}x3x{max_size}x{max_size}",
    }


@contextmanager
def onnx_sessions(
    config: OnnxConfig,
    required: tuple[ModelRequirements, ...],
    build_type: str,
    models: PreparedModels,
    report_status: ReportStatus,
) -> Generator[bool]:
    """Open every ONNX model on the best hardware until this closes. Gives
    whether models for it are in half precision.

    A Windows ML accelerator that would compile a model at its first pictures
    waits for a compiled one, while DirectML runs instead.
    """
    import onnxruntime as ort

    with ExitStack() as resources:
        if build_type == "cuda":
            ort.preload_dlls(directory="")
        selection, directml, libraries = _providers(
            config, build_type, resources, ort, report_status
        )
        options = {
            device.ep_name: _device_options(device, required, models)
            for device in selection.devices
        }
        compilation = {
            "accelerators": [
                [device.ep_name, str(device.device.type), options[device.ep_name]]
                for device in selection.devices
            ],
            "libraries": libraries,
            "image_sizes": sorted({model.image_size for model in required}),
            "batch": max(model.batch_size for model in required),
        }
        _install_sessions(
            selection, directml, options, compilation, resources, ort, models
        )
        logger.info(
            "ONNX execution providers: %s; CPU worker spinning disabled",
            selection.names,
        )
        yield selection.half


def _providers(
    config: OnnxConfig,
    build_type: str,
    resources: ExitStack,
    ort: Any,
    report_status: ReportStatus,
) -> tuple[ProviderSelection, ProviderSelection | None, dict[str, str]]:
    """The providers to use, DirectML to use until they have a compiled model, and the libraries."""
    registered: dict[str, str] = {}
    available = ort.get_available_providers()
    logger.info("Built-in ONNX execution providers: %s", available)
    if (
        build_type == "windowsml"
        and "DmlExecutionProvider" in available
        and config.provider in {None, "DmlExecutionProvider"}
        and not probe_provider("DmlExecutionProvider")
    ):
        message = "DirectML could not start on this computer. See the provider probe diagnostics in the log."
        if config.provider is not None:
            raise RuntimeError(message)
        available = [name for name in available if name != "DmlExecutionProvider"]
        logger.warning(message)
        report_status(StatusEvent("notice", reason="no_directml"))
    if build_type == "windowsml" and config.winml and config.provider not in available:
        try:
            registered = _register_windows_ml(
                resources, ort, config.provider, report_status
            )
        except (OSError, RuntimeError):
            # Windows-managed acceleration is optional in automatic mode. This
            # boundary runs before model loading, so model/configuration errors
            # are never swallowed as a hardware fallback.
            if config.provider is not None:
                raise
            built_in_acceleration = any(
                name not in {"CPUExecutionProvider", "AzureExecutionProvider"}
                for name in available
            )
            logger.warning(
                "Windows ML providers could not be prepared; detection runs on %s",
                "DirectML" if built_in_acceleration else "the CPU",
                exc_info=True,
            )
            report_status(
                StatusEvent(
                    "notice",
                    reason="no_downloaded_acceleration"
                    if built_in_acceleration
                    else "no_acceleration",
                )
            )
            if not built_in_acceleration:
                return ProviderSelection(("CPUExecutionProvider",)), None, {}
    if build_type == "windowsml":
        available = sorted(
            available,
            key=lambda name: name in {"CPUExecutionProvider", "AzureExecutionProvider"},
        )
    device_providers = set(registered) | (
        set(available) - {"CPUExecutionProvider", "AzureExecutionProvider"}
        if build_type == "windowsml"
        else set()
    )
    devices = [
        device for device in ort.get_ep_devices() if device.ep_name in device_providers
    ]
    selection = select_providers(available, devices, config.provider)
    directml = None
    if config.provider is None and selection.names[0] in registered:
        built_in = select_providers(
            available,
            [device for device in devices if device.ep_name not in registered],
            None,
        )
        # Only a model prepared for both may start on one and move to the other.
        # DirectML also runs the FP32 model that OpenVINO needs.
        if built_in.names[0] == "DmlExecutionProvider":
            directml = built_in
    return selection, directml, registered


def _install_sessions(
    selection: ProviderSelection,
    directml: ProviderSelection | None,
    options: dict[str, dict[str, str]],
    compilation: dict[str, Any],
    resources: ExitStack,
    ort: Any,
    models: PreparedModels,
) -> None:
    # Ultralytics exposes neither session options nor Windows ML devices, so its
    # sessions are created through this factory until the runtime scope ends.
    original_session = ort.InferenceSession

    def session(path_or_bytes, sess_options=None, providers=None, **kwargs):
        if directml is None or isinstance(path_or_bytes, bytes):
            return create(path_or_bytes, selection, sess_options, kwargs)
        source = Path(path_or_bytes)
        folder = compiled(source, compilation, ort.__version__, models)
        if folder is None:
            return create(path_or_bytes, directml, sess_options, kwargs)
        model = folder / source.name
        try:
            # An accelerator that compiles nothing was tested with the model itself.
            return create(
                str(model if model.is_file() else source),
                selection,
                sess_options,
                kwargs,
            )
        except Exception as error:
            # ONNX Runtime's own errors share no narrower base.
            models.reject(folder, str(error))
        # The supplied options already name the accelerator's devices.
        return create(path_or_bytes, directml, None, kwargs)

    def create(path_or_bytes, selection, sess_options, kwargs):
        wanted = sess_options if sess_options is not None else ort.SessionOptions()
        # Camera capture and other detectors need the CPU while this session waits.
        wanted.add_session_config_entry("session.intra_op.allow_spinning", "0")
        wanted.add_session_config_entry("session.inter_op.allow_spinning", "0")
        # Planning a run's memory as one block keeps that block beside what the first
        # run took, twice as much, and is no faster. DirectML does not support it.
        wanted.enable_mem_pattern = False
        if "CUDAExecutionProvider" in selection.names:
            # Avoid retaining host staging arena slabs alongside GPU memory.
            wanted.enable_cpu_mem_arena = False
        if "DmlExecutionProvider" in selection.names:
            # Nor parallel execution.
            wanted.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if selection.devices:
            for device in selection.devices:
                wanted.add_provider_for_devices(
                    [device], options.get(device.ep_name, {})
                )
            return original_session(path_or_bytes, sess_options=wanted, **kwargs)
        return original_session(
            path_or_bytes,
            sess_options=wanted,
            providers=[
                (name, _provider_options(name, path_or_bytes, models.folder, ort))
                for name in selection.names
            ],
            **kwargs,
        )

    # Expose the unwrapped factory so callers that explicitly require CPU
    # execution (such as processor fallback) are not redirected back.
    wrapped: Any = session
    wrapped.__wrapped__ = original_session
    resources.callback(setattr, ort, "InferenceSession", original_session)
    ort.InferenceSession = session


def _device_options(
    device: Any, required: tuple[ModelRequirements, ...], models: PreparedModels
) -> dict[str, str]:
    if device.ep_name == "NvTensorRTRTXExecutionProvider":
        return tensorrt_profiles(required)
    if device.ep_name == "OpenVINOExecutionProvider":
        kind = "GPU" if str(device.device.type).endswith("GPU") else "CPU"
        models.folder.mkdir(parents=True, exist_ok=True)
        path = models.folder / f"openvino-{kind.lower()}.json"
        path.write_text(
            json.dumps({kind: {"INFERENCE_PRECISION_HINT": "f32"}}), encoding="utf-8"
        )
        return {"load_config": str(path)}
    return {}


def _provider_options(name: str, model: Any, cache: Path, ort: Any) -> dict[str, str]:
    if name == "CUDAExecutionProvider":
        # Avoid doubling arena allocations and exhaustive cuDNN workspace spikes.
        return {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
        }
    if name != "CoreMLExecutionProvider":
        return {}
    options = {
        "ModelFormat": "MLProgram",
        "SpecializationStrategy": "FastPrediction",
        "EnableOnSubgraphs": "1",
        "AllowLowPrecisionAccumulationOnGPU": "1",
    }
    if not isinstance(model, bytes):
        # Core ML compiles a model at every start, minutes for a large one,
        # unless it may keep what it compiled. Kept per model file and runtime:
        # Core ML would reuse it for another file at the same path.
        path = Path(model).resolve()
        with path.open("rb") as file:
            key = hashlib.file_digest(
                file, lambda: hashlib.sha256(ort.__version__.encode())
            ).hexdigest()
        folder = cache / "core-ml" / hashlib.sha256(str(path).encode()).hexdigest()
        directory = folder / key
        # A compiled copy is gigabytes for a large model; one for the file's
        # earlier contents or another runtime is not used again.
        for old in folder.glob("*"):
            if old != directory:
                # One that cannot be removed now is tried again at the next start.
                shutil.rmtree(old, ignore_errors=True)
        if not directory.is_dir() or not any(directory.iterdir()):
            logger.info(
                "Core ML is compiling %s; the first start can take a few minutes",
                path.name,
            )
        directory.mkdir(parents=True, exist_ok=True)
        options["ModelCacheDirectory"] = str(directory)
    return options
