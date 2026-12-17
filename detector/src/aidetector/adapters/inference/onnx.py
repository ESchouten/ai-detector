"""Process-scoped inference setup and isolated third-party compatibility hooks."""

import faulthandler
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from importlib import import_module, util
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit

from aidetector.adapters.inference.compiled_models import Accelerator, CompiledModels
from aidetector.adapters.inference.provider_probe import probe_provider
from aidetector.adapters.inference.windows_ml import WEBGPU_PROVIDER, prepare_windows_ml
from aidetector.application.ports import ReportStatus, StatusEvent, ignore_status
from aidetector.configuration import OnnxConfig

logger = logging.getLogger(__name__)
REGISTRATION_TRACE_DELAY = 150.0


@dataclass(frozen=True)
class InferenceOptions:
    """Prepared inference options; Core ML applies only to .pt checkpoints."""

    half: bool = False
    rectangular: bool = True
    core_ml: bool = False


@dataclass(frozen=True)
class ModelRequirements:
    """Model format and dimensions needed to prepare execution providers."""

    path: str
    image_size: int
    batch_size: int


@dataclass(frozen=True)
class ProviderSelection:
    names: tuple[str, ...]
    devices: tuple[Any, ...] = ()

    @property
    def inference_options(self) -> InferenceOptions:
        first = self.names[0]
        return InferenceOptions(
            half=first
            not in {
                "CPUExecutionProvider",
                "OpenVINOExecutionProvider",
                "AzureExecutionProvider",
            },
            rectangular=first != "NvTensorRTRTXExecutionProvider",
        )


def _set_environment(resources: ExitStack, name: str, value: str) -> None:
    previous = os.environ.get(name)

    def restore() -> None:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous

    resources.callback(restore)
    os.environ[name] = value


def _cuda_libraries(resources: ExitStack) -> None:
    if sys.platform != "win32":
        return
    directories: set[Path] = set()
    for package in (
        "nvidia.cuda_nvrtc",
        "nvidia.cuda_runtime",
        "nvidia.cufft",
        "nvidia.curand",
        "nvidia.cudnn",
        "tensorrt",
        "tensorrt_bindings",
        "tensorrt_libs",
        "tensorrt_cu12_bindings",
        "tensorrt_cu12_libs",
    ):
        try:
            spec = util.find_spec(package)
        except ModuleNotFoundError:
            continue
        if spec is None or spec.submodule_search_locations is None:
            continue
        for location in spec.submodule_search_locations:
            root = Path(location)
            directories.update(path.parent for path in root.glob("**/*.dll"))
    for directory in sorted(directories):
        resources.enter_context(os.add_dll_directory(str(directory)))
    if directories:
        _set_environment(
            resources,
            "PATH",
            os.pathsep.join(
                [
                    *(str(path) for path in sorted(directories)),
                    os.environ.get("PATH", ""),
                ]
            ),
        )


def _register_windows_ml(
    resources: ExitStack, ort: Any, requested: str | None, report_status: ReportStatus
) -> dict[str, str]:
    registration_error = import_module(
        "onnxruntime.capi.onnxruntime_pybind11_state"
    ).Fail
    logger.info("Initializing Windows ML runtime")
    report_status(
        StatusEvent(
            "preparing",
            message="Checking hardware acceleration… First use may download additional components.",
        )
    )
    libraries = prepare_windows_ml(requested)
    registered: dict[str, str] = {}
    failed = False
    for name, library_path in libraries.items():
        report_status(
            StatusEvent(
                "preparing",
                message="Loading hardware acceleration…",
            )
        )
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
            except (OSError, RuntimeError, registration_error) as error:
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
        available = [name for name in available if name != WEBGPU_PROVIDER]
        devices = [device for device in devices if device.ep_name != WEBGPU_PROVIDER]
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
    return {
        "nv_profile_min_shapes": f"images:1x3x{min(sizes)}x{min(sizes)}",
        "nv_profile_opt_shapes": f"images:{batch}x3x{max(sizes)}x{max(sizes)}",
        "nv_profile_max_shapes": f"images:{batch}x3x{max(sizes)}x{max(sizes)}",
    }


def _model_suffix(model: str) -> str:
    url = urlsplit(model)
    path = url.path if url.scheme in {"http", "https"} else model
    return Path(path).suffix


@contextmanager
def inference_runtime(
    config: OnnxConfig,
    models: tuple[ModelRequirements, ...],
    build_type: str,
    report_status: ReportStatus = ignore_status,
    cache: Path | None = None,
) -> Generator[InferenceOptions]:
    """Keep provider libraries, session hooks and environment in one cleanup scope.

    With a cache, a Windows ML accelerator that would compile at the first
    inference waits for a compiled model while DirectML runs instead.
    """
    with ExitStack() as resources:
        # Installed dependencies belong to the distribution, never to an
        # inference library's opportunistic pip-install path.
        _set_environment(resources, "ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")
        _set_environment(resources, "YOLO_AUTOINSTALL", "false")
        uses_cuda = build_type == "cuda"
        if uses_cuda:
            _cuda_libraries(resources)
        if not models:
            yield InferenceOptions()
            return
        if uses_cuda and all(_model_suffix(model.path) != ".onnx" for model in models):
            yield InferenceOptions(half=True)
            return

        # A Mac runs checkpoints through Core ML, on the processor and the
        # Neural Engine, unless an ONNX provider is chosen for everything.
        core_ml = sys.platform == "darwin" and config.provider is None
        onnx_models = tuple(
            model
            for model in models
            if not (core_ml and _model_suffix(model.path) == ".pt")
        )
        if not onnx_models:
            yield InferenceOptions(core_ml=True)
            return

        import onnxruntime as ort

        # The ONNX Runtime 1.20 of the nvidia-cuda12 runtime cannot preload; it
        # finds the libraries _cuda_libraries put on the search path.
        if uses_cuda and hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")

        providers, directml, libraries = _providers(
            config, build_type, resources, ort, report_status
        )
        profiles = tensorrt_profiles(onnx_models)
        scratch = Path(
            resources.enter_context(
                tempfile.TemporaryDirectory(prefix="aidetector-ort-")
            )
        )
        compiled = None
        if directml is not None and cache is not None:
            compiled = CompiledModels(
                cache / "compiled",
                tuple(
                    Accelerator(
                        device.ep_name,
                        str(device.device.type),
                        _device_options(profiles, device, scratch),
                    )
                    for device in providers.devices
                ),
                libraries,
                ort.__version__,
                tuple(sorted({model.image_size for model in onnx_models})),
                max(model.batch_size for model in onnx_models),
                report_status,
            )
            resources.callback(compiled.close)
        _install_sessions(
            profiles, scratch, resources, ort, providers, directml, compiled, cache
        )
        logger.info(
            "ONNX execution providers: %s; CPU worker spinning disabled",
            providers.names,
        )
        yield replace(providers.inference_options, core_ml=core_ml)


def _providers(
    config: OnnxConfig,
    build_type: str,
    resources: ExitStack,
    ort: Any,
    report_status: ReportStatus = ignore_status,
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
        report_status(StatusEvent("notice", message=message))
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
            message = (
                "Windows ML providers could not be prepared. Detection will use built-in hardware acceleration."
                if built_in_acceleration
                else "Hardware acceleration could not be prepared. Detection will use the CPU."
            )
            logger.warning(message, exc_info=True)
            report_status(StatusEvent("notice", message=message))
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
    # Only ONNX Runtime 1.22 and later list devices.
    devices = (
        [
            device
            for device in ort.get_ep_devices()
            if device.ep_name in device_providers
        ]
        if device_providers
        else []
    )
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
        if (
            built_in.names[0] == "DmlExecutionProvider"
            and built_in.inference_options.rectangular
            == selection.inference_options.rectangular
        ):
            directml = built_in
    return selection, directml, registered


def _install_sessions(
    profiles: dict[str, str],
    scratch: Path,
    resources: ExitStack,
    ort: Any,
    selection: ProviderSelection,
    directml: ProviderSelection | None,
    compiled: CompiledModels | None,
    cache: Path | None,
) -> None:
    # Ultralytics exposes neither session options nor Windows ML devices, so its
    # sessions are created through this factory until the runtime scope ends.
    original_session = ort.InferenceSession
    errors = _session_errors() if compiled is not None else ()

    def session(path_or_bytes, sess_options=None, providers=None, **kwargs):
        if compiled is None or directml is None or isinstance(path_or_bytes, bytes):
            return create(path_or_bytes, selection, sess_options, kwargs)
        source = Path(path_or_bytes)
        model = compiled.model(source)
        if model is None:
            return create(path_or_bytes, directml, sess_options, kwargs)
        try:
            return create(str(model), selection, sess_options, kwargs)
        except errors as error:
            logger.warning(
                "Windows ML model could not be opened; using DirectML: %s", error
            )
            compiled.reject(source, str(error))
        # The supplied options already name the accelerator's devices.
        return create(path_or_bytes, directml, None, kwargs)

    def create(path_or_bytes, selection, sess_options, kwargs):
        options = sess_options if sess_options is not None else ort.SessionOptions()
        # Camera capture and other detectors need the CPU while this session waits.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if "DmlExecutionProvider" in selection.names:
            # DirectML does not support memory patterns or parallel execution.
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if selection.devices:
            for device in selection.devices:
                options.add_provider_for_devices(
                    [device], _device_options(profiles, device, scratch)
                )
            return original_session(path_or_bytes, sess_options=options, **kwargs)
        return original_session(
            path_or_bytes,
            sess_options=options,
            providers=[
                (name, _provider_options(name, path_or_bytes, cache, ort))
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


def _session_errors() -> tuple[type[BaseException], ...]:
    # ONNX Runtime's native errors share no base class narrower than Exception.
    state = import_module("onnxruntime.capi.onnxruntime_pybind11_state")
    return (
        OSError,
        RuntimeError,
        state.Fail,
        state.EPFail,
        state.InvalidGraph,
        state.InvalidProtobuf,
        state.NoSuchFile,
        state.RuntimeException,
    )


def _device_options(
    profiles: dict[str, str], device: Any, scratch: Path
) -> dict[str, str]:
    if device.ep_name == "NvTensorRTRTXExecutionProvider":
        return profiles
    if device.ep_name == "OpenVINOExecutionProvider":
        kind = "GPU" if str(device.device.type).endswith("GPU") else "CPU"
        path = scratch / f"openvino-{kind.lower()}.json"
        path.write_text(
            json.dumps({kind: {"INFERENCE_PRECISION_HINT": "f32"}}),
            encoding="utf-8",
        )
        return {"load_config": str(path)}
    return {}


def _provider_options(
    name: str, model: Any, cache: Path | None, ort: Any
) -> dict[str, str]:
    if name == "TensorrtExecutionProvider":
        opts: dict[str, str] = {"trt_fp16_enable": "1"}
        if cache is not None:
            trt_cache = cache / "ort-trt"
            trt_cache.mkdir(parents=True, exist_ok=True)
            opts["trt_engine_cache_enable"] = "1"
            opts["trt_engine_cache_path"] = str(trt_cache)
        return opts
    if name != "CoreMLExecutionProvider":
        return {}
    options = {
        "ModelFormat": "MLProgram",
        "SpecializationStrategy": "FastPrediction",
        "EnableOnSubgraphs": "1",
        "AllowLowPrecisionAccumulationOnGPU": "1",
    }
    if cache is not None and not isinstance(model, bytes):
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
