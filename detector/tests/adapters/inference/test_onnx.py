import faulthandler
import json
import logging
import os
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
import torch
from onnxruntime.capi.onnxruntime_pybind11_state import Fail, InvalidProtobuf

from aidetector.adapters.inference.onnx import (
    REGISTRATION_TRACE_DELAY,
    ModelRequirements,
    select_devices,
    select_providers,
    tensorrt_profiles,
)
from aidetector.adapters.inference.prepared_models import PreparedModels
from aidetector.adapters.inference.runtime import inference_runtime
from aidetector.configuration.settings import OnnxConfig
from tests.support.onnx_model import write_detection_model

ONNX_MODELS = (ModelRequirements("model.onnx", image_size=640, batch_size=1),)


@pytest.fixture
def windows_ml(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "aidetector.adapters.inference.onnx.probe_provider", lambda name: True
    )
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    state = SimpleNamespace(libraries={}, lifecycle=[], watchdog=[])
    monkeypatch.setattr(
        faulthandler,
        "dump_traceback_later",
        lambda seconds: state.watchdog.append(seconds),
    )
    monkeypatch.setattr(
        faulthandler,
        "cancel_dump_traceback_later",
        lambda: state.watchdog.append("cancel"),
    )

    def prepare(requested):
        return {
            name: str(tmp_path / path)
            for name, path in state.libraries.items()
            if requested is None or name == requested
        }

    monkeypatch.setattr(
        "aidetector.adapters.inference.onnx.prepare_windows_ml", prepare
    )
    return state


@pytest.fixture
def unavailable_windows_ml(monkeypatch):
    def prepare(requested):
        raise OSError("Windows acceleration package is unavailable offline")

    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(
        "aidetector.adapters.inference.onnx.prepare_windows_ml", prepare
    )


@pytest.fixture
def nvidia_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


@pytest.fixture
def cpu_provider_only(monkeypatch):
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )


def test_optional_windows_provider_failure_falls_back_to_real_cpu_inference(
    tmp_path, unavailable_windows_ml, prepared
):
    path = tmp_path / "model.onnx"
    write_detection_model(path)
    notices = []
    with inference_runtime(
        OnnxConfig(), ONNX_MODELS, "windowsml", prepared, notices.append
    ) as options:
        assert options.half is False
        session = ort.InferenceSession(str(path))
        assert session.get_providers() == ["CPUExecutionProvider"]
        outputs = session.run(
            None, {"images": np.zeros((1, 3, 64, 64), dtype=np.float32)}
        )
        assert outputs[0].shape == (1, 1, 6)
    assert [event.kind for event in notices] == ["preparing", "notice"]
    assert notices[-1].reason == "no_acceleration"


def test_explicit_cpu_selection_skips_unavailable_windows_acceleration(
    unavailable_windows_ml,
    prepared,
):
    notices = []
    with inference_runtime(
        OnnxConfig(provider="CPUExecutionProvider"),
        ONNX_MODELS,
        "windowsml",
        prepared,
        notices.append,
    ) as options:
        assert options.half is False
    assert notices == []


@pytest.mark.parametrize("supplied_options", [False, True])
def test_real_sessions_disable_idle_spinning_and_preserve_caller_options(
    tmp_path, supplied_options, prepared
):
    path = tmp_path / "model.onnx"
    write_detection_model(path)
    supplied = ort.SessionOptions() if supplied_options else None
    if supplied is not None:
        supplied.intra_op_num_threads = 2
        supplied.logid = "caller-options"
    with inference_runtime(
        OnnxConfig(provider="CPUExecutionProvider"), ONNX_MODELS, "default", prepared
    ):
        session = ort.InferenceSession(str(path), sess_options=supplied)
        options = session.get_session_options()
        assert (
            options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
        )
        assert (
            options.get_session_config_entry("session.inter_op.allow_spinning") == "0"
        )
        assert not options.enable_mem_pattern
        if supplied_options:
            assert options.intra_op_num_threads == 2
            assert options.logid == "caller-options"
        images = np.zeros((2, 3, 64, 64), dtype=np.float32)
        output = session.run(None, {"images": images})[0]
        np.testing.assert_allclose(output[:, 0, :], [[10, 10, 40, 50, 0.9, 0]] * 2)


def test_explicit_accelerator_does_not_silently_fall_back(
    unavailable_windows_ml, prepared
):
    with (
        pytest.raises(OSError, match="unavailable offline"),
        inference_runtime(
            OnnxConfig(provider="OpenVINOExecutionProvider"),
            ONNX_MODELS,
            "windowsml",
            prepared,
        ),
    ):
        pytest.fail("An explicitly requested provider must remain a visible failure")


def test_invalid_model_is_not_treated_as_an_optional_acceleration_failure(
    tmp_path, unavailable_windows_ml, prepared
):
    path = tmp_path / "broken.onnx"
    path.write_text("not an ONNX model")
    with inference_runtime(OnnxConfig(), ONNX_MODELS, "windowsml", prepared):
        with pytest.raises(InvalidProtobuf):
            ort.InferenceSession(str(path))


def test_explicit_provider_filters_out_other_registered_devices():
    gpu = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider", device=SimpleNamespace(type="GPU")
    )
    selection = select_providers(
        ["CPUExecutionProvider"], [gpu], "CPUExecutionProvider"
    )
    assert selection.names == ("CPUExecutionProvider",)
    assert selection.devices == ()
    assert selection.half is False


def test_registered_devices_define_provider_order_and_inference_options():
    openvino = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider", device=SimpleNamespace(type="GPU")
    )
    tensorrt = SimpleNamespace(
        ep_name="NvTensorRTRTXExecutionProvider", device=SimpleNamespace(type="GPU")
    )
    selection = select_providers(["CPUExecutionProvider"], [openvino, tensorrt], None)
    assert selection.names == (
        "NvTensorRTRTXExecutionProvider",
        "OpenVINOExecutionProvider",
    )
    assert selection.half is True


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0)])
@pytest.mark.parametrize("openvino_device", ["GPU", "CPU"])
def test_automatic_selection_excludes_webgpu_and_keeps_vendor_acceleration(
    order, openvino_device
):
    devices = [
        SimpleNamespace(ep_name=name, device=SimpleNamespace(type=kind))
        for name, kind in [
            ("NvTensorRTRTXExecutionProvider", "GPU"),
            ("OpenVINOExecutionProvider", openvino_device),
            ("WebGpuExecutionProvider", "GPU"),
            ("DmlExecutionProvider", "GPU"),
        ]
    ]
    selection = select_providers(
        ["CPUExecutionProvider"], [devices[i] for i in order], None
    )
    expected = [devices[0], devices[1]]
    assert selection.devices == tuple(expected)
    assert selection.names == tuple(device.ep_name for device in expected)


@pytest.mark.parametrize("requested", [None, "TensorrtExecutionProvider"])
def test_tensorrt_in_onnx_runtime_builds_no_engine_at_every_start_unless_asked(
    requested,
):
    available = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    names = select_providers(available, [], requested).names
    assert names == ((requested,) if requested else tuple(available[1:]))


@pytest.mark.parametrize("explicit", [False, True])
def test_webgpu_requires_an_explicit_request_even_when_it_is_the_only_accelerator(
    explicit,
):
    device = SimpleNamespace(
        ep_name="WebGpuExecutionProvider", device=SimpleNamespace(type="GPU")
    )
    selection = select_providers(
        [device.ep_name, "CPUExecutionProvider"],
        [device],
        device.ep_name if explicit else None,
    )
    assert selection.names == (
        (device.ep_name,) if explicit else ("CPUExecutionProvider",)
    )
    assert selection.devices == ((device,) if explicit else ())
    assert selection.half is explicit


@pytest.mark.parametrize(
    "other",
    ["WebGpuExecutionProvider", "OpenVINOExecutionProvider", "QNNExecutionProvider"],
)
@pytest.mark.parametrize("has_devices", [False, True])
def test_directml_sessions_exclude_other_accelerators(other, has_devices):
    devices = [
        SimpleNamespace(ep_name=name, device=SimpleNamespace(type="GPU"))
        for name in ["DmlExecutionProvider", other]
    ]
    selection = select_providers(
        ["DmlExecutionProvider", other, "CPUExecutionProvider"],
        devices if has_devices else [],
        None,
    )
    if other != "WebGpuExecutionProvider" and has_devices:
        assert selection.names == (other,)
        assert selection.devices == (devices[1],)
    else:
        assert selection.names == (
            ("DmlExecutionProvider",)
            if has_devices
            else ("DmlExecutionProvider", "CPUExecutionProvider")
        )
        assert selection.devices == ((devices[0],) if has_devices else ())


def test_directml_uses_standard_cpu_fallback_instead_of_another_provider_cpu_device():
    dml = SimpleNamespace(
        ep_name="DmlExecutionProvider", device=SimpleNamespace(type="GPU")
    )
    openvino = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider", device=SimpleNamespace(type="CPU")
    )
    selection = select_providers(
        ["DmlExecutionProvider", "CPUExecutionProvider"], [openvino, dml], None
    )
    assert selection.names == ("DmlExecutionProvider",)
    assert selection.devices == (dml,)


@pytest.mark.parametrize("failure", [None, "preparation", "registration"])
@pytest.mark.parametrize("has_device", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_builtin_directml_survives_optional_windows_ml_failure(
    monkeypatch, windows_ml, caplog, failure, has_device, explicit, prepared
):
    import logging
    import sys

    import onnxruntime as real_ort
    from onnxruntime.capi.onnxruntime_pybind11_state import Fail

    sessions, device_options, reports, preparations = [], [], [], []
    device = SimpleNamespace(
        ep_name="DmlExecutionProvider", device=SimpleNamespace(type="GPU")
    )

    class SessionOptions(real_ort.SessionOptions):
        def add_provider_for_devices(self, devices, settings):
            device_options.append((devices, settings))

    def session(path, **kwargs):
        sessions.append(kwargs)
        return "DirectML session"

    def prepare(requested):
        assert requested is None
        preparations.append(requested)
        if failure == "preparation":
            raise OSError("Optional Windows ML provider unavailable")
        if failure == "registration":
            return {"WebGpuExecutionProvider": "onnxruntime_providers_webgpu.dll"}
        return {}

    def register(name, path):
        raise Fail(f'Error loading "{path}" which is missing. (Error 126)')

    ort = SimpleNamespace(
        SessionOptions=SessionOptions,
        ExecutionMode=real_ort.ExecutionMode,
        InferenceSession=session,
        get_available_providers=lambda: [
            "CPUExecutionProvider",
            "DmlExecutionProvider",
        ],
        get_ep_devices=lambda: [device] if has_device else [],
        register_execution_provider_library=register,
    )
    monkeypatch.setattr(
        "aidetector.adapters.inference.onnx.prepare_windows_ml", prepare
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    caplog.set_level(logging.INFO)
    supplied = SessionOptions()
    supplied.enable_mem_pattern = True
    supplied.execution_mode = real_ort.ExecutionMode.ORT_PARALLEL
    with inference_runtime(
        OnnxConfig(provider="DmlExecutionProvider" if explicit else None),
        ONNX_MODELS,
        "windowsml",
        prepared,
        reports.append,
    ) as options:
        assert options.half is True
        assert (
            ort.InferenceSession("model.onnx", sess_options=supplied)
            == "DirectML session"
        )
        assert supplied.enable_mem_pattern is False
        assert supplied.execution_mode == real_ort.ExecutionMode.ORT_SEQUENTIAL
        if has_device:
            assert device_options == [([device], {})]
            assert "providers" not in sessions[0]
        else:
            assert sessions[0]["providers"] == [
                ("DmlExecutionProvider", {}),
            ] + ([] if explicit else [("CPUExecutionProvider", {})])
    assert "Built-in ONNX execution providers" in caplog.text
    notices = [report for report in reports if report.kind == "notice"]
    assert preparations == ([] if explicit else [None])
    assert len(notices) == int(failure is not None and not explicit)
    if notices:
        assert notices[0].reason == "no_downloaded_acceleration"


@pytest.mark.parametrize("explicit", [False, True])
def test_unusable_builtin_directml_is_probed_before_entering_the_inference_process(
    tmp_path, monkeypatch, windows_ml, explicit, prepared
):
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "aidetector.adapters.inference.onnx.probe_provider", lambda name: False
    )
    path = tmp_path / "model.onnx"
    write_detection_model(path)
    notices = []
    runtime = inference_runtime(
        OnnxConfig(provider="DmlExecutionProvider" if explicit else None),
        ONNX_MODELS,
        "windowsml",
        prepared,
        notices.append,
    )
    if explicit:
        with pytest.raises(RuntimeError, match="DirectML could not start"), runtime:
            pytest.fail("An explicitly requested, unusable provider must fail visibly")
    else:
        with runtime as options:
            assert options.half is False
            session = ort.InferenceSession(str(path))
            assert session.get_providers() == ["CPUExecutionProvider"]
            outputs = session.run(
                None, {"images": np.zeros((1, 3, 64, 64), dtype=np.float32)}
            )
            assert outputs[0].shape == (1, 1, 6)
        assert "no_directml" in [event.reason for event in notices]


@pytest.mark.parametrize("failure", [None, "directory", "registration"])
@pytest.mark.parametrize("inference_fails", [False, True])
def test_windows_provider_dll_directories_survive_registration_until_runtime_cleanup(
    monkeypatch, windows_ml, tmp_path, failure, inference_fails, prepared
):
    import sys

    from onnxruntime.capi.onnxruntime_pybind11_state import Fail

    first, second = "WebGpuExecutionProvider", "OpenVINOExecutionProvider"
    directories = {name: str(tmp_path / name) for name in (first, second)}
    windows_ml.libraries = {
        name: str(Path(directory) / "provider.dll")
        for name, directory in directories.items()
    }
    active, events = [], []

    @contextmanager
    def add_directory(directory):
        if directory == directories[first] and failure == "directory":
            raise OSError("DLL directory unavailable")
        active.append(directory)
        events.append(("open", directory))
        try:
            yield
        finally:
            active.remove(directory)
            events.append(("close", directory))

    def register(name, path):
        assert str(Path(path).parent) in active
        if name == first and failure == "registration":
            raise Fail("Provider unavailable")
        events.append(("register", name))

    def unregister(name):
        assert directories[name] in active
        events.append(("unregister", name))

    device = SimpleNamespace(ep_name=second, device=SimpleNamespace(type="GPU"))
    ort = SimpleNamespace(
        InferenceSession=object(),
        get_available_providers=lambda: ["CPUExecutionProvider"],
        get_ep_devices=lambda: [device],
        register_execution_provider_library=register,
        unregister_execution_provider_library=unregister,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "add_dll_directory", add_directory, raising=False)
    outcome = (
        pytest.raises(RuntimeError, match="inference failed")
        if inference_fails
        else nullcontext()
    )
    with (
        outcome,
        inference_runtime(OnnxConfig(), ONNX_MODELS, "windowsml", prepared) as options,
    ):
        assert options.half is False
        assert active == ([directories[first]] if failure is None else []) + [
            directories[second]
        ]
        if inference_fails:
            raise RuntimeError("inference failed")
    assert active == []
    last = first if failure is None else second
    assert events[-2:] == [("unregister", last), ("close", directories[last])]
    assert (("unregister", first) in events) is (failure is None)


@pytest.mark.parametrize("inference_fails", [False, True])
@pytest.mark.parametrize("missing_provider", [None, "first", "last"])
@pytest.mark.parametrize("explicit", [False, True])
def test_windows_ml_session_uses_registered_device_and_releases_libraries(
    monkeypatch,
    windows_ml,
    inference_fails,
    missing_provider,
    explicit,
    caplog,
    prepared,
):
    lifecycle = windows_ml.lifecycle
    sessions, options = [], []
    caplog.set_level(logging.INFO)

    class SessionOptions(ort.SessionOptions):
        def add_provider_for_devices(self, devices, settings):
            options.append((devices, settings))

    def session(path, **kwargs):
        sessions.append(kwargs)
        return "session"

    provider = SimpleNamespace(
        name="OpenVINOExecutionProvider", library_path="openvino.dll"
    )
    webgpu = SimpleNamespace(
        name="WebGpuExecutionProvider", library_path="onnxruntime_providers_webgpu.dll"
    )
    providers = [provider]
    if missing_provider == "first":
        providers.insert(0, webgpu)
    elif missing_provider == "last":
        providers.append(webgpu)
    windows_ml.libraries = {item.name: item.library_path for item in providers}

    def register(name, path):
        assert f"Registering Windows ML provider {name}: {path}" in caplog.text
        if name == webgpu.name:
            raise Fail(f'Error loading "{path}" which is missing. (Error 126)')
        lifecycle.append("register")

    device = SimpleNamespace(ep_name=provider.name, device=SimpleNamespace(type="GPU"))
    sdk = SimpleNamespace(
        SessionOptions=SessionOptions,
        InferenceSession=session,
        get_available_providers=lambda: ["CPUExecutionProvider"],
        get_ep_devices=lambda: [device],
        register_execution_provider_library=register,
        unregister_execution_provider_library=lambda name: lifecycle.append(
            f"unregister:{name}"
        ),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", sdk)
    supplied = SessionOptions()

    outcome = (
        pytest.raises(RuntimeError, match="inference failed")
        if inference_fails
        else nullcontext()
    )
    with (
        outcome,
        inference_runtime(
            OnnxConfig(provider=provider.name if explicit else None),
            ONNX_MODELS,
            "windowsml",
            prepared,
        ) as inference,
    ):
        assert inference.half is False
        assert (
            sdk.InferenceSession(
                "model.onnx", sess_options=supplied, providers=["CPUExecutionProvider"]
            )
            == "session"
        )
        assert sessions == [{"sess_options": supplied}]
        assert (
            supplied.get_session_config_entry("session.intra_op.allow_spinning") == "0"
        )
        assert (
            supplied.get_session_config_entry("session.inter_op.allow_spinning") == "0"
        )
        assert options[0][0] == [device]
        settings_path = Path(options[0][1]["load_config"])
        assert json.loads(settings_path.read_text()) == {
            "GPU": {"INFERENCE_PRECISION_HINT": "f32"}
        }
        if inference_fails:
            raise RuntimeError("inference failed")

    assert lifecycle == [
        "register",
        "unregister:OpenVINOExecutionProvider",
    ]
    if missing_provider and not explicit:
        assert "onnxruntime_providers_webgpu.dll" in caplog.text
        assert "Error 126" in caplog.text
    else:
        assert "unavailable" not in caplog.text
    assert sdk.InferenceSession is session
    assert "Windows ML provider OpenVINOExecutionProvider registered in" in caplog.text
    assert windows_ml.watchdog == [REGISTRATION_TRACE_DELAY, "cancel"] * (
        2 if missing_provider and not explicit else 1
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_windows_ml_registration_failure_is_observable(
    monkeypatch, windows_ml, caplog, tmp_path, explicit, prepared
):
    def register(name, path):
        raise Fail(f'Error loading "{path}" which is missing. (Error 126)')

    monkeypatch.setattr(ort, "register_execution_provider_library", register)
    windows_ml.libraries = {
        "WebGpuExecutionProvider": "onnxruntime_providers_webgpu.dll"
    }
    caplog.set_level(logging.INFO)
    path = tmp_path / "model.onnx"
    write_detection_model(path)
    reports = []
    outcome = pytest.raises(Fail, match="Error 126") if explicit else nullcontext()
    with (
        outcome,
        inference_runtime(
            OnnxConfig(provider="WebGpuExecutionProvider" if explicit else None),
            ONNX_MODELS,
            "windowsml",
            prepared,
            reports.append,
        ) as options,
    ):
        assert not explicit
        assert options.half is False
        session = ort.InferenceSession(str(path))
        assert session.get_providers() == ["CPUExecutionProvider"]
        assert session.run(
            None, {"images": np.zeros((1, 3, 64, 64), dtype=np.float32)}
        )[0].shape == (1, 1, 6)
    assert [event.kind for event in reports] == [
        "preparing",
        "preparing",
        *([] if explicit else ["notice"]),
    ]
    if not explicit:
        assert reports[-1].reason == "no_acceleration"
        assert "Error 126" in caplog.text
    assert windows_ml.watchdog == [REGISTRATION_TRACE_DELAY, "cancel"]


def test_tensorrt_profiles_use_all_detector_dimensions_and_source_counts():
    models = (
        ModelRequirements("model.pt", image_size=320, batch_size=1),
        ModelRequirements("model.pt", image_size=640, batch_size=2),
    )
    assert tensorrt_profiles(models) == {
        "nv_profile_min_shapes": "images:1x3x64x64",
        "nv_profile_opt_shapes": "images:2x3x384x640",
        "nv_profile_max_shapes": "images:2x3x640x640",
    }
    single = (ModelRequirements("model.pt", image_size=640, batch_size=4),)
    assert tensorrt_profiles(single) == {
        "nv_profile_min_shapes": "images:1x3x160x160",
        "nv_profile_opt_shapes": "images:4x3x384x640",
        "nv_profile_max_shapes": "images:4x3x640x640",
    }


@pytest.mark.parametrize("build_type", ["default", "cuda", "windowsml"])
def test_disabled_inference_does_not_load_onnx_runtime(
    monkeypatch, build_type, prepared
):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with inference_runtime(OnnxConfig(), (), build_type, prepared):
        pass


def test_native_cuda_models_do_not_load_onnx_runtime(monkeypatch, nvidia_gpu, prepared):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    models = (
        ModelRequirements("model.pt", image_size=320, batch_size=1),
        ModelRequirements("model.engine", image_size=640, batch_size=2),
    )
    with inference_runtime(OnnxConfig(), models, "cuda", prepared) as options:
        assert options.half is True
        assert options.checkpoints == "torch"


def test_a_mac_runs_checkpoints_on_core_ml_without_onnx_runtime(monkeypatch, prepared):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    models = (ModelRequirements("model.pt", image_size=640, batch_size=1),)
    with inference_runtime(OnnxConfig(), models, "default", prepared) as options:
        assert options.checkpoints == "core-ml"


@pytest.mark.parametrize(
    "system, provider, checkpoints",
    [
        ("darwin", None, "core-ml"),
        ("darwin", "CPUExecutionProvider", "onnx"),
        ("linux", None, "onnx"),
    ],
)
def test_onnx_models_and_an_explicit_provider_stay_with_onnx_runtime(
    monkeypatch, cpu_provider_only, system, provider, checkpoints, prepared
):
    calls = []
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(
        ort, "InferenceSession", lambda *args, **kwargs: calls.append(kwargs)
    )
    models = (
        ModelRequirements("model.pt", image_size=640, batch_size=1),
        ModelRequirements("model.onnx", image_size=320, batch_size=2),
    )
    with inference_runtime(
        OnnxConfig(provider=provider), models, "default", prepared
    ) as options:
        assert options.checkpoints == checkpoints
        assert options.half is False
        ort.InferenceSession("model.onnx")
    assert calls[0]["providers"] == [("CPUExecutionProvider", {})]


def test_core_ml_keeps_one_compiled_copy_per_model_file_and_says_when_it_compiles(
    monkeypatch, tmp_path, caplog, prepared
):
    kept = []

    def compile_model(*args, **kwargs):
        options = dict(kwargs["providers"])["CoreMLExecutionProvider"]
        folder = Path(options["ModelCacheDirectory"])
        (folder / "compiled.mlmodelc").write_bytes(b"compiled")
        kept.append(folder)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(ort, "InferenceSession", compile_model)
    caplog.set_level(logging.INFO)
    first, second = tmp_path / "first.onnx", tmp_path / "second.onnx"
    first.write_bytes(b"one model")
    second.write_bytes(b"another model")
    models = (ModelRequirements(str(first), image_size=224, batch_size=1),)
    with inference_runtime(
        OnnxConfig(),
        models,
        "default",
        prepared,
    ):
        for path in (first, second, first):
            ort.InferenceSession(str(path))
        first.write_bytes(b"a newer model")
        ort.InferenceSession(str(first))

    assert kept[0] == kept[2] != kept[1]
    assert kept[3] != kept[0]
    assert not kept[0].exists()
    assert kept[1].is_dir() and kept[3].is_dir()
    assert all(prepared.folder in folder.parents for folder in kept)
    assert [
        record.args[0]
        for record in caplog.records
        if "Core ML is compiling" in record.msg
    ] == ["first.onnx", "second.onnx", "first.onnx"]


def test_unavailable_explicit_onnx_provider_is_not_replaced_by_core_ml(
    monkeypatch, cpu_provider_only, prepared
):
    monkeypatch.setattr(sys, "platform", "darwin")
    models = (ModelRequirements("model.pt", image_size=640, batch_size=1),)
    with (
        pytest.raises(ValueError, match="Configured ONNX provider is unavailable"),
        inference_runtime(
            OnnxConfig(provider="UnavailableProvider"), models, "default", prepared
        ),
    ):
        pytest.fail("An explicit provider must not silently become Core ML")


def test_device_selection_prefers_openvino_gpu_and_puts_provider_last():
    cpu = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider", device=SimpleNamespace(type="CPU")
    )
    gpu = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider", device=SimpleNamespace(type="GPU")
    )
    other = SimpleNamespace(
        ep_name="NvTensorRTRTXExecutionProvider", device=SimpleNamespace(type="GPU")
    )
    assert select_devices([cpu, gpu, other]) == [other, gpu]


@pytest.mark.parametrize("inference_fails", [False, True])
def test_onnx_runtime_restores_the_session_factory(
    monkeypatch, cpu_provider_only, inference_fails, prepared
):
    calls = []

    def session(*args, **kwargs):
        calls.append(kwargs)
        return "session"

    monkeypatch.setattr(ort, "InferenceSession", session)
    outcome = (
        pytest.raises(RuntimeError, match="inference failed")
        if inference_fails
        else nullcontext()
    )
    with (
        outcome,
        inference_runtime(OnnxConfig(), ONNX_MODELS, "default", prepared) as options,
    ):
        assert options.half is False
        assert ort.InferenceSession("model.onnx") == "session"
        assert calls[0]["providers"] == [("CPUExecutionProvider", {})]
        if inference_fails:
            raise RuntimeError("inference failed")
    assert ort.InferenceSession is session


def test_an_unavailable_explicit_provider_fails(
    monkeypatch, cpu_provider_only, prepared
):
    config = OnnxConfig(provider="UnavailableProvider")
    with (
        pytest.raises(ValueError, match="Configured ONNX provider is unavailable"),
        inference_runtime(config, ONNX_MODELS, "default", prepared),
    ):
        pytest.fail("An unavailable provider must not silently fall back")


def test_cuda_onnx_preloads_runtime_libraries(
    monkeypatch, cpu_provider_only, nvidia_gpu, prepared
):
    calls = []
    monkeypatch.setattr(ort, "preload_dlls", lambda **kwargs: calls.append(kwargs))
    models = (ModelRequirements("model.onnx", image_size=640, batch_size=1),)
    with inference_runtime(OnnxConfig(), models, "cuda", prepared):
        assert calls == [{"directory": ""}]


def test_cuda_takes_no_more_memory_than_a_model_asks_for(
    monkeypatch, nvidia_gpu, prepared
):
    opened = []
    cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(ort, "preload_dlls", lambda **kwargs: None)
    monkeypatch.setattr(ort, "get_available_providers", lambda: cuda)
    monkeypatch.setattr(
        ort, "InferenceSession", lambda path, **kwargs: opened.append(kwargs)
    )
    with inference_runtime(OnnxConfig(), ONNX_MODELS, "cuda", prepared):
        ort.InferenceSession("model.onnx")
    assert opened[0]["providers"] == [
        (
            "CUDAExecutionProvider",
            {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "cudnn_conv_use_max_workspace": "0",
            },
        ),
        ("CPUExecutionProvider", {}),
    ]
    assert opened[0]["sess_options"].enable_cpu_mem_arena is False


@pytest.fixture
def amd_windows_ml(monkeypatch, windows_ml, tmp_path):
    """Windows ML offers an AMD GPU; built-in DirectML works too."""
    import onnxruntime as real_ort

    state = SimpleNamespace(sessions=[], devices=[], fail_compiled=False, requests=[])
    amd = SimpleNamespace(
        ep_name="MIGraphXExecutionProvider", device=SimpleNamespace(type="GPU")
    )
    windows_ml.libraries = {amd.ep_name: "amd-gpu-ep.dll"}

    class SessionOptions(real_ort.SessionOptions):
        def add_provider_for_devices(self, devices, settings):
            state.devices.append(devices)

    def session(path, sess_options=None, **kwargs):
        if state.fail_compiled and str(path).startswith(str(state.cache)):
            raise Fail("compiled model does not match this driver")
        state.sessions.append((str(path), kwargs.get("providers")))
        return "session"

    sdk = SimpleNamespace(
        __version__="1.25.2",
        SessionOptions=SessionOptions,
        ExecutionMode=real_ort.ExecutionMode,
        InferenceSession=session,
        get_available_providers=lambda: [
            "CPUExecutionProvider",
            "DmlExecutionProvider",
        ],
        get_ep_devices=lambda: [amd],
        register_execution_provider_library=lambda name, path: None,
        unregister_execution_provider_library=lambda name: None,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", sdk)

    def compile_model(task, source, output, settings, **limits):
        state.requests.append((source, settings))
        Path(output).write_bytes(b"compiled")

    monkeypatch.setattr(
        "aidetector.adapters.inference.compiled_models.run_helper", compile_model
    )
    state.amd, state.sdk = amd, sdk
    state.model = tmp_path / "model.onnx"
    state.cache = tmp_path / "prepared"
    write_detection_model(state.model)
    return state


DIRECTML = [("DmlExecutionProvider", {}), ("CPUExecutionProvider", {})]


def open_and_prepare(state, config=None):
    """Open the model as a start of monitoring does, and then prepare what that
    left to prepare."""
    state.sessions.clear()
    models = PreparedModels(state.cache)
    with inference_runtime(
        config or OnnxConfig(), ONNX_MODELS, "windowsml", models
    ) as options:
        state.sdk.InferenceSession(str(state.model), None)
        models.start()
        models.close()
    return options


def test_windows_ml_accelerator_waits_on_directml_for_its_compiled_model(
    amd_windows_ml, tmp_path
):
    assert open_and_prepare(amd_windows_ml).half is True
    assert amd_windows_ml.sessions == [(str(amd_windows_ml.model), DIRECTML)]
    [(source, settings)] = amd_windows_ml.requests
    assert source == str(amd_windows_ml.model)
    assert settings == {
        "accelerators": [["MIGraphXExecutionProvider", "GPU", {}]],
        "libraries": {"MIGraphXExecutionProvider": str(tmp_path / "amd-gpu-ep.dll")},
        "image_sizes": [640],
        "batch": 1,
    }

    open_and_prepare(amd_windows_ml)
    [(path, providers)] = amd_windows_ml.sessions
    assert Path(path).read_bytes() == b"compiled"
    assert amd_windows_ml.cache in Path(path).parents
    assert providers is None
    assert amd_windows_ml.devices[-1] == [amd_windows_ml.amd]
    assert len(amd_windows_ml.requests) == 1


def test_openvino_gpu_is_tested_in_the_helper_while_directml_runs_its_fp32_model(
    amd_windows_ml, windows_ml
):
    # On an Intel UHD 630 PC, opening the model on OpenVINO ended the process.
    intel = amd_windows_ml.amd
    intel.ep_name = "OpenVINOExecutionProvider"
    windows_ml.libraries = {intel.ep_name: "openvino.dll"}
    for _ in range(2):
        assert open_and_prepare(amd_windows_ml).half is False
    # The same settings at every start, so what was tested once is used.
    [(_, settings)] = amd_windows_ml.requests
    [(provider, _, options)] = settings["accelerators"]
    assert provider == intel.ep_name
    assert json.loads(Path(options["load_config"]).read_text()) == {
        "GPU": {"INFERENCE_PRECISION_HINT": "f32"}
    }


def test_tensorrt_rtx_gets_the_shapes_of_the_cameras_and_waits_on_directml(
    amd_windows_ml, windows_ml
):
    nvidia = amd_windows_ml.amd
    nvidia.ep_name = "NvTensorRTRTXExecutionProvider"
    windows_ml.libraries = {nvidia.ep_name: "nv-tensorrt-rtx.dll"}
    assert open_and_prepare(amd_windows_ml).half is True
    assert amd_windows_ml.sessions == [(str(amd_windows_ml.model), DIRECTML)]
    [(_, settings)] = amd_windows_ml.requests
    assert settings["accelerators"] == [
        [
            "NvTensorRTRTXExecutionProvider",
            "GPU",
            {
                "nv_profile_min_shapes": "images:1x3x160x160",
                "nv_profile_opt_shapes": "images:1x3x384x640",
                "nv_profile_max_shapes": "images:1x3x640x640",
            },
        ]
    ]


def test_an_accelerator_that_compiles_nothing_runs_the_model_that_it_was_tested_with(
    amd_windows_ml, monkeypatch
):
    monkeypatch.setattr(
        "aidetector.adapters.inference.compiled_models.run_helper",
        lambda *arguments, **limits: None,
    )
    open_and_prepare(amd_windows_ml)
    open_and_prepare(amd_windows_ml)
    assert amd_windows_ml.sessions == [(str(amd_windows_ml.model), None)]


def test_compiled_model_that_does_not_open_is_deferred_to_directml(
    amd_windows_ml, caplog
):
    open_and_prepare(amd_windows_ml)
    amd_windows_ml.fail_compiled = True
    for _ in range(2):
        open_and_prepare(amd_windows_ml)
        assert amd_windows_ml.sessions == [(str(amd_windows_ml.model), DIRECTML)]
    assert caplog.text.count("does not match this driver") == 2
    assert "failed less than a day ago" in caplog.text
    assert len(amd_windows_ml.requests) == 1


def test_a_requested_accelerator_runs_directly(amd_windows_ml):
    open_and_prepare(amd_windows_ml, OnnxConfig(provider="MIGraphXExecutionProvider"))
    assert amd_windows_ml.sessions == [(str(amd_windows_ml.model), None)]
    assert amd_windows_ml.devices == [[amd_windows_ml.amd]]
    assert amd_windows_ml.requests == []
