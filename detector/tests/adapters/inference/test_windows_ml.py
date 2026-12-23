import json
import logging
import os
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.adapters.inference.runtime import inference_runtime
from aidetector.adapters.inference.windows_ml import prepare_windows_ml
from aidetector.configuration.settings import OnnxConfig
from tests.support.windows_ml_sdk import write_windows_ml_sdk

PROVIDER = "NvTensorRTRTXExecutionProvider"
OTHER_PROVIDER = "OpenVINOExecutionProvider"


@pytest.fixture
def sdk_directory(tmp_path, monkeypatch, caplog):
    directory = tmp_path / "Windows SDK with spaces"
    directory.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(directory)
    caplog.set_level(logging.INFO)
    return directory


@pytest.mark.parametrize("ready", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_sdk_preparation_exits_before_registration_without_importing_winrt_in_parent(
    sdk_directory, monkeypatch, caplog, ready, explicit, prepared
):
    trace = write_windows_ml_sdk(
        sdk_directory,
        [(PROVIDER, "ready" if ready else "pending"), (OTHER_PROVIDER, "ready")],
    )
    lifecycle = []

    def register(name, path):
        assert not any(
            module.split(".")[0] in {"winui3", "winrt"} for module in sys.modules
        ), "PyWinRT must stay outside the ONNX process"
        assert Path(path) == sdk_directory / (name + ".dll")
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        assert events[-1][1] == "close", "SDK resources must close before registration"
        assert all(pid != os.getpid() for pid, _ in events)
        lifecycle.append("register:" + name)

    device = SimpleNamespace(ep_name=PROVIDER, device=SimpleNamespace(type="GPU"))
    ort = SimpleNamespace(
        InferenceSession=object(),
        get_available_providers=lambda: ["CPUExecutionProvider"],
        get_ep_devices=lambda: [device],
        register_execution_provider_library=register,
        unregister_execution_provider_library=lambda name: lifecycle.append(
            "unregister:" + name
        ),
    )
    # Load the real exception type before replacing the ONNX boundary.
    import_module("onnxruntime.capi.onnxruntime_pybind11_state")

    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    with inference_runtime(
        OnnxConfig(provider=PROVIDER if explicit else None),
        (ModelRequirements("model.onnx", image_size=640, batch_size=1),),
        "windowsml",
        prepared,
    ) as options:
        assert options.half is True
    assert lifecycle == [
        "register:" + PROVIDER,
        *(
            []
            if explicit
            else ["register:" + OTHER_PROVIDER, "unregister:" + OTHER_PROVIDER]
        ),
        "unregister:" + PROVIDER,
    ]
    assert ("Waiting for Windows ML provider" in caplog.text) is not ready
    assert "Helper discover_windows_ml" in caplog.text


@pytest.mark.parametrize(
    "behavior",
    [
        "timeout",
        "failed",
        "error",
        "missing_library",
        "missing_file",
        "relative_missing",
        "relative_package_error",
        "relative_package_disappeared",
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_failed_preparation_is_observable_and_other_providers_remain_available(
    sdk_directory, caplog, behavior, explicit
):
    trace = write_windows_ml_sdk(
        sdk_directory, [(PROVIDER, behavior), (OTHER_PROVIDER, "ready")]
    )
    if explicit:
        with pytest.raises(RuntimeError, match="exited with status 1"):
            prepare_windows_ml(PROVIDER)
    else:
        assert prepare_windows_ml(None) == {
            OTHER_PROVIDER: str(sdk_directory / (OTHER_PROVIDER + ".dll"))
        }
    events = [json.loads(line)[1] for line in trace.read_text().splitlines()]
    assert events[0] == "initialize"
    assert events[-1] == "close"
    assert ("cancel:" + PROVIDER in events) is (behavior == "timeout")
    expected = (
        "timed out"
        if behavior == "timeout"
        else "did not supply a library path"
        if behavior == "missing_library"
        else "provider library is missing"
        if behavior in {"missing_file", "relative_missing"}
        else "Package lookup failed"
        if behavior.startswith("relative_package_")
        else "Provider download failed"
    )
    assert expected in caplog.text


@pytest.mark.parametrize("behavior", ["relative_ready", "relative_pending"])
@pytest.mark.parametrize("explicit", [False, True])
def test_helper_resolves_package_relative_dll_before_its_dependency_graph_closes(
    sdk_directory, caplog, monkeypatch, behavior, explicit
):
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    trace = write_windows_ml_sdk(sdk_directory, [(PROVIDER, behavior)])
    libraries = prepare_windows_ml(PROVIDER if explicit else None)
    path = Path(libraries[PROVIDER])
    assert path == sdk_directory / "Installed packages é" / PROVIDER / (
        PROVIDER + ".dll"
    )
    assert path.is_absolute()
    assert path.is_file()
    events = [json.loads(line)[1] for line in trace.read_text().splitlines()]
    assert events[-3:] == [
        "package-size:" + PROVIDER,
        "package-path:" + PROVIDER,
        "close",
    ]
    assert str(path) in caplog.text


def test_no_usable_provider_is_a_failure_not_an_empty_success(sdk_directory, caplog):
    write_windows_ml_sdk(sdk_directory, [(PROVIDER, "failed")])
    with pytest.raises(RuntimeError, match="exited with status 1"):
        prepare_windows_ml(None)
    assert "No Windows ML execution provider could be prepared" in caplog.text


def test_empty_catalog_is_valid_on_a_machine_without_accelerators(sdk_directory):
    write_windows_ml_sdk(sdk_directory, [])
    assert prepare_windows_ml(None) == {}


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("other_provider", [False, True])
def test_experimental_webgpu_is_not_downloaded_without_an_explicit_request(
    sdk_directory, caplog, explicit, other_provider
):
    webgpu = "WebGpuExecutionProvider"
    providers = [(webgpu, "pending")]
    if other_provider:
        providers.append((PROVIDER, "pending"))
    trace = write_windows_ml_sdk(sdk_directory, providers)
    libraries = prepare_windows_ml(webgpu if explicit else None)
    expected = [webgpu] if explicit else [PROVIDER] if other_provider else []
    assert libraries == {
        name: str(sdk_directory / (name + ".dll")) for name in expected
    }
    events = [json.loads(line)[1] for line in trace.read_text().splitlines()]
    assert ("prepare:" + webgpu in events) is explicit
    assert ("Skipping experimental WebGPU" in caplog.text) is not explicit
