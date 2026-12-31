"""ONNX Runtime with accelerators that this computer does not have."""

from types import SimpleNamespace

import onnxruntime


def device(name, kind="GPU"):
    return SimpleNamespace(ep_name=name, device=SimpleNamespace(type=kind))


def fake_onnxruntime(devices, *built_in, register, unregister=None):
    """Keeps what its sessions were opened with, and which devices with which
    settings they were given."""

    class SessionOptions(onnxruntime.SessionOptions):
        def add_provider_for_devices(self, devices, settings):
            sdk.given.append((devices, settings))

    def session(path, **kwargs):
        sdk.sessions.append((path, kwargs))
        return "session"

    sdk = SimpleNamespace(
        __version__="1.25.2",
        SessionOptions=SessionOptions,
        ExecutionMode=onnxruntime.ExecutionMode,
        InferenceSession=session,
        get_available_providers=lambda: ["CPUExecutionProvider", *built_in],
        get_ep_devices=lambda: devices,
        register_execution_provider_library=register,
        unregister_execution_provider_library=unregister,
        sessions=[],
        given=[],
    )
    return sdk
