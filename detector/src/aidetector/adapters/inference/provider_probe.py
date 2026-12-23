"""Check that a built-in ONNX Runtime provider really runs here."""

import logging
from typing import cast

from aidetector.adapters.inference.helper import run_helper

logger = logging.getLogger(__name__)
PROBE_TIMEOUT = 30.0


def probe_provider(provider: str) -> bool:
    """A listed provider may still crash natively at its first session, so a
    helper tries it."""
    try:
        run_helper(run_probe, provider, timeout=PROBE_TIMEOUT)
    except (OSError, RuntimeError) as error:
        logger.warning("ONNX provider %s does not run here: %s", provider, error)
        return False
    return True


def run_probe(provider: str) -> None:
    """Runs in a helper: opens a session and multiplies a small matrix."""
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper

    devices = [device for device in ort.get_ep_devices() if device.ep_name == provider]
    device = next(
        (
            device
            for device in reversed(devices)
            if str(device.device.type).endswith("GPU")
        ),
        devices[0] if devices else None,
    )
    if provider not in ort.get_available_providers() and device is None:
        raise ValueError(f"Configured ONNX provider is unavailable: {provider}")
    logger.info("Probing ONNX provider %s session creation", provider)
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if provider != "CPUExecutionProvider":
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if device is not None:
        options.add_provider_for_devices([device], {})
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "x"], ["y"])],
        "provider-startup",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9
    )
    session = ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=None if device is not None else [provider],
    )
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError(f"Provider was not activated: {provider}")
    inputs = np.array([[1, 2], [3, 4]], dtype=np.float32)
    output = cast(np.ndarray, session.run(None, {"x": inputs})[0])
    if not np.allclose(output, inputs @ inputs):
        raise RuntimeError("Provider returned an incorrect inference result")
