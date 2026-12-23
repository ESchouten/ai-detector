import logging
from pathlib import Path

import pytest

from aidetector.adapters.inference.provider_probe import probe_provider


@pytest.fixture
def folder(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO)
    return tmp_path


def test_probe_runs_real_cpu_inference_and_leaves_nothing_behind(folder):
    assert probe_provider("CPUExecutionProvider")
    assert list(folder.iterdir()) == []


def test_probe_rejects_an_unavailable_provider_without_silent_cpu_fallback(
    folder, caplog
):
    assert not probe_provider("UnavailableTestProvider")
    assert "Configured ONNX provider is unavailable" in caplog.text


@pytest.mark.parametrize(
    ("does", "says"),
    [
        ("import os\nos._exit(47)\n", "exited with status 47"),
        ("from threading import Event\nEvent().wait()\n", "longer than 3 seconds"),
    ],
)
def test_a_provider_that_ends_or_hangs_its_process_does_not_run_here(
    folder, monkeypatch, caplog, does, says
):
    Path("onnxruntime.py").write_text(does)
    monkeypatch.syspath_prepend(folder)
    monkeypatch.setattr("aidetector.adapters.inference.provider_probe.PROBE_TIMEOUT", 3)
    assert not probe_provider("DmlExecutionProvider")
    assert says in caplog.text
