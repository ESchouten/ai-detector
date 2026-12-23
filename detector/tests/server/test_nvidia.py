"""NVIDIA acceleration on Windows, made ready once for each computer."""

import json
import os
import sys
import time

import pytest

from aidetector.server.monitoring.nvidia import NvidiaRuntime, usable_card, wanted
from aidetector.server.monitoring.supervisor import DetectorCommand
from aidetector.server.problems import Problem
from aidetector.server.settings.model import read
from tests.server.fakes import PROGRAMS, program

UUID = "GPU-00000000-0000-0000-0000-000000000001"
SETTINGS = {
    "cameras": {"barn": {"source": "video.mp4"}},
    "detectors": {"activity": {"cameras": {"barn": {}}, "yolo": {"model": "model.pt"}}},
}
DETECTOR = DetectorCommand("aidetector")


def test_only_windows_with_no_provider_chosen_and_a_model_to_run_wants_cuda():
    def on(platform, **settings):
        return wanted(read({**SETTINGS, **settings}), platform)

    assert on("win32")
    assert not on("darwin")
    assert not on("linux")
    assert not on("win32", onnx={"provider": "CPUExecutionProvider"})
    assert not on("win32", detectors={"activity": {"cameras": {"barn": {}}}})


def test_the_first_card_from_turing_on_is_chosen_and_what_is_not_understood_is_no_card():
    card = usable_card(
        f"GPU-old, NVIDIA GTX 1060, 6.1, 572.83\r\n{UUID}, NVIDIA RTX 5060, 12.0, 580.88\r\n"
    )
    assert (card.uuid, card.name, card.capability, card.driver_branch) == (
        UUID,
        "NVIDIA RTX 5060",
        12.0,
        580,
    )
    for output in [
        "",
        "NVIDIA-SMI has failed",
        "GPU-one, NVIDIA, N/A, 580.88",
        f"{UUID}, RTX, 8.6, beta",
    ]:
        assert usable_card(output) is None


@pytest.fixture
def computer(tmp_path, monkeypatch):
    """A Windows computer with an NVIDIA card, as nvidia-smi tells it, played
    by POSIX programs."""
    if sys.platform == "win32":
        pytest.skip("POSIX programs")
    bundle = tmp_path / "nvidia-runtime"
    bundle.mkdir()
    (bundle / "runtime.json").write_text(json.dumps({"python": "3.12.14"}))
    (bundle / "pylock.cuda.toml").write_text("CUDA dependencies")
    (bundle / "pylock.tensorrt.toml").write_text("TensorRT dependencies")
    (bundle / "fixture.json").write_text("{}")
    program(bundle, "uv").rename(bundle / "uv.exe")
    (bundle / "python.exe.in").write_text(
        f"#!{sys.executable}\n" + (PROGRAMS / "python.py").read_text()
    )
    tools = tmp_path / "tools"
    tools.mkdir()
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")

    def card(capability="12.0", driver="580.88"):
        smi = tools / "nvidia-smi"
        smi.write_text(
            f'#!/bin/sh\necho "{UUID}, NVIDIA RTX 5060, {capability}, {driver}"\n'
        )
        smi.chmod(0o755)

    def fixture(**chosen):
        (bundle / "fixture.json").write_text(json.dumps(chosen))

    card()
    return bundle, card, fixture


def runtime(bundle, data):
    notes = []
    return NvidiaRuntime(bundle, data, notes.append, platform="win32"), notes


async def prepared(nvidia):
    steps = []
    command = await nvidia.prepare(read(SETTINGS), DETECTOR, steps.append)
    return command, steps


@pytest.mark.anyio
async def test_cuda_is_installed_once_checked_at_every_start_and_tensorrt_comes_with_it(
    computer, tmp_path
):
    bundle, _, _ = computer
    nvidia, notes = runtime(bundle, tmp_path / "data")
    command, steps = await prepared(nvidia)
    assert steps == ["nvidia_download", "nvidia_check", "tensorrt_download"]
    assert command.program.endswith("Scripts/python.exe")
    assert command.arguments == (
        "-I",
        "-u",
        str(bundle / "run.py"),
        "--prefer-tensorrt",
    )
    assert command.environment["CUDA_VISIBLE_DEVICES"] == UUID
    assert any("NVIDIA RTX 5060" in note for note in notes)
    again, steps = await prepared(nvidia)
    assert steps == ["nvidia_check"]
    assert again == command
    assert (bundle / "uv-calls.txt").read_text().splitlines() == [
        "venv --no-config",
        "pip sync",
        "pip install",
    ]


@pytest.mark.anyio
async def test_the_environment_of_an_earlier_version_goes_with_what_only_it_used(
    computer, tmp_path
):
    bundle, _, fixture = computer
    nvidia, notes = runtime(bundle, tmp_path / "data")
    environments = tmp_path / "data" / "runtimes" / "nvidia"

    async def updated(*packages):
        (bundle / "pylock.cuda.toml").write_text(" ".join(packages))
        command, steps = await prepared(nvidia)
        cleaned = (bundle / "uv-calls.txt").read_text().splitlines()[-1]
        left = {str(folder) for folder in environments.iterdir()}
        return command.program, steps[-1], cleaned, left

    await updated("torch==2.15.0", "nvidia_cublas==13.1", "idna==3.10")
    program, step, cleaned, left = await updated("torch==2.16.0", "idna==3.10")
    assert step == "nvidia_clean"
    assert cleaned == "cache clean --no-config nvidia_cublas torch"
    [only] = left
    assert program.startswith(only)

    # Detection starts all the same when that fails, and it is tried again.
    fixture(cache_fails=True)
    program, _, _, left = await updated("torch==2.17.0", "idna==3.10")
    assert len(left) == 2 and any(program.startswith(folder) for folder in left)
    assert "the cache is in use" in notes
    fixture()
    _, step, cleaned, left = await updated("torch==2.17.0", "idna==3.10")
    assert (step, cleaned) == ("nvidia_clean", "cache clean --no-config torch")
    assert len(left) == 1


@pytest.mark.anyio
async def test_a_driver_too_old_for_cuda_13_is_asked_to_be_updated(computer, tmp_path):
    bundle, card, _ = computer
    card(driver="572.83")
    nvidia, _ = runtime(bundle, tmp_path / "data")
    with pytest.raises(Problem) as refused:
        await prepared(nvidia)
    assert (refused.value.code, refused.value.params["driver"]) == (
        "nvidia_driver_old",
        "572.83",
    )


@pytest.mark.anyio
async def test_cuda_that_fails_its_check_is_not_taken(computer, tmp_path):
    bundle, _, fixture = computer
    fixture(cuda_fails=True)
    nvidia, notes = runtime(bundle, tmp_path / "data")
    with pytest.raises(Problem, match="nvidia_not_prepared"):
        await prepared(nvidia)
    assert any("CUDA is not available" in note for note in notes)
    assert not list((tmp_path / "data" / "runtimes" / "nvidia").glob("*/ready.json"))


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["tensorrt_download_fails", "tensorrt_fails"])
async def test_a_tensorrt_failure_keeps_cuda_and_waits_a_day(
    computer, tmp_path, failure
):
    bundle, _, fixture = computer
    fixture(**{failure: True})
    nvidia, _ = runtime(bundle, tmp_path / "data")
    command, _ = await prepared(nvidia)
    assert "--prefer-tensorrt" not in command.arguments
    marker = next((tmp_path / "data" / "runtimes" / "nvidia").glob("*/tensorrt.json"))
    assert json.loads(marker.read_text())["retry_after"] > time.time() + 86000
    fixture()
    _, steps = await prepared(nvidia)
    assert steps == ["nvidia_check"]
    # A day later it is tried again.
    marker.write_text(
        json.dumps({**json.loads(marker.read_text()), "retry_after": time.time() - 1})
    )
    command, steps = await prepared(nvidia)
    assert steps == ["nvidia_check", "tensorrt_download"]
    assert "--prefer-tensorrt" in command.arguments


@pytest.mark.anyio
async def test_a_tensorrt_failure_is_tried_again_with_another_driver(
    computer, tmp_path
):
    bundle, card, fixture = computer
    fixture(tensorrt_fails=True)
    nvidia, _ = runtime(bundle, tmp_path / "data")
    await prepared(nvidia)
    fixture()
    card(driver="590.10")
    command, steps = await prepared(nvidia)
    assert "tensorrt_download" in steps and "--prefer-tensorrt" in command.arguments


@pytest.mark.anyio
async def test_cards_before_ampere_get_no_tensorrt(computer, tmp_path):
    bundle, card, _ = computer
    card(capability="7.5")
    nvidia, _ = runtime(bundle, tmp_path / "data")
    command, steps = await prepared(nvidia)
    assert steps == ["nvidia_download", "nvidia_check"]
    assert "--prefer-tensorrt" not in command.arguments


@pytest.mark.anyio
async def test_nothing_is_prepared_without_a_card_its_files_or_on_another_system(
    computer, tmp_path
):
    bundle, _, _ = computer
    other, _ = runtime(bundle, tmp_path / "data")
    other.platform = "linux"
    assert await other.prepare(read(SETTINGS), DETECTOR, lambda step: None) == DETECTOR
    (bundle / "runtime.json").unlink()
    nvidia, _ = runtime(bundle, tmp_path / "data")
    with pytest.raises(Problem, match="nvidia_files_missing"):
        await prepared(nvidia)
