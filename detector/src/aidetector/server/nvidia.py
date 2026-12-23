"""NVIDIA acceleration on Windows, made ready once for each computer.

The Windows installer carries no CUDA: a card from Turing on gets its own
Python environment, which uv installs from the locked list beside the program
(nvidia-runtime/), and is checked before the detector runs in it. TensorRT is
an extra that never takes working CUDA away: when it fails, it is tried again
a day later.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aidetector.server.jsonfiles import read_json, write_json
from aidetector.server.problems import Problem
from aidetector.server.supervisor import DetectorCommand

logger = logging.getLogger(__name__)

OLDEST_DRIVER = 580
"""The first driver branch that runs CUDA 13."""


@dataclass(frozen=True)
class Card:
    uuid: str
    name: str
    driver: str
    capability: float

    @property
    def branch(self) -> int:
        return int(self.driver.split(".")[0])


def chosen_card(output: str) -> Card | None:
    for line in output.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        uuid, name, capability, driver = parts
        try:
            card = Card(uuid, name, driver, float(capability))
            card.branch  # noqa: B018 — a driver without a number is no card to use.
        except ValueError:
            continue
        if uuid and name and card.capability >= 7.5:
            return card
    return None


def needed(settings: dict[str, Any], platform: str = sys.platform) -> bool:
    """Automatic inference on Windows prefers native CUDA; a chosen provider wins."""
    return (
        platform == "win32"
        and not (settings.get("onnx") or {}).get("provider")
        and any(
            detector.get("yolo") for detector in settings.get("detectors", {}).values()
        )
    )


async def _run(
    program: str, *arguments: str, timeout: float, env: dict[str, str], note
) -> str:
    process = await asyncio.create_subprocess_exec(
        program,
        *arguments,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    output = []
    try:
        async with asyncio.timeout(timeout):
            assert process.stdout
            async for line in process.stdout:
                text = line.decode("utf-8", "replace").rstrip()
                note(text)
                output.append(text)
            code = await process.wait()
    except BaseException:
        process.kill()
        await process.wait()
        raise
    if code != 0:
        raise RuntimeError("\n".join(output[-20:]) or f"exit {code}")
    return "\n".join(output)


async def card() -> Card | None:
    try:
        process = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=uuid,name,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output, _ = await asyncio.wait_for(process.communicate(), 5)
    except (OSError, TimeoutError):
        # No working driver means no card to prepare.
        return None
    return chosen_card(output.decode(errors="replace"))


class NvidiaRuntime:
    def __init__(
        self,
        bundle: Path,
        data: Path,
        note: Callable[[str], None],
        platform: str = sys.platform,
    ):
        """`bundle` is nvidia-runtime/ beside the program."""
        self.platform = platform
        self.bundle = bundle
        self.data = data
        self.note = note

    async def prepare(
        self,
        settings: dict[str, Any],
        command: DetectorCommand,
        report: Callable[[str], None],
    ) -> DetectorCommand:
        if not needed(settings, self.platform) or not self.bundle.is_dir():
            return command
        found = await card()
        if found is None:
            return command
        self.note(
            f"Selected NVIDIA acceleration on {found.name}; CUDA with optional TensorRT"
        )
        if found.branch < OLDEST_DRIVER:
            raise Problem("nvidia_driver_old", status=503, driver=found.driver)
        try:
            return await self._prepare(found, report)
        except (OSError, RuntimeError, TimeoutError, json.JSONDecodeError) as error:
            self.note(f"NVIDIA preparation failed: {error}")
            raise Problem("nvidia_not_prepared", status=503) from error

    async def _prepare(
        self, card: Card, report: Callable[[str], None]
    ) -> DetectorCommand:
        manifest = read_json(self.bundle / "runtime.json")
        if not manifest:
            raise Problem("nvidia_files_missing", status=503)
        lock = self.bundle / "pylock.cuda.toml"
        identity = hashlib.sha256(
            manifest["python"].encode() + lock.read_bytes()
        ).hexdigest()[:20]
        directory = self.data / "runtimes" / "nvidia" / identity
        python = directory / "Scripts" / "python.exe"
        ready = directory / "ready.json"
        uv = str(self.bundle / "uv.exe")
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": card.uuid,
            "AI_DETECTOR_NVIDIA_DRIVER": card.driver,
            "UV_PYTHON_INSTALL_DIR": str(self.data / "runtimes" / "python"),
            "UV_CACHE_DIR": str(self.data / "cache" / "uv"),
            "UV_PYTHON_PREFERENCE": "only-managed",
            "UV_LINK_MODE": "hardlink",
            "MPLCONFIGDIR": str(self.data / "cache" / "matplotlib"),
        }
        directory.parent.mkdir(parents=True, exist_ok=True)
        prepared = ready.exists()
        if not prepared:
            report("nvidia_download")
            if not python.exists():
                await _run(uv, "venv", "--no-config", "--python", manifest["python"], str(directory), timeout=300, env=env, note=self.note)  # fmt: skip
            await _run(uv, "pip", "sync", "--no-config", "--python", str(python), "--only-binary", ":all:", "--require-hashes", str(lock), timeout=1800, env=env, note=self.note)  # fmt: skip
        report("nvidia_check")
        command = DetectorCommand(
            str(python), ("-I", "-u", str(self.bundle / "run.py")), env
        )
        await _run(
            command.program,
            *command.arguments,
            "--check-cuda",
            timeout=60,
            env=env,
            note=self.note,
        )
        if not prepared:
            write_json(ready, {"python": manifest["python"]})
        if card.capability >= 8 and await self._tensorrt(
            card, command, uv, directory, env, report
        ):
            command = DetectorCommand(
                command.program, (*command.arguments, "--prefer-tensorrt"), env
            )
        return command

    async def _tensorrt(self, card, command, uv, directory, env, report) -> bool:
        lock = self.bundle / "pylock.tensorrt.toml"
        marker = directory / "tensorrt.json"
        identity = None
        try:
            identity = hashlib.sha256(
                card.driver.encode() + card.uuid.encode() + lock.read_bytes()
            ).hexdigest()
            previous = read_json(marker) or {}
            if previous.get("identity") == identity and not previous.get("ready"):
                if time.time() < previous.get("retry_after", 0):
                    self.note(
                        "TensorRT waits after an earlier failure; using PyTorch with CUDA"
                    )
                    return False
            if previous.get("identity") != identity or not previous.get("ready"):
                report("tensorrt_download")
                await _run(uv, "pip", "install", "--no-config", "--python", command.program, "--require-hashes", "--only-binary", ":all:", "--no-binary", "tensorrt-cu13", "-r", str(lock), timeout=600, env={**env, "NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP": "1"}, note=self.note)  # fmt: skip
            await _run(
                command.program,
                *command.arguments,
                "--check-tensorrt",
                timeout=60,
                env=env,
                note=self.note,
            )
            write_json(marker, {"identity": identity, "ready": True})
            return True
        except (OSError, RuntimeError, TimeoutError, json.JSONDecodeError) as error:
            self.note(
                f"TensorRT could not be prepared; using PyTorch with CUDA: {error}"
            )
            if identity:
                write_json(
                    marker,
                    {
                        "identity": identity,
                        "ready": False,
                        "retry_after": time.time() + 86400,
                    },
                )
            return False
