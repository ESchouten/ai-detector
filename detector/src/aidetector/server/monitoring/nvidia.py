"""NVIDIA acceleration on Windows, made ready once on each computer.

The installer has no CUDA in it. A computer with a card that can use it gets a
Python environment of its own, which uv installs by the locked lists beside the
program, and in which the detector then runs. TensorRT, two gigabytes more, is
installed while CUDA watches already, and used once the detector starts again.
It never takes a working CUDA away: when it fails, it is tried again a day
later. A version of the application with other lists gets an environment of its
own, after which the earlier one is removed.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from pydantic import BaseModel, ValidationError

from aidetector.server.files import read_json, write_json
from aidetector.server.monitoring.supervisor import DetectorCommand, Report
from aidetector.server.problems import Problem
from aidetector.server.settings.model import Settings

OLDEST_DRIVER = 580
"""The first that runs CUDA 13."""
CUDA_FROM = 7.5
"""What NVIDIA calls the capability of Turing cards; TensorRT needs Ampere."""
TENSORRT_FROM = 8.0
DAY = 24 * 60 * 60.0


@dataclass(frozen=True)
class Card:
    uuid: str
    name: str
    capability: float
    driver: str

    @property
    def driver_branch(self) -> int:
        return int(self.driver.partition(".")[0])


def usable_card(listed: str) -> Card | None:
    """The first card of nvidia-smi's list that CUDA 13 runs on."""
    for line in csv.reader(listed.splitlines(), skipinitialspace=True):
        try:
            uuid, name, capability, driver = map(str.strip, line)
            card = Card(uuid, name, float(capability), driver)
            if card.driver_branch and card.capability >= CUDA_FROM:
                return card
        except ValueError:
            continue
    return None


def wanted(settings: Settings, platform: str = sys.platform) -> bool:
    """Windows runs models on CUDA unless a person chose something else."""
    return (
        platform == "win32"
        and settings.onnx.provider is None
        and any(detector.yolo for detector in settings.detectors.values())
    )


class _TensorRt(BaseModel):
    """What came of making TensorRT ready, for one card, driver and version."""

    identity: str
    ready: bool
    retry_after: float = 0


@dataclass(frozen=True)
class _Environment:
    """The Python environment, and what installs it."""

    directory: Path
    bundle: Path
    variables: dict[str, str]
    note: Callable[[str], None]

    @property
    def python(self) -> Path:
        return self.directory / "Scripts" / "python.exe"

    @property
    def tensorrt(self) -> Path:
        """The file with what came of making TensorRT ready."""
        return self.directory / "tensorrt.json"

    @property
    def packages(self) -> set[str]:
        """Each with its version, such as `torch-2.16.0.dist-info`."""
        installed = self.directory / "Lib" / "site-packages"
        return {folder.name for folder in installed.glob("*.dist-info")}

    @property
    def detector(self) -> DetectorCommand:
        run = str(self.bundle / "run.py")
        return DetectorCommand(str(self.python), ("-I", "-u", run), self.variables)

    async def uv(self, *arguments: str, minutes: float, **variables: str) -> None:
        command = DetectorCommand(
            str(self.bundle / "uv.exe"),
            environment={**self.variables, **variables},
        )
        await self._run(command, *arguments, seconds=minutes * 60)

    async def check(self, what: str) -> None:
        await self._run(self.detector, f"--check-{what}", seconds=60)

    async def _run(
        self, command: DetectorCommand, *arguments: str, seconds: float
    ) -> None:
        process = await command.start(
            *arguments,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        assert process.stdout
        try:
            async with asyncio.timeout(seconds):
                async for line in process.stdout:
                    self.note(line.decode("utf-8", "replace").rstrip())
                code = await process.wait()
        except BaseException:
            process.kill()
            await process.wait()
            raise
        if code:
            raise RuntimeError(f"{Path(command.program).name} ended with {code}")


FAILURES = (OSError, RuntimeError, TimeoutError, json.JSONDecodeError, ValidationError)


class NvidiaRuntime:
    def __init__(
        self,
        bundle: Path,
        data: Path,
        note: Callable[[str], None],
        platform: str = sys.platform,
    ):
        """`bundle` is the folder nvidia-runtime beside the program."""
        self.bundle = bundle
        self.runtimes = data / "runtimes"
        self.cache = data / "cache"
        self.note = note
        self.platform = platform

    async def prepare(
        self, settings: Settings, command: DetectorCommand, report: Report
    ) -> DetectorCommand:
        """The command that runs the detector on the card, if there is one."""
        if not wanted(settings, self.platform) or not self.bundle.is_dir():
            return command
        card = await self._card()
        if not card:
            return command
        self.note(f"Using {card.name} with driver {card.driver}")
        if card.driver_branch < OLDEST_DRIVER:
            # Windows ML runs on an older driver too, so detection goes on.
            return replace(command, advice="nvidia_driver_old")
        try:
            return await self._prepared(card, report)
        except FAILURES as error:
            self.note(f"NVIDIA acceleration could not be made ready: {error}")
            raise Problem("nvidia_not_prepared", status=503) from error

    async def _card(self) -> Card | None:
        smi = DetectorCommand("nvidia-smi")
        try:
            process = await smi.start(
                "--query-gpu=uuid,name,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            listed, _ = await asyncio.wait_for(process.communicate(), 5)
        except (OSError, TimeoutError):
            # No driver that works, so no card to use.
            return None
        return usable_card(listed.decode("utf-8", "replace"))

    async def _prepared(self, card: Card, report: Report) -> DetectorCommand:
        runtime = read_json(self.bundle / "runtime.json")
        if not runtime:
            raise Problem("nvidia_files_missing", status=503)
        python = str(runtime["python"])
        locked = self.bundle / "pylock.cuda.toml"
        environment = _Environment(
            self.runtimes
            / "nvidia"
            / _identity(python.encode(), locked.read_bytes())[:20],
            self.bundle,
            {
                "CUDA_VISIBLE_DEVICES": card.uuid,
                "AI_DETECTOR_NVIDIA_DRIVER": card.driver,
                "UV_PYTHON_INSTALL_DIR": str(self.runtimes / "python"),
                "UV_CACHE_DIR": str(self.cache / "uv"),
                "UV_PYTHON_PREFERENCE": "only-managed",
                "UV_LINK_MODE": "hardlink",
                "MPLCONFIGDIR": str(self.cache / "matplotlib"),
            },
            self.note,
        )
        ready = environment.directory / "ready.json"
        if not ready.exists():
            report("nvidia_download")
            await self._install(environment, python, locked)
        report("nvidia_check")
        await environment.check("cuda")
        write_json(ready, {"python": python})
        command = environment.detector
        ampere = card.capability >= TENSORRT_FROM
        before = self._tensorrt_before(environment, card) if ampere else None

        async def finish(report: Report) -> bool:
            """Whether the detector can use TensorRT when it starts now."""
            faster = before is not None and await self._tensorrt(environment, before)
            try:
                await self._remove_earlier(environment, report)
            except FAILURES as error:
                self.note(f"An earlier environment could not be removed: {error}")
            return faster

        if before and not before.ready:
            return replace(command, later=partial(finish, self.note))
        if await finish(report):
            chosen = (*command.arguments, "--prefer-tensorrt")
            command = replace(command, arguments=chosen)
        return command

    async def _install(
        self, environment: _Environment, python: str, locked: Path
    ) -> None:
        environment.directory.parent.mkdir(parents=True, exist_ok=True)
        if not environment.python.exists():
            await environment.uv(
                *("venv", "--no-config", "--python", python),
                str(environment.directory),
                minutes=5,
            )
        await environment.uv(
            *("pip", "sync", "--no-config", "--python", str(environment.python)),
            *("--only-binary", ":all:", "--require-hashes", str(locked)),
            minutes=30,
        )

    @property
    def _tensorrt_lock(self) -> Path:
        return self.bundle / "pylock.tensorrt.toml"

    def _tensorrt_before(self, environment: _Environment, card: Card) -> _TensorRt:
        """What came of it before, for these packages, this card and its driver."""
        identity = _identity(
            card.driver.encode(), card.uuid.encode(), self._tensorrt_lock.read_bytes()
        )
        try:
            before = _TensorRt.model_validate(read_json(environment.tensorrt))
            if before.identity == identity:
                return before
        except (json.JSONDecodeError, ValidationError):
            pass
        return _TensorRt(identity=identity, ready=False)

    async def _tensorrt(self, environment: _Environment, before: _TensorRt) -> bool:
        """Whether the detector can use TensorRT, which is installed when it is
        not there yet."""
        if not before.ready and time.time() < before.retry_after:
            self.note("TensorRT failed less than a day ago; using CUDA without it")
            return False
        try:
            with _remembered(environment.tensorrt, before.identity):
                if not before.ready:
                    self.note("Installing TensorRT")
                    await environment.uv(
                        *("pip", "install", "--no-config"),
                        *("--python", str(environment.python), "--require-hashes"),
                        *("--only-binary", ":all:", "--no-binary", "tensorrt-cu13"),
                        *("-r", str(self._tensorrt_lock)),
                        minutes=240,
                        NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP="1",
                    )
                await environment.check("tensorrt")
            return True
        except FAILURES as error:
            self.note(f"TensorRT cannot be used, only CUDA: {error}")
            return False

    async def _remove_earlier(self, environment: _Environment, report: Report) -> None:
        """uv's cache holds the same files as an environment, by hard link, so
        what only the earlier one has goes there too, and first: afterwards
        nothing tells what it had."""
        for directory in environment.directory.parent.iterdir():
            if directory == environment.directory:
                continue
            report("nvidia_clean")
            earlier = replace(environment, directory=directory).packages
            if replaced := earlier - environment.packages:
                names = sorted({package.partition("-")[0] for package in replaced})
                await environment.uv(
                    *("cache", "clean", "--no-config"), *names, minutes=5
                )
            await asyncio.to_thread(shutil.rmtree, directory)


def _identity(*parts: bytes) -> str:
    return hashlib.sha256(b"".join(parts)).hexdigest()


@contextmanager
def _remembered(marker: Path, identity: str) -> Generator[None]:
    """Keeps for the next start how this went."""
    try:
        yield
    except FAILURES:
        again = time.time() + DAY
        outcome = _TensorRt(identity=identity, ready=False, retry_after=again)
        write_json(marker, outcome.model_dump())
        raise
    write_json(marker, _TensorRt(identity=identity, ready=True).model_dump())
