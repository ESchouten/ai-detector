"""The computer does not fall asleep by itself while the detector watches. Its
screen may still go dark, and a laptop that is closed still sleeps."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager

CONTINUOUS = 0x80000000
SYSTEM_REQUIRED = 0x00000001


def _keeper() -> list[str]:
    """The system's own program for this, which ends with this one."""
    this = str(os.getpid())
    if sys.platform == "darwin":
        return ["caffeinate", "-i", "-w", this]
    return [
        "systemd-inhibit",
        "--what=idle:sleep",
        "--who=AI Detector",
        "--why=Watching the cameras",
        *("tail", "-f", f"--pid={this}", "/dev/null"),
    ]


@contextmanager
def awake() -> Generator[None]:
    if sys.platform == "win32":
        import ctypes

        ask = ctypes.windll.kernel32.SetThreadExecutionState
        ask(CONTINUOUS | SYSTEM_REQUIRED)
        try:
            yield
        finally:
            ask(CONTINUOUS)
        return
    # A frozen program has libraries of its own, which are not for the system's.
    environment = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    try:
        keeper = subprocess.Popen(
            _keeper(),
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        # A container does not sleep, and has no such program.
        yield
        return
    try:
        yield
    finally:
        keeper.terminate()
        keeper.wait()
