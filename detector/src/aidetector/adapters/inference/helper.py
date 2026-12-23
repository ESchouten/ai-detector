"""Do a piece of work in a process of its own.

Native code that looks for hardware or prepares a model may crash, hang or clash
with other libraries, and that must not end monitoring. A helper runs one
function and ends; what it prints, native code included, comes in this
process's log.
"""

import faulthandler
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from importlib import import_module
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from types import FunctionType
from typing import Any, cast

logger = logging.getLogger(__name__)
TRACE_INTERVAL = 60.0
# The helper gets this process's import path: the environment for NVIDIA cards on
# Windows does not have this package installed.
_START = (
    "import sys; sys.path[:] = sys.argv[2:]; "
    "from aidetector.adapters.inference.helper import main; "
    "raise SystemExit(main(sys.argv[1]))"
)


def run_helper[T](
    task: Callable[..., T], *arguments: Any, timeout: float, stop: Event | None = None
) -> T:
    """What `task`, a function of a module, returns for `arguments`; both are
    plain JSON. Raises a RuntimeError when it fails or crashes, a TimeoutError
    after `timeout` seconds and a KeyboardInterrupt once `stop` is set."""
    function = cast(FunctionType, task)
    name = function.__name__
    with TemporaryDirectory(
        prefix="aidetector-helper-", ignore_cleanup_errors=True
    ) as directory:
        folder, output = Path(directory), Path(directory, "output.log")
        request = [function.__module__, function.__qualname__, arguments]
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
        with (
            output.open("wb") as written,
            output.open(encoding="utf-8", errors="replace") as printed,
            subprocess.Popen(
                _command(directory),
                stdin=subprocess.PIPE,
                stdout=written,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW
                if sys.platform == "win32"
                else 0,
            ) as process,
        ):
            logger.info("Helper %s started; pid=%d", name, process.pid)

            def relay() -> None:
                if text := printed.read().strip():
                    logger.info("Helper %s:\n%s", name, text)

            started = monotonic()
            try:
                while process.poll() is None:
                    if stop is not None and stop.is_set():
                        raise KeyboardInterrupt
                    if monotonic() - started > timeout:
                        raise TimeoutError(
                            f"Helper {name} took longer than {timeout:.0f} seconds"
                        )
                    relay()
                    sleep(0.1)
            finally:
                process.kill()
                process.wait()
                relay()
        if process.returncode:
            raise RuntimeError(f"Helper {name} exited with status {process.returncode}")
        return json.loads((folder / "answer.json").read_text(encoding="utf-8"))


def _command(directory: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--helper", directory]
    return [sys.executable, "-I", "-c", _START, directory, *sys.path]


def main(directory: str) -> int:
    """All that the helper process does."""
    # An import can hang in native code without any exception.
    faulthandler.enable()
    faulthandler.dump_traceback_later(TRACE_INTERVAL, repeat=True)
    for stream in (sys.stdout, sys.stderr):
        # A helper that is ended writes nothing more, so what it says goes out by line.
        cast(TextIOWrapper, stream).reconfigure(encoding="utf-8", line_buffering=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    Thread(target=_exit_with_parent, daemon=True, name="parent").start()
    folder = Path(directory)
    module, name, arguments = json.loads(
        (folder / "request.json").read_text(encoding="utf-8")
    )
    try:
        logger.info("Importing %s", module)
        task = getattr(import_module(module), name)
        # Such a dump reads the stacks without the GIL: during the export of a
        # model, which is mostly Python, one crashed the helper.
        faulthandler.cancel_dump_traceback_later()
        answer = task(*arguments)
    except Exception:
        logger.exception("%s failed", name)
        return 1
    (folder / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    return 0


def _exit_with_parent() -> None:
    # The parent keeps this pipe open, so its end says that the parent is gone.
    # Blocking stdin reads can deadlock NumPy's native import on Windows:
    # https://github.com/numpy/numpy/issues/24290
    descriptor = sys.stdin.fileno()
    os.set_blocking(descriptor, False)
    while True:
        try:
            if not os.read(descriptor, 1):
                os._exit(1)
        except BlockingIOError:
            sleep(0.25)
