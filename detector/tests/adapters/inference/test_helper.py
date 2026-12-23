import json
import logging
import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import psutil
import pytest

from aidetector.adapters.inference.helper import run_helper
from tests.support import helper_tasks


@pytest.fixture(autouse=True)
def log(caplog):
    caplog.set_level(logging.INFO)


def ended(file: Path) -> bool:
    helper = int(file.read_text())
    assert helper != os.getpid()
    # On Windows a virtual environment starts Python through another process,
    # and ends it a moment later.
    with suppress(psutil.NoSuchProcess):
        psutil.Process(helper).wait(timeout=5)
    return not psutil.pid_exists(helper)


def test_a_helper_returns_the_answer_and_its_output_comes_in_the_log(caplog):
    assert run_helper(helper_tasks.tell, "moo é", timeout=30) == {"told": "moo é"}
    assert "printed é" in caplog.text
    assert "written by native code" in caplog.text


@pytest.mark.parametrize(
    ("task", "status", "logged"),
    [
        (helper_tasks.fail, "status 1", "ValueError: it does not work"),
        (helper_tasks.crash, "status 47", "Helper crash started"),
    ],
)
def test_a_task_that_fails_or_crashes_ends_only_its_helper(
    caplog, task, status, logged
):
    with pytest.raises(RuntimeError, match=status):
        run_helper(task, timeout=30)
    assert logged in caplog.text


def test_a_helper_that_takes_too_long_is_ended(tmp_path, caplog):
    file = tmp_path / "pid"
    with pytest.raises(TimeoutError, match="longer than 3 seconds"):
        run_helper(helper_tasks.hang, str(file), timeout=3)
    assert ended(file)
    assert "hanging" in caplog.text


def test_a_helper_ends_when_monitoring_is_stopped(tmp_path):
    file, stop = tmp_path / "pid", Event()

    def stop_once_started():
        deadline = monotonic() + 20
        while not (file.exists() and file.read_text()) and monotonic() < deadline:
            sleep(0.01)
        stop.set()

    Thread(target=stop_once_started).start()
    with pytest.raises(KeyboardInterrupt):
        run_helper(helper_tasks.hang, str(file), timeout=30, stop=stop)
    assert ended(file)


def test_a_helper_that_cannot_start_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-python"))
    with pytest.raises(OSError):
        run_helper(helper_tasks.tell, "moo", timeout=30)


def test_a_helper_that_hangs_in_an_import_says_where_and_ends_with_its_parent(tmp_path):
    (tmp_path / "request.json").write_text(
        json.dumps(["tests.support.stalled_import", "stalled", []])
    )
    log = tmp_path / "log"
    start = (
        "import sys; sys.path[:] = sys.argv[2:]; "
        "from aidetector.adapters.inference import helper; "
        "helper.TRACE_INTERVAL = 0.05; helper.main(sys.argv[1])"
    )
    with (
        log.open("wb") as output,
        subprocess.Popen(
            [sys.executable, "-c", start, str(tmp_path), *sys.path],
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as process,
    ):
        try:
            deadline = monotonic() + 20
            while (printed := log.read_text()).count("Timeout (") < 2:
                assert monotonic() < deadline and process.poll() is None, printed
                sleep(0.01)
            assert "stalled_import.py" in printed
            process.stdin.close()
            assert process.wait(timeout=10) == 1
        finally:
            process.kill()
