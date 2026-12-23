"""The detector process, started, stopped and restarted by the server alone."""

import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.supervisor import DetectorCommand, Supervisor

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(
        sys.platform == "win32", reason="the fake detector is a POSIX program"
    ),
]
PROGRAM = Path(__file__).parent / "programs" / "detector.py"
BARN = {
    "cameras": {"barn": {"name": "Barn", "source": "rtsp://camera.local/live"}},
    "detectors": {"detector-1": {"name": "Activity", "cameras": {"barn": {}}}},
}


class Pauses:
    """The waits before restarts, which end when the test says so."""

    def __init__(self):
        self.waits: list[float] = []
        self.go = asyncio.Event()

    async def __call__(self, seconds):
        self.waits.append(seconds)
        await self.go.wait()
        self.go.clear()


@pytest.fixture
def data(tmp_path):
    # A space in the folder name, as a farmer's own user folder may have.
    directory = tmp_path / "data folder"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(BARN))
    return directory


@pytest.fixture
async def started(data):
    made = []

    def supervisor(pauses=None):
        made.append(
            Supervisor(
                data,
                Notes(data / "app.json"),
                DetectorCommand(sys.executable, (str(PROGRAM),)),
                pauses or Pauses(),
            )
        )
        return made[-1]

    yield supervisor
    for supervisor in made:
        await supervisor.stop(disable=False)


def options(data, **chosen):
    (data / "fixture-options.json").write_text(json.dumps(chosen))


def starts(data):
    try:
        return (data / "starts.txt").read_text().count("started")
    except FileNotFoundError:
        return 0


async def until(condition, within=10.0):
    async with asyncio.timeout(within):
        while not condition():
            await asyncio.sleep(0.02)


async def test_starting_twice_starts_once_new_settings_restart_it_and_pausing_ends_resuming(
    started, data
):
    supervisor = started()
    await supervisor.initialize()
    assert not supervisor.monitoring
    await asyncio.gather(supervisor.start(), supervisor.start())
    await until(lambda: "camera.local" in supervisor.transcript.read())
    assert supervisor.status().phase == "running"
    assert supervisor.monitoring
    assert "secret" not in supervisor.transcript.read()
    with pytest.raises(Problem, match="pause_first"):
        await supervisor.while_stopped(lambda: asyncio.sleep(0))
    assert starts(data) == 1

    await supervisor.apply()
    await until(lambda: starts(data) == 2)
    assert (
        "Restart requested: detector settings changed" in supervisor.transcript.read()
    )
    await supervisor.stop()
    assert "Stop requested: Monitoring disabled" in supervisor.transcript.read()
    assert (data / "flushed.txt").read_text() == "flushed"
    assert supervisor.status().phase == "stopped"

    async def clear():
        return "cache cleared"

    assert await supervisor.while_stopped(clear) == "cache cleared"
    assert not Notes(data / "app.json").monitoring
    reopened = started()
    await reopened.initialize()
    assert reopened.status().phase == "stopped"


async def test_a_server_that_quits_while_monitoring_resumes_it_at_its_next_start(
    started, data
):
    first = started()
    await first.start()
    await until(lambda: starts(data) == 1)
    await first.stop(disable=False)
    assert Notes(data / "app.json").monitoring
    second = started()
    await second.initialize()
    await until(lambda: starts(data) == 2)
    assert second.status().phase == "running"


async def test_settings_without_a_detector_fail_visibly(started, data):
    (data / "config.json").write_text(json.dumps({**BARN, "detectors": {}}))
    supervisor = started()
    await supervisor.start()
    status = supervisor.status()
    assert (status.phase, status.trouble.code) == ("failed", "nothing_to_monitor")
    assert starts(data) == 0


async def test_an_unexpected_exit_is_retried_ever_later_and_a_pause_cancels_the_retry(
    started, data
):
    options(data, exit=3)
    pauses = Pauses()
    supervisor = started(pauses)
    await supervisor.start()
    for wait in [2, 4, 8, 16, 30, 30]:
        await until(lambda wait=wait: pauses.waits[-1:] == [wait])
        status = supervisor.status()
        assert (status.phase, status.trouble.code, status.monitoring) == (
            "failed",
            "detector_stopped",
            True,
        )
        assert status.trouble.params["exit"] == 3
        assert status.restart_at is not None
        pauses.go.set()
    assert supervisor.status().failing
    await supervisor.stop()
    count = starts(data)
    pauses.go.set()
    await asyncio.sleep(0.2)
    assert starts(data) == count
    assert not supervisor.monitoring
    assert supervisor.status().restart_at is None


async def test_a_failed_preparation_is_the_reason_until_a_retry_gets_further(
    started, data
):
    at = datetime.now(UTC).isoformat()
    options(
        data,
        exit=1,
        status=[
            {"event": "preparation_failed", "at": at, "reason": "model_unreachable"}
        ],
    )
    pauses = Pauses()
    supervisor = started(pauses)
    await supervisor.start()
    await until(lambda: pauses.waits == [2])
    assert supervisor.status().trouble.code == "model:model_unreachable"
    options(data)
    pauses.go.set()
    await until(lambda: supervisor.status().phase == "running")
    assert supervisor.status().trouble is None


async def test_a_start_by_hand_starts_again_at_once(started, data):
    options(data, exit=3)
    pauses = Pauses()
    supervisor = started(pauses)
    await supervisor.start()
    await until(lambda: pauses.waits == [2])
    options(data)
    await supervisor.start()
    await until(lambda: supervisor.status().phase == "running")
    assert supervisor.status().restart_at is None


async def test_a_detector_that_does_not_stop_cleanly_is_told(started, data):
    options(data, stop_exit=4)
    supervisor = started()
    await supervisor.start()
    await until(lambda: starts(data) == 1)
    with pytest.raises(Problem, match="detector_stop_failed"):
        await supervisor.stop()
    assert not supervisor.monitoring
