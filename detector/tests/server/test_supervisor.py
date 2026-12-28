"""The detector's process, as people and the server want it."""

import asyncio
import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aidetector.server.monitoring.supervisor import (
    WAITS,
    Around,
    DetectorCommand,
    Supervisor,
)
from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings.model import read

pytestmark = pytest.mark.anyio
PROGRAM = Path(__file__).parent / "programs" / "detector.py"
BARN = {
    "cameras": {"barn": {"name": "Barn", "source": "rtsp://camera.local/live"}},
    "detectors": {"detector-1": {"name": "Activity", "cameras": {"barn": {}}}},
}


class Data(Around):
    """The folder the detector runs in, and what it left there."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.shown = []
        self.beside_ended = 0
        self.preparing = asyncio.Event()
        self.prepared = asyncio.Event()
        self.prepared.set()
        self.later = None
        self.advice = None
        self.write("config.json", BARN)

    def write(self, name, value):
        (self.folder / name).write_text(json.dumps(value))

    @property
    def starts(self):
        file = self.folder / "starts.txt"
        return file.read_text().count("started") if file.exists() else 0

    async def begin(self):
        return read(json.loads((self.folder / "config.json").read_text()))

    async def prepare(self, settings, command, report):
        self.preparing.set()
        report("nvidia_download")
        await self.prepared.wait()
        return replace(command, later=self.later, advice=self.advice)

    async def beside(self, settings, tell):
        try:
            await asyncio.Event().wait()
        finally:
            self.beside_ended += 1

    def heard(self, message):
        self.shown.append(message.type)


class Pauses:
    """The waits before it starts again, which end when a test says so."""

    def __init__(self):
        self.waits: list[float] = []
        self.over = asyncio.Event()

    async def __call__(self, seconds):
        self.waits.append(seconds)
        await self.over.wait()
        self.over.clear()


@pytest.fixture
def pauses():
    return Pauses()


@pytest.fixture
def data(tmp_path):
    # With a space, as the folder of a person's own account may have.
    folder = tmp_path / "data folder"
    folder.mkdir()
    return Data(folder)


@pytest.fixture
async def serving(data, pauses):
    """Starts a server's supervisor; the one before it quits first."""
    running = []

    async def quit():
        for supervisor, task in running:
            supervisor.quit()
            await task
        running.clear()

    async def serve():
        await quit()
        command = DetectorCommand(sys.executable, (str(PROGRAM),))
        notes = Notes(data.folder / "app.json")
        supervisor = Supervisor(data.folder, notes, data, command, pauses)
        running.append((supervisor, asyncio.create_task(supervisor.run())))
        return supervisor

    yield serve
    await quit()


async def until(condition, within=10.0):
    async with asyncio.timeout(within):
        while not condition():
            await asyncio.sleep(0.01)


async def test_monitoring_starts_once_starts_again_when_asked_and_stops(serving, data):
    supervisor = await serving()
    assert supervisor.status().state == "paused"
    supervisor.start()
    supervisor.start()
    assert supervisor.status().state == "preparing"
    await until(lambda: data.shown)
    assert (data.starts, supervisor.status().state) == (1, "preparing")
    transcript = supervisor.transcript
    await until(lambda: "camera.local" in transcript.read())
    assert "secret" not in transcript.read()

    supervisor.restart("the settings changed")
    await until(lambda: data.starts == 2)
    assert "Starting again: the settings changed" in transcript.read()
    assert data.beside_ended == 1
    supervisor.stop()
    assert supervisor.status().state in {"stopping", "paused"}
    await until(lambda: supervisor.status().state == "paused")
    # It finished what it saw.
    assert (data.folder / "flushed.txt").read_text() == "flushed"
    assert supervisor.status().cameras[0].state == "unwatched"


async def test_what_a_running_detector_would_not_survive_waits_until_it_is_off(
    serving, data
):
    supervisor = await serving()

    async def clear():
        return "cleared"

    supervisor.start()
    await until(lambda: data.starts == 1)
    clearing = clear()
    with pytest.raises(Problem, match="pause_first"):
        await supervisor.while_off(clearing)
    clearing.close()
    supervisor.stop()
    await until(lambda: supervisor.status().state == "paused")
    assert await supervisor.while_off(clear()) == "cleared"


async def test_monitoring_goes_on_when_the_server_starts_again_unless_it_was_off(
    serving, data
):
    first = await serving()
    first.start()
    await until(lambda: data.starts == 1)
    second = await serving()
    await until(lambda: data.starts == 2)
    assert second.on
    assert "Resuming monitoring" in second.transcript.read()
    second.stop()
    third = await serving()
    await asyncio.sleep(0.05)
    assert (data.starts, third.status().state) == (2, "paused")


async def test_what_makes_it_impossible_to_start_is_told_and_tried_again(
    serving, data, pauses
):
    data.write("config.json", {**BARN, "detectors": {}})
    supervisor = await serving()
    supervisor.start()
    await until(lambda: pauses.waits)
    status = supervisor.status()
    assert (status.state, status.trouble.code) == ("failed", "nothing_to_monitor")
    data.write("config.json", BARN)
    pauses.over.set()
    await until(lambda: data.starts == 1)
    assert supervisor.status().trouble is None


async def test_a_detector_that_ends_is_started_again_ever_later_until_it_is_switched_off(
    serving, data, pauses
):
    data.write("fixture-options.json", {"exit": 3})
    supervisor = await serving()
    supervisor.start()
    for number, wait in enumerate([*WAITS, WAITS[-1]], 1):
        await until(lambda number=number: len(pauses.waits) == number)
        assert pauses.waits[-1] == wait
        status = supervisor.status()
        assert (status.state, status.on) == ("failed", True)
        assert status.trouble.code == "detector_stopped"
        assert status.trouble.params == {"exit": 3}
        assert status.again_at is not None
        assert status.failing == (number >= len(WAITS))
        pauses.over.set()
    await until(lambda: len(pauses.waits) == 7)
    supervisor.stop()
    status = supervisor.status()
    assert (status.state, status.again_at, status.trouble) == ("paused", None, None)
    starts = data.starts
    pauses.over.set()
    await asyncio.sleep(0.05)
    assert data.starts == starts


async def test_what_makes_detection_faster_is_told_while_it_runs_without(serving, data):
    data.advice = "nvidia_driver_old"
    record = {"event": "notice", "reason": "no_downloaded_acceleration"}
    at = datetime.now(UTC).isoformat()
    data.write("fixture-options.json", {"status": [{**record, "at": at}]})
    supervisor = await serving()
    supervisor.start()
    await until(lambda: supervisor.progress.notice)
    # What a person can do about it goes before what the detector says of it.
    status = supervisor.status()
    assert (status.notice, status.trouble) == ("nvidia_driver_old", None)
    data.advice = None
    supervisor.restart("the driver was updated")
    await until(lambda: supervisor.status().notice == "no_downloaded_acceleration")


async def test_why_the_detector_could_not_get_ready_is_the_trouble(
    serving, data, pauses
):
    record = {"event": "preparation_failed", "reason": "model_unreachable"}
    at = datetime.now(UTC).isoformat()
    data.write("fixture-options.json", {"exit": 1, "status": [{**record, "at": at}]})
    supervisor = await serving()
    supervisor.start()
    await until(lambda: pauses.waits)
    assert supervisor.status().trouble.code == "model_unreachable"


async def test_switching_on_while_it_waits_starts_it_at_once(serving, data, pauses):
    data.write("fixture-options.json", {"exit": 3})
    supervisor = await serving()
    supervisor.start()
    await until(lambda: pauses.waits)
    data.write("fixture-options.json", {})
    supervisor.start()
    await until(lambda: data.shown and supervisor.status().trouble is None)
    assert supervisor.status().again_at is None


async def test_switching_off_does_not_wait_until_the_computer_is_made_ready(
    serving, data
):
    data.prepared.clear()
    supervisor = await serving()
    supervisor.start()
    await data.preparing.wait()
    assert supervisor.status().preparing.step == "nvidia_download"
    supervisor.stop()
    await until(lambda: supervisor.status().state == "paused")
    data.prepared.set()
    await asyncio.sleep(0.05)
    assert data.starts == 0


async def test_what_makes_it_faster_is_installed_while_it_runs_and_then_used(
    serving, data
):
    installs, installed = [], asyncio.Event()

    async def later():
        try:
            installs.append("begun")
            await installed.wait()
            installs.append("done")
            data.later = None
            return True
        except asyncio.CancelledError:
            installs.append("ended")
            raise

    data.later = later
    supervisor = await serving()
    supervisor.start()
    await until(lambda: data.starts == 1 and installs)
    # Other settings leave it going, and switching off ends it.
    supervisor.restart("the settings changed")
    await until(lambda: data.starts == 2)
    assert installs == ["begun"]
    supervisor.stop()
    await until(lambda: "ended" in installs)
    supervisor.start()
    await until(lambda: data.starts == 3 and len(installs) == 3)
    installed.set()
    await until(lambda: data.starts == 4)
    assert installs == ["begun", "ended", "begun", "done"]


async def test_a_detector_that_does_not_stop_as_it_should_is_told(serving, data):
    data.write("fixture-options.json", {"stop_exit": 4})
    supervisor = await serving()
    supervisor.start()
    await until(lambda: data.shown)
    supervisor.stop()
    await until(lambda: supervisor.status().state == "paused")
    trouble = supervisor.status().trouble
    assert (trouble.code, trouble.params) == ("detector_stop_failed", {"exit": 4})
