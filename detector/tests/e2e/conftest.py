"""The real programs on this computer: a camera, Telegram, and the server with
its detector. What they say is kept in .reports/e2e for when a test fails."""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import imageio_ffmpeg
import pytest

from tests.e2e.telegram import Telegram

CLIP = Path(__file__).parent / "sprong24.mp4"


@pytest.fixture(autouse=True)
def no_external_network():
    """These programs talk over the network, as on a farm."""


def until(there, what: str, seconds: float = 60):
    """What `there` gives once that is something."""
    end = time.monotonic() + seconds
    while not (found := there()):
        assert time.monotonic() < end, f"There was no {what} within {seconds} seconds"
        time.sleep(0.25)
    return found


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def running(command: list, log: Path, says: str, **options):
    """A program, once it says that it is ready."""

    def ready() -> bool:
        assert process.poll() is None, log.read_text()
        return says in log.read_text()

    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=output, stderr=output, **options)
    try:
        until(ready, f"{says!r} in {log.name}")
        yield
    finally:
        process.terminate()
        process.wait(60)


@pytest.fixture
def reports():
    folder = Path(__file__).parents[2] / ".reports/e2e"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def telegram(tmp_path):
    telegram = Telegram(tmp_path)
    yield telegram
    telegram.close()


@pytest.fixture
def camera(tmp_path, reports):
    """The address of a camera that sees a mounting again and again. MediaMTX,
    which has to be on the PATH, has FFmpeg play it when somebody looks."""
    if not shutil.which("mediamtx"):
        pytest.skip("Needs mediamtx on the PATH")
    address = f"127.0.0.1:{free_port()}"
    play = (
        f"'{imageio_ffmpeg.get_ffmpeg_exe()}' -loglevel error -re -stream_loop -1 "
        f"-i '{CLIP}' -an -vf scale=1280:-2,fps=15 -c:v libx264 -preset veryfast "
        f"-tune zerolatency -g 30 -f rtsp -rtsp_transport tcp rtsp://{address}/barn"
    )
    settings = {
        "rtspAddress": address,
        "rtspTransports": ["tcp"],
        **dict.fromkeys(("rtmp", "hls", "webrtc", "srt", "moq"), False),
        "paths": {"barn": {"runOnDemand": play, "runOnDemandRestart": True}},
    }
    # JSON is YAML too.
    file = tmp_path / "mediamtx.yml"
    file.write_text(json.dumps(settings))
    with running(["mediamtx", file], reports / "camera.log", "started with listeners"):
        yield f"rtsp://{address}/barn"


@pytest.fixture
def server(tmp_path, telegram, reports):
    """Its address and its data folder."""
    data, port = tmp_path / "data", free_port()
    command = [sys.executable, "-m", "aidetector", "--serve", "--host", "127.0.0.1"]
    command += ["--port", str(port), "--data-dir", str(data)]
    environment = os.environ | telegram.environment
    try:
        with running(command, reports / "server.log", "is ready", env=environment):
            yield f"http://127.0.0.1:{port}", data
    finally:
        shutil.copytree(data / "logs", reports / "logs", dirs_exist_ok=True)
