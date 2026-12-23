import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import pytest

from tests.e2e.telegram import FakeTelegram

CLIP = Path(__file__).parent / "sprong24.mp4"


@pytest.fixture(autouse=True)
def no_external_network():
    """This test runs the real programs, which talk over the network, as on a farm."""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def until(check, timeout: float, what: str, running=()):
    """`check`'s answer once it has one; fails when one of `running` ended first."""
    deadline = time.monotonic() + timeout
    while not (answer := check()):
        for process in running:
            if process.poll() is not None:
                raise AssertionError(
                    f"{process.args[0]} ended while waiting for {what}"
                )
        if time.monotonic() > deadline:
            raise AssertionError(f"Timed out waiting for {what}")
        time.sleep(0.25)
    return answer


def started(command, log: Path, **options):
    with log.open("w") as output:
        return subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, **options
        )


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.fixture
def reports():
    """What is kept for CI to upload when the test fails."""
    folder = Path(__file__).parents[2] / ".reports" / "e2e"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def telegram(tmp_path):
    fake = FakeTelegram(tmp_path)
    yield fake
    fake.close()


@pytest.fixture
def camera(tmp_path, reports):
    """A camera on this computer: mediamtx (on the PATH) plays the mounting clip over
    RTSP, in a loop, as a farm camera shows it."""
    if not shutil.which("mediamtx"):
        pytest.skip("Needs mediamtx on the PATH")
    port = free_port()
    configuration = tmp_path / "mediamtx.yml"
    configuration.write_text(
        "\n".join(
            [
                f"rtspAddress: 127.0.0.1:{port}",
                "rtspTransports: [tcp]",
                *[
                    f"{protocol}: no"
                    for protocol in ("rtmp", "hls", "webrtc", "srt", "moq")
                ],
                "paths:",
                "  barn:",
                "",
            ]
        )
    )
    server_log = reports / "mediamtx.log"
    server = started(["mediamtx", str(configuration)], server_log, cwd=tmp_path)
    until(lambda: "listener opened" in server_log.read_text() or "started with listeners" in server_log.read_text(), 30, "mediamtx", [server])  # fmt: skip
    url = f"rtsp://127.0.0.1:{port}/barn"
    publisher = started(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-re",
            "-stream_loop",
            "-1",
            "-i",
            str(CLIP),
            "-an",
            "-vf",
            "scale=1280:-2,fps=15",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "zerolatency",
            "-g",
            "30",
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            url,
        ],  # fmt: skip
        reports / "publisher.log",
    )
    until(lambda: "is publishing to path 'barn'" in server_log.read_text(), 30, "the camera", [server, publisher])  # fmt: skip
    yield url
    stop(publisher)
    stop(server)


@pytest.fixture
def served(tmp_path, telegram, reports):
    """`aidetector --serve` from this checkout, with a data folder of its own."""
    data = tmp_path / "data"
    port = free_port()
    environment = {**os.environ, **telegram.env}
    environment.pop("AIDETECTOR_EXECUTABLE", None)
    server = started(
        [
            sys.executable,
            "-m",
            "aidetector",
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--data-dir",
            str(data),
        ],  # fmt: skip
        reports / "server.log",
        env=environment,
    )
    until(lambda: "is ready" in (reports / "server.log").read_text(), 60, "the server", [server])  # fmt: skip
    yield f"http://127.0.0.1:{port}", data, server
    stop(server)
    if (data / "logs").is_dir():
        shutil.copytree(data / "logs", reports / "logs", dirs_exist_ok=True)
