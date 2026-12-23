"""The server as a program of its own."""

import json
import os
import socket
import subprocess
import sys

import httpx
import psutil
import pytest

from aidetector.server.main import CANNOT_LISTEN, PORTS, listen
from tests.server.fakes import program

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX programs")


@pytest.fixture
def serve(tmp_path):
    """Starts it as the desktop app does, until it says that it is ready."""
    environment = {
        **os.environ,
        "AIDETECTOR_DATA_DIR": str(tmp_path),
        "AIDETECTOR_EXECUTABLE": str(program(tmp_path, "detector")),
    }
    started = []

    def start(*arguments: str) -> subprocess.Popen:
        server = subprocess.Popen(
            [sys.executable, "-m", "aidetector", "--serve", "--attached"]
            + ["--host", "127.0.0.1", *arguments],
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        started.append(server)
        return server

    yield start
    for server in started:
        server.kill()
        server.communicate()


@pytest.fixture
def port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_server_of_the_desktop_app_says_where_it_is_and_stops_when_told(
    serve, tmp_path, port
):
    server = serve("--port", str(port))
    at = f"http://127.0.0.1:{port}"
    assert server.stdout.readline() == f"AI Detector is ready at {at}\n"
    noted = json.loads((tmp_path / "server.json").read_text())
    processes = {server.pid, *(c.pid for c in psutil.Process(server.pid).children())}
    assert noted["port"] == port and noted["pid"] in processes
    assert httpx.get(f"{at}/api/v1/access").json()["device"] == "local"

    server.communicate("quit\n", timeout=30)
    assert server.returncode == 0
    assert not (tmp_path / "server.json").exists()


def test_it_stops_when_the_desktop_app_is_gone(serve, port):
    server = serve("--port", str(port))
    server.stdout.readline()
    server.communicate(timeout=30)
    assert server.returncode == 0


def test_a_port_that_version_1_0_moved_to_is_left_to_agrigate(serve, tmp_path):
    notes = tmp_path / "app.json"
    notes.write_text(json.dumps({"port": 8080}))
    serve().stdout.readline()
    noted = json.loads((tmp_path / "server.json").read_text())["port"]
    assert noted in PORTS and not 8080 <= noted <= 8099


def test_it_takes_the_first_port_that_is_free_and_says_when_none_is(serve, port):
    with listen("127.0.0.1", [port]), listen("127.0.0.1", [port, 0]) as second:
        assert second.getsockname()[1] != port
        with pytest.raises(OSError):
            listen("127.0.0.1", [port])
        server = serve("--port", str(port))
        server.communicate(timeout=30)
        assert server.returncode == CANNOT_LISTEN
