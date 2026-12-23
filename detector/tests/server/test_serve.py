import json
import os
import socket
import subprocess
import sys

import psutil
import pytest

from tests.server.conftest import program


@pytest.fixture
def serve(tmp_path):
    """The server as a program, which has said that it is ready."""
    environment = {
        **os.environ,
        "AIDETECTOR_DATA_DIR": str(tmp_path),
        "AIDETECTOR_EXECUTABLE": str(program(tmp_path, "detector")),
    }
    started = []

    def start(*arguments: str) -> tuple[subprocess.Popen, dict]:
        server = subprocess.Popen(
            [sys.executable, "-m", "aidetector", "--serve", "--attached"]
            + ["--host", "127.0.0.1", *arguments],
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        started.append(server)
        ready = server.stdout.readline()
        noted = json.loads((tmp_path / "server.json").read_text())
        assert ready == f"AI Detector is ready at http://127.0.0.1:{noted['port']}/\n"
        return server, noted

    yield start
    for server in started:
        server.kill()
        server.communicate()


def test_a_server_started_by_the_desktop_app_stops_when_told(serve, tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server, noted = serve("--port", str(port))
    # On Windows a virtual environment's python.exe starts the interpreter
    # as its child.
    processes = {server.pid, *(c.pid for c in psutil.Process(server.pid).children())}
    assert noted["port"] == port and noted["pid"] in processes

    server.communicate("quit\n", timeout=30)

    assert server.returncode == 0
    assert not (tmp_path / "server.json").exists()


def test_a_port_that_version_1_0_moved_to_is_left_to_agrigate(serve, tmp_path):
    notes = tmp_path / "app.json"
    notes.write_text(json.dumps({"port": 8080}))
    _, noted = serve()
    assert noted["port"] in {80, *range(8070, 8080)}
    assert json.loads(notes.read_text())["port"] == noted["port"]
