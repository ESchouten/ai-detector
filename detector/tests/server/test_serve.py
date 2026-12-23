import json
import os
import socket
import subprocess
import sys

import psutil

from tests.server.conftest import program


def test_a_server_started_by_the_desktop_app_stops_when_told(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    environment = {
        **os.environ,
        "AIDETECTOR_DATA_DIR": str(tmp_path / "data"),
        "AIDETECTOR_EXECUTABLE": str(program(tmp_path, "detector")),
    }
    server = subprocess.Popen(
        [sys.executable, "-m", "aidetector", "--serve", "--attached"]
        + ["--host", "127.0.0.1", "--port", str(port)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert server.stdout.readline().startswith(
            f"AI Detector is ready at http://127.0.0.1:{port}/"
        )
        noted = json.loads((tmp_path / "data" / "server.json").read_text())
        # On Windows a virtual environment's python.exe starts the interpreter
        # as its child.
        started = {server.pid, *(c.pid for c in psutil.Process(server.pid).children())}
        assert noted["port"] == port and noted["pid"] in started

        server.communicate("quit\n", timeout=30)

        assert server.returncode == 0
        assert not (tmp_path / "data" / "server.json").exists()
    finally:
        if server.poll() is None:
            server.kill()
