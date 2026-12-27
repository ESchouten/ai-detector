"""The server as a program of its own."""

import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timedelta
from functools import partial

import httpx
import psutil
import pytest

from aidetector.server.main import CANNOT_LISTEN, PORTS, listen
from tests.server.fakes import FORMER_GOOGLE_MODELS, program
from tests.server.test_api import until


@pytest.fixture
def serve(tmp_path):
    """Starts it as the desktop app does, until it says that it is ready."""
    environment = {
        **os.environ,
        "AIDETECTOR_DATA_DIR": str(tmp_path),
        "AIDETECTOR_EXECUTABLE": str(program(tmp_path, "detector")),
    }
    started = []

    def start(*arguments: str, **options) -> subprocess.Popen:
        server = subprocess.Popen(
            [sys.executable, "-m", "aidetector", "--serve", "--attached"]
            + ["--host", "127.0.0.1", *arguments],
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            **options,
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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX limits")
def test_a_disk_without_room_does_not_keep_monitoring_off(serve, tmp_path, port):
    import resource

    barn = {"name": "Barn", "source": "rtsp://camera.local/live"}
    heat = {"name": "Heat", "cameras": {"barn": {}}}
    settings = {
        "cameras": {"barn": barn},
        "detectors": {"detector-1": heat},
        "ai_connections": {"google": {"model": FORMER_GOOGLE_MODELS}},
    }
    (tmp_path / "config.json").write_text(json.dumps(settings))
    (tmp_path / "app.json").write_text(json.dumps({"monitoring": True}))
    ended = datetime.now().astimezone() - timedelta(hours=1)
    history = tmp_path / "history"
    history.mkdir()
    (history / "alive").write_text(ended.isoformat())
    watched = {"at": ended.isoformat(), "camera": "barn", "state": "watched"}
    (history / f"{ended.date()}.jsonl").write_text(json.dumps(watched) + "\n")

    # Every file is full after sixteen bytes, also one that pytest keeps errors in.
    full = partial(resource.setrlimit, resource.RLIMIT_FSIZE, (16, 16))
    server = serve("--port", str(port), preexec_fn=full, stderr=subprocess.DEVNULL)
    server.stdout.readline()
    with httpx.Client(base_url=f"http://127.0.0.1:{port}/api/v1") as app:
        starts = tmp_path / "starts.txt"
        until(starts.exists)
        assert app.post("/monitoring/stop").json()["on"] is False
        until(lambda: app.get("/monitoring").json()["state"] == "paused")
        starts.unlink()
        assert app.post("/monitoring/start").json()["on"]
        until(starts.exists)
    server.communicate("quit\n", timeout=30)
    assert server.returncode == 0


def test_it_takes_the_first_port_that_is_free_and_says_when_none_is(serve, port):
    with listen("127.0.0.1", [port]), listen("127.0.0.1", [port, 0]) as second:
        assert second.getsockname()[1] != port
        with pytest.raises(OSError):
            listen("127.0.0.1", [port])
        server = serve("--port", str(port))
        server.communicate(timeout=30)
        assert server.returncode == CANNOT_LISTEN
