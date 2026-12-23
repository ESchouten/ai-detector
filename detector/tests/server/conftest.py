import stat
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from aidetector.server.api import create_app
from aidetector.server.app import Server
from aidetector.server.paths import Paths

PROGRAMS = Path(__file__).parent / "programs"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def program(directory: Path, name: str) -> Path:
    """One of the programs in place of the real ones, runnable as itself."""
    path = directory / name
    path.write_text(f"#!{sys.executable}\n" + (PROGRAMS / f"{name}.py").read_text())
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class Outside:
    """The services the server asks over HTTP, each answering from `replies` by host."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.replies = {
            "api.github.com": lambda request: httpx.Response(200, json=[]),
            "ntfy.sh": lambda request: httpx.Response(200, json={}),
            # Where the presets' models are published.
            "github.com": lambda request: httpx.Response(206, content=b"m"),
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.get(request.url.host)
        assert reply, f"Unexpected request to {request.url.host}"
        return reply(request)

    def to(self, host):
        return [request for request in self.requests if request.url.host == host]


@pytest.fixture
def outside():
    return Outside()


@pytest.fixture
def server(tmp_path, outside, monkeypatch):
    programs = tmp_path / "programs"
    programs.mkdir()
    monkeypatch.setenv("AIDETECTOR_EXECUTABLE", str(program(programs, "detector")))
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(program(programs, "ffmpeg")))
    data = tmp_path / "data"
    data.mkdir()
    return Server(
        Paths(data), httpx.AsyncClient(transport=httpx.MockTransport(outside))
    )


@pytest.fixture
def app(server):
    return create_app(server)


@pytest.fixture
def local(app):
    """The app on this computer, while the server runs."""
    with TestClient(
        app, base_url="http://localhost", client=("127.0.0.1", 50000)
    ) as client:
        yield client


@pytest.fixture
def phone(app, local):
    """A phone on the farm's network, not paired yet."""
    return TestClient(app, base_url="http://192.168.1.5", client=("192.168.1.9", 50000))
