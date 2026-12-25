import pytest
from fastapi.testclient import TestClient

from aidetector.server.api.app import create_app
from aidetector.server.installation import Installation
from aidetector.server.monitoring.supervisor import DetectorCommand
from aidetector.server.paths import Paths
from tests.server.fakes import Outside, program


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def outside():
    return Outside()


@pytest.fixture
def installation(tmp_path, outside, monkeypatch):
    programs, data = tmp_path / "programs", tmp_path / "data"
    programs.mkdir()
    data.mkdir()
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(program(programs, "ffmpeg")))
    detector = DetectorCommand(str(program(programs, "detector")))
    return Installation(Paths(data), outside.client(), detector)


@pytest.fixture
def app(installation):
    return create_app(installation)


@pytest.fixture
def local(app):
    """The app on this computer, while the server runs."""
    with TestClient(
        app, "http://localhost/api/v1", client=("127.0.0.1", 50000)
    ) as client:
        yield client


@pytest.fixture
def phone(app, local):
    """A phone on the farm's network, not paired yet."""
    at = "http://192.168.1.5:8070/api/v1"
    return TestClient(app, at, client=("192.168.1.9", 50000))
