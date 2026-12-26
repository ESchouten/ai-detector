import os
import socket

import pytest

from aidetector.adapters.inference.prepared_models import PreparedModels

# The SDK installs nothing by itself.
os.environ["ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"
# Side by side, tests that each compute on every core only wait for one another.
if "PYTEST_XDIST_WORKER" in os.environ:
    os.environ.setdefault("OMP_NUM_THREADS", "1")


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    """Only this computer may be reached: on Windows, asyncio's own event loop
    connects two sockets to each other over 127.0.0.1."""

    def guarded(original):
        def connect(self, address, *args, **kwargs):
            if not (isinstance(address, tuple) and address[0] in LOOPBACK):
                raise AssertionError(
                    "Tests must replace external I/O at the adapter boundary"
                )
            return original(self, address, *args, **kwargs)

        return connect

    monkeypatch.setattr(socket.socket, "connect", guarded(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(socket.socket.connect_ex))


LOOPBACK = {"127.0.0.1", "::1"}


@pytest.fixture
def prepared(tmp_path):
    """The models made for this computer, of which there are none yet."""
    models = PreparedModels(tmp_path / "prepared")
    yield models
    models.close()
