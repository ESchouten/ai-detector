import json
import os
import socket
import subprocess
import sys
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import certifi
import cv2
import numpy as np
import pytest
import requests
from ultralytics.utils import downloads

from aidetector.adapters.inference.model_assets import (
    ModelUnavailable,
    resolve_model_path,
)
from aidetector.bootstrap import run_application
from aidetector.cli import main
from aidetector.configuration.settings import Config
from tests.support.https import enable_https
from tests.support.onnx_model import write_detection_model
from tests.support.settings import watching

_CONNECT = socket.socket.connect


@dataclass
class Asset:
    body: bytes
    status: int = 200
    declared_size: int | None = None


def full_traceback(failure):
    return "".join(traceback.format_exception(failure.type, failure.value, failure.tb))


@pytest.fixture(params=["http", "https"])
def asset_server(monkeypatch, tmp_path, request):
    assets: dict[str, Asset] = {}
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            asset = assets[self.path]
            self.send_response(asset.status)
            size = (
                len(asset.body) if asset.declared_size is None else asset.declared_size
            )
            self.send_header("Content-Length", str(size))
            self.end_headers()
            self.wfile.write(asset.body)
            self.close_connection = True

        def log_message(self, *args):
            pass

    def connect_local(connection, address):
        assert address[0] == "127.0.0.1", "Only the local asset server is allowed"
        return _CONNECT(connection, address)

    monkeypatch.setattr(socket.socket, "connect", connect_local)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        if request.param == "https":
            certificate = tmp_path / "server-ca.pem"
            enable_https(server, certificate)
            monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(certificate))
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"{request.param}://127.0.0.1:{server.server_port}", assets, requests
        finally:
            server.shutdown()
            thread.join()


def test_model_paths_are_relative_to_config(tmp_path):
    model = tmp_path / "custom.onnx"
    model.write_bytes(b"existing")
    cache = tmp_path / "runtime" / "models"
    assert resolve_model_path("custom.onnx", tmp_path, cache) == str(model)
    with pytest.raises(ModelUnavailable, match="weights.custom.pt") as failure:
        resolve_model_path("weights/custom.pt", tmp_path, cache)
    assert failure.value.reason == "model_missing"


def test_a_model_of_ultralytics_is_downloaded_once_and_kept_with_the_others(
    tmp_path, monkeypatch
):
    transfers = []

    def download(url, file, **kwargs):
        transfers.append(url)
        # It goes on with a broken download only when it may be online.
        assert "YOLO_OFFLINE" not in os.environ
        Path(file).write_bytes(b"checkpoint")

    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setattr(downloads, "safe_download", download)
    cache = tmp_path / "models"
    for _ in range(2):
        model = resolve_model_path("yolo11n.pt", tmp_path, cache)
        assert model == str(cache / "yolo11n.pt")
    assert Path(model).read_bytes() == b"checkpoint"
    [url] = transfers
    assert url.endswith("/yolo11n.pt")


def test_a_model_of_ultralytics_that_does_not_download_says_what_to_do(
    tmp_path, monkeypatch
):
    def offline(url, file, **kwargs):
        raise ConnectionError("Offline")

    monkeypatch.setattr(downloads, "safe_download", offline)
    progress = []
    with pytest.raises(ModelUnavailable) as failure:
        resolve_model_path("yolo11n.pt", tmp_path, tmp_path / "models", progress.append)
    assert [event.reason for event in progress] == ["downloading_model"]
    assert failure.value.reason == "model_unreachable"


def test_a_name_that_is_no_model_anywhere_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "get_github_assets", lambda *_: ("", []))
    with pytest.raises(ModelUnavailable, match="barn.pt is neither") as failure:
        resolve_model_path("barn.pt", tmp_path, tmp_path / "models")
    assert failure.value.reason == "model_missing"


def test_download_reuses_cache_and_separates_urls_with_the_same_filename(
    tmp_path, asset_server
):
    base, assets, requests = asset_server
    first = "/one/model.onnx?token=secret"
    second = "/two/model.onnx?token=other"
    assets[first] = Asset(b"first model")
    assets[second] = Asset(b"second model")
    cache = tmp_path / "models"
    model = Path(resolve_model_path(base + first, tmp_path, cache))
    assert model.read_bytes() == b"first model"
    assert resolve_model_path(base + first, tmp_path, cache) == str(model)
    other = Path(resolve_model_path(base + second, tmp_path, cache))
    assert other.read_bytes() == b"second model"
    assert other != model
    assert requests == [first, second]
    assert set(cache.rglob("*.onnx")) == {model, other}
    assert not list(cache.rglob("download-*"))


@pytest.mark.parametrize("asset", [Asset(b""), Asset(b"partial", declared_size=100)])
def test_empty_and_partial_downloads_are_rejected_without_caching(
    tmp_path, asset_server, asset
):
    base, assets, requests = asset_server
    assets["/model.onnx"] = asset
    cache = tmp_path / "models"
    with pytest.raises(ModelUnavailable) as failure:
        resolve_model_path(base + "/model.onnx", tmp_path, cache)
    assert failure.value.reason == "model_unreachable"
    assert requests == ["/model.onnx"]
    assert not list(cache.rglob("*.onnx"))
    assert not list(cache.rglob("download-*"))


def test_failed_download_can_be_retried_without_reusing_a_partial_file(
    tmp_path, asset_server
):
    base, assets, requests = asset_server
    path = "/model.pt?token=secret"
    assets[path] = Asset(b"unavailable", status=503)
    cache = tmp_path / "models"
    with pytest.raises(ModelUnavailable) as failure:
        resolve_model_path(base + path, tmp_path, cache)
    assert "secret" not in full_traceback(failure)
    assert not list(cache.rglob("*.pt"))
    assets[path] = Asset(b"complete checkpoint")
    model = Path(resolve_model_path(base + path, tmp_path, cache))
    assert model.read_bytes() == b"complete checkpoint"
    assert requests == [path, path]


def test_what_a_killed_detector_left_of_a_download_does_not_stay(
    tmp_path, asset_server
):
    base, assets, _ = asset_server
    url, cache = base + "/model.onnx", tmp_path / "models"
    # The process ends the moment it has the first part, as when it is killed.
    killed = """
import os, sys
from pathlib import Path
from aidetector.adapters.inference import model_assets
def part(url, target):
    target.write_bytes(b"part")
    os._exit(9)
model_assets._download = part
model_assets.resolve_model_path(sys.argv[1], Path("."), Path(sys.argv[2]))
"""
    for _ in range(2):
        run = subprocess.run([sys.executable, "-c", killed, url, str(cache)])
        assert run.returncode == 9
    assets["/model.onnx"] = Asset(b"model")
    model = Path(resolve_model_path(url, tmp_path, cache))
    assert model.read_bytes() == b"model"
    assert list(cache.rglob("*")) == [model.parent, model]


def test_a_run_whose_model_is_refused_says_so_without_its_credentials(
    tmp_path, asset_server
):
    base, assets, _ = asset_server
    assets["/model.onnx?token=secret"] = Asset(b"unavailable", status=503)
    config = Config.model_validate(
        watching(
            "rtsp://camera.example.test/live",
            yolo={"model": base + "/model.onnx?token=secret"},
        )
    )
    observations = []
    with pytest.raises(ModelUnavailable) as failure:
        run_application(config, tmp_path, tmp_path, report_status=observations.append)
    assert failure.value.reason == "model_refused"
    assert failure.value.detail == "HTTP 503"
    assert "secret" not in full_traceback(failure)
    [progress] = observations
    assert (progress.detector, progress.reason) == ("detector-1", "downloading_model")


@pytest.mark.parametrize("asset_server", ["https"], indirect=True)
@pytest.mark.parametrize("custom_ca", [False, True])
def test_packaged_startup_downloads_over_https_with_bundled_or_custom_certificates(
    tmp_path, monkeypatch, asset_server, custom_ca, caplog
):
    base, assets, requests = asset_server
    # Substitute a test CA for the public bundle; use real TLS and SDK inference.
    certificate = os.environ["REQUESTS_CA_BUNDLE"]
    monkeypatch.delenv("REQUESTS_CA_BUNDLE")
    if custom_ca:
        monkeypatch.setenv("SSL_CERT_FILE", certificate)
    else:
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.setattr(certifi, "where", lambda: certificate)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    model = tmp_path / "fixture.onnx"
    write_detection_model(model)
    assets["/model.onnx"] = Asset(model.read_bytes())
    image = tmp_path / "input.png"
    assert cv2.imwrite(str(image), np.zeros((64, 64, 3), dtype=np.uint8))
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "onnx": {"provider": "CPUExecutionProvider"},
                **watching(
                    str(image), yolo={"model": base + "/model.onnx", "imgsz": 64}
                ),
            }
        )
    )
    assert main(["--config", str(config), "--log-level", "DEBUG"]) == 0
    assert requests == ["/model.onnx"]
    assert "Predict time:" in caplog.text


@pytest.mark.parametrize("asset_server", ["https"], indirect=True)
def test_untrusted_https_certificate_is_rejected_with_a_useful_diagnostic(
    tmp_path, monkeypatch, asset_server
):
    base, _, requests = asset_server
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", certifi.where())
    cache, url = tmp_path / "models", base + "/model.onnx?token=secret"
    with pytest.raises(ModelUnavailable, match="HTTPS certificate") as failure:
        resolve_model_path(url, tmp_path, cache)
    assert failure.value.reason == "model_untrusted"
    assert "secret" not in full_traceback(failure)
    assert requests == []
    assert not list(cache.rglob("*.onnx"))


def test_a_server_that_does_not_answer_is_reported_without_credentials(
    tmp_path, monkeypatch
):
    def fail(*args, **kwargs):
        raise requests.ConnectTimeout("secret-url")

    monkeypatch.setattr(requests, "get", fail)
    with pytest.raises(ModelUnavailable, match="ConnectTimeout") as failure:
        resolve_model_path(
            "https://user:secret@host/model.onnx?token=secret",
            tmp_path,
            tmp_path / "models",
        )
    assert failure.value.reason == "model_unreachable"
    assert "secret" not in full_traceback(failure)
