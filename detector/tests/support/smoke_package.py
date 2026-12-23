"""Exercise a distribution with generated models/media and a local fake AI/HTTP service.

Run from detector/: python -m tests.support.smoke_package /path/to/executable [--model-format pt]
No camera, external model download, external API, or real credentials are used.
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import cv2
import numpy as np

from tests.support.https import enable_https
from tests.support.media import write_still_video
from tests.support.onnx_model import write_detection_model
from tests.support.status import status_records


def run_executable(
    executable: Path, config: Path, root: Path, timeout: int = 120
) -> subprocess.CompletedProcess[str]:
    process = subprocess.run(
        [str(executable), "--config", str(config), "--status-json"],
        cwd=root,
        env={
            **os.environ,
            "LITELLM_LOCAL_MODEL_COST_MAP": "true",
            "YOLO_CONFIG_DIR": str(root / "yolo"),
            "SSL_CERT_FILE": str(root / "server-ca.pem"),
            "REQUESTS_CA_BUNDLE": str(root / "server-ca.pem"),
        },
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert process.returncode == 0, (
        f"Detector exited with status {process.returncode}\n"
        + process.stdout
        + process.stderr
    )
    saved_logs = (root / "logs/detector.log").read_text(encoding="utf-8")
    for diagnostic in (
        "Runtime: Python",
        "HTTPS trust:",
        "cows configuration:",
        "Inference backend ready:",
    ):
        assert diagnostic in saved_logs, saved_logs
    assert "local-test-key" not in saved_logs
    records = status_records(process.stdout)
    assert all(record["version"] == 1 for record in records)
    cameras = {record["camera"] for record in records if record["event"] == "frame"}
    assert cameras == {"one", "two"}, process.stdout + process.stderr
    inferences = [record for record in records if record["event"] == "inference"]
    recordings = [
        record
        for record in records
        if record["event"] == "delivery" and record["destination"] == "disk-1"
    ]
    for observations in (inferences, recordings):
        assert {record["camera"] for record in observations} == cameras
        assert all(record["detector"] == "cows" for record in observations)
    return process


def verify_prepared_cache(executable: Path, config: Path, root: Path) -> None:
    [prepared] = (root / "models/prepared").glob("*/model.onnx")
    modified = prepared.stat().st_mtime_ns
    digest = hashlib.sha256(prepared.read_bytes()).hexdigest()
    run_executable(executable, config, root)
    assert prepared.stat().st_mtime_ns == modified, (
        "The second launch re-exported the model"
    )
    assert hashlib.sha256(prepared.read_bytes()).hexdigest() == digest


def assert_verification_schema(request: dict) -> None:
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["required"] == ["detected"]
    assert set(schema["properties"]) == {"detected"}
    assert schema["properties"]["detected"]["type"] == "boolean"
    assert schema["additionalProperties"] is False


def verify_archives(root: Path, expected_events: int, diagnostics: str) -> None:
    archives = list((root / "detections/smoke/approved").glob("*/metadata.json"))
    assert len(archives) == expected_events, diagnostics
    for path in archives:
        assert json.loads(path.read_text())["validated"] is True
        assert cv2.imread(str(path.parent / "best.jpg")).shape == (64, 64, 3)
        capture = cv2.VideoCapture(str(path.parent / "video.mp4"))
        try:
            assert capture.isOpened() and capture.read()[0]
        finally:
            capture.release()


def verify_requests(requests: list[tuple[str, dict]], expected_events: int) -> None:
    ai_requests = [body for path, body in requests if path == "/v1/chat/completions"]
    webhooks = [body for path, body in requests if path == "/events"]
    assert len(ai_requests) == len(webhooks) == expected_events
    assert any(path == "/health" for path, _ in requests)
    for body in ai_requests:
        assert_verification_schema(body)
    assert all(
        body["validated"] is True and body["image"] and body["video"]
        for body in webhooks
    )


def verify(
    executable: Path, model_format: str = "onnx", windows_ml: bool = False
) -> None:
    requests: list[tuple[str, dict]] = []

    class LocalService(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != f"/{model.name}":
                self.send_error(404)
                return
            requests.append((self.path, {}))
            payload = model.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            if self.path == "/v1/chat/completions":
                result = {
                    "id": "local-test",
                    "model": "local-test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({"detected": True}),
                            },
                        }
                    ],
                }
            else:
                result = {"ok": True}
            payload = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with tempfile.TemporaryDirectory(prefix="aidetector-package-smoke-") as directory:
        root = Path(directory)
        model = root / f"detector.{model_format}"
        if model_format == "pt":
            from ultralytics import YOLO

            YOLO("yolo11n.yaml").save(model)
        else:
            write_detection_model(model)
        for name in ("one.avi", "two.avi"):
            write_still_video(root / name, np.zeros((64, 64, 3), dtype=np.uint8))
        server = ThreadingHTTPServer(("127.0.0.1", 0), LocalService)
        enable_https(server, root / "server-ca.pem")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"https://127.0.0.1:{server.server_port}"
        config = {
            "onnx": {}
            if windows_ml
            else {"provider": "CPUExecutionProvider", "winml": False},
            "health": {
                "url": base_url + "/health",
                "method": "POST",
                "body": "{}",
                "interval": 60,
            },
            "ai_connections": {
                "local": {
                    "model": "openai/local-test",
                    "url": base_url + "/v1",
                    "key": "local-test-key",
                }
            },
            "cameras": {"one": {"source": "one.avi"}, "two": {"source": "two.avi"}},
            "detectors": {
                "cows": {
                    "ai_connections": {
                        "local": {
                            "model": "openai/local-test",
                            "url": base_url + "/v1",
                            "key": "local-test-key",
                        }
                    },
                    "cameras": {"one": {}, "two": {}},
                    "yolo": {
                        "model": f"{base_url}/{model.name}",
                        "confidence": {"cow": 0.5} if model_format == "onnx" else 0,
                        "imgsz": 64,
                        "frames_min": 1,
                        "tracking": model_format == "onnx",
                    },
                    "vlm": {
                        "connection": "local",
                        "prompt": "Is there a cow?",
                        "strategy": "IMAGE",
                        "attempts": 1,
                    },
                    "exporters": {
                        "disk": {"directory": "smoke"},
                        "webhook": {
                            "url": base_url + "/events",
                            "data_type": "base64",
                            "include_image": True,
                            "include_video": True,
                        },
                    },
                }
            },
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        expected_events = 2
        try:
            process = run_executable(
                executable, config_path, root, timeout=180 if windows_ml else 120
            )
            if windows_ml:
                assert "Checking hardware acceleration" in process.stdout, (
                    process.stdout + process.stderr
                )
                assert "ONNX execution providers:" in process.stderr, process.stderr
                print(process.stderr)
            if model_format == "pt":
                verify_prepared_cache(executable, config_path, root)
                expected_events = 4
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        assert [path for path, _ in requests].count(f"/{model.name}") == 1
        [cached] = (root / "models").glob(f"*/{model.name}")
        assert cached.read_bytes() == model.read_bytes()
        verify_archives(root, expected_events, process.stdout + process.stderr)
        verify_requests(requests, expected_events)
    print(
        f"Executable passed ({model_format}): HTTPS model download, model loading, two-source inference, structured readiness, local VLM verification, JPEG/MP4 archives, HTTPS delivery, health monitoring, and EOF shutdown."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--model-format", choices=("onnx", "pt"), default="onnx")
    parser.add_argument(
        "--windows-ml",
        action="store_true",
        help="Exercise automatic Windows ML startup, including its CPU fallback",
    )
    arguments = parser.parse_args()
    verify(arguments.executable.resolve(), arguments.model_format, arguments.windows_ml)
