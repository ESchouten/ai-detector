import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import pytest

from aidetector.cli import main
from tests.support.individuals import READER_RULES, cow
from tests.support.media import write_still_video
from tests.support.status import status_records

SOURCE = Path(__file__).resolve().parents[1] / "src"


def run_cli(directory, *arguments):
    return subprocess.run(
        [sys.executable, "-m", "aidetector", *map(str, arguments)],
        cwd=directory,
        env={**os.environ, "PYTHONPATH": str(SOURCE)},
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_help_and_version_work_without_configuration(tmp_path):
    assert run_cli(tmp_path, "--help").returncode == 0
    assert "default" in run_cli(tmp_path, "--version").stdout
    assert list(tmp_path.iterdir()) == []


def test_init_is_offline_and_does_not_overwrite_existing_config(tmp_path):
    created = run_cli(tmp_path, "--init-config")
    assert created.returncode == 0, created.stderr
    path = tmp_path / "config.json"
    original = path.read_bytes()
    refused = run_cli(tmp_path, "--init-config")
    assert refused.returncode == 2
    assert path.read_bytes() == original
    assert run_cli(tmp_path, "--check-config").returncode == 0
    assert path.read_bytes() == original


def test_the_ai_check_uses_the_price_list_litellm_ships_with(tmp_path, monkeypatch):
    # Otherwise importing LiteLLM downloads it, and waits for it on an offline farm.
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP")
    assert main(["--config", str(tmp_path / "config.json"), "--init-config"]) == 0
    assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "true"


def test_invalid_and_missing_config_have_actionable_exit_status(tmp_path):
    assert run_cli(tmp_path).returncode == 2
    path = tmp_path / "config.json"
    path.write_text('{"detectors": []}')
    failed = run_cli(tmp_path, "--check-config")
    assert failed.returncode == 2
    assert "Invalid configuration" in failed.stderr
    assert path.read_text() == '{"detectors": []}'


def test_application_failure_is_logged_with_its_traceback_and_exit_code_one(
    tmp_path, monkeypatch
):
    config = tmp_path / "config.json"
    document = json.dumps({"detectors": [{"detection": {"source": "video.mp4"}}]})
    config.write_text(document)

    def run_application(*args, **kwargs):
        raise RuntimeError("injected inference failure")

    monkeypatch.setattr("aidetector.bootstrap.run_application", run_application)
    assert main(["--config", str(config)]) == 1
    saved = (tmp_path / "logs/detector.log").read_text()
    assert "injected inference failure" in saved
    assert "Traceback (most recent call last)" in saved
    assert config.read_text() == document


def test_startup_failure_persists_runtime_and_safe_configuration_before_hardware_setup(
    tmp_path,
):
    config = tmp_path / "config.json"
    document = json.dumps(
        {
            "onnx": {"provider": "UnavailableTestProvider"},
            "detectors": [
                {
                    "detection": {
                        "source": "rtsp://user:camera-secret@192.0.2.10/private?token=camera-token"
                    },
                    "yolo": {
                        "model": "https://example.test/private-model.pt?token=model-token",
                        "imgsz": 320,
                    },
                }
            ],
        }
    )
    config.write_text(document)
    output = tmp_path / "runtime-data"
    process = run_cli(tmp_path, "--config", config, "--data-dir", output)
    assert process.returncode == 1
    saved = (output / "logs/detector.log").read_text()
    assert "Configured ONNX provider is unavailable: UnavailableTestProvider" in saved
    assert saved.index("Detector-1 configuration:") < saved.index(
        "Detector stopped after an application error"
    )
    assert "Runtime: Python" in saved and "HTTPS trust:" in saved
    assert '"imgsz": 320' in saved
    assert "Traceback (most recent call last)" in saved
    for secret in ("camera-secret", "camera-token", "model-token", "private-model"):
        assert secret not in saved and secret not in process.stderr
    assert config.read_text() == document
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize(
    "sources, message",
    [
        (["video.mp4", "0"], "separate detector definitions"),
        ("camera", "camera index"),
        ("ftp://private:secret@camera/video.mp4", "Source URL is invalid"),
        ("rtsp://", "Source URL is invalid"),
        ("rtsp://private:secret@", "Source URL is invalid"),
        ("rtsp://private:secret@camera:99999/live", "Source URL is invalid"),
        ("rtsp://private:secret@camera with spaces/live", "Source URL is invalid"),
        ("https://camera/photo.jpg", "local image file"),
    ],
)
def test_config_check_rejects_unsupported_sources_without_side_effects(
    tmp_path, sources, message
):
    document = json.dumps({"detectors": [{"detection": {"source": sources}}]})
    path = tmp_path / "config.json"
    path.write_text(document)
    process = run_cli(tmp_path, "--check-config")
    assert process.returncode == 2, process.stdout + process.stderr
    assert message in process.stderr
    assert "secret" not in process.stderr
    assert "Ultralytics" not in process.stdout + process.stderr
    assert path.read_text() == document
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("live_preview", [False, True])
@pytest.mark.parametrize(
    "verification",
    [{}, {"vlm": {"prompt": "Check?", "model": "openai/vision", "key": None}}],
)
def test_cli_runs_no_model_detection_relative_to_config_with_separate_output(
    tmp_path, live_preview, verification, monkeypatch
):
    configured = tmp_path / "configured"
    configured.mkdir()
    image = configured / "input.png"
    assert cv2.imwrite(str(image), np.zeros((24, 32, 3), dtype=np.uint8))
    # Environment credentials must not activate verification.
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    config = configured / "config.json"
    config.write_text(
        json.dumps(
            {
                "detectors": [
                    {
                        "detection": {"source": "input.png"},
                        "exporters": {"disk": {}},
                        **verification,
                    }
                ]
            }
        )
    )
    output = tmp_path / "output"
    preview = ["--live-preview"] if live_preview else []
    process = run_cli(tmp_path, "--config", config, "--data-dir", output, *preview)
    assert process.returncode == 0, process.stderr
    records = list(
        (output / "detections" / "unclassified" / "unvalidated").glob("*/metadata.json")
    )
    assert len(records) == 1
    metadata = json.loads(records[0].read_text())
    assert metadata["validated"] is None
    assert metadata["detections"] == 1
    assert "Starting AI Detector" in process.stderr
    assert "Preparing detector-1: 1 source(s)" in process.stderr
    assert (
        "Detector-1 ready: validation disabled; destinations: disk-1" in process.stderr
    )
    assert "Reading file source 1/1" in process.stderr
    assert "Event validation: unvalidated" in process.stderr
    assert "Event delivered to disk-1" in process.stderr
    assert "Processing finished: 1 event(s)" in process.stderr
    assert not (tmp_path / "detections").exists()
    assert not (configured / "detections").exists()
    assert (output / "live" / "frames").is_dir() is live_preview
    assert not (output / "live" / "session.json").exists()


@pytest.mark.parametrize("blocked_archive", [False, True])
def test_launcher_status_reports_real_capture_processing_and_archive_outcome(
    tmp_path, blocked_archive
):
    source = tmp_path / "input.png"
    assert cv2.imwrite(str(source), np.zeros((24, 32, 3), dtype=np.uint8))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "detectors": [
                    {"detection": {"source": str(source)}, "exporters": {"disk": {}}}
                ]
            }
        )
    )
    if blocked_archive:
        (tmp_path / "detections").write_text("Cannot create a directory here")
    process = run_cli(tmp_path, "--status-json")
    records = status_records(process.stdout)
    events = [record["event"] for record in records]
    assert events[:2] == ["preparing", "ready"]
    assert events[2:4] == ["frame", "processed"]
    assert "inference" not in events
    assert events[-1] == ("delivery_failed" if blocked_archive else "delivery")
    assert records[3]["ruleId"] == "detector-1"
    assert records[-1]["ruleId"] == "detector-1"
    assert records[-1]["destinationId"] == "disk-1"
    assert process.returncode == (1 if blocked_archive else 0), process.stderr
    assert str(source) not in "\n".join(json.dumps(record) for record in records)


# Tracking itself is covered by the inference adapter; CLI only needs each
# logging level once to prove machine-readable status is independent of logs.
@pytest.mark.parametrize("tracking, level", [(False, "DEBUG"), (True, "WARNING")])
def test_launcher_inference_status_follows_real_onnx_prediction(
    tmp_path, tracking, level
):
    from tests.support.onnx_model import write_detection_model

    source = tmp_path / "input.avi"
    model = tmp_path / "model.onnx"
    write_still_video(source, np.zeros((64, 64, 3), dtype=np.uint8))
    write_detection_model(model)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "onnx": {"provider": "CPUExecutionProvider"},
                "detectors": [
                    {
                        "detection": {"source": str(source)},
                        "yolo": {
                            "model": str(model),
                            "imgsz": 64,
                            "frames_min": 1,
                            "tracking": tracking,
                        },
                        "exporters": {"disk": {}},
                    }
                ],
            }
        )
    )
    process = run_cli(tmp_path, "--status-json", "--log-level", level)
    assert process.returncode == 0, process.stderr
    records = status_records(process.stdout)
    events = [record["event"] for record in records]
    assert events.index("frame") < events.index("inference") < events.index("delivery")
    assert "processed" not in events
    logs = process.stdout + process.stderr
    operation = "Track" if tracking else "Predict"
    for diagnostic in (
        "Starting AI Detector",
        "Loading detection model: model.onnx",
        f"{operation} time:",
        "ms/frame (1 active source(s))",
        "Speed:",  # Ultralytics' own per-frame summary remains available.
        "Event collected:",
        "Event delivered to disk-1",
    ):
        assert (diagnostic in logs) is (level == "DEBUG"), logs


def test_tracked_detections_become_sightings_and_their_names_reach_the_archive(
    tmp_path,
):
    from ultralytics import YOLO

    from tests.support.onnx_model import (
        write_detection_model,
        write_embedding_model,
        write_reader_model,
    )

    source = tmp_path / "input.avi"
    image = np.full((64, 64, 3), 90, dtype=np.uint8)
    image[6:58, 6:58] = (40, 160, 200)
    write_still_video(source, image)
    write_detection_model(tmp_path / "model.onnx", box=(6, 6, 58, 58), segment=True)
    write_embedding_model(tmp_path / "herd.onnx")
    write_embedding_model(tmp_path / "likeness.onnx", size=None)
    write_reader_model(tmp_path)
    # A text detector as Ultralytics makes them, untaught: it finds no words.
    YOLO("yolo26n-obb.yaml").save(tmp_path / "words.pt")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "onnx": {"provider": "CPUExecutionProvider"},
                "individuals": cow(
                    model="herd.onnx",
                    pictures={"model": "likeness.onnx"},
                    providers={
                        "readers": {
                            "ear-tag": {
                                "finder": "words.pt",
                                "reader": "reader.onnx",
                                **READER_RULES,
                            }
                        },
                        # Nothing answers there: who is where stays unknown.
                        "agrigate": {
                            "url": "http://127.0.0.1:9",
                            # Each place is marked by its exit point.
                            "exits": {
                                str(source): {
                                    "Robot 1": [1 / 3, 2 / 3],
                                    "Robot 2": [0.5, 0.5],
                                }
                            },
                        },
                    },
                ),
                "detectors": [
                    {
                        "detection": {"source": str(source)},
                        "yolo": {
                            "model": "model.onnx",
                            "task": "segment",
                            "imgsz": 64,
                            "frames_min": 1,
                            "tracking": True,
                        },
                        "exporters": {"disk": {}},
                    }
                ],
            }
        )
    )

    def run():
        process = run_cli(tmp_path)
        assert process.returncode == 0, process.stderr
        [path] = tmp_path.glob("detections/cow/unvalidated/*/metadata.json")
        metadata = json.loads(path.read_text())
        shutil.rmtree(path.parent)
        return metadata["individuals"], process.stderr

    [unnamed], _ = run()
    assert (unnamed["track"], unnamed["name"], unnamed["candidates"]) == (1, None, [])
    sighting = tmp_path / "individuals" / "sightings" / unnamed["sighting"]
    assert (sighting / "crop-1.jpg").is_file()
    # The segmentation's outline around the whole box, in the picture's pixels.
    record = json.loads((sighting / "sighting.json").read_text())
    assert sorted(map(tuple, record["outlines"][0])) == [
        (0, 0),
        (0, 51),
        (51, 0),
        (51, 51),
    ]

    (tmp_path / "individuals" / "names.json").write_text(
        json.dumps({"version": 1, "names": {unnamed["sighting"]: "412"}})
    )
    [suggested], logs = run()
    # One day of names suggests; the threshold needs a second day.
    assert suggested["name"] is None
    assert [candidate["name"] for candidate in suggested["candidates"]] == ["412"]
    assert "Individuals: 412" in logs
    assert "Reading names too, with ear-tag" in logs
    assert "Asking Agrigate who is at which place" in logs
    assert "Naming the individuals that leave Robot 1, Robot 2 on camera" in logs


@pytest.mark.parametrize("mixed", [False, True])
def test_tracked_detections_become_sightings_without_a_model_to_recognise_them(
    tmp_path,
    mixed,
):
    from tests.support.onnx_model import write_detection_model, write_embedding_model

    source = tmp_path / "input.avi"
    image = np.full((64, 64, 3), 90, dtype=np.uint8)
    image[6:58, 6:58] = (40, 160, 200)
    write_still_video(source, image)
    write_detection_model(
        tmp_path / "model.onnx",
        box=(6, 6, 58, 58),
        segment=True,
        detail=("mounting", (1, 1, 62, 62)) if mixed else None,
    )
    write_embedding_model(tmp_path / "likeness.onnx", size=None)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "onnx": {"provider": "CPUExecutionProvider"},
                "individuals": cow(
                    model=None,
                    pictures={"model": "likeness.onnx"},
                    # A reader that reads no camera: its models, which are not
                    # there, are not asked for.
                    providers={
                        "readers": {
                            "ear-tag": {
                                "finder": "words.pt",
                                "reader": "reader.onnx",
                                "cameras": [],
                                **READER_RULES,
                            }
                        }
                    },
                ),
                "detectors": [
                    {
                        "detection": {"source": str(source)},
                        "yolo": {
                            "model": "model.onnx",
                            "task": "segment",
                            "imgsz": 64,
                            "frames_min": 1,
                            "tracking": {"cow": True} if mixed else True,
                        },
                        "exporters": {"disk": {}},
                    }
                ],
            }
        )
    )

    process = run_cli(tmp_path)

    assert process.returncode == 0, process.stderr
    assert "without a model that recognises them" in process.stderr
    assert "Reading names" not in process.stderr
    label = "mounting" if mixed else "cow"
    [path] = tmp_path.glob(f"detections/{label}/unvalidated/*/metadata.json")
    metadata = json.loads(path.read_text())
    assert set(metadata["confidences"]) == {label}
    [individual] = metadata["individuals"]
    assert (individual["name"], individual["candidates"]) == (None, [])
    sighting = tmp_path / "individuals" / "sightings" / individual["sighting"]
    # ByteTrack activates on the first frame of the two-frame clip. The
    # standard tracker waits for the second before publishing the track.
    expected_crops = 2 if mixed else 1
    record = json.loads((sighting / "sighting.json").read_text())
    assert record["label"] == "cow"
    assert record["crops"] == len(record["outlines"]) == expected_crops
    assert sorted(path.name for path in sighting.iterdir()) == [
        *(f"crop-{i + 1}.jpg" for i in range(expected_crops)),
        "sighting.json",
    ]


def test_launcher_keeps_shared_camera_rule_and_archive_failures_distinct(tmp_path):
    source = tmp_path / "input.png"
    assert cv2.imwrite(str(source), np.zeros((16, 16, 3), dtype=np.uint8))
    archive = tmp_path / "detections"
    archive.mkdir()
    (archive / "blocked").write_text("This destination cannot become a directory")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "detectors": [
                    {
                        "detection": {"source": str(source)},
                        "exporters": {
                            "disk": [
                                {"directory": "blocked"},
                                {"directory": "first-ok"},
                            ]
                        },
                    },
                    {
                        "detection": {"source": str(source)},
                        "exporters": {"disk": {"directory": "second-ok"}},
                    },
                ]
            }
        )
    )
    process = run_cli(tmp_path, "--status-json")
    assert process.returncode == 1, process.stderr
    records = status_records(process.stdout)
    outcomes = {
        (record["event"], record["ruleId"], record["destinationId"])
        for record in records
        if record["event"].startswith("delivery")
    }
    assert outcomes == {
        ("delivery_failed", "detector-1", "disk-1"),
        ("delivery", "detector-1", "disk-2"),
        ("delivery", "detector-2", "disk-1"),
    }


def test_cli_identifies_each_detector_when_the_same_destination_fails(tmp_path):
    assert cv2.imwrite(str(tmp_path / "input.png"), np.zeros((8, 8, 3), dtype=np.uint8))
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "detectors": [
                    {
                        "detection": {"source": "input.png"},
                        "exporters": {"disk": {"directory": "blocked"}},
                    }
                    for _ in range(2)
                ]
            }
        )
    )
    archive = tmp_path / "detections"
    archive.mkdir()
    (archive / "blocked").write_text("Existing file prevents archive creation")

    process = run_cli(tmp_path, "--config", config)

    assert process.returncode == 1, process.stderr
    failures = [
        line
        for line in process.stderr.splitlines()
        if "Delivery to disk-1 failed" in line
    ]
    assert len(failures) == 2
    assert any("[detector-1-delivery]" in line for line in failures)
    assert any("[detector-2-delivery]" in line for line in failures)
    assert "2 delivery failure(s)" in process.stderr


@pytest.mark.parametrize("control", ["signal", "stdin", "eof"])
@pytest.mark.parametrize("delivery,expected_status", [("success", 0), ("failure", 1)])
def test_launcher_shutdown_drains_events_and_preserves_delivery_failures(
    tmp_path, delivery, expected_status, control
):
    if control == "signal" and sys.platform == "win32":
        pytest.skip("Windows terminate does not dispatch POSIX SIGTERM")
    (tmp_path / "config.json").write_text(
        json.dumps({"detectors": [{"detection": {"source": "0"}}]})
    )
    script = Path(__file__).parent / "support" / "signal_process.py"
    process = subprocess.Popen(
        [
            sys.executable,
            str(script),
            delivery,
            *(["--control-stdin"] if control != "signal" else []),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(SOURCE)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = monotonic() + 10
        while (
            not (tmp_path / "ready").exists()
            and process.poll() is None
            and monotonic() < deadline
        ):
            sleep(0.01)
        assert (tmp_path / "ready").exists(), "Detector did not start"
        if control == "signal":
            process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(
            "stop\n" if control == "stdin" else "", timeout=10
        )
        # Failures are reported as status; only signal-controlled runs exit with them.
        expected = expected_status if control == "signal" else 0
        assert process.returncode == expected, stdout + stderr
        assert (tmp_path / "flushed").read_text() == "unvalidated"
        assert (tmp_path / "health-stopped").exists()
        assert "Shutdown requested" in stderr
        if control == "stdin":
            assert "Launcher sent an explicit stop command" in stderr
            assert "Launcher control connection closed" not in stderr
        elif control == "eof":
            assert "Launcher control connection closed (EOF)" in stderr
            assert "Launcher sent an explicit stop command" not in stderr
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


@pytest.mark.parametrize("real", [False, True])
def test_a_model_trained_on_the_detectors_classes_stops_a_false_alarm(tmp_path, real):
    from tests.support.onnx_model import write_detection_model, write_event_model

    source = tmp_path / "input.avi"
    image = np.full((64, 64, 3), 90, dtype=np.uint8)
    # The judging model takes red for a cow and green for nothing.
    image[6:58, 6:58] = (0, 0, 255) if real else (0, 255, 0)
    write_still_video(source, image, frames=5)
    write_detection_model(tmp_path / "model.onnx", box=(6, 6, 58, 58))
    write_event_model(tmp_path / "judge.onnx", ["cow", "nothing"], margin=0)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "onnx": {"provider": "CPUExecutionProvider"},
                "detectors": [
                    {
                        "detection": {"source": str(source)},
                        "yolo": {"model": "model.onnx", "imgsz": 64, "frames_min": 1},
                        "dino": {"model": "judge.onnx", "mode": "filter"},
                        "exporters": {"disk": {}},
                    }
                ],
            }
        )
    )

    process = run_cli(tmp_path)

    assert process.returncode == 0, process.stderr
    stage = "unvalidated" if real else "rejected"
    [path] = tmp_path.glob("detections/cow/*/*/metadata.json")
    assert path.parent.parent.name == stage
    dino = json.loads(path.read_text())["dino"]
    assert (dino["decision"], dino["source"], dino["filtered"]) == (
        "likely_real" if real else "likely_false",
        "model",
        not real,
    )
    assert dino["rule"]["confidence"] == {"cow": 0.5}
    assert dino["frames"] >= 3
    assert all(
        (sample["scores"]["cow"] > 0.9) is real and sample["label"] == "cow"
        for sample in dino["samples"]
    )
