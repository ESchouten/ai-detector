"""Try a build: the app is served and can ask a camera, the detector makes an event of a picture,
and all of it stops.

`python smoke.py "AI Detector" --background` tries the desktop app, which starts the server, and
`python smoke.py aidetector --serve --attached` the server alone, as it is in the container.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

# 16 by 16 pixels as a BMP, which takes no library to write.
PIXELS = bytes([80, 100, 120]) * 16 * 16
PICTURE = (
    b"BM"
    + struct.pack("<IHHI", 54 + len(PIXELS), 0, 0, 54)
    + struct.pack("<IiiHHIIiiII", 40, 16, 16, 1, 24, 0, len(PIXELS), 0, 0, 0, 0)
    + PIXELS
)
SETTINGS = {
    "cameras": {"picture": {"source": "picture.bmp"}},
    "detectors": {
        "general": {"cameras": {"picture": {}}, "exporters": {"disk": {}}},
    },
}


def address(data: Path) -> str:
    port = json.loads((data / "server.json").read_text("utf-8"))["port"]
    return f"http://127.0.0.1:{port}"


def served(data: Path) -> bool:
    try:
        with urllib.request.urlopen(address(data), timeout=5) as page:
            return b"AI Detector" in page.read()
    except (OSError, ValueError):
        return False


def ask_camera(data: Path) -> None:
    """One that is not there gives no answer. Anything else said of it means that
    the build lacks what it takes to ask."""
    question = urllib.request.Request(
        f"{address(data)}/api/v1/cameras/connect",
        json.dumps({"address": "127.0.0.1:9"}).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(question, timeout=60) as answer:
            said = answer.read().decode()
    except urllib.error.HTTPError as refused:
        said = refused.read().decode()
    if "camera_no_answer" not in said:
        raise RuntimeError(f"It cannot ask a camera: {said}")


def recorded(data: Path) -> bool:
    for about in data.glob("detections/*/*/*/metadata.json"):
        event = json.loads(about.read_text("utf-8"))
        return (
            event["detections"] == 1 and about.with_name("best.jpg").stat().st_size > 0
        )
    return False


def wait(
    process: subprocess.Popen, what: str, there: Callable[[], bool], seconds: float
) -> None:
    until = time.monotonic() + seconds
    while not there():
        if process.poll() is not None:
            raise RuntimeError(f"It ended with {process.returncode} before {what}")
        if time.monotonic() > until:
            raise TimeoutError(f"It ran, without {what}")
        time.sleep(0.2)


def smoke(command: list[str | Path], seconds: float = 90) -> None:
    with tempfile.TemporaryDirectory(
        prefix="ai-detector-", ignore_cleanup_errors=True
    ) as temporary:
        data = Path(temporary)
        (data / "picture.bmp").write_bytes(PICTURE)
        (data / "config.json").write_text(json.dumps(SETTINGS), "utf-8")
        (data / "app.json").write_text(json.dumps({"monitoring": True}), "utf-8")
        env = {**os.environ, "AIDETECTOR_DATA_DIR": temporary}
        with (data / "output.log").open("wb") as output:
            process = subprocess.Popen(
                command, env=env, stdin=subprocess.PIPE, stdout=output, stderr=output
            )
        try:
            wait(process, "the app at its address", lambda: served(data), seconds)
            ask_camera(data)
            wait(process, "an event", lambda: recorded(data), seconds)
            if "--attached" in command:
                process.stdin.write(b"quit\n")
                process.stdin.flush()
            else:
                subprocess.run([command[0], "--quit"], env=env, check=True)
            status = process.wait(timeout=seconds)
            if status != 0:
                raise RuntimeError(f"It stopped with {status}")
            print(
                "The app was served and can ask a camera, "
                "a picture became an event, and all of it stopped."
            )
        finally:
            process.kill()
            process.wait()
            process.stdin.close()
            for log in (data / "output.log", *sorted(data.glob("logs/*.log"))):
                print(f"--- {log.name}\n{log.read_text('utf-8', errors='replace')}")


if __name__ == "__main__":
    smoke(sys.argv[1:])
