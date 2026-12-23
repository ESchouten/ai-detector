"""Start the server of a build with a local image: it serves the app, starts the
detector, which records a real event, and stops gracefully.

Run as `python smoke.py [--app-web FOLDER] PROGRAM...`, the program that is
`aidetector`; the desktop app gives its server the app for browsers from its own
resources, as `--app-web` does here."""

import argparse
import json
import os
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def wait_for_setup(process: subprocess.Popen, url: str, deadline: float) -> None:
    while (remaining := deadline - time.monotonic()) > 0:
        if process.poll() is not None:
            raise RuntimeError(
                f"The server exited before it served the app (status {process.returncode})"
            )
        try:
            with urllib.request.urlopen(url, timeout=min(5, remaining)) as response:
                assert b"AI Detector" in response.read(), "The app is missing"
            return
        except urllib.error.HTTPError as error:
            error.close()
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(min(0.2, max(0, deadline - time.monotonic())))
    raise TimeoutError("The app was never served")


def wait_for_detection(process: subprocess.Popen, data: Path, deadline: float) -> None:
    while (remaining := deadline - time.monotonic()) > 0:
        if process.poll() is not None:
            raise RuntimeError(
                f"The server exited before the detector recorded an event (status {process.returncode})"
            )
        events = list((data / "detections").glob("*/*/*/metadata.json"))
        if events:
            assert json.loads(events[0].read_text(encoding="utf-8"))["detections"] == 1
            assert events[0].with_name("best.jpg").stat().st_size > 0
            return
        time.sleep(min(0.2, remaining))
    raise TimeoutError("The detector recorded no event")


def stop_application(process: subprocess.Popen, timeout: float = 40) -> None:
    if process.poll() is not None:
        raise RuntimeError(
            f"The server exited before it was stopped (status {process.returncode})"
        )
    process.stdin.write(b"quit\n")
    process.stdin.flush()
    try:
        status = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("The server did not stop gracefully") from error
    if status != 0:
        raise RuntimeError(f"The server stopped with status {status}")


def smoke(command: list[str], app_web: Path | None = None) -> None:
    with tempfile.TemporaryDirectory(prefix="ai-detector-bundle-") as temporary:
        data = Path(temporary)
        # A 16 x 16 uncompressed BMP needs no third-party image library.
        pixels = bytes([80, 100, 120]) * 16 * 16
        header = b"BM" + struct.pack("<IHHI", 54 + len(pixels), 0, 0, 54)
        header += struct.pack(
            "<IiiHHIIiiII", 40, 16, 16, 1, 24, 0, len(pixels), 0, 0, 0, 0
        )
        (data / "input.bmp").write_bytes(header + pixels)
        (data / "config.json").write_text(
            json.dumps(
                {
                    "cameras": {"picture": {"source": "input.bmp"}},
                    "detectors": {
                        "general": {
                            "cameras": {"picture": {}},
                            "exporters": {"disk": {}},
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        (data / "app.json").write_text(
            json.dumps({"monitoring": True}), encoding="utf-8"
        )
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        env = {**os.environ, "AIDETECTOR_DATA_DIR": str(data)}
        if app_web:
            env["AIDETECTOR_APP"] = str(app_web)
        with (data / "server.log").open("w+", encoding="utf-8") as log:
            process = subprocess.Popen(
                [*command, "--serve", "--attached", "--host", "127.0.0.1"]
                + ["--port", str(port)],
                env=env,
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=log,
            )
            try:
                deadline = time.monotonic() + 90
                wait_for_setup(process, f"http://127.0.0.1:{port}/", deadline)
                wait_for_detection(process, data, deadline)
                stop_application(process)
                print(
                    "Smoke passed: the app served, the detector started, an event recorded and a graceful stop."
                )
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
                process.stdin.close()
                log.seek(0)
                print(log.read())
                for transcript in sorted((data / "logs").glob("*.log")):
                    print(f"--- {transcript.name}")
                    print(transcript.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-web", type=Path)
    parser.add_argument("program", nargs="+")
    args = parser.parse_args()
    smoke(args.program, args.app_web)
