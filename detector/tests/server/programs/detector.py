#!python
"""A detector in place of the real one: what it does is set in
fixture-options.json beside its settings, and it leaves traces there."""

import base64
import json
import os
import sys
from pathlib import Path

arguments = sys.argv[1:]
if "--test-vlm" in arguments:
    # It answers as the AI did: a model called "away" does not.
    connection = json.loads(
        Path(arguments[arguments.index("--test-vlm") + 1]).read_text()
    )
    print("Asking the model")
    if connection["model"] in ("away", ["away"]):
        print("unreachable")
        sys.exit(1)
    print("passed")
    sys.exit(0)
options_file = Path("fixture-options.json")
options = json.loads(options_file.read_text()) if options_file.exists() else {}
Path("pid.txt").write_text(str(os.getpid()))
with Path("starts.txt").open("a") as starts:
    starts.write("started\n")
print("Camera rtsp://farmer:secret@camera.local/live?token=secret", flush=True)
config = json.loads(Path(arguments[arguments.index("--config") + 1]).read_text())
cameras = sorted(
    {camera for d in config["detectors"].values() for camera in d["cameras"]}
)
print(json.dumps({"type": "cameras", "cameras": cameras}), flush=True)
for event in options.get("status", []):
    print(json.dumps({"type": "status", **event}), flush=True)
if "exit" in options:
    sys.exit(options["exit"])
for line in sys.stdin:
    command = json.loads(line)
    if command["type"] == "stop":
        break
    if command["type"] == "words":
        print(f"Told to ask: {command['question']}", flush=True)
    # What it is asked to show, it sees.
    for camera in command.get("pictures", []):
        jpeg = base64.b64encode(f"picture of {camera}".encode()).decode()
        print(
            json.dumps({"type": "picture", "camera": camera, "jpeg": jpeg}), flush=True
        )
Path("flushed.txt").write_text("flushed")
sys.exit(options.get("stop_exit", 0))
