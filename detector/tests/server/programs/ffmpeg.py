"""FFmpeg in place of the real one: a camera address says how the camera answers."""

import sys
from pathlib import Path

arguments = sys.argv[1:]
source = arguments[arguments.index("-i") + 1]
if "login" in source:
    sys.stderr.write(
        f"[rtsp @ 0x1] method DESCRIBE failed: 401 Unauthorized {source}\n"
    )
    sys.exit(1)
if "nobody" in source:
    sys.stderr.write(
        "Connection to tcp://192.168.1.99:554 failed: Connection refused\n"
    )
    sys.exit(1)
if "full" in source:
    sys.stderr.write("Error writing picture: No space left on device\n")
    sys.exit(1)
Path(arguments[-1]).write_bytes(
    b"\xff\xd8 picture of " + source.encode() + b" \xff\xd9"
)
