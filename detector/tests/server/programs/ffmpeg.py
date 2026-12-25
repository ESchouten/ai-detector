#!python
"""FFmpeg in place of the real one: a camera's address says how it answers."""

import sys
import time
from pathlib import Path

arguments = sys.argv[1:]
source = arguments[arguments.index("-i") + 1]
FAILURES = {
    "login": f"[rtsp @ 0x1] method DESCRIBE failed: 401 Unauthorized {source}",
    "nobody": "Connection to tcp://192.168.1.99:554 failed: Connection refused",
    "full": "Error writing picture: No space left on device",
}
for word, said in FAILURES.items():
    if word in source:
        sys.exit(said)


def picture(number=0):
    return b"\xff\xd8 picture %d of %s \xff\xd9" % (number, source.encode())


if arguments[-1] != "pipe:1":
    Path(arguments[-1]).write_bytes(picture())
    sys.exit()
for number in range(3 if "ends" in source else 1_000_000):
    jpeg = picture(number)
    sys.stdout.buffer.write(
        b"--ffmpeg\r\nContent-type: image/jpeg\r\nContent-length: %d\r\n\r\n%s\r\n"
        % (len(jpeg), jpeg)
    )
    sys.stdout.buffer.flush()
    time.sleep(0.01)
