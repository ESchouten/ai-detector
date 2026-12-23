"""uv in place of the real one: it makes an environment whose Python is the
fake python.py, and fails as fixture.json beside it says."""

import json
import shutil
import sys
from pathlib import Path

bundle = Path(__file__).parent
fixture = json.loads((bundle / "fixture.json").read_text())
arguments = sys.argv[1:]
with (bundle / "uv-calls.txt").open("a") as calls:
    calls.write(" ".join(arguments[:2]) + "\n")
if arguments[0] == "venv":
    scripts = Path(arguments[-1]) / "Scripts"
    scripts.mkdir(parents=True)
    shutil.copy(bundle / "python.exe.in", scripts / "python.exe")
    (scripts / "python.exe").chmod(0o755)
elif arguments[:2] == ["pip", "install"] and fixture.get("tensorrt_download_fails"):
    print("tensorrt-cu13 could not be downloaded")
    sys.exit(1)
