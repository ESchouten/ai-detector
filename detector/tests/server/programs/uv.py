"""uv in place of the real one: it makes an environment whose Python is the
fake python.py, puts the folders of the listed packages in it, and fails as
fixture.json beside it says."""

import json
import re
import shutil
import sys
from pathlib import Path

bundle = Path(__file__).parent
fixture = json.loads((bundle / "fixture.json").read_text())
arguments = sys.argv[1:]
with (bundle / "uv-calls.txt").open("a") as calls:
    told = arguments if arguments[0] == "cache" else arguments[:2]
    calls.write(" ".join(told) + "\n")
if arguments[0] == "venv":
    scripts = Path(arguments[-1]) / "Scripts"
    scripts.mkdir(parents=True)
    shutil.copy(bundle / "python.exe.in", scripts / "python.exe")
    (scripts / "python.exe").chmod(0o755)
elif arguments[:2] == ["pip", "sync"]:
    python = Path(arguments[arguments.index("--python") + 1])
    packages = python.parents[1] / "Lib" / "site-packages"
    for package, version in re.findall(
        r"(\S+)==(\S+)", Path(arguments[-1]).read_text()
    ):
        (packages / f"{package}-{version}.dist-info").mkdir(parents=True)
elif arguments[0] == "cache" and fixture.get("cache_fails"):
    print("the cache is in use")
    sys.exit(2)
elif arguments[:2] == ["pip", "install"] and fixture.get("tensorrt_download_fails"):
    print("tensorrt-cu13 could not be downloaded")
    sys.exit(1)
