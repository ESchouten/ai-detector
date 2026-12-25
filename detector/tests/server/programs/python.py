#!python
"""The prepared environment's Python: its checks pass unless fixture.json says otherwise."""

import json
import sys
from pathlib import Path

fixture = json.loads((Path(sys.argv[3]).parent / "fixture.json").read_text())
if "--check-cuda" in sys.argv and fixture.get("cuda_fails"):
    print("CUDA is not available")
    sys.exit(1)
if "--check-tensorrt" in sys.argv and fixture.get("tensorrt_fails"):
    print("TensorRT could not load")
    sys.exit(1)
print("checked")
