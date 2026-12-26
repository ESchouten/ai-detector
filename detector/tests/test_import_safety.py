import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

PROBE = Path(__file__).parent / "support" / "import_safety.py"
SOURCE = Path(__file__).resolve().parents[1] / "src"
PACKAGE_PATHS = (sysconfig.get_path("purelib"), sysconfig.get_path("platlib"))


def run_probe(directory, paths, *modules):
    # -S excludes coverage/site startup hooks; packages remain importable through
    # explicit paths. The probe must not make exceptions for instrumentation I/O.
    return subprocess.run(
        [sys.executable, "-S", "-B", str(PROBE), *modules],
        cwd=directory,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths))},
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    "statement, diagnostic",
    [
        ("outside.read_text()", "file read (outside.txt)"),
        (
            "import threading; threading.Thread(target=lambda: None).start()",
            "thread start",
        ),
        (
            "import logging; logging.basicConfig(level=logging.INFO)",
            "logging configuration",
        ),
        # The probe keeps what it rejected, so catching its error hides nothing.
        (
            "try:\n    outside.write_text('changed')\nexcept Exception:\n    pass",
            "filesystem write",
        ),
    ],
)
def test_import_probe_rejects_side_effects(tmp_path, statement, diagnostic):
    outside = tmp_path / "outside.txt"
    outside.write_text("unchanged")
    (tmp_path / "unsafe_import.py").write_text(
        f"from pathlib import Path\noutside = Path({str(outside)!r})\n{statement}\n"
    )
    process = run_probe(tmp_path, (tmp_path, *PACKAGE_PATHS), "unsafe_import")
    assert process.returncode == 1, process.stdout + process.stderr
    assert diagnostic in process.stderr
    assert outside.read_text() == "unchanged"


def test_domain_imports_without_any_third_party_packages(tmp_path):
    process = run_probe(
        tmp_path, (SOURCE,), "aidetector.domain.events", "aidetector.domain.policy"
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert list(tmp_path.iterdir()) == []


def test_core_and_cli_imports_have_no_observed_side_effects(tmp_path):
    process = run_probe(
        tmp_path,
        (SOURCE, *PACKAGE_PATHS),
        "aidetector.configuration",
        "aidetector.application.pipeline",
        "aidetector.application.delivery",
        "aidetector.runtime",
        "aidetector.cli",
        "aidetector.schema",
        "aidetector.adapters.inference.model_assets",
        "aidetector.adapters.inference.windows_ml",
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert list(tmp_path.iterdir()) == []


def test_bootstrap_loads_no_inference_framework():
    script = (
        "import sys, aidetector.bootstrap; "
        "print({'torch', 'ultralytics', 'onnxruntime'} & set(sys.modules))"
    )
    process = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert process.stdout.strip() == "set()", process.stderr
