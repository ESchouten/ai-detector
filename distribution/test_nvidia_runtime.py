"""Check the real exported GPU dependency contract without downloading GPU binaries."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from functools import partial
from pathlib import Path

from nvidia_runtime import stage_nvidia_runtime

ROOT = Path(__file__).resolve().parent.parent


class NvidiaRuntimeTest(unittest.TestCase):
    def test_staged_runtime_contains_current_code_and_resolves_hashed_windows_wheels(
        self,
    ):
        uv = shutil.which("uv")
        if uv is None:
            self.skipTest("Requires the repository's pinned uv executable")
        project = tomllib.loads((ROOT / "detector/pyproject.toml").read_text())
        pinned = project["tool"]["uv"]["required-version"].removeprefix("==")
        version = subprocess.check_output([uv, "--version"], text=True)
        if version.split()[1] != pinned:
            self.skipTest(f"Requires uv {pinned}, matching the shipped bootstrap")
        python = (ROOT / "detector/.python-version").read_text().strip()
        abi = "cp" + "".join(python.split(".")[:2])
        with tempfile.TemporaryDirectory(prefix="nvidia stage ") as temporary:
            folder = Path(temporary) / "payload"
            stage_nvidia_runtime(ROOT, folder, "test-nvidia")
            self.assertEqual((folder / "uv.exe").read_bytes(), Path(uv).read_bytes())
            self.assertTrue((folder / "uv-LICENSE-MIT").is_file())
            self.assertTrue((folder / "uv-LICENSE-APACHE").is_file())
            self.assertEqual(
                json.loads((folder / "runtime.json").read_text())["python"], python
            )
            source = ROOT / "detector/src/aidetector"
            for file in source.rglob("*.py"):
                copied = folder / "app/aidetector" / file.relative_to(source)
                if file.name != "version.py":
                    self.assertEqual(file.read_bytes(), copied.read_bytes())
            self.assertIn(
                "TYPE = 'cuda'", (folder / "app/aidetector/version.py").read_text()
            )
            self.assertFalse(
                list(folder.rglob("*.dll")), "GPU DLLs must stay out of the installer"
            )
            self.assert_windows_wheels(folder, temporary, python, abi)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "compileall",
                    "-q",
                    str(folder / "app"),
                    str(folder / "run.py"),
                ],
                check=True,
            )

    def assert_windows_wheels(self, folder, temporary, python, abi):
        uv = shutil.which("uv")
        lock = folder / "pylock.cuda.toml"
        packages = tomllib.loads(lock.read_text())["packages"]
        torch = next(item for item in packages if item["version"].endswith("+cu132"))
        self.assertEqual(torch["name"], "torch")
        wheels = [
            item for item in torch["wheels"] if f"{abi}-{abi}-win_amd64" in item["url"]
        ]
        self.assertEqual(len(wheels), 1)
        self.assertEqual(len(wheels[0]["hashes"]["sha256"]), 64)
        runtime = next(item for item in packages if item["name"] == "onnxruntime-gpu")
        # ONNX Runtime is built with CUDA 13 from this release on.
        self.assertGreaterEqual(tuple(map(int, runtime["version"].split("."))), (1, 27))
        result = subprocess.run(
            [
                uv,
                "pip",
                "sync",
                "--dry-run",
                "--python-version",
                python,
                "--python-platform",
                "x86_64-pc-windows-msvc",
                "--target",
                str(Path(temporary) / "environment"),
                "--only-binary",
                ":all:",
                "--require-hashes",
                str(lock),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"torch=={torch['version']}", result.stderr)
        self.assertIn(f"onnxruntime-gpu=={runtime['version']}", result.stderr)
        tensor_rt = "tensorrt-cu13"
        tensor_rt_lock = folder / "pylock.tensorrt.toml"
        tensor_rt_packages = tomllib.loads(tensor_rt_lock.read_text())["packages"]
        self.assertEqual(
            {package["name"] for package in tensor_rt_packages},
            {tensor_rt, f"{tensor_rt}-bindings", f"{tensor_rt}-libs"},
        )
        self.assertTrue(
            all(package["version"] == "10.16.1.11" for package in tensor_rt_packages)
        )
        result = subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--dry-run",
                "--python-version",
                python,
                "--python-platform",
                "x86_64-pc-windows-msvc",
                "--target",
                str(Path(temporary) / "environment"),
                "--only-binary",
                ":all:",
                "--no-binary",
                tensor_rt,
                "--require-hashes",
                "-r",
                str(tensor_rt_lock),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"{tensor_rt}-libs==10.16.1.11", result.stderr)


@unittest.skipUnless(
    os.environ.get("NVIDIA_RUNTIME_BUNDLE") and sys.platform == "win32",
    "Installs the staged bundle for real, on Windows",
)
class NvidiaInstallationTest(unittest.TestCase):
    """What a Windows computer with an NVIDIA card installs, as the server does it."""

    def test_the_bundle_installs_cuda_and_tensorrt_and_refuses_a_missing_card(self):
        bundle = Path(os.environ["NVIDIA_RUNTIME_BUNDLE"]).resolve()
        uv = str(bundle / "uv.exe")
        python_version = json.loads((bundle / "runtime.json").read_text())["python"]
        with tempfile.TemporaryDirectory(prefix="nvidia install ") as temporary:
            environment = Path(temporary) / "environment"
            python = str(environment / "Scripts/python.exe")
            run = partial(subprocess.run, check=True, timeout=1800)
            run([uv, "venv", "--no-config", "--python", python_version, str(environment)])  # fmt: skip
            run([uv, "pip", "sync", "--no-config", "--python", python, "--only-binary", ":all:", "--require-hashes", str(bundle / "pylock.cuda.toml")])  # fmt: skip
            detector = [python, "-I", "-u", str(bundle / "run.py")]
            # A hosted runner has no card: the check that comes before readiness must fail.
            self.assertNotEqual(
                subprocess.run([*detector, "--check-cuda"], timeout=60).returncode, 0
            )
            run([python, "-I", "-c", 'import torch, torchvision, onnxruntime; assert torch.version.cuda == "13.2"; assert "CUDAExecutionProvider" in onnxruntime.get_available_providers(); torchvision.ops.nms(torch.zeros((1, 4)), torch.ones(1), 0.5)'])  # fmt: skip
            config = Path(temporary) / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "cameras": {"barn": {"source": "video.mp4"}},
                        "detectors": {"activity": {"cameras": {"barn": {}}}},
                    }
                )
            )
            checked = run(
                [*detector, "--config", str(config), "--check-config"],
                capture_output=True,
                text=True,
            )
            self.assertRegex(checked.stdout, "Configuration valid: 1 detector")
            run(
                [
                    uv,
                    "pip",
                    "install",
                    "--no-config",
                    "--python",
                    python,
                    "--require-hashes",
                    "--only-binary",
                    ":all:",
                    "--no-binary",
                    "tensorrt-cu13",
                    "-r",
                    str(bundle / "pylock.tensorrt.toml"),
                ],  # fmt: skip
                env={**os.environ, "NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP": "1"},
            )
            run([python, "-I", "-c", 'import torch, tensorrt; assert torch.version.cuda == "13.2"; assert tensorrt.__version__ == "10.16.1.11"'])  # fmt: skip
