"""Build AI Detector for the computer this runs on. CI runs the same stages.

The detector, which is also the server, is frozen with PyInstaller. The desktop app (app/) gets it
inside, with the app for browsers, and becomes a download (installers.py).
"""

import argparse
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from installers import INSTALLERS
from nvidia_runtime import stage_nvidia_runtime

ROOT = Path(__file__).resolve().parent.parent
VERSION = "src/aidetector/version.py"


@dataclass(frozen=True)
class Target:
    """A computer that there is a download for."""

    name: str
    # The detector's dependencies on it.
    extra: str
    # What PyInstaller makes.
    detector: str
    # What Gradle makes, and where the app in it looks for what comes with it (Installation.kt).
    app: str
    resources: str
    # What has to be on this computer to make the download.
    tools: tuple[str, ...]


TARGETS = {
    ("Darwin", "arm64"): Target(
        "macos-arm64",
        "default",
        "aidetector.app",
        "AI Detector.app",
        "Contents/app/resources",
        ("codesign", "ditto", "dotnet", "hdiutil"),
    ),
    ("Windows", "AMD64"): Target(
        "windows-x64",
        "windowsml",
        "aidetector",
        "AI Detector",
        "app/resources",
        ("dotnet",),
    ),
    ("Linux", "x86_64"): Target(
        "linux-x64",
        "default",
        "aidetector",
        "AI Detector",
        "lib/app/resources",
        ("dpkg-deb",),
    ),
}


def run(*command: str | Path, cwd: Path, env: dict | None = None) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True)


def freeze(target: Target, ref: str, channel: str) -> Path:
    """The detector as a program with all it needs."""
    detector = ROOT / "detector"
    python = (detector / ".python-version").read_text().strip()
    extras = ("--extra", target.extra, "--extra", "server")
    run("uv", "sync", "--locked", "--python", python, *extras, cwd=detector)
    # Ultralytics loads models and trackers by name. ImageIO's FFmpeg binary and
    # ONNX Runtime's provider DLLs are handled by upstream hooks.
    flags = [
        "--onedir",
        # The hook here keeps aidetector/version.py outside the frozen archive.
        *("--additional-hooks-dir", ROOT / "distribution/pyinstaller-hooks"),
        "--collect-all=ultralytics",
        # What cameras can be asked, which the library reads from files.
        "--collect-data=onvif",
        # The presets that come with it (aidetector.server.settings.presets).
        *("--add-data", f"{ROOT / 'config'}{os.pathsep}config"),
        # Our exports use FP32/FP16. Exclude the unused reference evaluator and
        # INT8 tools that import it during PyInstaller's Windows DLL scan.
        "--collect-data=onnx",
        "--copy-metadata=onnx",
        "--exclude-module=onnx.reference",
        "--exclude-module=onnxruntime.quantization",
        # torchvision 0.29 loads its operators from _C_stable by file path, and the
        # upstream hook still names the former _C.
        "--hidden-import=torchvision._C_stable",
    ]
    if target.name == "windows-x64":
        # Windows ML's ORT helpers modify sys.path and import sibling .py files.
        # The upstream DLL hook alone cannot collect those dynamic imports.
        flags += [
            "--collect-all=onnxruntime",
            "--collect-all=winui3",
            "--collect-all=winrt",
            "--copy-metadata=wasdk-microsoft-windows-ai-machinelearning",
            "--copy-metadata=winrt-runtime",
        ]
    if target.name == "macos-arm64":
        flags += [
            "--windowed",
            *("--osx-bundle-identifier", "io.github.eschouten.ai-detector.detector"),
            # Prepared Core ML models are named after the converter's version.
            "--copy-metadata=coremltools",
        ]
    version = detector / VERSION
    original = version.read_bytes()
    version.write_text(f"TYPE = {target.extra!r}\n{reference(ref, channel)}", "utf-8")
    try:
        run(
            *("uv", "run", "--no-sync", "pyinstaller", "src/aidetector/__main__.py"),
            *("--name", "aidetector", *flags, "--paths", "src"),
            *("--specpath", detector / "build", "--noconfirm"),
            cwd=detector,
        )
    finally:
        version.write_bytes(original)
    frozen = detector / "dist" / target.detector
    if target.name == "linux-x64":
        # PyTorch's package for Linux also holds the programs that test it.
        torch = frozen / "_internal/torch"
        for program in [*torch.glob("test/*"), *torch.glob("bin/*[Tt]est*")]:
            program.unlink()
    if target.name == "windows-x64":
        stage_nvidia_runtime(ROOT, frozen / "nvidia-runtime", ref)
    return frozen


def reference(ref: str, channel: str) -> str:
    """The lines of aidetector/version.py that say which build it is of. A preview keeps the
    presets that came with it."""
    return f"REF_NAME = {ref!r}\nPREVIEW = {channel == 'preview'!r}\n"


def stamp(detector: Path, ref: str, channel: str) -> None:
    """Make a detector that was frozen before from the same sources one of this build.

    Freezing takes minutes, and only aidetector/version.py is of a build. It is a file of its own
    in the detector for this.
    """
    for version in detector.rglob("aidetector/version.py"):
        if not version.is_symlink():
            kind = re.search(r"^TYPE = .*\n", version.read_text("utf-8"))[0]
            version.write_text(kind + reference(ref, channel), "utf-8")
    if detector.suffix == ".app":
        # The file is under the seal PyInstaller put on it.
        run("codesign", "--force", "--deep", "--sign", "-", detector, cwd=ROOT)


def build_app(target: Target, detector: Path, args) -> Path:
    """The desktop app with all that comes with it, as the installers take it."""
    gradle = ROOT / "app" / ("gradlew.bat" if os.name == "nt" else "gradlew")
    run(
        *(gradle, "--no-daemon", "--console=plain", ":composeApp:createDistributable"),
        cwd=ROOT / "app",
        env={**os.environ, "AIDETECTOR_VERSION": args.version},
    )
    app = ROOT / "app/composeApp/build/compose/binaries/main/app" / target.app
    resources = app / target.resources
    # Gradle would make files of the links in it, and its programs could not be started any more.
    shutil.copytree(detector, resources / detector.name, symlinks=True)
    if args.update_feed:
        release = {
            "feed": args.update_feed,
            "key": args.public_key,
            "channel": args.channel,
            "build": args.build_version,
        }
        (resources / "release.json").write_text(json.dumps(release), "utf-8")
        if target.name == "macos-arm64":
            # Version 1.0 updates by these. It takes only an app with the key it has itself.
            about = app / "Contents/Info.plist"
            values = plistlib.loads(about.read_bytes()) | {
                "CFBundleShortVersionString": args.version,
                "CFBundleVersion": args.build_version,
                "SUPublicEDKey": args.public_key,
            }
            about.write_bytes(plistlib.dumps(values))
    return app


def build(target: Target, args) -> Path:
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"{args.output} is not empty. Choose another with --output.")
    # Rather now than after the minutes that the rest takes.
    missing = [tool for tool in ("java", *target.tools) if not shutil.which(tool)]
    if target.name == "macos-arm64" and not find_spec("dmgbuild"):
        missing.append("the Python packages of distribution/requirements.txt")
    if missing:
        raise SystemExit(f"Install {', '.join(missing)} first (distribution/README.md)")

    detector = args.detector or freeze(target, args.ref, args.channel)
    app = build_app(target, detector.resolve(), args)
    args.output.mkdir(parents=True, exist_ok=True)
    return INSTALLERS[target.name](app, args.version, args.output.resolve())


if __name__ == "__main__":
    of_build = argparse.ArgumentParser(add_help=False)
    of_build.add_argument("--ref", default="main", help="The tag or branch it is of")
    of_build.add_argument("--channel", choices=["stable", "preview"], default="preview")
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("detector", parents=[of_build], help="Freeze the detector")
    again = stages.add_parser(
        "stamp", parents=[of_build], help="Make a frozen detector one of another build"
    )
    again.add_argument("detector", type=Path)
    all_of_it = stages.add_parser("all", parents=[of_build], help="Build the download")
    all_of_it.add_argument("--detector", type=Path, help="Take this frozen detector")
    all_of_it.add_argument("--output", type=Path, default=ROOT / "application-dist")
    all_of_it.add_argument("--version", default="0.0.0", help="X.Y.Z")
    all_of_it.add_argument("--update-feed", help="Where its updates are announced")
    all_of_it.add_argument("--build-version", help="By which updates are compared")
    all_of_it.add_argument("--public-key", help="The key that signs its updates")
    args = parser.parse_args()
    if args.stage == "stamp":
        stamp(args.detector, args.ref, args.channel)
    else:
        machine = platform.system(), platform.machine()
        if machine not in TARGETS:
            raise SystemExit(f"There is no download for {' '.join(machine)}")
        if args.stage == "detector":
            print(freeze(TARGETS[machine], args.ref, args.channel))
        else:
            print(build(TARGETS[machine], args))
