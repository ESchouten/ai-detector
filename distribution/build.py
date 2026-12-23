"""Build a desktop download locally, or run the same individual stages in CI.

The detector is frozen with PyInstaller; it is also the server. The desktop app (Compose,
app/) carries it among its resources, with the app for browsers and release.json, which
tells the app which release it is and where its signed updates are.
"""

import argparse
import base64
import json
import os
import platform as host
import shutil
import subprocess
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

from nvidia_runtime import stage_nvidia_runtime
from updates import numeric_version

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
# Where the desktop app's build takes its resources from (app/composeApp/build.gradle.kts).
RESOURCES = APP / "composeApp/build/app-resources/common"

# The detector's dependencies for each download.
EXTRAS = {"macos-arm64": "default", "windows-x64": "windowsml", "linux-x64": "default"}
# The hook here keeps aidetector/version.py outside the frozen archive.
HOOKS = ROOT / "distribution/pyinstaller-hooks"


def run(*arguments: str | Path, cwd: Path = ROOT, env: dict | None = None) -> None:
    command = [str(argument) for argument in arguments]
    # Windows package managers are .cmd entrypoints; resolve them before Popen.
    command[0] = shutil.which(command[0]) or command[0]
    started = perf_counter()
    try:
        subprocess.run(command, cwd=cwd, env=env, check=True)
    finally:
        print(
            f"Build command {Path(command[0]).name} finished in {perf_counter() - started:.1f}s",
            flush=True,
        )


@contextmanager
def build_metadata(path: Path, content: str):
    original = path.read_bytes()
    path.write_text(content, encoding="utf-8")
    try:
        yield
    finally:
        path.write_bytes(original)


def build_detector(args) -> Path:
    extra = EXTRAS[args.platform]
    if not args.skip_dependencies:
        run(
            "uv",
            "sync",
            "--locked",
            "--python",
            (ROOT / "detector/.python-version").read_text().strip(),
            "--extra",
            extra,
            "--extra",
            "server",
            cwd=ROOT / "detector",
        )
    # Ultralytics loads models and trackers by name. ImageIO's FFmpeg binary and
    # ONNX Runtime's provider DLLs are handled by upstream hooks.
    flags = [
        "--onedir",
        "--additional-hooks-dir",
        HOOKS,
        "--collect-all=ultralytics",
        # The presets that come with it (aidetector.server.settings.presets).
        "--add-data",
        f"{ROOT / 'config'}{os.pathsep}config",
    ]
    # Our exports use FP32/FP16. Exclude the unused reference evaluator and
    # INT8 tools that import it during PyInstaller's Windows DLL scan.
    flags += [
        "--collect-data=onnx",
        "--copy-metadata=onnx",
        "--exclude-module=onnx.reference",
        "--exclude-module=onnxruntime.quantization",
    ]
    # torchvision 0.29 loads its operators from _C_stable by file path, and the
    # upstream hook still names the former _C.
    flags += ["--hidden-import=torchvision._C_stable"]
    if extra == "windowsml":
        # Windows ML's ORT helpers modify sys.path and import sibling .py files.
        # The upstream DLL hook alone cannot collect those dynamic imports.
        flags += [
            "--collect-all=onnxruntime",
            "--collect-all=winui3",
            "--collect-all=winrt",
            "--copy-metadata=wasdk-microsoft-windows-ai-machinelearning",
            "--copy-metadata=winrt-runtime",
        ]
    if args.platform == "macos-arm64":
        flags += [
            "--windowed",
            "--osx-bundle-identifier",
            "io.github.eschouten.ai-detector.detector",
            # Prepared Core ML models are named after the converter's version.
            "--copy-metadata=coremltools",
        ]
    metadata = (
        f"TYPE = {extra!r}\nREF_NAME = {args.ref!r}\n"
        f"PREVIEW = {args.channel == 'preview'!r}\n"
    )
    with build_metadata(ROOT / "detector/src/aidetector/version.py", metadata):
        run(
            "uv",
            "run",
            "--no-sync",
            "pyinstaller",
            "src/aidetector/__main__.py",
            "--name",
            "aidetector",
            *flags,
            "--paths",
            "src",
            "--specpath",
            ROOT / "detector/build",
            "--noconfirm",
            cwd=ROOT / "detector",
        )
    artifact = "aidetector.app" if args.platform == "macos-arm64" else "aidetector"
    destination = ROOT / "detector/dist" / artifact
    if args.platform == "windows-x64":
        stage_nvidia_runtime(ROOT, destination / "nvidia-runtime", args.ref)
    return destination


def stamp_detector(folder: Path, reference: str) -> None:
    """Give a detector frozen earlier from the same sources this build's reference.

    Freezing takes minutes and its result depends only on the detector's sources and
    locked dependencies. The reference is the one thing that differs per build: it is
    in aidetector/version.py, which the build keeps as a plain file for this purpose.
    """
    versions = [
        path for path in folder.rglob("aidetector/version.py") if not path.is_symlink()
    ]
    for version in versions:
        lines = version.read_text(encoding="utf-8").splitlines()
        version.write_text(
            "\n".join(
                f"REF_NAME = {reference!r}" if line.startswith("REF_NAME = ") else line
                for line in lines
            )
            + "\n",
            encoding="utf-8",
        )
    if folder.suffix == ".app" and host.system() == "Darwin":
        # The file is a sealed resource of the bundle PyInstaller signed.
        run("codesign", "--force", "--deep", "--sign", "-", folder)


def detector_program(detector: Path) -> Path:
    """The executable of a frozen detector, which is also the server."""
    if detector.suffix == ".app":
        return detector / "Contents/MacOS/aidetector"
    return detector / ("aidetector.exe" if os.name == "nt" else "aidetector")


def release_metadata(args) -> dict | None:
    """What the app needs for its own updates; none for a build of one's own."""
    if not args.update_feed:
        return None
    if not args.update_feed.startswith("https://"):
        raise ValueError("Release update feeds must use HTTPS")
    if len(base64.b64decode(args.public_key or "", validate=True)) != 32:
        raise ValueError("Release updates require the public Ed25519 key")
    numeric_version(args.build_version)
    return {
        "feed": args.update_feed,
        "key": args.public_key,
        "channel": args.channel,
        "build": args.build_version,
    }


def stage_resources(detector: Path, release: dict | None) -> None:
    """Put the detector and release.json where the app's build takes its resources from."""
    shutil.rmtree(RESOURCES / "detector", ignore_errors=True)
    (RESOURCES / "release.json").unlink(missing_ok=True)
    RESOURCES.mkdir(parents=True, exist_ok=True)
    if detector.suffix == ".app":
        shutil.copytree(detector, RESOURCES / "detector" / detector.name, symlinks=True)
    else:
        shutil.copytree(detector, RESOURCES / "detector", symlinks=True)
    if release:
        (RESOURCES / "release.json").write_text(json.dumps(release) + "\n", "utf-8")


def build_app(args) -> Path:
    """The desktop app with the detector inside: build/compose/binaries/main/app."""
    stage_resources(args.detector, release_metadata(args))
    gradle = APP / ("gradlew.bat" if os.name == "nt" else "gradlew")
    env = {
        **os.environ,
        "AIDETECTOR_VERSION": args.version,
        "AIDETECTOR_BUILD_VERSION": args.build_version or args.version,
        **({"AIDETECTOR_UPDATE_KEY": args.public_key} if args.update_feed else {}),
    }
    output = APP / "composeApp/build/compose/binaries/main/app"
    shutil.rmtree(output, ignore_errors=True)
    run(
        gradle,
        "--no-daemon",
        "--console=plain",
        ":composeApp:createDistributable",
        cwd=APP,
        env=env,
    )
    app = output / (
        "AI Detector.app" if args.platform == "macos-arm64" else "AI Detector"
    )
    keep_executable(RESOURCES / "detector", next(app.rglob("resources/detector")))
    return app


def keep_executable(source: Path, copy: Path) -> None:
    """The app's build copies resources without their permissions: the detector, and the
    programs it carries (FFmpeg), must stay executable."""
    for file in source.rglob("*"):
        if file.is_file() and not file.is_symlink() and os.access(file, os.X_OK):
            (copy / file.relative_to(source)).chmod(0o755)


def build_all(args) -> None:
    from installers import build_installer
    from sign_macos import sign_app
    from smoke import smoke

    args.detector = args.detector or build_detector(args)
    app = build_app(args)
    if args.platform == "macos-arm64":
        sign_app(app)
    smoke([str(detector_program(args.detector))], app_web=RESOURCES / "app-web")
    print(build_installer(app, args.platform, args.version, args.output))


def native_platform() -> str:
    system, machine = host.system(), host.machine().lower()
    targets = {
        ("Darwin", "arm64"): "macos-arm64",
        ("Windows", "amd64"): "windows-x64",
        ("Windows", "x86_64"): "windows-x64",
        ("Linux", "x86_64"): "linux-x64",
        ("Linux", "amd64"): "linux-x64",
    }
    if (system, machine) not in targets:
        raise ValueError(
            f"Unsupported build machine: {system} {machine}. Use an Apple Silicon Mac, Windows x64 or Linux x64."
        )
    return targets[system, machine]


def required_tools(args) -> set[str]:
    tools = set()
    if args.stage == "detector" or (args.stage == "all" and not args.detector):
        tools.add("uv")
        if args.platform == "macos-arm64":
            tools.update(("xcrun", "codesign"))
    if args.stage in {"app", "all"}:
        tools.add("java")
    if args.stage == "all":
        tools.update(
            {
                "macos-arm64": ("codesign", "hdiutil", "dotnet", "ditto"),
                "windows-x64": ("dotnet",),
                "linux-x64": ("desktop-file-validate", "dpkg-deb"),
            }[args.platform]
        )
    return tools


def preflight(args) -> None:
    args.platform = native_platform()
    if args.stage == "all":
        args.output = args.output.resolve()
    if args.stage in {"app", "all"} and args.detector:
        args.detector = args.detector.resolve()
    missing = sorted(
        tool for tool in required_tools(args) if shutil.which(tool) is None
    )
    if missing:
        raise ValueError(
            f"Install these build tools first: {', '.join(missing)}. See distribution/README.md."
        )
    if args.stage in {"app", "all"}:
        numeric_version(args.version)
        if args.detector and not detector_program(args.detector).is_file():
            raise ValueError(
                f"The frozen detector is missing: {detector_program(args.detector)}"
            )
    if args.stage == "all":
        validate_output(args.output)
        if args.platform == "macos-arm64" and find_spec("dmgbuild") is None:
            raise ValueError(
                "Install distribution/requirements.txt in this Python environment before building the Mac installer."
            )


def validate_output(output: Path) -> None:
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(
            f"Choose a fresh output directory with --output: {output} already exists and is not empty."
        )
    parent = output
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir() or not os.access(parent, os.W_OK):
        raise ValueError(f"Build output is not writable: {output}")


def parse_arguments(argv: list[str] | None = None):
    reference = argparse.ArgumentParser(add_help=False)
    reference.add_argument(
        "--ref", default="main", help="Git reference the programs report"
    )
    reference.add_argument(
        "--channel",
        choices=["stable", "preview"],
        default="stable",
        help="A preview keeps the presets it was built with",
    )
    reference.add_argument(
        "--skip-dependencies",
        action="store_true",
        help="The detector's dependencies are already installed",
    )
    app = argparse.ArgumentParser(add_help=False)
    app.add_argument("--version", default="0.0.0", help="Numeric application version")
    app.add_argument(
        "--build-version", help="One numbering across releases and previews"
    )
    app.add_argument("--update-feed", help="Where the signed update feeds are")
    app.add_argument(
        "--public-key",
        default=os.environ.get("SPARKLE_PUBLIC_KEY"),
        help="The release key that signs the update feeds",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    full = stages.add_parser(
        "all",
        parents=[reference, app],
        help="Build and smoke-test a complete download",
    )
    full.add_argument("--output", type=Path, default=ROOT / "application-dist")
    full.add_argument("--detector", type=Path, help="Reuse an already frozen detector")
    stages.add_parser(
        "detector",
        parents=[reference],
        help="Freeze the detector using the shared hooks",
    )
    desktop = stages.add_parser(
        "app", parents=[reference, app], help="Build the desktop app around a detector"
    )
    desktop.add_argument("--detector", type=Path, required=True)
    stamp = stages.add_parser(
        "stamp-detector",
        help="Write a build reference into a detector frozen from the same sources",
    )
    stamp.add_argument("folder", type=Path)
    stamp.add_argument("--ref", required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_arguments()
    if args.stage == "stamp-detector":
        stamp_detector(args.folder, args.ref)
        raise SystemExit(0)
    try:
        preflight(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if args.stage == "all":
        build_all(args)
    elif args.stage == "detector":
        build_detector(args)
    else:
        print(build_app(args))
