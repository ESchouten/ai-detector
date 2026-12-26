"""Apply local ad-hoc code signatures; Sparkle separately authenticates updates."""

import argparse
import plistlib
import subprocess
from pathlib import Path

# How the binaries in an Apple Silicon application start: arm64 alone, or universal.
MACH_O = {b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"}


def codesign(path: Path, *options: str) -> None:
    subprocess.run(
        ["codesign", "--force", "--sign", "-", *options, str(path)], check=True
    )


def sign_app(app: Path) -> None:
    entitlements = Path(__file__).parent / "macos" / "entitlements.plist"
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    main = app / "Contents/MacOS" / info["CFBundleExecutable"]
    for file in sorted(app.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if file == main or file.is_symlink() or not file.is_file():
            continue
        with file.open("rb") as stream:
            native = stream.read(4) in MACH_O
        if not native:
            continue
        options = []
        if file.name == "ai-detector-web":
            options = ["--entitlements", str(entitlements)]
        elif file.name == "Downloader":
            options = ["--preserve-metadata=entitlements"]
        codesign(file, *options)
    for bundle in sorted(
        (
            path
            for path in app.rglob("*")
            if path.suffix in {".framework", ".app", ".xpc"}
        ),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        if not bundle.is_symlink():
            options = []
            if bundle.name == "Detector.app":
                options = ["--entitlements", str(entitlements)]
            elif bundle.name == "Downloader.xpc":
                options = ["--preserve-metadata=entitlements"]
            codesign(bundle, *options)
    codesign(app)
    subprocess.run(
        ["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(app)],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    sign_app(args.artifact)
