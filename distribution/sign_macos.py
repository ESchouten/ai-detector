"""Sign the desktop app ad hoc, from the inside out; the release key authenticates updates."""

import argparse
import subprocess
from pathlib import Path

MACH_O = {
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf",
    b"\xbf\xba\xfe\xca",
}


def sign(path: Path, *options: str) -> None:
    subprocess.run(
        ["codesign", "--force", "--sign", "-", *options, str(path)], check=True
    )


def sign_app(app: Path) -> None:
    entitlements = Path(__file__).parent / "macos" / "entitlements.plist"
    deepest_first = sorted(
        app.rglob("*"), key=lambda item: len(item.parts), reverse=True
    )
    for file in deepest_first:
        if file.is_symlink() or not file.is_file():
            continue
        with file.open("rb") as stream:
            if stream.read(4) in MACH_O:
                sign(file)
    for bundle in deepest_first:
        if bundle.suffix in {".framework", ".app"} and not bundle.is_symlink():
            # The detector's Python compiles code as it runs.
            options = (
                ["--entitlements", str(entitlements)]
                if bundle.name == "aidetector.app"
                else []
            )
            sign(bundle, *options)
    sign(app)
    subprocess.run(
        ["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(app)],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    sign_app(parser.parse_args().app)
