"""Make the download of a built app (build.py). Nothing is installed here.

On Windows and the Mac, Velopack packs the app and later puts new versions in its place, which the
app finds by the lists of updates.py. People download its setup program, or a disk image with the
app. On Ubuntu it is a package, which adds our apt index to the system, so that new versions come
with the updates of everything else. What lies in linux/ goes into it as it is.
"""

import shutil
import subprocess
from pathlib import Path

ASSETS = Path(__file__).parent
ICONS = ASSETS.parent / "app/composeApp/icons"


def run(*command: str | Path) -> None:
    subprocess.run(command, cwd=ASSETS, check=True)


def velopack(app: Path, system: str, version: str, output: Path, *options: str) -> Path:
    """The folder with the installer Velopack makes for a system. The package that apps update with
    goes beside the other downloads."""
    folder = output / "velopack"
    run(
        *("dotnet", "tool", "run", "vpk", "--", f"[{system}]", "pack"),
        *("--packId", "AIDetector", "--packTitle", "AI Detector"),
        *("--packAuthors", "AI Detector contributors", "--packVersion", version),
        *("--packDir", app, "--outputDir", folder),
        # Always the whole app, so that what is installed is just what the release key signed.
        *("--delta", "None"),
        *options,
    )
    (package,) = folder.glob("*-full.nupkg")
    shutil.move(package, output)
    return folder


def windows(app: Path, version: str, output: Path) -> Path:
    made = velopack(
        app,
        "win",
        version,
        output,
        *("--mainExe", "AI Detector.exe", "--runtime", "win-x64"),
        *("--icon", str(ICONS / "app.ico"), "--shortcuts", "Desktop,StartMenuRoot"),
        "--noPortable",
    )
    download = output / f"AI-Detector-{version}-windows-x64-setup.exe"
    shutil.move(made / "AIDetector-win-Setup.exe", download)
    return download


def macos(app: Path, version: str, output: Path) -> Path:
    from dmgbuild import build_dmg

    # Everything in the app has a signature by now. Velopack puts its updater in, and seals the
    # app after that. "-" is a seal without a name: the release key vouches for updates.
    made = velopack(
        app,
        "osx",
        version,
        output,
        *("--mainExe", "AI Detector", "--signAppIdentity", "-", "--signDisableDeep"),
        "--noInst",
    )
    run("ditto", "-x", "-k", made / "AIDetector-osx-Portable.zip", made)
    sealed = made / "AI Detector.app"
    run("codesign", "--verify", "--deep", "--strict", "--verbose=2", sealed)
    download = output / f"AI-Detector-{version}-macos-arm64.dmg"
    build_dmg(
        str(download),
        "AI Detector",
        settings={
            "format": "UDZO",
            "files": [str(sealed)],
            "symlinks": {"Applications": "/Applications"},
            "icon": str(ICONS / "AI Detector.icns"),
            "background": str(ASSETS / "macos/background.png"),
            "window_rect": ((180, 180), (660, 420)),
            "default_view": "icon-view",
            "icon_locations": {sealed.name: (175, 210), "Applications": (485, 210)},
            "icon_size": 112,
            "text_size": 14,
            "grid_spacing": 80,
            "show_status_bar": False,
            "show_tab_view": False,
            "show_toolbar": False,
            "show_pathbar": False,
            "show_sidebar": False,
        },
    )
    return download


def linux(app: Path, version: str, output: Path) -> Path:
    package = output / "package"
    shutil.copytree(ASSETS / "linux", package)
    shutil.copytree(app, package / "opt/ai-detector", symlinks=True)
    if version.startswith("0.0."):
        # A preview has a lower number than the release it is newer than, with which Ubuntu would
        # replace it.
        shutil.rmtree(package / "etc/apt")
    control = package / "DEBIAN/control"
    control.write_text(control.read_text().replace("0.0.0", version, 1))
    # In a package, Java's launcher takes the first folder with this name for its runtime, and
    # PyTorch has one too.
    settings = package / "opt/ai-detector/lib/app/AI Detector.cfg"
    section = "[Application]\n"
    runtime = "app.runtime=$APPDIR/../runtime\n"
    settings.write_text(settings.read_text().replace(section, section + runtime, 1))
    download = output / f"AI-Detector-{version}-linux-amd64.deb"
    # Level 9 makes a slightly larger download in a much shorter time.
    compression = ("-Zzstd", "-z9")
    run("dpkg-deb", "--root-owner-group", *compression, "--build", package, download)
    return download


INSTALLERS = {"windows-x64": windows, "macos-arm64": macos, "linux-x64": linux}
