"""Build the downloads from the desktop app (build.py app); never install them here.

Windows and macOS: Velopack packs the app, which then updates itself from the signed feed
(updates.py); people download its setup program (Windows) or a disk image of the app
(macOS). Ubuntu: a .deb that adds the apt repository, so the system's updates bring new
versions.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

from updates import numeric_version

ASSETS = Path(__file__).parent
ICONS = ASSETS.parent / "app/composeApp/icons"
PACK_ID = "AIDetector"


def velopack(app: Path, version: str, output: Path, *extra: str) -> Path:
    """vpk pack: the full package, its feed releases.<channel>.json and the installers."""
    folder = output / "velopack"
    subprocess.run(
        [
            "dotnet",
            "tool",
            "run",
            "vpk",
            "--",
            "pack",
            "--packId",
            PACK_ID,
            "--packTitle",
            "AI Detector",
            "--packAuthors",
            "AI Detector contributors",
            "--packVersion",
            version,
            "--packDir",
            str(app.resolve()),
            "--outputDir",
            str(folder.resolve()),
            # Updates are whole packages: their SHA-256 is what the release signs.
            "--delta",
            "None",
            *extra,
        ],
        check=True,
        cwd=ASSETS,
    )
    return folder


def macos(app: Path, version: str, output: Path) -> Path:
    from dmgbuild import build_dmg

    folder = velopack(app, version, output, "--mainExe", "AI Detector")
    # The app as Velopack made it (with its updater), from the portable download.
    packed = output / "packed"
    subprocess.run(
        ["ditto", "-x", "-k", str(folder / f"{PACK_ID}-osx-Portable.zip"), str(packed)],
        check=True,
    )
    image = output / f"AI-Detector-{version}-macos-arm64.dmg"
    if image.exists():
        raise FileExistsError(image)
    build_dmg(
        str(image),
        "AI Detector",
        settings={
            "format": "UDZO",
            "files": [str(packed / "AI Detector.app")],
            "symlinks": {"Applications": "/Applications"},
            "hide_extensions": ["AI Detector.app"],
            "icon": str(ICONS / "AI Detector.icns"),
            "background": str(ASSETS / "macos" / "background.png"),
            "window_rect": ((180, 180), (660, 420)),
            "default_view": "icon-view",
            "icon_locations": {
                "AI Detector.app": (175, 210),
                "Applications": (485, 210),
            },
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
    return image


def windows(app: Path, version: str, output: Path) -> Path:
    folder = velopack(
        app,
        version,
        output,
        "--mainExe",
        "AI Detector.exe",
        "--runtime",
        "win-x64",
        "--icon",
        str((ICONS / "app.ico").resolve()),
        "--shortcuts",
        "Desktop,StartMenuRoot",
        "--noPortable",
    )
    installer = output / f"AI-Detector-{version}-windows-x64-setup.exe"
    shutil.copy2(folder / f"{PACK_ID}-win-Setup.exe", installer)
    return installer


def linux_tree(app: Path, version: str, output: Path) -> Path:
    root = output / "debian"
    shutil.copytree(app, root / "opt" / "ai-detector", symlinks=True)
    menu = root / "usr" / "share" / "applications"
    menu.mkdir(parents=True)
    shutil.copy2(ASSETS / "linux" / "ai-detector.desktop", menu)
    # Opens in the tray at sign-in; the desktop's startup preferences can turn it off,
    # as can the app (Settings, This computer).
    autostart = root / "etc" / "xdg" / "autostart"
    autostart.mkdir(parents=True)
    shutil.copy2(
        ASSETS / "linux" / "ai-detector-autostart.desktop",
        autostart / "ai-detector.desktop",
    )
    # Later releases arrive through Ubuntu's software updates.
    sources = root / "etc" / "apt" / "sources.list.d"
    sources.mkdir(parents=True)
    shutil.copy2(ASSETS / "linux" / "ai-detector.sources", sources)
    control = root / "DEBIAN"
    control.mkdir()
    (control / "control").write_text(
        f"Package: ai-detector\nVersion: {version}\nArchitecture: amd64\n"
        "Maintainer: AI Detector contributors\n"
        "Section: video\nPriority: optional\n"
        "Depends: libc6 (>= 2.35), libstdc++6, libgl1, libglib2.0-0, libgomp1, libx11-6, libxext6, libxrender1, libxtst6, libxi6, libfreetype6, libfontconfig1, psmisc, gnome-startup-applications\n"
        "Homepage: https://github.com/ESchouten/ai-detector\n"
        "Description: Local camera monitoring and recordings\n"
        " Desktop application for Ubuntu 22.04 and 24.04 amd64.\n"
        " Opens in the tray at sign-in; turn that off in the app or in Startup Applications.\n"
        " Settings and recordings remain in the user's data directory on removal.\n",
        encoding="utf-8",
    )
    shutil.copy2(ASSETS / "linux" / "prerm", control / "prerm")
    (control / "prerm").chmod(0o755)
    (control / "conffiles").write_text(
        "/etc/xdg/autostart/ai-detector.desktop\n", encoding="utf-8"
    )
    return root


def linux(app: Path, version: str, output: Path) -> Path:
    root = linux_tree(app, version, output)
    for entry in (
        "usr/share/applications/ai-detector.desktop",
        "etc/xdg/autostart/ai-detector.desktop",
    ):
        subprocess.run(["desktop-file-validate", str(root / entry)], check=True)
    artifact = output / f"AI-Detector-{version}-linux-amd64.deb"
    subprocess.run(
        [
            "dpkg-deb",
            "--root-owner-group",
            "-Zzstd",
            "-z9",
            "--build",
            str(root),
            str(artifact),
        ],
        check=True,
    )
    return artifact


def build_installer(app: Path, platform: str, version: str, output: Path) -> Path:
    numeric_version(version)
    output.mkdir(parents=True, exist_ok=True)
    builder = {"macos-arm64": macos, "windows-x64": windows, "linux-x64": linux}[
        platform
    ]
    return builder(app, version, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path, help="The desktop app build.py app made")
    parser.add_argument(
        "--platform", choices=["windows-x64", "macos-arm64", "linux-x64"], required=True
    )
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, default=Path("application-dist"))
    args = parser.parse_args()
    print(build_installer(args.app, args.platform, args.version, args.output))
