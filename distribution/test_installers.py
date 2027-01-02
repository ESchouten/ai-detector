"""The downloads, packed for real around a stand-in for the app. Nothing is installed."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from installers import linux, windows

LINUX = Path(__file__).parent / "linux"


class InstallerTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ai-detector-installer-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.app = self.root / "AI Detector"
        self.app.mkdir()
        self.output = self.root / "output"
        self.output.mkdir()


@unittest.skipUnless(
    shutil.which("dpkg-deb") and shutil.which("desktop-file-validate"),
    "Needs dpkg-deb and desktop-file-validate",
)
class LinuxTest(InstallerTest):
    def setUp(self):
        super().setUp()
        (self.app / "bin").mkdir()
        (self.app / "bin/AI Detector").write_bytes(b"program")
        (self.app / "bin/AI Detector").chmod(0o755)
        (self.app / "again").symlink_to("bin/AI Detector")
        (self.app / "lib/app").mkdir(parents=True)
        settings = self.app / "lib/app/AI Detector.cfg"
        settings.write_text("[Application]\napp.classpath=$APPDIR/app.jar\n")

    def test_the_package_has_the_app_and_its_place_in_the_system(self):
        download = linux(self.app, "1.2.3", self.output)

        self.assertEqual(download.name, "AI-Detector-1.2.3-linux-amd64.deb")
        about = ("dpkg-deb", "--showformat", "${Version} ${Architecture}", "--show")
        self.assertEqual(subprocess.check_output([*about, download]), b"1.2.3 amd64")
        listed = ("dpkg-deb", "--contents", download)
        for line in subprocess.check_output(listed, text=True).splitlines():
            self.assertIn(" root/root ", line)

        got = self.root / "package"
        subprocess.run(["dpkg-deb", "--raw-extract", download, got], check=True)
        installed = got / "opt/ai-detector"
        program = installed / "bin/AI Detector"
        self.assertEqual(program.read_bytes(), b"program")
        self.assertEqual(os.readlink(installed / "again"), "bin/AI Detector")
        self.assertEqual(
            (installed / "lib/app/AI Detector.cfg").read_text(),
            "[Application]\napp.runtime=$APPDIR/../runtime\n"
            "app.classpath=$APPDIR/app.jar\n",
        )
        for script in (program, got / "DEBIAN/prerm", got / "DEBIAN/postinst"):
            self.assertTrue(os.access(script, os.X_OK), script)
        for entry in ("usr/share/applications", "etc/xdg/autostart"):
            entry = got / entry / "ai-detector.desktop"
            subprocess.run(["desktop-file-validate", entry], check=True)
            self.assertIn('Exec="/opt/ai-detector/bin/AI Detector"', entry.read_text())
        # What people may have changed stays as they left it.
        for kept in (got / "DEBIAN/conffiles").read_text().split():
            self.assertTrue((got / kept.lstrip("/")).is_file(), kept)
        self.assertTrue((got / "etc/apt/sources.list.d/ai-detector.sources").is_file())

    def test_a_preview_is_not_replaced_by_the_release_before_it(self):
        listed = ("dpkg-deb", "--contents", linux(self.app, "0.0.12", self.output))
        self.assertNotIn("etc/apt", subprocess.check_output(listed, text=True))

    def test_it_is_removed_once_the_app_and_the_detector_have_ended(self):
        """`fuser` finds who uses a program. The app ends when it is told, and the detector two
        looks later."""
        left = self.root / "left"
        self.stand_in(
            "fuser",
            "import pathlib, sys\n"
            f"left = pathlib.Path({str(left)!r})\n"
            "looks = int(left.read_text())\n"
            "assert sys.argv[-1].startswith('/opt/ai-detector/')\n"
            "if '-k' in sys.argv:\n"
            "    assert '-TERM' in sys.argv and sys.argv[-1].endswith('/bin/AI Detector')\n"
            "    left.write_text('2')\n"
            "elif sys.argv[-1].endswith('/aidetector/aidetector') and looks < 3:\n"
            "    left.write_text(str(max(looks - 1, 0)))\n"
            "    sys.exit(looks == 0)\n"
            "else:\n"
            "    sys.exit(looks < 3)",
            sys.executable,
        )
        left.write_text("3")
        self.maintain("prerm", "remove")
        self.assertEqual(left.read_text(), "0")

    def test_an_upgrade_opens_it_again_for_whoever_had_it_watching(self):
        for user, watching in {"1000": True, "1001": False}.items():
            data = self.root / user / ".local/share/ai-detector"
            data.mkdir(parents=True)
            notes = json.dumps({"monitoring": watching}, indent=2)
            (data / "app.json").write_text(notes)
        opened = self.root / "opened"
        self.stand_in("loginctl", "printf ' 1000 anna\\n 1001 bert\\n 1002 carl\\n'")
        self.stand_in("getent", f'echo "name:x:$2:$2::{self.root}/$2:/bin/sh"')
        # Without a session to open it in, the upgrade succeeds all the same.
        self.stand_in("systemd-run", f"echo \"$@\" >> '{opened}'; exit 1")

        self.maintain("postinst", "configure", "")
        self.assertFalse(opened.exists())
        self.maintain("postinst", "configure", "2.0.0")
        (once,) = opened.read_text().splitlines()
        self.assertIn("--machine=anna@.host", once)
        self.assertTrue(once.endswith("/opt/ai-detector/bin/AI Detector --background"))

    def stand_in(self, command, script, runner="/bin/sh"):
        (self.root / command).write_text(f"#!{runner}\n{script}\n")
        (self.root / command).chmod(0o755)

    def maintain(self, script, *arguments):
        path = f"{self.root}{os.pathsep}{os.environ['PATH']}"
        subprocess.run(
            ["sh", LINUX / "DEBIAN" / script, *arguments],
            env={**os.environ, "PATH": path},
            check=True,
            timeout=20,
        )


@unittest.skipUnless(shutil.which("dotnet"), "Needs .NET, for Velopack's vpk")
class WindowsTest(InstallerTest):
    def test_the_setup_program_and_the_package_of_an_update_have_the_whole_app(self):
        # Velopack complains that this is no real program, and packs it all the same.
        (self.app / "AI Detector.exe").write_bytes(b"MZ" + bytes(100))
        (self.app / "app").mkdir()
        library = os.urandom(200_000)
        (self.app / "app/library.dll").write_bytes(library)

        download = windows(self.app, "1.2.3", self.output)

        self.assertEqual(download.name, "AI-Detector-1.2.3-windows-x64-setup.exe")
        (update,) = self.output.glob("*.nupkg")
        with zipfile.ZipFile(update) as package:
            (inside,) = [n for n in package.namelist() if n.endswith("/library.dll")]
            self.assertEqual(package.read(inside), library)
        self.assertIn(update.read_bytes(), download.read_bytes())
        # What updates.py makes the list of updates from.
        made = json.loads((self.output / "velopack/releases.win.json").read_text())
        (package,) = made["Assets"]
        self.assertEqual((package["Type"], package["Version"]), ("Full", "1.2.3"))
        self.assertEqual(package["FileName"], update.name)
        self.assertEqual(
            package["SHA256"].lower(), hashlib.sha256(update.read_bytes()).hexdigest()
        )
