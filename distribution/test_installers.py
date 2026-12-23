import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from installers import build_installer, linux, linux_tree, velopack


class InstallerTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # The desktop app as build.py app leaves it on Ubuntu.
        self.app = self.root / "AI Detector"
        (self.app / "bin").mkdir(parents=True)
        (self.app / "bin/AI Detector").write_bytes(b"application")
        (self.app / "bin/AI Detector").chmod(0o755)
        self.output = self.root / "output"

    def test_linux_payload_has_normal_menu_login_and_uninstall_integration(self):
        root = linux_tree(self.app, "1.2.3", self.output)
        self.assertEqual(
            (root / "opt/ai-detector/bin/AI Detector").read_bytes(), b"application"
        )
        menu = (root / "usr/share/applications/ai-detector.desktop").read_text()
        login = (root / "etc/xdg/autostart/ai-detector.desktop").read_text()
        self.assertIn('Exec="/opt/ai-detector/bin/AI Detector"\n', menu)
        self.assertIn('Exec="/opt/ai-detector/bin/AI Detector" --quit', menu)
        # At sign-in it opens in the tray (SignIn.BACKGROUND).
        self.assertIn('Exec="/opt/ai-detector/bin/AI Detector" --background', login)
        self.assertIn("Terminal=false", menu)
        self.assertIn(
            "/etc/xdg/autostart/ai-detector.desktop",
            (root / "DEBIAN/conffiles").read_text(),
        )
        self.assertIn(
            "BEGIN PGP PUBLIC KEY BLOCK",
            (root / "etc/apt/sources.list.d/ai-detector.sources").read_text(),
        )
        control = (root / "DEBIAN/control").read_text()
        self.assertIn("Architecture: amd64", control)
        self.assertIn("Version: 1.2.3", control)
        self.assertIn("psmisc", control)
        prerm = root / "DEBIAN/prerm"
        self.assertEqual(
            prerm.read_bytes(), (Path(__file__).parent / "linux/prerm").read_bytes()
        )
        self.assertFalse((root / "DEBIAN/postinst").exists())
        if os.name != "nt":
            self.assertTrue(prerm.stat().st_mode & stat.S_IXUSR)
        if shutil.which("desktop-file-validate"):
            for entry in (
                "usr/share/applications/ai-detector.desktop",
                "etc/xdg/autostart/ai-detector.desktop",
            ):
                subprocess.run(["desktop-file-validate", str(root / entry)], check=True)

    @unittest.skipUnless(
        shutil.which("dpkg-deb") and shutil.which("desktop-file-validate"),
        "Requires Debian packaging tools",
    )
    def test_linux_installer_preserves_contents_and_executable_permissions(self):
        (self.app / "current").symlink_to("bin/AI Detector")
        artifact = linux(self.app, "1.2.3", self.output)
        listing = subprocess.check_output(
            ["dpkg-deb", "--contents", str(artifact)], text=True
        )
        self.assertIn("./opt/ai-detector/bin/AI Detector", listing)
        self.assertIn("root/root", listing)
        extracted = self.root / "extracted"
        subprocess.run(
            ["dpkg-deb", "--raw-extract", str(artifact), str(extracted)], check=True
        )
        installed = extracted / "opt/ai-detector"
        self.assertEqual((installed / "bin/AI Detector").read_bytes(), b"application")
        self.assertEqual(os.readlink(installed / "current"), "bin/AI Detector")
        self.assertTrue((installed / "bin/AI Detector").stat().st_mode & stat.S_IXUSR)
        self.assertTrue((extracted / "DEBIAN/prerm").stat().st_mode & stat.S_IXUSR)

    @unittest.skipIf(os.name == "nt", "Linux package lifecycle uses a POSIX shell")
    def test_linux_removal_quits_the_app_and_waits_for_the_detector(self):
        commands = self.root / "commands"
        commands.mkdir()
        app = self.root / "app-running"
        detector = self.root / "detector-running"
        log = self.root / "calls.jsonl"
        fuser = commands / "fuser"
        # The app quits when told; its server, the detector, a moment later.
        fuser.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "app, detector = Path(os.environ['TEST_APP']), Path(os.environ['TEST_DETECTOR'])\n"
            "with open(os.environ['TEST_FUSER_LOG'], 'a') as log: log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if '-k' in sys.argv: app.unlink(missing_ok=True); sys.exit(0)\n"
            "if sys.argv[-1].endswith('detector/aidetector'):\n"
            "    if detector.exists() and not app.exists(): detector.unlink(); sys.exit(0)\n"
            "    sys.exit(0 if detector.exists() else 1)\n"
            "sys.exit(0 if app.exists() else 1)\n"
        )
        fuser.chmod(0o755)
        for action in ("remove", "upgrade"):
            with self.subTest(action=action):
                app.touch()
                detector.touch()
                subprocess.run(
                    ["sh", str(Path(__file__).parent / "linux/prerm"), action],
                    env={
                        **os.environ,
                        "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                        "TEST_APP": str(app),
                        "TEST_DETECTOR": str(detector),
                        "TEST_FUSER_LOG": str(log),
                    },
                    check=True,
                    timeout=10,
                )
                self.assertFalse(app.exists())
                self.assertFalse(detector.exists())
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(
            calls.count(["-k", "-TERM", "/opt/ai-detector/bin/AI Detector"]), 2
        )

    def test_invalid_versions_fail_before_packaging(self):
        for value in ("main", "1.2", "1.2.3\nInjected=command", "../1.2.3", "01.2.3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                build_installer(self.app, "linux-x64", value, self.output)
        self.assertFalse((self.output / "debian").exists())


@unittest.skipUnless(
    shutil.which("dotnet") and sys.platform == "win32",
    "Requires the pinned vpk tool on Windows",
)
class VelopackTest(unittest.TestCase):
    """Build real Velopack full packages; never install them on the runner."""

    def test_full_packages_carry_every_file_and_no_deltas(self):
        with tempfile.TemporaryDirectory(prefix="ai-detector-velopack-") as temporary:
            root = Path(temporary)
            app = root / "AI Detector"
            app.mkdir()
            # Any program stands in for the app's launcher.
            shutil.copy2(sys.executable, app / "AI Detector.exe")
            (app / "runtime.bin").write_bytes(os.urandom(2 * 1024 * 1024))
            (app / "app.txt").write_text("old app")
            velopack(app, "1.0.0", root, "--mainExe", "AI Detector.exe")
            (app / "app.txt").write_text("new app")
            folder = velopack(app, "1.0.1", root, "--mainExe", "AI Detector.exe")
            target = next(folder.glob("*1.0.1*-full.nupkg"))
            self.assertEqual(list(folder.glob("*-delta.nupkg")), [])
            with zipfile.ZipFile(target) as package:
                for name in ("runtime.bin", "app.txt"):
                    entry = next(
                        entry
                        for entry in package.namelist()
                        if entry.endswith(f"/{name}")
                    )
                    self.assertEqual(package.read(entry), (app / name).read_bytes())
