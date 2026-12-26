import json
import os
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from installers import build_installer, linux, linux_tree, macos, windows
from package import macos_bundle


class InstallerTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.payload = self.root / "application"
        self.payload.mkdir()
        (self.payload / "AI Detector").write_bytes(b"application")
        (self.payload / "AI Detector").chmod(0o755)

    def test_linux_payload_has_normal_menu_login_and_uninstall_integration(self):
        root = linux_tree(self.payload, "1.2.3")
        self.assertEqual(
            (root / "opt/ai-detector/AI Detector").read_bytes(), b"application"
        )
        menu = root / "usr/share/applications/ai-detector.desktop"
        login = root / "etc/xdg/autostart/ai-detector.desktop"
        self.assertEqual(menu.read_bytes(), login.read_bytes())
        self.assertIn('Exec="/opt/ai-detector/AI Detector"', menu.read_text())
        self.assertIn("Terminal=false", menu.read_text())
        self.assertIn(
            "/etc/xdg/autostart/ai-detector.desktop",
            (root / "DEBIAN/conffiles").read_text(),
        )
        self.assertIn(
            "BEGIN PGP PUBLIC KEY BLOCK",
            (root / "etc/apt/sources.list.d/ai-detector.sources").read_text(),
        )
        self.assertIn("Architecture: amd64", (root / "DEBIAN/control").read_text())
        self.assertIn("Version: 1.2.3", (root / "DEBIAN/control").read_text())
        self.assertIn("zenity", (root / "DEBIAN/control").read_text())
        self.assertIn("libcap2-bin", (root / "DEBIAN/control").read_text())
        postinst = root / "DEBIAN/postinst"
        self.assertIn("cap_net_bind_service=+ep", postinst.read_text())
        self.assertIn("'/opt/ai-detector/AI Detector'", postinst.read_text())
        if os.name != "nt":
            self.assertTrue(postinst.stat().st_mode & stat.S_IXUSR)
            commands = self.root / "commands"
            commands.mkdir()
            calls = self.root / "capability.json"
            setter = commands / "setcap"
            setter.write_text(
                f"#!{sys.executable}\nimport json, sys\n"
                f"from pathlib import Path\nPath({str(calls)!r}).write_text(json.dumps(sys.argv[1:]))\n"
            )
            setter.chmod(0o755)
            subprocess.run(
                [str(postinst), "configure"],
                env={
                    **os.environ,
                    "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                },
                check=True,
            )
            self.assertEqual(
                json.loads(calls.read_text()),
                ["cap_net_bind_service=+ep", "/opt/ai-detector/AI Detector"],
            )
        prerm = root / "DEBIAN/prerm"
        self.assertEqual(
            prerm.read_bytes(), (Path(__file__).parent / "linux/prerm").read_bytes()
        )
        if os.name != "nt":
            self.assertTrue(prerm.stat().st_mode & stat.S_IXUSR)
        if shutil.which("desktop-file-validate"):
            subprocess.run(["desktop-file-validate", str(menu)], check=True)

    @unittest.skipUnless(
        shutil.which("dpkg-deb") and shutil.which("desktop-file-validate"),
        "Requires Debian packaging tools",
    )
    def test_linux_installer_preserves_contents_and_executable_permissions(self):
        (self.payload / "current").symlink_to("AI Detector")
        artifact = linux(self.payload, "1.2.3")
        listing = subprocess.check_output(
            ["dpkg-deb", "--contents", str(artifact)], text=True
        )
        self.assertIn("./opt/ai-detector/AI Detector", listing)
        self.assertIn("root/root", listing)
        extracted = self.root / "extracted"
        subprocess.run(
            ["dpkg-deb", "--raw-extract", str(artifact), str(extracted)], check=True
        )
        installed = extracted / "opt/ai-detector"
        self.assertEqual((installed / "AI Detector").read_bytes(), b"application")
        self.assertEqual(os.readlink(installed / "current"), "AI Detector")
        self.assertTrue((installed / "AI Detector").stat().st_mode & stat.S_IXUSR)
        self.assertTrue((extracted / "DEBIAN/prerm").stat().st_mode & stat.S_IXUSR)

    @unittest.skipIf(os.name == "nt", "Linux package lifecycle uses a POSIX shell")
    def test_linux_update_continues_monitoring_for_whoever_had_it_on(self):
        commands = self.root / "commands"
        commands.mkdir()
        started = self.root / "started"
        homes = self.root / "homes"
        for uid, notes in (
            ("1000", {"monitoring": True}),
            ("1001", {"port": 8080}),
            ("1002", None),
        ):
            data = homes / uid / ".local/share/ai-detector"
            data.mkdir(parents=True)
            if notes:
                (data / "app.json").write_text(json.dumps(notes, indent=2))
        for command, script in {
            "setcap": "exit 0",
            "loginctl": "printf ' 1000 anna\\n 1001 bert\\n 1002 carl\\n'",
            "getent": f'echo "name:x:$2:$2::{homes}/$2:/bin/sh"',
            "systemd-run": f"printf '%s\\n' \"$@\" >> '{started}'",
        }.items():
            (commands / command).write_text(f"#!/bin/sh\n{script}\n")
            (commands / command).chmod(0o755)
        environment = {
            **os.environ,
            "PATH": str(commands) + os.pathsep + os.environ["PATH"],
        }
        postinst = str(Path(__file__).parent / "linux/postinst")
        # A first installation waits until someone opens it.
        subprocess.run(["sh", postinst, "configure", ""], env=environment, check=True)
        self.assertFalse(started.exists())
        subprocess.run(
            ["sh", postinst, "configure", "1.0.12"], env=environment, check=True
        )
        arguments = started.read_text().splitlines()
        self.assertEqual(
            [line for line in arguments if line.startswith("--machine")],
            ["--machine=1000@"],
        )
        self.assertEqual(
            arguments[-2:], ["/opt/ai-detector/AI Detector", "--background"]
        )
        # An update never fails for want of a session to start it in.
        (commands / "systemd-run").write_text("#!/bin/sh\nexit 1\n")
        subprocess.run(
            ["sh", postinst, "configure", "1.0.12"], env=environment, check=True
        )

    @unittest.skipIf(os.name == "nt", "Linux package lifecycle uses a POSIX shell")
    def test_linux_removal_signals_the_installed_process_and_waits_for_exit(self):
        commands = self.root / "commands"
        commands.mkdir()
        state = self.root / "running"
        log = self.root / "calls.jsonl"
        fuser = commands / "fuser"
        fuser.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "state = Path(os.environ['TEST_FUSER_STATE'])\n"
            "with open(os.environ['TEST_FUSER_LOG'], 'a') as log: log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if '-k' in sys.argv and '-TERM' in sys.argv: state.unlink(missing_ok=True); sys.exit(0)\n"
            "sys.exit(0 if state.exists() else 1)\n"
        )
        fuser.chmod(0o755)
        for action in ("remove", "upgrade"):
            with self.subTest(action=action):
                state.touch()
                subprocess.run(
                    ["sh", str(Path(__file__).parent / "linux/prerm"), action],
                    env={
                        **os.environ,
                        "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                        "TEST_FUSER_STATE": str(state),
                        "TEST_FUSER_LOG": str(log),
                    },
                    check=True,
                    timeout=5,
                )
                self.assertFalse(state.exists())
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(
            calls.count(["-k", "-TERM", "/opt/ai-detector/AI Detector"]), 2
        )

    @unittest.skipIf(os.name == "nt", "macOS bundles require symlinks")
    def test_macos_layout_targets_a_real_application_executable(self):
        launcher = self.root / "launcher"
        launcher.write_bytes(b"native menu bar executable")
        binary = macos_bundle(self.payload, launcher, "2.3.4")
        info = plistlib.loads((binary.parent / "Info.plist").read_bytes())
        self.assertEqual(info["CFBundleIdentifier"], "io.github.eschouten.ai-detector")
        self.assertEqual(info["CFBundleVersion"], "2.3.4")
        self.assertEqual(
            (binary / info["CFBundleExecutable"]).read_bytes(), launcher.read_bytes()
        )
        self.assertEqual(info["CFBundlePackageType"], "APPL")
        icon = binary.parent / "Resources" / info["CFBundleIconFile"]
        self.assertEqual(icon.read_bytes()[:4], b"icns")

    @unittest.skipUnless(sys.platform == "darwin", "Disk images require macOS")
    def test_macos_image_opens_as_a_visual_drag_and_drop_installer(self):
        from ds_store import DSStore

        binary = macos_bundle(self.payload, self.payload / "AI Detector", "1.2.3")
        (binary / "current").symlink_to("AI Detector")
        image = macos(self.payload, "1.2.3")
        subprocess.run(
            ["hdiutil", "verify", str(image)], check=True, capture_output=True
        )
        mounted = self.root / "mounted"
        subprocess.run(
            [
                "hdiutil",
                "attach",
                "-readonly",
                "-nobrowse",
                "-mountpoint",
                str(mounted),
                str(image),
            ],
            check=True,
            capture_output=True,
        )
        try:
            visible = {p.name for p in mounted.iterdir() if not p.name.startswith(".")}
            self.assertEqual(visible, {"AI Detector.app", "Applications"})
            self.assertEqual(os.readlink(mounted / "Applications"), "/Applications")
            self.assertEqual(
                os.readlink(mounted / "AI Detector.app/Contents/MacOS/current"),
                "AI Detector",
            )
            self.assertTrue((mounted / ".background.tiff").is_file())
            with DSStore.open(str(mounted / ".DS_Store"), "r") as settings:
                app_x, app_y = settings["AI Detector.app"]["Iloc"]
                folder_x, folder_y = settings["Applications"]["Iloc"]
                self.assertLess(app_x, folder_x)
                self.assertEqual(app_y, folder_y)
                self.assertEqual(settings["."]["icvp"]["backgroundType"], 2)
                self.assertFalse(settings["."]["bwsp"]["ShowToolbar"])
                self.assertFalse(settings["."]["bwsp"]["ShowSidebar"])
        finally:
            subprocess.run(
                ["hdiutil", "detach", str(mounted)], check=True, capture_output=True
            )

    def test_invalid_versions_fail_before_packaging(self):
        for value in ("main", "1.2", "1.2.3\nInjected=command", "../1.2.3", "01.2.3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                build_installer(self.payload, "linux-x64", value)
        self.assertFalse((self.root / "debian").exists())


@unittest.skipUnless(
    os.name == "nt" and os.environ.get("WINDOWS_LAUNCHER"),
    "Requires the Windows launcher and pinned vpk tool",
)
class VelopackTest(unittest.TestCase):
    """Build real Velopack full updates; never install them on the runner."""

    def test_full_update_preserves_the_runtime_and_replaces_changed_files(self):
        with tempfile.TemporaryDirectory(prefix="ai-detector-velopack-") as temporary:
            root = Path(temporary)
            payload = root / "payload"
            shutil.copytree(os.environ["WINDOWS_LAUNCHER"], payload)
            (payload / "application.json").write_text("{}")
            (payload / "runtime.bin").write_bytes(os.urandom(2 * 1024 * 1024))
            (payload / "web.txt").write_text("old dashboard")
            windows(payload, "1.0.0")
            (payload / "web.txt").write_text("new dashboard")
            windows(payload, "1.0.1")
            updates = root / "windows-updates"
            target = next(updates.glob("*1.0.1*-full.nupkg"))
            self.assertEqual(list(updates.glob("*-delta.nupkg")), [])
            with zipfile.ZipFile(target) as package:
                for name in ("runtime.bin", "web.txt"):
                    entry = next(
                        entry
                        for entry in package.namelist()
                        if entry.endswith(f"/{name}")
                    )
                    self.assertEqual(package.read(entry), (payload / name).read_bytes())
