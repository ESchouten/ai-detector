"""What a build does with what PyInstaller and Gradle make. CI makes real ones, and tries them."""

import json
import os
import plistlib
import re
import shutil
import tempfile
import tomllib
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import build
from build import TARGETS

LINUX = TARGETS["Linux", "x86_64"]
MAC = TARGETS["Darwin", "arm64"]
REPOSITORY = build.ROOT


class BuildTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ai-detector-build-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(patch.object(build, "ROOT", self.root))

    def sources(self) -> Path:
        """The detector, as far as freezing it reads it."""
        version = self.root / "detector" / build.VERSION
        version.parent.mkdir(parents=True)
        version.write_text("TYPE = 'default'\nREF_NAME = 'main'\nPREVIEW = False\n")
        (self.root / "detector/.python-version").write_text("3.12.14\n")
        return version

    def frozen(self, name: str) -> Path:
        detector = self.root / "frozen" / name
        (detector / "library").mkdir(parents=True)
        program = detector / "library/program"
        program.write_bytes(b"program")
        program.chmod(0o755)
        if os.name != "nt":
            (detector / "aidetector").symlink_to("library/program")
        return detector

    def app(self, target: build.Target, **release: str | None) -> Path:
        """The app with a detector in it, after a Gradle that made an app without one."""

        def gradle(*_command, cwd, env):
            self.assertEqual(env["AIDETECTOR_VERSION"], "1.2.3")
            app = cwd / "composeApp/build/compose/binaries/main/app" / target.app
            (app / target.resources).mkdir(parents=True)
            if target is MAC:
                about = {"CFBundleName": "AI Detector", "CFBundleVersion": "1.0.0"}
                (app / "Contents/Info.plist").write_bytes(plistlib.dumps(about))

        args = Namespace(version="1.2.3", channel="preview", update_feed=None)
        vars(args).update(release)
        with patch.object(build, "run", gradle):
            return build.build_app(target, self.frozen(target.detector), args)

    def test_the_app_gets_the_detector_just_as_it_was_frozen(self):
        for target in (LINUX, MAC):
            with self.subTest(target=target.name):
                resources = self.app(target) / target.resources
                detector = resources / target.detector
                self.assertEqual(
                    (detector / "library/program").read_bytes(), b"program"
                )
                if os.name != "nt":
                    self.assertTrue(os.access(detector / "library/program", os.X_OK))
                    self.assertEqual(
                        os.readlink(detector / "aidetector"), "library/program"
                    )
                # A build of one's own has no updates.
                self.assertFalse((resources / "release.json").exists())
                shutil.rmtree(self.root / "frozen")

    def test_an_app_of_a_release_knows_where_its_updates_are(self):
        app = self.app(
            MAC,
            update_feed="https://example.test/lists",
            build_version="42.0.0",
            public_key="the key",
        )
        self.assertEqual(
            json.loads((app / MAC.resources / "release.json").read_text()),
            {
                "feed": "https://example.test/lists",
                "key": "the key",
                "channel": "preview",
                "build": "42.0.0",
            },
        )
        # And versions 1.0 and 2.0 on the Mac see in it what an update has to have.
        self.assertEqual(
            plistlib.loads((app / "Contents/Info.plist").read_bytes()),
            {
                "CFBundleName": "AI Detector",
                "CFBundleShortVersionString": "1.2.3",
                "CFBundleVersion": "42.0.0",
                "SUPublicEDKey": "the key",
            },
        )

    def test_a_frozen_detector_knows_its_build_and_the_sources_stay_as_they_were(self):
        version = self.sources()
        before = version.read_bytes()
        frozen = []

        def pyinstaller(*command, cwd):
            if "pyinstaller" in command:
                frozen.append(version.read_text())
                raise KeyboardInterrupt

        with (
            patch.object(build, "run", pyinstaller),
            self.assertRaises(KeyboardInterrupt),
        ):
            build.freeze(LINUX, "v1.2.3", "stable")
        self.assertEqual(
            frozen, ["TYPE = 'default'\nREF_NAME = 'v1.2.3'\nPREVIEW = False\n"]
        )
        self.assertEqual(version.read_bytes(), before)

    def test_the_programs_that_test_pytorch_stay_out(self):
        self.sources()
        torch = self.root / "detector/dist/aidetector/_internal/torch"
        for program in ("bin/torch_shm_manager", "bin/test_api", "test/basic"):
            (torch / program).parent.mkdir(parents=True, exist_ok=True)
            (torch / program).touch()
        with patch.object(build, "run"):
            build.freeze(LINUX, "v1.2.3", "stable")
        self.assertEqual(
            [path.name for path in torch.rglob("*") if path.is_file()],
            ["torch_shm_manager"],
        )

    def test_a_detector_that_was_frozen_before_becomes_one_of_a_new_build(self):
        detector = self.root / "aidetector"
        own = detector / "_internal/aidetector/version.py"
        nvidia = detector / "nvidia-runtime/app/aidetector/version.py"
        for version, kind in ((own, "windowsml"), (nvidia, "cuda")):
            version.parent.mkdir(parents=True)
            version.write_text(f"TYPE = {kind!r}\nREF_NAME = 'v1.2.3'\n")
        build.stamp(detector, "test-2", "preview")
        # Each keeps what it runs models with.
        for version, kind in ((own, "windowsml"), (nvidia, "cuda")):
            self.assertEqual(
                version.read_text(),
                f"TYPE = {kind!r}\nREF_NAME = 'test-2'\nPREVIEW = True\n",
            )

    def test_a_build_that_cannot_succeed_ends_before_the_work(self):
        output = self.root / "output"
        args = Namespace(output=output)
        with (
            patch.object(
                shutil, "which", lambda tool: None if tool == "java" else tool
            ),
            self.assertRaisesRegex(SystemExit, "Install java first"),
        ):
            build.build(LINUX, args)
        output.mkdir()
        (output / "earlier.deb").write_bytes(b"earlier")
        with self.assertRaisesRegex(SystemExit, "is not empty"):
            build.build(LINUX, args)
        self.assertEqual((output / "earlier.deb").read_bytes(), b"earlier")


class ContainerTest(unittest.TestCase):
    def test_the_container_uses_the_same_uv(self):
        uv = re.search(
            r"ghcr\.io/astral-sh/uv:([\d.]+)", (REPOSITORY / "Dockerfile").read_text()
        )
        project = tomllib.loads((REPOSITORY / "detector/pyproject.toml").read_text())
        self.assertEqual(f"=={uv[1]}", project["tool"]["uv"]["required-version"])
