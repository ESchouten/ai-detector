"""Build staging and preflight operate on disposable files, never a real checkout."""

import argparse
import json
import os
import re
import shutil
import stat
import tempfile
import tomllib
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import build
from fixtures.keys import PUBLIC_KEY


class BuildTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ai-build-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(patch.object(build, "ROOT", self.root))
        self.enterContext(patch.object(build, "APP", self.root / "app"))
        self.resources = self.root / "app/composeApp/build/app-resources/common"
        self.enterContext(patch.object(build, "RESOURCES", self.resources))

    def gradle(self, *_arguments, **_options):
        """As createDistributable: the resources copied into the app, as plain files."""
        app = self.root / "app/composeApp/build/compose/binaries/main/app/AI Detector"
        copy = app / "lib/app/resources"
        shutil.copytree(self.resources, copy)
        for file in copy.rglob("*"):
            if file.is_file():
                file.chmod(0o644)

    def app_arguments(self, *extra: str):
        detector = self.root / "frozen/aidetector"
        detector.mkdir(parents=True, exist_ok=True)
        (detector / "aidetector").write_bytes(b"detector")
        (detector / "aidetector").chmod(0o755)
        args = build.parse_arguments(
            ["app", "--detector", str(detector), "--version", "1.2.3", *extra]
        )
        args.platform = "linux-x64"
        return args

    def test_the_app_carries_the_detector_and_which_release_it_is(self):
        args = self.app_arguments(
            "--build-version",
            "42.0.0",
            "--channel",
            "preview",
            "--update-feed",
            "https://example.test/app-update-channels",
            "--public-key",
            PUBLIC_KEY,
        )
        # What an earlier build left must not stay.
        (self.resources / "detector").mkdir(parents=True)
        (self.resources / "detector/old").write_text("old")
        with patch.object(build, "run", side_effect=self.gradle) as run:
            app = build.build_app(args)
        self.assertEqual(
            (self.resources / "detector/aidetector").read_bytes(), b"detector"
        )
        self.assertFalse((self.resources / "detector/old").exists())
        self.assertEqual(
            json.loads((self.resources / "release.json").read_text()),
            {
                "feed": "https://example.test/app-update-channels",
                "key": PUBLIC_KEY,
                "channel": "preview",
                "build": "42.0.0",
            },
        )
        command = run.call_args
        self.assertIn(":composeApp:createDistributable", command.args)
        self.assertEqual(command.kwargs["env"]["AIDETECTOR_VERSION"], "1.2.3")
        self.assertEqual(command.kwargs["env"]["AIDETECTOR_BUILD_VERSION"], "42.0.0")
        self.assertEqual(
            app,
            self.root / "app/composeApp/build/compose/binaries/main/app/AI Detector",
        )

    def test_a_build_of_ones_own_has_no_updates(self):
        (self.resources).mkdir(parents=True)
        (self.resources / "release.json").write_text("{}")
        with patch.object(build, "run", side_effect=self.gradle):
            build.build_app(self.app_arguments())
        self.assertFalse((self.resources / "release.json").exists())

    def test_release_updates_need_https_and_the_public_key(self):
        for extra, message in (
            (
                ["--update-feed", "http://example.test", "--public-key", PUBLIC_KEY],
                "HTTPS",
            ),
            (
                ["--update-feed", "https://example.test", "--public-key", ""],
                "public Ed25519 key",
            ),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                build.release_metadata(
                    self.app_arguments("--build-version", "42.0.0", *extra)
                )

    def test_platform_selection_checks_the_machine_architecture(self):
        for system, machine, expected in (
            ("Darwin", "arm64", "macos-arm64"),
            ("Windows", "AMD64", "windows-x64"),
            ("Linux", "x86_64", "linux-x64"),
        ):
            with (
                self.subTest(system=system),
                patch.object(build.host, "system", return_value=system),
                patch.object(build.host, "machine", return_value=machine),
            ):
                self.assertEqual(build.native_platform(), expected)
        for system, machine in (
            ("Darwin", "x86_64"),
            ("Linux", "aarch64"),
            ("Windows", "ARM64"),
        ):
            with (
                self.subTest(system=system),
                patch.object(build.host, "system", return_value=system),
                patch.object(build.host, "machine", return_value=machine),
            ):
                with self.assertRaisesRegex(ValueError, "Unsupported build machine"):
                    build.native_platform()

    def test_preflight_names_missing_tools(self):
        args = argparse.Namespace(stage="app", version="1.2.3", detector=None)
        with (
            patch.object(build, "native_platform", return_value="linux-x64"),
            patch.object(
                build.shutil,
                "which",
                side_effect=lambda tool: None if tool == "java" else tool,
            ),
        ):
            with self.assertRaisesRegex(
                ValueError, "Install these build tools first: java"
            ):
                build.preflight(args)

    def test_a_download_rejects_occupied_output_and_a_missing_detector(self):
        output = self.root / "output"
        output.mkdir()
        existing = output / "previous.zip"
        existing.write_bytes(b"previous build")
        with self.assertRaisesRegex(ValueError, "fresh output directory"):
            build.validate_output(output)
        self.assertEqual(existing.read_bytes(), b"previous build")
        args = build.parse_arguments(
            [
                "all",
                "--output",
                str(self.root / "fresh"),
                "--detector",
                str(self.root / "missing"),
            ]
        )
        with (
            patch.object(build, "native_platform", return_value="linux-x64"),
            patch.object(build.shutil, "which", side_effect=lambda tool: tool),
            self.assertRaisesRegex(ValueError, "frozen detector is missing"),
        ):
            build.preflight(args)
        self.assertFalse((self.root / "fresh").exists())

    def test_relative_build_paths_keep_the_callers_directory(self):
        detector = self.root / "frozen detector"
        detector.mkdir()
        (detector / "aidetector").touch()
        with (
            chdir(self.root),
            patch.object(build, "native_platform", return_value="linux-x64"),
            patch.object(build.shutil, "which", side_effect=lambda tool: tool),
        ):
            args = build.parse_arguments(
                ["all", "--output", "local preview", "--detector", "frozen detector"]
            )
            build.preflight(args)
            self.assertEqual(args.output, self.root.resolve() / "local preview")
            self.assertEqual(args.detector, detector.resolve())
        self.assertFalse(args.output.exists(), "Preflight must not create the output")

    def test_a_reused_detector_takes_the_reference_of_the_new_build(self):
        folder = self.root / "aidetector"
        frozen = folder / "_internal/aidetector/version.py"
        nvidia = folder / "nvidia-runtime/app/aidetector/version.py"
        for path, kind in ((frozen, "'windowsml'"), (nvidia, "'cuda'")):
            path.parent.mkdir(parents=True)
            path.write_text(f"TYPE = {kind}\nREF_NAME = 'test-1'\n")
        if os.name != "nt":
            # A Mac bundle reaches the same file through a symbolic link.
            (folder / "link").mkdir()
            (folder / "link/aidetector").symlink_to(
                frozen.parent, target_is_directory=True
            )

        build.stamp_detector(folder, "test-2")

        # Each copy keeps its own backend; only the reference changes.
        self.assertEqual(
            frozen.read_text(), "TYPE = 'windowsml'\nREF_NAME = 'test-2'\n"
        )
        self.assertEqual(nvidia.read_text(), "TYPE = 'cuda'\nREF_NAME = 'test-2'\n")

    def test_detector_dependency_selection_matches_the_platform(self):
        version = self.root / "detector/src/aidetector/version.py"
        version.parent.mkdir(parents=True)
        version.write_text("original version\n")
        (self.root / "detector/.python-version").write_text("3.12.14\n")
        args = build.parse_arguments(["detector"])
        args.platform = "linux-x64"
        with patch.object(build, "run") as run:
            result = build.build_detector(args)
        install, freeze = (call.args for call in run.call_args_list)
        self.assertEqual(install[install.index("--python") + 1], "3.12.14")
        self.assertEqual(install[install.index("--extra") + 1], "default")
        self.assertEqual(
            freeze[freeze.index("--specpath") + 1], self.root / "detector/build"
        )
        # With the presets that come with it.
        self.assertEqual(
            freeze[freeze.index("--add-data") + 1],
            f"{self.root / 'config'}{os.pathsep}config",
        )
        self.assertEqual(result, self.root / "detector/dist/aidetector")
        self.assertEqual(version.read_text(), "original version\n")


class BuildConfigurationTest(unittest.TestCase):
    """Contracts shared by separately executed build tools."""

    def test_the_container_uses_the_pinned_uv(self):
        dockerfile = (build.ROOT / "Dockerfile").read_text()
        project = tomllib.loads((build.ROOT / "detector/pyproject.toml").read_text())
        uv = re.search(r"ghcr\.io/astral-sh/uv:([\d.]+)", dockerfile)
        self.assertIsNotNone(uv)
        self.assertEqual(f"=={uv[1]}", project["tool"]["uv"]["required-version"])
