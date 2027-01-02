"""What a release adds to the published lists of updates, by updates.py as CI runs it.

The lists are on a server of the test's own. On a Mac with Sparkle's tools (SPARKLE_SDK) those make
and check the list for versions 1.0 and 2.0; elsewhere two stand-ins do.
"""

import http.server
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

from fixtures.keys import PRIVATE_KEY, PUBLIC_KEY
from release_signatures import sign_feed, verify_feed

SPARKLE = "{http://www.andymatuschak.org/xml-namespaces/sparkle}"
RELEASES = "https://example.test/releases"
STAND_INS = Path(__file__).parent / "fixtures/sparkle"


class Published(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/down/"):
            self.send_error(503)
        else:
            super().do_GET()

    def log_message(self, *_):
        pass


class UpdatesTest(unittest.TestCase):
    platform: str
    names: tuple[str, ...]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ai-detector-updates-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.published = self.root / "published"
        self.published.mkdir()
        files = partial(Published, directory=str(self.published))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), files)
        serving = threading.Thread(target=server.serve_forever)
        serving.start()
        self.addCleanup(server.server_close)
        self.addCleanup(serving.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def make(self, output: Path, version: str, build: str) -> None:
        """What the installers leave for the lists."""
        name = f"AIDetector-{version}-full.nupkg"
        package = {"Version": version, "Type": "Full", "FileName": name, "SHA256": "00"}
        (output / "velopack").mkdir(parents=True)
        (output / "velopack" / self.names[0]).write_text(
            json.dumps({"Assets": [package]})
        )

    def release(
        self, version: str, build: str, channel: str, feed: str = ""
    ) -> str | None:
        """Publishes one, or says why not."""
        output = self.root / build / channel / version
        self.make(output, version, build)
        command = [sys.executable, Path(__file__).with_name("updates.py")]
        command += ["--platform", self.platform, "--output", output]
        command += ["--build-version", build, "--channel", channel]
        command += ["--release-url", f"{RELEASES}/{version}"]
        command += ["--feed-url", feed or self.url]
        command += ["--sparkle", os.environ.get("SPARKLE_SDK", STAND_INS)]
        env = {
            **os.environ,
            "SPARKLE_PRIVATE_KEY": PRIVATE_KEY,
            "SPARKLE_PUBLIC_KEY": PUBLIC_KEY,
            # Where Sparkle's tools keep what they unpacked.
            "CFFIXED_USER_HOME": str(self.root),
        }
        done = subprocess.run(command, env=env, capture_output=True, text=True)
        if done.returncode != 0:
            return done.stderr
        made = output / "feeds"
        self.assertEqual({file.name for file in made.iterdir()}, set(self.names))
        shutil.copytree(made, self.published, dirs_exist_ok=True)
        return None

    def offered(self) -> list[dict]:
        signed = (self.published / self.names[0]).read_bytes()
        return json.loads(verify_feed(signed, PUBLIC_KEY, self.platform))["Assets"]


class WindowsTest(UpdatesTest):
    platform = "windows-x64"
    names = ("releases.win.json",)

    def test_the_newest_release_and_the_newest_preview_are_offered(self):
        self.assertIsNone(self.release("1.0.0", "41.0.0", "stable"))
        self.assertEqual(
            self.offered(),
            [
                {
                    "Version": "1.0.0",
                    "Type": "Full",
                    "FileName": f"{RELEASES}/1.0.0/AIDetector-1.0.0-full.nupkg",
                    "SHA256": "00",
                    "BuildVersion": "41.0.0",
                    "ReleaseChannel": "stable",
                }
            ],
        )
        for version, build, channel, offered in (
            ("0.0.42", "42.0.0", "preview", ["0.0.42", "1.0.0"]),
            ("0.0.43", "43.0.0", "preview", ["0.0.43", "1.0.0"]),
            ("1.0.1", "100.0.0", "stable", ["1.0.1", "0.0.43"]),
        ):
            with self.subTest(version=version):
                self.assertIsNone(self.release(version, build, channel))
                self.assertEqual([one["Version"] for one in self.offered()], offered)

    def test_a_build_that_is_not_newer_than_all_that_is_offered_is_refused(self):
        self.release("1.0.0", "41.0.0", "stable")
        self.release("0.0.100", "100.0.0", "preview")
        for build in ("9.0.0", "42.0.0", "100.0.0"):
            with self.subTest(build=build):
                refused = self.release("1.0.1", build, "stable")
                self.assertIn(f"Build {build} has to be newer", refused)

    def test_a_list_that_is_not_ours_is_not_signed_again(self):
        ours = json.dumps({"Assets": []}).encode()
        for found in (
            sign_feed(ours, PRIVATE_KEY, PUBLIC_KEY, "macos-arm64"),
            sign_feed(ours, PRIVATE_KEY, PUBLIC_KEY, self.platform).replace(
                b'payload": "e', b'payload": "f'
            ),
        ):
            (self.published / self.names[0]).write_bytes(found)
            with self.subTest(found=found):
                refused = self.release("1.0.0", "41.0.0", "stable")
                self.assertIn("InvalidSignature", refused)
                shutil.rmtree(self.root / "41.0.0")

    def test_a_list_that_cannot_be_read_stops_the_release(self):
        refused = self.release("1.0.0", "41.0.0", "stable", f"{self.url}/down")
        self.assertIn("503", refused)


@unittest.skipIf(os.name == "nt", "Sparkle's tools are for the Mac")
class MacTest(UpdatesTest):
    platform = "macos-arm64"
    names = ("releases.osx.json", "appcast.xml")

    def make(self, output: Path, version: str, build: str) -> None:
        super().make(output, version, build)
        image = output / f"AI-Detector-{version}-macos-arm64.dmg"
        if "SPARKLE_SDK" not in os.environ:
            image.write_text(build)
            return
        app = output / "app/AI Detector.app"
        (app / "Contents/MacOS").mkdir(parents=True)
        shutil.copy("/usr/bin/true", app / "Contents/MacOS/AI Detector")
        about = {
            "CFBundleIdentifier": "io.github.eschouten.ai-detector",
            "CFBundleExecutable": "AI Detector",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": version,
            "CFBundleVersion": build,
            "SUPublicEDKey": PUBLIC_KEY,
        }
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps(about))
        subprocess.run(["codesign", "--force", "--sign", "-", app], check=True)
        subprocess.run(
            [
                "hdiutil",
                "create",
                "-quiet",
                "-srcfolder",
                app,
                "-format",
                "UDZO",
                image,
            ],
            check=True,
        )

    def sparkle(self) -> list[tuple[str | None, str | None, str]]:
        """Build, channel and address of what versions 1.0 and 2.0 on the Mac are offered."""
        items = ET.parse(self.published / "appcast.xml").findall("./channel/item")
        return [
            (
                item.findtext(f"{SPARKLE}version"),
                item.findtext(f"{SPARKLE}channel"),
                item.find("enclosure").get("url"),
            )
            for item in items
        ]

    def test_both_lists_offer_the_newest_release_and_the_newest_preview(self):
        def image(version: str) -> str:
            return f"{RELEASES}/{version}/AI-Detector-{version}-macos-arm64.dmg"

        release = ("41.0.0", None, image("1.0.0"))
        preview = ("43.0.0", "preview", image("0.0.43"))
        newest = ("44.0.0", None, image("1.0.1"))
        for version, build, channel, sparkle in (
            ("1.0.0", "41.0.0", "stable", [release]),
            ("0.0.42", "42.0.0", "preview", None),
            ("0.0.43", "43.0.0", "preview", [preview, release]),
            ("1.0.1", "44.0.0", "stable", [newest, preview]),
        ):
            with self.subTest(version=version):
                self.assertIsNone(self.release(version, build, channel))
                if sparkle:
                    self.assertEqual(self.sparkle(), sparkle)
        self.assertEqual(
            [one["Version"] for one in self.offered()], ["1.0.1", "0.0.43"]
        )

    def test_a_list_for_1_0_that_is_not_ours_is_not_signed_again(self):
        self.release("1.0.0", "41.0.0", "stable")
        found = self.published / "appcast.xml"
        found.write_text(found.read_text().replace("1.0.0-macos", "6.6.6-macos"))
        self.assertIn("sign_update", self.release("1.0.1", "42.0.0", "stable"))
