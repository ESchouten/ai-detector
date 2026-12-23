"""The feed of Macs that run 1.0, made with Sparkle's real tools; nothing is installed."""

import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from fixtures.keys import PRIVATE_KEY
from sign_macos import sign_app
from updates import SPARKLE, publish_bridge


@unittest.skipUnless(
    sys.platform == "darwin" and os.environ.get("SPARKLE_SDK"),
    "Requires the pinned Sparkle SDK on macOS",
)
class SparkleBridgeTest(unittest.TestCase):
    def test_1_0_finds_this_app_as_its_next_build_signed(self):
        sdk = Path(os.environ["SPARKLE_SDK"])
        with tempfile.TemporaryDirectory(prefix="ai-detector-sparkle-") as temporary:
            root = Path(temporary)
            # The app as it comes out of build.py and Velopack: the build number in CFBundleVersion.
            app = root / "app/AI Detector.app/Contents"
            (app / "MacOS").mkdir(parents=True)
            shutil.copyfile("/usr/bin/true", app / "MacOS/AI Detector")
            (app / "MacOS/AI Detector").chmod(0o755)
            (app / "Info.plist").write_bytes(
                plistlib.dumps(
                    {
                        "CFBundleIdentifier": "io.github.eschouten.ai-detector",
                        "CFBundleExecutable": "AI Detector",
                        "CFBundlePackageType": "APPL",
                        "CFBundleShortVersionString": "1.0.0",
                        "CFBundleVersion": "43.0.0",
                    }
                )
            )
            sign_app(app.parent)
            output = root / "output"
            output.mkdir()
            subprocess.run(
                [
                    "hdiutil",
                    "create",
                    "-srcfolder",
                    str(app.parent),
                    "-format",
                    "UDZO",
                    str(output / "AI-Detector-0.0.43-macos-arm64.dmg"),
                ],
                check=True,
                capture_output=True,
            )
            key = root / "key"
            key.write_text(PRIVATE_KEY)
            with patch.dict(
                os.environ,
                {
                    "CFFIXED_USER_HOME": str(root / "cache"),
                    "SPARKLE_PRIVATE_KEY": PRIVATE_KEY,
                },
            ):
                publish_bridge(
                    output, "0.0.43", "43.0.0", "https://example.test/test-43", sdk
                )
            feed = output / "appcast.xml"
            subprocess.run(
                [
                    str(sdk / "bin/sign_update"),
                    "--verify",
                    "--ed-key-file",
                    str(key),
                    str(feed),
                ],
                check=True,
                capture_output=True,
            )
            (item,) = ET.parse(feed).findall("./channel/item")
            self.assertEqual(item.findtext(f"{{{SPARKLE}}}version"), "43.0.0")
            self.assertEqual(
                item.find("enclosure").get("url"),
                "https://example.test/test-43/AI-Detector-0.0.43-macos-arm64.dmg",
            )
