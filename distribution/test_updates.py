"""Release feed contracts; all downloads use a temporary local HTTP server."""

import hashlib
import http.server
import json
import tempfile
import threading
import unittest
import urllib.error
from functools import partial
from pathlib import Path

from cryptography.exceptions import InvalidSignature

from fixtures.keys import PRIVATE_KEY, PUBLIC_KEY
from release_config import release_config
from release_signatures import sign_feed, verify_feed
from updates import feed_name, newer_than, numeric_version, prepare, publish


class ReleaseHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/error/"):
            self.send_error(int(self.path.split("/")[2]))
        else:
            super().do_GET()


class UpdateFeedTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.host = self.root / "host"
        self.host.mkdir()
        self.output = self.root / "output"
        self.output.mkdir()
        handler = partial(ReleaseHandler, directory=str(self.host))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def velopack_output(self, output: Path, platform: str, version: str) -> dict:
        """What vpk pack leaves: a full package and its feed."""
        folder = output / "velopack"
        folder.mkdir(parents=True)
        name = f"AIDetector-{version}-full.nupkg"
        content = f"package {version}".encode()
        (folder / name).write_bytes(content)
        asset = {
            "PackageId": "AIDetector",
            "Version": version,
            "Type": "Full",
            "FileName": name,
            "SHA256": hashlib.sha256(content).hexdigest(),
            "Size": len(content),
        }
        (folder / feed_name(platform)).write_text(json.dumps({"Assets": [asset]}))
        return asset

    def test_numeric_versions_cannot_downgrade_or_promote_prereleases(self):
        newer_than("1.10.0", ["1.9.0"])
        for bad in ("1.0", "01.0.0", "1.0.0-rc.1", "1.0.0+test"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                numeric_version(bad)
        for version in ("1.0.0", "0.9.0"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                newer_than(version, ["1.0.0"])

    def test_official_version_bump_cannot_reuse_an_older_build_number(self):
        self.velopack_output(self.output, "windows-x64", "2.0.0")
        (self.output / "previous-windows-x64-feed.json").write_text(
            json.dumps({"Assets": [{"Version": "1.0.0", "BuildVersion": "43.0.0"}]})
        )
        with self.assertRaisesRegex(ValueError, "must be newer"):
            publish(
                self.output,
                "windows-x64",
                "2.0.0",
                "42.0.0",
                self.url,
                PRIVATE_KEY,
                PUBLIC_KEY,
            )

    def test_first_release_has_no_history(self):
        prepare(self.output, "windows-x64", "1.0.0", self.url, PUBLIC_KEY)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_feed_failures_other_than_a_missing_feed_stop_the_build(self):
        for code in (403, 429, 500, 503):
            with (
                self.subTest(code=code),
                self.assertRaises(urllib.error.HTTPError) as error,
            ):
                prepare(
                    self.output,
                    "macos-arm64",
                    "1.0.0",
                    f"{self.url}/error/{code}",
                    PUBLIC_KEY,
                )
            self.assertEqual(error.exception.code, code)

    def test_each_system_keeps_published_packages_and_adds_the_new_one(self):
        for platform in ("windows-x64", "macos-arm64"):
            with self.subTest(platform=platform):
                host = self.host / platform
                host.mkdir()
                output = self.output / platform
                output.mkdir()
                content = b"previous full package"
                previous = {
                    "PackageId": "AIDetector",
                    "Size": len(content),
                    "Version": "1.0.0",
                    "BuildVersion": "41.0.0",
                    "ReleaseChannel": "stable",
                    "Type": "Full",
                    "FileName": self.url + "/old.nupkg",
                    "SHA256": hashlib.sha256(content).hexdigest(),
                }
                (host / feed_name(platform)).write_bytes(
                    sign_feed(
                        json.dumps({"Assets": [previous]}).encode(),
                        PRIVATE_KEY,
                        PUBLIC_KEY,
                        platform,
                    )
                )
                prepare(output, platform, "1.0.1", f"{self.url}/{platform}", PUBLIC_KEY)
                current = self.velopack_output(output, platform, "1.0.1")
                publish(
                    output,
                    platform,
                    "1.0.1",
                    "42.0.0",
                    "https://github.com/example/app/releases/download/v1.0.1",
                    PRIVATE_KEY,
                    PUBLIC_KEY,
                )
                result = json.loads(
                    verify_feed(
                        (output / feed_name(platform)).read_bytes(),
                        PUBLIC_KEY,
                        platform,
                    )
                )["Assets"]
                self.assertEqual(result[0], previous)
                self.assertEqual(
                    result[1],
                    {
                        **current,
                        "FileName": "https://github.com/example/app/releases/download/v1.0.1/"
                        + current["FileName"],
                        "BuildVersion": "42.0.0",
                        "ReleaseChannel": "stable",
                    },
                )
                self.assertEqual(
                    (output / current["FileName"]).read_bytes(), b"package 1.0.1"
                )

    def test_a_feed_signed_for_the_other_system_is_refused(self):
        (self.host / "releases.osx.json").write_bytes(
            sign_feed(b'{"Assets":[]}', PRIVATE_KEY, PUBLIC_KEY, "windows-x64")
        )
        with self.assertRaises(InvalidSignature):
            prepare(self.output, "macos-arm64", "1.0.0", self.url, PUBLIC_KEY)

    def test_preview_feed_advances_without_reading_or_changing_the_stable_feed(self):
        stable = self.host / "app-updates"
        preview = self.host / "app-preview-updates"
        stable.mkdir()
        preview.mkdir()
        sentinel = b"Stable feed must not be read or replaced"
        (stable / "releases.win.json").write_bytes(sentinel)
        for number in (42, 43):
            release = release_config(
                f"refs/tags/test-{number}", "example/app", number, number
            )
            output = self.root / str(number)
            output.mkdir()
            prepare(
                output,
                "windows-x64",
                release["version"],
                self.url + "/" + release["feed_tag"],
                PUBLIC_KEY,
            )
            self.velopack_output(output, "windows-x64", release["version"])
            publish(
                output,
                "windows-x64",
                release["version"],
                release["build_version"],
                self.url,
                PRIVATE_KEY,
                PUBLIC_KEY,
                "preview",
            )
            (preview / "releases.win.json").write_bytes(
                (output / "releases.win.json").read_bytes()
            )
        feed = json.loads(
            verify_feed(
                (preview / "releases.win.json").read_bytes(), PUBLIC_KEY, "windows-x64"
            )
        )
        self.assertEqual(
            [asset["Version"] for asset in feed["Assets"]], ["0.0.42", "0.0.43"]
        )
        self.assertEqual((stable / "releases.win.json").read_bytes(), sentinel)
