"""What a tag or a branch is released as. A release cannot be changed once people have it."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from release_config import release_config


def config(ref: str, run_number: int = 42) -> dict[str, str]:
    return release_config(ref, "example/detector", run_number, 123456)


class ReleaseConfigTest(unittest.TestCase):
    def test_a_version_is_an_official_release(self):
        downloads = "https://github.com/example/detector/releases/download"
        self.assertEqual(
            config("refs/tags/v1.2.3"),
            {
                "version": "1.2.3",
                "name": "1.2.3",
                "reference": "v1.2.3",
                "build_version": "42.0.0",
                "channel": "stable",
                "tag": "v1.2.3",
                "release_url": f"{downloads}/v1.2.3",
                "feed_url": f"{downloads}/app-update-channels",
            },
        )

    def test_all_else_is_a_preview_with_a_number_of_its_own(self):
        for ref, tag, name in (
            ("refs/tags/test-barn", "test-barn", "0.0.42"),
            ("refs/tags/v1.0.0-rc.0", "v1.0.0-rc.0", "1.0.0-rc.0"),
            # The same again when a run that failed is tried again.
            ("refs/heads/rework-stars", "test-run-123456", "0.0.42"),
        ):
            with self.subTest(ref=ref):
                preview = config(ref)
                self.assertEqual(preview["version"], "0.0.42")
                self.assertEqual(preview["channel"], "preview")
                self.assertEqual((preview["tag"], preview["name"]), (tag, name))
                self.assertTrue(preview["release_url"].endswith(f"/{tag}"))

    def test_no_two_builds_of_a_branch_say_they_are_the_same(self):
        builds = [config("refs/heads/next", run_number=run) for run in (42, 43)]
        self.assertEqual([one["reference"] for one in builds], ["0.0.42", "0.0.43"])
        candidate = config("refs/tags/v1.0.0-rc.0")
        self.assertEqual(candidate["reference"], "1.0.0-rc.0")

    def test_nothing_else_is_released(self):
        for ref in (
            "refs/tags/web/v1.0.0",
            "refs/pull/10/merge",
            "refs/tags/v1.2.3+build.1",
            "refs/tags/v1.2-rc.1",
            "refs/tags/v1.2.3-",
            "refs/tags/v01.2.3",
        ):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                config(ref)

    def test_the_jobs_of_a_release_get_it_as_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "outputs"
            run = {
                "GITHUB_REF": "refs/tags/test-barn",
                "GITHUB_REPOSITORY": "example/detector",
                "GITHUB_RUN_NUMBER": "42",
                "GITHUB_RUN_ID": "123456",
                "GITHUB_OUTPUT": str(output),
            }
            command = [sys.executable, Path(__file__).with_name("release_config.py")]
            subprocess.run(command, env=os.environ | run, check=True)
            lines = output.read_text().splitlines()
        self.assertEqual(
            dict(line.split("=", 1) for line in lines), config("refs/tags/test-barn")
        )
