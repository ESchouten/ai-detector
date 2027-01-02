"""That trying a build tells one that works from one that does not."""

import contextlib
import io
import sys
import unittest
from pathlib import Path

from smoke import smoke

APPLICATION = Path(__file__).parent / "fixtures/application.py"


class SmokeTest(unittest.TestCase):
    def smoke(self, how: str, seconds: float = 20) -> str:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            smoke([sys.executable, APPLICATION, how, "--attached"], seconds)
        return said.getvalue()

    def test_a_build_that_works(self):
        self.assertIn("all of it stopped", self.smoke("well"))

    def test_a_build_that_ends_by_itself_or_cannot_ask_a_camera_or_complains(self):
        for how, message in (
            ("ends", "ended with 3 before the app"),
            ("dumb", "cannot ask a camera"),
            ("complains", "stopped with 1"),
        ):
            with self.subTest(how=how):
                self.assertRaisesRegex(RuntimeError, message, self.smoke, how)

    def test_a_build_without_the_app_or_without_an_event(self):
        for how, message in (
            ("silent", "without the app"),
            ("blind", "without an event"),
            ("empty", "without an event"),
        ):
            with self.subTest(how=how):
                self.assertRaisesRegex(TimeoutError, message, self.smoke, how, 1.5)
