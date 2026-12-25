"""The computer does not fall asleep while the detector watches."""

import sys
import time

import pytest

from aidetector.server.awake import awake

KEEPER = """#!/bin/sh
trap 'echo let go >> {said}; exit' TERM
echo held >> {said}
while :; do sleep 0.05; done
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has a call for this")
def test_the_system_keeps_it_awake_until_the_detector_stops(tmp_path, monkeypatch):
    said = tmp_path / "said"
    for name in ("caffeinate", "systemd-inhibit"):
        keeper = tmp_path / name
        keeper.write_text(KEEPER.format(said=said))
        keeper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")

    with awake():
        until = time.monotonic() + 10
        while not said.exists() and time.monotonic() < until:
            time.sleep(0.01)
        assert said.read_text() == "held\n"

    assert said.read_text() == "held\nlet go\n"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has a call for this")
def test_a_system_without_such_a_program_watches_too(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with awake():
        pass
