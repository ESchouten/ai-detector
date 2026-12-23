"""A camera shows a picture before its address is saved."""

import os
import stat
import sys
from pathlib import Path

import pytest

from aidetector.server.cameras.checks import CHECK_FOR, CameraChecks
from aidetector.server.problems import Problem

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX program"),
]


@pytest.fixture
def ffmpeg(tmp_path):
    program = tmp_path / "ffmpeg"
    program.write_text(
        f"#!{sys.executable}\n"
        + (Path(__file__).parent / "programs" / "ffmpeg.py").read_text()
    )
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    return program


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def checks(tmp_path, ffmpeg, clock):
    return CameraChecks(tmp_path / "checks", clock, lambda: str(ffmpeg))


async def test_a_checked_camera_shows_its_picture_and_may_be_saved_for_a_while(
    checks, clock
):
    source = "rtsp://farmer:secret@192.168.1.20/live"
    id = await checks.check(source)
    assert checks.picture(id).read_bytes().startswith(b"\xff\xd8 picture of rtsp://")
    checks.confirm(id, source)
    with pytest.raises(Problem, match="camera_check_again"):
        checks.confirm(id, "rtsp://farmer:secret@192.168.1.21/live")
    with pytest.raises(Problem, match="camera_check_again"):
        checks.confirm(None, source)
    clock.now += CHECK_FOR
    with pytest.raises(Problem, match="camera_check_again"):
        checks.confirm(id, source)
    assert checks.picture(id) is None


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("rtsp://login@192.168.1.20/live", "camera_login_refused"),
        ("rtsp://nobody/live", "camera_no_answer"),
        ("rtsp://full/live", "camera_check_no_space"),
    ],
)
async def test_what_ffmpeg_says_becomes_what_a_person_can_do_and_leaves_nothing(
    checks, tmp_path, source, code
):
    with pytest.raises(Problem) as refused:
        await checks.check(source)
    assert refused.value.code == code
    assert list((tmp_path / "checks").iterdir()) == []


async def test_without_ffmpeg_a_check_says_the_software_is_missing(tmp_path, clock):
    checks = CameraChecks(tmp_path / "checks", clock, lambda: str(tmp_path / "missing"))
    with pytest.raises(Problem, match="camera_software_missing"):
        await checks.check("rtsp://camera/live")


async def test_old_checks_are_cleared_also_those_of_an_earlier_run(
    checks, tmp_path, clock
):
    first = await checks.check("rtsp://camera/one")
    left = tmp_path / "checks" / "left-by-an-earlier-run"
    left.mkdir()
    os.utime(left, (clock.now - CHECK_FOR, clock.now - CHECK_FOR))
    clock.now += CHECK_FOR
    await checks.check("rtsp://camera/two")
    assert not (tmp_path / "checks" / first).exists()
    assert not left.exists()
