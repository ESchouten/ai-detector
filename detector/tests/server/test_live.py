"""What the cameras show now, for every app that looks."""

import asyncio
import base64

import pytest

from aidetector.contract.messages import LiveCameras, LiveFrame, LiveImage, LivePicture
from aidetector.server import live
from aidetector.server.cameras import stream
from aidetector.server.live import Cleared, Live, Picture, Viewer
from tests.server.fakes import program

pytestmark = pytest.mark.anyio


class Cameras:
    """Two cameras, and who reads them."""

    def __init__(self):
        self.sources = {"barn": "rtsp://barn/live", "pen": "rtsp://pen/live"}
        self.reading: list[str] = []
        self.read_ever: list[str] = []
        self.gone = asyncio.Event()
        self.live = Live(lambda: self.sources, self.read)
        self.told = []

    async def read(self, source):
        self.reading.append(source)
        self.read_ever.append(source)
        try:
            yield source.encode()
            await self.gone.wait()
        finally:
            self.reading.remove(source)

    def look(self, pictures=(), frames=()):
        viewer = Viewer()
        self.live.look(viewer, set(pictures), set(frames))
        return viewer

    def detector(self):
        return self.live.detector(self.told.append)

    def shows(self, camera, jpeg):
        picture = base64.b64encode(jpeg).decode()
        self.live.heard(LivePicture(camera=camera, jpeg=picture))


@pytest.fixture
async def cameras():
    cameras = Cameras()
    yield cameras
    await cameras.live.close()
    assert cameras.reading == []


async def sent(viewer):
    return await asyncio.wait_for(viewer.next(), 5)


def frame(detector="detector-1"):
    image = LiveImage(width=640, height=360)
    return LiveFrame(
        camera="barn", detector=detector, valid_for=1, image=image, boxes=[]
    )


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.005)


async def test_a_camera_is_read_once_for_everyone_who_looks_and_a_while_longer(
    cameras, monkeypatch
):
    monkeypatch.setattr(live, "LINGER", 0.05)
    phone, computer = cameras.look(["barn"]), cameras.look(["barn", "unknown"])
    picture = [Picture("barn", b"rtsp://barn/live")]
    assert (await sent(phone), await sent(computer)) == (picture, picture)
    assert cameras.reading == ["rtsp://barn/live"]
    cameras.live.leave(phone)
    cameras.live.leave(computer)
    assert cameras.reading == ["rtsp://barn/live"]
    cameras.look(["barn"])
    await asyncio.sleep(0.1)
    assert cameras.read_ever == ["rtsp://barn/live"]


async def test_a_camera_is_let_go_when_nobody_looks_any_more(cameras, monkeypatch):
    monkeypatch.setattr(live, "LINGER", 0.01)
    viewer = cameras.look(["barn"])
    await sent(viewer)
    cameras.live.leave(viewer)
    await until(lambda: not cameras.reading)


async def test_a_camera_that_moved_is_read_anew(cameras):
    viewer = cameras.look(["barn"])
    await sent(viewer)
    cameras.sources["barn"] = "rtsp://moved/live"
    cameras.live.look(viewer, {"barn"}, set())
    assert await sent(viewer) == [Picture("barn", b"rtsp://moved/live")]


async def test_a_camera_that_shows_nothing_is_asked_again_while_someone_looks(
    cameras, monkeypatch
):
    monkeypatch.setattr(live, "AGAIN", 0.05)
    viewer = cameras.look(["barn"])
    await sent(viewer)
    cameras.gone.set()
    assert await sent(viewer) == [Picture("barn", None)]
    # Who comes now is told at once, and gives no cause to ask sooner.
    assert await sent(cameras.look(["barn"])) == [Picture("barn", None)]
    assert cameras.read_ever == ["rtsp://barn/live"]
    cameras.gone.clear()
    assert await sent(viewer) == [Picture("barn", b"rtsp://barn/live")]


async def test_a_camera_the_detector_reads_is_shown_by_the_detector(cameras):
    viewer = cameras.look(["barn"], ["barn"])
    await sent(viewer)
    with cameras.detector():
        assert cameras.told[-1].pictures == cameras.told[-1].frames == ["barn"]
        cameras.live.heard(LiveCameras(cameras=["barn"]))
        await until(lambda: not cameras.reading)
        cameras.shows("barn", b"by the detector")
        seen = frame()
        cameras.live.heard(seen)
        shown = await sent(viewer)
        assert shown[-1] == seen and Picture("barn", b"by the detector") in shown
        cameras.live.look(viewer, {"pen"}, set())
        assert (cameras.told[-1].pictures, cameras.told[-1].frames) == (["pen"], [])
        cameras.live.look(viewer, {"barn"}, {"barn"})
    # It stopped: the camera is read here again, and what it saw no longer holds.
    assert Cleared(camera="barn") in await sent(viewer)
    await until(lambda: "rtsp://barn/live" in cameras.reading)


async def test_a_camera_of_the_detector_that_falls_silent_shows_nothing(
    cameras, monkeypatch
):
    monkeypatch.setattr(live, "FIRST_PICTURE", 0.02)
    monkeypatch.setattr(live, "NEXT_PICTURE", 0.02)
    viewer = cameras.look(["barn"])
    with cameras.detector():
        cameras.live.heard(LiveCameras(cameras=["barn"]))
        await until(lambda: not cameras.reading)
        assert Picture("barn", None) in await sent(viewer)
        cameras.shows("barn", b"back")
        assert await sent(viewer) == [Picture("barn", b"back")]
        assert await sent(viewer) == [Picture("barn", None)]


async def test_an_app_that_cannot_keep_up_gets_the_newest_of_each(cameras):
    viewer = cameras.look(["barn"], ["barn"])
    with cameras.detector():
        cameras.live.heard(LiveCameras(cameras=["barn"]))
        for number in range(50):
            cameras.shows("barn", b"%d" % number)
            cameras.live.heard(frame("detector-1"))
        cameras.live.heard(frame("detector-2"))
        got = await sent(viewer)
        assert Picture("barn", b"49") in got
        frames = [each.detector for each in got if isinstance(each, LiveFrame)]
        assert frames == ["detector-1", "detector-2"]


async def test_ffmpeg_gives_the_pictures_of_a_camera_until_it_ends(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(program(tmp_path, "ffmpeg")))
    pictures = [jpeg async for jpeg in stream.pictures("rtsp://camera-ends/live")]
    assert len(pictures) == 3
    assert pictures[1] == b"\xff\xd8 picture 1 of rtsp://camera-ends/live \xff\xd9"
    assert [jpeg async for jpeg in stream.pictures("rtsp://nobody/live")] == []
