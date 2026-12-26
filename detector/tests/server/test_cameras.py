"""Cameras on the network: their addresses, their check picture, and those that move."""

import asyncio

import httpx
import pytest

from aidetector.configuration.settings import DeviceConfig
from aidetector.server.cameras import onvif
from aidetector.server.cameras.checks import VALID_FOR, CameraChecks
from aidetector.server.cameras.moving import Following, notice
from aidetector.server.cameras.network import mac_address, mac_addresses, neighbours
from aidetector.server.cameras.onvif import (
    Found,
    cameras_at,
    device_address,
    login_of,
    with_login,
)
from aidetector.server.problems import Problem
from aidetector.server.settings.cameras import (
    Move,
    at_host,
    move,
    remember_device,
)
from aidetector.server.settings.model import read, written
from tests.server.fakes import program

SOURCE = "rtsp://farm:secret@192.168.1.23/live"


# ---- addresses --------------------------------------------------------------------------


def test_a_device_address_is_completed_and_holds_no_login():
    assert device_address("192.168.1.20") == "http://192.168.1.20/onvif/device_service"
    whole = "https://cam:8443/onvif/device"
    assert device_address(whole) == whole
    with pytest.raises(Problem, match="camera_address_invalid"):
        device_address("ftp://cam")
    with pytest.raises(Problem, match="camera_login_in_address") as refused:
        device_address("http://farmer:secret@cam")
    assert "secret" not in repr(refused.value.params)


def test_a_login_typed_apart_goes_into_the_stream_address_and_comes_out_unchanged():
    source = with_login("rtsp://192.168.1.20:554/live", "far mer", "p@ss:word/")
    assert source == "rtsp://far%20mer:p%40ss%3Aword%2F@192.168.1.20:554/live"
    assert login_of(source) == ("far mer", "p@ss:word/")
    # One typed with its login keeps it, and another login replaces it.
    whole = "rtsp://farmer:secret@cam/live"
    assert with_login(f" {whole} ") == whole
    assert with_login(whole, "farmer", "new") == "rtsp://farmer:new@cam/live"
    for invalid in ["camera", "file:///etc/passwd", "rtsp://"]:
        with pytest.raises(Problem, match="camera_stream_invalid"):
            with_login(invalid, "farmer", "secret")


def test_only_the_addresses_beside_this_computer_on_a_home_or_farm_network_are_asked():
    found = neighbours("192.168.1.5")
    assert len(found) == 253 and "192.168.1.5" not in found
    assert (found[0], found[-1]) == ("192.168.1.1", "192.168.1.254")
    for address in ["8.8.8.8", "169.254.1.5", "127.0.0.1"]:
        assert neighbours(address) == []


LINUX = """\
IP address       HW type     Flags       HW address            Mask     Device
192.168.1.23     0x1         0x2         a4:14:37:0b:2c:9e     *        eth0
192.168.1.40     0x1         0x0         00:00:00:00:00:00     *        eth0
"""
MACOS = """\
? (192.168.1.23) at a4:14:37:b:2c:9e on en0 ifscope [ethernet]
? (192.168.1.255) at ff:ff:ff:ff:ff:ff on en0 ifscope [ethernet]
? (192.168.1.41) at (incomplete) on en0 ifscope [ethernet]
"""
WINDOWS = """\
Interface: 192.168.1.5 --- 0xb
  Internet Address      Physical Address      Type
  192.168.1.23          a4-14-37-0b-2c-9e     dynamic
"""


@pytest.mark.parametrize("table", [LINUX, MACOS, WINDOWS], ids=["linux", "mac", "win"])
def test_every_system_tells_the_mac_address_of_a_device_in_its_own_way(table):
    assert mac_addresses(table) == {"192.168.1.23": "a4:14:37:0b:2c:9e"}


def test_a_mac_address_is_written_one_way():
    assert mac_address("A4-14-37-0B-2C-9E") == "a4:14:37:0b:2c:9e"
    assert mac_address("not a mac") is None


@pytest.mark.anyio
async def test_a_camera_that_did_not_announce_itself_is_found_by_asking(monkeypatch):
    def hang_up(_, writer):
        writer.close()

    async with await asyncio.start_server(hang_up, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(onvif, "PORTS", (port,))

        def answers(text):
            def reply(request):
                return httpx.Response(200, text=text)

            return httpx.AsyncClient(transport=httpx.MockTransport(reply))

        camera = answers("<GetSystemDateAndTimeResponse/>")
        address = f"http://127.0.0.1:{port}/onvif/device_service"
        found = [Found(address, "127.0.0.1")]
        assert await cameras_at(camera, ["127.0.0.1"]) == found
        assert await cameras_at(answers("a printer"), ["127.0.0.1"]) == []


# ---- the check picture ------------------------------------------------------------------


@pytest.fixture
def clock():
    class Clock:
        now = 1_000_000.0

    return Clock()


@pytest.fixture
def checks(tmp_path, clock, monkeypatch):
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(program(tmp_path, "ffmpeg")))
    return CameraChecks(tmp_path / "checks", lambda: clock.now)


@pytest.mark.anyio
async def test_a_checked_camera_shows_its_picture_and_can_be_saved_for_a_while(
    checks, clock
):
    id = await checks.check(SOURCE)
    assert checks.picture(id).read_bytes().startswith(b"\xff\xd8 picture 0 of rtsp://")
    checks.confirm(id, SOURCE)
    for other, source in [(id, "rtsp://elsewhere/live"), (None, SOURCE)]:
        with pytest.raises(Problem, match="camera_check_again"):
            checks.confirm(other, source)
    clock.now += VALID_FOR
    with pytest.raises(Problem, match="camera_check_again"):
        checks.confirm(id, SOURCE)
    assert checks.picture(id) is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("rtsp://login@192.168.1.20/live", "camera_login_refused"),
        ("rtsp://nobody/live", "camera_no_answer"),
        ("rtsp://full/live", "camera_check_no_space"),
    ],
)
async def test_what_went_wrong_is_what_a_person_can_do_something_about(
    checks, tmp_path, source, code
):
    with pytest.raises(Problem, match=code):
        await checks.check(source)
    assert list((tmp_path / "checks").iterdir()) == []


@pytest.mark.anyio
async def test_a_camera_that_does_not_answer_holds_up_no_other(tmp_path):
    waiting, answered = asyncio.Event(), asyncio.Event()

    async def take(source, picture):
        if source == "rtsp://slow/live":
            waiting.set()
            await answered.wait()
        picture.write_bytes(b"\xff\xd8")

    checks = CameraChecks(tmp_path / "checks", take=take)
    slow = asyncio.create_task(checks.check("rtsp://slow/live"))
    await waiting.wait()
    others = [await checks.check(f"rtsp://camera/{number}") for number in range(20)]
    answered.set()
    assert all(checks.picture(id).is_file() for id in [await slow, *others])


@pytest.mark.anyio
async def test_old_pictures_go_also_those_of_an_earlier_run(checks, tmp_path, clock):
    (tmp_path / "checks").mkdir()
    (tmp_path / "checks" / "earlier.jpg").write_bytes(b"left")
    first = await checks.check("rtsp://camera/one")
    clock.now += VALID_FOR
    second = await checks.check("rtsp://camera/two")
    kept = [file.stem for file in (tmp_path / "checks").iterdir()]
    assert kept == [second] and first != second


# ---- cameras that move ------------------------------------------------------------------


def test_a_moved_camera_keeps_its_port_path_and_login():
    moved = at_host("rtsp://farm:p%40ss@192.168.1.23:554/Streaming/101", "192.168.1.41")
    assert moved == "rtsp://farm:p%40ss@192.168.1.41:554/Streaming/101"


def test_a_camera_that_moved_keeps_everything_but_its_address():
    onvif = {"address": "http://192.168.1.23/onvif/device_service", "profile": "main"}
    device = DeviceConfig(mac="a4:14:37:0b:2c:9e")
    settings = read(
        {
            "cameras": {
                "pen": {"name": "Pen", "source": SOURCE, "onvif": onvif},
                "other": {"name": "Other", "source": "rtsp://192.168.1.43/live"},
            }
        }
    )
    settings = remember_device(settings, "pen", SOURCE, device)
    settings = remember_device(settings, "other", "rtsp://elsewhere/live", device)
    moves = [
        Move("pen", SOURCE, "192.168.1.41"),
        Move("removed", "rtsp://192.168.1.50/live", "192.168.1.51"),
    ]
    settings, made = move(settings, moves)
    assert made == moves[:1]
    assert written(settings.cameras["pen"]) == {
        "name": "Pen",
        "source": "rtsp://farm:secret@192.168.1.41/live",
        "onvif": {
            "address": "http://192.168.1.41/onvif/device_service",
            "profile": "main",
        },
        "device": {"mac": "a4:14:37:0b:2c:9e"},
    }
    assert settings.cameras["other"].device is None
    # Not to an address that another camera has.
    taken = Move("other", "rtsp://192.168.1.43/live", "192.168.1.41")
    assert move(settings, [taken])[1] == []


class Farm:
    """A camera whose device is known or not, and what the network says of it."""

    def __init__(self, state, known=True):
        device = {"device": {"mac": "a4:14:37:0b:2c:9e"}} if known else {}
        pen = {"name": "Pen", "source": SOURCE, **device}
        self.settings = read({"language": "en", "cameras": {"pen": pen}})
        self.state = state
        self.now = 0.0
        self.looked_for, self.asked, self.remembered, self.moved = [], [], [], []
        self.following = Following(self, lambda: self.now, self.recognise, self.find)

    def camera_states(self):
        return self.state and {"pen": self.state}

    async def recognise(self, camera):
        self.asked.append(camera.name)
        return DeviceConfig(serial="4X1")

    async def find(self, cameras):
        self.looked_for.append(list(cameras))
        return [Move(id, c.source, "192.168.1.41") for id, c in cameras.items()]

    async def remember_device(self, camera, source, device):
        self.remembered.append((camera, source, device.serial))

    async def cameras_moved(self, moves):
        self.moved.extend(moves)
        return moves

    async def look_at(self, *moments):
        for self.now in moments:
            await self.following.look()


@pytest.mark.anyio
async def test_a_camera_without_pictures_is_looked_for_after_two_minutes():
    farm = Farm("offline")
    await farm.look_at(0, 119)
    assert farm.looked_for == []
    await farm.look_at(120)
    assert farm.looked_for == [["pen"]]
    assert farm.moved == [Move("pen", SOURCE, "192.168.1.41")]
    # And no more than every five minutes.
    await farm.look_at(300)
    assert len(farm.looked_for) == 1
    await farm.look_at(420)
    assert len(farm.looked_for) == 2
    assert farm.asked == []


@pytest.mark.anyio
async def test_a_watched_camera_is_asked_once_what_tells_it_apart():
    farm = Farm("watched", known=False)
    await farm.look_at(0, 10, 3000)
    assert farm.asked == ["Pen"]
    assert farm.remembered == [("pen", SOURCE, "4X1")]
    await farm.look_at(3600)
    assert farm.asked == ["Pen", "Pen"]


@pytest.mark.anyio
async def test_a_camera_nothing_tells_apart_is_not_looked_for_nor_one_while_off():
    for farm in (Farm("offline", known=False), Farm(None)):
        await farm.look_at(0, 600)
        assert farm.looked_for == farm.asked == []


def test_people_hear_where_a_camera_is_now_and_how_to_prevent_it():
    told = notice(Farm(None).settings, [Move("pen", SOURCE, "192.168.1.41")])
    assert told.startswith("📍 Pen got a new network address (192.168.1.41)")
    assert "DHCP reservation" in told
