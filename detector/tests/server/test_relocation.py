"""Cameras followed to their new network address."""

import pytest

from aidetector.server.cameras.network import mac_address, neighbour_table
from aidetector.server.cameras.relocation import Move, Relocation, notice
from aidetector.server.settings import edits
from aidetector.server.settings.form import normalized


def test_neighbour_tables_of_linux_macos_and_windows_give_each_address_its_mac():
    linux = "\n".join(
        [
            "IP address       HW type     Flags       HW address            Mask     Device",
            "192.168.1.23     0x1         0x2         a4:14:37:0b:2c:9e     *        eth0",
            "192.168.1.40     0x1         0x0         00:00:00:00:00:00     *        eth0",
        ]
    )
    macos = "\n".join(
        [
            "? (192.168.1.23) at a4:14:37:b:2c:9e on en0 ifscope [ethernet]",
            "? (192.168.1.255) at ff:ff:ff:ff:ff:ff on en0 ifscope [ethernet]",
            "? (192.168.1.41) at (incomplete) on en0 ifscope [ethernet]",
        ]
    )
    windows = "\r\n".join(
        [
            "Interface: 192.168.1.5 --- 0xb",
            "  Internet Address      Physical Address      Type",
            "  192.168.1.23          a4-14-37-0b-2c-9e     dynamic",
            "  224.0.0.22            01-00-5e-00-00-16     static",
        ]
    )
    camera = {"192.168.1.23": "a4:14:37:0b:2c:9e"}
    assert neighbour_table(linux) == camera
    assert neighbour_table(macos) == camera
    assert neighbour_table(windows) == {**camera, "224.0.0.22": "01:00:5e:00:00:16"}
    assert mac_address("A4-14-37-0B-2C-9E") == "a4:14:37:0b:2c:9e"
    assert mac_address("not a mac") is None


def test_a_moved_camera_keeps_its_port_path_and_login():
    assert (
        edits.moved_source(
            "rtsp://farm:p%40ss@192.168.1.23:554/Streaming/101", "192.168.1.41"
        )
        == "rtsp://farm:p%40ss@192.168.1.41:554/Streaming/101"
    )
    assert (
        edits.moved_source(
            "http://192.168.1.23:8000/onvif/device_service", "192.168.1.41"
        )
        == "http://192.168.1.41:8000/onvif/device_service"
    )


def test_a_camera_that_moved_keeps_everything_but_its_address():
    source = "rtsp://farm:secret@192.168.1.23/live"
    onvif = {"address": "http://192.168.1.23/onvif/device_service", "profile": "main"}
    device = {"mac": "a4:14:37:0b:2c:9e"}
    settings = normalized(
        {
            "cameras": {
                "pen": {"name": "Pen", "source": source, "onvif": onvif},
                "other": {"name": "Other", "source": "rtsp://192.168.1.43/live"},
            }
        }
    )
    edits.remember_device(settings, "pen", source, device)
    edits.remember_device(settings, "other", "rtsp://elsewhere/live", device)
    moves = [
        ("pen", source, "192.168.1.41"),
        ("removed", "rtsp://192.168.1.50/live", "192.168.1.51"),
    ]
    assert edits.relocate_cameras(settings, moves) == [moves[0]]
    assert settings["cameras"]["pen"] == {
        "name": "Pen",
        "source": "rtsp://farm:secret@192.168.1.41/live",
        "onvif": {
            "address": "http://192.168.1.41/onvif/device_service",
            "profile": "main",
        },
        "device": device,
    }
    assert "device" not in settings["cameras"]["other"]
    # Not to an address another camera has.
    assert (
        edits.relocate_cameras(
            settings, [("other", "rtsp://192.168.1.43/live", "192.168.1.41")]
        )
        == []
    )


ALARM = {"topic": "aidetector-farm", "outages": True}


def watched(**changes):
    return {
        "alarm": ALARM,
        "language": "en",
        "cameras": {
            "pen": {
                "name": "Pen",
                "source": "rtsp://192.168.1.23/live",
                "device": {"mac": "a4:14:37:0b:2c:9e"},
            }
        },
        **changes,
    }


class Network:
    def __init__(self, settings, state):
        self.settings = settings
        self.state = state
        self.now = 0.0
        self.located: list[list[str]] = []
        self.learned: list[str] = []
        self.remembered: list[tuple] = []
        self.moved: list[list[Move]] = []

    async def learn(self, camera):
        self.learned.append(camera["name"])
        return {"serial": "4X1"}

    async def locate(self, lost):
        self.located.append(list(lost))
        return [
            Move(id, camera["source"], "192.168.1.41") for id, camera in lost.items()
        ]

    async def remember(self, id, source, device):
        self.remembered.append((id, source, device))

    async def relocate(self, moves):
        return moves

    async def tell(self, moves):
        self.moved.append(moves)

    def relocation(self):
        return Relocation(
            lambda: self.settings,
            lambda: {id: self.state for id in self.settings["cameras"]},
            self.remember,
            self.relocate,
            self.tell,
            lambda: self.now,
            self.learn,
            self.locate,
        )


async def look_at(relocation, network, *moments):
    for moment in moments:
        network.now = moment
        await relocation.look()


@pytest.mark.anyio
async def test_a_camera_without_pictures_for_two_minutes_is_looked_for_at_most_each_five_minutes():
    network = Network(watched(), "offline")
    relocation = network.relocation()
    await look_at(relocation, network, 0, 119)
    assert network.located == []
    await look_at(relocation, network, 120)
    assert network.located == [["pen"]]
    assert network.moved == [[Move("pen", "rtsp://192.168.1.23/live", "192.168.1.41")]]
    network.moved.clear()
    await look_at(relocation, network, 300)
    assert len(network.located) == 1
    assert network.learned == []


@pytest.mark.anyio
async def test_a_watched_camera_is_asked_once_what_tells_it_apart_and_without_that_it_is_not_searched():
    unknown = watched(cameras={"pen": {"name": "Pen", "source": "rtsp://x/live"}})
    seen = Network(unknown, "monitoring")
    relocation = seen.relocation()
    await look_at(relocation, seen, 0, 10)
    assert seen.learned == ["Pen"]
    assert seen.remembered == [("pen", "rtsp://x/live", {"serial": "4X1"})]
    lost = Network(unknown, "offline")
    await look_at(lost.relocation(), lost, 0, 600)
    assert lost.located == []


@pytest.mark.anyio
async def test_nothing_is_followed_while_monitoring_is_paused():
    network = Network(watched(), None)
    await look_at(network.relocation(), network, 0, 600)
    assert network.located == network.learned == []


def test_a_camera_that_moved_is_told_only_to_those_who_asked_for_outage_notices():
    moves = [Move("pen", "rtsp://192.168.1.23/live", "192.168.1.41")]
    told = notice(watched(), moves)
    assert told.startswith("📍 Pen got a new network address (192.168.1.41)")
    assert "DHCP reservation" in told
    assert notice(watched(alarm={**ALARM, "outages": False}), moves) is None
    assert notice(watched(), []) is None
