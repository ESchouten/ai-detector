"""Camera addresses as people type them, and the networks cameras are looked for on."""

import pytest

from aidetector.server.cameras.network import neighbours
from aidetector.server.cameras.onvif import device_address, login_of, with_login
from aidetector.server.problems import Problem


def test_a_device_address_is_completed_and_holds_no_login():
    assert device_address("192.168.1.20") == "http://192.168.1.20/onvif/device_service"
    assert (
        device_address("https://cam:8443/onvif/device")
        == "https://cam:8443/onvif/device"
    )
    with pytest.raises(Problem, match="camera_address_invalid"):
        device_address("ftp://cam")
    with pytest.raises(Problem, match="camera_login_in_address") as refused:
        device_address("http://farmer:secret@cam")
    assert "secret" not in repr(refused.value.params)


def test_a_login_typed_apart_goes_into_the_stream_address_and_comes_out_unchanged():
    source = with_login("rtsp://192.168.1.20:554/live", "far mer", "p@ss:word/")
    assert source == "rtsp://far%20mer:p%40ss%3Aword%2F@192.168.1.20:554/live"
    assert login_of(source) == ("far mer", "p@ss:word/")
    # A stream address typed with its login keeps it.
    assert (
        with_login(" rtsp://farmer:secret@cam/live ") == "rtsp://farmer:secret@cam/live"
    )
    # A new login replaces the one in the address.
    assert (
        with_login("rtsp://old:old@cam/live", "farmer", "new")
        == "rtsp://farmer:new@cam/live"
    )
    for invalid in ["camera", "file:///etc/passwd", "rtsp://"]:
        with pytest.raises(Problem, match="camera_stream_invalid"):
            with_login(invalid, "farmer", "secret")


def test_only_the_addresses_beside_this_computer_on_a_home_or_farm_network_are_asked():
    found = neighbours("192.168.1.5")
    assert len(found) == 253 and "192.168.1.5" not in found
    assert found[0] == "192.168.1.1" and found[-1] == "192.168.1.254"
    for address in ["8.8.8.8", "169.254.1.5", "127.0.0.1"]:
        assert neighbours(address) == []
