"""Who may use the server: this computer, and devices that paired with a code."""

import hashlib
import json

import pytest

from aidetector.server.access import TRIES, YEAR, Access, is_local
from aidetector.server.notes import Notes
from aidetector.server.problems import Problem


@pytest.fixture
def file(tmp_path):
    return tmp_path / "app.json"


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def access(file, clock):
    return Access(Notes(file), clock)


def paired(access, name="Phone"):
    return access.pair(access.begin_pairing().code, name)


def test_pairing_is_once_and_a_paired_device_is_known_after_a_restart_until_revoked(
    access, file, clock
):
    code = access.begin_pairing().code
    key, device = access.pair(f" {code} ", " Phone ")
    assert device.name == "Phone"
    with pytest.raises(Problem, match="pairing_expired"):
        access.pair(code, "Another phone")
    assert key not in file.read_text()

    reopened = Access(Notes(file), clock)
    assert reopened.device(key) == device
    assert reopened.device("invented") is None
    assert reopened.device(None) is None
    reopened.revoke(device.id)
    assert access.device(key) is None


def test_a_code_expires_and_wrong_codes_use_up_a_bounded_number_of_tries(access, clock):
    pairing = access.begin_pairing()
    clock.now = pairing.expires
    with pytest.raises(Problem, match="pairing_expired"):
        access.pair(pairing.code, "Phone")

    code = access.begin_pairing().code
    for _ in range(TRIES):
        with pytest.raises(Problem, match="pairing_wrong_code"):
            access.pair("incorrect", "Phone")
    with pytest.raises(Problem, match="pairing_expired"):
        access.pair(code, "Phone")
    key, _ = paired(access)
    assert access.device(key)


def test_a_paired_device_expires_after_a_year(access, clock):
    key, _ = paired(access)
    clock.now = YEAR
    assert access.device(key) is None
    assert access.devices() == []


def test_a_device_of_version_1_0_stays_until_its_year_is_over(access, file, clock):
    key = "its-key"
    began = 1_798_000_000
    device = {
        "id": "a",
        "name": "Phone",
        "hash": hashlib.sha256(key.encode()).hexdigest(),
        # What that version noted, in milliseconds.
        "created": began * 1000,
        "expires": (began + YEAR) * 1000,
    }
    file.write_text(json.dumps({"devices": [device]}))
    clock.now = began + YEAR - 1
    assert access.device(key).name == "Phone"
    clock.now += 1
    assert access.device(key) is None


def test_notes_made_together_do_not_overwrite_each_other(access, file):
    key, _ = paired(access)
    access.notes.note(monitoring=True)
    access.notes.note(port=8070)
    assert access.device(key)
    assert set(json.loads(file.read_text())) == {"devices", "monitoring", "port"}
    access.notes.note(monitoring=False)
    assert "monitoring" not in json.loads(file.read_text())


def test_pairing_leaves_settings_of_version_1_0_in_the_file_and_a_damaged_file_knows_nobody(
    access, file
):
    # They are converted together with config.json, which may not be readable.
    file.write_text(json.dumps({"streams": "camera settings", "port": "80a"}))
    key, _ = paired(access)
    assert json.loads(file.read_text())["streams"] == "camera settings"
    file.write_text("{broken")
    assert access.device(key) is None
    assert access.device(paired(access)[0])


def test_this_computer_is_the_loopback_peer_asking_a_loopback_name_without_a_proxy():
    def local(peer, host, **headers):
        named = {name.replace("_", "-"): value for name, value in headers.items()}
        return is_local(peer, {"host": host, **named})

    assert local("127.0.0.1", "127.0.0.1:8070")
    assert local("::1", "[::1]:8070")
    assert local("127.0.0.1", "localhost", origin="http://localhost")
    assert not local("192.168.1.9", "127.0.0.1")
    assert not local(None, "127.0.0.1")
    assert not local("127.0.0.1", "camera.example.test")
    for header in [
        "forwarded",
        "x_forwarded_for",
        "x_forwarded_host",
        "x_real_ip",
        "via",
    ]:
        assert not local("127.0.0.1", "127.0.0.1", **{header: "203.0.113.7"}), header
    assert not local("127.0.0.1", "127.0.0.1", origin="https://other.example.test")
    assert not local("127.0.0.1", "127.0.0.1", sec_fetch_site="cross-site")
