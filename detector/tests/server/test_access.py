"""Who may use the server: this computer, and devices that paired with a code."""

import json

import pytest

from aidetector.server.access import Access, is_local
from aidetector.server.notes import Notes
from aidetector.server.problems import Problem
from aidetector.server.settings.store import SettingsFiles, SettingsStore

CAMERA = {"name": "Barn", "source": "rtsp://camera.local/live"}


@pytest.fixture
def files(tmp_path):
    return tmp_path / "config.json", tmp_path / "app.json"


def test_pairing_is_once_and_a_paired_device_is_known_after_a_restart_until_revoked(
    files,
):
    config, app = files
    access = Access(Notes(app))
    code, _ = access.create_pairing()
    key, device = access.pair(code, " Phone ")
    with pytest.raises(Problem, match="pairing_expired"):
        access.pair(code, "Another phone")
    assert key not in app.read_text()
    assert not config.exists()

    reopened = Access(Notes(app))
    assert reopened.identify(key) == device
    assert device.name == "Phone"
    assert reopened.identify("invented") is None
    reopened.revoke(device.id)
    assert reopened.identify(key) is None
    assert access.identify(key) is None


def test_a_code_expires_and_wrong_codes_use_up_a_bounded_number_of_tries(files):
    now = 0.0
    access = Access(Notes(files[1]), now=lambda: now)
    code, expires = access.create_pairing()
    now = expires
    with pytest.raises(Problem, match="pairing_expired"):
        access.pair(code, "Phone")

    code, _ = access.create_pairing()
    for _ in range(10):
        with pytest.raises(Problem, match="pairing_wrong_code"):
            access.pair("incorrect", "Phone")
    with pytest.raises(Problem, match="pairing_expired"):
        access.pair(code, "Phone")
    key, _ = access.pair(access.create_pairing()[0], "Phone")
    assert access.identify(key)


def test_a_paired_device_expires_after_a_year(files):
    now = 0.0
    access = Access(Notes(files[1]), now=lambda: now)
    key, device = access.pair(access.create_pairing()[0], "Phone")
    now = device.expires
    assert access.identify(key) is None
    assert access.devices() == []


def test_notes_made_together_do_not_overwrite_each_other(files):
    notes = Notes(files[1])
    access = Access(notes)
    key, _ = access.pair(access.create_pairing()[0], "Phone")
    notes.set_monitoring(True)
    notes.set_port(8080)
    assert access.identify(key)
    assert sorted(json.loads(files[1].read_text())) == ["devices", "monitoring", "port"]


@pytest.mark.anyio
async def test_access_works_while_the_settings_cannot_be_read_and_leaves_them_alone(
    files,
):
    config, app = files
    store = SettingsStore(SettingsFiles(config, Notes(app)))
    # Settings of version 1.0 are converted together, so app.json still holds its part.
    config.write_text(json.dumps({"detectors": []}))
    app.write_text(json.dumps({"streams": "invalid camera settings"}))
    with pytest.raises(Problem, match="invalid_old_settings"):
        await store.read()
    access = Access(Notes(app))
    key, _ = access.pair(access.create_pairing()[0], "Phone")
    assert access.identify(key).name == "Phone"
    assert json.loads(app.read_text())["streams"] == "invalid camera settings"


@pytest.mark.anyio
async def test_recovering_settings_leaves_access_as_it_is_without_reviving_a_revoked_device(
    files,
):
    config, app = files
    notes = Notes(app)
    store = SettingsStore(SettingsFiles(config, notes))
    access = Access(notes)
    old, device = access.pair(access.create_pairing()[0], "Old phone")
    await store.update(lambda settings: settings["cameras"].update(barn=CAMERA))
    access.revoke(device.id)
    current, _ = access.pair(access.create_pairing()[0], "New phone")
    config.write_text("{broken")
    await store.recover()
    assert access.identify(old) is None
    assert access.identify(current)

    # A damaged file knows nobody, and the settings do not depend on it.
    app.write_text("{broken")
    assert access.identify(current) is None
    assert list((await store.read())["cameras"].values()) == [CAMERA]
    assert access.identify(access.pair(access.create_pairing()[0], "Phone")[0])


def test_this_computer_is_the_loopback_peer_asking_a_loopback_name_without_proxy_headers():
    assert is_local("127.0.0.1", "127.0.0.1:8080", {})
    assert is_local("::1", "[::1]:8080", {})
    assert is_local("127.0.0.1", "localhost", {"origin": "http://localhost"})
    assert not is_local("192.168.1.9", "127.0.0.1", {"x-forwarded-for": "127.0.0.1"})
    assert not is_local(None, "127.0.0.1", {})
    for header in [
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-real-ip",
        "via",
    ]:
        assert not is_local("127.0.0.1", "127.0.0.1", {header: "203.0.113.7"}), header
    assert not is_local("127.0.0.1", "camera.example.test", {})
    assert not is_local(
        "127.0.0.1", "127.0.0.1", {"origin": "https://other.example.test"}
    )
    assert not is_local("127.0.0.1", "127.0.0.1", {"sec-fetch-site": "cross-site"})
