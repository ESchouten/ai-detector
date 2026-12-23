"""The API as the app uses it."""

import contextlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import CancelledError

import pytest

from aidetector.server.api import openapi

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX programs")

SOURCE = "rtsp://farmer:secret@192.168.1.20/live"


def problem(response, status, code):
    assert (response.status_code, response.json()["code"]) == (status, code), (
        response.text
    )


def add_camera(client, name="Barn", source=SOURCE):
    check = client.post("/api/v1/cameras/checks", json={"source": source})
    assert check.status_code == 200, check.text
    saved = client.post(
        "/api/v1/cameras",
        json={"name": name, "source": source, "check": check.json()["id"]},
    )
    assert saved.status_code == 200, saved.text
    return saved.json()["id"]


def test_this_computer_may_do_everything_and_a_phone_only_pair(local, phone):
    assert local.get("/api/v1/access").json()["device"] == "local"
    assert phone.get("/api/v1/access").json()["device"] == "unpaired"
    problem(phone.get("/api/v1/settings"), 401, "pair_first")
    problem(phone.post("/api/v1/pair", json={"code": "123456"}), 400, "pairing_expired")

    pairing = local.post("/api/v1/devices/pairing").json()
    # The phone finds this computer by name, or by an address on the network.
    assert pairing["addresses"][0] == "aidetector.local"
    code = pairing["code"]
    paired = phone.post("/api/v1/pair", json={"code": code, "name": "Phone"})
    assert paired.status_code == 200
    assert "httponly" in paired.headers["set-cookie"].lower()
    assert phone.get("/api/v1/access").json()["device"] == "paired"
    assert phone.get("/api/v1/settings").status_code == 200
    problem(phone.post("/api/v1/devices/pairing"), 409, "this_computer_only")
    devices = phone.get("/api/v1/devices").json()
    assert [(d["name"], d["this"]) for d in devices] == [("Phone", True)]

    # An app sends its key as a bearer token, and a page elsewhere gets nothing with the cookie.
    key = paired.json()["key"]
    phone.cookies.clear()
    assert (
        phone.get(
            "/api/v1/settings", headers={"Authorization": f"Bearer {key}"}
        ).status_code
        == 200
    )
    phone.cookies.set("ai-detector-device", key)
    problem(
        phone.get("/api/v1/settings", headers={"Sec-Fetch-Site": "cross-site"}),
        401,
        "pair_first",
    )

    assert local.delete(f"/api/v1/devices/{devices[0]['id']}").status_code == 204
    problem(phone.get("/api/v1/settings"), 401, "pair_first")


def test_a_camera_is_saved_once_it_showed_a_picture_and_the_settings_name_it(local):
    problem(
        local.post("/api/v1/cameras", json={"name": "Barn", "source": SOURCE}),
        409,
        "camera_check_again",
    )
    problem(
        local.post(
            "/api/v1/cameras/checks", json={"source": "rtsp://login@192.168.1.20/live"}
        ),
        400,
        "camera_login_refused",
    )
    check = local.post("/api/v1/cameras/checks", json={"source": SOURCE}).json()["id"]
    picture = local.get(f"/api/v1/cameras/checks/{check}/picture.jpg")
    assert picture.headers["content-type"] == "image/jpeg"
    id = local.post(
        "/api/v1/cameras", json={"name": "Barn", "source": SOURCE, "check": check}
    ).json()["id"]
    assert local.get("/api/v1/cameras").json() == [
        {"id": id, "name": "Barn", "source": SOURCE, "onvif": None, "detectors": []}
    ]
    # Another name for the same address needs no new picture.
    assert (
        local.put(
            f"/api/v1/cameras/{id}", json={"name": "Main barn", "source": SOURCE}
        ).status_code
        == 200
    )
    problem(
        local.put("/api/v1/cameras/gone", json={"name": "Yard", "source": SOURCE}),
        409,
        "camera_check_again",
    )
    assert local.get("/api/v1/settings").json()["cameras"][id]["name"] == "Main barn"
    assert local.delete(f"/api/v1/cameras/{id}").status_code == 204
    problem(local.delete(f"/api/v1/cameras/{id}"), 404, "camera_gone")


def test_a_detector_from_a_preset_follows_it_and_monitoring_starts_and_stops(
    local, server
):
    camera = add_camera(local)
    choices = {c["id"]: c for c in local.get("/api/v1/presets/detectors").json()}
    assert choices["cow-catcher"]["kind"] == "cow"
    assert "low-power" in choices["calving-catcher"]["modes"]
    preset = local.get("/api/v1/presets/detectors/cow-catcher").json()
    assert preset["preset"]["id"] == "cow-catcher"
    detector = {
        **preset,
        "name": "Cow Catcher",
        "cameras": {camera: {}},
        "exporters": {"disk": [{}], "telegram": [], "webhook": [], "alarm": False},
    }
    id = local.post("/api/v1/detectors", json=detector).json()["id"]
    saved = local.get("/api/v1/detectors").json()
    assert [(d["id"], d["name"], d["preset"]["id"]) for d in saved] == [
        (id, "Cow Catcher", "cow-catcher")
    ]
    problem(local.get("/api/v1/presets/detectors/none"), 404, "preset_gone")

    assert local.post("/api/v1/runtime/start").json()["monitoring"] is True
    deadline = time.monotonic() + 10
    while local.get("/api/v1/runtime").json()["phase"] != "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    local.post("/api/v1/runtime/stop")
    while local.get("/api/v1/runtime").json()["phase"] != "stopped":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert local.get("/api/v1/runtime").json()["monitoring"] is False


def test_settings_are_replaced_as_a_whole_only_over_what_was_read(local):
    add_camera(local)
    opened = local.get("/api/v1/settings").json()
    changed = json.loads(json.dumps(opened))
    next(iter(changed["cameras"].values()))["name"] = "Edited"
    assert (
        local.put(
            "/api/v1/settings", json={"settings": changed, "opened": opened}
        ).status_code
        == 204
    )
    problem(
        local.put("/api/v1/settings", json={"settings": changed, "opened": opened}),
        409,
        "settings_changed_meanwhile",
    )
    invalid = {**changed, "unknown": True}
    problem(
        local.put(
            "/api/v1/settings",
            json={"settings": invalid, "opened": local.get("/api/v1/settings").json()},
        ),
        400,
        "invalid_settings",
    )


def test_a_backup_holds_the_settings_and_restoring_it_brings_them_back(local, server):
    add_camera(local)
    before = local.get("/api/v1/settings").json()
    backup = local.get("/api/v1/settings/backup")
    assert backup.headers["content-disposition"].startswith(
        'attachment; filename="AI-Detector-settings-'
    )
    assert "config.json" in zipfile.ZipFile(io.BytesIO(backup.content)).namelist()
    id = next(iter(before["cameras"]))
    local.delete(f"/api/v1/cameras/{id}")
    restored = local.post(
        "/api/v1/settings/restore", files={"file": ("backup.zip", backup.content)}
    )
    assert restored.status_code == 204, restored.text
    assert local.get("/api/v1/settings").json()["cameras"] == before["cameras"]
    problem(
        local.post(
            "/api/v1/settings/restore", files={"file": ("other.zip", b"not a zip")}
        ),
        400,
        "not_a_backup",
    )


def test_the_first_language_asked_in_becomes_the_installations(local):
    local.headers["Accept-Language"] = "nl-NL,nl;q=0.9,en;q=0.8"
    add_camera(local)
    assert local.get("/api/v1/settings").json()["language"] == "nl"
    assert (
        local.put("/api/v1/settings/language", json={"language": "de"}).status_code
        == 204
    )
    assert local.get("/api/v1/settings").json()["language"] == "de"
    assert (
        local.put("/api/v1/settings/language", json={"language": "xx"}).status_code
        == 422
    )


METADATA = {
    "timestamp": "2026-09-22T10-00-00.000000",
    "validated": None,
    "confidence": 0.9,
    "confidences": {"cow": 0.9},
    "detections": 1,
    "start": "2026-09-22T10:00:00",
    "end": "2026-09-22T10:00:02",
    "duration": 2,
}


def test_recordings_are_listed_reviewed_shown_and_exported(local, server):
    folder = (
        server.paths.detections / "cow-catcher" / "unvalidated" / METADATA["timestamp"]
    )
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps(METADATA))
    (folder / "video.mp4").write_bytes(b"0123456789")
    address = f"/api/v1/recordings/cow-catcher/unvalidated/{METADATA['timestamp']}"
    page = local.get("/api/v1/recordings", params={"limit": 10}).json()
    assert [(r["category"], r["stage"]) for r in page["items"]] == [
        ("cow-catcher", "unvalidated")
    ]
    reviewed = local.put(f"{address}/review", json={"validated": True}).json()
    assert reviewed["stage"] == "approved"
    assert (
        local.get("/api/v1/recordings", params={"stage": "approved"}).json()["items"][
            0
        ]["review"]["source"]
        == "web"
    )
    video = local.get(f"{address}/video.mp4", headers={"Range": "bytes=2-5"})
    assert (video.status_code, video.content) == (206, b"2345")
    assert local.get(f"{address}/..%2F..%2Fapp.json").status_code == 404
    problem(local.get(f"{address}/notes.txt"), 404, "recording_gone")
    exported = local.get("/api/v1/recordings/export")
    names = zipfile.ZipFile(io.BytesIO(exported.content)).namelist()
    assert any(name.endswith("video.mp4") for name in names)
    assert local.delete(address).status_code == 204
    assert local.get("/api/v1/recordings").json()["items"] == []
    problem(local.get("/api/v1/recordings/export"), 404, "no_recordings")


def test_a_paired_phone_sees_live_pictures_and_an_unpaired_one_is_closed(local, phone):
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect) as closed,
        phone.websocket_connect("ws://192.168.1.5/api/v1/live") as socket,
    ):
        socket.receive_text()
    assert closed.value.code == 4401
    # The test client cancels the session as it leaves, whether it ended or not.
    with (
        contextlib.suppress(CancelledError),
        local.websocket_connect("ws://localhost/api/v1/live") as socket,
    ):
        socket.send_json({"pictures": [], "frames": []})
        status = socket.receive_json()
        assert status["type"] == "status"
        assert status["status"]["phase"] == "stopped"


def test_the_pictures_of_a_camera_come_from_the_detector_that_watches_it(local):
    camera = add_camera(local)
    detector = {"name": "Activity", "cameras": {camera: {}}}
    local.post("/api/v1/detectors", json=detector)
    local.post("/api/v1/runtime/start")
    with (
        contextlib.suppress(CancelledError),
        local.websocket_connect("ws://localhost/api/v1/live") as socket,
    ):
        socket.send_json({"pictures": [camera], "frames": []})
        while True:
            message = socket.receive()
            if message.get("bytes") and message["bytes"] != f"{camera}\n".encode():
                break
        assert message["bytes"] == f"{camera}\npicture of {camera}".encode()
    local.post("/api/v1/runtime/stop")


def test_an_ai_connection_is_tried_by_the_detector_before_it_is_saved(local, server):
    connection = {
        "name": "OpenRouter",
        "model": "openrouter/vision-model",
        "key": "secret",
    }
    assert local.post("/api/v1/connections/test", json=connection).status_code == 204
    problem(
        local.post("/api/v1/connections/test", json={**connection, "model": "away"}),
        503,
        "ai_unreachable",
    )
    problem(
        local.post("/api/v1/connections/test", json={**connection, "model": []}),
        400,
        "invalid_settings",
    )
    # The settings it was given went with the try.
    assert not list(server.paths.data.glob("*.json"))


def test_the_api_describes_itself_for_the_apps_types_and_names_each_model_once(local):
    schema = openapi()
    assert "/api/v1/settings" in schema["paths"]
    assert "RuntimeStatus" in schema["components"]["schemas"]
    # A name the app's types can take as it is.
    assert all(
        name.isidentifier() and "__" not in name
        for name in schema["components"]["schemas"]
    )
    # The running server does not hand it out.
    assert local.get("/openapi.json").status_code == 404
