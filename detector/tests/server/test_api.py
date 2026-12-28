"""The API, as the app uses it."""

import contextlib
import io
import json
import time
import zipfile
from concurrent.futures import CancelledError
from datetime import datetime, timedelta
from typing import get_args

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from aidetector.adapters.ai import Failure
from aidetector.server.api.app import create_app, openapi
from aidetector.server.problems import Code
from aidetector.server.providers import following
from tests.server.fakes import FORMER_GOOGLE_MODELS
from tests.server.test_individuals import id as sighting_id
from tests.server.test_individuals import sighting
from tests.server.test_providers import FARM, TOKEN
from tests.server.test_recordings import record

SOURCE = "rtsp://farmer:secret@192.168.1.20/live"


def ok(response):
    assert response.is_success, response.text
    return response.json() if response.content else None


def problem(response, status, code):
    told = response.json()
    assert (response.status_code, told.get("code")) == (status, code), told
    return told["params"]


def add_camera(app, name="Barn", source=SOURCE):
    check = ok(app.post("/cameras/checks", json={"source": source}))
    camera = {"name": name, "source": source, "check": check["id"]}
    return ok(app.post("/cameras", json=camera))["id"]


def add_detector(app, camera, preset="cow-catcher", **more):
    choice = {"preset": {"id": preset}, "cameras": {camera: {}}, **more}
    return ok(app.post("/detectors", json=choice))["id"]


def gets_ready(installation, *cameras):
    """The detector that is started tells that it is ready, and watches these
    cameras."""
    at = datetime.now().astimezone().isoformat()
    told = [{"event": "ready", "at": at}] + [
        {"event": event, "at": at, "camera": camera, "detector": "detector-1"}
        for camera in cameras
        for event in ("frame", "inference")
    ]
    options = installation.paths.data / "fixture-options.json"
    options.write_text(json.dumps({"status": told}))


def until(condition, seconds=10):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "it did not happen"
        time.sleep(0.05)


# ---- who asks ---------------------------------------------------------------------------


def test_another_device_pairs_with_a_code_of_this_computer(local, phone):
    assert ok(local.get("/access"))["device"] == "local"
    assert ok(phone.get("/access"))["device"] == "unpaired"
    problem(phone.get("/snapshot"), 401, "pair_first")
    problem(phone.post("/pair", json={"code": "123456"}), 400, "pairing_expired")

    pairing = ok(local.post("/devices/pairing"))
    assert pairing["addresses"][0] == "http://aidetector.local"
    paired = phone.post("/pair", json={"code": pairing["code"], "name": "Phone"})
    assert "httponly" in paired.headers["set-cookie"].lower()
    assert ok(phone.get("/access"))["device"] == "paired"
    ok(phone.get("/snapshot"))
    problem(phone.post("/devices/pairing"), 403, "this_computer_only")
    [device] = ok(phone.get("/devices"))
    assert (device["name"], device["this"]) == ("Phone", True)

    ok(local.delete(f"/devices/{device['id']}"))
    problem(phone.get("/snapshot"), 401, "pair_first")


def test_an_app_sends_its_key_and_a_page_elsewhere_gets_nothing_with_the_cookie(
    local, phone
):
    code = ok(local.post("/devices/pairing"))["code"]
    key = ok(phone.post("/pair", json={"code": code}))["key"]
    elsewhere = phone.get("/snapshot", headers={"Sec-Fetch-Site": "cross-site"})
    problem(elsewhere, 401, "pair_first")
    phone.cookies.clear()
    ok(phone.get("/snapshot", headers={"Authorization": f"Bearer {key}"}))
    wrong = phone.get("/snapshot", headers={"Authorization": "Bearer other"})
    problem(wrong, 401, "pair_first")


# ---- cameras ----------------------------------------------------------------------------


def test_a_camera_is_saved_once_it_showed_a_picture(local):
    camera = {"name": "Barn", "source": SOURCE}
    problem(local.post("/cameras", json=camera), 409, "camera_check_again")
    refused = local.post(
        "/cameras/checks", json={"source": "rtsp://login@192.168.1.20/live"}
    )
    problem(refused, 400, "camera_login_refused")

    check = ok(local.post("/cameras/checks", json={"source": SOURCE}))["id"]
    picture = local.get(f"/cameras/checks/{check}/picture.jpg")
    assert picture.headers["content-type"] == "image/jpeg"
    problem(local.get("/cameras/checks/none/picture.jpg"), 404, "camera_check_gone")
    added = ok(local.post("/cameras", json={**camera, "check": check}))
    id = added["id"]
    assert added["snapshot"]["cameras"] == [
        {"id": id, "name": "Barn", "source": SOURCE, "onvif": None, "detectors": []}
    ]

    renamed = ok(local.put(f"/cameras/{id}", json={**camera, "name": "Yard"}))
    assert renamed["snapshot"]["cameras"][0]["name"] == "Yard"
    moved = {**camera, "source": "rtsp://192.168.1.21/live"}
    problem(local.put(f"/cameras/{id}", json=moved), 409, "camera_check_again")

    assert ok(local.delete(f"/cameras/{id}"))["snapshot"]["cameras"] == []
    problem(local.delete(f"/cameras/{id}"), 404, "camera_gone")


def test_a_stream_address_is_taken_as_it_is_with_the_login_beside_it(local):
    login = {"address": "rtsp://192.168.1.20/live", "username": "farmer"}
    stream = ok(local.post("/cameras/connect", json={**login, "password": "p@ss"}))
    assert stream == {
        "source": "rtsp://farmer:p%40ss@192.168.1.20/live",
        "channels": [],
        "onvif": None,
    }


def test_the_history_of_a_camera_has_when_it_was_watched_and_what_was_recorded(
    local, installation
):
    camera = add_camera(local)
    now = datetime.now().astimezone()
    then = now - timedelta(hours=2)
    installation.history.sample({camera: "watched"}, then)
    installation.history.sample({camera: "offline"}, now - timedelta(hours=1))
    installation.history.sample({camera: "offline"}, now)
    record(
        installation.paths.detections,
        timestamp=then.strftime("%Y-%m-%dT%H-%M-%S.%f"),
        camera=camera,
        start=then.replace(tzinfo=None).isoformat(),
    )
    history = ok(local.get("/cameras/history", params={"hours": 24}))
    [its] = history["cameras"].values()
    assert [stretch["state"] for stretch in its["watched"]] == ["watched", "offline"]
    [moment] = its["recordings"]
    assert (moment["category"], moment["stage"]) == ("cow", "approved")
    assert ok(local.get(f"/recordings/{moment['recording']}"))["camera"] == camera


# ---- detectors --------------------------------------------------------------------------


def test_a_detector_is_made_from_a_preset_named_after_it_and_watches(
    local, installation
):
    gets_ready(installation)
    camera = add_camera(local)
    presets = {
        preset["id"]: preset
        for preset in ok(local.get("/snapshot"))["detector_presets"]
    }
    assert presets["cow-catcher"]["name"] == "Heat"
    assert presets["cow-catcher"]["kind"] == "cow"
    [lighter] = presets["calving-catcher"]["modes"]
    assert lighter == {"id": "low-power", "name": "Low Power", "about": None}
    [trial] = presets["cow-catcher"]["modes"]
    assert (trial["id"], trial["name"]) == ("two-cows", "Two cows")
    assert "hides the other" in trial["about"]
    assert presets["cow-catcher"]["asks"] is True
    assert presets["calving-catcher"]["asks"] is False

    id = add_detector(local, camera)
    [detector] = ok(local.get("/snapshot"))["detectors"]
    assert (detector["name"], detector["kind"], detector["asks"]) == (
        "Heat",
        "cow",
        True,
    )
    assert detector["preset"] == {
        "id": "cow-catcher",
        "mode": None,
        "auto_update": True,
    }
    area = [[0, 0], [1, 0], [1, 1]]
    change = {
        "name": "Mounting",
        "preset": detector["preset"],
        "cameras": {camera: {"area": area}},
    }
    [changed] = ok(local.put(f"/detectors/{id}", json=change))["snapshot"]["detectors"]
    assert (changed["name"], changed["cameras"][camera]["area"]) == ("Mounting", area)

    # What is changed as text stays when it is saved, until a person undoes it.
    opened = ok(local.get("/settings"))
    own = json.loads(json.dumps(opened))
    own["detectors"][id]["yolo"]["confidence"] = 0.8
    ok(local.put("/settings", json={"settings": own, "opened": opened}))
    [kept] = ok(local.put(f"/detectors/{id}", json=change))["snapshot"]["detectors"]
    assert (kept["preset"], kept["changed"]) == (change["preset"], ["yolo.confidence"])
    undo = {**change, "undo_changes": True}
    [undone] = ok(local.put(f"/detectors/{id}", json=undo))["snapshot"]["detectors"]
    assert undone == changed
    assert ok(local.get("/settings")) == opened

    unknown = {"preset": {"id": "none"}, "cameras": {camera: {}}}
    problem(local.post("/detectors", json=unknown), 404, "preset_gone")

    assert ok(local.post("/monitoring/start"))["on"] is True
    until(lambda: ok(local.get("/monitoring"))["state"] == "connecting")
    assert "Camera rtsp://***:***@camera.local" in local.get("/log").text
    ok(local.post("/monitoring/stop"))
    until(lambda: ok(local.get("/monitoring"))["state"] == "paused")
    assert ok(local.delete(f"/detectors/{id}"))["snapshot"]["detectors"] == []


def test_a_preset_whose_model_cannot_be_had_is_not_taken(local, outside):
    camera = add_camera(local)
    outside.replies["github.com"] = lambda request: httpx.Response(404)
    choice = {"preset": {"id": "cow-catcher"}, "cameras": {camera: {}}}
    problem(local.post("/detectors", json=choice), 503, "model_unavailable")
    task = {"kind": "cow", "preset": "cow-catcher", "cameras": [camera]}
    problem(local.put("/tasks", json=[task]), 503, "model_unavailable")
    assert ok(local.get("/snapshot"))["detectors"] == []


def test_the_detector_starts_again_with_settings_that_matter_to_it(local, installation):
    gets_ready(installation)
    camera = add_camera(local)
    add_detector(local, camera)
    ok(local.post("/monitoring/start"))
    starts = installation.paths.data / "starts.txt"
    until(starts.exists)
    until(lambda: ok(local.get("/monitoring"))["state"] == "connecting")

    ok(local.put(f"/cameras/{camera}", json={"name": "Yard", "source": SOURCE}))
    ok(local.put("/language", json={"language": "nl"}))
    # The words of its alerts are told while it runs.
    until(lambda: "Klopt deze detectie?" in local.get("/log").text)
    assert starts.read_text().count("started") == 1
    ok(local.put("/heartbeat", json={"url": "https://health.example/ping"}))
    until(lambda: starts.read_text().count("started") == 2)
    ok(local.delete(f"/cameras/{camera}"))
    until(lambda: ok(local.get("/monitoring"))["on"] is False)


def test_setup_asks_per_camera_what_to_look_for_in_the_words_of_the_kind(local):
    barn = add_camera(local)
    yard = add_camera(local, "Yard", "rtsp://192.168.1.21/live")
    local.headers["Accept-Language"] = "nl-NL,nl;q=0.9,en;q=0.8"
    snapshot = ok(local.get("/snapshot"))
    assert (snapshot["language"], snapshot["chosen"]) == ("nl", False)
    [cow] = snapshot["kinds"]
    words = (cow["one"], cow["a"], cow["many"], cow["place"])
    assert words == ("koe", "een koe", "koeien", "De stal")
    assert cow["tag"].startswith("M")
    assert cow["recognition"] is None
    heat, calving, anything = snapshot["tasks"]
    assert heat == {"kind": "cow", "preset": "cow-catcher", "cameras": []}
    assert calving["preset"] == "calving-catcher"
    # What has nothing to do with cows is for any place with a camera.
    assert (anything["kind"], anything["preset"]) == (None, "general")
    names = {preset["id"]: preset["name"] for preset in snapshot["detector_presets"]}
    assert names["calving-catcher"] == "Afkalven"
    assert names["general"] == "Mensen, dieren en meer"

    choice = [
        {**heat, "cameras": [barn, yard]},
        calving,
        {**anything, "cameras": [yard]},
    ]
    snapshot = ok(local.put("/tasks", json=choice))["snapshot"]
    chosen = [task["cameras"] for task in snapshot["tasks"]]
    assert chosen == [[barn, yard], [], [yard]]
    called = [detector["name"] for detector in snapshot["detectors"]]
    assert called == ["Tochtigheid", "Mensen, dieren en meer"]


def test_a_camera_is_asked_to_recognise_them_once_a_person_turned_that_on(local):
    barn, yard = add_camera(local), add_camera(local, "Yard", "rtsp://10.0.0.2/live")
    recognise = {"kind": "cow", "preset": None, "cameras": [barn]}
    problem(local.put("/tasks", json=[recognise]), 404, "kind_gone")
    on = {"preset": {"id": "cow"}, "cameras": {yard: {}}}
    snapshot = ok(local.put("/recognition", json=on))["snapshot"]
    assert {**recognise, "cameras": [yard]} in snapshot["tasks"]
    snapshot = ok(local.put("/tasks", json=[recognise]))["snapshot"]
    assert snapshot["kinds"][0]["recognition"]["recognises"] is True
    assert snapshot["kinds"][0]["recognition"]["cameras"] == [barn]
    [brought] = snapshot["detectors"]
    problem(local.delete(f"/detectors/{brought['id']}"), 409, "detector_of_identities")
    nowhere = {**recognise, "cameras": []}
    snapshot = ok(local.put("/tasks", json=[nowhere]))["snapshot"]
    assert snapshot["kinds"][0]["recognition"] is None
    assert nowhere not in snapshot["tasks"]


def test_what_a_detector_can_look_for_is_told_in_words_and_chosen(local):
    camera = add_camera(local)
    snapshot = ok(local.get("/snapshot"))
    presets = {preset["id"]: preset for preset in snapshot["detector_presets"]}
    tail, bag = presets["calving-catcher"]["classes"][:2]
    assert tail == {"id": "tail_up", "name": "Raised tail", "on": False, "hint": True}
    assert bag == {"id": "waterbag", "name": "Water bag", "on": True, "hint": False}
    assert presets["cow-catcher"]["classes"] == []
    choice = {"preset": {"id": "calving-catcher"}, "cameras": {camera: {}}}
    new = {**choice, "classes_off": ["calf"]}
    [detector] = ok(local.post("/detectors", json=new))["snapshot"]["detectors"]
    off = [each["name"] for each in detector["classes"] if not each["on"]]
    assert off == ["Calf"]


# ---- who is told ------------------------------------------------------------------------


def test_a_chat_is_saved_once_its_test_message_was_seen_and_a_detector_alerts_it(
    local,
):
    detector = add_detector(local, add_camera(local))
    chat = {"name": "Farmer", "token": "1:a", "chat": "123"}
    new = {"recipient": chat, "detectors": [detector]}
    problem(local.post("/recipients", json=new), 400, "confirm_test_alert")
    added = ok(local.post("/recipients", json={**new, "received": True}))
    id, snapshot = added["id"], added["snapshot"]
    assert snapshot["recipients"] == [{"id": id, **chat, "quiet": None}]
    assert snapshot["detectors"][0]["recipients"] == [id]
    quiet = {"start": "22:00", "end": "06:00"}
    changed = ok(
        local.put(f"/recipients/{id}", json={"recipient": {**chat, "quiet": quiet}})
    )["snapshot"]
    assert changed["recipients"][0]["quiet"] == quiet
    assert changed["detectors"][0]["recipients"] == [id]
    left = ok(local.delete(f"/recipients/{id}"))["snapshot"]
    assert left["recipients"] == left["detectors"][0]["recipients"] == []


def test_the_alarm_is_heard_on_a_phone_before_detectors_ring_it(local, outside):
    detector = add_detector(local, add_camera(local))
    new = ok(local.post("/alarm/topic"))
    assert new["topic"] in new["link"]
    alarm = {"topic": new["topic"], "outages": True}
    ok(local.post("/alarm/test", json=alarm))
    [rung] = outside.to("ntfy.sh")
    assert rung.url.path == f"/{new['topic']}" and rung.headers["priority"] == "urgent"
    change = {"alarm": alarm, "detectors": [detector]}
    snapshot = ok(local.put("/alarm", json=change))["snapshot"]
    assert snapshot["alarm"] == {**alarm, "link": new["link"]}
    assert snapshot["detectors"][0]["alarm"] is True
    snapshot = ok(local.delete("/alarm"))["snapshot"]
    assert snapshot["alarm"] is None and snapshot["detectors"][0]["alarm"] is False


def test_an_ai_is_tried_by_the_detector_and_then_asked_by_those_that_waited_for_one(
    local, installation
):
    add_detector(local, add_camera(local))
    connection = {"name": "Gemini", "model": ["gemini/flash"], "key": "secret"}
    ok(local.post("/connections/test", json=connection))
    away = {**connection, "model": ["away"]}
    problem(local.post("/connections/test", json=away), 503, "ai_unreachable")
    added = ok(local.post("/connections", json=connection))
    [saved] = added["snapshot"]["connections"]
    assert (saved["id"], saved["model"]) == (added["id"], ["gemini/flash"])
    assert added["snapshot"]["detectors"][0]["connection"] == added["id"]
    left = ok(local.delete(f"/connections/{added['id']}"))["snapshot"]
    assert left["connections"] == [] and left["detectors"][0]["connection"] is None


def test_a_connection_goes_along_with_newer_models_of_google_unless_others_were_chosen(
    installation, request
):
    google = {"name": "Google Gemini", "key": "secret", "model": FORMER_GOOGLE_MODELS}
    own = {"name": "Mine", "key": "secret", "model": FORMER_GOOGLE_MODELS[:-1]}
    config = installation.paths.config
    connections = {"google": google, "own": own}
    config.write_text(json.dumps({"cameras": {}, "ai_connections": connections}))
    snapshot = ok(request.getfixturevalue("local").get("/snapshot"))
    newest = snapshot["google_models"]
    assert [each["model"] for each in snapshot["connections"]] == [newest, own["model"]]
    # The detector reads them from the file.
    saved = json.loads(config.read_text())["ai_connections"]
    assert saved == {"google": {**google, "model": newest}, "own": own}


def test_the_app_has_words_for_every_way_an_ai_can_fail():
    codes = get_args(Code)
    assert [f for f in Failure if f"ai_{f.name.lower()}" not in codes] == []


# ---- recognising ------------------------------------------------------------------------


@pytest.fixture
def farm(local, outside):
    """Recognises cows on a camera, with Agrigate connected."""

    def agrigate(request):
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": "unauthorized"})
        found = FARM.get(request.url.path)
        return httpx.Response(200, json=found) if found else httpx.Response(404)

    outside.replies["farm"] = agrigate
    camera = add_camera(local)
    on = {"preset": {"id": "cow"}, "cameras": {camera: {}}}
    ok(local.put("/recognition", json=on))
    ok(local.put("/agrigate", json={"url": "http://farm", "token": TOKEN}))
    return camera


def test_how_a_kind_is_recognised_can_be_changed_and_stopped(local):
    camera = add_camera(local)
    preset = {"id": "cow", "mode": None, "auto_update": False}
    change = {"preset": preset, "cameras": {camera: {}}}
    [cow] = ok(local.put("/recognition", json=change))["snapshot"]["kinds"]
    assert cow["recognition"]["preset"] == preset
    assert cow["recognition"]["cameras"] == [camera]
    assert cow["recognition"]["reading"] == []
    reading = ok(local.put("/recognition/cow/reading", json={"cameras": [camera]}))
    assert reading["snapshot"]["kinds"][0]["recognition"]["reading"] == [camera]
    [cow] = ok(local.delete("/recognition/cow"))["snapshot"]["kinds"]
    assert cow["recognition"] is None
    gone = local.put("/recognition/cow/reading", json={"cameras": []})
    problem(gone, 404, "kind_gone")


def test_agrigate_says_who_is_at_its_places_and_what_it_knows_of_a_cow(local, farm):
    state = ok(local.get("/agrigate"))
    assert state["trouble"] is None
    robot, *_ = state["places"]
    assert (robot["name"], robot["last"]["name"]) == ("Robot 2", "73")
    assert state["upstreams"][0] == {
        "name": "Lely T4C",
        "connected": False,
        "fault": "refused",
        "said": "/t4capi/login/secure: HTTP 401",
    }
    mark = {"place": "Robot 2", "camera": farm, "exit": [0.2, 0.8]}
    ok(local.put("/agrigate/places", json=mark))
    robot, *_ = ok(local.get("/agrigate"))["places"]
    exit = {"at": [0.2, 0.8], "marked": True, "let_out": 0, "named": None}
    assert robot["cameras"] == {farm: exit}
    ok(local.put("/agrigate/places", json={**mark, "exit": "auto"}))
    robot, *_ = ok(local.get("/agrigate"))["places"]
    assert robot["cameras"][farm] == {**exit, "at": None, "marked": False}

    assert robot["kind"] == "Milking robot"

    local.headers["Accept-Language"] = "nl"
    known = ok(local.get("/individuals/cow/facts/73"))
    assert known["facts"][0] == {"name": "Naam", "value": "JANNA 4"}
    assert known["since"] == "Sinds afkalven"
    assert known["moments"][0] == {"name": "Laatst gekalfd", "on": "2026-11-12"}
    nothing = {"facts": [], "moments": [], "since": None}
    assert ok(local.get("/individuals/cow/facts/999")) == nothing
    assert ok(local.get("/individuals/goat/facts/73")) == nothing

    ok(local.put("/agrigate", json={"url": "http://farm", "token": "old"}))
    state = ok(local.get("/agrigate"))
    assert (state["trouble"], state["upstreams"]) == ("token", [])
    # A place that is marked stays, to see that it no longer works.
    [robot] = state["places"]
    assert (robot["name"], robot["kind"]) == ("Robot 2", None)
    assert ok(local.delete("/agrigate"))["snapshot"]["agrigate"] is None


def test_who_watches_hears_that_agrigate_lost_a_connection(
    local, farm, installation, monkeypatch
):
    monkeypatch.setattr(following, "LOOK_EVERY", 0.01)
    gets_ready(installation, farm)
    ok(local.post("/monitoring/start"))
    until(lambda: ok(local.get("/monitoring"))["state"] == "degraded")
    lost = {"name": "Lely T4C", "refused": True}
    assert ok(local.get("/monitoring"))["out_of_reach"] == [lost]
    ok(local.post("/monitoring/stop"))
    until(lambda: ok(local.get("/monitoring"))["state"] == "paused")
    assert ok(local.get("/monitoring"))["out_of_reach"] == []


def test_the_floor_that_cameras_share_shows_with_its_picture_and_exits(
    local, farm, installation
):
    other = add_camera(local, "Yard", "rtsp://192.168.1.21/live")
    mark = {"place": "Robot 2", "camera": farm, "exit": [0.2, 0.8]}
    ok(local.put("/agrigate/places", json=mark))
    assert ok(local.get("/maps")) == []
    angles = ("focal", "bend", "tilt", "roll", "height", "x", "y", "turn")
    view = dict.fromkeys(angles, 1.0)
    floor = {"width": 9.0, "height": 6.0, "size": 2.4, "level": 1.1, "places": 80}
    maps = {farm: {**floor, "cameras": {farm: view, other: view, "gone": view}}}
    folder = installation.individuals.of("cow").directory
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "maps.json").write_text(json.dumps({"version": 1, "maps": maps}))
    (folder / f"map-{farm}.webp").write_bytes(b"picture")
    [shown] = ok(local.get("/maps"))
    robot = [{"name": "Robot 2", "at": [0.2, 0.8]}]
    assert shown["cameras"] == {
        farm: {"view": view, "exits": robot},
        other: {"view": view, "exits": []},
    }
    picture = local.get(f"/maps/cow/{shown['picture']}")
    assert picture.headers["content-type"] == "image/webp"
    assert picture.content == b"picture"
    problem(local.get("/maps/cow/maps.json"), 404, "map_gone")


def test_individuals_are_named_thrown_away_and_removed(local, installation):
    folder = installation.individuals.of("cow")
    first, second = map(sighting_id, "12")
    for id in (first, second):
        sighting(folder, id, "2026-12-01T12:00:00")
    naming = {"sightings": [first], "name": " Bella "}
    assert ok(local.post("/individuals/cow/name", json=naming)) == {"name": "Bella"}
    assert ok(local.get("/individuals/cow/names")) == ["Bella"]
    again = {"sightings": [second], "name": "bella"}
    assert ok(local.post("/individuals/cow/name", json=again)) == {"name": "Bella"}
    [bella] = ok(local.get("/individuals/cow"))["individuals"]
    assert set(bella["sightings"]) == {first, second}
    assert ok(local.get(f"/individuals/cow/sightings/{first}"))["name"] == "Bella"
    picture = local.get(f"/individuals/cow/sightings/{first}/crop-1.jpg")
    assert picture.headers["content-type"] == "image/jpeg"

    assert ok(local.get("/named-pictures/count")) == {"pictures": 2}
    files = zipfile.ZipFile(io.BytesIO(local.get("/named-pictures").content))
    assert "manifest.json" in files.namelist()
    ok(local.post("/individuals/cow/unname", json={"sightings": [second]}))
    ok(local.post("/individuals/cow/remove", json={"name": "Bella"}))
    assert ok(local.get("/individuals/cow"))["individuals"] == []
    problem(local.get("/named-pictures"), 404, "nobody_named")
    problem(local.get("/individuals/No%20kind"), 404, "kind_gone")


# ---- the app for browsers ---------------------------------------------------------------


def test_a_browser_gets_the_app_compressed_and_asks_whether_it_changed(
    installation, tmp_path, monkeypatch
):
    built = tmp_path / "built"
    built.mkdir()
    (built / "index.html").write_text("<p>AI Detector</p>" * 100)
    monkeypatch.setenv("AIDETECTOR_APP", str(built))
    with TestClient(create_app(installation), "http://localhost") as browser:
        page = browser.get("/")
        assert page.text == "<p>AI Detector</p>" * 100
        assert page.headers["content-encoding"] == "gzip"
        assert page.headers["cache-control"] == "no-cache"
        known = {"If-None-Match": page.headers["etag"]}
        assert browser.get("/", headers=known).status_code == 304


# ---- recordings -------------------------------------------------------------------------


def test_recordings_are_looked_through_reviewed_and_saved(local, installation):
    event = record(installation.paths.detections, folder="unvalidated")
    (event / "video.mp4").write_bytes(b"0123456789")
    (event / "notes.txt").write_text("not for the app")
    [recording] = ok(local.get("/recordings", params={"limit": 10}))["items"]
    at = f"/recordings/{recording['id']}"
    assert (recording["category"], recording["stage"]) == ("cow", "unvalidated")
    assert "video.mp4" in recording["media"]
    assert "notes.txt" not in recording["media"]
    assert ok(local.put(f"{at}/review", json={"right": True}))["stage"] == "approved"
    [approved] = ok(local.get("/recordings", params={"stage": "approved"}))["items"]
    assert approved["review"]["source"] == "web"
    part = local.get(f"{at}/media/video.mp4", headers={"Range": "bytes=2-5"})
    assert (part.status_code, part.content) == (206, b"2345")
    problem(local.get(f"{at}/media/notes.txt"), 404, "recording_gone")
    problem(local.get("/recordings/cow/approved/..%2F..%2F.."), 404, "recording_gone")
    files = zipfile.ZipFile(io.BytesIO(local.get("/recordings/export").content))
    assert any(name.endswith("video.mp4") for name in files.namelist())
    ok(local.delete(at))
    assert ok(local.get("/recordings"))["items"] == []
    problem(local.get("/recordings/export"), 404, "no_recordings")


def test_a_category_says_which_detectors_record_in_it(local, installation):
    add_detector(local, add_camera(local))
    [disk] = installation.settings.detectors["detector-1"].exporters.disk
    record(installation.paths.detections, category=disk.directory)
    record(installation.paths.detections, category="Old things")
    categories = ok(local.get("/recordings/categories"))
    assert {each["id"]: each["detectors"] for each in categories} == {
        disk.directory: ["detector-1"],
        "Old things": [],
    }


def test_old_recordings_go_as_a_person_agreed_and_models_while_the_detector_is_off(
    local, installation
):
    detections = installation.paths.detections
    record(detections, timestamp="2026-01-01T10-00-00.000000")
    recent = datetime.now().strftime("%Y-%m-%dT%H-%M-%S.%f")
    record(detections, timestamp=recent)
    assert ok(local.get("/storage"))["free"] > 0
    used = ok(local.get("/storage/used"))
    assert used["recordings"] > 0 and used["models"] == 0

    day = "2026-02-01"
    old = ok(local.get("/storage/recordings", params={"day": day}))
    assert old["count"] == 1
    other = {"before": day, "agreed": "something else"}
    removal = local.post("/storage/recordings/remove", json=other)
    problem(removal, 409, "recordings_changed")
    agreed = {"before": day, "agreed": old["agreed"]}
    assert ok(local.post("/storage/recordings/remove", json=agreed))["count"] == 0
    [left] = ok(local.get("/recordings"))["items"]
    assert left["timestamp"] == recent
    tomorrow = (datetime.now() + timedelta(days=1)).date().isoformat()
    future = local.get("/storage/recordings", params={"day": tomorrow})
    problem(future, 400, "date_in_future")

    (installation.paths.models / "prepared").mkdir(parents=True)
    ok(local.post("/storage/models/clear"))
    assert not (installation.paths.models / "prepared").exists()


# ---- the settings as a whole ------------------------------------------------------------


def test_all_settings_are_edited_as_text_over_what_was_opened(local):
    add_camera(local)
    opened = ok(local.get("/settings"))
    edited = json.loads(json.dumps(opened))
    next(iter(edited["cameras"].values()))["name"] = "Edited"
    change = {"settings": edited, "opened": opened}
    assert ok(local.put("/settings", json=change))["snapshot"]["cameras"][0][
        "name"
    ] == ("Edited")
    problem(local.put("/settings", json=change), 409, "settings_changed_meanwhile")
    wrong = {"settings": {**edited, "unknown": True}, "opened": edited}
    detail = problem(local.put("/settings", json=wrong), 400, "invalid_settings")
    assert "unknown" in detail["detail"]


def test_a_backup_brings_the_settings_back(local):
    add_camera(local)
    before = ok(local.get("/settings"))
    backup = local.get("/settings/backup")
    name = f"AI-Detector-settings-{datetime.now().date().isoformat()}.zip"
    assert name in backup.headers["content-disposition"]
    ok(local.delete(f"/cameras/{next(iter(before['cameras']))}"))
    ok(local.post("/settings/restore", files={"file": ("a.zip", backup.content)}))
    assert ok(local.get("/settings")) == before
    other = local.post("/settings/restore", files={"file": ("a.zip", b"a picture")})
    problem(other, 400, "not_a_backup")


def test_damaged_settings_are_told_and_the_last_valid_ones_brought_back(
    local, installation
):
    assert ok(local.get("/settings/recovery")) == {"possible": False}
    problem(local.post("/settings/recover"), 404, "no_valid_settings")
    add_camera(local)
    installation.paths.config.write_text("{damaged")
    told = problem(local.get("/snapshot"), 400, "settings_damaged")
    assert told == {"file": str(installation.paths.config)}
    installation.paths.config.write_text('{"cameras": 5}')
    told = problem(local.get("/snapshot"), 400, "settings_damaged")
    assert told["file"] == str(installation.paths.config)
    assert "cameras" in told["detail"]
    assert ok(local.get("/settings/recovery")) == {"possible": True}
    recovered = ok(local.post("/settings/recover"))["snapshot"]
    assert [camera["name"] for camera in recovered["cameras"]] == ["Barn"]


def test_the_language_is_of_everyone_once_a_person_chose_it(local):
    local.headers["Accept-Language"] = "nl"
    snapshot = ok(local.put("/language", json={"language": "de"}))["snapshot"]
    assert (snapshot["language"], snapshot["chosen"]) == ("de", True)
    assert snapshot["kinds"][0]["one"] == "Kuh"
    assert local.put("/language", json={"language": "xx"}).status_code == 422


def test_a_heartbeat_keeps_its_interval_at_another_address(local):
    def called(url):
        change = local.put("/heartbeat", json={"url": url})
        return ok(change)["snapshot"]["heartbeat"]

    first, second = "https://health.example/ping", "https://health.example/other"
    assert called(first) == {"url": first, "interval": 60}
    settings = ok(local.get("/settings"))
    often = {**settings, "health": {**settings["health"], "interval": 20}}
    ok(local.put("/settings", json={"settings": often, "opened": settings}))
    assert called(second) == {"url": second, "interval": 20}
    assert ok(local.delete("/heartbeat"))["snapshot"]["heartbeat"] is None


def test_diagnostics_are_saved_without_the_login_of_a_camera(local):
    add_camera(local)
    files = zipfile.ZipFile(io.BytesIO(local.get("/diagnostics").content))
    assert b"secret" not in files.read("settings/config.json")
    assert json.loads(files.read("system.json"))["runtime"]["state"] == "paused"


# ---- what changes by itself -------------------------------------------------------------


@contextlib.contextmanager
def live(app, host="localhost"):
    # The test client cancels the session as it leaves, whether it ended or not.
    with (
        contextlib.suppress(CancelledError),
        app.websocket_connect(f"ws://{host}/api/v1/live") as socket,
    ):
        yield socket


class Heard:
    """What came of each type, in order."""

    def __init__(self, socket):
        self.socket = socket
        self.waiting = []

    def next(self, type):
        while True:
            for told in self.waiting:
                if told["type"] == type:
                    self.waiting.remove(told)
                    return told
            came = self.socket.receive()
            picture = {"type": "picture", "bytes": came.get("bytes")}
            self.waiting.append(json.loads(came["text"]) if "text" in came else picture)


def test_an_unpaired_phone_sees_nothing_live(phone):
    with (
        pytest.raises(WebSocketDisconnect) as closed,
        phone.websocket_connect("ws://192.168.1.5/api/v1/live") as socket,
    ):
        socket.receive_text()
    assert closed.value.code == 4401


def test_an_app_is_told_how_it_goes_and_when_something_changed(local, installation):
    with live(local) as socket:
        heard = Heard(socket)
        assert heard.next("status")["status"]["state"] == "paused"
        before = heard.next("changed")["revisions"]
        add_camera(local)
        after = heard.next("changed")["revisions"]
        assert after["settings"] != before["settings"]
        assert after["recordings"] == before["recordings"]
        record(installation.paths.detections)
        last = heard.next("changed")["revisions"]
        assert last["recordings"] != after["recordings"]


def test_the_pictures_of_a_camera_come_from_the_detector_that_watches_it(local):
    camera = add_camera(local)
    add_detector(local, camera)
    ok(local.post("/monitoring/start"))
    with live(local) as socket:
        heard = Heard(socket)
        socket.send_text("not understood")
        socket.send_json({"pictures": [camera], "frames": []})
        nothing = f"{camera}\n".encode()
        while (picture := heard.next("picture")["bytes"]) == nothing:
            pass
        assert picture == nothing + f"picture of {camera}".encode()


def test_the_api_describes_itself_for_the_types_of_the_app(local):
    schemas = openapi()["components"]["schemas"]
    assert {"Snapshot", "Status", "Recording"} <= schemas.keys()
    # Each name once, so that the app's types can have it.
    assert not [name for name in schemas if "__" in name]
    assert local.get("http://localhost/openapi.json").status_code == 404
