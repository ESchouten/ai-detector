"""Alerts on the phones that have the app."""

import asyncio
import base64
import json
import os
from datetime import date, datetime
from io import BytesIO

import http_ece
import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient
from PIL import Image
from py_vapid import Vapid02, b64urlencode

from aidetector.contract.messages import Alert, AlertClip
from aidetector.server.access import Access
from aidetector.server.monitoring.supervisor import while_running
from aidetector.server.notes import Notes, Subscription
from aidetector.server.phones import Phones
from aidetector.server.push import Push
from tests.server.test_api import add_camera, add_detector, ok, problem, until
from tests.server.test_matters import Farm

SERVICE = "push.example"


class Phone:
    """A phone with the app, and the push service that brings it its messages."""

    def __init__(self, outside, name="Kim"):
        self.name = name
        self.address = f"https://{SERVICE}/send/{name}"
        self.key, self.secret = ec.generate_private_key(ec.SECP256R1()), os.urandom(16)
        self.answer = 201
        self.received: list[tuple[dict, bytes]] = []
        self.requests: list[httpx.Request] = []
        others = outside.replies.get(SERVICE)
        outside.replies[SERVICE] = lambda request: (
            self._receive(request)
            if str(request.url) == self.address
            else others(request)
        )

    @property
    def subscription(self):
        point = self.key.public_key().public_bytes(
            Encoding.X962, PublicFormat.UncompressedPoint
        )
        return {
            "endpoint": self.address,
            "p256dh": b64urlencode(point),
            "auth": b64urlencode(self.secret),
        }

    def _receive(self, request):
        self.requests.append(request)
        if self.answer == 201:
            body = request.read()
            assert len(body) <= 4096
            message = http_ece.decrypt(
                body, private_key=self.key, auth_secret=self.secret
            )
            told, _, content = message.partition(b"\n")
            self.received.append((json.loads(told), content))
        return httpx.Response(self.answer)

    def told(self, kind):
        return [told for told, _ in self.received if told["type"] == kind]


@pytest.fixture
def farm(local, installation):
    return Farm(local, installation, add_camera(local))


@pytest.fixture
def connected(app, local):
    """Pairs a phone, and gives the app on it."""

    def connect(phone, language="en"):
        at = "http://192.168.1.5:8070/api/v1"
        headers = {"Accept-Language": language}
        client = TestClient(app, at, client=("192.168.1.9", 50000), headers=headers)
        code = ok(local.post("/devices/pairing"))["code"]
        ok(client.post("/pair", json={"code": code, "name": phone.name}))
        return client

    return connect


def jpeg(width=1280, height=720):
    picture = Image.effect_noise((width // 8, height // 8), 60).convert("RGB")
    picture.resize((width, height)).save(file := BytesIO(), "JPEG")
    return file.getvalue()


def happens(farm, *cows, event="a" * 32, **more):
    """The detector tells of an event of now, that is not recorded yet."""
    at = datetime.now().isoformat(timespec="seconds")
    individuals = [
        {
            "track": number,
            "kind": "cow",
            "label": "cow",
            "sighting": f"{number:031x}f",
            "name": cow if isinstance(cow, str) else None,
            "candidates": []
            if isinstance(cow, str)
            else [{"name": name, "score": 0.5} for name in cow],
        }
        for number, cow in enumerate(cows)
    ]
    told = {
        "timestamp": at,
        "event_id": event,
        "detector": farm.detector,
        "kind": "cow",
        "camera": farm.camera,
        "validated": None,
        "confidence": 0.9,
        "confidences": {"mounting": 0.9},
        "detections": 5,
        "start": at,
        "end": at,
        "duration": 0,
        "individuals": individuals,
        **more,
    }
    alert = Alert.model_validate(
        {"event": told, "jpeg": base64.b64encode(jpeg()).decode()}
    )
    farm.app.portal.call(farm.installation.heard, alert)


def test_a_phone_is_greeted_and_from_then_on_alerted(farm, connected, outside, local):
    phone = Phone(outside)
    app = connected(phone)
    before = ok(app.get("/phone"))
    assert before["on"] is False
    snapshot = ok(app.put("/phone", json=phone.subscription))["snapshot"]
    assert [detector["app"] for detector in snapshot["detectors"]] == [True]
    assert snapshot["phones"] == ["Kim"]
    [greeting] = phone.told("notice")
    assert greeting["text"].startswith("Alerts arrive on this phone")
    assert ok(app.get("/phone")) == {**before, "on": True}
    # The push service can see that these are of the server it was asked for.
    [request] = phone.requests
    assert Vapid02.verify(request.headers["authorization"])
    assert request.headers["authorization"].endswith(before["key"])

    # A phone that got another address is not greeted again.
    ok(app.put("/phone", json=phone.subscription))
    assert len(phone.requests) == 1

    happens(farm, "412")
    until(lambda: phone.told("alert"))
    told, picture = phone.received[-1]
    assert (told["title"], told["text"]) == ("Cow 412 · In heat", "Barn")
    assert (told["event"], told["detector"]) == ("a" * 32, farm.detector)
    assert (told["rings"], told["go"]) == (True, False)
    assert datetime.fromisoformat(told["at"]).tzinfo
    assert Image.open(BytesIO(picture)).size == (360, 203)
    headers = phone.requests[-1].headers
    assert headers["urgency"] == "high"
    assert 23 * 60 * 60 < int(headers["ttl"]) <= 24 * 60 * 60


def test_the_clip_follows_in_parts(farm, connected, outside):
    phone = Phone(outside)
    ok(connected(phone).put("/phone", json=phone.subscription))
    mp4 = os.urandom(30_000)
    clip = AlertClip(event_id="a" * 32, mp4=base64.b64encode(mp4).decode())
    farm.app.portal.call(farm.installation.heard, clip)
    until(lambda: len(phone.told("clip")) == 8)
    parts = {told["part"]: bytes for told, bytes in phone.received if "part" in told}
    assert b"".join(parts[number] for number in range(8)) == mp4
    assert all(told["parts"] == 8 for told in phone.told("clip"))
    assert phone.requests[-1].headers["urgency"] == "normal"
    # What waits for a phone that sleeps may not become too much.
    for _ in range(9):
        farm.app.portal.call(farm.installation.heard, clip)
    happens(farm)
    until(lambda: phone.told("alert"))
    until(lambda: len(phone.told("clip")) == 56)


def test_a_phone_rings_once_for_what_goes_on(farm, connected, outside):
    phone = Phone(outside)
    ok(connected(phone).put("/phone", json=phone.subscription))

    def alert(*cows, **more):
        before = len(phone.told("alert"))
        happens(farm, *cows, event="b" * 32, **more)
        until(lambda: len(phone.told("alert")) > before)
        return phone.told("alert")[-1]

    farm.happens(3, "412", "87", event_id="1" * 32)
    late = alert("412", "318")
    # Of the two in it, she was seen before.
    assert (late["title"], late["matter"]) == ("Cow 412 · In heat", "1" * 32)
    assert late["rings"] is True
    farm.happens(0.5, "412", event_id="2" * 32)
    assert alert("412")["rings"] is False
    assert alert("951")["rings"] is True

    farm.does(farm.now()[0], "right")
    assert alert("412")["rings"] is False
    # For a calving somebody has to go and look at once.
    calving = add_detector(farm.app, farm.camera, "calving-catcher")
    farm.happens(0.5, detector=calving, event_id="3" * 32)
    born = alert(detector=calving, confidences={"calf": 0.9})
    assert (born["title"], born["matter"]) == ("Calving", "3" * 32)
    assert (born["rings"], born["go"]) == (True, True)


def test_each_phone_is_told_in_its_language_whom_it_can_be_about(
    farm, connected, outside
):
    kim, sam = Phone(outside, "Kim"), Phone(outside, "Sam")
    ok(connected(kim, "nl").put("/phone", json=kim.subscription))
    ok(connected(sam, "de-AT").put("/phone", json=sam.subscription))
    happens(farm, ["412", "87"])
    until(lambda: kim.told("alert") and sam.told("alert"))
    assert kim.told("alert")[0]["title"] == "Koe 412 / 87? · Tochtig"
    assert sam.told("alert")[0]["title"] == "Kuh 412 / 87? · Brünstig"


def test_a_phone_is_told_whom_an_unknown_one_can_be(farm, connected, outside):
    today = date.today()
    farm.installation._fields["cow"] = {
        "45": {"reproduction": "open", "daysSinceHeat": 22},
        "87": {"reproduction": "pregnant", "expectedCalving": today.isoformat()},
    }
    phone = Phone(outside)
    ok(connected(phone, "nl").put("/phone", json=phone.subscription))
    happens(farm)
    until(lambda: phone.told("alert"))
    [told] = phone.told("alert")
    assert (told["title"], told["text"]) == ("Tochtig", "Barn · Kan tochtig worden: 45")


def test_who_asked_to_be_called_again_is(farm, connected, outside, installation):
    phone = Phone(outside)
    ok(connected(phone).put("/phone", json=phone.subscription))
    recording = farm.happens(1, "412", event_id="1" * 32)
    farm.does(farm.now()[0], "later")
    archive = installation.archive
    address = archive.address(recording)
    asked = archive.read(address).handling
    archive.handle({address: asked.model_copy(update={"again": asked.at})})
    farm.app.portal.call(installation.call_again)
    until(lambda: phone.told("alert"))
    told, picture = phone.received[-1]
    assert (told["event"], told["rings"], picture) == ("1" * 32, True, b"")


def test_a_phone_that_wants_no_alerts_or_is_forgotten_gets_none(
    farm, connected, outside, local
):
    kim, sam, lou = (Phone(outside, name) for name in ("Kim", "Sam", "Lou"))
    apps = {phone: connected(phone) for phone in (kim, sam, lou)}
    for phone, app in apps.items():
        ok(app.put("/phone", json=phone.subscription))
    ok(apps[kim].delete("/phone"))
    [_, sams, _] = ok(local.get("/devices"))
    ok(local.delete(f"/devices/{sams['id']}"))
    happens(farm)
    until(lambda: lou.told("alert"))
    assert (kim.told("alert"), sam.told("alert")) == ([], [])
    # Its app was removed, which its push service knows.
    lou.answer = 410
    happens(farm)
    until(lambda: ok(local.get("/snapshot"))["phones"] == [])


def test_what_is_looked_for_later_alerts_the_phones_too(local, connected, outside):
    phone = Phone(outside)
    ok(connected(phone).put("/phone", json=phone.subscription))
    task = {"kind": "cow", "preset": "cow-catcher", "cameras": [add_camera(local)]}
    [detector] = ok(local.put("/tasks", json=[task]))["snapshot"]["detectors"]
    assert detector["app"] is True


def test_which_detectors_alert_the_phones_is_chosen(farm, connected, outside, local):
    phone = Phone(outside)
    other = add_detector(local, farm.camera, "general")
    ok(connected(phone).put("/phone", json=phone.subscription))
    chosen = {"detectors": [other]}
    snapshot = ok(local.put("/phone/detectors", json=chosen))["snapshot"]
    assert {d["id"]: d["app"] for d in snapshot["detectors"]} == {
        farm.detector: False,
        other: True,
    }
    # That stays as it is when another phone comes along.
    second = Phone(outside, "Sam")
    ok(connected(second).put("/phone", json=second.subscription))
    app = [d["app"] for d in ok(local.get("/snapshot"))["detectors"]]
    assert app == [False, True]


def test_a_phone_is_not_counted_on_before_an_alert_arrived(connected, outside, local):
    phone = Phone(outside)
    app = connected(phone)
    phone.answer = 503
    problem(app.put("/phone", json=phone.subscription), 503, "push_unreachable")
    phone.answer = 403
    problem(app.put("/phone", json=phone.subscription), 503, "push_refused")
    assert ok(app.get("/phone"))["on"] is False
    problem(local.put("/phone", json=phone.subscription), 409, "pair_first")


def test_the_recording_of_an_alert_is_found_by_its_event(farm, local):
    recording = farm.happens(1, "412", event_id="1" * 32)
    assert ok(local.get(f"/recordings/event/{'1' * 32}"))["id"] == recording
    problem(local.get(f"/recordings/event/{'2' * 32}"), 404, "recording_gone")


@pytest.mark.anyio
async def test_a_message_waits_for_the_internet_until_nobody_can_use_it(
    tmp_path, outside
):
    phone, clock, waits = Phone(outside), [1000.0], []
    notes = Notes(tmp_path / "app.json")
    access = Access(notes)
    _, device = access.pair(access.begin_pairing().code, "Kim")
    access.subscribe(device.id, Subscription(**phone.subscription))

    async def pause(seconds):
        waits.append(seconds)
        clock[0] += seconds
        if len(waits) == 6:
            phone.answer = 201

    async def until_it(condition):
        async with asyncio.timeout(10):
            while not condition():
                await asyncio.sleep(0.01)

    push = Push(outside.client(), notes)
    phones = Phones(push, access, lambda event, language: None, pause, lambda: clock[0])
    clip = AlertClip(event_id="a" * 32, mp4=base64.b64encode(b"clip").decode())
    phone.answer = 500
    async with while_running(phones.run()):
        phones.hear(clip)
        await until_it(lambda: phone.received)
        assert waits == [2, 5, 15, 60, 60, 60]
        assert phone.received[0][1] == b"clip"
        assert phone.requests[-1].headers["ttl"] == str(30 * 60 - round(sum(waits)))

        phone.answer, began = 500, clock[0]
        phones.hear(clip)
        await until_it(lambda: clock[0] - began >= 30 * 60)
        phone.answer = 201
        phones.hear(clip)
        await until_it(lambda: len(phone.received) == 2)
        assert phone.requests[-1].headers["ttl"] == str(30 * 60)
