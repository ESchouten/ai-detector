"""What asks for a person, and what they do about it."""

import itertools
import json
import shutil
from datetime import date, datetime, timedelta

import httpx
import pytest

from tests.server.test_api import add_camera, add_detector, ok, problem, until
from tests.server.test_individuals import id, sighting
from tests.server.test_providers import FARM, TOKEN
from tests.server.test_recordings import record


@pytest.fixture
def barn(local):
    return add_camera(local)


class Farm:
    """A camera whose detector for heat records who was in it."""

    def __init__(self, app, installation, camera):
        self.app, self.installation, self.camera = app, installation, camera
        self.detector = add_detector(app, camera)
        self.cows = installation.individuals.of("cow")
        self.cows.directory.mkdir(parents=True)
        self.numbers = itertools.count(1)

    def happens(self, hours_ago, *cows, detector=None, folder="approved", **more):
        """An event that long ago. A cow is a name, or the names she resembles."""
        at = datetime.now() - timedelta(hours=hours_ago)
        individuals = []
        for cow in cows:
            number = next(self.numbers)
            sighting(self.cows, seen := f"{number:032x}", at.isoformat())
            if isinstance(cow, str):
                self.cows.name([seen], cow, False)
            individuals.append(
                {
                    "track": number,
                    "kind": "cow",
                    "label": "cow",
                    "sighting": seen,
                    "name": None,
                    "candidates": []
                    if isinstance(cow, str)
                    else [{"name": name, "score": 0.5} for name in cow],
                }
            )
        event = {
            "detector": detector or self.detector,
            "kind": "cow",
            "camera": self.camera,
            "start": at.isoformat(timespec="seconds"),
            "end": (at + timedelta(seconds=5)).isoformat(timespec="seconds"),
            "individuals": individuals,
            **more,
        }
        timestamp = at.strftime("%Y-%m-%dT%H-%M-%S.%f")
        root = self.installation.paths.detections
        record(root, "mounts", folder, timestamp, **event)
        return f"mounts/{folder}/{timestamp}"

    def attention(self):
        return ok(self.app.get("/attention"))

    def now(self):
        return self.attention()["now"]

    def does(self, matter, state, **more):
        doing = {"recordings": matter["recordings"], "state": state, **more}
        return ok(self.app.put("/attention", json=doing))


@pytest.fixture
def farm(local, installation, barn):
    return Farm(local, installation, barn)


def names(matter):
    return [one["name"] for one in matter["who"]]


def test_all_the_times_a_cow_is_mounted_are_one_matter_about_her(farm):
    first = farm.happens(9, "412", "87")
    farm.happens(5, "412", "318")
    last = farm.happens(1, "87", "412")
    farm.happens(0.5, "5", "1204")
    pair, heat = farm.now()
    assert (names(heat), heat["called"], heat["state"]) == (["412"], "In heat", "open")
    assert (heat["go"], heat["goes_on"]) == (False, True)
    assert (heat["recordings"][0], heat["recordings"][-1]) == (last, first)
    assert heat["latest"]["id"] == last
    began = datetime.fromisoformat(heat["since"])
    assert datetime.fromisoformat(heat["best"]["since"]) - began == timedelta(hours=4)
    assert datetime.fromisoformat(heat["best"]["until"]) - began == timedelta(hours=16)
    # Nobody can see which of these two it is.
    assert names(pair) == ["5", "1204"]


def test_what_a_person_saw_is_kept_with_the_recordings_and_can_be_taken_back(
    farm, local
):
    recording = farm.happens(3, "412")
    [matter] = farm.now()
    after = farm.does(matter, "right")
    assert after["now"] == []
    [seen] = after["earlier"]
    assert (names(seen), seen["state"]) == (["412"], "done")
    assert seen["by"] == {"you": True, "name": None}
    assert ok(local.get(f"/recordings/{recording}"))["review"]["validated"] is True

    # She still is in heat, for which nobody has to be told again.
    farm.happens(1, "412", "318")
    told = farm.attention()
    [seen] = told["earlier"]
    assert (told["now"], len(seen["recordings"]), seen["goes_on"]) == ([], 2, True)

    [matter] = farm.does(seen, None)["now"]
    assert len(matter["recordings"]) == 2
    assert ok(local.get(f"/recordings/{recording}"))["review"] is None


def test_what_a_person_made_of_it_on_telegram_asks_no_more(farm, installation):
    recording = farm.happens(3, "412")
    archive = installation.archive
    archive.review(archive.address(recording), True, "telegram")
    told = farm.attention()
    assert (told["now"], told["earlier"][0]["by"]) == ([], None)


def test_who_only_saw_it_does_not_say_whether_it_is_right(farm, local):
    recording = farm.happens(3)
    after = farm.does(farm.now()[0], "seen")
    assert (after["now"], after["earlier"][0]["state"]) == ([], "done")
    assert ok(local.get(f"/recordings/{recording}"))["review"] is None


def test_a_false_alarm_is_gone_until_something_new_happens(farm, local):
    recording = farm.happens(3, "412")
    after = farm.does(farm.now()[0], "wrong")
    assert (after["now"], after["earlier"][0]["state"]) == ([], "wrong")
    assert ok(local.get(f"/recordings/{recording}"))["stage"] == "rejected"
    farm.happens(1, "412")
    [matter] = farm.now()
    assert len(matter["recordings"]) == 1


def test_what_somebody_says_shows_on_every_device(farm, local, phone):
    pairing = ok(local.post("/devices/pairing"))
    ok(phone.post("/pair", json={"code": pairing["code"], "name": "Kim"}))
    calving = add_detector(local, farm.camera, "calving-catcher")
    farm.happens(2, "412")
    farm.happens(3, "951", detector=calving)
    calves, _ = farm.now()
    assert (names(calves), calves["called"], calves["go"]) == (["951"], "Calving", True)
    doing = {"recordings": calves["recordings"], "state": "later"}
    [there, _] = ok(phone.put("/attention", json=doing))["now"]
    assert (there["state"], there["by"]) == ("later", {"you": True, "name": "Kim"})
    [here, _] = farm.now()
    assert (here["state"], here["by"]) == ("later", {"you": False, "name": "Kim"})
    assert here["latest"]["review"] is None


def test_phones_ring_again_for_who_asked_for_that(farm, local, installation, outside):
    alarm = {"topic": "aidetector-test", "outages": False}
    ok(local.put("/alarm", json={"alarm": alarm, "detectors": [farm.detector]}))
    recording = farm.happens(1, "412")
    [later] = farm.does(farm.now()[0], "later")["now"]
    wait = datetime.fromisoformat(later["again"]) - datetime.fromisoformat(later["at"])
    assert (later["state"], wait) == ("later", timedelta(minutes=15))
    local.portal.call(installation.call_again)
    assert outside.to("ntfy.sh") == []

    archive = installation.archive
    address = archive.address(recording)
    asked = archive.read(address).handling
    due = asked.model_copy(update={"again": asked.at})
    archive.handle({address: due})
    local.portal.call(installation.call_again)
    [rung] = outside.to("ntfy.sh")
    assert (rung.content, rung.headers["priority"]) == (
        b"Cow 412 \xc2\xb7 In heat",
        "urgent",
    )
    assert farm.now()[0]["state"] == "open"
    local.portal.call(installation.call_again)
    assert len(outside.to("ntfy.sh")) == 1


def test_who_saw_some_has_not_seen_what_comes_later(farm, local):
    general = add_detector(local, farm.camera, "general", name="Entrance")
    farm.happens(3, detector=general, kind=None)
    farm.happens(2.5, detector=general, kind=None)
    [matter] = farm.now()
    assert (matter["called"], matter["who"]) == ("Entrance", [])
    after = farm.does(matter, "right")
    assert (after["now"], after["earlier"][0]["goes_on"]) == ([], False)
    farm.happens(2, detector=general, kind=None)
    [matter] = farm.now()
    assert len(matter["recordings"]) == 1
    farm.does(matter, "right")
    # The same for heat of which nobody knows whose it is.
    farm.happens(1.5)
    farm.does(farm.now()[0], "right")
    farm.happens(1)
    assert len(farm.now()[0]["recordings"]) == 1


def test_a_name_that_is_given_brings_events_together(farm, installation):
    farm.happens(6, "412")
    farm.happens(4, ["412", "87"])
    farm.happens(3.5, [])
    nobody, her = farm.now()
    assert (names(her), names(nobody)) == (["412"], [])
    assert len(nobody["recordings"]) == 2
    unnamed = {one["sighting"]: one["resembles"] for one in nobody["unnamed"]}
    assert unnamed == {id("0")[:-1] + "3": [], id("0")[:-1] + "2": ["412", "87"]}
    farm.cows.name([id("0")[:-1] + "2"], "412", True)
    nobody, her = farm.now()
    assert (len(her["recordings"]), len(nobody["recordings"])) == (2, 1)
    # Whom nobody can name any more is not asked about.
    shutil.rmtree(farm.cows.directory / "sightings" / (id("0")[:-1] + "3"))
    assert farm.now()[0]["unnamed"] == []


def test_what_nobody_knows_is_apart_by_camera_and_by_the_hour(farm):
    farm.happens(5)
    farm.happens(4.5)
    farm.happens(1)
    farm.happens(4.4, camera="yard")
    assert [len(matter["recordings"]) for matter in farm.now()] == [1, 1, 2]


def test_what_only_hints_at_a_calving_is_not_one_yet(farm, local):
    pen = add_detector(local, farm.camera, "calving-catcher")

    def sees(hours_ago, *classes):
        seen = dict.fromkeys(classes, 0.8)
        farm.happens(hours_ago, "87", detector=pen, confidences=seen)

    sees(4, "tail_up")
    sees(3, "tail_up")
    [tail] = farm.now()
    assert (names(tail), tail["called"], tail["go"]) == (["87"], "Raised tail", False)
    assert len(tail["recordings"]) == 2
    sees(1, "waterbag", "tail_up")
    first, _ = farm.now()
    assert (names(first), first["called"], first["go"]) == (["87"], "Calving", True)


def test_what_the_ai_held_back_and_what_passed_asks_nothing(farm, local):
    farm.happens(2, "412", folder="rejected")
    farm.happens(30, "87")
    farm.happens(30)
    farm.happens(200, "87")
    told = farm.attention()
    assert (told["now"], told["held_back"]) == ([], 1)
    [passed] = told["earlier"]
    assert (names(passed), passed["state"]) == (["87"], "past")
    # Her own page goes further back.
    assert len(ok(local.get("/attention/cow/87"))) == 2
    assert ok(local.get("/attention/cow/412")) == []


def test_one_event_that_is_recorded_twice_asks_once(farm, installation, local):
    farm.happens(2, "412", event_id="a" * 32)
    [first] = farm.now()
    at = first["latest"]
    copy = {"detector": farm.detector, "kind": "cow", "event_id": "a" * 32}
    times = {"start": at["start"], "end": at["end"]}
    root = installation.paths.detections
    record(root, "copies", "unvalidated", at["timestamp"], **copy, **times)
    [matter] = farm.now()
    assert len(matter["recordings"]) == 1
    assert farm.does(matter, "right")["now"] == []


def test_what_was_removed_meanwhile_cannot_be_done(farm, local):
    recording = farm.happens(2, "412")
    [matter] = farm.now()
    ok(local.delete(f"/recordings/{recording}"))
    doing = {"recordings": matter["recordings"], "state": "right"}
    problem(local.put("/attention", json=doing), 404, "recording_gone")


@pytest.fixture
def herd(local, outside):
    """What the farm knows, which a test can change before it is asked."""
    known = json.loads(json.dumps(FARM["/api/animals"]))
    outside.replies["farm"] = lambda request: (
        httpx.Response(200, json=known)
        if request.url.path == "/api/animals"
        else httpx.Response(503)
    )
    ok(local.put("/agrigate", json={"url": "http://farm", "token": TOKEN}))
    return known["animals"]


def test_it_tells_what_the_farm_knows_of_her(farm, local, herd):
    farm.happens(2, "45")
    ok(local.post("/monitoring/start"))
    until(lambda: farm.now()[0]["who"][0]["facts"])
    [her] = farm.now()[0]["who"]
    assert her == {
        "name": "45",
        "facts": ["Inseminated 21 days ago", "83 days in milk"],
        "last": None,
    }


def test_it_tells_which_cows_to_fetch_and_where_they_are(farm, local, herd):
    def ago(hours):
        return (datetime.now().astimezone() - timedelta(hours=hours)).isoformat()

    milked = [*[2] * 8, 14, 20]
    herd[:] = [
        {"number": str(n), "production": "milking", "lastMilked": ago(hours)}
        for n, hours in enumerate(milked)
    ]
    last = {"9": {"camera": "barn", "seen": ago(1)}}
    last["8"] = {"camera": "barn", "seen": ago(30)}
    (farm.cows.directory / "seen.json").write_text(json.dumps({"last": last}))
    ok(local.post("/monitoring/start"))
    until(lambda: farm.attention()["coming"])
    [fetch] = farm.attention()["coming"]
    first, second = fetch["who"]
    assert (first["name"], first["facts"]) == ("9", ["Milked 20 hours ago"])
    assert (first["last"]["camera"], second["name"]) == ("barn", "8")
    # She was there long ago, so she can be anywhere.
    assert second["last"] is None


def test_it_tells_what_is_to_come_and_whom_an_unknown_one_can_be(farm, local, herd):
    del herd[1:]
    due = {"reproduction": "pregnant", "production": "dry"}
    for days, number in enumerate(("87", "412", "36"), -1):
        on = (date.today() + timedelta(days=days)).isoformat()
        herd.append({"number": number, "expectedCalving": on, **due})
    calving = add_detector(local, farm.camera, "calving-catcher")
    farm.happens(3, "99", detector=calving)
    farm.happens(2, detector=calving)
    farm.happens(1)
    ok(local.post("/monitoring/start"))
    until(lambda: farm.attention()["coming"])
    told = farm.attention()
    coming = {each["called"]: each["who"] for each in told["coming"]}
    assert [who["name"] for who in coming["Expected to calve"]] == ["87", "412", "36"]
    assert coming["Can come into heat"] == [
        {"name": "45", "facts": ["Inseminated 21 days ago"], "last": None}
    ]
    by = {(m["called"], bool(m["who"])): m["can_be"] for m in told["now"]}
    assert [who["name"] for who in by["Calving", False]] == ["412", "87", "36"]
    assert by["Calving", True] == []
    assert [who["name"] for who in by["In heat", False]] == ["45"]
    # The detector was told too, for its messages.
    words = farm.installation._words().nobody
    assert words == {
        farm.detector: "Can come into heat: 45",
        calving: "Expected to calve: 412, 87, 36",
    }
