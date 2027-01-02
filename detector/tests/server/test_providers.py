"""Outside systems that know individuals: Agrigate, as a dairy farm runs it."""

import asyncio
import json

import httpx
import pytest

from aidetector.configuration.services import AgrigateConfig
from aidetector.contract.messages import Happened, Known, KnownIndividual
from aidetector.server.providers import agrigate as module
from aidetector.server.providers import following
from aidetector.server.providers.agrigate import Agrigate, find_agrigate
from aidetector.server.providers.following import KNOWN_FOR, follow, watch
from aidetector.server.providers.provider import Unanswered
from aidetector.server.settings.model import read, written
from tests.support.individuals import cow

TOKEN = "farm-secret"
AT = "2026-12-21T18:28:51.042Z"
ROBOT = {"id": "t4c.102", "name": "Robot 2", "kind": "milkingRobot"}
FARM = {
    "/api/machines": {
        "machines": [
            {
                **ROBOT,
                "identifies": True,
                "online": True,
                "animal": {"number": "73", "name": "JANNA 4", "since": AT},
                "sources": [{"source": "t4c", "id": "102"}],
            },
            {
                **ROBOT,
                "name": "Robot 3",
                "identifies": True,
                "online": False,
                "animal": None,
                # The robot itself tells too.
                "sources": [{"source": "astronaut-2"}, {"source": "t4c"}],
            },
            {
                "id": "discovery",
                "name": "Barn",
                "kind": "manureRobot",
                "identifies": False,
                "online": True,
                "sources": [],
            },
        ]
    },
    "/api/events": {
        "events": [
            {
                "seq": 5,
                "time": AT,
                "kind": "identified",
                "machine": ROBOT,
                "animal": {"number": "73", "name": None},
            },
            {
                "seq": 6,
                "time": AT,
                "kind": "state",
                "machine": ROBOT,
                "animal": None,
                "state": "working",
            },
            {
                "seq": 7,
                "time": AT,
                "kind": "visitEnded",
                "machine": ROBOT,
                "animal": None,
            },
            {"seq": 8, "kind": "refused"},
            {
                "seq": 9,
                "time": AT,
                "kind": "refused",
                "machine": ROBOT,
                "animal": {"number": None, "name": "JANNA"},
            },
        ],
        "last": 9,
    },
    "/api/animals": {
        "animals": [
            {
                "number": "45",
                "lifeNumber": "NL 673122467 5",
                "workNumber": None,
                "lactation": 3,
                "daysInMilk": 83,
                "reproduction": "inseminated",
                "daysSinceInsemination": 21,
            },
            {
                "number": "87",
                "lifeNumber": None,
                "workNumber": "7",
                "reproduction": "pregnant",
                "expectedCalving": "2027-01-02",
            },
            {"number": None, "lifeNumber": "NL 673125555 5", "workNumber": None},
        ]
    },
    "/api/animals/73": {
        "number": "73",
        "name": "JANNA 4",
        "responder": "1000073",
        "lactation": 3,
        "calvingDate": "2026-11-12",
        "daysInMilk": 41,
        "reproduction": "inseminated",
        "daysSinceInsemination": 1,
        "expectedCalving": None,
        "heats": [],
    },
    "/api/sources": {
        "sources": [
            {
                "id": "t4c",
                "name": None,
                "make": "Lely T4C",
                "online": False,
                "error": "loginRejected",
                "message": "/t4capi/login/secure: HTTP 401",
                "reads": {"machines": {}, "animals": {}, "presence": {}},
            },
            {
                "id": "astronaut-2",
                "name": "Robot 3",
                "make": "Lely Astronaut",
                "online": True,
                "error": None,
                "message": None,
                "reads": {"presence": {}},
            },
            {
                "id": "icar",
                "name": None,
                "make": "ICAR ADE",
                "online": True,
                "error": "aWordOfLater",
                "message": "herds: HTTP 500",
                "reads": {"animals": {}},
            },
            {
                "id": "discovery",
                "name": "Barn",
                "make": "Lely Discovery",
                "online": False,
                "error": "unreachable",
                "message": "out of reach",
                "reads": {"machines": {}},
            },
        ],
        "tag": "5f0c2a9e",
    },
    # Nobody is called that; it is the transponder of 73.
    "/api/animals/1000073": {"number": "73", "lactation": 3},
}


def farm(has=FARM, asked=None):
    """Agrigate as it answers: what it has at each address, and 404 elsewhere."""

    def answer(request: httpx.Request) -> httpx.Response:
        if asked is not None:
            asked.append(request.url.raw_path.decode())
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": "unauthorized"})
        if request.url.path not in has:
            return httpx.Response(404, json={"error": "notFound"})
        found = has[request.url.path]
        return httpx.Response(
            200, json=found(request.url.params) if callable(found) else found
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


def agrigate(client, token=TOKEN):
    return Agrigate(client, AgrigateConfig(url="http://farm:8099/", token=token))


@pytest.mark.anyio
async def test_agrigate_tells_of_its_places_what_happens_there_and_its_herd():
    asked = []
    provider = agrigate(farm(asked=asked))
    places = [place.model_dump(mode="json") for place in await provider.places()]
    assert places == [
        {
            "name": "Robot 2",
            "kind": "milkingRobot",
            "through": "T4C / Horizon",
            "connected": True,
            "last": {"name": "73", "at": "2026-12-21T18:28:51.042000Z"},
        },
        {
            "name": "Robot 3",
            "kind": "milkingRobot",
            "through": None,
            "connected": False,
            "last": None,
        },
    ]
    happened = [
        (event.place, event.what, event.individual)
        for event in await provider.happened()
    ]
    assert happened == [
        ("Robot 2", "identified", "73"),
        ("Robot 2", "visit_ended", None),
        ("Robot 2", "refused", "JANNA"),
    ]
    await provider.happened()
    assert asked[-2:] == ["/api/events?after=0&wait=30", "/api/events?after=9&wait=30"]
    [first, second] = await provider.individuals()
    assert (first.name, first.numbers, first.long_numbers) == (
        "45",
        [],
        ["NL673122467"],
    )
    assert (second.name, second.numbers, second.long_numbers) == ("87", ["7"], [])
    # All it knows goes along as it calls that itself.
    assert (first.fields["daysInMilk"], first.fields["reproduction"]) == (
        83,
        "inseminated",
    )


@pytest.mark.anyio
async def test_agrigate_tells_how_it_goes_with_what_it_knows_cows_from():
    upstreams = [
        (each.name, each.connected, each.fault, each.said, each.lost)
        for each in await agrigate(farm()).upstreams()
    ]
    refused = "/t4capi/login/secure: HTTP 401"
    # Not the manure robot, which tells of no cow.
    assert upstreams == [
        ("Lely T4C", False, "refused", refused, True),
        ("Robot 3", True, None, None, False),
        ("ICAR ADE", True, "unexpected", "herds: HTTP 500", False),
    ]


@pytest.mark.anyio
async def test_what_agrigate_knows_of_a_cow_is_read_as_the_cow_has_it():
    provider = agrigate(farm())
    assert await provider.fields("73") == {
        "number": "73",
        "name": "JANNA 4",
        "responder": "1000073",
        "lactation": 3,
        "calvingDate": "2026-11-12",
        "daysInMilk": 41,
        "reproduction": "inseminated",
        "daysSinceInsemination": 1,
    }
    assert await provider.fields("1000073") == {}
    with pytest.raises(Unanswered, match="status 404"):
        await provider.fields("412")


@pytest.mark.anyio
async def test_a_refused_token_or_something_else_than_agrigate_is_said_without_address_or_token():
    with pytest.raises(Unanswered) as refused:
        await agrigate(farm(), token="wrong").places()
    assert (str(refused.value), refused.value.trouble) == (
        "it refuses the token",
        "token",
    )

    def printer(request):
        return httpx.Response(200, text="<html>A printer</html>")

    def away(request):
        raise httpx.ConnectError(f"cannot reach {request.url} with {TOKEN}")

    for answer in (printer, away, lambda request: httpx.Response(404)):
        with pytest.raises(Unanswered) as error:
            await agrigate(
                httpx.AsyncClient(transport=httpx.MockTransport(answer))
            ).places()
        assert error.value.trouble == "unreachable"
        assert "farm" not in str(error.value) and TOKEN not in str(error.value)


def connected_to(**agrigate):
    return read({"cameras": {}, "providers": {"agrigate": agrigate}})


def follows_cows(settings):
    """The same settings, with cows followed on a camera."""
    yolo = {"model": "a.pt", "task": "segment", "tracking": True}
    follows = {
        "cameras": {"pen": {"source": "rtsp://pen.local"}},
        "detectors": {"herd": {"cameras": {"pen": {}}, "yolo": yolo}},
        "individuals": {"cow": cow()},
    }
    return read({**written(settings), **follows})


class Clock:
    """Waits that pass when the test says so."""

    def __init__(self):
        self.waits: list[float] = []
        self.go = asyncio.Event()
        self.asleep = False

    def sleeping(self):
        return self.asleep and not self.go.is_set()

    async def pause(self, seconds: float):
        self.waits.append(seconds)
        if seconds == KNOWN_FOR:
            # Ten minutes do not pass in a test.
            await asyncio.Event().wait()
        if seconds:
            self.asleep = True
            await self.go.wait()
            self.asleep = False
            self.go.clear()
        else:
            await asyncio.sleep(0)


async def until(condition):
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("it did not happen")


def introduce(kind, everyone):
    return [
        KnownIndividual(
            name=one.name,
            numbers=one.numbers,
            long_numbers=one.long_numbers,
            facts={"reproduction": f"{kind} {one.fields['reproduction']}"},
        )
        for one in everyone
    ]


@pytest.mark.anyio
async def test_a_detector_is_told_whom_a_connected_system_knows_and_what_happens_there(
    caplog,
):
    caplog.set_level("INFO", following.__name__)
    events = {
        **FARM,
        "/api/events": lambda query: (
            FARM["/api/events"] if query["after"] == "0" else {"events": [], "last": 9}
        ),
    }
    told = []
    clock = Clock()
    settings = connected_to(url="http://farm", token=TOKEN)
    task = asyncio.create_task(
        follow(farm(events), settings, introduce, told.append, clock.pause)
    )
    await until(lambda: len(told) >= 3)
    # Before the first answer nobody is known, so what is read is nobody's name.
    assert told[0] == Known(provider="agrigate", kind="cow", individuals=[])
    happened = next(message for message in told if isinstance(message, Happened))
    assert len(happened.events) == 3
    known = [message for message in told if isinstance(message, Known)][-1]
    assert [individual.name for individual in known.individuals] == ["45", "87"]
    assert known.individuals[1].facts == {"reproduction": "cow pregnant"}
    # Whom it knows is asked again after ten minutes.
    assert KNOWN_FOR in clock.waits
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sorted(
        r.message for r in caplog.records if r.name == following.__name__
    ) == [
        "Agrigate says who is at which place",
        "Agrigate says who there are",
    ]
    told.clear()
    await follow(farm(), read({"cameras": {}}), introduce, told.append, clock.pause)
    assert told == []


@pytest.mark.anyio
async def test_a_system_that_stops_answering_is_asked_again_and_that_is_said_once(
    caplog,
):
    caplog.set_level("INFO", following.__name__)
    answers = ["away", "away", "refuses", "answers"]

    def answer(request):
        if request.url.path == "/api/animals":
            return httpx.Response(200, json={"animals": []})
        match answers.pop(0) if answers else "answers":
            case "away":
                raise httpx.ConnectError("no")
            case "refuses":
                return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(200, json={"events": [], "last": 1})

    clock = Clock()
    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    task = asyncio.create_task(
        follow(
            client,
            connected_to(url="http://farm"),
            introduce,
            lambda m: None,
            clock.pause,
        )
    )
    for left in (3, 2, 1):
        await until(lambda left=left: len(answers) == left and clock.sleeping())
        clock.go.set()
    await until(lambda: not answers and clock.waits.count(0) >= 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # A wrong token is not tried as often: Agrigate would stop listening for a while.
    assert [wait for wait in clock.waits if wait != KNOWN_FOR][:3] == [
        5.0,
        5.0,
        60.0,
    ]
    said = [
        r.message
        for r in caplog.records
        if r.name == following.__name__ and "place" in r.message
    ]
    assert said == [
        "Agrigate does not say who is at which place (no answer)",
        "Agrigate does not say who is at which place (it refuses the token)",
        "Agrigate says who is at which place",
    ]


@pytest.mark.anyio
async def test_who_was_out_of_reach_for_five_minutes_is_told_until_it_is_back():
    t4c, robot, *_ = FARM["/api/sources"]["sources"]
    works = {"online": True, "error": None}
    gone = {"online": False, "error": "unreachable"}
    connecting = {"online": False, "error": None}
    has, told, waits = {}, [], []

    def looked(*sources):
        has["/api/sources"] = {"sources": list(sources)}

    async def pause(seconds):
        waits.append(seconds)
        minutes = len(waits)
        if minutes == 3:
            # Back for a moment, and gone again: the five minutes start again.
            looked({**t4c, **works}, {**robot, **connecting})
        if minutes == 4:
            looked(t4c, {**robot, **gone})
        if minutes == 12:
            looked({**t4c, **works}, {**robot, **gone})
        if minutes == 14:
            has.clear()
        if minutes == 22:
            raise asyncio.CancelledError

    looked(t4c, robot)
    settings = connected_to(url="http://farm", token=TOKEN)
    with pytest.raises(asyncio.CancelledError):
        await watch(farm(has), follows_cows(settings), told.append, pause)
    assert set(waits) == {60}
    said = [[(each.name, each.refused) for each in gone] for gone in told]
    both = [("Lely T4C", True), ("Robot 3", False)]
    assert said[:14] == [[]] * 9 + [both] * 3 + [[("Robot 3", False)]] * 2
    # Agrigate itself does not answer either.
    assert said[14:] == [[]] * 5 + [[(None, False)]] * 3

    # A detector for cows uses what is known of them, also when they are not followed.
    detector = {"kind": "cow", "cameras": {"pen": {}}, "yolo": {"model": "a.pt"}}
    watches = {"cameras": {"pen": {"source": "rtsp://pen.local"}}}
    watches["detectors"] = {"heat": detector}
    for_cows = read({**written(settings), **watches})
    told.clear()
    waits.clear()
    with pytest.raises(asyncio.CancelledError):
        await watch(farm({}), for_cows, told.append, pause)
    assert told[-1] != []

    # Without anything about cows nobody misses it.
    told.clear()
    waits.clear()
    with pytest.raises(asyncio.CancelledError):
        await watch(farm({}), settings, told.append, pause)
    assert told == [[]] * 22


@pytest.mark.anyio
async def test_agrigate_on_the_network_is_found_by_what_it_says_also_when_it_asks_a_token(
    monkeypatch,
):
    others = [f"192.168.1.{number}" for number in range(1, 255)]
    monkeypatch.setattr(module, "everyone", lambda: others)
    said = {
        "localhost:8099": (200, json.dumps({"service": "agrigate", "api": 3})),
        "192.168.1.30:8099": (401, json.dumps({"error": "unauthorized"})),
        "192.168.1.40:8099": (200, "<html>A printer</html>"),
        "192.168.1.50:8099": (401, json.dumps({"message": "Log in"})),
    }
    listening = {tuple(at.split(":")) for at in said}

    async def knock(host, port):
        return (host, str(port)) in listening

    def answer(request):
        status, body = said[f"{request.url.host}:{request.url.port}"]
        return httpx.Response(status, text=body)

    found = await find_agrigate(
        httpx.AsyncClient(transport=httpx.MockTransport(answer)), knock
    )
    assert [(system.url, system.token) for system in found] == [
        ("http://localhost:8099", False),
        ("http://192.168.1.30:8099", True),
    ]
