"""Outside systems that know individuals: Agrigate, as a dairy farm runs it."""

import asyncio
import json

import httpx
import pytest

from aidetector.configuration.services import AgrigateConfig
from aidetector.contract.messages import Happened, Known
from aidetector.server.providers import agrigate as module
from aidetector.server.providers import following
from aidetector.server.providers.agrigate import Agrigate, find_agrigate
from aidetector.server.providers.following import KNOWN_FOR, follow
from aidetector.server.providers.provider import Unanswered
from aidetector.server.settings.model import read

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
            "kind": "Milking robot",
            "through": "T4C / Horizon",
            "connected": True,
            "last": {"name": "73", "at": "2026-12-21T18:28:51.042000Z"},
        },
        {
            "name": "Robot 3",
            "kind": "Milking robot",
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
    known = [one.model_dump() for one in await provider.individuals("nl")]
    assert known == [
        {
            "name": "45",
            "numbers": [],
            "long_numbers": ["NL673122467"],
            "facts": {
                "inseminated": "Geïnsemineerd 21 dagen geleden",
                "production": "83 dagen in lactatie",
                "lactation": "Lactatie 3",
            },
        },
        {
            "name": "87",
            "numbers": ["7"],
            "long_numbers": [],
            "facts": {
                "fertility": "Drachtig",
                "expected_calving": "Verwacht te kalven op 2 januari 2027",
            },
        },
    ]


@pytest.mark.anyio
async def test_an_alert_can_tell_where_a_cow_is_between_two_calvings():
    cows = [
        {
            "production": "dry",
            "daysInMilk": 340,
            "reproduction": "pregnant",
            "pregnantDays": 258,
            "daysSinceInsemination": 258,
            "expectedCalving": "2027-01-15",
        },
        # She was inseminated for the calf she has now.
        {
            "production": "milking",
            "daysInMilk": 4,
            "reproduction": "open",
            "daysSinceInsemination": 284,
            "inseminationsThisLactation": 0,
        },
        {
            "production": "milking",
            "daysInMilk": 90,
            "reproduction": "open",
            "daysSinceInsemination": 40,
            "inseminationsThisLactation": 1,
        },
        {"production": "young", "reproduction": "inseminated"},
        {"production": "unknown", "reproduction": "unknown"},
    ]
    herd = [{"number": f"{number}", **cow} for number, cow in enumerate(cows)]
    provider = agrigate(farm({"/api/animals": {"animals": herd}}))
    assert [one.facts for one in await provider.individuals("en")] == [
        {
            "production": "Dry",
            "fertility": "258 days pregnant",
            "expected_calving": "Expected to calve on 15 January 2027",
        },
        {"production": "4 days in milk", "fertility": "Not inseminated"},
        {
            "production": "90 days in milk",
            "fertility": "Not pregnant",
            "inseminated": "Inseminated 40 days ago",
        },
        {"production": "Young stock", "fertility": "Inseminated"},
        {},
    ]


@pytest.mark.anyio
async def test_what_agrigate_knows_of_a_cow_is_read_as_the_cow_has_it():
    provider = agrigate(farm())
    facts = await provider.facts("73")
    assert [(fact.name, fact.type, fact.value) for fact in facts] == [
        ("Name", "text", "JANNA 4"),
        ("Lactation number", "number", 3),
        ("Last calving", "date", "2026-11-12"),
        ("Since calving", "days", 41),
        ("Fertility", "word", "Inseminated"),
        ("Since last insemination", "days", 1),
    ]
    assert await provider.facts("1000073") == []
    with pytest.raises(Unanswered, match="status 404"):
        await provider.facts("412")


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
        follow(farm(events), settings, lambda: "nl", told.append, clock.pause)
    )
    await until(lambda: len(told) >= 3)
    # Before the first answer nobody is known, so what is read is nobody's name.
    assert told[0] == Known(provider="agrigate", kind="cow", individuals=[])
    happened = next(message for message in told if isinstance(message, Happened))
    assert len(happened.events) == 3
    known = [message for message in told if isinstance(message, Known)][-1]
    assert [individual.name for individual in known.individuals] == ["45", "87"]
    assert known.individuals[1].facts["fertility"] == "Drachtig"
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
    await follow(farm(), read({"cameras": {}}), lambda: None, told.append, clock.pause)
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
            lambda: None,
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
