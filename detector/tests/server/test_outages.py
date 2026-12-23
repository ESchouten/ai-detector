"""Notices on the phone alarm of cameras that are not watched, and their return."""

import asyncio
from datetime import datetime, timedelta

import httpx
import pytest

from aidetector.server.alarm import Camera, Outages, OutageWatch, alarmed_cameras
from aidetector.server.texts import moment, text

START = datetime(2026, 10, 12, 2, 0).astimezone()
"""Two o'clock at night on this computer, whatever its time zone."""


def at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


def camera(name, watched):
    return Camera(name, name, watched)


def follow(outages, start, end, cameras, arrives=True):
    """Samples every ten seconds, as the server does; seconds after two o'clock."""
    notices = []
    for second in range(start, end + 1, 10):
        notice = outages.sample(cameras(second), at(second), "en")
        if notice:
            if arrives:
                outages.delivered(notice)
            notices.append((second, notice.text))
    return notices


def stopped(names, since, now=None):
    now = at(now if now is not None else since)
    return "⚠️ " + text(
        "en", "outage.away", cameras=names, since=moment(at(since), "en", now)
    )


def returned(names, since, until):
    back = text(
        "en",
        "outage.back",
        cameras=names,
        since=moment(at(since), "en", at(until)),
        until=moment(at(until), "en", at(until)),
    )
    return f"✅ {back}"


def still(names):
    return "\n" + text("en", "outage.still", cameras=names)


def test_five_minutes_without_being_watched_is_told_once_and_so_is_the_return():
    notices = follow(
        Outages(), 0, 3600, lambda s: [camera("Calving pen", s == 0 or s >= 1200)]
    )
    assert notices == [
        (300, stopped("Calving pen", 0)),
        (1260, returned("Calving pen", 0, 1200)),
    ]


def test_an_interruption_shorter_than_five_minutes_is_not_told():
    # Last seen watched at 590 seconds and seen again at 880: ten seconds short.
    notices = follow(
        Outages(), 0, 3600, lambda s: [camera("Calving pen", s < 600 or s >= 880)]
    )
    assert notices == []


def test_cameras_that_return_one_after_another_are_told_together_with_those_still_away():
    notices = follow(
        Outages(),
        0,
        3600,
        lambda s: [
            camera("Calving pen", s == 0 or s >= 1200),
            camera("Dry cows", s == 0 or s >= 1220),
            camera("Barn", s == 0),
        ],
    )
    assert notices == [
        (300, stopped("Calving pen, Dry cows, Barn", 0)),
        (1280, returned("Calving pen, Dry cows", 0, 1220) + still("Barn")),
    ]


def test_a_camera_that_comes_and_goes_has_not_returned():
    # Watched for thirty seconds in every two minutes, as when the detector freezes after each start.
    notices = follow(
        Outages(),
        0,
        1800,
        lambda s: [
            camera("Calving pen", s == 0 or (s >= 120 and s % 120 < 30) or s >= 1200)
        ],
    )
    assert notices == [
        (300, stopped("Calving pen", 0)),
        (1260, returned("Calving pen", 0, 1200)),
    ]


def test_cameras_that_come_and_go_do_not_hold_back_the_return_of_another():
    # Yard and Gate each miss one sample a minute, half a minute apart, all night.
    notices = follow(
        Outages(),
        0,
        3600,
        lambda s: [
            camera("Calving pen", s >= 1200),
            camera("Yard", s % 60 != 0),
            camera("Gate", s % 60 != 30),
        ],
    )
    assert notices == [
        (300, stopped("Calving pen, Yard", 0)),
        (330, stopped("Gate", 20) + still("Calving pen, Yard")),
        (1320, returned("Calving pen", 0, 1200) + still("Yard, Gate")),
    ]


def test_a_later_stop_names_the_earlier_one():
    notices = follow(
        Outages(),
        0,
        1200,
        lambda s: [camera("Calving pen", s == 0), camera("Dry cows", s < 600)],
    )
    assert notices == [
        (300, stopped("Calving pen", 0)),
        (890, stopped("Dry cows", 590) + still("Calving pen")),
    ]


def test_pausing_is_no_outage_but_a_camera_people_were_warned_about_still_returns():
    unnoticed = Outages()
    follow(unnoticed, 0, 120, lambda s: [camera("Calving pen", s == 0)])
    # Paused before anyone was told, for ten minutes, and watched from the start again.
    assert follow(unnoticed, 130, 730, lambda s: []) == []
    assert follow(unnoticed, 740, 1400, lambda s: [camera("Calving pen", True)]) == []

    warned = Outages()
    assert follow(warned, 0, 600, lambda s: [camera("Calving pen", s == 0)]) == [
        (300, stopped("Calving pen", 0))
    ]
    assert follow(warned, 610, 1200, lambda s: []) == []
    assert follow(warned, 1210, 1400, lambda s: [camera("Calving pen", True)]) == [
        (1270, returned("Calving pen", 0, 1210))
    ]


def test_a_camera_that_is_removed_takes_its_outage_along():
    outages = Outages()
    assert (
        len(
            follow(
                outages,
                0,
                600,
                lambda s: [camera("Calving pen", s == 0), camera("Barn", True)],
            )
        )
        == 1
    )
    assert follow(outages, 610, 3600, lambda s: [camera("Barn", True)]) == []
    assert outages.kept == {}


def test_time_the_computer_slept_is_told_once_when_the_cameras_are_back():
    outages = Outages()
    follow(outages, 0, 60, lambda s: [camera("Calving pen", True)])
    hours = 3 * 3600
    notices = follow(
        outages, hours, hours + 600, lambda s: [camera("Calving pen", s >= hours + 20)]
    )
    assert notices == [(hours + 80, returned("Calving pen", 60, hours + 20))]


def test_a_camera_that_stays_away_after_the_computer_woke_is_told_two_minutes_later():
    outages = Outages()
    follow(outages, 0, 60, lambda s: [camera("Calving pen", True)])
    hours = 3 * 3600
    notices = follow(
        outages, hours, hours + 600, lambda s: [camera("Calving pen", False)]
    )
    assert notices == [(hours + 120, stopped("Calving pen", 60, hours + 120))]


def test_time_the_server_did_not_run_counts_and_another_day_is_named():
    evening = at(-4 * 3600)
    notices = follow(
        Outages({}, evening), 0, 600, lambda s: [camera("Calving pen", s >= 30)]
    )
    assert notices == [(90, returned("Calving pen", -4 * 3600, 30))]
    assert "Sun" in notices[0][1]
    # Closed for a minute, as for an update: too briefly away to mention.
    assert (
        follow(Outages({}, at(-60)), 0, 600, lambda s: [camera("Calving pen", s >= 30)])
        == []
    )


def test_a_start_that_takes_almost_five_minutes_is_told_once_it_is_over():
    # Stopped 260 seconds before two o'clock; the detector needs a minute to watch again.
    notices = follow(
        Outages({}, at(-260)), 0, 600, lambda s: [camera("Calving pen", s >= 60)]
    )
    assert notices == [(120, returned("Calving pen", -260, 60))]


def test_a_restart_of_the_server_keeps_what_people_were_told():
    def away(until):
        return lambda s: [camera("Barn", s == 0 or s >= until)]

    first = Outages()
    assert follow(first, 0, 1800, away(float("inf"))) == [(300, stopped("Barn", 0))]
    assert first.kept == {"Barn": START}

    # Back with Barn still away: no second warning, and the true start.
    still_away = Outages(first.kept, at(1800))
    assert follow(still_away, 1920, 3600, away(3000)) == [
        (3060, returned("Barn", 0, 3000))
    ]
    assert still_away.kept == {}

    # Or the restart cured it: the people who were warned hear that too.
    cured = Outages(first.kept, at(1800))
    assert follow(cured, 1920, 3600, away(1940)) == [(2000, returned("Barn", 0, 1940))]


def test_only_a_warning_that_arrived_is_kept_so_one_that_did_not_comes_again_after_a_restart():
    def away(s):
        return [camera("Barn", s == 0)]

    short = Outages()
    assert follow(short, 0, 240, away) == []
    assert short.kept == {}

    unheard = Outages()
    assert len(follow(unheard, 0, 600, away, arrives=False)) == 1
    assert unheard.kept == {}
    again = Outages(unheard.kept, at(600))
    assert follow(again, 660, 1200, away) == [(900, stopped("Barn", 600, 900))]


SETTINGS = {
    "cameras": {
        "pen": {"name": "Calving pen", "source": "rtsp://calving.local/live"},
        "barn": {"name": "Barn", "source": "rtsp://barn.local/live"},
    },
    "alarm": {"topic": "farm-alarm", "outages": True},
    "language": "en",
    "detectors": {
        "calving": {"cameras": {"pen": {}, "barn": {}}, "exporters": {"alarm": False}},
        "mounting": {"cameras": {"barn": {}}, "exporters": {"alarm": True}},
    },
}


def test_the_cameras_told_about_are_those_that_ring_the_alarm_also_while_the_status_lost_them():
    assert alarmed_cameras(SETTINGS, {"pen", "barn"}) == [Camera("barn", "Barn", True)]
    # Waiting to restart, the detector lists no cameras at all.
    assert alarmed_cameras(SETTINGS, set()) == [Camera("barn", "Barn", False)]


class Ntfy:
    """The ntfy service, refusing the first `refusals` messages."""

    def __init__(self, refusals=0):
        self.refusals = refusals
        self.attempts = 0
        self.sent: list[str] = []

    def __call__(self, request):
        self.attempts += 1
        if self.refusals:
            self.refusals -= 1
            return httpx.Response(503)
        self.sent.append(request.content.decode())
        return httpx.Response(200)


def watching(ntfy, settings, kept=None, last_running=None):
    pauses = []

    async def pause(seconds):
        pauses.append(seconds)
        await asyncio.sleep(0)

    noted = []
    watch = OutageWatch(
        httpx.AsyncClient(transport=httpx.MockTransport(ntfy)),
        lambda: settings,
        lambda: {"barn"} if settings.get("watched") else set(),
        noted.append,
        kept or {},
        last_running,
        pause,
    )
    return watch, pauses, noted


async def run(watch, start, seconds):
    for second in range(start, start + seconds, 10):
        watch.tick(at(second))
        for _ in range(5):
            await asyncio.sleep(0)


@pytest.mark.anyio
async def test_a_notice_that_cannot_be_sent_is_tried_each_minute_and_later_ones_wait_their_turn():
    ntfy = Ntfy(refusals=3)
    settings = {**SETTINGS, "watched": False}
    watch, pauses, noted = watching(ntfy, settings)
    delivery = asyncio.create_task(watch.deliver())
    await run(watch, 0, 310)
    settings["watched"] = True
    await run(watch, 310, 120)
    delivery.cancel()
    assert ntfy.sent == [stopped("Barn", 0, 300), returned("Barn", 0, 310)]
    assert pauses == [60, 60, 60]
    assert noted == [{"barn": START}, {}]


@pytest.mark.anyio
async def test_outage_notices_stay_off_until_switched_on_and_switching_off_forgets_the_watch():
    ntfy = Ntfy()
    settings = {**SETTINGS, "alarm": {"topic": "farm-alarm"}, "watched": False}
    watch, _, _ = watching(
        ntfy, settings, kept={"barn": at(-3600)}, last_running=at(-3600)
    )
    delivery = asyncio.create_task(watch.deliver())
    await run(watch, 0, 600)
    assert ntfy.sent == []
    settings["alarm"] = SETTINGS["alarm"]
    await run(watch, 600, 310)
    assert ntfy.sent == [stopped("Barn", 600, 900)]
    settings["alarm"] = {"topic": "farm-alarm"}
    settings["watched"] = True
    await run(watch, 910, 120)
    settings["alarm"] = SETTINGS["alarm"]
    await run(watch, 1030, 120)
    delivery.cancel()
    assert ntfy.sent == [stopped("Barn", 600, 900)]


@pytest.mark.anyio
async def test_switching_notices_off_cancels_what_waits_to_be_tried_again():
    ntfy = Ntfy(refusals=1)
    settings = {**SETTINGS, "watched": False}
    watch, pauses, _ = watching(ntfy, settings)
    paused = asyncio.Event()

    async def pause(seconds):
        pauses.append(seconds)
        await paused.wait()

    watch.pause = pause
    delivery = asyncio.create_task(watch.deliver())
    await run(watch, 0, 310)
    assert ntfy.attempts == 1
    settings["alarm"] = {"topic": "farm-alarm"}
    await run(watch, 310, 20)
    settings["alarm"] = SETTINGS["alarm"]
    paused.set()
    await run(watch, 330, 20)
    delivery.cancel()
    assert ntfy.attempts == 1
    assert ntfy.sent == []
