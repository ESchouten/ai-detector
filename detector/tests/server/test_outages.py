"""Notices on the phone alarm of cameras that are not watched, and their return."""

import asyncio
from datetime import datetime, timedelta

import pytest

from aidetector.server.monitoring.outages import (
    OutageNotices,
    Outages,
    Watched,
    cameras_told_about,
)
from aidetector.server.problems import Problem
from aidetector.server.settings.model import read

START = datetime(2026, 10, 12, 2, 0).astimezone()
"""Two o'clock at night on this computer, whatever its time zone."""


def at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


def seconds(moment: datetime) -> float:
    return (moment - START).total_seconds()


def told(news):
    """Who stopped and who returned, with their seconds, and who is still away."""
    return (
        {(camera.name, seconds(camera.since)) for camera in news.stopped},
        {(c.name, seconds(c.since), seconds(c.back)) for c in news.returned},
        news.still,
    )


def follow(outages, start, end, cameras, arrives=True):
    """Samples every ten seconds, as the server does. `cameras` gives by the
    second who is watched, by name; all of the news comes back with its second."""
    found = []
    for second in range(start, end + 1, 10):
        now = {
            name: Watched(name, watched) for name, watched in cameras(second).items()
        }
        news = outages.sample(now, at(second))
        if news:
            for camera in news.stopped:
                camera.heard = arrives
            found.append((second, *told(news)))
    return found


def test_five_minutes_without_being_watched_is_told_once_and_so_is_the_return():
    def pen(second):
        return {"Pen": second == 0 or second >= 1200}

    assert follow(Outages(), 0, 3600, pen) == [
        (300, {("Pen", 0)}, set(), []),
        (1260, set(), {("Pen", 0, 1200)}, []),
    ]


def test_an_interruption_shorter_than_five_minutes_is_not_told():
    # Last seen watched at 590 seconds and seen again at 880: ten seconds short.
    def pen(second):
        return {"Pen": second < 600 or second >= 880}

    assert follow(Outages(), 0, 3600, pen) == []


def test_cameras_that_return_one_after_another_are_told_together_with_who_is_away():
    def cameras(second):
        return {
            "Pen": second == 0 or second >= 1200,
            "Dry cows": second == 0 or second >= 1220,
            "Barn": second == 0,
        }

    assert follow(Outages(), 0, 3600, cameras) == [
        (300, {("Pen", 0), ("Dry cows", 0), ("Barn", 0)}, set(), []),
        (1280, set(), {("Pen", 0, 1200), ("Dry cows", 0, 1220)}, ["Barn"]),
    ]


def test_a_camera_that_comes_and_goes_has_not_returned():
    # Thirty seconds in every two minutes, as when the detector freezes each time.
    def pen(second):
        comes = second >= 120 and second % 120 < 30
        return {"Pen": second == 0 or comes or second >= 1200}

    assert follow(Outages(), 0, 1800, pen) == [
        (300, {("Pen", 0)}, set(), []),
        (1260, set(), {("Pen", 0, 1200)}, []),
    ]


def test_cameras_that_come_and_go_do_not_hold_back_the_return_of_another():
    # Yard and Gate each miss one sample a minute, half a minute apart, all night.
    def cameras(second):
        return {
            "Pen": second >= 1200,
            "Yard": second % 60 != 0,
            "Gate": second % 60 != 30,
        }

    assert follow(Outages(), 0, 3600, cameras) == [
        (300, {("Pen", 0), ("Yard", 0)}, set(), []),
        (330, {("Gate", 20)}, set(), ["Pen", "Yard"]),
        (1320, set(), {("Pen", 0, 1200)}, ["Yard", "Gate"]),
    ]


def test_a_later_stop_names_the_earlier_one():
    def cameras(second):
        return {"Pen": second == 0, "Dry cows": second < 600}

    assert follow(Outages(), 0, 1200, cameras) == [
        (300, {("Pen", 0)}, set(), []),
        (890, {("Dry cows", 590)}, set(), ["Pen"]),
    ]


def test_switching_off_is_no_outage_but_who_was_warned_about_still_returns():
    def away(second):
        return {"Pen": second == 0}

    def off(_):
        return {}

    def back(_):
        return {"Pen": True}

    # Switched off before anyone was told, for ten minutes, and watched at once after.
    unnoticed = Outages()
    follow(unnoticed, 0, 120, away)
    assert follow(unnoticed, 130, 730, off) == []
    assert follow(unnoticed, 740, 1400, back) == []

    warned = Outages()
    assert len(follow(warned, 0, 600, away)) == 1
    assert follow(warned, 610, 1200, off) == []
    assert follow(warned, 1210, 1400, back) == [(1270, set(), {("Pen", 0, 1210)}, [])]


def test_a_camera_that_is_removed_takes_its_outage_along():
    outages = Outages()
    first = follow(outages, 0, 600, lambda s: {"Pen": s == 0, "Barn": True})
    assert len(first) == 1
    assert follow(outages, 610, 3600, lambda s: {"Barn": True}) == []
    assert outages.warned == {}


def test_time_the_computer_slept_is_told_once_when_the_cameras_are_back():
    outages, hours = Outages(), 3 * 3600
    follow(outages, 0, 60, lambda s: {"Pen": True})
    after = follow(outages, hours, hours + 600, lambda s: {"Pen": s >= hours + 20})
    assert after == [(hours + 80, set(), {("Pen", 60, hours + 20)}, [])]


def test_a_camera_that_stays_away_after_the_computer_woke_is_told_two_minutes_later():
    outages, hours = Outages(), 3 * 3600
    follow(outages, 0, 60, lambda s: {"Pen": True})
    after = follow(outages, hours, hours + 600, lambda s: {"Pen": False})
    assert after == [(hours + 120, {("Pen", 60)}, set(), [])]


def test_time_the_server_did_not_run_counts_unless_it_was_as_short_as_an_update():
    def soon_back(second):
        return {"Pen": second >= 30}

    evening = -4 * 3600
    assert follow(Outages({}, at(evening)), 0, 600, soon_back) == [
        (90, set(), {("Pen", evening, 30)}, [])
    ]
    assert follow(Outages({}, at(-60)), 0, 600, soon_back) == []
    # Stopped 260 seconds before, and the detector needs a minute to watch again.
    assert follow(Outages({}, at(-260)), 0, 600, lambda s: {"Pen": s >= 60}) == [
        (120, set(), {("Pen", -260, 60)}, [])
    ]


def test_a_restart_of_the_server_keeps_who_was_warned_about():
    first = Outages()
    assert len(follow(first, 0, 1800, lambda s: {"Barn": s == 0})) == 1
    assert first.warned == {"Barn": START}

    # Still away: no second warning, and the true start.
    again = Outages(first.warned, at(1800))
    assert follow(again, 1920, 3600, lambda s: {"Barn": s >= 3000}) == [
        (3060, set(), {("Barn", 0, 3000)}, [])
    ]
    assert again.warned == {}

    # Or the restart cured it, which people who were warned hear too.
    cured = Outages(first.warned, at(1800))
    assert follow(cured, 1920, 3600, lambda s: {"Barn": s >= 1940}) == [
        (2000, set(), {("Barn", 0, 1940)}, [])
    ]


def test_a_warning_that_never_arrived_comes_again_after_a_restart():
    def away(second):
        return {"Barn": second == 0}

    unheard = Outages()
    assert len(follow(unheard, 0, 600, away, arrives=False)) == 1
    assert unheard.warned == {}
    again = Outages(unheard.warned, at(600))
    assert follow(again, 660, 1200, away) == [(900, {("Barn", 600)}, set(), [])]


def test_the_words_tell_since_when_and_name_the_day_when_that_was_another():
    outages, news = Outages({}, at(-4 * 3600)), []
    for second in range(0, 300, 10):
        cameras = {
            "pen": Watched("Pen", second > 130),
            "barn": Watched("Barn", False),
        }
        if found := outages.sample(cameras, at(second)):
            news.append((found, at(second)))
    stopped, returned = news
    away = stopped[0].words("en", stopped[1])
    assert away.startswith("⚠️ Not watched: Pen, Barn (since Sun 11 Oct 22:00).")
    back, still = returned[0].words("nl", returned[1]).splitlines()
    assert back.startswith("✅") and "Pen" in back and "zo 11 okt 22:00" in back
    assert "Barn" in still


# ---- sending ----------------------------------------------------------------------------

SETTINGS = {
    "cameras": {
        "pen": {"name": "Pen", "source": "rtsp://pen.local/live"},
        "barn": {"name": "Barn", "source": "rtsp://barn.local/live"},
    },
    "alarm": {"topic": "farm-alarm", "outages": True},
    "language": "en",
    "detectors": {
        "calving": {"cameras": {"pen": {}, "barn": {}}},
        "mounting": {"cameras": {"barn": {}}, "exporters": {"alarm": True}},
    },
}
WITHOUT = {**SETTINGS, "alarm": {"topic": "farm-alarm"}}


def test_it_is_about_the_cameras_of_the_detectors_that_ring_the_alarm():
    settings = read(SETTINGS)
    # Also while the detector starts again, when the status knows of no camera.
    assert cameras_told_about(settings, set()) == {"barn": Watched("Barn", False)}
    assert cameras_told_about(settings, {"barn", "pen"})["barn"].now


class Farm:
    """A server with these notices, and a phone that hears them once `refusals`
    messages were refused."""

    def __init__(self, settings=SETTINGS, refusals=0, outages=None):
        self.settings = read(settings)
        self.refusals = refusals
        self.watched = set()
        self.tried, self.heard, self.noted, self.pauses = 0, [], [], []
        self.waits = asyncio.Event()
        self.waits.set()
        self.notices = OutageNotices(
            lambda: self.settings,
            lambda: self.watched,
            self.publish,
            self.noted.append,
            outages or Outages(),
            self.pause,
        )

    async def publish(self, topic, words):
        assert topic == "farm-alarm"
        self.tried += 1
        if self.tried <= self.refusals:
            raise Problem("ntfy_unreachable")
        self.heard.append(words[0])

    async def pause(self, seconds):
        self.pauses.append(seconds)
        await asyncio.sleep(0)
        await self.waits.wait()

    async def for_seconds(self, start, end):
        for second in range(start, end, 10):
            self.notices.sample(at(second))
            for _ in range(5):
                await asyncio.sleep(0)


@pytest.fixture
async def sending():
    tasks = []

    def send(farm):
        tasks.append(asyncio.create_task(farm.notices.send()))
        return farm

    yield send
    for task in tasks:
        task.cancel()


@pytest.mark.anyio
async def test_a_notice_is_tried_each_minute_and_later_ones_wait_their_turn(sending):
    farm = sending(Farm(refusals=3))
    await farm.for_seconds(0, 310)
    farm.watched = {"barn"}
    await farm.for_seconds(310, 430)
    assert farm.heard == ["⚠", "✅"]
    assert farm.pauses == [60, 60, 60]
    assert farm.noted == [{"barn": START}, {}]


@pytest.mark.anyio
async def test_notices_begin_when_switched_on_and_switching_off_forgets(sending):
    earlier = Outages({"barn": at(-3600)}, at(-3600))
    farm = sending(Farm(WITHOUT, outages=earlier))
    await farm.for_seconds(0, 600)
    assert farm.heard == []
    farm.settings = read(SETTINGS)
    await farm.for_seconds(600, 910)
    assert farm.heard == ["⚠"]
    farm.settings, farm.watched = read(WITHOUT), {"barn"}
    await farm.for_seconds(910, 1030)
    farm.settings = read(SETTINGS)
    await farm.for_seconds(1030, 1150)
    assert farm.heard == ["⚠"]


@pytest.mark.anyio
async def test_switching_notices_off_drops_what_waits_to_be_tried_again(sending):
    farm = sending(Farm(refusals=1))
    farm.waits.clear()
    await farm.for_seconds(0, 310)
    assert farm.tried == 1
    farm.settings = read(WITHOUT)
    await farm.for_seconds(310, 330)
    farm.settings = read(SETTINGS)
    farm.waits.set()
    await farm.for_seconds(330, 350)
    assert (farm.tried, farm.heard) == (1, [])
