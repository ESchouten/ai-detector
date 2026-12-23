"""The few words the server sends itself, in the twelve languages of the app."""

import json
import re
from datetime import datetime, timedelta, timezone
from importlib import resources

import httpx
import pytest

from aidetector.server.alarm import new_topic, publish, subscribe_link
from aidetector.server.problems import Problem
from aidetector.server.texts import LANGUAGES, language_of, moment, text

TEXTS = json.loads(
    resources.files("aidetector.server").joinpath("texts.json").read_text("utf-8")
)


def test_every_text_is_in_every_language_with_the_same_blanks_to_fill():
    for key, texts in TEXTS.items():
        assert set(texts) == set(LANGUAGES), key
        blanks = set(re.findall(r"\{(\w+)\}", texts["en"]))
        for language, words in texts.items():
            assert words.strip(), (key, language)
            assert set(re.findall(r"\{(\w+)\}", words)) == blanks, (key, language)


def test_a_language_of_the_app_is_taken_also_by_region_and_any_other_is_english():
    assert [
        language_of(asked) for asked in ("nl-BE", "pt_BR", "zh-Hans-CN", "ja", None, "")
    ] == [
        "nl",
        "pt",
        "zh",
        "en",
        "en",
        "en",
    ]
    key, texts = next(iter(TEXTS.items()))
    values = dict.fromkeys(re.findall(r"\{(\w+)\}", texts["en"]), "x")
    assert text("nl-NL", key, **values) == texts["nl"].format(**values)
    assert text("ja", key, **values) == texts["en"].format(**values)


def test_a_moment_today_is_its_time_and_on_another_day_the_day_too():
    now = datetime(2026, 12, 23, 15, 0, tzinfo=timezone(timedelta(hours=1)))
    assert moment(now - timedelta(hours=1), "nl", now) == "14:00"
    assert moment(now - timedelta(days=1), "en", now) == "Tue 22 Dec 15:00"
    assert moment(now - timedelta(days=1), "zh", now)


def test_a_phone_alarm_topic_is_long_and_random_and_its_link_opens_ntfy_on_it():
    topic = new_topic()
    assert re.fullmatch(r"aidetector-[a-z0-9]{20}", topic) and topic != new_topic()
    assert subscribe_link(topic) == f"ntfy://ntfy.sh/{topic}?display=AI%20Detector"


@pytest.mark.anyio
async def test_an_alarm_rings_at_the_highest_priority_a_notice_as_normal_and_a_refusal_reaches_the_caller():
    sent = []

    def answer(request):
        sent.append(
            (
                request.url.path,
                request.headers["priority"],
                request.headers["tags"],
                request.content,
            )
        )
        return httpx.Response(429 if request.url.path == "/full" else 200)

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    await publish(client, "topic", "Calving in the pen", "urgent")
    await publish(client, "topic", "Barn is offline", "default")
    assert sent == [
        ("/topic", "urgent", "rotating_light", b"Calving in the pen"),
        ("/topic", "default", "video_camera", b"Barn is offline"),
    ]
    with pytest.raises(Problem) as refused:
        await publish(client, "full", "again", "urgent")
    assert (refused.value.code, refused.value.params["status_code"]) == (
        "ntfy_refused",
        429,
    )

    def away(request):
        raise httpx.ConnectError("no network")

    with pytest.raises(Problem, match="ntfy_unreachable"):
        await publish(
            httpx.AsyncClient(transport=httpx.MockTransport(away)),
            "topic",
            "x",
            "urgent",
        )
