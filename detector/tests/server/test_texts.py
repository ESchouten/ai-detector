"""The few words the server sends itself, in the twelve languages of the app."""

import json
import re
from datetime import date, datetime, timedelta, timezone
from importlib import resources

from aidetector.server.texts import (
    LANGUAGES,
    day,
    days,
    days_ago,
    language_of,
    moment,
    text,
)

TEXTS = json.loads(
    (resources.files("aidetector.server") / "texts.json").read_text("utf-8")
)


def blanks(words):
    return set(re.findall(r"\{(\w+)\}", words))


def test_every_text_is_in_every_language_with_the_same_blanks_to_fill():
    for key, texts in TEXTS.items():
        assert set(texts) == set(LANGUAGES), key
        for language, words in texts.items():
            assert words.strip(), (key, language)
            assert blanks(words) == blanks(texts["en"]), (key, language)


def test_a_language_is_taken_also_by_its_region_and_any_other_is_english():
    asked = ["nl-BE", "pt_BR", "zh-Hans-CN", "ja", "", None]
    assert [language_of(each) for each in asked] == ["nl", "pt", "zh", "en", "en", "en"]
    assert text("nl-BE", "telegram.confirm_button") == "Verbinding bevestigen"
    assert text("ja", "outage.still", cameras="Barn") == "Still not watched: Barn."


def test_a_moment_today_is_its_time_and_on_another_day_the_day_too():
    now = datetime(2026, 12, 23, 15, 0, tzinfo=timezone(timedelta(hours=1)))
    assert moment(now - timedelta(hours=1), "nl", now) == "14:00"
    assert moment(now - timedelta(days=1), "en", now) == "Tue 22 Dec 15:00"
    assert moment(now - timedelta(days=1), "zh", now) == "12月22日周二 15:00"


def test_days_are_told_as_a_person_would():
    told = [days_ago(days, "en") for days in (0, 1, 2, 21, 400)]
    assert told == ["today", "yesterday", "2 days ago", "21 days ago", "400 days ago"]
    assert days_ago(21, "ru") == "21 день назад"
    assert (days(1, "en"), days(258, "ru")) == ("1 day", "258 дней")
    assert (day(date(2027, 1, 2), "en"), day(date(2027, 1, 2), "zh")) == (
        "2 January 2027",
        "2027年1月2日",
    )
