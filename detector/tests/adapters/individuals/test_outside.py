import json
from datetime import datetime, timedelta

import pytest

from aidetector.adapters.individuals import outside as outside_module
from aidetector.adapters.individuals.outside import OutsideSystems
from aidetector.contract.messages import COMMANDS, Happened, Known

NOON = datetime(2026, 10, 1, 12, 0, 0)
LONG_AGO = datetime(2026, 1, 1)


def at(second):
    return NOON + timedelta(seconds=second)


def happened(*events, kind="cow", place="Robot 1"):
    """What the application passes on, as it comes in: with a time zone."""
    return COMMANDS.validate_json(
        Happened(
            provider="agrigate",
            kind=kind,
            events=[
                {
                    "at": at(second).astimezone(),
                    "place": elsewhere[0] if elsewhere else place,
                    "what": what,
                    "individual": name,
                }
                for second, what, name, *elsewhere in events
            ],
        ).model_dump_json()
    )


@pytest.fixture
def outside(tmp_path):
    return OutsideSystems(tmp_path)


@pytest.fixture
def robots(outside):
    return outside.places("agrigate", "cow")


def test_a_place_names_who_it_identified_last(outside, robots):
    outside.happened(
        happened(
            (0, "identified", "73"),
            (30, "identified", "15", "Robot 2"),
            (60, "identified", "412"),
        )
    )
    assert robots.named("Robot 1", LONG_AGO, at(90)) == "412"
    assert robots.named("Robot 1", LONG_AGO, at(59)) == "73"
    assert robots.named("Robot 1", at(0), at(59)) is None
    assert robots.named("Robot 2", LONG_AGO, at(90)) == "15"
    assert robots.named("Robot 3", LONG_AGO, at(90)) is None
    # When it identified the next.
    assert robots.identified("Robot 1", LONG_AGO) == at(0)
    assert robots.identified("Robot 1", at(0)) == at(60)
    assert robots.identified("Robot 1", at(60)) is None


def test_a_place_is_busy_from_the_start_of_a_visit_until_its_end(outside, robots):
    outside.happened(
        happened(
            (0, "identified", "73"),
            (10, "visit_started", "73"),
            (400, "visit_ended", "73"),
            (430, "identified", "412"),
            (431, "refused", "412"),
            (500, "visit_started", "15"),
        )
    )
    assert not robots.serving("Robot 1", at(5))
    assert robots.serving("Robot 1", at(10))
    assert robots.serving("Robot 1", at(397))
    # The end may be told a little after the pictures show it.
    assert not robots.serving("Robot 1", at(398))
    assert not robots.serving("Robot 1", at(431))
    # A visit whose end was never told is over after twenty minutes.
    assert robots.serving("Robot 1", at(500 + 19 * 60))
    assert not robots.serving("Robot 1", at(500 + 20 * 60))
    # The place names whoever its last word was about.
    assert robots.named("Robot 1", LONG_AGO, at(420)) == "73"
    assert robots.named("Robot 1", LONG_AGO, at(499)) == "412"
    # It let out the one it served and the one it refused.
    assert robots.left("Robot 1", LONG_AGO) == [
        (at(400), "73", "visit_ended"),
        (at(431), "412", "refused"),
    ]
    assert robots.left("Robot 1", at(400)) == [(at(431), "412", "refused")]


def test_who_left_is_told_oldest_first_also_when_unnamed(outside, robots):
    outside.happened(happened((120, "visit_ended", "412"), (60, "refused", None)))
    outside.happened(happened((10, "visit_ended", "73")))
    assert robots.left("Robot 1", LONG_AGO) == [
        (at(10), "73", "visit_ended"),
        (at(60), "", "refused"),
        (at(120), "412", "visit_ended"),
    ]
    # One without a name is not who was named.
    assert robots.named("Robot 1", at(10), at(100)) is None


def test_what_a_place_said_over_an_hour_ago_is_forgotten(outside, robots):
    outside.happened(happened((0, "identified", "73"), (3601, "identified", "412")))
    assert robots.named("Robot 1", LONG_AGO, at(3600)) is None
    assert robots.named("Robot 1", LONG_AGO, at(3700)) == "412"


def test_each_kind_hears_only_of_its_own(outside, robots):
    outside.happened(happened((0, "identified", "73"), kind="goat"))
    assert robots.named("Robot 1", LONG_AGO, at(1)) is None
    goats = outside.places("agrigate", "goat")
    assert goats.named("Robot 1", LONG_AGO, at(1)) == "73"


def test_what_places_said_is_written_down_up_to_a_limit(outside, tmp_path, monkeypatch):
    outside.happened(happened((0, "visit_ended", "73"), (60, "refused", None)))
    first, second = (tmp_path / "cow" / "agrigate.jsonl").read_text().splitlines()
    line = json.loads(first)
    assert datetime.fromisoformat(line.pop("at")) == at(0).astimezone()
    assert datetime.fromisoformat(line.pop("heard")) > at(0).astimezone()
    assert line == {"place": "Robot 1", "what": "visit_ended", "individual": "73"}
    assert json.loads(second)["individual"] is None

    monkeypatch.setattr(outside_module, "JOURNAL_MAX", 400)
    for number in range(20):
        outside.happened(happened((number, "identified", "9"), kind="goat"))
    files = sorted((tmp_path / "goat").iterdir())
    assert [file.name for file in files] == ["agrigate.jsonl", "agrigate.jsonl.1"]
    assert all(file.stat().st_size <= 400 for file in files)


def known(*individuals, kind="cow"):
    return Known(
        provider="agrigate",
        kind=kind,
        individuals=[
            {
                "name": name,
                "numbers": numbers,
                "long_numbers": long,
                "facts": dict(facts),
            }
            for name, numbers, long, *facts in individuals
        ],
    )


def test_a_read_is_whoever_carries_it_once_a_system_says_who_there_are(outside):
    # As long as none does, what was read is the name.
    assert outside.carrying("cow", "5359") == "5359"
    outside.know(known())
    assert outside.carrying("cow", "5359") is None

    outside.know(
        known(
            ("45", [], ["NL67312246"]),
            ("87", ["7"], ["NL673129031"]),
            ("15", [], ["NL10000330"]),
            ("16", [], ["NL20000330"]),
        )
    )
    # A number it carries, or the end of a long one, of four or more.
    assert outside.carrying("cow", "7") == "87"
    assert outside.carrying("cow", "9031") == "87"
    assert outside.carrying("cow", "12246") == "45"
    assert outside.carrying("cow", "246") is None
    # Neither a name that nobody carries nor what two do.
    assert outside.carrying("cow", "45") is None
    assert outside.carrying("cow", "0330") is None
    # Of another kind nobody said who there are.
    assert outside.carrying("goat", "9031") == "9031"

    # The newest list is what holds.
    outside.know(known(("90", ["9031"], [])))
    assert outside.carrying("cow", "9031") == "90"
    assert outside.carrying("cow", "12246") is None


def test_facts_are_the_newest_of_whoever_has_the_name(outside):
    assert outside.facts("cow", "412") == {}
    milking = ("production", "83 days in milk")
    outside.know(known(("412", [], [], milking), ("87", [], [])))
    assert outside.facts("cow", "412") == {"production": "83 days in milk"}
    assert outside.facts("cow", "87") == {}
    assert outside.facts("goat", "412") == {}

    outside.know(known(("412", [], [], ("production", "84 days in milk"))))
    assert outside.facts("cow", "412") == {"production": "84 days in milk"}
