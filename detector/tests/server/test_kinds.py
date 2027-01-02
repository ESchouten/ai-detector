"""What a kind is called, and what its texts tell of one that a system knows."""

import json
import re
from datetime import date

import pytest
from pydantic import ValidationError

from aidetector.server.settings.kinds import Fact, Kind, Milestone, Teller
from aidetector.server.settings.presets import (
    Presets,
    bundled_directory,
    classes_of,
    with_modes,
)
from aidetector.server.texts import LANGUAGES

TODAY = date(2026, 12, 24)
FILES = {
    path.stem: json.loads(path.read_text("utf-8"))
    for path in (bundled_directory() / "kind").glob("*.json")
}
COW = Kind.model_validate(FILES["cow"])
TRUCK = {
    "presets": {"arrival": ["load", "due"]},
    "facts": {
        "load": ["load"],
        "due": [{"when": {"state": "away"}}, {"when": {"stops": 0}, "say": "direct"}],
    },
    "page": {"driver": "{driver}", "service": "{serviced:ago}", "due": "{due:days}"},
    "moments": {"service": "serviced", "seen_with": "daysSinceWash"},
    "since": "driver",
    "words": {
        "en": {
            **{"one": "truck", "a": "a truck", "many": "trucks"},
            "texts": {
                "load": "{tonnes} t of {cargo}",
                "direct": "Without a stop",
                "driver": "Driver",
                "service": "Last service",
                "due": "Next service in",
                "seen_with": "Washed for {driver}",
            },
            "values": {"cargo": {"gravel": "gravel"}},
        },
        "nl": {
            **{"one": "vrachtwagen", "a": "een vrachtwagen", "many": "vrachtwagens"},
            "texts": {"load": "{tonnes} ton {cargo}", "driver": "Chauffeur"},
            "values": {"cargo": {"gravel": "grind"}},
        },
    },
}


def teller(kind, language="en"):
    return Teller(kind, language, TODAY)


def of_truck(language, **fields):
    return teller(Kind.model_validate(TRUCK), language), fields


@pytest.mark.parametrize("kind", FILES)
def test_a_kind_that_comes_with_the_app_has_all_its_words_in_every_language(
    kind, tmp_path
):
    def shape(words):
        """Its keys, and the fields that each of its texts takes in."""
        if isinstance(words, str):
            return sorted(re.findall(r"\{.*?\}", words))
        return {key: shape(value) for key, value in words.items()}

    file = FILES[kind]
    assert set(file["words"]) == set(LANGUAGES)
    for language, words in file["words"].items():
        assert shape(words) == shape(file["words"]["en"]), language
    told = {fact for facts in file["presets"].values() for fact in facts}
    assert told <= set(file["facts"])
    # A person chooses which of these a detector looks for.
    found = Presets(tmp_path, preview=True).detectors.all()
    its = {id: preset for id, preset in found.items() if preset.kind == kind}
    chosen = {name for preset in its.values() for name in classes_of(preset)}
    assert set(file["hints"]) <= chosen == set(file["words"]["en"]["classes"])
    # The app itself has words for the lighter mode of any preset.
    modes = {mode for each in with_modes(its).values() for mode in each}
    assert set(file["words"]["en"]["modes"]) == modes - {"low-power"}


@pytest.mark.parametrize(
    ("cow", "told"),
    [
        (
            {
                "production": "dry",
                "daysInMilk": 340,
                "reproduction": "pregnant",
                "pregnantDays": 258,
                "daysSinceInsemination": 258,
                "expectedCalving": "2027-01-15",
            },
            {
                "production": "Dry",
                "fertility": "258 days pregnant",
                "expected_calving": "Expected to calve: 15 Jan 2027",
            },
        ),
        # She was inseminated for the calf she has now.
        (
            {
                "production": "milking",
                "daysInMilk": 4,
                "reproduction": "open",
                "daysSinceInsemination": 284,
                "inseminationsThisLactation": 0,
            },
            {"production": "4 days in milk", "fertility": "Not inseminated"},
        ),
        (
            {
                "production": "milking",
                "daysInMilk": 90,
                "lactation": 3,
                "reproduction": "open",
                "daysSinceInsemination": 40,
                "inseminationsThisLactation": 1,
            },
            {
                "production": "90 days in milk",
                "fertility": "Not pregnant",
                "inseminated": "Inseminated 40 days ago",
                "lactation": "Lactation 3",
            },
        ),
        # Said once: it is said with how long ago, where that is known.
        (
            {"reproduction": "inseminated", "daysSinceInsemination": 21},
            {"inseminated": "Inseminated 21 days ago"},
        ),
        (
            {"production": "young", "reproduction": "inseminated"},
            {"production": "Young stock", "inseminated": "Inseminated"},
        ),
        ({"production": "unknown", "reproduction": "unknown"}, {}),
    ],
)
def test_an_alert_can_tell_where_a_cow_is_between_two_calvings(cow, told):
    assert teller(COW).facts(cow) == told


def test_the_page_of_a_cow_has_what_is_known_of_her_and_leaves_out_the_rest():
    cow = {
        "name": "janna 4",
        "lactation": 3,
        "calvingDate": "2026-11-12",
        "reproduction": "inseminated",
        "daysSinceInsemination": 1,
        "expectedCalving": "2027-08-29",
    }
    told = teller(COW, "nl")
    assert [(fact.name, fact.value) for fact in told.page(cow)] == [
        ("Naam", "Janna 4"),
        ("Lactatienummer", "3"),
        ("Laatst gekalfd", "Do 12 nov"),
        ("Vruchtbaarheid", "Geïnsemineerd"),
        ("Sinds laatste inseminatie", "1 dag"),
        ("Verwacht te kalven", "29 aug 2027"),
    ]
    assert told.since(cow) == "Sinds afkalven"
    assert told.moments(cow) == [
        Milestone(name="Laatst gekalfd", on=date(2026, 11, 12)),
        Milestone(name="Geïnsemineerd", on=date(2026, 12, 23)),
    ]
    assert (told.page({}), told.moments({}), told.since({})) == ([], [], None)


def test_any_kind_tells_what_a_system_knows_in_texts_of_its_own():
    dutch, fields = of_truck(
        "nl", tonnes=31.5, cargo="gravel", stops=0, serviced="2026-12-03", due=-9
    )
    # A text that a language does not have is told in English.
    assert dutch.facts(fields) == {"load": "31,5 ton grind", "due": "Without a stop"}
    assert dutch.page(fields) == [
        Fact(name="Last service", value="21 dagen geleden"),
        Fact(name="Next service in", value="9 dagen"),
    ]
    english, fields = of_truck("en", driver="Kim", daysSinceWash=2, state="away")
    assert english.page(fields) == [Fact(name="Driver", value="Kim")]
    [washed] = english.moments(fields)
    assert washed == Milestone(name="Washed for Kim", on=date(2026, 12, 22))
    assert english.since(fields) is None


@pytest.mark.parametrize(
    "fields",
    [
        {"tonnes": 3},
        # There is no word for it.
        {"tonnes": 3, "cargo": "x-17"},
        {"state": "away", "stops": 0},
        {"serviced": "soon", "due": "later"},
    ],
)
def test_a_text_with_something_in_it_that_is_not_known_is_left_out(fields):
    truck, _ = of_truck("en")
    assert (truck.facts(fields), truck.page(fields)) == ({}, [])


@pytest.mark.parametrize(
    ("change", "fault"),
    [
        ({"page": {"weight": "{tonnes}"}}, "no text in English for weight"),
        ({"since": "bought"}, "no text in English for bought"),
        ({"facts": {"load": ["wieght"]}}, "no text in English for wieght"),
        ({"page": {"driver": "{due:weeks}"}}, "due cannot be told as weeks"),
        ({"words": {"nl": TRUCK["words"]["nl"]}}, "it needs words in English"),
        ({"tag": "<script>"}, "tag"),
    ],
)
def test_a_file_that_cannot_be_told_from_says_what_is_wrong(change, fault):
    with pytest.raises(ValidationError, match=fault):
        Kind.model_validate(TRUCK | change)
