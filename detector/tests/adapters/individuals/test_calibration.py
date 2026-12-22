"""Setting the naming threshold from named sightings, on made-up embeddings."""

from dataclasses import replace

import numpy as np
import pytest

from aidetector.adapters.individuals import calibration as calibration_module
from aidetector.adapters.individuals.calibration import (
    ANSWERS,
    ASKED_MAX,
    INFRARED_MIN,
    Answer,
    Calibration,
    calibrate,
)
from aidetector.adapters.individuals.scoring import Gallery
from tests.adapters.individuals.helpers import direction, embedded


def answer(score, right=True):
    return Answer("a" * 32, "412", "412" if right else "233", score)


def barn(names, days, noise=0.2, pictures=2, dims=32, seed=0):
    """Individuals that each look like themselves on every day."""
    random = np.random.default_rng(seed)
    coats = random.standard_normal((names, dims))
    return [
        embedded(
            f"{name:03d}",
            day,
            *(
                direction(*(coats[name] + noise * random.standard_normal(dims)))
                for _ in range(pictures)
            ),
        )
        for day in range(1, days + 1)
        for name in range(names)
    ]


def asked(monkeypatch):
    """The galleries that the check asks against."""
    galleries = []

    class Watched(Gallery):
        @classmethod
        def of(cls, sightings, centre=None):
            galleries.append(list(sightings))
            return Gallery.of(sightings, centre)

    monkeypatch.setattr(calibration_module, "Gallery", Watched)
    return galleries


def test_the_threshold_is_the_lowest_score_from_which_enough_names_are_right():
    answers = (answer(0.9), answer(0.8), answer(0.7, False), answer(0.6))
    assert Calibration(0.99, answers).threshold == 0.8
    # Three of four are right from 0.6 on.
    assert Calibration(0.75, answers).threshold == 0.6
    # Equal scores are named together, so a wrong one among them counts.
    tied = (answer(0.9), answer(0.8), answer(0.8, False))
    assert Calibration(0.99, tied).threshold == 0.9
    assert Calibration(0.99, (answer(0.9, False), answer(0.8))).threshold is None
    assert Calibration(0.99).threshold is None


def test_it_says_why_there_is_no_threshold():
    assert "named on two occasions" in str(Calibration(0.99))
    wrong = Calibration(0.99, (answer(0.9, False), answer(0.8)))
    assert str(wrong) == (
        "not set: at most 50.0% of the names are right, "
        "for aaaaaaaa of 412 looks like 233"
    )
    assert str(Calibration(0.5, (answer(0.8),))) == "0.800"


def test_there_is_none_until_two_individuals_are_named_on_two_occasions():
    assert calibrate([], 0.99).threshold is None
    assert calibrate(barn(4, 1), 0.99).answers == ()
    assert calibrate(barn(1, 3), 0.99).answers == ()
    assert calibrate(barn(4, 2), 0.99).threshold is not None


def test_a_sighting_is_never_asked_against_those_of_its_own_occasion(monkeypatch):
    galleries = asked(monkeypatch)
    herd = barn(6, 3)
    calibrate(herd, 0.99)
    assert galleries
    for sightings in galleries:
        assert len({sighting.day for sighting in sightings}) == 2


def test_some_names_are_withheld_as_strangers_each_as_often(monkeypatch):
    galleries = asked(monkeypatch)
    herd = barn(10, 2)
    result = calibrate(herd, 0.99)
    names = {sighting.name for sighting in herd}
    # Two of five blocks of two at a time.
    withheld = [names - {s.name for s in sightings} for sightings in galleries]
    assert {len(one) for one in withheld} == {4}
    counts = {sum(name in one for one in withheld) for name in names}
    assert len(counts) == 1
    # A stranger has no right answer.
    strangers = [one for one in result.answers if not one.right]
    assert len(strangers) >= 0.4 * len(result.answers)


def test_without_three_to_withhold_from_all_stay(monkeypatch):
    galleries = asked(monkeypatch)
    calibrate(barn(4, 2), 0.99)
    # One at a time.
    assert {len({s.name for s in sightings}) for sightings in galleries} == {3}


def test_sightings_named_by_a_yes_are_compared_against_and_not_asked():
    herd = barn(6, 3)
    yes = [replace(one, asks=one.day != "2026-10-02") for one in herd]
    asking = {one.sighting for one in calibrate(yes, 0.99).answers}
    assert asking == {one.id for one in yes if one.asks}
    assert calibrate([replace(one, asks=False) for one in herd], 0.99).answers == ()


def test_a_herd_seen_on_one_day_is_asked_by_the_hour():
    def hourly(hours):
        return [
            replace(one, seen=f"2026-10-01T{8 + int(one.day[-2:]):02d}:30:00")
            for one in barn(6, hours)
        ]

    assert calibrate(hourly(2), 0.99).answers == ()
    assert calibrate(hourly(3), 0.99).threshold is not None


def test_infrared_sightings_ask_alone_once_there_are_enough():
    def herd(infrared):
        return [replace(one, infrared=i < infrared) for i, one in enumerate(barn(9, 4))]

    some = calibrate(herd(INFRARED_MIN - 1), 0.99)
    assert len({one.sighting for one in some.answers}) == 36
    enough = herd(INFRARED_MIN)
    asking = {one.sighting for one in calibrate(enough, 0.99).answers}
    assert asking == {one.id for one in enough if one.infrared}


def test_a_large_herd_is_asked_about_a_part_of_its_sightings_always_the_same():
    herd = barn(40, 14, noise=0.6, pictures=1, dims=16)
    result = calibrate(herd, 0.9)
    asking = {one.sighting for one in result.answers}
    assert len(asking) <= ASKED_MAX
    assert ANSWERS <= len(result.answers) <= 5 * ASKED_MAX
    backwards = calibrate(herd[::-1], 0.9)
    assert {one.sighting for one in backwards.answers} == asking
    assert backwards.threshold == pytest.approx(result.threshold, abs=1e-4)


def test_it_gives_up_when_told_to():
    looks = iter([False, False, True])
    assert calibrate(barn(6, 3), 0.99, lambda: next(looks)).answers == ()
    assert next(looks, None) is None
