"""Doubting the names of providers, on made-up embeddings."""

from dataclasses import replace

import numpy as np
import pytest

from aidetector.adapters.individuals.outliers import find_outliers, find_suspects
from aidetector.adapters.individuals.scoring import Gallery
from tests.adapters.individuals.helpers import direction, embedded

AXES = np.eye(16)
# What all pictures of the place share.
PLACE = np.full(16, 2.0)


def looks(coat, seed=0, count=3):
    """Pictures of the individual with a coat."""
    random = np.random.default_rng((coat, seed))
    return [
        direction(*(PLACE + AXES[coat] + 0.02 * random.standard_normal(16)))
        for _ in range(count)
    ]


def named(name, day, coat):
    return replace(embedded(name, day, *looks(coat, day)), provided=True)


def herd(names, days=3):
    """Names 10, 20 and on, each with its own coat."""
    return [
        named(str(10 * coat), day, coat)
        for coat in range(1, names + 1)
        for day in range(1, days + 1)
    ]


def test_a_sighting_that_looks_like_another_name_than_it_has_is_one():
    right = herd(4)
    assert find_outliers(right) == {}
    wrong = named("10", 4, 2)
    assert find_outliers([*right, wrong]) == {wrong.id: "20"}


def test_a_persons_word_is_never_doubted():
    wrong = replace(named("10", 4, 2), provided=False)
    assert find_outliers([*herd(4), wrong]) == {}
    assert find_outliers([replace(one, provided=False) for one in herd(4)]) == {}


def test_between_two_names_nobody_can_say_which_is_wrong():
    assert find_outliers([*herd(2), named("10", 4, 2)]) == {}


@pytest.mark.parametrize("names", [4, 6])
def test_a_second_name_for_one_that_is_known_is_doubted_in_a_herd(names):
    second = named("99", 4, 2)
    found = find_outliers([*herd(names), second])
    assert found == ({second.id: "20"} if names == 6 else {})


def test_a_second_name_waits_for_another_day_to_agree_with_the_first():
    second = named("99", 2, 2)
    # 20 was seen on one day only, and twice then.
    once = [one for one in herd(6) if one.name != "20" or one.day == "2026-10-01"]
    again = replace(embedded("20", 1, *looks(2, 9)), id="again", provided=True)
    assert find_outliers([*once, again, second]) == {}


def test_one_that_looks_like_nobody_else_is_not_doubted():
    assert find_outliers([*herd(6), named("99", 4, 9)]) == {}


def test_a_name_keeps_the_sighting_that_may_well_be_right():
    # Each sighting of 10 looks like another individual, and the first like
    # one that has two names: she may be a third.
    of_10 = [named("10", day, day + 1) for day in (1, 2, 3)]
    others = [one for one in herd(6) if one.name != "10"]
    twice = [named("21", day, 2) for day in (4, 5, 6)]
    found = find_outliers([*others, *twice, *of_10])
    assert found == {of_10[1].id: "30", of_10[2].id: "40"}


def test_suspects_look_like_someone_else_to_the_gallery_they_are_in():
    right = herd(4)
    wrong = named("99", 4, 2)
    person = replace(embedded("98", 5, *looks(3, 8)), provided=False)
    sightings = [*right, wrong, person]
    gallery = Gallery.of(sightings)
    found = find_suspects(sightings, gallery, 0.3)
    assert found[wrong.id] == "20"
    assert person.id not in found
    # Without a threshold nobody is recognised as anyone.
    assert find_suspects(sightings, gallery, None) == {}
    assert find_suspects([person], Gallery.of([person]), 0.3) == {}
