"""One alert of an individual per step, and never silence about another."""

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from aidetector.domain.models import (
    BoundingBox,
    Candidate,
    DetectionEvent,
    EventResult,
    Identification,
    Individual,
    Observation,
    ValidationResult,
    ValidationStatus,
    whose,
)
from aidetector.domain.policy import EventPolicy, Told

START = datetime(2026, 1, 1)
IMAGE = np.zeros((100, 100, 3), dtype=np.uint8)
HOUR = 3600
STEPS = (("tail_up",), ("waterbag", "legs", "head", "body"), ("calf",))
# Two cows beside each other, and in pixels of the picture a small sign at the
# end of either and one where they overlap.
PLACES = {"412": (0.1, 0.1, 0.5, 0.6), "233": (0.45, 0.1, 0.9, 0.6)}
SIGNS = {"412": (15, 50, 25, 62), "233": (70, 50, 80, 62), "both": (45, 50, 50, 60)}
AWAY = (2, 80, 12, 90)


def cow(name, number=1, known=True, place=None, seconds=range(20)):
    return Individual(
        number,
        "cow",
        "cow",
        "a" * 32,
        (Candidate(name, 0.8),),
        recognised=known,
        places=tuple(
            (START + timedelta(seconds=second), place or PLACES[name])
            for second in seconds
        ),
    )


def calving(start, *individuals, label="legs", box=SIGNS["412"], others=None):
    """An event of a picture a second with one sign, and in the pictures of
    `others` one more. The individuals are where they are from its start on."""
    later = timedelta(seconds=start)
    pictures = []
    for second in range(20):
        boxes = [BoundingBox(*box, label, 0.9)]
        if others and second in others[0]:
            boxes.append(BoundingBox(*others[1], label, 0.9))
        date = START + later + timedelta(seconds=second)
        pictures.append(Observation(date, IMAGE, {label: 0.9}, tuple(boxes)))
    return EventResult(
        DetectionEvent("pen", tuple(pictures)),
        ValidationResult(ValidationStatus.UNVALIDATED),
        id="a" * 32,
        detector="calving",
        identification=Identification(
            tuple(
                replace(one, places=tuple((at + later, it) for at, it in one.places))
                for one in individuals
            )
        ),
    )


def told(*results):
    one = Told(24 * HOUR, STEPS, lambda _: EventPolicy(min_frames=10))
    for result in results:
        one.tell(result)
    return one


@pytest.mark.parametrize(
    "sign, cow",
    [
        # As they were on pictures of calvings: a tail, legs, a body and a calf.
        ((0.44, 0.60, 0.55, 0.91), (0.35, 0.13, 0.67, 0.88)),
        ((0.42, 0.64, 0.47, 0.71), (0.39, 0.23, 0.85, 0.86)),
        ((0.23, 0.32, 0.37, 0.63), (0.23, 0.25, 0.78, 0.73)),
        ((0.52, 0.09, 0.68, 0.26), (0.53, 0.12, 0.88, 0.96)),
    ],
)
def test_a_small_sign_is_of_the_only_one_it_is_on(sign, cow):
    beside = (0.88, 0.1, 1.0, 0.9)
    assert whose(sign, {"cow": cow, "beside": beside}) == ["cow"]
    assert whose(sign, {"cow": cow, "over": (0.2, 0.05, 0.9, 0.97)}) == []


def test_a_box_is_of_those_inside_it_and_not_of_a_neighbour_it_overlaps():
    places = {"up": (0.3, 0.1, 0.6, 0.5), "under": (0.4, 0.3, 0.8, 0.7)}
    beside = {"beside": (0.0, 0.2, 0.55, 1.0)}
    assert whose((0.3, 0.1, 0.8, 0.7), places | beside) == ["up", "under"]


def test_a_step_is_told_once_a_day_and_every_step_by_itself():
    one = told(calving(0, cow("412"), label="waterbag"))

    def knows(label, after=HOUR):
        return one.knows(calving(after, cow("412"), label=label))

    assert knows("waterbag") and knows("head")
    assert not knows("calf") and not knows("tail_up")
    # A class in no step alerts as ever.
    assert not knows("mounting")
    assert not knows("waterbag", after=24 * HOUR + 60)


def test_what_repeats_does_not_make_the_silence_longer():
    one = told(calving(0, cow("412")), calving(20 * HOUR, cow("412")))
    assert not one.knows(calving(25 * HOUR, cow("412")))


@pytest.mark.parametrize(
    "individuals, box",
    [
        ((), SIGNS["412"]),
        ((cow("412", known=False),), SIGNS["412"]),
        ((cow("412"),), AWAY),
        ((cow("412"), cow("233", 2)), SIGNS["both"]),
    ],
    ids=["nobody", "a guess", "beside her", "one of two"],
)
def test_a_sign_that_is_not_surely_hers_is_always_news(individuals, box):
    one = told(calving(0, cow("412")), calving(HOUR, *individuals, box=box))
    assert not one.knows(calving(2 * HOUR, *individuals, box=box))


def test_another_calving_beside_her_is_news_once_it_is_an_event_by_itself():
    one = told(calving(0, cow("412")))
    for pictures, silent in ((range(9), True), (range(10), False)):
        for who in ((), (cow("233", 2),), (cow("233", 2, known=False),)):
            others = pictures, SIGNS["233"]
            result = calving(HOUR, cow("412"), *who, others=others)
            assert one.knows(result) is silent


def test_a_few_pictures_of_a_sign_do_not_silence_an_individual():
    both = cow("412"), cow("233", 2)
    one = told(calving(0, *both, others=(range(9), SIGNS["233"])))
    assert one.knows(calving(HOUR, *both))
    assert not one.knows(calving(HOUR, *both, box=SIGNS["233"]))


def test_one_that_is_lost_for_a_while_or_gets_another_number_stays_known():
    one = told(calving(0, cow("412")))
    parts = cow("412", 1, seconds=range(4)), cow("412", 7, seconds=range(15, 20))
    assert one.knows(calving(HOUR, *parts))


def test_a_calf_that_is_followed_itself_does_not_hide_whose_it_is():
    calf = cow("412", 9, known=False, place=(0.15, 0.5, 0.25, 0.62))
    one = told(calving(0, cow("412"), calf, label="calf"))
    assert one.knows(calving(HOUR, cow("412"), calf, label="calf"))
    assert not one.knows(calving(HOUR, calf, label="calf"))


def test_a_clock_that_is_set_back_ends_the_silence():
    one = told(calving(HOUR, cow("412")))
    assert not one.knows(calving(0, cow("412")))
