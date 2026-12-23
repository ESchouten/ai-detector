"""Keeping what tracks are compared with up to date, off the caller's thread."""

from threading import Event

import pytest

from aidetector.adapters.individuals import galleries as galleries_module
from aidetector.adapters.individuals.folder import Folder
from aidetector.adapters.individuals.galleries import Galleries
from aidetector.individuals.calibration import Answer, Calibration
from aidetector.individuals.names import Names
from aidetector.individuals.scoring import NOTHING
from tests.adapters.individuals.helpers import (
    COATS,
    at,
    herd,
    keep,
    register_of,
    say,
)


class Setting:
    """Sets the thresholds it is told to instead of calculating them, once it
    is `released`, and knows of how many sightings."""

    def __init__(self, monkeypatch, *thresholds):
        self.thresholds = iter(thresholds)
        self.begun, self.released = Event(), Event()
        self.asked = []
        monkeypatch.setattr(galleries_module, "calibrate", self)
        monkeypatch.setattr(galleries_module, "LARGE", 1)

    def __call__(self, sightings, precision, stopped):
        self.asked.append(len(sightings))
        self.begun.set()
        assert self.released.wait(5)
        return Calibration(precision, (Answer("", "", "", next(self.thresholds)),))


def test_a_name_counts_from_when_it_is_given(tmp_path):
    register = register_of(tmp_path)
    assert register.known(latest=True).colour.gallery.names == ()
    herd(register)
    known = register.known(latest=True)
    assert known.colour.gallery.names == tuple(sorted(COATS))
    assert known.colour.threshold is not None
    # The same until something changes that it is made of.
    keep(register, None, "412")
    assert register.known(latest=True) is known
    say(register, {"f" * 32: "gone"})
    assert register.known(latest=True).colour is known.colour


def test_who_does_not_need_the_latest_gets_what_there_is(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    assert register.known().colour.gallery.names == ()
    register.flush()
    assert register.known().colour.gallery.names == tuple(sorted(COATS))


def test_galleries_that_take_long_leave_time_for_other_work(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(galleries_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(galleries_module, "RESTING", 10)
    made = []

    def named(names, grey):
        clock[0] += 2
        made.append(names)
        return []

    galleries = Galleries(named, Folder(tmp_path), "model", 0.99)
    first, second, third = Names(), Names(), Names()
    galleries.known(first, False)
    galleries.flush()
    assert made == [first] and made[0] is first
    # They took two seconds, so the next are made after eighteen more.
    clock[0] += 17
    galleries.known(second, False)
    galleries.flush()
    assert len(made) == 1
    # Who needs the latest does not wait for that.
    galleries.known(second, True)
    assert made[-1] is second
    clock[0] += 18
    galleries.known(third, False)
    galleries.flush()
    assert made[-1] is third
    galleries.close()


def test_an_event_goes_by_what_there_is_when_galleries_take_too_long(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(galleries_module, "PATIENCE", 0.01)
    ready = Event()

    def named(names, grey):
        assert ready.wait(5)
        return []

    galleries = Galleries(named, Folder(tmp_path), "model", 0.99)
    before = galleries.known(Names(), True)
    assert before is NOTHING
    assert "the new ones take long" in caplog.text
    ready.set()
    galleries.close()


def test_those_in_infrared_light_are_compared_in_grey_with_all(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    assert register.known(latest=True).infrared is None
    # Once there is a sighting in infrared light, also without a name.
    keep(register, None, "412", infrared=True)
    known = register.known(latest=True)
    assert known.infrared.gallery.names == known.colour.gallery.names
    # A sighting in infrared light is compared in grey only.
    keep(register, "9", (200, 200, 200), infrared=True)
    known = register.known(latest=True)
    assert "9" in known.infrared.gallery.names
    assert "9" not in known.colour.gallery.names


def test_one_that_contradicts_its_name_is_left_out(tmp_path, caplog):
    caplog.set_level("INFO")
    register = register_of(tmp_path)
    for number in range(3):
        for day in (1, 2, 3):
            keep(register, str(30 + number), (40 * number, 90, 0), at(0, day))
    herd(register, days=(20, 21, 22))
    wrong = keep(register, "9", "412", at(0, day=5))
    keep(register, None, "412", infrared=True)
    known = register.known(latest=True)
    assert known.outliers == {wrong: "412"}
    for compared in (known.colour, known.infrared):
        assert "9" not in compared.gallery.names
    assert f"contradict their name: {wrong[:8]} looks like 412" in caplog.text
    # Not once a person says that it is right.
    say(register, {wrong: "9"})
    known = register.known(latest=True)
    assert known.outliers == {}
    assert "9" in known.colour.gallery.names


# In a large gallery, setting the threshold takes minutes


def test_the_last_threshold_stands_while_the_next_is_set(tmp_path, monkeypatch):
    setting = Setting(monkeypatch, 0.4, 0.6)
    register = register_of(tmp_path)
    herd(register)
    assert register.known(latest=True).colour.threshold is None
    assert setting.begun.wait(5)
    setting.released.set()
    register.flush()
    assert register.known().colour.threshold == 0.4

    # One sighting more among eight asks for the next.
    setting.released.clear()
    setting.begun.clear()
    keep(register, "412", "412")
    assert register.known(latest=True).colour.threshold == 0.4
    assert setting.begun.wait(5)
    # A name given meanwhile is compared with at once, and too few for another.
    monkeypatch.setattr(galleries_module, "GROWN", 1)
    keep(register, "9", (90, 90, 0))
    known = register.known(latest=True)
    assert known.colour.threshold == 0.4
    assert "9" in known.colour.gallery.names
    setting.released.set()
    register.flush()
    assert register.known().colour.threshold == 0.6
    assert register.known().colour.gallery is known.colour.gallery
    assert setting.asked == [8, 9]


def test_what_a_person_changes_sets_the_threshold_again(tmp_path, monkeypatch):
    monkeypatch.setattr(galleries_module, "GROWN", 1)
    setting = Setting(monkeypatch, 0.4, 0.6)
    register = register_of(tmp_path)
    herd(register)
    sighting = keep(register, "9", "412")
    register.known(latest=True)
    assert setting.begun.wait(5)
    # What is being set is given up: it asks with the old name.
    say(register, {sighting: "412"})
    assert register.known(latest=True).colour.threshold is None
    setting.released.set()
    register.flush()
    assert register.known().colour.threshold == 0.6
    assert setting.asked == [9, 9]


def test_a_run_starts_with_the_threshold_an_earlier_one_set(tmp_path, monkeypatch):
    setting = Setting(monkeypatch, 0.4, 0.6, 0.7)
    setting.released.set()
    first = register_of(tmp_path)
    herd(first)
    first.known(latest=True)
    first.flush()
    first.close()

    setting.released.clear()
    again = register_of(tmp_path)
    assert again.known(latest=True).colour.threshold == 0.4
    setting.released.set()
    again.flush()
    assert again.known().colour.threshold == 0.6
    again.close()

    # It says nothing about another precision.
    other = register_of(tmp_path, precision=0.9)
    setting.released.clear()
    assert other.known(latest=True).colour.threshold is None
    setting.released.set()
    other.close()


def test_closing_does_not_wait_for_a_threshold(tmp_path, monkeypatch):
    asked = []

    def calibrate(sightings, precision, stopped):
        asked.append(stopped)
        while not stopped():
            pass
        return Calibration(precision)

    monkeypatch.setattr(galleries_module, "calibrate", calibrate)
    monkeypatch.setattr(galleries_module, "LARGE", 1)
    register = register_of(tmp_path)
    herd(register)
    register.known(latest=True)
    register.close()
    assert len(asked) == 1


@pytest.mark.parametrize("large", [50, 1])
def test_a_small_and_a_large_herd_are_told_the_same(tmp_path, monkeypatch, large):
    monkeypatch.setattr(galleries_module, "LARGE", large)
    register = register_of(tmp_path)
    herd(register)
    register.known(latest=True)
    register.flush()
    known = register.known()
    assert known.colour.threshold == pytest.approx(0.747, abs=0.001)
    assert known.suspects == {}
