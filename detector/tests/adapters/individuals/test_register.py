"""What the individuals of a kind are called, and which sightings are kept."""

import json
from time import sleep

import pytest

from aidetector.adapters.individuals import register as register_module
from aidetector.application.ports import IdentificationUnavailable
from tests.adapters.individuals.helpers import keep, provided, register_of, saved, say

# Names


def test_a_persons_name_comes_before_a_providers(tmp_path):
    register = register_of(tmp_path)
    kept, own, taken, thrown = (keep(register, "87", "412") for _ in range(4))
    nameless = keep(register, None, "412")
    say(
        register,
        {own: "412"},
        unnamed=[taken, thrown],
        # A name, whoever gave it, keeps a sighting from being thrown away.
        discarded=[kept, own, thrown],
    )
    names = register.names()
    assert names.called == {kept: "87", own: "412"}
    assert names.provided == {kept}
    assert names.discarded == {thrown}
    assert (names.person(own), names.person(kept)) == ("412", None)
    # What was thrown away is gone too, and nothing else changed, so it is the
    # same again.
    register.flush()
    assert register.names(latest=True) is names
    assert nameless not in names.called


def test_who_got_another_number_goes_by_that_and_the_given_names_stay(tmp_path):
    register = register_of(tmp_path)
    hers, own, since = (keep(register, "3055", "412") for _ in range(3))
    before = keep(register, "6", "87")
    say(register, {own: "3055"})
    file = register.folder.path / "numbers.json"
    moved = {"was": "3055", "now": "6"}
    file.write_text(
        json.dumps(
            {
                "renumbered": {
                    hers: moved,
                    own: moved,
                    before: {"was": "6", "now": "6 (2026-12-31)"},
                    # Given another name since.
                    since: {"was": "12", "now": "13"},
                }
            }
        )
    )
    called = {hers: "6", own: "6", before: "6 (2026-12-31)", since: "3055"}
    assert register.names().called == called
    # What is written since leaves the names as they were given.
    late = keep(register, "6", "412")
    assert register.names().called == called | {late: "6"}
    assert provided(register)[hers] == "3055"
    # Also for a next run, and one that does not understand the file.
    assert register_of(tmp_path).names().called == called | {late: "6"}
    file.write_text("{")
    assert register.names().called[hers] == "3055"


def test_names_that_cannot_be_read_leave_those_of_before(tmp_path, caplog):
    register = register_of(tmp_path)
    sighting = keep(register, None, "412")
    say(register, {sighting: "412"})
    before = register.names()
    (register.folder.path / "names.json").write_text('{"names": {"x": "412"}}')
    assert register.names() is before
    assert register.names() is before
    assert caplog.text.count("Going by the names of before") == 1
    # Who needs the latest is told.
    with pytest.raises(IdentificationUnavailable, match="invalid"):
        register.names(latest=True)


def test_a_name_that_is_withdrawn_is_taken_off_and_the_sighting_kept_a_while(
    tmp_path,
):
    register = register_of(tmp_path)
    first, second, third = (keep(register, "412", "412") for _ in range(3))
    register.withdraw([first])
    assert provided(register).keys() == {second, third}
    assert saved(register) == {first, second, third}
    # Or it is thrown away, unless a person has named it since.
    say(register, {second: "412"})
    register.withdraw([second, third], discard=True)
    assert provided(register) == {}
    assert saved(register) == {first, second}


def test_a_job_can_still_leave_another_while_the_register_closes(tmp_path):
    register = register_of(tmp_path)
    done = []

    def job():
        sleep(0.05)
        register.worker.submit(lambda: done.append(True))

    register.worker.submit(job)
    register.close()
    assert done


# Which sightings there are


def test_a_sighting_without_a_name_is_kept_for_a_while(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(register_module, "monotonic", lambda: clock[0])
    shown = set()
    register = register_of(tmp_path, recorded=lambda: shown)
    named, recorded, held, nameless = (
        keep(register, name, "412") for name in ("412", None, None, None)
    )
    shown.add(recorded)
    register.tidy()
    assert saved(register) == {named, recorded, held, nameless}

    # One that is still seen, or that a person has just taken a name off.
    clock[0] += register_module.GRACE / 2
    register.hold([held])
    clock[0] += register_module.GRACE / 2
    register.tidy()
    assert saved(register) == {named, recorded, held}

    # Nothing goes while the recordings cannot be read.
    clock[0] += register_module.GRACE

    def unreadable():
        raise OSError("disk busy")

    register._recorded = unreadable
    with pytest.raises(IdentificationUnavailable, match="disk busy"):
        register.tidy()
    assert saved(register) == {named, recorded, held}


def test_a_sighting_a_person_threw_away_goes_at_once(tmp_path):
    shown = set()
    register = register_of(tmp_path, recorded=lambda: shown)
    named, thrown, taken, waiting = (
        keep(register, name, "412") for name in (None, None, "87", None)
    )
    shown.add(thrown)
    register.names()
    say(register, {named: "412"}, unnamed=[taken], discarded=[named, thrown, taken])
    register.names()
    register.flush()
    assert saved(register) == {named, waiting}
    assert provided(register) == {}
