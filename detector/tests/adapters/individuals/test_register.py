"""The folder of named individuals and saved sightings."""

from pathlib import Path

import numpy as np
import pytest

from aidetector.adapters.individuals import register as register_module
from aidetector.adapters.individuals.records import (
    CameraSeen,
    Finding,
    Floor,
    Given,
    SeenIndividual,
)
from aidetector.application.ports import IdentificationUnavailable
from tests.adapters.individuals.helpers import (
    COATS,
    at,
    content,
    herd,
    keep,
    provided,
    register_of,
    saved,
    say,
)

ROBOT = Given(name="412", by="robot")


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
    # Nothing changed, so it is the same again.
    assert register.names(latest=True) is names
    assert nameless not in names.called


def test_names_that_cannot_be_read_leave_those_of_before(tmp_path, caplog):
    register = register_of(tmp_path)
    sighting = keep(register, None, "412")
    say(register, {sighting: "412"})
    before = register.names()
    (register.directory / "names.json").write_text('{"names": {"x": "412"}}')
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


# Sightings


def test_a_sighting_is_published_whole_with_its_embeddings(tmp_path):
    register = register_of(tmp_path)
    sighting = keep(register, "412", "412")
    folder = register.sightings / sighting
    vectors = f"vectors-{register.model.key}.npy"
    assert {file.name for file in folder.iterdir()} == {
        "crop-1.jpg",
        "sighting.json",
        vectors,
    }
    assert np.load(folder / vectors).shape == (1, 3)
    assert not any((register.sightings / ".pending").iterdir())


def test_a_folder_that_is_refused_for_a_moment_is_put_in_place_again(
    tmp_path, monkeypatch
):
    register = register_of(tmp_path)
    monkeypatch.setattr(register_module, "REFUSED", (0, 0))
    rename, refusals = Path.rename, iter([True, True])

    def busy(folder, target):
        """Windows, while another program reads a file just written."""
        if next(refusals, False):
            raise PermissionError(13, "Access is denied", str(folder))
        return rename(folder, target)

    monkeypatch.setattr(Path, "rename", busy)
    sighting = keep(register, "412", "412")
    assert saved(register) == {sighting}

    # Refused for good, the failure is told, and nothing is left behind.
    refusals = iter([True] * 3)
    with pytest.raises(IdentificationUnavailable, match="Cannot save sighting"):
        keep(register, "412", "412")
    assert saved(register) == {sighting}
    assert not any((register.sightings / ".pending").iterdir())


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
    with pytest.raises(IdentificationUnavailable, match="clean up"):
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


# What tracks are compared with


def test_sightings_are_embedded_again_for_another_model(tmp_path):
    register = register_of(tmp_path)
    sighting = keep(register, "412", "412")
    other = register_of(
        tmp_path, metadata={"mean": "0.5,0.5,0.5", "std": "0.25,0.25,0.25"}
    )
    assert other.model.key != register.model.key
    assert other.known(latest=True).colour.gallery.names == ("412",)
    folder = register.sightings / sighting
    [own] = np.load(folder / f"vectors-{other.model.key}.npy")
    [before] = np.load(folder / f"vectors-{register.model.key}.npy")
    assert not np.allclose(own, before, atol=0.05)


@pytest.mark.parametrize("content", [b"", b"no numbers"])
def test_embeddings_that_cannot_be_read_are_made_again(tmp_path, content):
    register = register_of(tmp_path)
    sighting = keep(register, "412", "412")
    stored = register.sightings / sighting / f"vectors-{register.model.key}.npy"
    before = np.load(stored)
    stored.write_bytes(content)
    assert register.known(latest=True).colour.gallery.names == ("412",)
    assert np.load(stored) == pytest.approx(before, abs=0.02)


def test_one_broken_sighting_does_not_stop_the_others(tmp_path, caplog):
    register = register_of(tmp_path)
    herd(register)
    nowhere, unreadable, empty = (keep(register, "9", "412") for _ in range(3))
    vectors = f"vectors-{register.model.key}.npy"
    np.save(register.sightings / nowhere / vectors, np.full((1, 3), np.nan, np.float32))
    (register.sightings / unreadable / "sighting.json").write_text("{")
    (register.sightings / empty / vectors).unlink()
    (register.sightings / empty / "crop-1.jpg").write_bytes(b"")
    say(register, {"f" * 32: "gone"})

    known = register.known(latest=True)
    assert known.colour.gallery.names == tuple(sorted(COATS))
    assert known.colour.threshold is not None
    for sighting in (nowhere, unreadable, empty):
        assert f"Leaving out named sighting {sighting}" in caplog.text
    assert f"Named sighting {'f' * 32} no longer exists" in caplog.text


def test_the_pictures_kept_under_a_name_are_told_by_their_light(tmp_path):
    register = register_of(tmp_path)
    keep(register, "412", "412")
    keep(register, "412", "15")
    keep(register, "412", "412", infrared=True)
    keep(register, "87", "87")
    [red, yellow] = register.kept_of("412", infrared=False)
    assert red.shape == yellow.shape == (1, 3)
    assert not np.allclose(red, yellow, atol=0.1)
    assert len(register.kept_of("412", infrared=True)) == 1
    assert register.kept_of("233", infrared=False) == []


# Files for the web application and for the next run


def snapshot(*individuals):
    moment = at(0)
    return CameraSeen(
        updated=moment.isoformat(),
        individuals=[
            SeenIndividual(
                name=name,
                sighting=sighting,
                since=moment.isoformat(),
                seen=moment.isoformat(),
            )
            for name, sighting in individuals
        ],
    )


def test_it_is_written_who_is_seen_and_which_names_to_look_at(tmp_path):
    register = register_of(tmp_path)
    for name in ("30", "31", "32"):
        # A herd in which a name with one sighting can be doubted.
        for day in (1, 2, 3):
            keep(register, name, (40 * int(name[1]), 90, 0), at(0, day))
    herd(register, days=(20, 21, 22))
    wrong = keep(register, "9", "412", at(0, day=5))
    register.known(latest=True)
    register.keep_seen("a" * 12, snapshot(("412", wrong)))
    seen = content(register, "seen.json")
    assert [one["name"] for one in seen["cameras"]["a" * 12]["individuals"]] == ["412"]
    assert seen["last"]["412"]["camera"] == "a" * 12
    assert seen["threshold"] is not None and seen["gray"] is None
    [suspect] = [one for one in seen["suspects"] if one["quarantined"]]
    assert suspect == {
        "id": wrong,
        "given": "9",
        "suggested": "412",
        "quarantined": True,
    }

    # Another run goes on with it, and forgets one nobody goes by any more.
    again = register_of(tmp_path)
    again.keep_seen("b" * 12, snapshot(("gone", wrong)))
    again.keep_seen("b" * 12, snapshot())
    seen = content(register, "seen.json")
    assert seen["cameras"].keys() == {"a" * 12, "b" * 12}
    assert seen["last"].keys() == {"412"}


def test_a_failing_disk_is_told(tmp_path, monkeypatch):
    register = register_of(tmp_path)

    def full(path, content):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(register_module, "_replace", full)
    for failing in (
        lambda: register.provide("a" * 32, ROBOT),
        lambda: register.keep_seen("a" * 12, snapshot()),
        lambda: register.keep_tallies("camera", {"Robot 1": (2, 1)}),
        lambda: register.keep_finding("camera", "Robot 1", Finding()),
        lambda: register.keep_floors([]),
    ):
        with pytest.raises(IdentificationUnavailable, match="No space left"):
            failing()


def floor(count):
    return Floor(columns=1, rows=1, first=[count], second=[count])


def test_what_was_found_is_kept_beside_what_others_found(tmp_path):
    register, other = register_of(tmp_path), register_of(tmp_path)
    register.keep_finding("camera", "Robot 1", Finding(windows=3))
    other.keep_finding("camera", "Robot 2", Finding(windows=4))
    register.keep_floors([("a", "b", floor(1))])
    other.keep_floors([("a", "c", floor(2)), ("a", "b", floor(3))])
    assert {
        place: found.windows for place, found in register.findings()["camera"].items()
    } == {"Robot 1": 3, "Robot 2": 4}
    assert register.floors() == {"a": {"b": floor(3), "c": floor(2)}}


def test_what_was_found_and_is_not_understood_is_found_again(tmp_path):
    register = register_of(tmp_path)
    register.directory.mkdir()
    for name in ("exits.json", "floors.json", "seen.json", "thresholds.json"):
        (register.directory / name).write_text('{"version": 9}')
    again = register_of(tmp_path)
    assert (again.findings(), again.floors()) == ({}, {})
    again.keep_seen("a" * 12, snapshot())
    assert content(again, "seen.json")["version"] == 1
