"""What is written down of how the following goes, for the web application and for
the next run."""

import numpy as np
import pytest

from aidetector.adapters.individuals import folder as folder_module
from aidetector.application.ports import IdentificationUnavailable
from aidetector.contract.individuals import (
    CameraSeen,
    CameraView,
    Finding,
    FloorMap,
    Given,
)
from tests.adapters.individuals.helpers import at, content, herd, keep, register_of


def snapshot(*names):
    return CameraSeen(updated=at(0).isoformat(), names=list(names))


def write_seen(register, camera, snapshot):
    register.notes.keep_seen(camera, snapshot, register.known(), register.names())


def test_it_is_written_who_is_seen_and_which_names_to_look_at(tmp_path):
    register = register_of(tmp_path)
    for name in ("30", "31", "32"):
        # A herd in which a name with one sighting can be doubted.
        for day in (1, 2, 3):
            keep(register, name, (40 * int(name[1]), 90, 0), at(0, day))
    herd(register, days=(20, 21, 22))
    wrong = keep(register, "9", "412", at(0, day=5))
    register.known(latest=True)
    write_seen(register, "a" * 12, snapshot("412"))
    seen = content(register, "seen.json")
    assert seen["cameras"]["a" * 12]["names"] == ["412"]
    assert seen["last"]["412"] == {"camera": "a" * 12, "seen": at(0).isoformat()}
    assert seen["threshold"] is not None and seen["gray"] is None
    assert seen["suspects"][0] == {"id": wrong, "given": "9", "suggested": "412"}

    # Another run goes on with it, and forgets one nobody goes by any more.
    again = register_of(tmp_path)
    write_seen(again, "b" * 12, snapshot("gone"))
    write_seen(again, "b" * 12, snapshot())
    seen = content(register, "seen.json")
    assert seen["cameras"].keys() == {"a" * 12, "b" * 12}
    assert seen["last"].keys() == {"412"}


# Cameras by their source keys.
A, B, C, D, E = (f"camera-{letter}" for letter in "abcde")


def test_a_failing_disk_is_told(tmp_path, monkeypatch):
    register = register_of(tmp_path)

    def full(path, content):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(folder_module, "replace_file", full)
    for failing in (
        lambda: register.provide("a" * 32, Given(name="412", by="robot")),
        lambda: write_seen(register, "a" * 12, snapshot()),
        lambda: register.notes.keep_tallies("camera", {"Robot 1": (2, 1)}),
        lambda: register.notes.keep_finding("camera", "Robot 1", Finding()),
        lambda: register.notes.keep_floor(A, B, None),
        lambda: register.notes.keep_map(floor_map(A, B), DRAWN),
    ):
        with pytest.raises(IdentificationUnavailable, match="No space left"):
            failing()


def test_what_was_found_is_kept_beside_what_others_found(tmp_path):
    register, other = register_of(tmp_path), register_of(tmp_path)
    register.notes.keep_finding("camera", "Robot 1", Finding(times=3))
    other.notes.keep_finding("camera", "Robot 2", Finding(times=4))
    register.notes.keep_finding("camera", "Robot 1", Finding(times=5))
    register.notes.keep_floor(A, B, [1.0] * 18)
    other.notes.keep_floor(A, C, [2.0] * 18)
    other.notes.keep_floor(A, B, None)
    assert {
        place: found.times
        for place, found in register.notes.findings()["camera"].items()
    } == {"Robot 1": 5, "Robot 2": 4}
    assert register.notes.floors() == {A: {B: None, C: [2.0] * 18}}


def floor_map(*cameras):
    view = CameraView(
        focal=1.2, bend=-0.1, tilt=0.5, roll=0, height=3, x=1, y=2, turn=0
    )
    return FloorMap(
        cameras=dict.fromkeys(cameras, view),
        width=12,
        height=8,
        size=1.6,
        level=0.8,
        places=20,
    )


# A floor that is see-through on its left.
DRAWN = np.full((16, 24, 4), 200, np.uint8)
DRAWN[:, :12, 3] = 0


def test_a_map_is_kept_with_its_picture(tmp_path):
    register = register_of(tmp_path)
    assert register.notes.maps() == []
    register.notes.keep_map(floor_map(B, A), DRAWN)

    [(kept, picture)] = register_of(tmp_path).notes.maps()

    assert kept == floor_map(A, B)
    assert (register.folder.path / f"map-{A}.webp").is_file()
    assert picture is not None
    assert picture[:, :, 3].tolist() == DRAWN[:, :, 3].tolist()


def test_a_camera_is_on_one_map(tmp_path):
    register = register_of(tmp_path)
    register.notes.keep_map(floor_map(A, B), DRAWN)
    register.notes.keep_map(floor_map(D, E), DRAWN)
    register.notes.keep_map(floor_map(B, C), DRAWN)
    assert {frozenset(kept.cameras) for kept, _ in register.notes.maps()} == {
        frozenset({B, C}),
        frozenset({D, E}),
    }


def test_a_map_goes_when_its_cameras_share_no_floor_any_more(tmp_path):
    register = register_of(tmp_path)
    register.notes.keep_map(floor_map(A, B), DRAWN)
    register.notes.keep_floor(A, C, None)
    assert len(register.notes.maps()) == 1
    register.notes.keep_floor(A, B, None)
    assert register.notes.maps() == []


def test_what_was_found_and_is_not_understood_is_found_again(tmp_path):
    register = register_of(tmp_path)
    register.folder.path.mkdir(parents=True)
    for name in ("exits", "floors", "maps", "seen", "thresholds"):
        (register.folder.path / f"{name}.json").write_text('{"version": 9}')
    again = register_of(tmp_path)
    assert (again.notes.findings(), again.notes.floors(), again.notes.maps()) == (
        {},
        {},
        [],
    )
    write_seen(again, "a" * 12, snapshot())
    assert content(again, "seen.json")["version"] == 1
