"""The folders of saved sightings, and how the models see them."""

from pathlib import Path

import numpy as np
import pytest

from aidetector.adapters.individuals import sightings as sightings_module
from aidetector.application.ports import IdentificationUnavailable
from tests.adapters.individuals.helpers import (
    COATS,
    herd,
    keep,
    register_of,
    saved,
    say,
)


def test_a_sighting_is_published_whole_with_its_embeddings(tmp_path):
    register = register_of(tmp_path)
    sighting = keep(register, "412", "412")
    folder = register.sightings.directory / sighting
    vectors = f"vectors-{register.sightings.model.key}.npy"
    assert {file.name for file in folder.iterdir()} == {
        "crop-1.jpg",
        "sighting.json",
        vectors,
    }
    assert np.load(folder / vectors).shape == (1, 3)
    assert not any((register.sightings.directory / ".pending").iterdir())


def test_a_folder_that_is_refused_for_a_moment_is_put_in_place_again(
    tmp_path, monkeypatch
):
    register = register_of(tmp_path)
    monkeypatch.setattr(sightings_module, "REFUSED", (0, 0))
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
    assert not any((register.sightings.directory / ".pending").iterdir())


# How the models see them


def test_sightings_are_embedded_again_for_another_model(tmp_path):
    register = register_of(tmp_path)
    sighting = keep(register, "412", "412")
    other = register_of(
        tmp_path, metadata={"mean": "0.5,0.5,0.5", "std": "0.25,0.25,0.25"}
    )
    assert other.sightings.model.key != register.sightings.model.key
    assert other.known(latest=True).colour.gallery.names == ("412",)
    folder = register.sightings.directory / sighting
    [own] = np.load(folder / f"vectors-{other.sightings.model.key}.npy")
    [before] = np.load(folder / f"vectors-{register.sightings.model.key}.npy")
    assert not np.allclose(own, before, atol=0.05)


@pytest.mark.parametrize("content", [b"", b"no numbers"])
def test_embeddings_that_cannot_be_read_are_made_again(tmp_path, content):
    register = register_of(tmp_path)
    sighting = keep(register, "412", "412")
    stored = (
        register.sightings.directory
        / sighting
        / f"vectors-{register.sightings.model.key}.npy"
    )
    before = np.load(stored)
    stored.write_bytes(content)
    assert register.known(latest=True).colour.gallery.names == ("412",)
    assert np.load(stored) == pytest.approx(before, abs=0.02)


def test_one_broken_sighting_does_not_stop_the_others(tmp_path, caplog):
    register = register_of(tmp_path)
    herd(register)
    nowhere, unreadable, empty = (keep(register, "9", "412") for _ in range(3))
    vectors = f"vectors-{register.sightings.model.key}.npy"
    np.save(
        register.sightings.directory / nowhere / vectors,
        np.full((1, 3), np.nan, np.float32),
    )
    (register.sightings.directory / unreadable / "sighting.json").write_text("{")
    (register.sightings.directory / empty / vectors).unlink()
    (register.sightings.directory / empty / "crop-1.jpg").write_bytes(b"")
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
    [red, yellow] = register.likenesses("412", infrared=False)
    assert red.shape == yellow.shape == (1, 3)
    assert not np.allclose(red, yellow, atol=0.1)
    assert len(register.likenesses("412", infrared=True)) == 1
    assert register.likenesses("233", infrared=False) == []
