"""Tests for Register persistence, calibration, quarantine, and greyscale galleries."""

import json
import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from aidetector.adapters.individuals import crops as crops_module
from aidetector.adapters.individuals import register as register_module
from aidetector.adapters.individuals import tracking as tracking_module
from aidetector.adapters.individuals import visits as visits_module
from aidetector.adapters.individuals.embedding import EmbeddingModel, model_key
from aidetector.adapters.individuals.records import (
    CameraSeen,
    Given,
    SightingRecord,
)
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.individuals.scoring import (
    Calibration,
    Gallery,
    NamedSighting,
    Outlier,
)
from aidetector.adapters.individuals.tracking import (
    TrackIdentifier,
)
from aidetector.application.ports import IdentificationUnavailable, camera_id
from aidetector.configuration import (
    IndividualsConfig,
)
from aidetector.domain.models import BoundingBox, DetectionEvent, Observation
from tests.adapters.individuals.helpers import (
    BARN,
    COATS,
    PLACES,
    SOURCE,
    _quadrant_event,
    _QuadrantModel,
    event,
    name,
    observation,
    pictures,
    provided,
    register_of,
    whole_register,
)
from tests.support.individuals import cow
from tests.support.onnx_model import (
    write_embedding_model,
)


def test_tracked_individuals_are_kept_as_sightings_until_someone_names_them(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    individuals = identifier.identify(
        event(1, [(1, "412", PLACES[0]), (2, "233", PLACES[1])]), "e" * 32
    )
    assert [(i.track_id, i.label, i.candidates, i.name) for i in individuals] == [
        (1, "cow", (), None),
        (2, "cow", (), None),
    ]
    folder = register.sightings / individuals[0].sighting
    record = SightingRecord.model_validate_json((folder / "sighting.json").read_text())
    assert record.camera == camera_id(SOURCE)
    assert (record.track, record.event_id, record.seen) == (
        1,
        "e" * 32,
        "2026-10-01T12:00:00",
    )
    assert sorted(path.name for path in folder.iterdir()) == [
        "crop-1.jpg",
        "crop-2.jpg",
        "crop-3.jpg",
        "sighting.json",
        f"vectors-{register.model.key}.npy",
    ]

    # A track that continues into the next event keeps its sighting.
    again = identifier.identify(event(1, [(1, "412", PLACES[0])]), "f" * 32)
    assert again[0].sighting == individuals[0].sighting
    assert (
        len([path for path in register.sightings.iterdir() if path.name != ".pending"])
        == 2
    )


def test_names_given_on_two_days_recognise_later_tracks_without_a_restart(tmp_path):
    register = register_of(tmp_path)
    named: dict[int, dict[str, str]] = {}
    for day in (1, 2):
        # Each run of a tracker numbers its tracks anew.
        individuals = TrackIdentifier(register).identify(
            event(day, whole_register()), "e" * 32
        )
        named[day] = {i.sighting: list(COATS)[i.track_id - 1] for i in individuals}

    identifier = TrackIdentifier(register)
    name(register, named[1])
    unsure = identifier.identify(event(3, [(9, "412", PLACES[2])]), "a" * 32)[0]
    assert unsure.name is None
    assert [candidate.name for candidate in unsure.candidates][0] == "412"
    assert len(unsure.candidates) == 1
    assert all(candidate.score > 0 for candidate in unsure.candidates)

    name(register, named[1] | named[2])
    sure = identifier.identify(event(3, [(9, "412", PLACES[2])]), "b" * 32)[0]
    assert sure.recognised
    assert sure.name == "412"
    assert sure.sighting == unsure.sighting


def test_names_given_by_a_yes_are_compared_against_but_set_no_threshold(tmp_path):
    register = register_of(tmp_path)
    named = {}
    for day in (1, 2):
        individuals = TrackIdentifier(register).identify(
            event(day, whole_register()), "e" * 32
        )
        named |= {i.sighting: list(COATS)[i.track_id - 1] for i in individuals}

    # Every name was a Yes to a guess: nothing is asked, so nobody is recognised.
    name(register, named, confirmed=named)
    [guessed] = TrackIdentifier(register).identify(
        event(3, [(8, "412", PLACES[0])]), "a" * 32
    )
    assert guessed.name is None and guessed.candidates[0].name == "412"

    # With the first day's names given by hand, those are asked against the rest.
    first_day = list(named)[: len(named) // 2]
    name(register, named, confirmed=[s for s in named if s not in first_day])
    [recognised] = TrackIdentifier(register).identify(
        event(4, [(9, "412", PLACES[0])]), "b" * 32
    )
    assert recognised.name == "412"


def test_a_named_sighting_with_broken_embeddings_is_left_out(tmp_path, caplog):
    register = register_of(tmp_path)
    named = {}
    for day in (1, 2, 3):
        individuals = TrackIdentifier(register).identify(
            event(day, whole_register()), "e" * 32
        )
        named |= {i.sighting: list(COATS)[i.track_id - 1] for i in individuals}
    name(register, named)
    # A model that failed on one of its pictures left numbers that compare
    # with nothing; the next start reads them from the folder.
    broken = next(sighting for sighting, cow in named.items() if cow == "233")
    stored = register.sightings / broken / f"vectors-{register.model.key}.npy"
    vectors = np.load(stored)
    vectors[0] = np.nan
    np.save(stored, vectors)

    [recognised] = TrackIdentifier(register_of(tmp_path)).identify(
        event(4, [(9, "412", PLACES[0])]), "b" * 32
    )
    assert recognised.name == "412"
    assert f"Leaving out named sighting {broken}" in caplog.text


def test_invalid_names_make_identification_unavailable(tmp_path):
    register = register_of(tmp_path)
    register.directory.mkdir(parents=True)
    (register.directory / "names.json").write_text('{"names": {"x": "412"}}')
    with pytest.raises(IdentificationUnavailable, match="invalid"):
        TrackIdentifier(register).identify(event(1, [(1, "412", PLACES[0])]), "e" * 32)


def test_another_model_embeds_named_sightings_again_from_their_pictures(tmp_path):
    register = register_of(tmp_path)
    sighting = (
        TrackIdentifier(register)
        .identify(event(1, [(1, "412", PLACES[0])]), "e" * 32)[0]
        .sighting
    )
    name(register, {sighting: "412"})
    other = register_of(
        tmp_path, metadata={"mean": "0.5,0.5,0.5", "std": "0.25,0.25,0.25"}
    )
    assert other.model.key != register.model.key
    known = other.known()
    assert known.gallery.names == ("412",)
    assert known.threshold is None
    assert (other.sightings / sighting / f"vectors-{other.model.key}.npy").exists()


def test_a_sighting_is_saved_when_its_folder_is_refused_for_a_moment(
    tmp_path, monkeypatch
):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    rename, refused = Path.rename, []

    def busy(folder, target):
        """Windows, while another program reads a file just written."""
        if len(refused) < 2:
            refused.append(folder)
            raise PermissionError(13, "Access is denied", str(folder))
        return rename(folder, target)

    monkeypatch.setattr(Path, "rename", busy)
    [individual] = identifier.identify(event(1, [(1, "412", PLACES[0])]), "e" * 32)
    assert len(refused) == 2
    assert len(pictures(register, individual)) == 3

    # Refused for good, the failure is told.
    monkeypatch.setattr(register_module, "REFUSED", ())
    refused.clear()
    with pytest.raises(IdentificationUnavailable, match="Cannot save sighting"):
        identifier.identify(event(2, [(2, "233", PLACES[1])]), "f" * 32)


def test_unnamed_sightings_expire_after_grace_unless_named_held_or_recorded(
    tmp_path, monkeypatch
):
    clock = [100.0]
    monkeypatch.setattr(register_module, "monotonic", lambda: clock[0])
    recorded_ids: set[str] = set()
    register = register_of(tmp_path, recorded=lambda: frozenset(recorded_ids))
    identifier = TrackIdentifier(register)
    named, recorded, expired = (
        identifier.identify(event(day, [(day, "412", PLACES[0])]), "e" * 32)[0]
        for day in (1, 2, 3)
    )
    name(register, {named.sighting: "412"})
    recorded_ids.add(recorded.sighting)
    register.tidy()
    assert not (register.directory / "groups.json").exists()
    assert {p.name for p in register.sightings.iterdir()} - {".pending"} == {
        named.sighting,
        recorded.sighting,
        expired.sighting,
    }

    # Refreshing a hold mid-window extends only that sighting past initial grace.
    clock[0] = 100.0 + register_module.GRACE / 2
    fresh = identifier.identify(event(4, [(4, "233", PLACES[1])]), "f" * 32)[0]
    clock[0] = 100.0 + register_module.GRACE
    register.tidy()
    assert {p.name for p in register.sightings.iterdir()} - {".pending"} == {
        named.sighting,
        recorded.sighting,
        fresh.sighting,
    }

    # Transient recording scan errors fail safe and delete no unnamed folders.
    clock[0] += register_module.GRACE
    recorded_ids.clear()

    def unreadable() -> frozenset[str]:
        raise OSError("disk busy")

    register._recorded = unreadable
    register.tidy()
    assert {p.name for p in register.sightings.iterdir()} - {".pending"} == {
        named.sighting,
        recorded.sighting,
        fresh.sighting,
    }

    # Once readable and no longer referenced or held, only the named one stays.
    register._recorded = frozenset
    register.tidy()
    assert {p.name for p in register.sightings.iterdir()} - {".pending"} == {
        named.sighting
    }


def test_a_sighting_a_person_threw_away_is_removed_unless_it_has_a_name(
    tmp_path, monkeypatch
):
    clock = [10.0]
    monkeypatch.setattr(register_module, "monotonic", lambda: clock[0])
    recorded_ids: set[str] = set()
    register = register_of(tmp_path, recorded=lambda: frozenset(recorded_ids))
    identifier = TrackIdentifier(register)
    named, thrown, waiting, deleted = (
        identifier.identify(event(day, [(day, "412", PLACES[0])]), "e" * 32)[0]
        for day in (1, 2, 3, 4)
    )
    recorded_ids.add(deleted.sighting)
    register.provide(deleted.sighting, Given(name="87", by="robot"))
    register.flush()
    # A person who deletes an individual removes its folder even before grace
    # expires and even while a recording references it.
    (register.directory / "names.json").write_text(
        json.dumps(
            {
                "version": 1,
                "names": {named.sighting: "412"},
                "unnamed": [deleted.sighting],
                "discarded": [named.sighting, thrown.sighting, deleted.sighting],
            }
        ),
        encoding="utf-8",
    )
    register.flush()
    assert sorted(path.name for path in register.sightings.iterdir()) == sorted(
        [".pending", named.sighting, waiting.sighting]
    )
    assert provided(register) == {}


def test_provider_named_sightings_set_a_threshold_and_recognise_across_the_barn(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    for day in (1, 2):
        saved = TrackIdentifier(register).identify(
            event(day, whole_register()), f"{day}" * 32
        )
        for ind, cow_name in zip(saved, COATS, strict=True):
            register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))
    assert register.known().threshold is not None
    seen = TrackIdentifier(register).identify(
        event(3, [(9, "412", PLACES[3])]), "c" * 32
    )
    assert seen[0].name == "412" and seen[0].recognised


def test_day_one_hourly_sessions_set_threshold_after_three_distinct_hours(tmp_path):
    register = register_of(tmp_path)

    def at_hour(hour, cows):
        frames = tuple(
            Observation(
                datetime(2026, 10, 1, hour, 0, s),
                observation(1, s, cows).image,
                {"cow": 0.9},
                observation(1, s, cows).boxes,
            )
            for s in range(3)
        )
        return DetectionEvent(SOURCE, frames)

    herd = whole_register()
    for hour in (8, 9):
        saved = TrackIdentifier(register).identify(
            at_hour(hour, herd), f"{hour:02d}" * 16
        )
        for ind, cow_name in zip(saved, COATS, strict=True):
            register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))
    # Two hours on day one are not enough yet.
    assert register.known().threshold is None

    saved = TrackIdentifier(register).identify(at_hour(10, herd), "10" * 16)
    for ind, cow_name in zip(saved, COATS, strict=True):
        register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))
    assert register.known().threshold is not None

    seen = TrackIdentifier(register).identify(
        at_hour(11, [(9, "233", PLACES[3])]), "11" * 16
    )
    assert seen[0].name == "233" and seen[0].recognised


def _event_at(day, hour, cows):
    frames = tuple(
        Observation(
            datetime(2026, 10, day, hour, 0, s),
            observation(day, s, cows).image,
            {"cow": 0.9},
            observation(day, s, cows).boxes,
        )
        for s in range(3)
    )
    return DetectionEvent(SOURCE, frames)


def test_session_length_scales_with_herd_and_stays_daily_on_multi_day_herds():
    session_length = register_module._session_length
    d1, d2, d3 = "2026-10-01", "2026-10-02", "2026-10-03"

    # Fewer than DAY_ONE_HOURS asking hours stays daily, even when a third hour
    # has confirmed-only sightings.
    assert (
        session_length(
            [
                ("a", f"{d1}T08:00:00", True),
                ("a", f"{d1}T09:00:00", True),
                ("a", f"{d1}T10:00:00", False),
            ]
        )
        == 10
    )

    # Large herd (60): sparse day one stays hourly until >= 50% of asking
    # (individual, day) pairs belong to cross-day individuals (20 of 60 on day 2).
    herd60 = [f"c{i}" for i in range(60)]
    day2_60 = [
        (name, f"{d2}T{hour:02d}:00:00", True) for hour in (8, 9, 10) for name in herd60
    ]
    assert (
        session_length([(n, f"{d1}T22:00:00", True) for n in herd60[:5]] + day2_60)
        == 13
    )
    assert (
        session_length([(n, f"{d1}T22:00:00", True) for n in herd60[:19]] + day2_60)
        == 13
    )
    assert (
        session_length([(n, f"{d1}T22:00:00", True) for n in herd60[:20]] + day2_60)
        == 10
    )

    # Overlap spread across three days reaches the 50% share once enough return.
    day1_two = [(n, f"{d1}T22:00:00", True) for n in herd60[:2]]
    day3_return = [(n, f"{d3}T08:00:00", True) for n in herd60[2:30]]
    assert session_length(day1_two + day2_60 + day3_return) == 10

    # Three asking individuals with exactly two cross-day (4/5 >= 50%) uses daily
    # (distinguishes the floor of 2 cross-day asking individuals from 3).
    three_two_shared = [
        ("a", f"{d1}T11:00:00", True),
        ("b", f"{d1}T11:00:00", True),
        ("a", f"{d2}T08:00:00", True),
        ("b", f"{d2}T09:00:00", True),
        ("c", f"{d2}T10:00:00", True),
    ]
    assert session_length(three_two_shared) == 10

    # Multi-day small herds stay daily when a few one-day names arrive.
    small3 = [
        (n, f"{day}T{h:02d}:00:00", True)
        for day in (d1, d2)
        for h in (8, 9)
        for n in ("a", "b", "c")
    ]
    assert session_length([*small3, ("typo", f"{d2}T10:00:00", True)]) == 10
    assert (
        session_length(
            [*small3, ("one", f"{d2}T10:00:00", True), ("two", f"{d2}T11:00:00", True)]
        )
        == 10
    )

    # Confirmed sightings supply a second day for an asking individual without
    # adding themselves to asking (individual, day) pairs: here 2/5 (40%) stay
    # hourly, whereas counting confirmed pairs would wrongly yield 4/7 (57%).
    confirmed_pairs_check = [
        ("c", f"{d1}T11:00:00", False),
        ("d", f"{d1}T11:00:00", False),
        ("a", f"{d2}T08:00:00", True),
        ("b", f"{d2}T09:00:00", True),
        ("c", f"{d2}T10:00:00", True),
        ("d", f"{d2}T10:00:00", True),
        ("e", f"{d2}T10:00:00", True),
    ]
    assert session_length(confirmed_pairs_check) == 13

    # One asking individual spanning two days uses daily sessions; one day stays hourly.
    assert (
        session_length(
            [
                ("a", f"{d1}T11:00:00", True),
                ("a", f"{d2}T08:00:00", True),
                ("a", f"{d2}T09:00:00", True),
                ("b", f"{d1}T11:00:00", False),
                ("b", f"{d2}T08:00:00", False),
            ]
        )
        == 10
    )
    assert (
        session_length(
            [
                ("a", f"{d1}T08:00:00", True),
                ("a", f"{d1}T09:00:00", True),
                ("a", f"{d1}T10:00:00", True),
            ]
        )
        == 13
    )

    # Two asking individuals require both to span two days before daily; confirmed-only
    # individuals do not count as a second cross-day asking individual.
    two_one_shared = [
        ("a", f"{d1}T11:00:00", True),
        ("a", f"{d2}T08:00:00", True),
        ("b", f"{d2}T09:00:00", True),
        ("z", f"{d1}T11:00:00", False),
        ("z", f"{d2}T08:00:00", False),
    ]
    assert session_length(two_one_shared) == 13
    assert session_length([*two_one_shared, ("b", f"{d1}T11:00:00", False)]) == 10


def test_sparse_day_one_calibrates_hourly_sync_and_async_until_cross_day_overlap(
    tmp_path, monkeypatch
):
    register = register_of(tmp_path)

    # Sparse day one: only "412" named; day two names the other three across 3 hours.
    # Daily sessions have zero cross-day overlap (threshold would stay None).
    [day1_one] = TrackIdentifier(register).identify(
        _event_at(1, 11, [(1, "412", PLACES[0])]), "01" * 16
    )
    register.provide(day1_one.sighting, Given(name="412", by="agrigate"))

    day2_three = [item for item in whole_register() if item[1] != "412"]
    for hour in (8, 9, 10):
        saved = TrackIdentifier(register).identify(
            _event_at(2, hour, day2_three), f"{20 + hour:02d}" * 16
        )
        for ind, (_, cow_name, _) in zip(saved, day2_three, strict=True):
            register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))

    # Synchronous load calibrates hourly and recognises on day two.
    hourly_threshold = register.known().threshold
    assert hourly_threshold is not None
    seen = TrackIdentifier(register).identify(
        _event_at(2, 11, [(9, "233", PLACES[3])]), "2b" * 16
    )
    assert seen[0].name == "233" and seen[0].recognised

    # Background `_set_threshold` path (> SYNC_THRESHOLD_MAX) preserves hourly sessions.
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 4)
    async_reg = register_of(tmp_path)
    assert async_reg.known().threshold is None
    async_reg.flush()
    assert async_reg.known().threshold is not None
    seen_async = TrackIdentifier(async_reg).identify(
        _event_at(2, 11, [(10, "233", PLACES[3])]), "2c" * 16
    )
    assert seen_async[0].name == "233" and seen_async[0].recognised

    # Once day one also carries shifted sightings for the remaining three cows
    # (switching to daily calibration), the threshold shifts to reflect cross-day
    # rather than same-day margins.
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 50)
    shifted = [
        (1, (80, 180, 80), PLACES[0]),
        (2, (180, 80, 80), PLACES[1]),
        (3, (80, 180, 180), PLACES[2]),
    ]
    saved_day1 = TrackIdentifier(register).identify(
        _event_at(1, 12, shifted), "12" * 16
    )
    for ind, cow_name in zip(saved_day1, ("233", "87", "15"), strict=True):
        register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))
    daily_threshold = register.known().threshold
    assert daily_threshold is not None and daily_threshold != hourly_threshold


def test_confirmed_only_third_hour_keeps_daily_sessions_for_colour_and_gray(tmp_path):
    register = register_of(tmp_path)
    register.model = _QuadrantModel()  # type: ignore[assignment]
    quads = [(i + 1, i, PLACES[i]) for i in range(4)]

    all_named: dict[str, str] = {}
    confirmed_ids: list[str] = []
    for hour in (8, 9, 10):
        saved = TrackIdentifier(register).identify(
            _quadrant_event(1, hour, quads), f"{hour:02d}" * 16
        )
        for ind, cow_name in zip(saved, COATS, strict=True):
            all_named[ind.sighting] = cow_name
            if hour == 10:
                confirmed_ids.append(ind.sighting)
    name(register, all_named, confirmed=confirmed_ids)

    # Only two asking hours (8 and 9): both colour and greyscale stay daily -> unset.
    known = register.known()
    assert known.threshold is None
    gray = register.gray(known)
    assert gray is not None and gray[1] is None

    # Once hour 10 is also asking (3 asking hours), both colour and greyscale calibrate.
    name(register, all_named)
    known_asking = register.known()
    assert known_asking.threshold is not None
    gray_asking = register.gray(known_asking)
    assert gray_asking is not None and gray_asking[1] is not None


_ORTHO_PALETTE = {
    "1": (0, 0, 255),
    "2": (0, 255, 0),
    "3": (255, 0, 0),
    "4": (0, 255, 255),
    "5": (255, 0, 255),
    "6": (255, 255, 0),
}


class _OrthoModel:
    key = "ortho-v1"
    providers = ("CPUExecutionProvider",)

    def embed(self, images):
        basis = list(_ORTHO_PALETTE.values())
        rows = []
        for img in images:
            mean = img.mean(axis=(0, 1))
            idx = min(
                range(len(basis)),
                key=lambda i: float(np.linalg.norm(mean - np.asarray(basis[i]))),
            )
            vec = np.zeros(len(basis), np.float32)
            vec[idx] = 1.0
            rows.append(vec)
        return np.stack(rows)


def _seed_ortho(reg, day, hours, groups=(("1", "2", "3"), ("4", "5", "6"))):
    for hour in hours:
        for bi, group in enumerate(groups):
            cows = [(i + 1, _ORTHO_PALETTE[n], PLACES[i]) for i, n in enumerate(group)]
            saved = TrackIdentifier(reg).identify(
                _event_at(day, hour, cows), f"{day:02d}{hour:02d}{bi:02d}" * 5 + "aa"
            )
            for ind, cow_name in zip(saved, group, strict=True):
                reg.provide(ind.sighting, Given(name=cow_name, by="agrigate"))


def test_day_one_quarantine_preserves_true_individual(tmp_path):
    # On day one, one stray of cow "1" filed under "2" holds only the stray
    # and keeps all real sightings of "1" in the gallery.
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    reg_a = register_of(dir_a)
    reg_a.model = _OrthoModel()  # type: ignore[assignment]
    _seed_ortho(reg_a, 1, (8, 9, 10))
    [stray] = TrackIdentifier(reg_a).identify(
        _event_at(1, 10, [(9, _ORTHO_PALETTE["1"], PLACES[0])]), "aa" * 16
    )
    reg_a.provide(stray.sighting, Given(name="2", by="agrigate"))
    known_a = reg_a.known()
    assert known_a.quarantined == frozenset({stray.sighting})
    assert set(known_a.gallery.names) == set(_ORTHO_PALETTE)
    assert known_a.threshold is not None

    # On day one, a 3-hour duplicate alias "99" of cow "1" does not erase "1".
    reg_b = register_of(dir_b)
    reg_b.model = _OrthoModel()  # type: ignore[assignment]
    _seed_ortho(reg_b, 1, (8, 9, 10))
    for hour in (8, 9, 10):
        [alias] = TrackIdentifier(reg_b).identify(
            _event_at(1, hour, [(9, _ORTHO_PALETTE["1"], PLACES[0])]),
            f"b{hour:02d}" + "0" * 29,
        )
        reg_b.provide(alias.sighting, Given(name="99", by="agrigate"))
    assert "1" in reg_b.known().gallery.names


def test_multi_day_quarantine_holds_same_day_alias_during_hourly_calibration(tmp_path):
    # Cow "1" spans 3 calendar days while calibration stays hourly on day 4
    # (5 new single-day cows across 3 hours). A same-day alias "99" in two
    # distinct hours on day 4 is still quarantined while "1" stays in the gallery.
    reg = register_of(tmp_path)
    reg.model = _OrthoModel()  # type: ignore[assignment]
    for day in (1, 2, 3):
        [cow1] = TrackIdentifier(reg).identify(
            _event_at(day, 11, [(1, _ORTHO_PALETTE["1"], PLACES[0])]),
            f"c{day:02d}" + "0" * 29,
        )
        reg.provide(cow1.sighting, Given(name="1", by="agrigate"))
    _seed_ortho(reg, 4, (8, 9, 10), groups=(("2", "3", "4"), ("5", "6")))
    [alias_8] = TrackIdentifier(reg).identify(
        _event_at(4, 8, [(9, _ORTHO_PALETTE["1"], PLACES[0])]), "a8" * 16
    )
    [alias_9] = TrackIdentifier(reg).identify(
        _event_at(4, 9, [(9, _ORTHO_PALETTE["1"], PLACES[0])]), "a9" * 16
    )
    reg.provide(alias_8.sighting, Given(name="99", by="agrigate"))
    reg.provide(alias_9.sighting, Given(name="99", by="agrigate"))
    known = reg.known()
    assert {alias_8.sighting, alias_9.sighting} <= known.quarantined
    assert "99" not in known.gallery.names
    assert "1" in known.gallery.names
    assert known.threshold is not None


def test_post_quarantine_session_selection_for_colour_and_gray(tmp_path):
    # Day two has three distinct cows across 3 hours; day one has "412" plus two
    # mislabelled "233" sightings filed under "87" and "15". Before quarantine that
    # looks like 2 cross-day cows (4/6 >= 50% -> daily -> zero clean overlap -> None);
    # after quarantine zero clean cows span two days -> hourly -> threshold set.
    def seed_mislabelled(reg, *, monochrome: bool):
        reg.model = _QuadrantModel()  # type: ignore[assignment]
        day2_entries = [(1, 1, PLACES[0]), (2, 2, PLACES[1]), (3, 3, PLACES[2])]
        for hour in (8, 9, 10):
            saved = TrackIdentifier(reg).identify(
                _quadrant_event(2, hour, day2_entries, monochrome=monochrome),
                f"{20 + hour:02d}" * 16,
            )
            for ind, cow_name in zip(saved, ("233", "87", "15"), strict=True):
                reg.provide(ind.sighting, Given(name=cow_name, by="agrigate"))
        day1_entries = [(1, 0, PLACES[0]), (2, 1, PLACES[1]), (3, 1, PLACES[2])]
        day1_saved = TrackIdentifier(reg).identify(
            _quadrant_event(1, 11, day1_entries, monochrome=monochrome), "d1" * 16
        )
        reg.provide(day1_saved[0].sighting, Given(name="412", by="agrigate"))
        reg.provide(day1_saved[1].sighting, Given(name="87", by="agrigate"))
        reg.provide(day1_saved[2].sighting, Given(name="15", by="agrigate"))
        return {day1_saved[1].sighting, day1_saved[2].sighting}

    # Colour path (`_load`).
    dir_col, dir_ir = tmp_path / "colour", tmp_path / "gray"
    dir_col.mkdir()
    dir_ir.mkdir()
    reg_col = register_of(dir_col)
    bad_col = seed_mislabelled(reg_col, monochrome=False)
    known_col = reg_col.known()
    assert bad_col <= known_col.quarantined
    assert known_col.threshold is not None

    # Monochrome infrared path (`_build_gray`): colour `_load` ignores monochrome
    # sightings so `_build_gray`'s own quarantine must filter them before `_session_length`.
    reg_ir = register_of(dir_ir)
    bad_ir = seed_mislabelled(reg_ir, monochrome=True)
    known_ir = reg_ir.known()
    assert known_ir.colour_quarantined == frozenset()
    gray = reg_ir.gray(known_ir)
    assert gray is not None and gray[1] is not None
    assert bad_ir <= reg_ir.known().quarantined


def test_gray_unset_threshold_logs_cross_hour_blocker_on_day_one(tmp_path, caplog):
    register = register_of(tmp_path)
    register.model = _QuadrantModel()  # type: ignore[assignment]
    clash_entries = [
        (1, 0, PLACES[0]),
        (2, 0, PLACES[1]),
        (3, 1, PLACES[2]),
        (4, 1, PLACES[3]),
    ]
    all_named: dict[str, str] = {}
    for hour in (8, 9, 10):
        saved = TrackIdentifier(register).identify(
            _quadrant_event(1, hour, clash_entries, monochrome=True),
            f"1{hour:02d}" + "0" * 29,
        )
        for ind, cow_name in zip(saved, COATS, strict=True):
            all_named[ind.sighting] = cow_name
    # Person-named so quarantine does not remove the clashing individual.
    name(register, all_named)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        gray = register.gray(register.known())
    assert gray is not None and gray[1] is None
    assert "No infrared threshold reached" in caplog.text
    assert " via " in caplog.text


def test_infrared_monochrome_track_uses_gain_and_grayscale_gallery(tmp_path):
    class PatchModel:
        key = "patch-v1"
        providers = ("CPUExecutionProvider",)

        def embed(self, images):
            rows = []
            for img in images:
                h, w = img.shape[:2]
                b, g, r = img[:, :, 0].mean(), img[:, :, 1].mean(), img[:, :, 2].mean()
                q = [
                    img[: h // 2, : w // 2].mean(),
                    img[: h // 2, w // 2 :].mean(),
                    img[h // 2 :, : w // 2].mean(),
                    img[h // 2 :, w // 2 :].mean(),
                    # Strong colour bias that breaks RGB-vs-gray matching unless
                    # the gallery is embedded in greyscale.
                    (r - b) * 4.0,
                    (g - b) * 4.0,
                ]
                vec = np.asarray(q, np.float32)
                rows.append(vec / max(float(np.linalg.norm(vec)), 1e-6))
            return np.stack(rows)

    def patterned(quads, tint=(0, 0, 0)):
        img = np.full((240, 320, 3), BARN if any(tint) else (15, 15, 15), np.uint8)
        x1, y1, x2, y2 = PLACES[0]
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        boxes_q = [
            (y1, my, x1, mx),
            (y1, my, mx, x2),
            (my, y2, x1, mx),
            (my, y2, mx, x2),
        ]
        for (a, b, c, d), val in zip(boxes_q, quads, strict=True):
            color = tuple(int(np.clip(val + t, 0, 255)) for t in tint)
            img[a:b, c:d] = color
        return img

    likeness = str(tmp_path / "likeness.onnx")
    write_embedding_model(likeness, size=None)
    individuals = cow(model=None)
    individuals["pictures"]["model"] = likeness
    cfg = IndividualsConfig(**individuals)
    register = Register(
        tmp_path / "individuals",
        PatchModel(),
        EmbeddingModel(
            likeness, model_key(likeness), cfg.pictures.size, processor=True
        ),
        cfg,
    )
    identifier = TrackIdentifier(register)
    # Three cows with distinct bright-patch layouts and strong daytime tint.
    patterns = {
        "412": (210, 10, 10, 10),
        "233": (10, 210, 10, 10),
        "87": (10, 10, 210, 10),
    }
    box = BoundingBox(*PLACES[0], "cow", 0.9, 1)
    for day in (1, 2):
        for offset, (cow_name, pat) in enumerate(patterns.items()):
            b = BoundingBox(*PLACES[0], "cow", 0.9, day * 10 + offset)
            img = patterned(pat, tint=(0, 20, 45))
            ev = DetectionEvent(
                SOURCE,
                (
                    Observation(
                        datetime(2026, 10, day, 12, offset, 0), img, {"cow": 0.9}, (b,)
                    ),
                    Observation(
                        datetime(2026, 10, day, 12, offset, 1), img, {"cow": 0.9}, (b,)
                    ),
                ),
            )
            [saved] = identifier.identify(ev, f"{day}{offset}" * 16)
            register.provide(saved.sighting, Given(name=cow_name, by="agrigate"))
    # No gray-*.npy exists while only colour tracks have been seen.
    assert not list(register.sightings.glob("*/gray-*.npy"))

    # Dark monochrome IR frame (white patch is only 60/255, black stays 0).
    dark_ir = patterned((60, 0, 0, 0), tint=(0, 0, 0))
    ev_night = DetectionEvent(
        SOURCE,
        (
            Observation(datetime(2026, 10, 3, 2, 0, 0), dark_ir, {"cow": 0.9}, (box,)),
            Observation(datetime(2026, 10, 3, 2, 0, 1), dark_ir, {"cow": 0.9}, (box,)),
        ),
    )
    [found] = identifier.identify(ev_night, "f" * 32)
    assert found.name == "412" and found.recognised
    assert list(register.sightings.glob("*/gray-patch-v1.npy"))


def test_provider_outlier_is_quarantined_and_written_to_seen_suspects(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    for day in (1, 2, 3):
        saved = TrackIdentifier(register).identify(
            event(day, whole_register()), f"{day}" * 32
        )
        for ind, cow_name in zip(saved, COATS, strict=True):
            register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))
    clean_vectors = len(register.known().gallery.vectors)
    assert register.known().suspects == ()

    # Provider mislabels a green cow ("233") as red cow ("412").
    [bad] = TrackIdentifier(register).identify(
        event(4, [(99, "233", PLACES[0])]), "4" * 32
    )
    register.provide(bad.sighting, Given(name="412", by="agrigate"))
    known = register.known()
    assert len(known.gallery.vectors) == clean_vectors
    assert [(s.id, s.given, s.suggested, s.quarantined) for s in known.suspects] == [
        (bad.sighting, "412", "233", True)
    ]
    # Seen snapshot carries the suspect for the web UI review queue.
    identifier = TrackIdentifier(register)
    identifier.observe(SOURCE, observation(5, 0, []))
    register.flush()
    seen = json.loads((register.directory / "seen.json").read_text())
    assert seen["suspects"] == [
        {
            "id": bad.sighting,
            "given": "412",
            "suggested": "233",
            "quarantined": True,
        }
    ]

    # Once a person confirms/names that sighting, it is never quarantined again.
    name(register, {bad.sighting: "412"})
    confirmed = register.known()
    assert len(confirmed.gallery.vectors) > clean_vectors
    assert confirmed.suspects == ()


def test_corrupt_sighting_and_later_files_are_skipped_safely(tmp_path, caplog):
    import logging

    register = register_of(tmp_path)
    model = register.model
    assert model is not None
    saved = TrackIdentifier(register).identify(event(1, whole_register()), "1" * 32)
    good, corrupt_json, corrupt_later, _ = saved
    for ind, cow_name in zip(saved, COATS, strict=True):
        register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))

    (register.sightings / corrupt_json.sighting / "sighting.json").write_text("{bad")
    (
        register.sightings / corrupt_later.sighting / f"later-{model.key}.npy"
    ).write_bytes(b"not-a-valid-npy")

    # Fresh register forces re-reading sighting.json and index from disk.
    fresh = register_of(tmp_path)
    caplog.set_level(logging.WARNING)
    known = fresh.known()
    assert good.sighting in known.names
    assert "412" in known.gallery.names
    assert "233" not in known.gallery.names
    assert "87" in known.gallery.names
    fresh.tidy()
    assert "Skipping" in caplog.text


def test_later_vectors_are_thinned_per_name_in_memory_without_altering_disk(tmp_path):
    register = register_of(tmp_path)
    model = register.model
    assert model is not None
    ids = []
    for day in (1, 2):
        [ind] = TrackIdentifier(register).identify(
            event(day, [(1, "412", PLACES[0])]), f"{day}" * 32
        )
        register.provide(ind.sighting, Given(name="412", by="agrigate"))
        ids.append(ind.sighting)
        later = np.tile(np.asarray([[1.0, 0.0, 0.0]], np.float32), (400, 1))
        register.keep_later(ind.sighting, later)

    fresh = register_of(tmp_path)
    known = fresh.known()
    # 2 saved sightings × 3 crops each + capped later.
    saved_crops = sum(
        SightingRecord.model_validate_json(
            (register.sightings / sid / "sighting.json").read_text()
        ).crops
        for sid in ids
    )
    assert (
        len(known.gallery.vectors) - saved_crops <= register_module.LATER_PER_NAME_MAX
    )
    # On-disk files are untouched.
    for sid in ids:
        assert len(np.load(register.sightings / sid / f"later-{model.key}.npy")) == 400


def test_later_unlike_and_alike_of_ignore_zero_and_non_finite_rows(tmp_path):
    good_a = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    good_b = np.array([0.95, 0.3122499, 0.0, 0.0], np.float32)
    zero = np.zeros(4, np.float32)
    sighting = crops_module.Sighting("a" * 32, good_a[None], False)
    later = tracking_module._Later()
    assert not later.add(zero, sighting, [])
    assert not later.add(np.array([np.nan, 0.0, 0.0, 0.0], np.float32), sighting, [])
    assert later.add(good_b, sighting, [])

    class ScriptedModel:
        def __init__(self, key: str, rows: list[np.ndarray]):
            self.key = key
            self._rows = list(rows)

        def embed(self, images):
            return np.stack([self._rows.pop(0) for _ in images]).astype(np.float32)

    same_model = ScriptedModel("same", [good_a, zero, good_b])
    alike_model = ScriptedModel(
        "alike",
        [np.array([0.0, 1.0, 0.0, 0.0], np.float32), zero],
    )
    register = register_of(tmp_path)
    register.model = same_model  # type: ignore[assignment]
    register.likeness = alike_model  # type: ignore[assignment]
    visit = visits_module.Visit(register.rules)
    img = np.full((32, 32, 3), 120, np.uint8)
    for sec in range(3):
        visit.pictures.append(
            crops_module.Seen(1024, datetime(2026, 10, 1, 12, 0, sec), img, ())
        )
    # Row 1 has a zero `same` vector: skipped without aborting row 2. Row 2 has
    # a zero `alike` vector: skipped instead of being kept as "novel".
    kept = visits_module.select_unlike(register, "412", visit)
    assert len(kept) == 1
    assert np.allclose(kept[0].vector, good_a)

    # Legacy non-finite likeness file is ignored rather than poisoning checks.
    sid = "b" * 32
    folder = register.sightings / sid
    folder.mkdir(parents=True)
    record = SightingRecord(
        id=sid,
        camera="a" * 12,
        label="cow",
        track=1,
        seen="2026-10-01T12:00:00",
        crops=1,
    )
    (folder / "sighting.json").write_text(record.model_dump_json(), encoding="utf-8")
    np.save(
        folder / "likeness-alike.npy",
        np.array([[np.nan, 0.0, 0.0, 0.0]], np.float32),
    )
    assert register.alike_of(sid) is None
    register.close()


def test_gray_wait_false_keeps_previous_gallery_and_avoids_colour_fallback(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 1)

    class ConstModel:
        key = "const"

        def embed(self, images):
            return np.tile(
                np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (len(images), 1)
            )

    register = register_of(tmp_path)
    register.model = ConstModel()  # type: ignore[assignment]
    img = np.full((32, 32, 3), 80, np.uint8)
    ids = []
    for i, cow_name in enumerate(("10", "20")):
        sid = f"{i:032x}"
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=i + 1,
            seen=f"2026-10-0{i + 1}T12:00:00",
            crops=1,
            monochrome=True,
        )
        register.save(
            rec,
            [img],
            np.array([[1.0, 0.0, 0.0, 0.0]], np.float32),
            Given(name=cow_name, by="person"),
        )
        ids.append(sid)
    known1 = register.known()
    blocked = Event()
    late = []
    monkeypatch.setattr(
        register, "_build_gray", lambda _known: late.append(not blocked.wait(5))
    )
    # First monochrome lookup before any grey gallery exists returns None and
    # must not match against the colour gallery, nor wait for the grey one
    # being built.
    assert register.gray(known1, wait=False) is None
    identifier = TrackIdentifier(register)
    mono_sighting = crops_module.Sighting(
        "c" * 32, np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), True
    )
    from concurrent.futures import Future, ThreadPoolExecutor

    done: Future[crops_module.Sighting | None] = Future()
    done.set_result(mono_sighting)
    track = tracking_module._Track("cow", datetime(2026, 10, 3, 12, 0, 0))
    track.sighting = done
    identifier._tracks[SOURCE] = {1: track}
    decided = identifier._decided(
        SOURCE, replace(known1, threshold=0.0), wait_gray=False
    )
    assert not decided[1].recognised
    blocked.set()
    register._galleries.shutdown(wait=True)
    assert late == [False]

    # Once a grey gallery is cached, a new signature serves the previous grey
    # gallery while refreshing in the background.
    register._galleries = ThreadPoolExecutor(max_workers=1)
    cached_gallery = Gallery.of(())
    register._gray_cache = ((0, 0, 0), cached_gallery, 0.42)
    monkeypatch.setattr(register, "_refresh_gray", lambda _known: None)
    assert register.gray(known1, wait=False) == (cached_gallery, 0.42)
    register.close()


def test_keep_seen_persists_uncapped_quarantined_ids(tmp_path):
    register = register_of(tmp_path)
    q_ids = [f"{i:032x}" for i in range(30)]
    snap = CameraSeen(updated="2026-12-06T09:30:00", individuals=[], unnamed=0)
    register.keep_seen("a" * 12, 0.33, snap, ["10"], suspects=[], quarantined=q_ids)
    saved = json.loads((register.directory / "seen.json").read_text(encoding="utf-8"))
    assert saved["quarantined"] == sorted(q_ids)
    register.close()


def test_keep_records_monochrome_flag_on_sighting(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    gray_img = np.full((32, 32, 3), 90, np.uint8)
    seen = crops_module.Seen(1024, datetime(2026, 10, 1, 12, 0, 0), gray_img, ())
    saved = identifier._keep(SOURCE, 7, "cow", seen.moment, [seen], None)
    assert saved is not None
    record = SightingRecord.model_validate_json(
        (register.sightings / saved.id / "sighting.json").read_bytes()
    )
    assert record.monochrome is True
    register.close()


def test_gray_quarantine_survives_subsequent_provide_until_person_reviews(tmp_path):
    register = register_of(tmp_path)
    img = np.full((32, 32, 3), 90, np.uint8)
    vec = np.array([[1.0, 0.0, 0.0]], np.float32)
    sid_gray = "1" * 32
    sid_new = "2" * 32
    for sid, cow_name in ((sid_gray, "45"), (sid_new, "10")):
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T12:00:00",
            crops=1,
        )
        register.save(rec, [img], vec, Given(name=cow_name, by="agrigate"))
    with register._lock:
        register._gray_outliers = frozenset({sid_gray})
    sid_extra = "3" * 32
    rec_extra = SightingRecord(
        id=sid_extra,
        camera="a" * 12,
        label="cow",
        track=2,
        seen="2026-10-01T13:00:00",
        crops=1,
    )
    register.save(rec_extra, [img], vec, Given(name="10", by="agrigate"))
    # Reload triggered by a new provider sighting retains the greyscale flag.
    assert sid_gray in register.known().quarantined
    # Naming the sighting manually releases it on the next reload.
    (register.directory / "names.json").write_text(
        json.dumps({"version": 1, "names": {sid_gray: "89"}}), encoding="utf-8"
    )
    assert sid_gray not in register.known().quarantined
    register.close()


def test_truncated_zero_byte_npy_files_are_rebuilt_or_skipped(tmp_path):
    register = register_of(tmp_path)
    assert register.model is not None
    img = np.full((32, 32, 3), (40, 80, 140), np.uint8)
    vec = np.array([[1.0, 0.0, 0.0]], np.float32)
    sid = "4" * 32
    rec = SightingRecord(
        id=sid,
        camera="a" * 12,
        label="cow",
        track=1,
        seen="2026-10-01T12:00:00",
        crops=1,
    )
    register.save(rec, [img], vec, Given(name="10", by="agrigate"))
    folder = register.sightings / sid
    (folder / f"vectors-{register.model.key}.npy").write_bytes(b"")
    (folder / f"gray-{register.model.key}.npy").write_bytes(b"")
    (folder / f"later-{register.model.key}.npy").write_bytes(b"")
    (folder / f"likeness-{register.likeness.key}.npy").write_bytes(b"")
    register._cached_vectors.clear()
    register._cached_gray.clear()
    register._later.clear()
    rebuilt_vec = register._vectors(register.model, folder, rec)
    assert len(rebuilt_vec) == 1
    rebuilt_gray, mono = register._gray_vectors(register.model, rec)
    assert len(rebuilt_gray) == 1 and not mono
    assert register._later_vectors(register.model.key, sid) is None
    rebuilt_alike = register.alike_of(sid)
    assert rebuilt_alike is not None and len(rebuilt_alike) == 1
    register.close()


def test_build_gray_excludes_colour_quarantined_without_sticking(tmp_path):
    register = register_of(tmp_path)
    img = np.full((32, 32, 3), 90, np.uint8)
    vec = np.array([[1.0, 0.0, 0.0]], np.float32)
    sid_keep = "5" * 32
    sid_drop = "6" * 32
    for sid, cow_name in ((sid_keep, "10"), (sid_drop, "45")):
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T12:00:00",
            crops=1,
            monochrome=True,
        )
        register.save(rec, [img], vec, Given(name=cow_name, by="agrigate"))
    known = replace(register.known(), colour_quarantined=frozenset({sid_drop}))
    with register._gray_lock:
        gallery, _ = register._build_gray(known)
    assert gallery.names == ("10",)
    # Propagated colour exclusions must not leak into greyscale's own outlier set.
    assert sid_drop not in register._gray_outliers
    register.close()


def test_unset_threshold_logs_blockers_only_when_calibrated(
    tmp_path, caplog, monkeypatch
):
    register = register_of(tmp_path)
    day1 = TrackIdentifier(register).identify(event(1, whole_register()), "e" * 32)
    day2 = TrackIdentifier(register).identify(event(2, whole_register()), "f" * 32)
    coat_names = list(COATS)
    rotated = coat_names[1:] + coat_names[:1]
    named = {i.sighting: coat_names[i.track_id - 1] for i in day1} | {
        i.sighting: rotated[i.track_id - 1] for i in day2
    }
    name(register, named)
    register.close()

    caplog.set_level(logging.INFO, logger=register_module.logger.name)
    deferred = register_of(tmp_path)
    scheduled: list[int] = []
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 1)
    monkeypatch.setattr(
        deferred,
        "_set_threshold",
        lambda known, items, outliers: scheduled.append(len(items)),
    )
    deferred.known()
    deferred.flush()
    assert scheduled == [len(named)]
    assert "No colour threshold reached" not in caplog.text
    deferred.close()

    caplog.clear()
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 50)
    sync = register_of(tmp_path)
    assert sync.known().threshold is None
    assert "No colour threshold reached 99.0% precision" in caplog.text
    assert " via " in caplog.text
    sync.close()


def test_monochrome_sightings_stay_out_of_colour_gallery_and_keep_gray_matching(
    tmp_path,
):
    class ChannelModel:
        key = "chan-v1"

        def embed(self, images):
            rows = []
            for image in images:
                # Encode average B, G, R channels plus brightness contrast so
                # distinct greyscale levels remain distinguishable.
                b, g, r = image.mean(axis=(0, 1))
                top = float(image[:16].mean())
                bot = float(image[16:].mean())
                vec = np.array([b, g, r, top - bot, 10.0], np.float32)
                rows.append(vec / max(float(np.linalg.norm(vec)), 1e-6))
            return np.stack(rows)

    def make_patch(colour, split_delta=0):
        img = np.full((32, 32, 3), colour, np.uint8)
        if split_delta:
            img[:16] = np.clip(img[:16].astype(int) + split_delta, 0, 255).astype(
                np.uint8
            )
            img[16:] = np.clip(img[16:].astype(int) - split_delta, 0, 255).astype(
                np.uint8
            )
        return img

    register = register_of(tmp_path)
    register.model = ChannelModel()  # type: ignore[assignment]
    colour_a = make_patch((20, 40, 220))
    mono_explicit = make_patch((120, 120, 120), split_delta=60)
    mono_legacy = make_patch((120, 120, 120), split_delta=-60)

    sid_colour = "a" * 32
    sid_mono = "b" * 32
    sid_legacy = "c" * 32
    for sid, nm, img, mono_flag, day in (
        (sid_colour, "10", colour_a, False, 1),
        (sid_mono, "20", mono_explicit, True, 1),
        (sid_legacy, "30", mono_legacy, None, 2),
    ):
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen=f"2026-10-0{day}T12:00:00",
            crops=1,
            monochrome=mono_flag,
        )
        register.save(
            rec,
            [img],
            register.model.embed([img]),
            Given(name=nm, by="person"),
        )

    known = register.known()
    # All three remain known and protected from cleanup, while only the colour
    # sighting enters the RGB gallery.
    assert set(known.names) == {sid_colour, sid_mono, sid_legacy}
    assert known.gallery.names == ("10",)
    register.tidy()
    assert (register.sightings / sid_mono).is_dir()
    assert (register.sightings / sid_legacy).is_dir()

    # The greyscale gallery includes both colour (converted) and monochrome sightings.
    gray = register.gray(known, wait=True)
    assert gray is not None
    assert gray[0].names == ("10", "20", "30")
    register.close()

    # An infrared-only installation keeps colour gallery empty and calibrates gray.
    ir_dir = tmp_path / "ir-only"
    ir_dir.mkdir()
    ir_register = register_of(ir_dir)
    ir_register.model = ChannelModel()  # type: ignore[assignment]
    for day in (1, 2):
        for idx, (nm, delta, base) in enumerate(
            (("10", 80, 120), ("20", -80, 120), ("30", 10, 40), ("40", 10, 210))
        ):
            sid = f"{day}{idx:031x}"
            img = make_patch((base, base, base), split_delta=delta)
            rec = SightingRecord(
                id=sid,
                camera="a" * 12,
                label="cow",
                track=idx + 1,
                seen=f"2026-10-0{day}T12:00:00",
                crops=1,
                monochrome=True,
            )
            ir_register.save(
                rec,
                [img],
                ir_register.model.embed([img]),
                Given(name=nm, by="agrigate"),
            )
    ir_known = ir_register.known()
    assert ir_known.gallery.names == ()
    assert ir_known.threshold is None
    ir_gray = ir_register.gray(ir_known, wait=True)
    assert ir_gray is not None
    assert ir_gray[0].names == ("10", "20", "30", "40")
    assert ir_gray[1] is not None
    ir_register.close()


def test_legacy_monochrome_missing_crop_and_gray_shortcut(tmp_path, caplog):
    register = register_of(tmp_path)
    assert register.model is not None
    colour_img = np.full((32, 32, 3), (20, 40, 220), np.uint8)
    sid_missing = "e" * 32
    sid_gray_file = "f" * 32
    for sid, nm in ((sid_missing, "10"), (sid_gray_file, "20")):
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T12:00:00",
            crops=1,
            monochrome=None,
        )
        register.save(
            rec,
            [colour_img],
            register.model.embed([colour_img]),
            Given(name=nm, by="person"),
        )
    # Remove crops after embeddings exist: missing crop falls back to colour
    # with a warning instead of failing known() or tidy(); existing gray-*.npy
    # short-circuits without reading crops at all.
    (register.sightings / sid_missing / "crop-1.jpg").unlink()
    np.save(
        register.sightings / sid_gray_file / f"gray-{register.model.key}.npy",
        register.model.embed([colour_img]),
    )
    (register.sightings / sid_gray_file / "crop-1.jpg").unlink()
    caplog.set_level(logging.WARNING, logger=register_module.logger.name)
    known = register.known()
    assert known.gallery.names == ("10", "20")
    assert sid_missing in caplog.text
    assert sid_gray_file not in caplog.text
    register.tidy()
    register.close()


def test_build_gray_enforces_native_ir_floor_even_when_ir_is_minority_of_asked_max(
    tmp_path, monkeypatch, caplog
):
    from aidetector.adapters.individuals import scoring as scoring_module

    # Cap ASKED_MAX below total sightings so converted daytime sightings could
    # crowd native IR out of the pooled calibration sample, and lower the
    # native-IR gate so this test stays fast.
    monkeypatch.setattr(scoring_module, "ASKED_MAX", 8)
    monkeypatch.setattr(register_module, "GRAY_MONO_ASK_MIN", 4)

    register = register_of(tmp_path)
    register.model = _QuadrantModel()  # type: ignore[assignment]

    # Seed 16 clean converted-daytime sightings across 2 days (4 distinct cows × 4).
    clean_entries = [
        (1, 0, PLACES[0]),
        (2, 1, PLACES[1]),
        (3, 2, PLACES[2]),
        (4, 3, PLACES[3]),
    ]
    all_named: dict[str, str] = {}
    for day in (1, 2):
        for rep, hour in enumerate((8, 9)):
            saved = TrackIdentifier(register).identify(
                _quadrant_event(day, hour, clean_entries, monochrome=False),
                f"{day}{rep:02d}" + "0" * 29,
            )
            for ind, cow_name in zip(saved, COATS, strict=True):
                all_named[ind.sighting] = cow_name

    # Add 4 clashing native-IR sightings on day 3 (all 4 cows show quadrant 0 in IR,
    # so native IR alone cannot reach 99% precision even though pooled daytime can).
    bad_ir_entries = [
        (1, 0, PLACES[0]),
        (2, 0, PLACES[1]),
        (3, 0, PLACES[2]),
        (4, 0, PLACES[3]),
    ]
    ir_saved = TrackIdentifier(register).identify(
        _quadrant_event(3, 22, bad_ir_entries, monochrome=True),
        "322" + "0" * 29,
    )
    for ind, cow_name in zip(ir_saved, COATS, strict=True):
        all_named[ind.sighting] = cow_name
    # Person-named so quarantine does not strip the clashing IR sightings.
    name(register, all_named)

    # First verify cold start (< GRAY_MONO_ASK_MIN): pooled threshold stays set.
    monkeypatch.setattr(register_module, "GRAY_MONO_ASK_MIN", 10)
    gray_cold = register.gray(register.known())
    assert gray_cold is not None and gray_cold[1] is not None

    # Now with GRAY_MONO_ASK_MIN = 4 (and ASKED_MAX = 8 < 20 sightings): the second
    # native-IR pass must engage, unset the threshold, and log native-IR blockers.
    monkeypatch.setattr(register_module, "GRAY_MONO_ASK_MIN", 4)
    register._gray_cache = None
    caplog.clear()
    with caplog.at_level(logging.INFO):
        gray_enforced = register.gray(register.known())
    assert gray_enforced is not None and gray_enforced[1] is None
    assert "No native infrared threshold reached" in caplog.text
    register.close()


def test_monochrome_reload_reuses_colour_gallery_and_preserves_async_threshold(
    tmp_path, monkeypatch
):
    from aidetector.adapters.individuals.scoring import Calibration, Suspect

    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 2)
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)

    entered = Event()
    release = Event()
    set_thr_calls: list[int] = []
    orig_set_thr = register_module.Register._set_threshold
    orig_find_suspects = register_module.find_suspects

    def wrapped_set_thr(self, known, named, outliers):
        set_thr_calls.append(len(named))
        entered.set()
        release.wait(timeout=5.0)
        return orig_set_thr(self, known, named, outliers)

    def stub_calibrate(sightings, precision, *a, **k):
        return Calibration(0.42)

    def stub_suspects(sightings, candidates, gallery, threshold, outliers, limit=24):
        if threshold is not None and sightings:
            return [Suspect(sightings[0].id, sightings[0].name, "803", False, 0.55)]
        return orig_find_suspects(
            sightings, candidates, gallery, threshold, outliers, limit
        )

    monkeypatch.setattr(register_module.Register, "_set_threshold", wrapped_set_thr)
    monkeypatch.setattr(register_module, "calibrate", stub_calibrate)
    monkeypatch.setattr(register_module, "find_suspects", stub_suspects)

    colour_names: dict[str, str] = {}
    for day in (1, 2):
        saved = ident.identify(
            event(
                day,
                [
                    (day * 10 + 1, (0, 0, 255), PLACES[0]),
                    (day * 10 + 2, (255, 0, 0), PLACES[1]),
                ],
            ),
            f"{day:02d}" + "a" * 30,
        )
        for ind, cow_name in zip(saved, ("412", "803"), strict=True):
            colour_names[ind.sighting] = cow_name
    for sid, cow_name in colour_names.items():
        reg.provide(sid, Given(name=cow_name, by="robot1"))

    known_before_ir = reg.known()
    assert entered.wait(timeout=5.0)
    assert len(set_thr_calls) == 1
    assert known_before_ir.threshold is None
    assert known_before_ir.colour_suspects == ()

    [ir_ind] = ident.identify(
        _quadrant_event(2, 22, [(91, 0, PLACES[0])], monochrome=True),
        "b" * 32,
    )
    reg.provide(ir_ind.sighting, Given(name="412", by="robot1"))
    known_after_ir = reg.known()
    assert known_after_ir.signature != known_before_ir.signature
    assert known_after_ir.gallery is known_before_ir.gallery
    assert len(set_thr_calls) == 1

    # Releasing the in-flight calibration lands threshold + colour_suspects on the reused gallery.
    release.set()
    reg._thresholds.submit(lambda: None).result(timeout=5.0)
    known_settled = reg.known()
    assert known_settled.gallery is known_before_ir.gallery
    assert known_settled.threshold == pytest.approx(0.42)
    assert len(known_settled.colour_suspects) == 1
    assert known_settled.colour_suspects[0].id in colour_names

    # A second IR arrival preserves threshold and colour_suspects without rebuilding colour.
    [ir_ind2] = ident.identify(
        _quadrant_event(2, 23, [(92, 1, PLACES[1])], monochrome=True),
        "c" * 32,
    )
    reg.provide(ir_ind2.sighting, Given(name="803", by="robot1"))
    known_after_ir2 = reg.known()
    assert known_after_ir2.gallery is known_before_ir.gallery
    assert known_after_ir2.threshold == pytest.approx(0.42)
    assert known_after_ir2.colour_suspects == known_settled.colour_suspects
    assert known_settled.colour_suspects[0] in known_after_ir2.suspects
    assert len(set_thr_calls) == 1
    reg.close()


def test_stale_async_colour_threshold_is_discarded_and_gray_suspects_replace(
    tmp_path, monkeypatch
):
    from aidetector.adapters.individuals.records import SuspectSighting
    from aidetector.adapters.individuals.scoring import Calibration

    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 2)
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)

    first_entered = Event()
    release_first = Event()
    calls = 0

    def stub_calibrate(sightings, precision, *a, **k):
        nonlocal calls
        calls += 1
        if calls == 1:
            first_entered.set()
            release_first.wait(timeout=5.0)
            return Calibration(0.11)
        return Calibration(0.77)

    monkeypatch.setattr(register_module, "calibrate", stub_calibrate)

    for day in (1, 2):
        saved = ident.identify(
            event(
                day,
                [
                    (day * 10 + 1, (0, 0, 255), PLACES[0]),
                    (day * 10 + 2, (255, 0, 0), PLACES[1]),
                ],
            ),
            f"{day:02d}" + "e" * 30,
        )
        for ind, cow_name in zip(saved, ("412", "803"), strict=True):
            reg.provide(ind.sighting, Given(name=cow_name, by="robot1"))

    known_v1 = reg.known()
    assert first_entered.wait(timeout=5.0)

    # Genuine colour arrival creates a new gallery; the older in-flight 0.11 must not land.
    [extra] = ident.identify(event(3, [(31, (0, 0, 255), PLACES[0])]), "f" * 32)
    reg.provide(extra.sighting, Given(name="412", by="robot1"))
    known_v2 = reg.known()
    assert known_v2.gallery is not known_v1.gallery

    release_first.set()
    reg._thresholds.submit(lambda: None).result(timeout=5.0)
    known_final = reg.known()
    assert known_final.gallery is known_v2.gallery
    assert known_final.threshold == pytest.approx(0.77)

    # Stale grey suspects are replaced (not kept by union) when _build_gray finds none.
    stale_gray = SuspectSighting(
        id="0" * 32, given="412", suggested="803", quarantined=False
    )
    with reg._lock:
        reg._gray_suspects = (stale_gray,)
        reg._known = replace(
            reg._known,
            suspects=(*reg._known.colour_suspects, stale_gray),
        )
    monkeypatch.setattr(register_module, "find_suspects", lambda *a, **k: [])
    reg.gray(reg.known(), wait=True)
    assert stale_gray not in reg.known().suspects
    reg.close()


def test_equal_length_later_replacement_invalidates_colour_gallery(tmp_path):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    [saved] = ident.identify(
        event(1, [(1, (0, 0, 255), PLACES[0])]),
        "d" * 32,
    )
    name(reg, {saved.sighting: "412"})
    initial = reg.known()

    vec_a = np.asarray([[1.0, 0.0, 0.0]], np.float32)
    vec_b = np.asarray([[0.0, 1.0, 0.0]], np.float32)
    reg.keep_later(saved.sighting, vec_a)
    after_a = reg.known()
    assert after_a.gallery is not initial.gallery

    reg.keep_later(saved.sighting, vec_b)
    after_b = reg.known()
    assert after_b.gallery is not after_a.gallery
    reg.close()


def test_gray_threshold_enforces_joint_precision_and_post_quarantine_centre(
    tmp_path, monkeypatch
):
    from aidetector.adapters.individuals.scoring import CalibrationAnswer

    # Exact non-monotonicity counterexample (target 75%):
    # pooled min = 0.60 (.95 ok, .90 wrong, .70 ok, .60 ok), native min = 0.85 (.96 ok, .85 ok).
    # max(0.60, 0.85) = 0.85 fails pooled precision (1/2 = 50%); true joint cut is 0.95.
    pooled = Calibration(
        threshold=0.60,
        answers=(
            CalibrationAnswer("p1", "A", "A", 0.95, False),
            CalibrationAnswer("p2", "A", "B", 0.90, False),
            CalibrationAnswer("p3", "A", "A", 0.70, False),
            CalibrationAnswer("p4", "A", "A", 0.60, False),
        ),
    )
    mono_ok = Calibration(
        threshold=0.85,
        answers=(
            CalibrationAnswer("m1", "A", "A", 0.96, False),
            CalibrationAnswer("m2", "A", "A", 0.85, False),
        ),
    )
    # Minimal sightings list meeting GRAY_MONO_ASK_MIN (patched to 2).
    monkeypatch.setattr(register_module, "GRAY_MONO_ASK_MIN", 2)
    vec = np.asarray([[1.0, 0.0, 0.0]], np.float32)
    cal_named = [
        NamedSighting("m1", "A", "2026-10-01", vec),
        NamedSighting("m2", "A", "2026-10-02", vec),
        NamedSighting("p1", "A", "2026-10-01", vec),
    ]
    monkeypatch.setattr(register_module, "calibrate", lambda *_a, **_k: mono_ok)
    thr, _, _ = register_module._gray_threshold(pooled, cal_named, {"m1", "m2"}, 0.75)
    assert thr == pytest.approx(0.95)

    # When no common cut satisfies both populations simultaneously, return None.
    mono_disjoint = Calibration(
        threshold=0.85,
        answers=(
            CalibrationAnswer("m1", "A", "B", 0.97, False),
            CalibrationAnswer("m2", "A", "A", 0.96, False),
            CalibrationAnswer("m3", "A", "A", 0.92, False),
            CalibrationAnswer("m4", "A", "A", 0.85, False),
        ),
    )
    monkeypatch.setattr(register_module, "calibrate", lambda *_a, **_k: mono_disjoint)
    thr_none, _, _ = register_module._gray_threshold(
        pooled, cal_named, {"m1", "m2"}, 0.75
    )
    assert thr_none is None

    # Empty native answers must fail closed once the native gate applies.
    monkeypatch.setattr(
        register_module, "calibrate", lambda *_a, **_k: Calibration(None, ())
    )
    thr_empty, _, _ = register_module._gray_threshold(
        pooled, cal_named, {"m1", "m2"}, 0.75
    )
    assert thr_empty is None

    # _build_gray must centre using _centre(clean_named) after gray quarantine,
    # differing from the pre-quarantine normalized mean when adaptation is active.
    class DistinctGrayModel:
        key = "distinct-gray-v1"

        def embed(self, images):
            out = []
            for img in images:
                level = int(round(float(img.mean())))
                vec = {
                    220: [0.95, 0.31225, 0.0],
                    200: [0.99, 0.14107, 0.0],
                    150: [0.31225, 0.95, 0.0],
                    130: [0.14107, 0.99, 0.0],
                    40: [0.0, 0.0, 1.0],
                }[level]
                out.append(np.array(vec, np.float32))
            return np.stack(out)

    reg = register_of(tmp_path)
    reg.model = DistinctGrayModel()  # type: ignore[assignment]
    samples = [
        ("A", 1, np.full((60, 60, 3), 220, np.uint8)),
        ("A", 2, np.full((60, 60, 3), 200, np.uint8)),
        ("B", 1, np.full((60, 60, 3), 150, np.uint8)),
        ("B", 2, np.full((60, 60, 3), 130, np.uint8)),
        ("C", 3, np.full((60, 60, 3), 40, np.uint8)),
    ]
    ids = []
    for idx, (who, day, img) in enumerate(samples):
        sid = f"{idx + 1:032x}"
        ids.append(sid)
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=idx + 1,
            seen=f"2026-10-0{day}T12:00:00",
            crops=1,
            monochrome=True,
        )
        reg.save(rec, [img], reg.model.embed([img]), Given(name=who, by="agrigate"))
    # Force ids[4] (outlier along z-axis) to be quarantined.
    monkeypatch.setattr(
        register_module,
        "_quarantine",
        lambda raw, *_a, **_k: (
            [s for s in raw if s.id != ids[4]],
            [Outlier(ids[4], "C", "A", 0.1, 0.9, 0.1)],
        ),
    )
    gray = reg.gray(reg.known(), wait=True)
    assert gray is not None and gray[0].adaptation is not None
    expected_clean = [
        NamedSighting(sid, who, f"2026-10-0{day}", reg.model.embed([img]))
        for sid, (who, day, img) in zip(ids[:4], samples[:4], strict=True)
    ]
    pre_quarantine_centre = np.mean(
        [reg.model.embed([img])[0] for _, _, img in samples],
        axis=0,
    )
    probe = np.asarray([[0.6, 0.2, 0.77]], np.float32)
    probe = probe / np.linalg.norm(probe)
    # Must match post-quarantine Gallery.of(expected_clean), NOT pre-quarantine centre.
    np.testing.assert_allclose(
        gray[0].similarities(probe),
        Gallery.of(expected_clean).similarities(probe),
        atol=1e-6,
    )
    assert not np.allclose(
        gray[0].similarities(probe),
        Gallery.of(expected_clean, pre_quarantine_centre).similarities(probe),
        atol=1e-3,
    )
    reg.close()


def _provide(reg, ident, day, colour, place, cow_name, event_id):
    [ind] = ident.identify(event(day, [(day, colour, place)]), event_id)
    reg.provide(ind.sighting, Given(name=cow_name, by="robot1"))
    return ind.sighting


def _held(monkeypatch, first, later, held=1):
    """Thresholds for `calibrate` to give a gallery that is large with two
    sightings, the `held` one only once released."""
    entered, release, asked = Event(), Event(), []

    def calibrate(sightings, *_a, **_k):
        if len(sightings) < 2:
            return Calibration(None)
        asked.append(len(sightings))
        if len(asked) == held:
            entered.set()
            release.wait(timeout=5.0)
        return Calibration(first if len(asked) == 1 else later)

    monkeypatch.setattr(register_module, "calibrate", calibrate)
    return entered, release, asked


def test_large_gallery_keeps_its_threshold_until_the_next_is_calculated(
    tmp_path, monkeypatch
):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 1)
    entered, release, asked = _held(monkeypatch, 0.42, 0.66, held=2)
    for day in (1, 2):
        _provide(
            reg, ident, day, (0, 0, 255), PLACES[0], "412", f"{day:02d}" + "a" * 30
        )
    reg.known()
    reg.flush()
    calculated = reg.known()
    assert calculated.threshold == pytest.approx(0.42)

    # Half as many sightings again: calculated again, and 0.42 stands meanwhile.
    _provide(reg, ident, 3, (255, 0, 0), PLACES[1], "803", "b" * 32)
    pending = reg.known()
    assert pending.gallery is not calculated.gallery
    assert pending.threshold == pytest.approx(0.42)
    assert entered.wait(timeout=5.0)

    # A sighting that comes meanwhile neither undoes that calculation nor,
    # being too few, asks for another.
    monkeypatch.setattr(register_module, "RECALCULATE_SHARE", 1.0)
    _provide(reg, ident, 4, (0, 0, 255), PLACES[0], "412", "c" * 32)
    newest = reg.known()
    assert newest.gallery is not pending.gallery
    assert newest.threshold == pytest.approx(0.42)
    release.set()
    reg.flush()
    assert reg.known().gallery is newest.gallery
    assert reg.known().threshold == pytest.approx(0.66)
    assert asked == [2, 3]
    reg.close()


def test_a_person_changing_a_name_has_a_large_gallerys_threshold_calculated_again(
    tmp_path, monkeypatch, caplog
):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 1)
    monkeypatch.setattr(register_module, "RECALCULATE_SHARE", 1.0)
    entered, release, asked = _held(monkeypatch, 0.11, 0.77)
    sightings = [
        _provide(
            reg, ident, day, (0, 0, 255), PLACES[0], "412", f"{day:02d}" + "a" * 30
        )
        for day in (1, 2)
    ]
    reg.known()
    assert entered.wait(timeout=5.0)

    # What was being calculated is given up, for it asked with the old name.
    with caplog.at_level(logging.INFO):
        name(reg, {sightings[1]: "803"})
        assert reg.known().threshold is None
        release.set()
        reg.flush()
    assert reg.known().threshold == pytest.approx(0.77)
    assert asked == [2, 2]
    assert "0.110" not in caplog.text
    reg.close()


def test_large_gallery_starts_with_the_threshold_an_earlier_run_calculated(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 1)
    entered, release, _ = _held(monkeypatch, 0.42, 0.55, held=2)
    first = register_of(tmp_path)
    ident = TrackIdentifier(first)
    for day in (1, 2):
        _provide(
            first, ident, day, (0, 0, 255), PLACES[0], "412", f"{day:02d}" + "a" * 30
        )
    first.known()
    first.flush()
    first.close()

    # It stands while this run calculates its own.
    again = register_of(tmp_path)
    assert again.known().threshold == pytest.approx(0.42)
    assert entered.wait(timeout=5.0)
    release.set()
    again.flush()
    assert again.known().threshold == pytest.approx(0.55)
    again.close()

    # One for another precision, or a file that cannot be read, is not used.
    other = register_of(tmp_path, precision=0.9)
    assert other.known().threshold is None
    other.close()
    (tmp_path / "individuals" / "thresholds.json").write_text("{", encoding="utf-8")
    damaged = register_of(tmp_path)
    assert damaged.known().threshold is None
    damaged.close()


def test_closing_gives_up_a_threshold_being_calculated(tmp_path, monkeypatch):
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 1)
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    entered = Event()

    def calibrate(*_a, **_k):
        entered.set()
        reg._closing.wait(timeout=5.0)
        return Calibration(0.42)

    for day in (1, 2):
        _provide(
            reg, ident, day, (0, 0, 255), PLACES[0], "412", f"{day:02d}" + "a" * 30
        )
    monkeypatch.setattr(register_module, "calibrate", calibrate)
    reg.known()
    assert entered.wait(timeout=5.0)
    reg.close()
    assert reg.latest.threshold is None
    assert not (reg.directory / "thresholds.json").exists()


def _infrared_sighting(register, number, cow_name):
    vectors = np.zeros((1, 4), np.float32)
    vectors[0, number] = 1.0
    register.save(
        SightingRecord(
            id=f"{number:032x}",
            camera="a" * 12,
            label="cow",
            track=number + 1,
            seen=f"2026-10-0{number + 1}T12:00:00",
            crops=1,
            monochrome=True,
        ),
        [np.full((32, 32, 3), 80, np.uint8)],
        vectors,
        Given(name=cow_name, by="person"),
    )


def test_large_infrared_gallery_is_ready_before_its_threshold_is_calculated(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 1)
    monkeypatch.setattr(register_module, "RECALCULATE_SHARE", 1.0)
    entered, release, asked = _held(monkeypatch, 0.42, 0.66)
    register = register_of(tmp_path)
    _infrared_sighting(register, 0, "10")
    _infrared_sighting(register, 1, "20")

    # An event's names do not wait for the threshold, which is calculated behind.
    gallery, threshold = register.gray(register.known(), wait=True)
    assert set(gallery.names) == {"10", "20"}
    assert threshold is None
    assert entered.wait(timeout=5.0)

    # Nor does the next gallery, built for live pictures, which has a new name.
    _infrared_sighting(register, 2, "30")
    newer = register.known()
    assert register.gray(newer, wait=False) == (gallery, None)
    register._galleries.submit(lambda: None).result(timeout=5.0)
    gallery, threshold = register.gray(newer, wait=False)
    assert set(gallery.names) == {"10", "20", "30"}
    assert threshold is None

    # The threshold then serves that gallery, and one sighting more asked for
    # no other.
    release.set()
    register.flush()
    assert register.gray(newer, wait=False) == (gallery, 0.42)
    assert asked == [2]
    register.close()


def test_quarantine_excludes_outliers_before_thinning_later_vectors(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "LATER_PER_NAME_MAX", 4)
    reg = register_of(tmp_path)
    assert reg.model is not None

    def make_sighting(
        sid: str, day: int, vec: np.ndarray, later_count: int = 0
    ) -> None:
        folder = reg.sightings / sid
        folder.mkdir(parents=True)
        (folder / "sighting.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "id": sid,
                    "camera": camera_id(SOURCE),
                    "label": "cow",
                    "track": 1,
                    "seen": f"2026-10-0{day}T12:00:00",
                    "crops": 1,
                }
            ),
            encoding="utf-8",
        )
        np.save(
            folder / f"vectors-{reg.model.key}.npy",
            np.asarray([vec], np.float32),
        )
        if later_count:
            np.save(
                folder / f"later-{reg.model.key}.npy",
                np.repeat(np.asarray([vec], np.float32), later_count, axis=0),
            )

    axes = np.eye(4, dtype=np.float32)
    # Three distinct cows; "412" has 3 clean sightings (4 later vectors total)
    # plus 1 mislabelled provider sighting (looks like "233") carrying 20 later vectors.
    provided: dict[str, str] = {}
    for idx, (cow_name, axis) in enumerate((("412", 0), ("233", 1), ("87", 2))):
        for day in (1, 2, 3):
            sid = f"{idx}{day}" + "0" * 30
            later_n = 4 if (cow_name == "412" and day == 1) else 0
            make_sighting(sid, day, axes[axis], later_count=later_n)
            provided[sid] = cow_name
    outlier_sid = "99" + "0" * 30
    make_sighting(outlier_sid, 4, axes[1], later_count=20)
    provided[outlier_sid] = "412"

    for sid, cow_name in provided.items():
        reg.provide(sid, Given(name=cow_name, by="agrigate"))

    known = reg.known()
    assert outlier_sid in known.colour_quarantined
    # Clean "412" sightings keep all 4 later vectors (3 base + 4 later = 7 rows),
    # unaffected by the quarantined outlier's 20 later vectors.
    idx_412 = known.gallery.names.index("412")
    rows_412 = int(known.gallery.offsets[idx_412 + 1] - known.gallery.offsets[idx_412])
    assert rows_412 == 7
    reg.close()


def test_calculated_gray_threshold_uses_shared_subset_calibration(monkeypatch):
    rng = np.random.default_rng(73)
    dims = 12
    protos = np.eye(dims, dtype=np.float32)
    named: list[NamedSighting] = []
    mono_ids: set[str] = set()
    for day in range(1, 5):
        for c in range(12):
            v = protos[c] + 0.08 * rng.standard_normal((2, dims)).astype(np.float32)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            sid = f"g-{day}-{c}"
            if (day + c) % 2 == 0:
                mono_ids.add(sid)
            named.append(NamedSighting(sid, f"c{c:02d}", f"2026-10-0{day}", v))

    calls = 0
    orig = register_module.calibrate_with_subset

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(register_module, "calibrate_with_subset", spy)
    thr = register_module._calculated_gray_threshold(named, mono_ids, 0.99)
    assert thr is not None
    assert calls == 1


def test_register_caches_missing_later_outliers_on_later_updates_and_alike_of(
    tmp_path, monkeypatch
):
    reg = register_of(tmp_path)
    assert reg.model is not None
    img = np.full((32, 32, 3), (40, 80, 140), np.uint8)
    axes = np.eye(4, dtype=np.float32)
    sids: list[str] = []
    for cow_idx, cow_name in enumerate(("412", "233", "87")):
        for day in (1, 2, 3):
            sid = f"{cow_idx + 1}{day}" + "0" * 30
            rec = SightingRecord(
                id=sid,
                camera=camera_id(SOURCE),
                label="cow",
                track=1,
                seen=f"2026-10-0{day}T12:00:00",
                crops=1,
            )
            reg.save(
                rec,
                [img],
                axes[cow_idx : cow_idx + 1],
                Given(name=cow_name, by="agrigate"),
            )
            sids.append(sid)

    quarantine_calls = 0
    orig_quarantine = register_module._quarantine

    def spy_quarantine(*args, **kwargs):
        nonlocal quarantine_calls
        quarantine_calls += 1
        return orig_quarantine(*args, **kwargs)

    monkeypatch.setattr(register_module, "_quarantine", spy_quarantine)

    first = reg.known()
    assert quarantine_calls == 1
    # Sightings without later-*.npy are negative-cached as None.
    assert all(sid in reg._later and reg._later[sid] is None for sid in sids)

    # Updating later vectors rebuilds the gallery without re-running outlier quarantine.
    reg.keep_later(sids[0], axes[0:1])
    second = reg.known()
    assert second.gallery is not first.gallery
    assert quarantine_calls == 1
    assert reg._later[sids[0]] is not None

    # Adding a brand-new named sighting invalidates the outlier cache and re-runs it.
    extra_sid = "99" + "0" * 30
    extra_rec = SightingRecord(
        id=extra_sid,
        camera=camera_id(SOURCE),
        label="cow",
        track=1,
        seen="2026-10-04T12:00:00",
        crops=1,
    )
    reg.save(extra_rec, [img], axes[1:2], Given(name="412", by="agrigate"))
    third = reg.known()
    assert quarantine_calls == 2
    assert extra_sid in third.colour_quarantined

    # alike_of caches likeness embeddings in memory so repeated kept_of avoids disk loads.
    kept_first = reg.kept_of("412")
    assert len(kept_first) == 3
    loads = 0
    orig_load = np.load

    def spy_load(*args, **kwargs):
        nonlocal loads
        loads += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", spy_load)
    kept_second = reg.kept_of("412")
    assert len(kept_second) == 3
    assert loads == 0
    reg.close()
