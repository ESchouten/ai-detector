import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from aidetector.adapters.individuals import crops as crops_module
from aidetector.adapters.individuals import readers as readers_module
from aidetector.adapters.individuals import register as register_module
from aidetector.adapters.individuals import tracking as tracking_module
from aidetector.adapters.individuals import visits as visits_module
from aidetector.adapters.individuals.embedding import EmbeddingModel, model_key
from aidetector.adapters.individuals.exits import ExitFinder
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import Reading, TextReader
from aidetector.adapters.individuals.records import (
    CameraSeen,
    Finding,
    Given,
    NamesFile,
    ProvidedFile,
    ReadsRecord,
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
    InsideIdentifier,
    TrackIdentifier,
)
from aidetector.application.ports import IdentificationUnavailable, camera_id
from aidetector.configuration import (
    DepartureConfig,
    FindingConfig,
    IndividualsConfig,
    ReaderConfig,
)
from aidetector.domain.models import BoundingBox, DetectionEvent, Observation
from tests.support.individuals import READER_RULES, cow
from tests.support.onnx_model import (
    write_embedding_model,
    write_reader_models,
)

SOURCE = "rtsp://camera.invalid/stream"
# BGR coat colours stand in for coat patterns: the test model embeds mean colour.
COATS = {"412": (0, 0, 255), "233": (0, 255, 0), "87": (255, 0, 0), "15": (0, 255, 255)}
# 412 from her other side: the test model finds it like her, and unlike enough
# to be new.
TURNED = (0, 128, 255)
# A look the test model finds like her on her own track, and not like enough
# for a new track to be her.
FADED = (0, 210, 255)
PLACES = [
    (20, 40, 80, 100),
    (100, 40, 160, 100),
    (180, 40, 240, 100),
    (250, 40, 310, 100),
]


# A camera's picture by day has colour; one without is taken for infrared.
BARN = (110, 128, 146)


def observation(day, second, cows, label="cow", half=False):
    """Cows as coloured boxes, each outlined as its left half with `half`."""
    image = np.full((240, 320, 3), BARN, np.uint8)
    boxes = []
    for track, coat, (x1, y1, x2, y2) in cows:
        image[y1:y2, x1:x2] = COATS.get(coat, coat)
        middle = (x1 + x2) // 2 - 1
        outline = ((x1, y1), (middle, y1), (middle, y2 - 1), (x1, y2 - 1))
        boxes.append(
            BoundingBox(x1, y1, x2, y2, label, 0.9, track, outline if half else ())
        )
    return Observation(
        datetime(2026, 10, day, 12, 0, second), image, {"cow": 0.9}, tuple(boxes)
    )


def outlined(obs: Observation) -> Observation:
    """Attach each box's full rectangle as its segmentation outline."""
    return replace(
        obs,
        boxes=tuple(
            replace(
                box,
                outline=(
                    (box.x1, box.y1),
                    (box.x2, box.y1),
                    (box.x2, box.y2),
                    (box.x1, box.y2),
                ),
            )
            for box in obs.boxes
        ),
    )


def event(day, cows, frames=3, label="cow"):
    return DetectionEvent(
        SOURCE, tuple(observation(day, second, cows, label) for second in range(frames))
    )


def register_of(
    tmp_path,
    metadata=None,
    tags="",
    recognising=True,
    readers=None,
    recorded=None,
    **settings,
):
    path = tmp_path / ("model.onnx" if metadata is None else "other.onnx")
    write_embedding_model(path, metadata=metadata)
    model = EmbeddingModel(str(path), model_key(str(path))) if recognising else None
    if tags:
        finder, lines, reader = write_reader_models(tmp_path, tags)
        read = {"finder": finder, "lines": lines, "reader": reader} | READER_RULES
        settings["providers"] = {
            "readers": {
                name: read | changes
                for name, changes in (readers or {"ear-tag": {}}).items()
            }
        }
    # Like the public model the Cow preset names, the likeness model takes
    # pictures of any size and gives an embedding per token.
    likeness = str(tmp_path / "likeness.onnx")
    write_embedding_model(likeness, size=None)
    individuals = cow(model=str(path) if recognising else None, **settings)
    individuals["pictures"]["model"] = likeness
    config = IndividualsConfig(**individuals)
    return Register(
        tmp_path / "individuals",
        model,
        EmbeddingModel(
            likeness, model_key(likeness), config.pictures.size, processor=True
        ),
        config,
        {
            name: TextReader(rules, rules.finder, rules.lines, rules.reader)
            for name, rules in config.providers.readers.items()
        },
        recorded=recorded,
    )


def name(register, names, confirmed=()):
    (register.directory / "names.json").write_text(
        json.dumps({"version": 1, "names": names, "confirmed": list(confirmed)}),
        encoding="utf-8",
    )


def whole_register():
    return [(track, coat, PLACES[track - 1]) for track, coat in enumerate(COATS, 1)]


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
    assert len(unsure.candidates) == 3

    name(register, named[1] | named[2])
    sure = identifier.identify(event(3, [(9, "412", PLACES[2])]), "b" * 32)[0]
    assert sure.recognised
    assert sure.name == "412"
    assert sure.sighting == unsure.sighting


def test_tracks_in_one_picture_are_never_recognised_as_the_same_individual(
    tmp_path,
):
    register = register_of(tmp_path)
    named = {}
    for day in (1, 2):
        individuals = TrackIdentifier(register).identify(
            event(day, whole_register()), "e" * 32
        )
        named |= {i.sighting: list(COATS)[i.track_id - 1] for i in individuals}
    name(register, named)
    identifier = TrackIdentifier(register)

    # Seen at different times, two cows with one coat are each taken for 412.
    first = identifier.identify(event(3, [(8, "412", PLACES[0])]), "a" * 32)
    second = identifier.identify(event(4, [(9, "412", PLACES[1])]), "b" * 32)
    assert [first[0].name, second[0].name] == ["412", "412"]

    # Seen together, only one of them can be 412.
    twins = identifier.identify(
        event(5, [(10, "412", PLACES[0]), (11, "412", PLACES[1])]), "c" * 32
    )
    assert [twin.name for twin in twins] == ["412", None]
    assert "412" not in [candidate.name for candidate in twins[1].candidates]
    assert identifier.identity(SOURCE, 11) == twins[1]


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


def test_only_tracked_boxes_of_the_configured_classes_large_enough_count(tmp_path):
    identifier = TrackIdentifier(register_of(tmp_path))
    assert identifier.identify(event(1, [(None, "412", PLACES[0])]), "e" * 32) == ()
    assert (
        identifier.identify(event(1, [(1, "412", PLACES[0])], label="person"), "e" * 32)
        == ()
    )
    assert identifier.identify(event(1, [(1, "412", (20, 40, 60, 80))]), "e" * 32) == ()


def pictures(register, individual):
    folder = register.sightings / individual.sighting
    return [
        cv2.imread(str(folder / f"crop-{index}.jpg"))
        for index in range(1, len(list(folder.glob("crop-*.jpg"))) + 1)
    ]


def test_whole_uncovered_pictures_are_chosen_before_larger_cut_off_ones(tmp_path):
    register = register_of(tmp_path)
    cut_off = observation(1, 0, [(1, "412", (0, 40, 150, 200))])
    covered = observation(
        1, 1, [(1, "412", (100, 40, 220, 160)), (2, "233", (90, 30, 200, 150))]
    )
    whole = observation(1, 2, [(1, "412", (100, 40, 160, 100))])
    [individual, _] = TrackIdentifier(register).identify(
        DetectionEvent(SOURCE, (cut_off, covered, whole)), "e" * 32
    )
    assert [picture.shape for picture in pictures(register, individual)] == [
        (60, 60, 3),
        (160, 150, 3),
        (120, 120, 3),
    ]


def test_pictures_stay_whole_and_the_model_sees_only_inside_the_outline(tmp_path):
    register = register_of(tmp_path)
    image = np.full((240, 320, 3), 128, np.uint8)
    image[40:100, 100:130] = COATS["412"]
    image[40:100, 130:160] = COATS["233"]
    # The box holds both coats; the outline only the first.
    outline = ((100, 40), (129, 40), (129, 99), (100, 99))
    box = BoundingBox(100, 40, 160, 100, "cow", 0.9, 1, outline)
    seen = Observation(datetime(2026, 10, 1), image, {"cow": 0.9}, (box,))

    [individual] = TrackIdentifier(register).identify(
        DetectionEvent(SOURCE, (seen,)), "e" * 32
    )

    # People see the neighbour too, with the outline of the one this is.
    [picture] = pictures(register, individual)
    assert picture.shape == (60, 60, 3)
    # JPEG blurs the edge between the halves; their middles keep their colour.
    assert np.abs(picture[30, 10].astype(int) - COATS["412"]).max() < 12
    assert np.abs(picture[30, 50].astype(int) - COATS["233"]).max() < 12
    folder = register.sightings / individual.sighting
    record = SightingRecord.model_validate_json((folder / "sighting.json").read_text())
    assert sorted(record.outlines[0]) == [(0, 0), (0, 59), (29, 0), (29, 59)]
    # The model saw the neighbour grey, also when it embeds the pictures again.
    masked = image[40:100, 100:160].copy()
    masked[:, 30:] = 127
    expected = register.model.embed([masked])
    [vectors] = folder.glob("vectors-*.npy")
    np.testing.assert_allclose(np.load(vectors), expected, atol=0.02)
    vectors.unlink()
    name(register, {individual.sighting: "412"})
    register.known()
    np.testing.assert_allclose(np.load(vectors), expected, atol=0.02)


def watch(identifier, seconds, cows, start=0):
    """Observe cows once a second, as live detection does."""
    for second in range(start, start + seconds):
        identifier.observe(SOURCE, observation(1, second, cows))


def test_a_track_watched_live_is_saved_in_the_background_and_named_at_once(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 3, [(1, "412", PLACES[0])])
    register.flush()
    assert identifier.identity(SOURCE, 1) is None
    assert not register.sightings.exists()

    watch(identifier, 3, [(1, "412", PLACES[0])], start=3)
    register.flush()
    unnamed = identifier.identity(SOURCE, 1)
    assert unnamed is not None
    assert (unnamed.track_id, unnamed.name, unnamed.candidates) == (1, None, ())
    record = SightingRecord.model_validate_json(
        (register.sightings / unnamed.sighting / "sighting.json").read_text()
    )
    assert (record.seen, record.event_id, record.crops) == (
        "2026-10-01T12:00:00",
        None,
        4,
    )
    assert identifier.identity(SOURCE, 2) is None

    # One day of names would only suggest; a person's own name for it shows at once.
    name(register, {unnamed.sighting: "412"})
    named = identifier.identity(SOURCE, 1)
    assert named is not None
    assert (named.sighting, named.name) == (unnamed.sighting, "412")

    # The event the track was in keeps its sighting.
    [individual] = identifier.identify(event(1, [(1, "412", PLACES[0])]), "e" * 32)
    assert (individual.sighting, individual.name) == (unnamed.sighting, "412")
    assert (
        len([path for path in register.sightings.iterdir() if path.name != ".pending"])
        == 1
    )


def mounting(second, box, source=SOURCE, seconds=3):
    """An event of a detector that follows no individuals and analyses the
    camera at twice the size: one box, no tracks."""
    return DetectionEvent(
        source,
        tuple(
            Observation(
                datetime(2026, 10, 1, 12, 0, second + frame),
                np.full((480, 640, 3), 128, np.uint8),
                {"mounting": 0.9},
                (BoundingBox(*(2 * side for side in box), "mounting", 0.9),),
            )
            for frame in range(seconds)
        ),
    )


def test_an_event_of_a_detector_that_follows_none_names_the_tracks_in_its_boxes(
    tmp_path,
):
    register = register_of(tmp_path)
    follower = TrackIdentifier(register)
    watch(follower, 6, whole_register())
    register.flush()
    identifier = InsideIdentifier({SOURCE: follower})

    # Around the first two cows and a third of the next one.
    individuals = identifier.identify(mounting(2, (20, 40, 200, 100)), "e" * 32)
    assert [individual.track_id for individual in individuals] == [1, 2]
    # Where each was in the event's best picture, whatever size that is.
    assert [individual.place for individual in individuals] == [
        (20 / 320, 40 / 240, 80 / 320, 100 / 240),
        (100 / 320, 40 / 240, 160 / 320, 100 / 240),
    ]
    for individual in individuals:
        watched = follower.identity(SOURCE, individual.track_id)
        assert watched is not None and individual.sighting == watched.sighting
    assert (
        len([path for path in register.sightings.iterdir() if path.name != ".pending"])
        == 4
    )

    # Nobody when the cows were not there then, or on a camera nobody follows.
    assert identifier.identify(mounting(30, (20, 40, 200, 100)), "f" * 32) == ()
    other = "rtsp://other.invalid/stream"
    assert identifier.identify(mounting(2, (20, 40, 200, 100), other), "0" * 32) == ()


def test_a_long_event_names_a_track_that_was_inside_for_a_part_of_it(tmp_path):
    register = register_of(tmp_path)
    follower = TrackIdentifier(register)
    # The tracker follows the first cow under a new number after 4 seconds; the
    # third stands beside the box all the time and the fourth walks through it.
    for second in range(20):
        cows = [
            (5 if second >= 4 else 1, "412", PLACES[0]),
            (2, "233", PLACES[1]),
            (3, "87", PLACES[2]),
            (4, "15", PLACES[0] if second in (10, 11) else PLACES[3]),
        ]
        follower.observe(SOURCE, observation(1, second, cows))
    register.flush()

    individuals = InsideIdentifier({SOURCE: follower}).identify(
        mounting(0, (20, 40, 200, 100), seconds=20), "e" * 32
    )
    assert [individual.track_id for individual in individuals] == [2, 5, 1]


def test_a_track_coming_in_from_the_edge_waits_for_a_whole_picture(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", (0, 40, 60, 100))])
    register.flush()
    assert identifier.identity(SOURCE, 1) is None

    watch(identifier, 1, [(1, "412", PLACES[0])], start=6)
    register.flush()
    saved = identifier.identity(SOURCE, 1)
    assert saved is not None
    assert [picture.shape for picture in pictures(register, saved)][0] == (60, 60, 3)

    # One that never shows whole is saved after a while all the same.
    watch(identifier, 16, [(2, "233", (0, 40, 60, 100))], start=7)
    register.flush()
    assert identifier.identity(SOURCE, 2) is not None


def test_a_track_gone_before_it_settled_is_saved_with_what_was_seen(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 2, [(1, "412", PLACES[0])])
    watch(identifier, 10, [(2, "233", PLACES[1])], start=2)
    register.flush()
    gone = identifier.identity(SOURCE, 1)
    assert gone is not None
    assert len(pictures(register, gone)) == 2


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


def watch_waiting(identifier, seconds, cows, start=0):
    """Observe cows once a second, letting the model finish in between."""
    for second in range(start, start + seconds):
        identifier.observe(SOURCE, observation(1, second, cows))
        identifier.register.submit(lambda: None).result()


def later(register, individual):
    [stored] = (register.sightings / individual.sighting).glob("later-*.npy")
    return np.load(stored)


def test_a_saved_track_goes_on_teaching_what_its_individual_looks_like(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    monkeypatch.setattr(tracking_module, "KEEPING", 10)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    # Saved after 4 seconds; then a picture every 2, written every 10.
    watch_waiting(identifier, 14, [(1, "412", PLACES[0])])
    saved = identifier.identity(SOURCE, 1)
    assert saved is not None
    assert not list((register.sightings / saved.sighting).glob("later-*.npy"))
    watch_waiting(identifier, 2, [(1, "412", PLACES[0])], start=14)
    assert later(register, saved).shape[0] == 5
    assert later(register, saved).dtype == np.float16

    # Once named, the later pictures are compared against like its own, and
    # more of them count without the names changing.
    name(register, {saved.sighting: "412"})
    known = register.known()
    assert len(known.gallery.vectors) == 4 + 5
    watch_waiting(identifier, 19, [(1, "412", PLACES[0])], start=16)
    richer = register.known()
    assert richer is not known
    assert len(richer.gallery.vectors) == 4 + 15
    assert register.known() is richer

    # After a restart they are read from the sighting.
    again = register_of(tmp_path)
    assert len(again.known().gallery.vectors) == 4 + 15


def test_a_track_that_jumps_to_its_neighbour_teaches_nothing_wrong(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "KEEPING", 5)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch_waiting(identifier, 8, [(1, "412", PLACES[0]), (2, "233", PLACES[1])])
    # The tracker's number 1 moves to the cow beside it.
    watch_waiting(identifier, 12, [(1, "233", PLACES[1])], start=8)
    saved = identifier.identity(SOURCE, 1)
    assert saved is not None
    [own] = register.model.embed([np.full((60, 60, 3), COATS["412"], np.uint8)])
    kept = later(register, saved).astype(np.float32)
    assert len(kept) == 1
    assert (kept @ own).min() > 0.9


def test_a_side_unlike_the_first_pictures_is_still_her(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "KEEPING", 5)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch_waiting(identifier, 8, [(1, "412", PLACES[0])])
    # She turns and shows a side with another pattern.
    watch_waiting(identifier, 12, [(1, "87", PLACES[0])], start=8)
    saved = identifier.identity(SOURCE, 1)
    assert saved is not None
    [turned] = register.model.embed([np.full((60, 60, 3), COATS["87"], np.uint8)])
    assert (later(register, saved).astype(np.float32) @ turned).max() > 0.9


def test_later_pictures_stay_spread_over_a_long_track(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LATER", 1.0)
    monkeypatch.setattr(tracking_module, "LATER_MAX", 4)
    monkeypatch.setattr(tracking_module, "KEEPING", 5)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch_waiting(identifier, 40, [(1, "412", PLACES[0])])
    saved = identifier.identity(SOURCE, 1)
    assert saved is not None
    # Every picture a second would be 35; thinned by half each time it is full.
    assert 3 <= len(later(register, saved)) <= 4


def test_later_pictures_wait_while_the_model_is_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(register_module, "WAITING_MAX", 0)
    monkeypatch.setattr(tracking_module, "KEEPING", 5)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch_waiting(identifier, 20, [(1, "412", PLACES[0])])
    saved = identifier.identity(SOURCE, 1)
    assert saved is not None
    assert not list((register.sightings / saved.sighting).glob("later-*.npy"))


WHITE, GREY = (255, 255, 255), (190, 190, 190)
# A cow, with a tag on her ear in the corner of her box.
COW, TAG = (60, 40, 260, 200), (70, 50, 100, 100)


def watch_tagged(identifier, seconds, colour=WHITE, outline=(), start=0):
    """Observe one tagged cow once a second, letting the models finish."""
    for second in range(start, start + seconds):
        seen = observation(1, second, [(1, "412", COW)])
        x1, y1, x2, y2 = TAG
        seen.image[y1:y2, x1:x2] = colour
        [box] = seen.boxes
        tagged = replace(seen, boxes=(replace(box, outline=outline),))
        identifier.observe(SOURCE, tagged)
        identifier.register.flush()


def tags_of(register, individual, reader="ear-tag"):
    """What a reader kept for a sighting, with its pictures by what follows
    `read-<reader>-` in their names."""
    folder = register.sightings / individual.sighting
    reads = ReadsRecord.model_validate_json((folder / "reads.json").read_text())
    start = f"read-{reader}-"
    pictures = sorted(path.name[len(start) :] for path in folder.glob(f"{start}*"))
    return reads.readers[reader], pictures


def test_the_number_on_a_tracks_tag_is_its_name_once_two_pictures_agree(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    # Saved after 4 seconds, and her tag read on the next picture.
    watch_tagged(identifier, 6)
    once = identifier.identity(SOURCE, 1)
    assert once is not None
    assert once.name is None
    record, pictures = tags_of(register, once)
    assert (record.name, record.box, pictures) == (None, None, ["1.jpg"])
    assert [(crop.read, crop.confidence > 0.9) for crop in record.crops] == [
        ("5359", True)
    ]

    # Two seconds on it is read again, and is her name, with the picture it
    # was read from: her box with a margin, in which `box` is the tag.
    watch_tagged(identifier, 2, start=6)
    register.flush()
    twice = identifier.identity(SOURCE, 1)
    assert twice is not None
    assert (twice.name, twice.recognised) == ("5359", True)
    assert twice.sighting == once.sighting
    record, pictures = tags_of(register, twice)
    assert pictures == ["1.jpg", "2.jpg", "found.jpg", "picture.jpg"]
    assert (record.name, record.box) == ("5359", (40, 34, 70, 84))
    folder = register.sightings / twice.sighting
    assert cv2.imread(str(folder / "read-ear-tag-picture.jpg")).shape[:2] == (208, 260)
    read = cv2.imread(str(folder / "read-ear-tag-found.jpg"))
    assert read.shape[:2] == (50 + 2 * 8, 30 + 2 * 4)
    assert read[25, 15].min() > 240

    # The sighting it was read from is kept under it, as read from her tag.
    assert provided(register, "ear-tag") == {once.sighting: "5359"}

    # A person who names her otherwise is believed above the reader.
    name(register, {twice.sighting: "412"})
    named = identifier.identity(SOURCE, 1)
    assert named is not None and named.name == "412"
    register.flush()
    assert provided(register, "ear-tag") == {}


def test_a_number_read_is_her_name_before_it_is_among_those_compared_against(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(2, "233", PLACES[2])])
    register.flush()
    other = identifier.identity(SOURCE, 2)
    assert other is not None
    name(register, {other.sighting: "233"})
    named = identifier.identity(SOURCE, 2)
    assert named is not None and named.name == "233"
    # From here on live pictures compare against 233 alone.
    monkeypatch.setattr(tracking_module, "LOOKING", 3600)

    watch_tagged(identifier, 8, start=10)
    register.flush()

    read = identifier.identity(SOURCE, 1)
    assert read is not None
    assert (read.name, read.recognised) == ("5359", True)


def test_a_number_the_reader_is_not_sure_of_is_kept_but_names_nobody(tmp_path):
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)

    watch_tagged(identifier, 12, GREY)

    unsure = identifier.identity(SOURCE, 1)
    assert unsure is not None
    assert unsure.name is None
    record, pictures = tags_of(register, unsure)
    assert (record.name, pictures) == (None, ["1.jpg"])
    assert [(crop.read, crop.confidence < 0.9) for crop in record.crops] == [
        ("5359", True)
    ]


def test_the_name_is_the_part_of_a_read_that_the_pattern_marks(tmp_path):
    # The small check digit after a number, read with it and not surely: the
    # pattern takes four digits and lets a fifth follow.
    register = register_of(tmp_path, tags="5359 6")
    identifier = TrackIdentifier(register)

    watch_tagged(identifier, 12)

    checked = identifier.identity(SOURCE, 1)
    assert checked is not None
    assert checked.name == "5359"
    record, _ = tags_of(register, checked)
    assert record.name == "5359"
    assert {(crop.read, crop.confidence < 0.9) for crop in record.crops} == {
        ("53596", True)
    }


def test_what_does_not_match_a_readers_pattern_names_nobody(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    # Two readers are shown the same pictures: one takes any read, the other
    # only two letters and two digits.
    readers = {"number": {"pattern": None}, "plate": {"pattern": "[a-z]{2}\\d{2}"}}
    register = register_of(tmp_path, tags="5359", readers=readers)
    identifier = TrackIdentifier(register)

    watch_tagged(identifier, 12)
    register.flush()

    read = identifier.identity(SOURCE, 1)
    assert read is not None and read.name == "5359"
    # Each keeps what it read under its own name, and names under it.
    number, pictures = tags_of(register, read, "number")
    assert number.name == "5359" and "found.jpg" in pictures
    plate, pictures = tags_of(register, read, "plate")
    assert plate.name is None and "found.jpg" not in pictures
    assert {crop.read for crop in plate.crops} == {"5359"}
    assert provided(register, "number") == {read.sighting: "5359"}
    assert provided(register, "plate") == {}


def test_tag_pictures_are_written_now_and_then_and_only_the_tallest_kept(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "KEEPING", 4)
    register = register_of(tmp_path, tags="5359", readers={"ear-tag": {"kept_max": 3}})
    identifier = TrackIdentifier(register)

    watch_tagged(identifier, 14, GREY)

    # Read at 5, 7, 9, 11 and 13 seconds; written at 5, 9 and 13.
    record, pictures = tags_of(register, identifier.identity(SOURCE, 1))
    assert pictures == ["1.jpg", "2.jpg", "3.jpg"]
    assert len(record.crops) == 3


def test_a_tag_beside_the_individuals_outline_is_not_hers(tmp_path):
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    # Her outline is the right half of her box; the tag hangs in the left.
    outline = ((160, 40), (260, 40), (260, 200), (160, 200))

    watch_tagged(identifier, 12, outline=outline)

    other = identifier.identity(SOURCE, 1)
    assert other is not None
    assert other.name is None
    assert not (register.sightings / other.sighting / "reads.json").exists()


def test_tags_are_not_looked_for_without_a_reader(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)

    watch_tagged(identifier, 12)

    plain = identifier.identity(SOURCE, 1)
    assert plain is not None
    assert plain.name is None
    assert not (register.sightings / plain.sighting / "reads.json").exists()


# A milking robot's exit point inside PLACES[0] (also inside its left half).
ROBOT_EXIT = (0.14, 0.29)


class Robot:
    """An identity provider that lets out, one day at a time, who it was told."""

    name = "robot"

    def __init__(self, *names):
        self._names = list(names)
        self._outs: list[tuple[datetime, str, str]] = []
        self._days: set[int] = set()

    def _ensure(self, when: datetime) -> None:
        if when.day not in self._days and self._names:
            self._days.add(when.day)
            self._outs.append(
                (
                    when.replace(hour=12, minute=0, second=4),
                    self._names.pop(0),
                    "visitEnded",
                )
            )

    def named(self, place, after, until):
        return None

    def serving(self, place, at):
        self._ensure(at)
        return False

    def left(self, place, after):
        return [out for out in self._outs if out[0] > after]


DEPARTURE = DepartureConfig(**cow()["providers"]["departure"])


def at_robot(register, *names):
    return TrackIdentifier(
        register,
        {SOURCE: [ProviderPlace("Robot 1", Robot(*names), DEPARTURE, ROBOT_EXIT)]},
    )


def _exit_observation(day, second, cows, half=False):
    obs = observation(day, second, cows, half=half)
    return obs if half else outlined(obs)


def visit(identifier, day, track, coat, beside=()):
    """A cow steps over the robot's exit at second 4, walks to PLACES[1] and is
    in view until second 10, from the ninth with `beside` in the picture; then
    nobody is seen for a while."""
    identifier.observe(SOURCE, observation(day, 0, []))
    identifier.observe(SOURCE, _exit_observation(day, 4, [(track, coat, PLACES[0])]))
    for second in range(5, 11):
        cows = [(track, coat, PLACES[1]), *(beside if second > 8 else ())]
        identifier.observe(SOURCE, _exit_observation(day, second, cows))
    for second in range(11, 23):
        identifier.observe(SOURCE, observation(day, second, []))
    identifier.register.flush()


def provided(register, by="robot"):
    """The sightings kept under a name that `by` gave, with those names."""
    names = json.loads((register.directory / "provided.json").read_text())["names"]
    return {
        sighting: given["name"]
        for sighting, given in names.items()
        if given["by"] == by
    }


def test_how_a_places_naming_goes_is_written_before_anything_else_is_kept(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register)
    identifier.observe(SOURCE, observation(1, 0, []))
    register.flush()

    assert json.loads((register.directory / "places.json").read_text())["places"] == {
        SOURCE: {"Robot 1": {"left": 0, "named": 0}}
    }


class Gate(Robot):
    """A provider whose Robot 1 lets 412 out ten seconds into the first day
    and identifies the next two seconds later."""

    out = datetime(2026, 10, 1, 12, 0, 10)

    def left(self, place, after):
        return [(self.out, "412", "visitEnded")] if after < self.out else []

    def identified(self, place, after):
        following = self.out + timedelta(seconds=2)
        return following if after < following else None


def test_what_a_place_counts_to_find_its_exit_is_kept_for_the_next_run(tmp_path):
    register = register_of(tmp_path)
    assert register.findings() == {}
    finding = FindingConfig(**cow()["providers"]["finding"])
    gate = Gate()
    finder = ExitFinder("Robot 1", gate, finding, DEPARTURE.early_max)
    places = [ProviderPlace("Robot 1", gate, DEPARTURE, None, finder)]
    identifier = TrackIdentifier(register, {SOURCE: places})
    # She is first seen a second after the place let her out. What the place
    # counted is kept once it cannot say any more about her.
    for second in range(40):
        cows = [(1, "412", PLACES[1])] if second > 10 else []
        identifier.observe(SOURCE, observation(1, second, cows))
    register.flush()
    kept = register.findings()[SOURCE]["Robot 1"]
    # The cell she was first seen in and the eight around it.
    assert (kept.windows, sum(kept.hits), kept.exit) == (1, 9, None)

    # Only that place's is written, over the file as it is: a person may
    # have had another place's taken out to have it found again.
    register.keep_finding(SOURCE, "Robot 2", Finding(exit=(0.5, 0.4)))
    path = register.directory / "exits.json"
    file = json.loads(path.read_text())
    del file["exits"][SOURCE]["Robot 1"]
    path.write_text(json.dumps(file))
    register.keep_finding("rtsp://other.invalid/stream", "Robot 1", kept)
    assert {source: list(places) for source, places in register.findings().items()} == {
        SOURCE: ["Robot 2"],
        "rtsp://other.invalid/stream": ["Robot 1"],
    }
    assert register.findings()[SOURCE]["Robot 2"].exit == (0.5, 0.4)

    # A file that is not understood is counted anew.
    path.write_text("{")
    assert register.findings() == {}


def test_a_track_that_leaves_a_providers_place_is_kept_under_the_providers_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "412")
    visit(identifier, 1, 1, "412")

    [(sighting, given)] = provided(register).items()
    assert given == "412"
    record = SightingRecord.model_validate_json(
        (register.sightings / sighting / "sighting.json").read_text()
    )
    # Her pictures since she left, a second after she was last inside: one,
    # as she stands still.
    assert (record.seen, record.track, record.crops) == ("2026-10-01T12:00:06", 1, 1)
    assert not (register.directory / "names.json").exists()
    assert register.known().names == {sighting: "412"}
    # The web application reads that the one the place let out got her name.
    assert json.loads((register.directory / "places.json").read_text())["places"] == {
        SOURCE: {"Robot 1": {"left": 1, "named": 1}}
    }

    # The track she left as shows the name at once, also in its events.
    live = identifier.identity(SOURCE, 1)
    assert live is not None and live.sighting != sighting
    assert (live.name, live.recognised) == ("412", True)

    # Another day she is suggested: one named individual sets no threshold yet.
    watch(identifier, 6, [(7, "412", PLACES[2])])
    register.flush()
    later = identifier.identity(SOURCE, 7)
    assert later is not None
    assert ([c.name for c in later.candidates], later.name) == (["412"], None)
    # Green stands in for another side of her.
    visit(identifier, 2, 2, "233")
    assert register.known().threshold is None
    assert len(register.known().gallery.vectors) == 2


def test_a_person_can_rename_a_providers_sighting_or_take_its_name_off(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "233")
    visit(identifier, 1, 1, "412")
    visit(identifier, 2, 2, "233")
    first, second = provided(register)

    name(register, {first: "87"})
    assert register.known().names == {first: "87", second: "233"}
    assert register.known().provided == {second}

    (register.directory / "names.json").write_text(
        json.dumps({"version": 1, "names": {}, "unnamed": [second]}), encoding="utf-8"
    )
    assert register.known().names == {first: "412"}
    # Without a name it stays during grace and is cleaned up afterwards.
    register.tidy()
    assert (register.sightings / second).is_dir()


def test_every_sighting_kept_under_a_name_is_compared_against(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, *["412"] * 4, "233")
    # Each time 412 shows another look, which another colour stands in for.
    for day, look in enumerate(COATS, 1):
        visit(identifier, day, day, look)
    visit(identifier, 5, 5, "412")

    kept = provided(register)
    assert list(kept.values()) == ["412", "412", "412", "412", "233"]
    # However many looks a name has, none is left out.
    gallery = register.known().gallery
    assert gallery.names == ("233", "412")
    assert len(gallery.vectors) == len(kept)
    assert list(np.diff(gallery.offsets)) == [1, 4]


def leave(identifier, day, track, coats, boxes, half=False):
    """A cow steps over the robot's exit at second 4 and is then a second in
    each of `boxes`, with each of `coats` in turn, or with the one; then
    nobody is seen for a while. With `half` her outline is her box's left
    half."""
    if isinstance(coats, str):
        coats = [coats] * len(boxes)
    identifier.observe(SOURCE, observation(day, 0, []))
    identifier.observe(
        SOURCE, _exit_observation(day, 4, [(track, coats[0], PLACES[0])], half=half)
    )
    for offset, (coat, box) in enumerate(zip(coats, boxes, strict=True), start=5):
        identifier.observe(
            SOURCE, _exit_observation(day, offset, [(track, coat, box)], half=half)
        )
    for second in range(5 + len(boxes), 17 + len(boxes)):
        identifier.observe(SOURCE, observation(day, second, [], half=half))
    identifier.register.flush()


def walking(*steps):
    """PLACES[1], moved to the right by each of `steps` in pixels."""
    x1, y1, x2, y2 = PLACES[1]
    return [(x1 + step, y1, x2 + step, y2) for step in steps]


def records(register):
    return [
        SightingRecord.model_validate_json(
            (register.sightings / sighting / "sighting.json").read_text()
        )
        for sighting in provided(register)
    ]


def test_of_a_followed_track_the_pictures_that_differ_are_kept_while_they_show_it(
    tmp_path,
):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    # She has her name a second after she left, and a picture is taken every
    # second from then on. She stands and turns, and shows her other side,
    # which is still like her. Then the tracker goes on with her neighbour,
    # who is green and nothing like her.
    looks = ["412", "412", "412", "412", TURNED, TURNED, "412", "233", "233"]
    leave(identifier, 1, 1, looks, walking(*[0] * 9))

    # Her side and her other side, each once, and nothing of the neighbour.
    [record] = records(register)
    assert record.crops == 2


def test_what_is_kept_is_compared_as_the_likeness_model_sees_it(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "412")
    # Her box is wider than it is high.
    x1, y1, x2, y2 = PLACES[1]
    steps = [(x1 + step, y1, x2 + step + 20, y2) for step in (0, 24, 48, 72)]
    leave(identifier, 1, 1, "412", steps, half=True)

    # Her sighting has the embeddings of the model that recognises.
    [record] = records(register)
    folder = register.sightings / record.id
    recognising = f"vectors-{register.model.key}.npy"
    assert [path.name for path in folder.glob("*.npy")] == [recognising]

    # Her next visit is compared against it as the likeness model sees it,
    # which is kept apart, by that model and the size of its pictures.
    leave(identifier, 2, 2, "412", steps, half=True)
    likeness = f"likeness-{register.likeness.key}.npy"
    assert register.likeness.key.endswith("-224")
    assert sorted(path.name for path in folder.glob("*.npy")) == [likeness, recognising]

    # That model is shown the picture grey outside her outline, as the other
    # models are, and in a grey square instead of stretched to one.
    picture = cv2.imread(str(folder / "crop-1.jpg"))
    assert picture.shape == (60, 80, 3)
    whole = np.full((80, 80, 3), 127, np.uint8)
    whole[10:70] = picture
    square = whole.copy()
    square[:, 40:] = 127
    seen = register.likeness.embed([square])
    assert np.allclose(np.load(folder / likeness), seen, atol=1e-4)
    for other in (whole, square[10:70]):
        assert not np.allclose(seen, register.likeness.embed([other]), atol=1e-2)


def test_a_picture_is_kept_when_it_is_unlike_those_of_its_name(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, *["412"] * 5, "233")
    steps = walking(0, 24, 48, 72)

    def kept():
        return [record.crops for record in records(register)]

    # She walks on and looks the same all the way: one picture says it all.
    leave(identifier, 1, 1, "412", steps)
    assert kept() == [1]
    # Another day she shows nothing new, so nothing more is kept of her.
    leave(identifier, 2, 2, "412", steps)
    assert kept() == [1]
    # Green stands in for her other side, and blue for her in another light:
    # each is kept once, however long ago the pictures like it were.
    leave(identifier, 3, 3, "233", steps)
    leave(identifier, 4, 4, "87", steps)
    leave(identifier, 5, 5, "233", steps)
    assert kept() == [1, 1, 1]
    # What is kept under another name does not count.
    leave(identifier, 6, 6, "412", steps)
    assert list(provided(register).values()) == ["412", "412", "412", "233"]


def test_a_followed_track_that_stands_still_is_followed_on(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    # She stands for half a minute and then shows her other side.
    leave(identifier, 1, 1, ["412"] * 30 + [TURNED] * 2, walking(*[0] * 32))

    # However many pictures looked alike before it, the new look is kept.
    [record] = records(register)
    assert record.crops == 2


def test_the_pictures_of_a_track_still_followed_are_kept_when_the_detector_stops(
    tmp_path,
):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    # She came out of the robot and is still in view.
    identifier.observe(SOURCE, observation(1, 0, []))
    identifier.observe(SOURCE, _exit_observation(1, 4, [(1, "412", PLACES[0])]))
    for second in range(5, 9):
        identifier.observe(
            SOURCE, _exit_observation(1, second, [(1, "412", PLACES[1])])
        )

    identifier.close()
    register.close()

    [record] = records(register)
    assert record.crops == 1


def lost(identifier, day, track, new, coat, last=PLACES[1], place=PLACES[1]):
    """A red cow steps over the robot's exit at second 4 and is four seconds in
    view as `track`, at last at `last`. Then the tracker follows `new`, with
    `coat`, at `place`, for eight seconds; then nobody is seen for a while."""
    register = identifier.register
    identifier.observe(SOURCE, observation(day, 0, []))
    identifier.observe(SOURCE, _exit_observation(day, 4, [(track, "412", PLACES[0])]))
    for second in range(5, 9):
        cows = [(track, "412", last if second == 8 else PLACES[1])]
        identifier.observe(SOURCE, _exit_observation(day, second, cows))
    for second in range(9, 17):
        identifier.observe(SOURCE, observation(day, second, [(new, coat, place)]))
        register.flush()
    for second in range(17, 29):
        identifier.observe(SOURCE, observation(day, second, []))
    register.flush()
    live = identifier.identity(SOURCE, new)
    assert live is not None
    return live.name, [(record.track, record.crops) for record in records(register)]


def test_a_new_track_where_a_followed_one_was_lost_goes_on_under_its_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "233", "87", "15", "16", "17")
    x1, y1, x2, y2 = PLACES[1]

    # The tracker gives her a new number where she stands. She shows her other
    # side, which is like her: the new track has her name and her visit goes
    # on with it, so that side is kept with the first.
    assert lost(identifier, 1, 1, 11, TURNED) == ("412", [(11, 2)])
    # A new track there that does not look like her is another cow.
    assert lost(identifier, 2, 2, 12, "233") == (None, [(11, 2), (2, 1)])
    # So is one that looks like her further away,
    assert lost(identifier, 3, 3, 13, TURNED, place=PLACES[3])[0] is None
    # and one over the robot's exit, where the next cow comes out, however near.
    beside, inside = (x1 - 30, y1, x2 - 30, y2), (x1 - 60, y1, x2 - 60, y2)
    assert lost(identifier, 4, 4, 14, TURNED, last=beside, place=inside)[0] is None
    # A new track has to look more like her than her own track has to: a
    # look that is only somewhat like her is another cow on a new track,
    assert lost(identifier, 5, 5, 15, FADED)[0] is None
    # and still her on her own, where it is kept as a new look.
    leave(identifier, 6, 6, ["412"] * 3 + [FADED] * 3, walking(*[0] * 6))
    assert records(register)[-1].crops == 2


def test_without_a_model_that_recognises_a_new_track_is_not_taken_for_a_lost_one(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, recognising=False)
    identifier = at_robot(register, "412")

    # The likeness model finds the new track like her, as it finds others:
    # her visit ends where her track was lost.
    assert lost(identifier, 1, 1, 11, TURNED) == (None, [(1, 1)])


def test_a_named_track_is_followed_through_a_touch_while_it_still_looks_like_it(
    tmp_path, caplog
):
    caplog.set_level("INFO")
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "233", "87", "15")
    x1, y1, x2, y2 = PLACES[1]
    # A neighbour behind her, over more than half of her box.
    neighbour = (9, "87", (x1 + 20, y1, x2 + 20, y2))

    def left(day, track, looks, touched=range(9, 11)):
        """A red cow steps over the robot's exit at second 4 and is then in view
        with each of `looks` for a second, with a neighbour against her in
        the `touched` seconds; then nobody is seen."""
        identifier.observe(SOURCE, observation(day, 0, []))
        identifier.observe(
            SOURCE, _exit_observation(day, 4, [(track, "412", PLACES[0])])
        )
        for second, look in enumerate(looks, 5):
            beside = [neighbour] if second in touched else []
            cows = [*beside, (track, look, PLACES[1])]
            identifier.observe(SOURCE, observation(day, second, cows))
        for second in range(14, 26):
            identifier.observe(SOURCE, observation(day, second, []))
        register.flush()

    def kept():
        return [record.crops for record in records(register)]

    # No picture is kept while the neighbour is against her. She turns
    # meanwhile, and what she shows after it, yellow here, is unlike her
    # first pictures and like how she looked against the neighbour: she is
    # followed on and the new look is kept.
    left(1, 1, ["412"] * 4 + [TURNED] * 2 + ["15"] * 3)
    assert kept() == [2]
    # The log says what was kept of her and what kept pictures away.
    assert (
        "Keeping 2 of 5 picture(s) of 412; observations without one: "
        "2 partly under another"
    ) in caplog.text
    # One that looks like nothing she showed before, also against the
    # neighbour, may be the neighbour: her pictures end there.
    left(2, 2, ["412"] * 6 + ["15"] * 3)
    assert kept() == [2, 1]
    assert "3 of its 5 picture(s) are left out" in caplog.text
    # One touched all the way leaves no picture, so no sighting.
    left(3, 3, ["412"] * 9, touched=range(5, 14))
    assert kept() == [2, 1]
    assert (
        "Keeping 0 of 0 picture(s) of 87; observations without one: "
        "7 partly under another"
    ) in caplog.text
    # One touched as she got her name is followed on like any other.
    left(4, 4, ["412"] * 4 + [TURNED] * 5, touched=range(5, 9))
    assert kept() == [2, 1, 1]
    assert "Keeping 1 of 5 picture(s) of 15" in caplog.text


def test_a_neighbour_keeps_a_picture_away_by_its_outline_and_not_by_its_box(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    x1, y1, x2, y2 = PLACES[1]
    # A neighbour stands below her from the moment she leaves the robot. Its
    # box lies over a third of hers; its outline, the left half of its box,
    # over a sixth.
    neighbour = (9, "87", (x1, y1 + 40, x2, y2 + 40))
    identifier.observe(SOURCE, observation(1, 0, [], half=True))
    identifier.observe(SOURCE, observation(1, 4, [(1, "412", PLACES[0])], half=True))
    for second in range(5, 21):
        cows = [neighbour, (1, "412", PLACES[1])] if second < 9 else []
        identifier.observe(SOURCE, observation(1, second, cows, half=True))
    register.flush()

    [record] = records(register)
    assert record.crops == 1


def test_the_model_that_recognises_says_whether_a_track_still_shows_the_same_one(
    tmp_path,
):
    # She shows a look that the likeness model finds unlike her.
    looks = ["412"] * 3 + ["15"] * 3

    def kept(folder, **model):
        folder.mkdir()
        register = register_of(folder, **model)
        leave(at_robot(register, "412"), 1, 1, looks, walking(*[0] * 6))
        return [record.crops for record in records(register)]

    # Without a model that recognises, the likeness model says it is another
    # individual, and her pictures end there.
    assert kept(tmp_path / "likeness", recognising=False) == [1]
    # A model that recognises and finds the two looks alike says it is her:
    # the new look is kept.
    own = {"mean": "0,0,0", "std": "1,1,1"}
    assert kept(tmp_path / "recognising", metadata=own) == [2]


def test_without_a_model_a_track_goes_by_the_name_a_provider_or_a_person_gave_it(
    tmp_path, monkeypatch
):
    clock = [0.0]
    monkeypatch.setattr(register_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, recognising=False)
    identifier = at_robot(register, "412")
    visit(identifier, 1, 1, "412")

    # The provider's sighting is her pictures and its record, and nothing more.
    [(sighting, given)] = provided(register).items()
    assert given == "412"
    assert sorted(path.name for path in (register.sightings / sighting).iterdir()) == [
        "crop-1.jpg",
        "sighting.json",
    ]
    live = identifier.identity(SOURCE, 1)
    assert live is not None and live.sighting != sighting
    assert (live.name, [c.name for c in live.candidates]) == ("412", ["412"])
    assert not list((register.sightings / live.sighting).glob("*.npy"))

    # Another track is nobody until a person names it, and is then named in
    # its events too.
    watch(identifier, 6, [(7, "412", PLACES[2])], start=30)
    register.flush()
    unnamed = identifier.identity(SOURCE, 7)
    assert unnamed is not None
    assert (unnamed.name, unnamed.candidates) == (None, ())
    name(register, {unnamed.sighting: "233"})
    named = identifier.identity(SOURCE, 7)
    assert named is not None and named.name == "233"
    [individual] = identifier.identify(event(1, [(7, "412", PLACES[2])]), "e" * 32)
    assert (individual.sighting, individual.name) == (unnamed.sighting, "233")

    # No groups file is written; once grace expires, only named sightings stay.
    clock[0] = register_module.GRACE
    register.tidy()
    assert not (register.directory / "groups.json").exists()
    kept = {path.name for path in register.sightings.iterdir()} - {".pending"}
    assert kept == {sighting, unnamed.sighting}


def test_without_a_model_the_number_on_a_tag_is_the_tracks_name_all_the_same(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359", recognising=False)
    identifier = TrackIdentifier(register)
    watch_tagged(identifier, 8)
    register.flush()
    read = identifier.identity(SOURCE, 1)
    assert read is not None and read.name == "5359"

    # The sighting it was read from is kept under it, as read from her tag;
    # her pictures from then on look like it.
    watch_tagged(identifier, 4, start=8)
    watch(identifier, 12, [], start=12)
    register.flush()
    assert provided(register, "ear-tag") == {read.sighting: "5359"}


def test_a_track_a_person_names_is_followed_like_one_a_provider_named(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    register.flush()
    live = identifier.identity(SOURCE, 1)
    assert live is not None
    name(register, {live.sighting: "412"})
    named = identifier.identity(SOURCE, 1)
    assert named is not None and named.name == "412"

    # She turns: green stands in for her other side.
    watch(identifier, 4, [(1, "233", PLACES[0])], start=6)
    watch(identifier, 12, [], start=10)
    register.flush()
    [(sighting, given)] = provided(register, "person").items()
    assert (given, sighting == live.sighting) == ("412", False)
    record = SightingRecord.model_validate_json(
        (register.sightings / sighting / "sighting.json").read_text()
    )
    assert (record.track, record.crops) == (1, 1)
    assert provided(register) == {}


def test_a_persons_word_stands_above_a_providers_and_the_last_provider_above_the_first(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="2330", pictures={"visit": {"time_max": 3}})
    robot = ProviderPlace("Robot 1", Robot("412"), DEPARTURE, ROBOT_EXIT)
    identifier = TrackIdentifier(register, {SOURCE: [robot]})

    def shown():
        register.flush()
        live = identifier.identity(SOURCE, 1)
        assert live is not None
        return live

    # She comes out of the robot as 412, and a picture of her is kept so.
    identifier.observe(SOURCE, observation(1, 0, []))
    identifier.observe(SOURCE, _exit_observation(1, 4, [(1, "412", PLACES[0])]))
    for second in range(5, 11):
        identifier.observe(
            SOURCE, _exit_observation(1, second, [(1, "412", PLACES[1])])
        )
    assert shown().name == "412"
    [first] = provided(register)

    # A tag reader then reads 2330 on her: what was kept as 412 loses that name.
    watch_tagged(identifier, 6, start=11)
    assert shown().name == "2330"
    assert provided(register) == {}
    assert (register.sightings / first).exists()
    assert set(provided(register, "ear-tag").values()) == {"2330"}

    # A person says she is 87: that stands, and her pictures go by it.
    name(register, {shown().sighting: "87"})
    assert shown().name == "87"
    # She turns: green stands in for her other side.
    watch(identifier, 5, [(1, "233", PLACES[2])], start=17)
    register.flush()
    assert (provided(register), list(provided(register, "person").values())) == (
        {},
        ["87"],
    )

    # The name taken off again, the last provider's word is all there is.
    name(register, {})
    assert shown().name == "2330"
    register.flush()
    assert provided(register, "person") == {}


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


def _quadrant_event(day, hour, entries, *, monochrome=False):
    """Build an event whose boxes carry distinct bright quadrants so a quadrant
    model separates them in both colour and monochrome infrared."""
    bg = (40, 40, 40) if monochrome else BARN
    frames = []
    for second in range(3):
        image = np.full((240, 320, 3), bg, np.uint8)
        boxes = []
        for track, quad, (x1, y1, x2, y2) in entries:
            image[y1:y2, x1:x2] = (35, 35, 35) if monochrome else (35, 45, 55)
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            qx1, qx2 = (x1, mx) if quad % 2 == 0 else (mx, x2)
            qy1, qy2 = (y1, my) if quad < 2 else (my, y2)
            image[qy1:qy2, qx1:qx2] = (230, 230, 230) if monochrome else (210, 225, 240)
            boxes.append(BoundingBox(x1, y1, x2, y2, "cow", 0.9, track))
        frames.append(
            Observation(
                datetime(2026, 10, day, hour, 0, second),
                image,
                {"cow": 0.9},
                tuple(boxes),
            )
        )
    return DetectionEvent(SOURCE, tuple(frames))


class _QuadrantModel:
    key = "quad-v1"
    providers = ("CPUExecutionProvider",)

    def embed(self, images):
        rows = []
        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            vec = np.asarray(
                [
                    gray[: h // 2, : w // 2].mean(),
                    gray[: h // 2, w // 2 :].mean(),
                    gray[h // 2 :, : w // 2].mean(),
                    gray[h // 2 :, w // 2 :].mean(),
                ],
                np.float32,
            )
            rows.append(vec / max(float(np.linalg.norm(vec)), 1e-6))
        return np.stack(rows)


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


def test_live_track_uses_later_pictures_when_cow_turns(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    day1 = [(1, "412", PLACES[0]), (2, "233", PLACES[1]), (3, "87", PLACES[2])]
    day2 = [
        (1, (0, 90, 255), PLACES[0]),
        (2, (90, 255, 0), PLACES[1]),
        (3, (255, 90, 0), PLACES[2]),
    ]
    for day, cows in ((1, day1), (2, day2)):
        saved = TrackIdentifier(register).identify(event(day, cows), f"{day}" * 32)
        for ind, cow_name in zip(saved, ("412", "233", "87"), strict=True):
            register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))
    assert register.known().threshold is not None
    identifier = TrackIdentifier(register)

    # Track starts near the neutral centre of all three cows: not recognised yet.
    for second in range(6):
        identifier.observe(
            SOURCE, observation(3, second, [(50, (200, 220, 240), PLACES[0])])
        )
    register.flush()
    before = identifier.identity(SOURCE, 50)
    assert before is not None and before.name is None
    before_score = next((c.score for c in before.candidates if c.name == "412"), -1.0)

    # As she walks and turns to show 412's true side, later vectors embed it
    # and lift her similarity so the live track becomes recognised as 412.
    for start in range(6, 46, 8):
        for second in range(start, start + 8):
            identifier.observe(SOURCE, observation(3, second, [(50, "412", PLACES[0])]))
        register.flush()
    after = identifier.identity(SOURCE, 50)
    assert after is not None and after.name == "412" and after.recognised
    assert after.candidates[0].score > before_score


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


def test_repeated_refusal_cancels_unsaved_and_saved_bar_stub_but_keeps_person_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)

    class RefusalRobot:
        name = "agrigate"

        def __init__(self):
            self.outs = [(datetime(2026, 10, 1, 12, 0, 10), "61", "refused")]

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return [o for o in self.outs if o[0] > after]

    exit_dot = (0.16, 0.29)  # inside PLACES[0] = (20, 40, 80, 100) on 320x240
    robot = RefusalRobot()
    register = register_of(tmp_path)
    place = ProviderPlace("Robot 1", robot, DEPARTURE, exit_dot)
    identifier = TrackIdentifier(register, {SOURCE: [place]})

    # Track 1 comes out on first refusal and ends so its stub sighting is saved.
    for s in range(11, 17):
        identifier.observe(SOURCE, outlined(observation(1, s, [(1, "412", PLACES[0])])))
    for s in range(17, 30):
        identifier.observe(SOURCE, observation(1, s, []))
    register.flush()
    [stub_id] = provided(register, "agrigate")
    assert (register.sightings / stub_id).is_dir()

    # Same cow refused again 30 s later -> stub sighting is deleted.
    robot.outs.append((datetime(2026, 10, 1, 12, 0, 40), "61", "refused"))
    identifier.observe(SOURCE, outlined(observation(1, 41, [(2, "412", PLACES[0])])))
    register.flush()
    assert provided(register, "agrigate") == {}
    assert not (register.sightings / stub_id).exists()

    # Track 2 gets named by the second refusal; a person confirms its saved
    # sighting; a third refusal must NOT remove the person-named sighting.
    for s in range(42, 46):
        identifier.observe(SOURCE, outlined(observation(1, s, [(2, "412", PLACES[0])])))
    for s in range(46, 59):
        identifier.observe(SOURCE, observation(1, s, []))
    register.flush()
    [kept_id] = provided(register, "agrigate")
    name(register, {kept_id: "61"})
    robot.outs.append((datetime(2026, 10, 1, 12, 1, 10), "61", "refused"))
    identifier.observe(
        SOURCE,
        Observation(
            datetime(2026, 10, 1, 12, 1, 11),
            observation(1, 0, []).image,
            {},
            (),
        ),
    )
    register.flush()
    assert (register.sightings / kept_id).is_dir()


def test_seen_json_tracks_recognised_cows_last_seen_and_prunes_removed_names(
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
    identifier = TrackIdentifier(register)

    # Observe two recognised cows (87 and 15) and one ambiguous unnamed track.
    for s in range(6):
        identifier.observe(
            SOURCE,
            observation(
                3,
                s,
                [
                    (1, "87", PLACES[0]),
                    (2, "15", PLACES[1]),
                    (3, FADED, PLACES[2]),
                ],
            ),
        )
    register.flush()
    cam = camera_id(SOURCE)
    seen = json.loads((register.directory / "seen.json").read_text())
    assert seen["version"] == 1
    assert seen["threshold"] is not None
    # Natural numeric order: 15 before 87.
    assert [ind["name"] for ind in seen["cameras"][cam]["individuals"]] == ["15", "87"]
    assert seen["cameras"][cam]["unnamed"] == 1
    assert set(seen["last"]) == {"15", "87"}
    assert seen["last"]["15"]["camera"] == cam

    # Once tracks disappear past GONE, live list clears while last-seen remains.
    identifier.observe(SOURCE, observation(3, 20, []))
    register.flush()
    seen = json.loads((register.directory / "seen.json").read_text())
    assert seen["cameras"][cam]["individuals"] == []
    assert seen["cameras"][cam]["unnamed"] == 0
    assert set(seen["last"]) == {"15", "87"}

    # Unnaming cow 87's sightings prunes 87 from seen.json last-seen on refresh.
    to_drop = [sid for sid, cname in register.known().names.items() if cname == "87"]
    register.unname(to_drop)
    identifier.observe(SOURCE, observation(3, 55, []))
    register.flush()
    seen = json.loads((register.directory / "seen.json").read_text())
    assert set(seen["last"]) == {"15"}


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


def test_refusal_cancellation_follows_take_over_handoff(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)

    class RefusalRobot:
        name = "agrigate"

        def __init__(self):
            self.outs = [(datetime(2026, 10, 1, 12, 0, 10), "61", "refused")]

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return [o for o in self.outs if o[0] > after]

    exit_dot = (0.16, 0.29)
    robot = RefusalRobot()
    register = register_of(tmp_path)
    place = ProviderPlace("Robot 1", robot, DEPARTURE, exit_dot)
    identifier = TrackIdentifier(register, {SOURCE: [place]})

    # Track 1 gets named on refusal and steps away from the exit with a visit picture.
    for s in range(11, 15):
        identifier.observe(SOURCE, outlined(observation(1, s, [(1, "412", PLACES[0])])))
    identifier.observe(SOURCE, outlined(observation(1, 15, [(1, "412", PLACES[1])])))
    register.flush()
    # Tracker breaks off the exit: track 2 appears at the same spot with same
    # colour and takes over track 1's followed visit.
    for s in range(16, 20):
        identifier.observe(SOURCE, outlined(observation(1, s, [(2, "412", PLACES[1])])))
    register.flush()
    # Track 2 ends so its bar-stub sighting is saved under "61".
    for s in range(20, 33):
        identifier.observe(SOURCE, observation(1, s, []))
    register.flush()
    [stub_id] = provided(register, "agrigate")

    # Cow 61 is refused again within repeat_max -> cancels track 1, which
    # follows the handover chain to track 2 and removes its stub sighting.
    robot.outs.append((datetime(2026, 10, 1, 12, 0, 40), "61", "refused"))
    identifier.observe(SOURCE, observation(1, 41, []))
    register.flush()
    assert provided(register, "agrigate") == {}
    assert not (register.sightings / stub_id).exists()


def test_track_identifier_filters_delayed_let_outs_only_against_configured_peers(
    tmp_path,
):
    class MultiPlaceProvider:
        name = "agrigate"

        def __init__(self):
            self.outs: dict[str, list[tuple[datetime, str, str]]] = {
                "robot 1": [(datetime(2026, 10, 1, 12, 0, 10), "80", "visitEnded")],
                "melkrobot 1 (master)": [
                    (datetime(2026, 10, 1, 12, 0, 14), "80", "visitEnded")
                ],
                "robot 2": [],
            }

        def named(self, place, after, until):
            hits = [
                who
                for moment, who, _ in self.outs.get(place.lower(), ())
                if after < moment <= until
            ]
            return hits[-1] if hits else None

        def serving(self, place, when):
            return False

        def left(self, place, after):
            return [e for e in self.outs.get(place.lower(), ()) if e[0] > after]

        def identified(self, place, after):
            return None

    provider = MultiPlaceProvider()
    register = register_of(tmp_path)
    exit_dot = (0.16, 0.29)
    cam2 = "rtsp://camera.invalid/stream2"
    configured = ("Robot 1", "Robot 2")
    r1 = ProviderPlace("Robot 1", provider, DEPARTURE, exit_dot, peers=configured)
    r2 = ProviderPlace("Robot 2", provider, DEPARTURE, exit_dot, peers=configured)
    identifier = TrackIdentifier(register, {SOURCE: [r1], cam2: [r2]})

    for s in range(20, 24):
        identifier.observe(SOURCE, outlined(observation(1, s, [(1, "412", PLACES[0])])))
    # Only configured Robot 2 becomes a peer — never the unconfigured Melkrobot twin.
    assert r1.peers == ("Robot 2",)
    assert identifier._tracks[SOURCE][1].given is not None
    assert identifier._tracks[SOURCE][1].given.name == "80"

    # When cow 73 appears at watched Robot 2 before the track arrives, drop it.
    provider.outs["robot 1"].append(
        (datetime(2026, 10, 1, 12, 1, 0), "73", "visitEnded")
    )
    provider.outs["robot 2"].append((datetime(2026, 10, 1, 12, 1, 10), "73", "refused"))
    for s in range(20, 38):
        obs = outlined(observation(1, s, [(2, "233", PLACES[0])]))
        identifier.observe(SOURCE, replace(obs, date=obs.date + timedelta(minutes=1)))
    assert identifier._tracks[SOURCE][2].given is None
    register.close()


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
    for i, name in enumerate(("10", "20")):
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
            Given(name=name, by="person"),
        )
        ids.append(sid)
    known1 = register.known()
    blocked = Event()
    monkeypatch.setattr(register, "_build_gray", lambda _known: blocked.wait(2))
    # First monochrome lookup before any grey gallery exists returns None and
    # must not match against the colour gallery.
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
    register._thresholds.shutdown(wait=True)

    # Once a grey gallery is cached, a new signature serves the previous grey
    # gallery while refreshing in the background.
    register._thresholds = ThreadPoolExecutor(max_workers=1)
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
    for sid, name in ((sid_gray, "45"), (sid_new, "10")):
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T12:00:00",
            crops=1,
        )
        register.save(rec, [img], vec, Given(name=name, by="agrigate"))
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
    for sid, name in ((sid_keep, "10"), (sid_drop, "45")):
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T12:00:00",
            crops=1,
            monochrome=True,
        )
        register.save(rec, [img], vec, Given(name=name, by="agrigate"))
    known = replace(register.known(), colour_quarantined=frozenset({sid_drop}))
    with register._gray_lock:
        gallery, _ = register._build_gray(known)
    assert gallery.names == ("10",)
    # Propagated colour exclusions must not leak into greyscale's own outlier set.
    assert sid_drop not in register._gray_outliers
    register.close()


def test_track_identifier_normalises_outlines_for_exit_departures(tmp_path):
    start = datetime(2026, 10, 1, 12, 0, 0)

    class ExitRobot:
        name = "agrigate"

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            moment = start + timedelta(seconds=10)
            return [(moment, "45", "visitEnded")] if moment > after else []

    place = ProviderPlace("Robot 1", ExitRobot(), DEPARTURE, exit=(0.75, 0.25))
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register, {SOURCE: [place]})
    image = np.zeros((100, 200, 3), np.uint8)
    # Box covers (150, 25) == (0.75, 0.25); outline stays below y=32.
    miss = ((120, 32), (180, 32), (180, 50), (120, 50))
    hit = ((140, 15), (165, 15), (165, 40), (140, 40))
    for second in range(10, 15):
        outline = () if second == 12 else miss
        box = BoundingBox(120, 10, 180, 50, "cow", 0.9, 1, outline)
        identifier.observe(
            SOURCE,
            Observation(start + timedelta(seconds=second), image, {"cow": 0.9}, (box,)),
        )
    assert identifier._tracks[SOURCE][1].given is None
    for second in range(15, 19):
        box = BoundingBox(120, 10, 180, 50, "cow", 0.9, 2, hit)
        identifier.observe(
            SOURCE,
            Observation(start + timedelta(seconds=second), image, {"cow": 0.9}, (box,)),
        )
    given = identifier._tracks[SOURCE][2].given
    assert given is not None and given.name == "45"
    register.close()


def test_seen_soon_refreshes_when_async_threshold_updates_same_signature(tmp_path):
    register = register_of(tmp_path)
    img = np.full((32, 32, 3), 90, np.uint8)
    vec = np.array([[1.0, 0.0, 0.0]], np.float32)
    rec = SightingRecord(
        id="7" * 32,
        camera="a" * 12,
        label="cow",
        track=1,
        seen="2026-10-01T12:00:00",
        crops=1,
    )
    register.save(rec, [img], vec, Given(name="10", by="agrigate"))
    register.known()
    identifier = TrackIdentifier(register)
    now = datetime(2026, 10, 1, 12, 0, 0)
    with identifier._lock:
        identifier._seen_soon(SOURCE, {}, now)
    register.flush()
    seen_path = register.directory / "seen.json"
    assert json.loads(seen_path.read_text())["threshold"] is None

    with register._lock:
        register._known = replace(register._known, threshold=0.312)
    with identifier._lock:
        identifier._seen_soon(SOURCE, {}, now + timedelta(seconds=1))
    register.flush()
    assert json.loads(seen_path.read_text())["threshold"] == 0.312
    assert register.gray_seen() is None
    assert json.loads(seen_path.read_text())["gray"] is None

    register._gray_cache = (register._known.signature, Gallery.of(()), None)
    with identifier._lock:
        identifier._seen_soon(SOURCE, {}, now + timedelta(seconds=2))
    register.flush()
    assert json.loads(seen_path.read_text())["gray"] == {"threshold": None}

    register._gray_cache = (register._known.signature, Gallery.of(()), 0.285)
    with identifier._lock:
        identifier._seen_soon(SOURCE, {}, now + timedelta(seconds=3))
    register.flush()
    assert json.loads(seen_path.read_text())["gray"] == {"threshold": 0.285}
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


def test_visit_beside_gate_skips_frames_closer_to_cooccurring_neighbour(tmp_path):
    register = register_of(tmp_path)
    # Two distinct red/green-ish colours whose cosine stays above same_min (0.3)
    # so `same_min` alone would not cut the switch, while the neighbour is green.
    own_img, bridge_img, other_img = (
        np.full((60, 60, 3), colour, np.uint8)
        for colour in ((0, 20, 250), (0, 150, 180), (0, 250, 20))
    )
    assert register.model is not None
    other_vec = register.model.embed([other_img])

    visit = visits_module.Visit(register.rules, track_id=1)
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    visit.pictures = [
        crops_module.Seen(3600, t0, own_img, ()),
        crops_module.Seen(3600, t0 + timedelta(seconds=1), bridge_img, ()),
        crops_module.Seen(3600, t0 + timedelta(seconds=2), other_img, ()),
    ]
    # Without beside vectors, all three frames pass same_min.
    without_beside = visits_module.select_unlike(register, "412", visit)
    assert len(without_beside) == 3

    # With the neighbour's colour sighting beside, the neighbour-like frame is skipped
    # while own frames (including the closer bridge frame) are kept.
    with_beside = visits_module.select_unlike(
        register, "412", visit, beside={False: [other_vec]}
    )
    assert len(with_beside) == 2
    assert np.array_equal(with_beside[0].picture, own_img)
    assert not any(np.array_equal(seen.picture, other_img) for seen in with_beside)

    # Cross-modality neighbour (monochrome=True) does not filter colour visit frames.
    cross_mode = visits_module.select_unlike(
        register, "412", visit, beside={True: [other_vec]}
    )
    assert len(cross_mode) == len(without_beside)
    register.close()

    # Without a recognition model, the beside gate is skipped safely.
    no_model_dir = tmp_path / "no-model"
    no_model_dir.mkdir()
    no_model_register = register_of(no_model_dir, recognising=False)
    nm_visit = visits_module.Visit(no_model_register.rules, track_id=1)
    nm_visit.pictures = list(visit.pictures)
    assert len(
        visits_module.select_unlike(
            no_model_register, "412", nm_visit, beside={False: [other_vec]}
        )
    ) == len(visits_module.select_unlike(no_model_register, "412", nm_visit))
    no_model_register.close()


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


def test_twilight_visit_keeps_opening_modality_and_vectors_of_skips_quarantined(
    tmp_path,
):
    class TwilightModel:
        key = "twilight-v1"

        def embed(self, images):
            # Cosine between colour [1, 0, 0] and monochrome [0.6, 0.8, 0] is
            # 0.6: clears same_min (0.3) and stays under alike_max (0.8), so
            # only the modality lock drops the infrared frame.
            return np.stack(
                [
                    np.array(
                        [0.6, 0.8, 0.0]
                        if crops_module.is_monochrome(image)
                        else [1.0, 0.0, 0.0],
                        np.float32,
                    )
                    for image in images
                ]
            )

    register = register_of(tmp_path)
    register.model = TwilightModel()  # type: ignore[assignment]
    register.likeness = TwilightModel()  # type: ignore[assignment]
    colour_img = np.full((60, 60, 3), (20, 120, 220), np.uint8)
    mono_img = np.full((60, 60, 3), 120, np.uint8)
    t0 = datetime(2026, 10, 1, 18, 0, 0)
    visit = visits_module.Visit(register.rules, track_id=1)
    visit.pictures = [
        crops_module.Seen(3600, t0, colour_img, ()),
        crops_module.Seen(3600, t0 + timedelta(seconds=1), mono_img, ()),
    ]
    kept = visits_module.select_unlike(register, "412", visit)
    assert len(kept) == 1
    assert np.array_equal(kept[0].picture, colour_img)

    # vectors_of skips quarantined sightings and filters strictly by modality.
    sid_clean = "1" * 32
    sid_bad = "2" * 32
    sid_mono = "3" * 32
    for sid, img, mono_flag in (
        (sid_clean, colour_img, False),
        (sid_bad, np.full((60, 60, 3), (240, 10, 10), np.uint8), False),
        (sid_mono, mono_img, True),
    ):
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T12:00:00",
            crops=1,
            monochrome=mono_flag,
        )
        register.save(
            rec, [img], register.model.embed([img]), Given(name="412", by="agrigate")
        )
    known = register.known()
    with register._lock:
        register._known = replace(known, quarantined=frozenset({sid_bad}))
    colour_vecs = register.vectors_of("412", monochrome=False)
    mono_vecs = register.vectors_of("412", monochrome=True)
    assert len(colour_vecs) == 1
    assert len(mono_vecs) == 1
    np.testing.assert_allclose(colour_vecs[0], register.model.embed([colour_img]))
    np.testing.assert_allclose(mono_vecs[0], register.model.embed([mono_img]))

    # kept_of also skips quarantined sightings and filters by modality so neither
    # a quarantined colour sighting nor a monochrome sighting blocks novelty.
    kept_colour = register.kept_of("412", monochrome=False)
    kept_mono = register.kept_of("412", monochrome=True)
    assert len(kept_colour) == 1
    assert len(kept_mono) == 1
    with register._lock:
        register._known = replace(known, quarantined=frozenset({sid_clean, sid_bad}))
    visit_colour_again = visits_module.Visit(register.rules, track_id=2)
    visit_colour_again.pictures = [crops_module.Seen(3600, t0, colour_img, ())]
    assert len(visits_module.select_unlike(register, "412", visit_colour_again)) == 1
    register.close()


def _done_sighting(sid: str, vectors: np.ndarray, *, whole: bool = True) -> object:
    from concurrent.futures import Future

    future: Future[crops_module.Sighting | None] = Future()
    future.set_result(
        crops_module.Sighting(sid, vectors, monochrome=False, whole=whole)
    )
    return future


def test_visit_beside_gate_carries_across_handover_and_ignores_same_name(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    own_img, bridge_img, other_img = (
        np.full((60, 60, 3), colour, np.uint8)
        for colour in ((0, 20, 250), (0, 150, 180), (0, 250, 20))
    )
    assert register.model is not None
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    seen_frames = [
        crops_module.Seen(3600, t0 + timedelta(seconds=i), img, ())
        for i, img in enumerate((own_img, bridge_img, other_img))
    ]

    # Real `_take_over`: old track 10 has a whole saved sighting matching
    # `bridge_img` and is added to `t_new.beside` so `crops == 2` only holds
    # when `- visit.own_tracks` excludes it. Track 20 (`whole=True`) drops
    # `other_img`, while partial track 21 (`whole=False`) is ignored.
    t_old = tracking_module._Track("cow", t0, track_id=10)
    t_old.box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 10)
    t_old.beside.update({20, 21})
    t_old.sighting = _done_sighting("c" * 32, register.model.embed([bridge_img]))  # type: ignore[assignment]
    t_old.provided = Given(name="412", by="agrigate")
    old_visit = visits_module.Visit(register.rules, track_id=10)
    old_visit.pictures = [seen_frames[0]]
    t_old.leaving = (t0, old_visit)

    t_other = tracking_module._Track("cow", t0, track_id=20)
    t_other.sighting = _done_sighting("d" * 32, register.model.embed([other_img]))  # type: ignore[assignment]
    t_partial = tracking_module._Track("cow", t0, track_id=21)
    t_partial.sighting = _done_sighting(  # type: ignore[assignment]
        "e" * 32, register.model.embed([bridge_img]), whole=False
    )
    t_new = tracking_module._Track("cow", t0 + timedelta(seconds=1), track_id=11)
    t_new.beside.add(10)
    tracks = {10: t_old, 11: t_new, 20: t_other, 21: t_partial}
    identifier._tracks[SOURCE] = tracks
    take_img = np.full((240, 320, 3), BARN, np.uint8)
    take_img[40:100, 40:100] = (0, 20, 250)
    take_box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 11)
    with identifier._lock:
        identifier._take_over(
            SOURCE,
            tracks,
            {11},
            11,
            t_new,
            Observation(t0 + timedelta(seconds=1), take_img, {"cow": 0.9}, (take_box,)),
            take_box,
        )
    register.flush()
    assert t_new.leaving is not None
    assert t_new.leaving[1].own_tracks == {10, 11} and 20 in t_new.leaving[1].beside
    t_new.leaving[1].pictures.extend(seen_frames[1:])
    with identifier._lock:
        identifier._follow(SOURCE, 11, t_new)
    register.flush()
    saved_record = SightingRecord.model_validate_json(
        (register.sightings / t_new.named[0] / "sighting.json").read_bytes()
    )
    assert saved_record.crops == 2

    # Same given name on neighbour track 20 is NOT treated as a distinct neighbour.
    t_other.provided = Given(name="412", by="agrigate")
    same_visit = visits_module.Visit(register.rules, track_id=12)
    same_visit.pictures = list(seen_frames)
    t_same = tracking_module._Track("cow", t0 + timedelta(seconds=5), track_id=12)
    t_same.beside.add(20)
    t_same.provided = Given(name="412", by="agrigate")
    t_same.leaving = (t0 + timedelta(seconds=5), same_visit)
    identifier._tracks[SOURCE][12] = t_same
    with identifier._lock:
        identifier._follow(SOURCE, 12, t_same)
    register.flush()
    assert len(t_same.named) == 1
    register.close()


def _observe_span(identifier, start, seconds, cows, *, mono=False):
    for offset in seconds:
        obs = observation(1, 0, cows)
        if mono:
            gray = cv2.cvtColor(obs.image, cv2.COLOR_BGR2GRAY)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            obs = replace(obs, image=image)
        identifier.observe(SOURCE, replace(obs, date=start + timedelta(seconds=offset)))


def _give(identifier, track_id, given_name, at, *, by="agrigate"):
    with identifier._lock:
        track = identifier._tracks[SOURCE][track_id]
        identifier._name(SOURCE, track, Given(name=given_name, by=by), at)
        track.leaving = None


def _write_names(register, names=None, *, unnamed=(), discarded=()):
    payload = {
        "version": 1,
        "names": names or {},
        "unnamed": list(unnamed),
        "discarded": list(discarded),
    }
    (register.directory / "names.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    register._richer += 1


def _seen_names(register) -> list[str]:
    seen = json.loads((register.directory / "seen.json").read_text(encoding="utf-8"))
    cam_seen = next(iter(seen["cameras"].values()))
    return [entry["name"] for entry in cam_seen["individuals"]]


def _seed_high_threshold(register, *, threshold=0.95):
    assert register.model is not None
    for sid, coat, nm in (("1" * 32, "412", "412"), ("2" * 32, "233", "233")):
        patch = np.full((60, 60, 3), COATS[coat], np.uint8)
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T10:00:00",
            crops=1,
            monochrome=False,
        )
        register.save(
            rec, [patch], register.model.embed([patch]), Given(name=nm, by="person")
        )
    with register._lock:
        register._known = replace(register._refresh(), threshold=threshold)


def test_carry_over_keeps_given_name_live_only_without_provided_visit_or_events(
    tmp_path,
):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    _give(identifier, 1, "412", start)
    register.flush()

    # Track 2 appears 8s later in the same mid-frame spot with a similar coat.
    _observe_span(identifier, start, range(13, 19), [(2, TURNED, (104, 82, 164, 142))])
    register.flush()

    ind2 = identifier.identity(SOURCE, 2)
    assert ind2 is not None and ind2.name == "412" and ind2.recognised
    assert ind2.sighting not in register.known().provided
    assert _seen_names(register) == ["412"]

    # Delivered events must NEVER receive live-only carried names.
    ev_obs = tuple(
        replace(
            observation(1, 0, [(2, TURNED, (104, 82, 164, 142))]),
            date=start + timedelta(seconds=s),
        )
        for s in range(16, 19)
    )
    delivered = identifier.identify(DetectionEvent(SOURCE, ev_obs), "e" * 32)
    assert len(delivered) == 1 and delivered[0].name is None
    register.close()


def test_carry_over_follows_model_match_and_later_vectors(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Track 1 is model-recognised as "412"; Track 2 carries it at ~0.642 cosine.
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    register.flush()
    assert identifier.identity(SOURCE, 1).name == "412"  # type: ignore[union-attr]
    _observe_span(
        identifier, start, range(10, 16), [(2, (0, 160, 255), (103, 82, 163, 142))]
    )
    register.flush()
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]

    # Carry also matches through `old.later` vectors when the cow turned after settling.
    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(5, "87", spot)])
    _give(identifier, 5, "412", cursor)
    _observe_span(identifier, cursor, [8], [(5, "412", spot)])
    register.flush()
    _observe_span(identifier, cursor, range(12, 18), [(6, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 6).name == "412"  # type: ignore[union-attr]
    register.close()


def test_carry_over_enforces_gates(tmp_path):
    class SilentRobot:
        name = "agrigate"

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return []

    register = register_of(tmp_path)
    _seed_high_threshold(register)
    exit_place = ProviderPlace("Robot 1", SilentRobot(), DEPARTURE, exit=(0.80, 0.50))
    identifier = TrackIdentifier(register, {SOURCE: [exit_place]})
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Rejection gates (each new track genuinely settles and is saved):
    # - too far box (200, 150, 260, 210) stays well outside exit (256, 120)
    # - modality mismatch uses near-grey colour (118, 120, 125) vs mono (~0.99 cosine)
    edge_box = (0, 80, 60, 140)
    exit_box = (230, 90, 290, 150)
    cases = [
        (10, 11, 10, "412", (0, 180, 255), spot, spot, 6, False),  # ~0.554 < 0.60
        (20, 21, 10, "412", TURNED, spot, (200, 150, 260, 210), 6, False),  # too far
        (30, 31, 45, "412", TURNED, spot, spot, 6, False),  # gap > 30s
        (40, 41, 10, "412", TURNED, (10, 80, 70, 140), edge_box, 17, False),  # new edge
        (50, 51, 10, "412", TURNED, exit_box, exit_box, 6, False),  # exit birth
        (60, 61, 10, (118, 120, 125), (120, 120, 120), spot, spot, 6, True),  # modality
    ]
    cursor = start
    for old_id, new_id, gap, old_coat, new_coat, old_box, new_box, span, mono in cases:
        _observe_span(identifier, cursor, range(0, 6), [(old_id, old_coat, old_box)])
        _give(identifier, old_id, "412", cursor)
        register.flush()
        _observe_span(
            identifier,
            cursor,
            range(5 + gap, 5 + gap + span),
            [(new_id, new_coat, new_box)],
            mono=mono,
        )
        register.flush()
        ind = identifier.identity(SOURCE, new_id)
        assert ind is not None, f"track {new_id} did not save"
        assert ind.name is None, f"gate failed for {new_id}"
        cursor += timedelta(minutes=2)

    # Finding 3: vanished track whose LAST box touched the frame edge must not carry.
    _observe_span(identifier, cursor, range(0, 5), [(65, "412", (40, 80, 100, 140))])
    _give(identifier, 65, "412", cursor)
    _observe_span(identifier, cursor, [5], [(65, "412", edge_box)])
    register.flush()
    _observe_span(identifier, cursor, range(10, 16), [(66, TURNED, (10, 80, 70, 140))])
    register.flush()
    assert identifier.identity(SOURCE, 66).name is None  # type: ignore[union-attr]

    # Overlapping (`beside`) and active-elsewhere tracks must not carry.
    cursor += timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(70, "412", spot)])
    _give(identifier, 70, "412", cursor)
    register.flush()
    _observe_span(
        identifier, cursor, [6], [(70, "412", spot), (71, TURNED, (104, 82, 164, 142))]
    )
    _observe_span(identifier, cursor, range(7, 13), [(71, TURNED, (104, 82, 164, 142))])
    register.flush()
    assert identifier.identity(SOURCE, 71).name is None  # type: ignore[union-attr]

    # Active-elsewhere gate WITHOUT co-occurrence (`72` is never in `75.beside`,
    # observed between `75`'s frames at t=9 so 72.last >= 75.first).
    cursor += timedelta(minutes=2)
    _observe_span(
        identifier,
        cursor,
        range(0, 6),
        [(74, "412", spot), (72, "412", (200, 150, 260, 210))],
    )
    _give(identifier, 74, "412", cursor)
    _give(identifier, 72, "412", cursor)
    register.flush()
    _observe_span(identifier, cursor, [8], [(75, TURNED, spot)])
    _observe_span(identifier, cursor, [9], [(72, "412", (200, 150, 260, 210))])
    _observe_span(identifier, cursor, range(10, 15), [(75, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 75).name is None  # type: ignore[union-attr]
    register.close()


def test_carry_over_margin_guards_named_and_unnamed_competitors(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    coat_a, coat_b = (0, 0, 255), (0, 140, 255)

    # Similarity beats distance when both candidates clear 0.60 (0.98 vs 0.84, margin 0.145).
    _observe_span(identifier, start, range(0, 6), [(1, coat_a, (102, 80, 162, 140))])
    _give(identifier, 1, "412", start)
    _observe_span(identifier, start, range(6, 12), [(2, coat_b, (106, 80, 166, 140))])
    _give(identifier, 2, "233", start + timedelta(seconds=6))
    register.flush()
    _observe_span(
        identifier, start, range(14, 20), [(3, (0, 110, 255), (100, 80, 160, 140))]
    )
    register.flush()
    assert identifier.identity(SOURCE, 3).name == "233"  # type: ignore[union-attr]

    # Ambiguous coat between two named vanished tracks (0.922 vs 0.936 -> margin 0.014).
    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(10, coat_a, (100, 80, 160, 140))])
    _give(identifier, 10, "412", cursor)
    _observe_span(identifier, cursor, range(6, 12), [(11, coat_b, (104, 80, 164, 140))])
    _give(identifier, 11, "233", cursor + timedelta(seconds=6))
    register.flush()
    _observe_span(
        identifier, cursor, range(14, 20), [(12, (0, 80, 255), (102, 80, 162, 140))]
    )
    register.flush()
    assert identifier.identity(SOURCE, 12).name is None  # type: ignore[union-attr]

    # Unnamed vanished neighbour (non-overlapping so both tracks genuinely save):
    # - (0, 110, 255): unnamed wins (0.984 > 0.838) -> None
    # - (0,  60, 255): named wins (0.960 > 0.891) but margin 0.069 < 0.10 -> None
    # - (0,  40, 255): named wins with clear margin (0.984 vs 0.838, +0.145) -> "412"
    cursor = start + timedelta(minutes=4)
    for idx, (query_coat, expected) in enumerate(
        (((0, 110, 255), None), ((0, 60, 255), None), ((0, 40, 255), "412"))
    ):
        named_id, unnamed_id, new_id = 20 + idx * 3, 21 + idx * 3, 22 + idx * 3
        _observe_span(
            identifier,
            cursor,
            range(0, 6),
            [
                (named_id, coat_a, (60, 80, 120, 140)),
                (unnamed_id, coat_b, (126, 80, 186, 140)),
            ],
        )
        _give(identifier, named_id, "412", cursor)
        register.flush()
        assert identifier.identity(SOURCE, named_id) is not None
        assert identifier.identity(SOURCE, unnamed_id) is not None
        _observe_span(
            identifier, cursor, range(8, 14), [(new_id, query_coat, (93, 80, 153, 140))]
        )
        register.flush()
        assert identifier.identity(SOURCE, new_id).name == expected  # type: ignore[union-attr]
        cursor += timedelta(minutes=2)
    register.close()


def test_carry_over_handles_simultaneous_staggered_and_tiny_rivals(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    coat_a, coat_b = (0, 0, 255), (0, 140, 255)

    # Same-frame rivals: look-alike listed first (0.73) must not steal from real cow (1.0).
    _observe_span(identifier, start, range(0, 6), [(1, coat_a, (131, 80, 191, 140))])
    _give(identifier, 1, "412", start)
    register.flush()
    _observe_span(
        identifier,
        start,
        range(8, 14),
        [(2, coat_b, (100, 80, 160, 140)), (3, coat_a, (162, 80, 222, 140))],
    )
    register.flush()
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 3).name == "412"  # type: ignore[union-attr]

    # Staggered rivals (flushed per frame so track 11 settles while 12 and 13
    # are still unsaved, genuinely exercising wake-up across two retries).
    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(10, coat_a, (130, 90, 190, 150))])
    _give(identifier, 10, "412", cursor)
    register.flush()
    b1, b2, b3 = (135, 122, 185, 172), (108, 68, 158, 118), (162, 68, 212, 118)
    for sec in range(8, 16):
        cows = [(11, coat_a, b1)]
        if sec >= 9:
            cows.append((12, coat_b, b2))
        if sec >= 10:
            cows.append((13, coat_b, b3))
        _observe_span(identifier, cursor, [sec], cows)
        register.flush()
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 12).name is None  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 13).name is None  # type: ignore[union-attr]

    # Tiny (< SIDE_MIN) co-occurring box within CARRY_DISTANCE_MAX (0.035 diag)
    # must not block carry either while fresh or after PARTIAL (sighting=None).
    cursor = start + timedelta(minutes=4)
    _observe_span(identifier, cursor, range(0, 6), [(20, coat_a, (131, 80, 191, 140))])
    _give(identifier, 20, "412", cursor)
    register.flush()
    tiny_box = (140, 100, 160, 120)
    for sec in range(8, 14):
        _observe_span(
            identifier,
            cursor,
            [sec],
            [(21, coat_a, (162, 80, 222, 140)), (22, coat_b, tiny_box)],
        )
        register.flush()
    assert identifier.identity(SOURCE, 21).name == "412"  # type: ignore[union-attr]

    cursor = start + timedelta(minutes=6)
    _observe_span(identifier, cursor, range(0, 6), [(30, coat_a, (131, 80, 191, 140))])
    _give(identifier, 30, "412", cursor)
    register.flush()
    # Tiny box 32 runs past PARTIAL (15s) so its sighting completes with None.
    _observe_span(identifier, cursor, range(7, 24), [(32, coat_b, tiny_box)])
    register.flush()
    for sec in range(24, 30):
        _observe_span(
            identifier,
            cursor,
            [sec],
            [(31, coat_a, (162, 80, 222, 140)), (32, coat_b, tiny_box)],
        )
        register.flush()
    assert identifier.identity(SOURCE, 31).name == "412"  # type: ignore[union-attr]
    register.close()


def test_carry_over_survives_unrelated_names_reload_for_model_and_multihop(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Model-derived carry (1 -> 2) and 2-hop given carry (10 -> 11 -> 12).
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    register.flush()
    _observe_span(identifier, start, range(10, 16), [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]

    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(10, "412", spot)])
    _give(identifier, 10, "412", cursor)
    register.flush()
    _observe_span(identifier, cursor, range(10, 16), [(11, TURNED, spot)])
    register.flush()
    _observe_span(identifier, cursor, range(20, 26), [(12, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 12).name == "412"  # type: ignore[union-attr]

    # Trigger an unrelated Known reload (e.g. another sighting saved/named):
    # `_decided` runs `_name(track, None)` on tracks without a person name, and
    # must NOT wipe model-derived or multi-hop carries.
    patch = np.full((60, 60, 3), COATS["87"], np.uint8)
    assert register.model is not None
    register.save(
        SightingRecord(
            id="9" * 32,
            camera="a" * 12,
            label="cow",
            track=99,
            seen="2026-10-01T10:10:00",
            crops=1,
            monochrome=False,
        ),
        [patch],
        register.model.embed([patch]),
        Given(name="87", by="agrigate"),
    )
    with register._lock:
        register._known = replace(register._refresh(), threshold=0.95)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 12).name == "412"  # type: ignore[union-attr]
    register.close()


def test_carry_over_ignores_stale_cancelled_cache_and_superseded_or_beside_carried(
    tmp_path,
):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Stale cache after _cancel_provided right before track 2 saves.
    _observe_span(identifier, start, range(0, 6), [(1, TURNED, spot)])
    _give(identifier, 1, "412", start)
    register.flush()
    assert identifier.identity(SOURCE, 1).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(8, 12), [(2, TURNED, spot)])
    with identifier._lock:
        identifier._cancel_provided(SOURCE, identifier._tracks[SOURCE], 1, "agrigate")
    _observe_span(identifier, start, [13], [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]

    # Suppressed carry: track 21's carry is suppressed by beside track 22 -> must not propagate.
    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(20, "412", spot)])
    _give(identifier, 20, "412", cursor)
    register.flush()
    _observe_span(identifier, cursor, range(8, 14), [(21, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 21).name == "412"  # type: ignore[union-attr]
    _observe_span(
        identifier,
        cursor,
        range(14, 16),
        [(21, TURNED, spot), (22, "412", (200, 150, 260, 210))],
    )
    _give(identifier, 22, "412", cursor + timedelta(seconds=14))
    register.flush()
    assert identifier.identity(SOURCE, 21).name is None  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(18, 24), [(23, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 23).name is None  # type: ignore[union-attr]

    # Superseded carry: track 11 carries "412" first, then a new sighting for
    # "233" lets the model recognise track 11 as "233" (above 0.45); track 12
    # (0.356 model score, below 0.45) must carry "233", NOT the superseded "412".
    cursor = start + timedelta(minutes=4)
    _observe_span(identifier, cursor, range(0, 6), [(10, "412", spot)])
    _give(identifier, 10, "412", cursor)
    register.flush()
    _observe_span(identifier, cursor, range(8, 14), [(11, (0, 140, 255), spot)])
    register.flush()
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    patch_140 = np.full((60, 60, 3), (0, 140, 255), np.uint8)
    assert register.model is not None
    register.save(
        SightingRecord(
            id="3" * 32,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T10:05:00",
            crops=1,
            monochrome=False,
        ),
        [patch_140],
        register.model.embed([patch_140]),
        Given(name="233", by="person"),
    )
    with register._lock:
        register._known = replace(register._refresh(), threshold=0.45)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 11).name == "233"  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(16, 22), [(12, (0, 100, 255), spot)])
    register.flush()
    assert identifier.identity(SOURCE, 12).name == "233"  # type: ignore[union-attr]
    # Verify track 12's "233" came from carry (not model) by checking event delivery.
    ev = DetectionEvent(
        SOURCE,
        tuple(
            replace(
                observation(1, 0, [(12, (0, 100, 255), spot)]),
                date=cursor + timedelta(seconds=s),
            )
            for s in range(19, 22)
        ),
    )
    assert identifier.identify(ev, "d" * 32)[0].name is None
    register.close()


def test_carry_over_handles_confirm_cancel_and_hop_cap(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Confirming a model-derived origin in names.json preserves downstream carry
    # even if `identity()` first sees a stale `Known`, upgrades `from_given` so
    # it survives threshold=None, and tracks `origin_sighting` after forgetting.
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    register.flush()
    ind1 = identifier.identity(SOURCE, 1)
    assert ind1 is not None and ind1.name == "412"
    _observe_span(identifier, start, range(10, 16), [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    _write_names(register, {ind1.sighting: "412"})
    register.known()  # refreshes register.latest ahead of identifier._known
    identifier.identity(SOURCE, 2)  # must NOT eagerly clear on stale Known!
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    with register._lock:
        register._known = replace(register._known, threshold=None)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(20, 621, 8), [(2, TURNED, spot)])
    register.flush()
    _write_names(register, {}, unnamed=[ind1.sighting])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]

    # Hop cap (hops 1..4 pass, hop 5 blocked) + rename/cancel clears downstream chain.
    cursor = start + timedelta(minutes=15)
    _observe_span(identifier, cursor, range(0, 6), [(10, "412", spot)])
    _give(identifier, 10, "412", cursor)
    register.flush()
    t = 10
    for tid in range(11, 16):
        _observe_span(identifier, cursor, range(t, t + 6), [(tid, TURNED, spot)])
        register.flush()
        t += 10
    for tid in range(11, 15):
        assert identifier.identity(SOURCE, tid).name == "412"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 15).name is None  # type: ignore[union-attr]
    _give(identifier, 12, "233", cursor + timedelta(seconds=60), by="agrigate")
    assert identifier.identity(SOURCE, 13).name is None  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 14).name is None  # type: ignore[union-attr]
    with identifier._lock:
        identifier._cancel_provided(SOURCE, identifier._tracks[SOURCE], 10, "agrigate")
    assert identifier.identity(SOURCE, 11).name is None  # type: ignore[union-attr]
    register.close()


def test_carry_over_drops_on_chain_step_model_mismatch(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Intermediate track 21 matches "233" while track 22 stays unnamed by the
    # model -> track 22 must drop its carried "412".
    _observe_span(identifier, start, range(0, 6), [(20, "412", spot)])
    _give(identifier, 20, "412", start)
    register.flush()
    _observe_span(identifier, start, range(8, 14), [(21, (0, 140, 255), spot)])
    register.flush()
    _observe_span(identifier, start, range(16, 22), [(22, (0, 100, 255), spot)])
    register.flush()
    assert identifier.identity(SOURCE, 22).name == "412"  # type: ignore[union-attr]
    patch_140 = np.full((60, 60, 3), (0, 140, 255), np.uint8)
    assert register.model is not None
    register.save(
        SightingRecord(
            id="4" * 32,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T10:05:00",
            crops=1,
            monochrome=False,
        ),
        [patch_140],
        register.model.embed([patch_140]),
        Given(name="233", by="person"),
    )
    with register._lock:
        register._known = replace(register._refresh(), threshold=0.45)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 21).name == "233"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 22).name is None  # type: ignore[union-attr]
    register.close()


def test_carry_over_retraction_never_revives_after_forgetting(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Finding 1: model-derived carry retracted when threshold drops to None must
    # stay cleared even after the origin is forgotten (>600s).
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    register.flush()
    assert identifier.identity(SOURCE, 1).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(10, 16), [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    with register._lock:
        register._known = replace(register._known, threshold=None)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]
    # Advance past FORGOTTEN (600s) keeping track 2 alive so track 1 is forgotten.
    _observe_span(identifier, start, range(20, 621, 8), [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]

    # A valid model-derived carry survives forgetting while the name stays known,
    # and drops once that name is removed from names.json.
    cursor = start + timedelta(minutes=15)
    with register._lock:
        register._known = replace(register._refresh(), threshold=0.95)
    identifier._looked = -tracking_module.LOOKING
    _observe_span(identifier, cursor, range(0, 6), [(5, "412", spot)])
    register.flush()
    assert identifier.identity(SOURCE, 5).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(10, 16), [(6, TURNED, spot)])
    register.flush()
    _observe_span(identifier, cursor, range(20, 621, 8), [(6, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 6).name == "412"  # type: ignore[union-attr]
    _write_names(register, {}, unnamed=["1" * 32])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 6).name is None  # type: ignore[union-attr]
    register.close()


def test_carry_over_tracks_origin_sighting_across_provider_and_person_overlap(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Provider names origin -> person confirms same name -> provider cancelled ->
    # origin forgotten -> person unnames -> carry MUST drop.
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    _give(identifier, 1, "412", start)
    register.flush()
    sid1 = identifier.identity(SOURCE, 1).sighting  # type: ignore[union-attr]
    _observe_span(identifier, start, range(10, 16), [(2, TURNED, spot)])
    register.flush()
    _write_names(register, {sid1: "412"})
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    with identifier._lock:
        identifier._cancel_provided(SOURCE, identifier._tracks[SOURCE], 1, "agrigate")
    _observe_span(identifier, start, range(20, 621, 8), [(2, TURNED, spot)])
    register.flush()
    _write_names(register, {}, unnamed=[sid1])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]

    # Person names origin -> provider adds same name -> person unnames -> carry STAYS.
    cursor = start + timedelta(minutes=15)
    _observe_span(identifier, cursor, range(0, 6), [(10, "412", spot)])
    register.flush()
    sid10 = identifier.identity(SOURCE, 10).sighting  # type: ignore[union-attr]
    _write_names(register, {sid10: "412"})
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 10).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(10, 16), [(11, TURNED, spot)])
    register.flush()
    _give(identifier, 10, "412", cursor + timedelta(seconds=16))
    _write_names(register, {}, unnamed=[sid10])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    register.close()


def test_carry_over_forgetting_tracks_person_unname_and_place_delete(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Finding 4a: person-named origin forgotten, then origin sighting moved to
    # `unnamed` while another sighting of "412" remains -> carry MUST drop.
    _observe_span(identifier, start, range(0, 6), [(10, "412", spot)])
    register.flush()
    sid10 = identifier.identity(SOURCE, 10).sighting  # type: ignore[union-attr]
    _write_names(register, {sid10: "412"})
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 10).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(10, 16), [(11, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(20, 621, 8), [(11, TURNED, spot)])
    register.flush()
    _write_names(register, {}, unnamed=[sid10])
    identifier._looked = -tracking_module.LOOKING
    assert "412" in register.known().names.values()
    assert identifier.identity(SOURCE, 11).name is None  # type: ignore[union-attr]

    # Finding 4b & seen.json: place-named origin keeps carry if its unrelated
    # unnamed initial sighting is discarded, and drops from both identity() and
    # seen.json once forgotten and "412" is deleted from names.json.
    cursor = start + timedelta(minutes=15)
    _observe_span(identifier, cursor, range(0, 6), [(20, "412", spot)])
    _give(identifier, 20, "412", cursor)
    register.flush()
    sid20 = identifier.identity(SOURCE, 20).sighting  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(10, 16), [(21, TURNED, spot)])
    register.flush()
    _write_names(register, {}, discarded=[sid20])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 21).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(20, 621, 8), [(21, TURNED, spot)])
    register.flush()
    _write_names(register, {}, unnamed=["1" * 32], discarded=[sid20])
    _observe_span(identifier, cursor, [621], [(21, TURNED, spot)])
    register.flush()
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 21).name is None  # type: ignore[union-attr]
    assert "412" not in _seen_names(register)
    register.close()


def test_look_later_filters_only_whole_same_modality_distinct_neighbours(tmp_path):
    register = register_of(tmp_path)
    assert register.model is not None
    identifier = TrackIdentifier(register)
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    own_img = np.full((60, 60, 3), (0, 20, 250), np.uint8)
    other_img = np.full((60, 60, 3), (0, 250, 20), np.uint8)
    own_vec = register.model.embed([own_img])
    other_vec = register.model.embed([other_img])

    def run_look_later(
        *, neighbour_whole: bool, neighbour_mono: bool, neighbour_name: str | None
    ) -> int:
        t_own = tracking_module._Track("cow", t0, track_id=1)
        t_own.sighting = _done_sighting("1" * 32, own_vec, whole=True)  # type: ignore[assignment]
        t_own.provided = Given(name="412", by="agrigate")
        t_own.beside.add(2)
        t_other = tracking_module._Track("cow", t0, track_id=2)
        from concurrent.futures import Future

        fut: Future[crops_module.Sighting | None] = Future()
        fut.set_result(
            crops_module.Sighting(
                "2" * 32, other_vec, monochrome=neighbour_mono, whole=neighbour_whole
            )
        )
        t_other.sighting = fut
        if neighbour_name is not None:
            t_other.provided = Given(name=neighbour_name, by="agrigate")
        tracks = {1: t_own, 2: t_other}
        frame = np.full((240, 320, 3), BARN, np.uint8)
        frame[40:100, 40:100] = (0, 250, 20)
        box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 1)
        obs = Observation(t0 + timedelta(seconds=10), frame, {"cow": 0.9}, (box,))
        identifier._look_later(SOURCE, tracks, t_own, obs, box)
        register.flush()
        return len(t_own.later.vectors)

    # Distinct whole colour neighbour rejects the neighbour-like later vector.
    assert (
        run_look_later(neighbour_whole=True, neighbour_mono=False, neighbour_name="233")
        == 0
    )
    # Partial, cross-modality, or same-name neighbour does not filter it out.
    assert (
        run_look_later(
            neighbour_whole=False, neighbour_mono=False, neighbour_name="233"
        )
        == 1
    )
    assert (
        run_look_later(neighbour_whole=True, neighbour_mono=True, neighbour_name="233")
        == 1
    )
    assert (
        run_look_later(neighbour_whole=True, neighbour_mono=False, neighbour_name="412")
        == 1
    )
    register.close()


def test_look_later_skips_edge_and_outline_covered_boxes_without_starving_oblique(
    tmp_path,
):
    register = register_of(tmp_path)
    assert register.model is not None
    identifier = TrackIdentifier(register)
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    own_img = np.full((60, 60, 3), (0, 20, 250), np.uint8)
    own_vec = register.model.embed([own_img])
    track = tracking_module._Track("cow", t0, track_id=1)
    track.sighting = _done_sighting("1" * 32, own_vec, whole=True)  # type: ignore[assignment]
    tracks = {1: track}
    frame = np.full((240, 320, 3), BARN, np.uint8)
    frame[40:100, 40:100] = (0, 20, 250)
    frame[0:60, 0:60] = (0, 20, 250)

    # Edge-touching box is skipped and advances `track.asked` so checks stay throttled.
    edge_box = BoundingBox(0, 0, 60, 60, "cow", 0.9, 1)
    t1 = t0 + timedelta(seconds=5)
    obs_edge = Observation(t1, frame, {"cow": 0.9}, (edge_box,))
    identifier._look_later(SOURCE, tracks, track, obs_edge, edge_box)
    register.flush()
    assert len(track.later.vectors) == 0
    assert track.asked == t1

    # Box >25% covered by another box's outline (or box without outline) is skipped.
    clear_box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 1)
    cover_box = BoundingBox(50, 40, 110, 100, "cow", 0.9, 2)
    t2 = t0 + timedelta(seconds=8)
    obs_cov = Observation(t2, frame, {"cow": 0.9}, (clear_box, cover_box))
    identifier._look_later(SOURCE, tracks, track, obs_cov, clear_box)
    register.flush()
    assert len(track.later.vectors) == 0
    assert track.asked == t2

    # Overlapping bounding box whose segmentation outline lies mostly outside `clear_box`
    # (<25% outline overlap) IS captured so oblique neighbours do not starve tracks.
    oblique_outline = ((95, 40), (140, 40), (140, 100), (95, 100))
    oblique_box = BoundingBox(50, 40, 140, 100, "cow", 0.9, 2, outline=oblique_outline)
    t3 = t0 + timedelta(seconds=11)
    obs_oblique = Observation(t3, frame, {"cow": 0.9}, (clear_box, oblique_box))
    identifier._look_later(SOURCE, tracks, track, obs_oblique, clear_box)
    register.flush()
    assert len(track.later.vectors) == 1
    assert track.asked == t3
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


def test_live_colour_hysteresis_holds_live_only_and_resets_on_gallery_change(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LATER", 1.0)
    register = register_of(tmp_path)
    _seed_high_threshold(register, threshold=1.31)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)
    # Track 30 matches "412" cleanly above threshold 1.31.
    _observe_span(identifier, start, range(0, 6), [(30, "412", spot)])
    register.flush()
    first = identifier.identity(SOURCE, 30)
    assert first is not None and first.name == "412"
    assert first.candidates[0].score >= 1.31

    # A slightly shifted clear later frame dips the cumulative margin into
    # [threshold - HOLD_MARGIN, threshold): live preview holds "412", while a
    # delivered event (`identify`) stays strictly unheld and requires full threshold.
    _observe_span(identifier, start, [8], [(30, (0, 75, 255), spot)])
    register.flush()
    held = identifier.identity(SOURCE, 30)
    assert held is not None and held.name == "412"
    assert 1.27 <= held.candidates[0].score < 1.31

    ev = DetectionEvent(SOURCE, (observation(1, 9, [(30, (0, 75, 255), spot)]),))
    [delivered] = identifier.identify(ev, "e" * 32)
    assert delivered.track_id == 30
    assert delivered.name is None and not delivered.recognised

    # When the gallery refreshes (new Known object), hysteresis resets so the
    # sub-threshold score is evaluated freshly against the new gallery.
    with register._lock:
        register._known = replace(register._known, threshold=1.31)
    identifier._looked = -tracking_module.LOOKING
    after_refresh = identifier.identity(SOURCE, 30)
    assert after_refresh is not None and after_refresh.name is None

    # A colour track whose score drops past HOLD_MARGIN on the same gallery releases too.
    _observe_span(identifier, start, range(20, 26), [(31, "412", spot)])
    register.flush()
    assert identifier.identity(SOURCE, 31).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, [28, 30, 32], [(31, (0, 220, 255), spot)])
    register.flush()
    dropped = identifier.identity(SOURCE, 31)
    assert dropped is not None and dropped.name is None
    assert dropped.candidates[0].score < 1.27
    register.close()


def test_monochrome_ir_tracks_do_not_use_live_hysteresis(tmp_path):
    ir_reg = register_of(tmp_path)
    ir_reg.model = _QuadrantModel()  # type: ignore[assignment]
    ir_ident = TrackIdentifier(ir_reg)
    ir_entries = [
        (1, 0, PLACES[0]),
        (2, 1, PLACES[1]),
        (3, 2, PLACES[2]),
        (4, 3, PLACES[3]),
    ]
    ir_names: dict[str, str] = {}
    for day in (1, 2):
        saved = ir_ident.identify(
            _quadrant_event(day, 22, ir_entries, monochrome=True),
            f"9{day:02d}" + "0" * 29,
        )
        for ind, cow_name in zip(saved, COATS, strict=True):
            ir_names[ind.sighting] = cow_name
    name(ir_reg, ir_names)
    known_ir = ir_reg.known()
    gray_ir = ir_reg.gray(known_ir)
    assert gray_ir is not None
    g_gal, _ = gray_ir

    t_ir = datetime(2026, 10, 3, 22, 0, 0)
    base_obs = _quadrant_event(
        3, 22, [(40, 0, PLACES[0])], monochrome=True
    ).observations[0]
    for sec in range(0, 6):
        ir_ident.observe(SOURCE, replace(base_obs, date=t_ir + timedelta(seconds=sec)))
    ir_reg.flush()
    with ir_ident._lock:
        tr40 = ir_ident._tracks[SOURCE][40]
        assert tr40.saved is not None
        init_score = float(g_gal.scores(tr40.saved.vectors).max())
    ir_thr = init_score - 0.01
    fresh_gal = replace(g_gal)
    with ir_reg._gray_lock:
        ir_reg._gray_cache = (known_ir.signature, fresh_gal, ir_thr)
    ir_ident._looked = -tracking_module.LOOKING
    first_ir = ir_ident.identity(SOURCE, 40)
    assert first_ir is not None and first_ir.name == "412"

    # Pull cumulative mean ~0.02 below `ir_thr` (inside HOLD_MARGIN=0.04) on the
    # same gallery -> monochrome IR must drop immediately without holding.
    with ir_ident._lock:
        tr40 = ir_ident._tracks[SOURCE][40]
        assert tr40.saved is not None
        pulled = tr40.saved.vectors[0] * 0.96 + np.asarray(
            [0.0, 0.25, 0.0, 0.0], np.float32
        )
        pulled /= np.linalg.norm(pulled)
        tr40.later.vectors = [pulled]
        tr40.later.revision += 1
        ir_ident._together[SOURCE] = ir_ident._together.get(SOURCE, 0) + 1
    after_ir_dip = ir_ident.identity(SOURCE, 40)
    assert after_ir_dip is not None
    assert ir_thr - 0.04 <= after_ir_dip.candidates[0].score < ir_thr
    assert after_ir_dip.name is None
    ir_reg.close()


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


def test_out_of_gallery_given_name_never_reserves_a_gallery_identity(tmp_path):
    reg = register_of(tmp_path)
    gallery = Gallery.of(
        [
            NamedSighting(
                "1" * 32, "A", "2026-10-01", np.asarray([[1.0, 0.0, 0.0]], np.float32)
            ),
            NamedSighting(
                "2" * 32, "B", "2026-10-01", np.asarray([[0.0, 1.0, 0.0]], np.float32)
            ),
        ]
    )
    known = replace(register_module.NOTHING_KNOWN, gallery=gallery, threshold=0.35)
    t0 = datetime(2026, 10, 1, 12, 0, 0)

    # Track 1 has external name "C" (not in gallery) and visually looks like "A".
    # Track 2 beside it is unnamed and actually looks like "A" (with "B" close).
    t_ext = tracking_module._Track("cow", t0, track_id=1)
    t_ext.provided = Given(name="C", by="agrigate")
    t_ext.beside.add(2)
    s_ext = crops_module.Sighting(
        "a" * 32, np.asarray([[1.0, 0.0, 0.0]], np.float32), False
    )

    t_other = tracking_module._Track("cow", t0, track_id=2)
    t_other.beside.add(1)
    s_other = crops_module.Sighting(
        "b" * 32, np.asarray([[0.9, 0.4, 0.0]], np.float32), False
    )

    sim_map = {
        1: np.asarray([0.95, 0.10], np.float32),
        2: np.asarray([0.90, 0.45], np.float32),
    }
    decided = tracking_module._decide(
        {1: (t_ext, s_ext), 2: (t_other, s_other)},
        known,
        lambda track, _s: sim_map[track.id],  # type: ignore[index]
        0.35,
    )
    assert list(decided) == [1, 2]
    assert decided[1].name == "C" and decided[1].candidates[0].score == 1.0
    assert [c.name for c in decided[1].candidates] == ["C", "A", "B"]
    # Track 2 must win "A" rather than having "A" stolen by out-of-gallery "C".
    assert decided[2].name == "A"
    reg.close()


def test_tiny_track_recovers_after_partial_and_forced_event_identify(tmp_path):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    start = datetime(2026, 10, 1, 12, 0, 0)
    tiny = (100, 100, 135, 135)
    large = (60, 40, 200, 180)

    # Stay < SIDE_MIN (48px) past PARTIAL (15s), and also trigger forced _identify.
    _observe_span(ident, start, range(0, 17), [(1, "412", tiny)])
    ev = event(1, [(1, "412", tiny)])
    assert ident.identify(ev, "a" * 32) == ()
    assert ident._tracks[SOURCE][1].sighting is None

    # Once the cow walks closer (140px), it must save and become recognisable.
    _observe_span(ident, start, range(17, 22), [(1, "412", large)])
    reg.flush()
    ind = ident.identity(SOURCE, 1)
    assert ind is not None and ind.sighting
    reg.close()


def test_stale_track_id_reuse_drops_old_identity_and_scopes_refusal_cancel(tmp_path):
    reg = register_of(tmp_path)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (80, 60, 160, 140)
    exit_box = (80, 60, 160, 140)

    class RefusalRobot:
        name = "agrigate"

        def __init__(self):
            self.outs = [(start + timedelta(seconds=1), "412", "refused")]

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return [out for out in self.outs if out[0] > after]

        def identified(self, place, after):
            return None

    robot = RefusalRobot()
    place = ProviderPlace(
        "Robot 1",
        robot,
        DepartureConfig(**cow()["providers"]["departure"]),
        exit=(120 / 320, 100 / 240),
    )
    ident = TrackIdentifier(reg, places={SOURCE: [place]})

    # Track 7 exits Robot 1 under a refusal, gets named "412", saves a visit.
    for sec in range(0, 8):
        obs = outlined(observation(1, sec, [(7, "412", exit_box)]))
        ident.observe(SOURCE, obs)
    reg.flush()
    old_track = ident._tracks[SOURCE][7]
    assert old_track.given is not None and old_track.given.name == "412"

    # After an outage longer than GONE/end_away (15s), tracker reuses ID 7 for a new cow.
    for sec in range(23, 29):
        ident.observe(SOURCE, observation(1, sec, [(7, "233", spot)]))
    reg.flush()
    new_track = ident._tracks[SOURCE][7]
    assert new_track is not old_track
    assert new_track.given is None
    assert ident.identity(SOURCE, 7).name is None  # type: ignore[union-attr]
    # Old track's visit was finalized and saved on retirement.
    assert old_track.named

    # Now a repeated refusal arrives within repeat_max: it must discard the old
    # track's bar-stub sighting without touching the new track occupying ID 7.
    new_track.provided = Given(name="233", by="agrigate")
    robot.outs.append((start + timedelta(seconds=28), "412", "refused"))
    ident.observe(SOURCE, observation(1, 29, [(7, "233", spot)]))
    reg.flush()
    assert new_track.provided is not None and new_track.provided.name == "233"
    assert not old_track.named
    assert "412" not in reg.known().names.values()
    reg.close()


def test_confirmed_sighting_follow_up_visit_does_not_leak_into_calibration(tmp_path):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (80, 60, 160, 140)

    # Save initial sighting S1 of track 1.
    _observe_span(ident, start, range(0, 6), [(1, "412", spot)])
    reg.flush()
    s1 = ident.identity(SOURCE, 1).sighting  # type: ignore[union-attr]

    # Farmer answers Yes (confirmed=True) on S1 in names.json.
    (reg.directory / "names.json").write_text(
        NamesFile(names={s1: "412"}, confirmed=[s1]).model_dump_json(),
        encoding="utf-8",
    )
    ident._looked = -tracking_module.LOOKING
    assert ident.identity(SOURCE, 1).name == "412"  # type: ignore[union-attr]

    # Track continues with a novel view -> _Visit saves follow-up S2 in provided.json.
    _observe_span(ident, start, range(6, 10), [(1, (0, 200, 100), spot)])
    ident.close()
    reg.flush()

    raw_provided = (reg.directory / "provided.json").read_text(encoding="utf-8")
    provided = ProvidedFile.model_validate_json(raw_provided).names
    follow_ups = [sid for sid in provided if sid != s1]
    assert len(follow_ups) == 1
    s2 = follow_ups[0]
    assert provided[s2].confirmed is True
    assert '"confirmed":true' in raw_provided.replace(" ", "")

    # Both S1 and derived S2 must be excluded from calibration asking (`confirmed`).
    known = reg.known()
    assert s1 in known.confirmed and s2 in known.confirmed

    # Unconfirmed provider entries omit `confirmed` on disk and remain asking.
    s3 = "c" * 32
    rec3 = SightingRecord(
        id=s3,
        camera="a" * 12,
        label="cow",
        track=2,
        seen="2026-10-02T12:00:00",
        crops=1,
        monochrome=False,
    )
    patch = np.full((60, 60, 3), (0, 0, 255), np.uint8)
    assert reg.model is not None
    reg.save(rec3, [patch], reg.model.embed([patch]), Given(name="412", by="agrigate"))
    raw_after = (reg.directory / "provided.json").read_text(encoding="utf-8")
    assert f'"{s3}":{{"name":"412","by":"agrigate"}}' in raw_after.replace(" ", "")
    assert s3 not in reg.known().confirmed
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


def test_ocr_reads_min_requires_distinct_pictures_even_with_duplicate_finds():
    rules = ReaderConfig(
        **{
            **READER_RULES,
            "finder": "stub-f.onnx",
            "lines": "stub-l.onnx",
            "reader": "stub-r.onnx",
            "confidence": 0.8,
            "reads_min": 2,
            "pattern": r"(\d{4})\d?",
        }
    )
    pic = np.zeros((60, 60, 3), np.uint8)
    crop = np.zeros((20, 20, 3), np.uint8)
    # r2 has higher captured-name confidence (0.99) despite low check-digit score (0.10).
    r1 = Reading((0, 0, 20, 20), crop, "5359", (0.91, 0.91, 0.91, 0.91))
    r2 = Reading((10, 0, 30, 20), crop, "53596", (0.99, 0.99, 0.99, 0.99, 0.10))

    readings = readers_module.Readings()
    # Two matching finds in one frame must count once (not satisfy reads_min=2)
    # and select the stronger extracted-name reading (r2).
    readings.add([r1, r2], pic, rules)
    assert readings.name is None
    assert readings.sure["5359"].times == 1
    assert readings.sure["5359"].reading is r2
    assert len(readings.crops) == 2

    # A second distinct frame reaches reads_min=2 and still preserves stronger r2.
    readings.add([r1], pic, rules)
    assert readings.name == "5359"
    assert readings.sure["5359"].times == 2
    assert readings.sure["5359"].reading is r2


def test_async_rebuilt_colour_gallery_publishes_unset_threshold_until_ready(
    tmp_path, monkeypatch
):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    monkeypatch.setattr(register_module, "SYNC_THRESHOLD_MAX", 1)

    for day in (1, 2):
        [ind] = ident.identify(
            event(day, [(day, (0, 0, 255), PLACES[0])]),
            f"{day:02d}" + "a" * 30,
        )
        reg.provide(ind.sighting, Given(name="412", by="robot1"))

    # First calibrate completes to 0.42.
    monkeypatch.setattr(
        register_module, "calibrate", lambda *_a, **_k: Calibration(0.42)
    )
    reg.known()
    reg._thresholds.submit(lambda: None).result(timeout=5.0)
    calibrated = reg.known()
    assert calibrated.threshold == pytest.approx(0.42)

    # Now hold the next calibration job: a genuinely changed colour gallery must
    # publish threshold=None rather than reusing stale 0.42 until ready.
    entered, release = Event(), Event()

    def slow_calibrate(*_a, **_k):
        entered.set()
        release.wait(timeout=5.0)
        return Calibration(0.66)

    monkeypatch.setattr(register_module, "calibrate", slow_calibrate)
    [extra] = ident.identify(event(3, [(3, (255, 0, 0), PLACES[1])]), "b" * 32)
    reg.provide(extra.sighting, Given(name="803", by="robot1"))
    pending = reg.known()
    assert pending.gallery is not calibrated.gallery
    assert pending.threshold is None
    assert entered.wait(timeout=5.0)
    release.set()
    reg._thresholds.submit(lambda: None).result(timeout=5.0)
    assert reg.known().threshold == pytest.approx(0.66)
    reg.close()


def test_take_over_rejects_cross_modality_mixed_visit_unusable_and_duplicate_ts(
    tmp_path,
):
    class HighCrossModalModel:
        key = "high-cross-v1"

        def embed(self, images):
            out = []
            for img in images:
                # Special colour sentinel (blue=10, green=20, red=30) -> unusable zero vector.
                if int(img[30, 30, 0]) == 10 and int(img[30, 30, 2]) == 30:
                    out.append(np.array([0.0, 0.0, 0.0], np.float32))
                elif crops_module.is_monochrome(img):
                    # High cosine (0.95) with colour [1, 0, 0], so ONLY modality
                    # filtering prevents false cross-modal takeover.
                    out.append(np.array([0.95, 0.31225, 0.0], np.float32))
                elif int(img[30, 30, 2]) > 200:
                    out.append(np.array([-1.0, 0.0, 0.0], np.float32))
                else:
                    out.append(np.array([1.0, 0.0, 0.0], np.float32))
            return np.stack(out)

    reg = register_of(tmp_path)
    reg.model = HighCrossModalModel()  # type: ignore[assignment]
    ident = TrackIdentifier(reg)
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    red_img = np.full((60, 60, 3), (0, 0, 250), np.uint8)
    blue_img = np.full((60, 60, 3), (200, 100, 20), np.uint8)
    mono_img = np.full((60, 60, 3), 200, np.uint8)
    blue_frame = np.full((240, 320, 3), (200, 100, 20), np.uint8)
    mono_frame = np.full((240, 320, 3), 200, np.uint8)
    zero_colour_frame = np.full((240, 320, 3), (10, 20, 30), np.uint8)
    # Colour frame with grey interior inside outline + coloured exterior outside:
    # must be classified as colour BEFORE masking!
    grey_fg_colour_bg = np.full((240, 320, 3), (200, 100, 20), np.uint8)
    grey_fg_colour_bg[50:90, 50:90] = (180, 180, 180)
    box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 11)
    inner_box = BoundingBox(
        40,
        40,
        100,
        100,
        "cow",
        0.9,
        11,
        outline=((50, 50), (90, 50), (90, 90), (50, 90)),
    )

    def attempt(visit_pics, frame, use_box=box, *, bump_seen=False):
        old = tracking_module._Track("cow", t0, track_id=10)
        old.box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 10)
        old.provided = Given(name="412", by="agrigate")
        visit = visits_module.Visit(reg.rules, track_id=10)
        visit.pictures = list(visit_pics)
        old.leaving = (t0, visit)
        new = tracking_module._Track("cow", t0 + timedelta(seconds=1), track_id=11)
        tracks = {10: old, 11: new}
        ident._tracks[SOURCE] = tracks
        gate = Event()
        if bump_seen:
            reg.submit(lambda: gate.wait(timeout=5.0))
        with ident._lock:
            ident._take_over(
                SOURCE,
                tracks,
                {11},
                11,
                new,
                Observation(t0 + timedelta(seconds=1), frame, {"cow": 0.9}, (use_box,)),
                use_box,
            )
            if bump_seen:
                old.seen_count += 1
        gate.set()
        reg.flush()
        return new.given is not None

    # 0. Positive control: matching colour visit transfers cleanly.
    assert attempt([crops_module.Seen(3600, t0, blue_img, ())], blue_frame)

    # 1. Mixed-modality visit: red opening (-1.0) + grey crop (+0.95 to blue) rejected.
    assert not attempt(
        [
            crops_module.Seen(3600, t0, red_img, ()),
            crops_module.Seen(3600, t0 + timedelta(seconds=1), mono_img, ()),
        ],
        blue_frame,
    )

    # 2. Pure cross-modality (colour visit -> mono new track) blocked despite 0.95 sim.
    assert not attempt([crops_module.Seen(3600, t0, blue_img, ())], mono_frame)

    # 3. Pre-masking modality check: mono visit must NOT transfer to colour crop whose
    # foreground inside outline is grey (becomes mono only after masking).
    assert not attempt(
        [crops_module.Seen(3600, t0, mono_img, ())],
        grey_fg_colour_bg,
        use_box=inner_box,
    )

    # 4. Unusable zero vector (same colour modality!) rejected safely.
    assert not attempt([crops_module.Seen(3600, t0, blue_img, ())], zero_colour_frame)

    # 5. Duplicate-timestamp re-observation of old blocks queued handover even at +1.0 sim.
    assert not attempt(
        [crops_module.Seen(3600, t0, blue_img, ())], blue_frame, bump_seen=True
    )
    reg.close()


def test_refusal_cancel_marks_confirmed_follow_up_sightings(tmp_path):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    t_c = datetime(2026, 10, 1, 12, 5, 0)
    spot = (80, 60, 160, 140)

    # Confirm 412 on track 10 while an independent refusal also gave 412,
    # save a novel follow-up, then cancel the refusal -> follow-up MUST
    # become confirmed=True and enter known.confirmed!
    _observe_span(ident, t_c, range(0, 6), [(10, "412", spot)])
    with ident._lock:
        ident._name(
            SOURCE,
            ident._tracks[SOURCE][10],
            Given(name="412", by="agrigate"),
            t_c,
        )
    reg.flush()
    s1 = ident.identity(SOURCE, 10).sighting  # type: ignore[union-attr]
    (reg.directory / "names.json").write_text(
        NamesFile(names={s1: "412"}, confirmed=[s1]).model_dump_json(),
        encoding="utf-8",
    )
    ident._looked = -tracking_module.LOOKING
    ident.identity(SOURCE, 10)
    _observe_span(ident, t_c, range(6, 10), [(10, (0, 200, 100), spot)])
    with ident._lock:
        ident._follow(SOURCE, 10, ident._tracks[SOURCE][10])
    reg.flush()
    t10 = ident._tracks[SOURCE][10]
    assert t10.named
    follow_up_id = t10.named[0]
    assert follow_up_id not in reg.known().confirmed

    with ident._lock:
        ident._cancel_provided(SOURCE, ident._tracks[SOURCE], 10, "agrigate")
    reg.flush()
    assert follow_up_id in reg.known().confirmed
    reg.close()


def test_cross_modality_exclusivity_blocks_claimed_name_without_boosting_rival(
    tmp_path,
):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    gallery = Gallery.of(
        [
            NamedSighting(
                "1" * 32, "A", "2026-10-01", np.asarray([[1.0, 0.0, 0.0]], np.float32)
            ),
            NamedSighting(
                "2" * 32, "B", "2026-10-01", np.asarray([[0.0, 1.0, 0.0]], np.float32)
            ),
        ]
    )
    known = replace(register_module.NOTHING_KNOWN, gallery=gallery, threshold=0.35)
    t_col = tracking_module._Track("cow", t0, track_id=1)
    t_col.provided = Given(name="A", by="agrigate")
    t_col.beside.add(2)
    s_col = crops_module.Sighting(
        "a" * 32, np.asarray([[1.0, 0.0, 0.0]], np.float32), False
    )
    t_mono = tracking_module._Track("cow", t0, track_id=2)
    t_mono.beside.add(1)
    s_mono = crops_module.Sighting(
        "b" * 32, np.asarray([[0.9, 0.6, 0.0]], np.float32), True
    )
    t_mono.compared = (gallery, 0, np.asarray([0.90, 0.60], np.float32))
    t_col.compared = (gallery, 0, np.asarray([0.95, 0.10], np.float32))
    decided = ident._decide_modalities(
        {1: (t_col, s_col), 2: (t_mono, s_mono)},
        known,
        (gallery, 0.35),
        {1: frozenset({2}), 2: frozenset({1})},
    )
    assert decided[1].name == "A"
    # Colour track's "A" vetoes monochrome track without lifting "B" past threshold.
    assert decided[2].name is None
    reg.close()


def test_explicit_ocr_unname_clears_live_track_and_keep_seen_is_monotonic(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    reg = register_of(tmp_path, tags="5359", recognising=False)
    ident = TrackIdentifier(reg)
    watch_tagged(ident, 8)
    reg.flush()
    live = ident.identity(SOURCE, 1)
    assert live is not None and live.name == "5359"
    _write_names(reg, {}, unnamed=[live.sighting])
    after = ident.identity(SOURCE, 1)
    assert after is not None and after.name is None

    # Monotonic seen.json guard prevents an older snapshot from rewinding a camera.
    cam = camera_id(SOURCE)
    newer = CameraSeen(updated="2026-10-01T12:00:10", individuals=[], unnamed=1)
    older = CameraSeen(updated="2026-10-01T12:00:05", individuals=[], unnamed=9)
    reg.keep_seen(cam, None, newer, ())
    reg.keep_seen(cam, None, older, ())
    stored = json.loads((reg.directory / "seen.json").read_text())
    assert stored["cameras"][cam]["updated"] == "2026-10-01T12:00:10"
    assert stored["cameras"][cam]["unnamed"] == 1
    reg.close()


def test_event_identification_ignores_unscored_context_frames(tmp_path):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    ctx_frame = replace(observation(1, 0, [(99, "233", PLACES[1])]), confidence={})
    scored_frame = replace(
        observation(1, 1, [(1, "412", PLACES[0])]), confidence={"cow": 0.9}
    )
    ev = DetectionEvent(SOURCE, (ctx_frame, scored_frame))
    individuals = ident.identify(ev, "c" * 32)
    assert [ind.track_id for ind in individuals] == [1]
    reg.close()
