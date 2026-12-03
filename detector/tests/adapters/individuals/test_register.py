import json
from dataclasses import replace
from datetime import datetime
from threading import Event

import cv2
import numpy as np
import pytest

from aidetector.adapters.individuals import register as register_module
from aidetector.adapters.individuals.coat import CoatModel
from aidetector.adapters.individuals.embedding import EmbeddingModel, model_key
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import TextReader
from aidetector.adapters.individuals.records import (
    GroupsFile,
    ReadsRecord,
    SightingRecord,
)
from aidetector.adapters.individuals.register import (
    InsideIdentifier,
    Register,
    TrackIdentifier,
)
from aidetector.application.ports import IdentificationUnavailable, camera_id
from aidetector.configuration import DepartureConfig, IndividualsConfig
from aidetector.domain.models import BoundingBox, DetectionEvent, Observation
from tests.support.individuals import READER_RULES, cow
from tests.support.onnx_model import (
    write_coat_models,
    write_embedding_model,
    write_reader_models,
)

SOURCE = "rtsp://camera.invalid/stream"
# BGR coat colours stand in for coat patterns: the test model embeds mean colour.
COATS = {"412": (0, 0, 255), "233": (0, 255, 0), "87": (255, 0, 0), "15": (0, 255, 255)}
PLACES = [
    (20, 40, 80, 100),
    (100, 40, 160, 100),
    (180, 40, 240, 100),
    (250, 40, 310, 100),
]


# A camera's picture by day has colour; one without is taken for infrared.
BARN = (110, 128, 146)


def observation(day, second, cows, label="cow"):
    image = np.full((240, 320, 3), BARN, np.uint8)
    boxes = []
    for track, coat, (x1, y1, x2, y2) in cows:
        image[y1:y2, x1:x2] = COATS[coat]
        boxes.append(BoundingBox(x1, y1, x2, y2, label, 0.9, track))
    return Observation(
        datetime(2026, 10, day, 12, 0, second), image, {"cow": 0.9}, tuple(boxes)
    )


def event(day, cows, frames=3, label="cow"):
    return DetectionEvent(
        SOURCE, tuple(observation(day, second, cows, label) for second in range(frames))
    )


def register_of(
    tmp_path,
    metadata=None,
    coat=False,
    tags="",
    recognising=True,
    readers=None,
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
    config = IndividualsConfig(
        **cow(model=str(path) if recognising else None, **settings)
    )
    return Register(
        tmp_path / "individuals",
        model,
        config,
        CoatModel(*write_coat_models(tmp_path)) if coat else None,
        {
            name: TextReader(rules, rules.finder, rules.lines, rules.reader)
            for name, rules in config.providers.readers.items()
        },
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


def groups(register):
    register.flush()
    return GroupsFile.model_validate_json(
        (register.directory / "groups.json").read_text()
    ).groups


def test_unnamed_look_alike_sightings_are_grouped_for_naming(tmp_path):
    register = register_of(tmp_path)
    sightings: dict[str, list[str]] = {}
    for day in (1, 2):
        for individual in TrackIdentifier(register).identify(
            event(day, whole_register()), "e" * 32
        ):
            coat = list(COATS)[individual.track_id - 1]
            sightings.setdefault(coat, []).append(individual.sighting)
    assert sorted(sorted(g.sightings) for g in groups(register)) == sorted(
        sorted(both) for both in sightings.values()
    )
    assert all(g.suggestions == [] for g in groups(register))

    name(register, {sightings["412"][0]: "412", sightings["233"][0]: "233"})
    later = TrackIdentifier(register).identify(
        event(3, [(1, "412", PLACES[0])]), "a" * 32
    )
    listed = groups(register)
    named = {sightings["412"][0], sightings["233"][0]}
    assert not any(named & set(g.sightings) for g in listed)
    joined = next(g for g in listed if later[0].sighting in g.sightings)
    assert sorted(joined.sightings) == sorted([sightings["412"][1], later[0].sighting])
    assert [suggestion.name for suggestion in joined.suggestions] == ["412", "233"]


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
    monkeypatch.setattr(register_module, "LOOKING", 0)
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


def test_only_the_latest_unnamed_sightings_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(register_module, "KEPT_MAX", 2)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    oldest, older, newer, newest = (
        identifier.identify(event(day, [(day, "412", PLACES[0])]), "e" * 32)[0]
        for day in (1, 2, 3, 4)
    )
    name(register, {oldest.sighting: "412"})
    groups(register)
    assert sorted(path.name for path in register.sightings.iterdir()) == sorted(
        [".pending", oldest.sighting, newer.sighting, newest.sighting]
    )
    assert older.sighting not in {s for g in groups(register) for s in g.sightings}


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
    monkeypatch.setattr(register_module, "LOOKING", 0)
    monkeypatch.setattr(register_module, "KEEPING", 10)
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
    monkeypatch.setattr(register_module, "KEEPING", 5)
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
    monkeypatch.setattr(register_module, "KEEPING", 5)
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
    monkeypatch.setattr(register_module, "LATER", 1.0)
    monkeypatch.setattr(register_module, "LATER_MAX", 4)
    monkeypatch.setattr(register_module, "KEEPING", 5)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch_waiting(identifier, 40, [(1, "412", PLACES[0])])
    saved = identifier.identity(SOURCE, 1)
    assert saved is not None
    # Every picture a second would be 35; thinned by half each time it is full.
    assert 3 <= len(later(register, saved)) <= 4


def test_later_pictures_wait_while_the_model_is_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(register_module, "WAITING_MAX", 0)
    monkeypatch.setattr(register_module, "KEEPING", 5)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch_waiting(identifier, 20, [(1, "412", PLACES[0])])
    saved = identifier.identity(SOURCE, 1)
    assert saved is not None
    assert not list((register.sightings / saved.sighting).glob("later-*.npy"))


def named_on_two_days(register):
    named = {}
    for day in (1, 2):
        individuals = TrackIdentifier(register).identify(
            event(day, whole_register()), "e" * 32
        )
        named |= {i.sighting: list(COATS)[i.track_id - 1] for i in individuals}
    name(register, named)
    return named


def test_shared_coat_details_count_once_their_own_threshold_is_set(tmp_path, caplog):
    register = register_of(tmp_path, coat=True)
    named = named_on_two_days(register)
    identifier = TrackIdentifier(register)

    # The threshold for scores with coat details is set in the background;
    # until then the embedding decides alone.
    [plain] = identifier.identify(event(3, [(9, "412", PLACES[2])]), "a" * 32)
    assert plain.name == "412"

    register.flush()
    known = register.known()
    assert known.threshold is not None and known.coat_threshold is not None
    [checked] = identifier.identify(event(3, [(9, "412", PLACES[2])]), "b" * 32)
    assert checked.name == "412"
    # Every detail of her coat shows in her named pictures, none in another's.
    assert checked.candidates[0].score == pytest.approx(
        plain.candidates[0].score + 0.2, abs=1e-3
    )
    # The threshold was set on scores with coat details too.
    assert known.coat_threshold == pytest.approx(known.threshold + 0.2, abs=1e-3)

    # The details each named sighting shares were kept with it, so a restart
    # sets the threshold again without comparing their pictures once more.
    for sighting in named:
        for picture in (register.sightings / sighting).glob("crop-*.jpg"):
            picture.unlink()
    again = register_of(tmp_path, coat=True)
    assert again.known().coat_threshold is None
    again.flush()
    assert again.known().coat_threshold == pytest.approx(known.coat_threshold)
    assert "Comparing coat details failed" not in caplog.text


def test_kept_coat_details_that_cannot_be_read_leave_the_embedding_to_decide(
    tmp_path, caplog
):
    register = register_of(tmp_path, coat=True)
    named = named_on_two_days(register)
    register.known()
    register.flush()
    [kept] = (register.sightings / next(iter(named))).glob("coat-*.json")
    kept.write_text("{}", encoding="utf-8")

    again = register_of(tmp_path, coat=True)
    again.known()
    again.flush()

    assert again.known().coat_threshold is None
    assert "Comparing coat details failed: The coat details of sighting" in caplog.text
    [plain] = TrackIdentifier(again).identify(
        event(3, [(9, "412", PLACES[2])]), "a" * 32
    )
    assert plain.name == "412"


def test_live_pictures_go_by_the_embedding_until_a_tracks_coat_is_compared(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "LOOKING", 0)
    register = register_of(tmp_path, coat=True)
    named_on_two_days(register)
    register.known()
    register.flush()
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    register.flush()

    # The coat thread is busy: her coat is not compared yet, and her
    # embedding alone does not clear the threshold for scores with coat details.
    busy = Event()
    register.submit_coat(busy.wait)
    waiting = identifier.identity(SOURCE, 1)
    assert waiting is not None
    assert waiting.name is None
    assert waiting.candidates[0].name == "412"

    busy.set()
    register.flush()
    compared = identifier.identity(SOURCE, 1)
    assert compared is not None
    assert (compared.sighting, compared.name) == (waiting.sighting, "412")
    assert compared.candidates[0].score == pytest.approx(
        waiting.candidates[0].score + 0.2, abs=1e-3
    )


def test_an_event_compares_its_own_tracks_coats_and_waits_for_no_other(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "LOOKING", 0)
    register = register_of(tmp_path, coat=True)
    named_on_two_days(register)
    register.known()
    register.flush()
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0]), (2, "233", PLACES[1])])
    register.flush()
    # Live pictures asked for both coats, and the coat thread is busy.
    busy = Event()
    register.submit_coat(busy.wait)
    for track in (1, 2):
        waiting = identifier.identity(SOURCE, track)
        assert waiting is not None and waiting.name is None

    [individual] = identifier.identify(event(1, [(1, "412", PLACES[0])]), "a" * 32)

    assert individual.name == "412"
    beside = identifier.identity(SOURCE, 2)
    assert beside is not None and beside.name is None
    busy.set()
    register.flush()
    beside = identifier.identity(SOURCE, 2)
    assert beside is not None and beside.name == "233"


def test_a_named_picture_that_cannot_be_read_makes_identification_unavailable(
    tmp_path, monkeypatch
):
    # Keypoints are found again in a picture that is no longer remembered.
    monkeypatch.setattr(register_module, "DESCRIBED_MAX", 1)
    register = register_of(tmp_path, coat=True)
    named = named_on_two_days(register)
    register.known()
    register.flush()
    for sighting in named:
        for picture in (register.sightings / sighting).glob("crop-*.jpg"):
            picture.unlink()

    with pytest.raises(IdentificationUnavailable, match="cannot be read"):
        TrackIdentifier(register).identify(event(3, [(9, "412", PLACES[2])]), "a" * 32)


def test_closing_does_not_compare_the_coats_still_waiting(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(register_module, "LOOKING", 0)
    monkeypatch.setattr(register_module, "DESCRIBED_MAX", 1)
    register = register_of(tmp_path, coat=True)
    named = named_on_two_days(register)
    register.known()
    register.flush()
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    register.flush()
    assert register.coat is not None
    # The coat thread is busy until closing begins, so her coat waits; were
    # it compared after all, the missing pictures would be reported.
    register.submit_coat(register.coat.stopping.wait)
    assert identifier.identity(SOURCE, 1) is not None
    for sighting in named:
        for picture in (register.sightings / sighting).glob("crop-*.jpg"):
            picture.unlink()

    register.close()

    assert "Comparing coat details failed" not in caplog.text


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
    monkeypatch.setattr(register_module, "LOOKING", 0)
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
    monkeypatch.setattr(register_module, "LOOKING", 0)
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
    monkeypatch.setattr(register_module, "LOOKING", 3600)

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
    monkeypatch.setattr(register_module, "LOOKING", 0)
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
    monkeypatch.setattr(register_module, "KEEPING", 4)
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


# The left quarter of the picture is a milking robot's box: PLACES[0] is in it.
ROBOT = ((0, 0), (0.3, 0), (0.3, 1), (0, 1))


class Robot:
    """An identity provider that names, one after the other, who it was told."""

    name = "robot"

    def __init__(self, *names):
        self.names = list(names)

    def named(self, place, after, until):
        return self.names.pop(0) if self.names else None

    def serving(self, place, at):
        return False


DEPARTURE = DepartureConfig(**cow()["providers"]["departure"])


def at_robot(register, *names):
    return TrackIdentifier(
        register, {SOURCE: [ProviderPlace("Robot 1", ROBOT, Robot(*names), DEPARTURE)]}
    )


def visit(identifier, day, track, coat, beside=()):
    """A cow stands in the robot for five seconds, walks out of it and is in
    view for five more, from the sixth with `beside` in the picture; then
    nobody is seen for a while."""
    for second in range(5):
        identifier.observe(SOURCE, observation(day, second, [(track, coat, PLACES[0])]))
    for second in range(5, 11):
        cows = [(track, coat, PLACES[1]), *(beside if second > 8 else ())]
        identifier.observe(SOURCE, observation(day, second, cows))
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


def test_a_track_that_leaves_a_providers_place_is_kept_under_the_providers_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "LOOKING", 0)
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
    assert (record.night, record.views) == (False, [None])
    assert not (register.directory / "names.json").exists()
    assert register.known().names == {sighting: "412"}

    # The track she left as shows the name at once, also in its events.
    live = identifier.identity(SOURCE, 1)
    assert live is not None and live.sighting != sighting
    assert (live.name, live.recognised) == ("412", True)

    # Another day she is suggested: a provider's names set no threshold.
    watch(identifier, 6, [(7, "412", PLACES[2])])
    register.flush()
    later = identifier.identity(SOURCE, 7)
    assert later is not None
    assert ([c.name for c in later.candidates], later.name) == (["412"], None)
    visit(identifier, 2, 2, "412")
    assert register.known().threshold is None
    assert len(register.known().gallery.pictures) == 2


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
    # Without a name it waits to be named like any other sighting.
    register.regroup()
    assert second in [
        sighting for group in groups(register) for sighting in group.sightings
    ]


def test_every_provided_sighting_is_kept_and_a_names_latest_are_compared(tmp_path):
    register = register_of(tmp_path, compared_max=1)
    identifier = at_robot(register, "412", "412", "233", "412")
    visit(identifier, 1, 1, "412")
    visit(identifier, 2, 2, "412")
    first, second = provided(register)
    name(register, {first: "412"})
    visit(identifier, 3, 3, "233")
    visit(identifier, 4, 4, "412")

    kept = provided(register)
    assert list(kept.values()) == ["412", "412", "233", "412"]
    assert all((register.sightings / sighting).exists() for sighting in kept)
    # The one a person named too, and the latest of each name.
    compared = {sighting for sighting, _ in register.known().gallery.pictures}
    assert compared == {first, list(kept)[2], list(kept)[3]}


def leave(identifier, day, track, coat, boxes, minute=0, night=False):
    """A cow stands in the robot for five seconds and is then a second in
    each of `boxes`; then nobody is seen for a while. At night the camera's
    picture has no colour."""
    seen = [PLACES[0]] * 5 + list(boxes)
    for second in range(len(seen) + 12):
        cows = [(track, coat, seen[second])] if second < len(seen) else []
        shown = observation(day, second, cows)
        grey = cv2.cvtColor(shown.image, cv2.COLOR_BGR2GRAY)
        image = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR) if night else shown.image
        date = shown.date.replace(minute=minute)
        identifier.observe(SOURCE, replace(shown, date=date, image=image))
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


def test_a_followed_track_gives_a_picture_whenever_it_has_moved_or_turned(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    x1, y1, x2, y2 = PLACES[1]
    # She has her name a second after she left. She walks to the right for
    # three seconds, stands for two, turns where she stands and walks back.
    turned = (x1 + 96, y1, x2 + 111, y2)
    back = [(x1 + step, y1, x2 + step + 15, y2) for step in (72, 48)]
    leave(identifier, 1, 1, "412", [*walking(0, 24, 48, 72, 96, 96, 96), turned, *back])

    [record] = records(register)
    assert record.crops == 6
    # Walking to the right she shows her right side, and back her left one. A
    # box that only grew wider went nowhere, and the first second of walking
    # does not say yet where she goes.
    assert record.views == ["right", "right", "right", None, None, "left"]


def test_how_a_walking_track_stands_to_the_camera_is_told_from_where_it_goes(
    tmp_path,
):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    x1, y1, x2, y2 = PLACES[1]
    # Down the picture is towards the camera: at a slant to the right, straight
    # on, and then away from it to the left.
    steps = [(0, 0), (24, 24), (48, 48), (48, 72), (48, 96), (24, 72), (0, 48)]
    boxes = [(x1 + x, y1 + y, x2 + x, y2 + y) for x, y in steps]
    leave(identifier, 1, 1, "412", boxes)

    [record] = records(register)
    # Turning back the way she came is not walking on.
    assert record.views == ["right-front", "front", "front", None, "left-back"]


def test_an_individuals_looks_tell_its_view_once_both_its_sides_are_known(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, *["412"] * 6)
    right, left = walking(0, 24, 48, 72), walking(72, 48, 24, 0)
    standing = walking(0, 0, 0)

    def views():
        return [record.views for record in records(register)]

    # Red stands in for her right side and green for her left. With only her
    # right side known, the way she walks says how she stands, or nothing.
    leave(identifier, 1, 1, "412", right)
    leave(identifier, 1, 2, "412", standing, minute=1)
    leave(identifier, 1, 3, "233", left, minute=2)
    assert views() == [["right", "right"], [None], ["left", "left"]]
    # With both known her looks say it, also when she stands, and before the
    # way she walks.
    leave(identifier, 1, 4, "233", standing, minute=3)
    leave(identifier, 1, 5, "233", right, minute=4)
    assert views()[3:] == [["left"], ["left", "left"]]
    # A look that is like neither side says nothing.
    leave(identifier, 1, 6, "87", standing, minute=5)
    assert views()[5:] == [[None]]


def test_a_followed_track_has_all_its_pictures_after_twenty(tmp_path):
    register = register_of(tmp_path, pictures={"visit": {"count_max": 2}})
    identifier = at_robot(register, "412")
    for second, box in enumerate([*[PLACES[0]] * 5, *walking(0, 12, 24, 36)]):
        identifier.observe(SOURCE, observation(1, second, [(1, "412", box)]))
    register.flush()

    # Saved while she is still in the picture.
    [record] = records(register)
    assert record.crops == 2


def test_a_name_has_room_for_so_many_pictures_a_day_by_side_and_by_light(tmp_path):
    register = register_of(tmp_path, pictures={"day": {"count_max": 5, "side_max": 2}})
    identifier = at_robot(register, *["412"] * 7)
    right, left = walking(0, 24, 48, 72, 96), walking(96, 72, 48, 24, 0)

    def kept():
        return [(record.night, record.views) for record in records(register)]

    # Of a visit no more of one side than a day has room for.
    leave(identifier, 1, 1, "412", right)
    assert kept() == [(False, ["right", "right"])]
    # Her right side has had its pictures for the day; her left side has not.
    leave(identifier, 1, 2, "412", right, minute=1)
    leave(identifier, 1, 3, "412", left, minute=2)
    assert kept() == [(False, ["right", "right"]), (False, ["left", "left"])]
    # Standing she shows no side that is known, which fills the day.
    leave(identifier, 1, 4, "412", walking(0, 0, 0), minute=3)
    leave(identifier, 1, 5, "412", walking(0, 0, 0), minute=4)
    assert kept()[2:] == [(False, [None])]
    # By night, in infrared light, and the next day there is room again.
    leave(identifier, 1, 6, "412", right, minute=5, night=True)
    leave(identifier, 2, 7, "412", right)
    assert kept()[3:] == [(True, ["right", "right"]), (False, ["right", "right"])]


def test_a_named_track_is_followed_until_another_box_covers_it(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "233")
    x1, y1, x2, y2 = PLACES[1]
    visit(identifier, 1, 1, "412", beside=[(9, "87", (x1 + 20, y1, x2 + 20, y2))])
    [sighting] = provided(register)
    record = SightingRecord.model_validate_json(
        (register.sightings / sighting / "sighting.json").read_text()
    )
    # Second 7; from 9 on a tracker may go on with the other one.
    assert record.crops == 1

    # One covered from the moment she left leaves no picture, so no sighting.
    for second in range(5):
        identifier.observe(SOURCE, observation(2, second, [(2, "233", PLACES[0])]))
    watch_beside = [(2, "233", PLACES[1]), (8, "87", (x1 + 20, y1, x2 + 20, y2))]
    for second in range(5, 23):
        identifier.observe(SOURCE, observation(2, second, watch_beside))
    register.flush()
    assert list(provided(register)) == [sighting]


def test_without_a_model_a_track_goes_by_the_name_a_provider_or_a_person_gave_it(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "LOOKING", 0)
    monkeypatch.setattr(register_module, "KEPT_MAX", 1)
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

    # Nothing looks alike, so there are no groups; of the sightings nobody
    # named only the latest is kept, here the second track's.
    register.regroup()
    assert not (register.directory / "groups.json").exists()
    kept = {path.name for path in register.sightings.iterdir()} - {".pending"}
    assert kept == {sighting, unnamed.sighting}


def test_without_a_model_the_number_on_a_tag_is_the_tracks_name_all_the_same(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359", recognising=False)
    identifier = TrackIdentifier(register)
    watch_tagged(identifier, 8)
    register.flush()
    read = identifier.identity(SOURCE, 1)
    assert read is not None and read.name == "5359"

    # The sighting it was read from and her pictures from then on are kept
    # under it, as read from her tag.
    watch_tagged(identifier, 4, start=8)
    watch(identifier, 12, [], start=12)
    register.flush()
    first, second = provided(register, "ear-tag").items()
    assert first == (read.sighting, "5359")
    assert second[1] == "5359"


def test_a_track_a_person_names_is_followed_like_one_a_provider_named(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(register_module, "LOOKING", 0)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    register.flush()
    live = identifier.identity(SOURCE, 1)
    assert live is not None
    name(register, {live.sighting: "412"})
    named = identifier.identity(SOURCE, 1)
    assert named is not None and named.name == "412"

    watch(identifier, 4, [(1, "412", PLACES[0])], start=6)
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
    monkeypatch.setattr(register_module, "LOOKING", 0)
    register = register_of(
        tmp_path, recognising=False, pictures={"visit": {"time_max": 3}}
    )
    # A second place in the right quarter of the picture: PLACES[3] is in it.
    gate = ProviderPlace(
        "Gate", ((0.7, 0), (1, 0), (1, 1), (0.7, 1)), Robot("233"), DEPARTURE
    )
    robot = ProviderPlace("Robot 1", ROBOT, Robot("412"), DEPARTURE)
    identifier = TrackIdentifier(register, {SOURCE: [robot, gate]})

    def shown():
        register.flush()
        live = identifier.identity(SOURCE, 1)
        assert live is not None
        return live

    # She leaves the robot as 412, and three seconds of her are kept so.
    watch(identifier, 5, [(1, "412", PLACES[0])])
    watch(identifier, 6, [(1, "412", PLACES[1])], start=5)
    assert shown().name == "412"
    [first] = provided(register)

    # The gate then calls her 233: what was kept as 412 loses that name.
    watch(identifier, 4, [(1, "412", PLACES[3])], start=11)
    watch(identifier, 6, [(1, "412", PLACES[2])], start=15)
    assert shown().name == "233"
    [second] = provided(register)
    assert second != first and (register.sightings / first).exists()

    # A person says she is 87: that stands, and her pictures go by it.
    name(register, {shown().sighting: "87"})
    assert shown().name == "87"
    watch(identifier, 5, [(1, "412", PLACES[2])], start=21)
    register.flush()
    assert (provided(register), list(provided(register, "person").values())) == (
        {},
        ["87"],
    )

    # The name taken off again, the last provider's word is all there is.
    name(register, {})
    assert shown().name == "233"
    register.flush()
    assert provided(register, "person") == {}
