"""Tests for live track observation, later pictures, readers, hysteresis, and events."""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from threading import Event

import cv2
import numpy as np

from aidetector.adapters.individuals import crops as crops_module
from aidetector.adapters.individuals import register as register_module
from aidetector.adapters.individuals import tracking as tracking_module
from aidetector.adapters.individuals.records import (
    CameraSeen,
    Given,
    ReadsRecord,
    SightingRecord,
)
from aidetector.adapters.individuals.scoring import (
    Gallery,
    NamedSighting,
)
from aidetector.adapters.individuals.tracking import (
    InsideIdentifier,
    TrackIdentifier,
)
from aidetector.adapters.media.images import encode_jpeg
from aidetector.application.ports import camera_id
from aidetector.domain.models import BoundingBox, DetectionEvent, Observation
from tests.adapters.individuals.helpers import (
    BARN,
    COATS,
    COW,
    FADED,
    GREY,
    PLACES,
    SOURCE,
    TAG,
    WHITE,
    _done_sighting,
    _observe_span,
    _quadrant_event,
    _QuadrantModel,
    _seed_high_threshold,
    _write_names,
    event,
    later,
    name,
    observation,
    pictures,
    provided,
    register_of,
    watch,
    watch_tagged,
    whole_register,
)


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


def test_only_tracked_boxes_of_the_configured_classes_large_enough_count(tmp_path):
    identifier = TrackIdentifier(register_of(tmp_path))
    assert identifier.identify(event(1, [(None, "412", PLACES[0])]), "e" * 32) == ()
    assert (
        identifier.identify(event(1, [(1, "412", PLACES[0])], label="person"), "e" * 32)
        == ()
    )
    assert identifier.identify(event(1, [(1, "412", (20, 40, 60, 80))]), "e" * 32) == ()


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
    # Where each was during the event and a second around it, whatever size
    # the event's pictures are.
    assert [individual.places for individual in individuals] == [
        tuple((datetime(2026, 10, 1, 12, 0, second), place) for second in range(1, 6))
        for place in (
            (20 / 320, 40 / 240, 80 / 320, 100 / 240),
            (100 / 320, 40 / 240, 160 / 320, 100 / 240),
        )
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


def test_an_events_compressed_frames_are_read_all_the_same(tmp_path):
    def held(event):
        """As the detector keeps an event: every frame but the best compressed."""
        best = event.best
        return replace(
            event,
            observations=tuple(
                item
                if item is best
                else item.with_encoded_image(encode_jpeg(item.image))
                for item in event.observations
            ),
        )

    register = register_of(tmp_path)
    follower = TrackIdentifier(register)
    watch(follower, 6, whole_register()[:2])
    register.flush()

    inside = InsideIdentifier({SOURCE: follower}).identify(
        held(mounting(2, (20, 40, 200, 100))), "e" * 32
    )
    assert [individual.track_id for individual in inside] == [1, 2]

    # A track live pictures never showed is cut out of the event's frames.
    [_, _, fresh] = follower.identify(held(event(1, whole_register()[:3])), "f" * 32)
    assert [picture.shape for picture in pictures(register, fresh)] == 3 * [(60, 60, 3)]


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


def watch_waiting(identifier, seconds, cows, start=0):
    """Observe cows once a second, letting the model finish in between."""
    for second in range(start, start + seconds):
        identifier.observe(SOURCE, observation(1, second, cows))
        identifier.register.submit(lambda: None).result()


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
    # was read from: her box, in which `box` is the word.
    watch_tagged(identifier, 2, start=6)
    register.flush()
    twice = identifier.identity(SOURCE, 1)
    assert twice is not None
    assert (twice.name, twice.recognised) == ("5359", True)
    assert twice.sighting == once.sighting
    record, pictures = tags_of(register, twice)
    assert pictures == ["1.jpg", "2.jpg", "found.jpg", "picture.jpg"]
    assert (record.name, record.box) == ("5359", (7, 7, 85, 33))
    folder = register.sightings / twice.sighting
    assert cv2.imread(str(folder / "read-ear-tag-picture.jpg")).shape[:2] == (160, 200)
    # The word as the reader was shown it.
    read = cv2.imread(str(folder / "read-ear-tag-found.jpg"))
    assert read.shape[:2] == (48, 144)
    assert read[24, 61].min() > 240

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


def test_a_word_far_from_the_individuals_outline_is_not_hers(tmp_path):
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    # Her outline is the right half of her box; the word is in the left, 60
    # pixels from it and 20 high.
    outline = ((160, 40), (260, 40), (260, 200), (160, 200))

    watch_tagged(identifier, 12, outline=outline)

    other = identifier.identity(SOURCE, 1)
    assert other is not None
    assert other.name is None
    assert not (register.sightings / other.sighting / "reads.json").exists()


def test_a_tag_that_hangs_just_outside_her_outline_and_her_box_is_hers(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    x1, y1, x2, y2 = COW
    outline = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))

    # 16 high, its middle 27 pixels left of her: within twice its height.
    watch_tagged(identifier, 8, outline=outline, tag=(10, 50, 56, 66))
    register.flush()

    read = identifier.identity(SOURCE, 1)
    assert read is not None and read.name == "5359"
    # The picture it was read from holds her box and the word beside it.
    record, _ = tags_of(register, read)
    assert record.box == (0, 7, 61, 29)
    folder = register.sightings / read.sighting
    assert cv2.imread(str(folder / "read-ear-tag-picture.jpg")).shape[:2] == (160, 253)


def test_a_word_as_near_to_two_individuals_is_neither_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    # A neighbour stands half before her, over the word; covered so, they are
    # saved after 15 seconds.
    beside = [(2, "233", (160, 40, 300, 200))]

    watch_tagged(identifier, 20, tag=(165, 50, 225, 70), beside=beside)
    register.flush()

    for track in (1, 2):
        seen = identifier.identity(SOURCE, track)
        assert seen is not None and seen.name is None
        assert not (register.sightings / seen.sighting / "reads.json").exists()

    # Where the neighbour is far from the word, it is hers.
    watch_tagged(identifier, 6, start=20, beside=beside)
    register.flush()
    read = identifier.identity(SOURCE, 1)
    assert read is not None and read.name == "5359"
    other = identifier.identity(SOURCE, 2)
    assert other is not None and other.name is None


def test_with_a_herd_a_read_names_the_animal_that_carries_it(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    herd = {"5359": "45"}
    register = register_of(tmp_path, tags="5359", carrier=herd.get)
    identifier = TrackIdentifier(register)

    watch_tagged(identifier, 8)
    register.flush()

    read = identifier.identity(SOURCE, 1)
    assert read is not None and read.name == "45"
    record, _ = tags_of(register, read)
    assert record.name == "45"
    assert {crop.read for crop in record.crops} == {"5359"}
    assert provided(register, "ear-tag") == {read.sighting: "45"}


def test_a_number_no_animal_of_the_herd_carries_names_nobody(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359", carrier={"5358": "44"}.get)
    identifier = TrackIdentifier(register)

    watch_tagged(identifier, 12)
    register.flush()

    stranger = identifier.identity(SOURCE, 1)
    assert stranger is not None and stranger.name is None
    record, _ = tags_of(register, stranger)
    assert record.name is None
    assert {crop.read for crop in record.crops} == {"5359"}


def test_a_reader_reads_only_the_cameras_it_is_given(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359")
    elsewhere = TrackIdentifier(register, reading={SOURCE: [], "barn": ["ear-tag"]})

    watch_tagged(elsewhere, 8)
    register.flush()

    unread = elsewhere.identity(SOURCE, 1)
    assert unread is not None and unread.name is None
    assert not (register.sightings / unread.sighting / "reads.json").exists()

    here = TrackIdentifier(register, reading={SOURCE: ["ear-tag"]})
    watch_tagged(here, 8)
    register.flush()
    read = here.identity(SOURCE, 1)
    assert read is not None and read.name == "5359"


def test_a_reader_reads_the_picture_as_the_camera_gave_it(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    # The cow is followed in a shrunk picture, which shows no tag; the
    # picture the camera gave, twice as large, does.
    x1, y1, x2, y2 = (2 * side for side in TAG)
    for second in range(8):
        seen = observation(1, second, [(1, "412", COW)])
        original = cv2.resize(seen.image, None, fx=2, fy=2)
        original[y1:y2, x1:x2] = WHITE
        identifier.observe(SOURCE, seen, original)
        register.flush()

    named = identifier.identity(SOURCE, 1)
    assert named is not None
    assert named.name == "5359"
    # What is kept of the read is of that picture: her box in it, and in
    # that the word.
    record, _ = tags_of(register, named)
    assert record.box == (14, 14, 170, 66)
    folder = register.sightings / named.sighting
    assert cv2.imread(str(folder / "read-ear-tag-picture.jpg")).shape[:2] == (320, 400)


def test_tags_are_not_looked_for_without_a_reader(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)

    watch_tagged(identifier, 12)

    plain = identifier.identity(SOURCE, 1)
    assert plain is not None
    assert plain.name is None
    assert not (register.sightings / plain.sighting / "reads.json").exists()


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


def test_seen_json_names_tracks_saved_while_its_update_waited(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    for day in (1, 2):
        saved = TrackIdentifier(register).identify(
            event(day, whole_register()), f"{day}" * 32
        )
        for ind, cow_name in zip(saved, COATS, strict=True):
            register.provide(ind.sighting, Given(name=cow_name, by="agrigate"))
    identifier = TrackIdentifier(register)
    register.flush()

    # The register's thread is busy, so the first update of seen.json is still
    # waiting when the tracks are saved, by work that waits behind it.
    busy = Event()
    register.submit(lambda: busy.wait(30))
    for s in range(6):
        identifier.observe(
            SOURCE,
            observation(3, s, [(1, "87", PLACES[0]), (2, "15", PLACES[1])]),
        )
    busy.set()
    register.flush()

    seen = json.loads((register.directory / "seen.json").read_text())
    individuals = seen["cameras"][camera_id(SOURCE)]["individuals"]
    assert [individual["name"] for individual in individuals] == ["15", "87"]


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
    assert [c.name for c in decided[1].candidates] == ["C", "A"]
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


def test_individual_filters_non_positive_suggestions_and_decide_uses_beside_snapshot(
    tmp_path,
):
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

    # All-negative similarities yield zero suggestions (never negative margins).
    t_neg = tracking_module._Track("cow", t0, track_id=1)
    s_neg = crops_module.Sighting(
        "a" * 32, np.asarray([[0.0, 0.0, 1.0]], np.float32), False
    )
    t_given = tracking_module._Track("cow", t0, track_id=2)
    t_given.person = Given(name="A", by="person")
    s_given = crops_module.Sighting(
        "b" * 32, np.asarray([[0.0, 0.0, 1.0]], np.float32), False
    )
    decided = tracking_module._decide(
        {1: (t_neg, s_neg), 2: (t_given, s_given)},
        known,
        lambda _track, _s: np.asarray([-0.10, -0.50], np.float32),
        0.35,
        beside={1: frozenset(), 2: frozenset()},
    )
    assert decided[1].candidates == () and not decided[1].recognised
    assert decided[2].name == "A"
    assert len(decided[2].candidates) == 1
    assert np.isfinite(decided[2].candidates[0].score)

    # Passing an explicit `beside` snapshot isolates `_decide` from live `track.beside`.
    t1 = tracking_module._Track("cow", t0, track_id=1)
    t2 = tracking_module._Track("cow", t0, track_id=2)
    # Live track.beside is empty, while the snapshot says 1 and 2 co-occurred.
    snap = tracking_module._decide(
        {1: (t1, s_neg), 2: (t2, s_given)},
        known,
        lambda track, _s: (
            np.asarray([0.90, 0.10], np.float32)
            if track.id == 1
            else np.asarray([0.80, 0.10], np.float32)
        ),
        0.35,
        beside={1: frozenset({2}), 2: frozenset({1})},
    )
    assert snap[1].name == "A"
    assert snap[2].name is None and snap[2].candidates == ()
    reg.close()


def test_warm_similarities_batches_and_incrementally_scores_later_including_compaction(
    monkeypatch,
):
    rng = np.random.default_rng(101)
    dims = 12
    protos = rng.standard_normal((5, dims)).astype(np.float32)
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    named = [
        NamedSighting(
            f"s-{c}-{day}",
            f"c{c}",
            f"2026-10-0{day}",
            (v := protos[c] + 0.08 * rng.standard_normal((3, dims)).astype(np.float32))
            / np.linalg.norm(v, axis=1, keepdims=True),
        )
        for c in range(5)
        for day in (1, 2, 3)
    ]
    gallery = Gallery.of(named)
    assert gallery.adaptation is not None and np.any(gallery.bias != 0)

    t0 = datetime(2026, 10, 4, 12, 0, 0)
    monkeypatch.setattr(tracking_module, "LATER_MAX", 4)

    # Track 1 includes an unusable zero row to verify bias-scale linearity.
    v1 = np.vstack(
        [protos[0], np.zeros(dims, np.float32), protos[0] * 0.9 + protos[1] * 0.1]
    )
    v1[2] /= np.linalg.norm(v1[2])
    v2 = protos[2][None].copy()
    t1 = tracking_module._Track("cow", t0, track_id=1)
    t2 = tracking_module._Track("cow", t0, track_id=2)
    s1 = crops_module.Sighting("1" * 32, v1.astype(np.float32), False)
    s2 = crops_module.Sighting("2" * 32, v2.astype(np.float32), False)
    saved = {1: (t1, s1), 2: (t2, s2)}

    batch_sizes: list[list[int]] = []
    orig_batch = Gallery.similarities_batch

    def spy_batch(self, queries):
        batch_sizes.append([len(q) for q in queries])
        return orig_batch(self, queries)

    monkeypatch.setattr(Gallery, "similarities_batch", spy_batch)

    # First call batches both stale tracks into a single similarities_batch call.
    tracking_module._warm_similarities(saved, gallery)
    assert batch_sizes == [[3, 1]]
    assert t1.compared is not None and t2.compared is not None
    np.testing.assert_allclose(t1.compared[2], gallery.similarities(v1), atol=1e-6)
    np.testing.assert_allclose(t2.compared[2], gallery.similarities(v2), atol=1e-6)

    # Second call with no changes does zero work.
    tracking_module._warm_similarities(saved, gallery)
    assert len(batch_sizes) == 1

    # Appending 1 later vector to Track 1 and 2 to Track 2 sends only delta rows.
    for _ in range(1):
        lat = protos[0] + 0.05 * rng.standard_normal(dims).astype(np.float32)
        lat /= np.linalg.norm(lat)
        assert t1.later.add(lat, s1, [])
    for _ in range(2):
        lat = protos[2] + 0.05 * rng.standard_normal(dims).astype(np.float32)
        lat /= np.linalg.norm(lat)
        assert t2.later.add(lat, s2, [])

    tracking_module._warm_similarities(saved, gallery)
    assert batch_sizes[-1] == [1, 2]
    full_1 = np.concatenate([v1, np.stack(t1.later.vectors)])
    full_2 = np.concatenate([v2, np.stack(t2.later.vectors)])
    np.testing.assert_allclose(t1.compared[2], gallery.similarities(full_1), atol=1e-6)
    np.testing.assert_allclose(t2.compared[2], gallery.similarities(full_2), atol=1e-6)

    # Pushing Track 2 past LATER_MAX triggers compaction -> falls back to full query.
    for _ in range(3):
        lat = protos[2] + 0.05 * rng.standard_normal(dims).astype(np.float32)
        lat /= np.linalg.norm(lat)
        assert t2.later.add(lat, s2, [])
    assert t2.later.compactions == 1
    tracking_module._warm_similarities(saved, gallery)
    expected_len = len(v2) + len(t2.later.vectors)
    assert batch_sizes[-1] == [expected_len]
    full_2_compacted = np.concatenate([v2, np.stack(t2.later.vectors)])
    np.testing.assert_allclose(
        t2.compared[2], gallery.similarities(full_2_compacted), atol=1e-6
    )


def test_crops_under_skips_non_overlapping_and_matches_raster_reference():
    import cv2

    from aidetector.domain.models import BoundingBox

    target = BoundingBox(100, 100, 220, 200, "cow", 0.9, 1)
    far = BoundingBox(
        500,
        500,
        650,
        620,
        "cow",
        0.9,
        2,
        ((510, 510), (640, 510), (640, 610), (510, 610)),
    )
    touching = BoundingBox(220, 100, 300, 200, "cow", 0.9, 3)
    overlap_poly = BoundingBox(
        160,
        120,
        260,
        210,
        "cow",
        0.9,
        4,
        ((165, 125), (250, 125), (250, 205), (165, 205)),
    )

    assert crops_module.under(target, [target, far]) == 0.0
    # Compare against un-filtered full rasterization on mixed boxes.
    all_boxes = [target, far, touching, overlap_poly]
    got = crops_module.under(target, all_boxes)
    ref_area = np.zeros((100, 120), np.uint8)
    for other in all_boxes:
        if other is target:
            continue
        if other.outline:
            pts = np.asarray(other.outline, np.int32) - (target.x1, target.y1)
            cv2.drawContours(ref_area, [pts], -1, 1, cv2.FILLED)
        else:
            cv2.rectangle(
                ref_area,
                (other.x1 - target.x1, other.y1 - target.y1),
                (other.x2 - target.x1, other.y2 - target.y1),
                1,
                cv2.FILLED,
            )
    assert abs(got - float(ref_area.mean())) < 1e-9
