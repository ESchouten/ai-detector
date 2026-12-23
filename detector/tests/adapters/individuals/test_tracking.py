"""What a detector says of the individuals on its cameras."""

from dataclasses import replace
from datetime import datetime
from itertools import pairwise

import numpy as np

from aidetector.adapters.individuals.floors import Floors, Found
from aidetector.adapters.individuals.maps import Maps
from aidetector.adapters.individuals.tracking import InsideIdentifier, TrackIdentifier
from aidetector.adapters.media.images import encode_jpeg
from aidetector.application.ports import camera_id, source_key
from aidetector.configuration import CamerasConfig
from aidetector.domain.models import BoundingBox, DetectionEvent, Observation
from tests.adapters.individuals.helpers import (
    COATS,
    OTHER,
    PLACES,
    SOURCE,
    TURNED,
    at,
    called,
    content,
    event,
    herd,
    keep,
    picture,
    pictures,
    provided,
    record,
    register_of,
    saved,
    say,
    watch,
    who,
)
from tests.support import barn
from tests.support.individuals import cow

EVERYONE = [(track, coat, PLACES[track - 1]) for track, coat in enumerate(COATS, 1)]


def test_a_track_is_saved_once_it_was_seen_a_while_and_a_person_can_name_it(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 4, [(1, "412", PLACES[0])])
    assert identifier.identity(SOURCE, 1) is None
    assert saved(register) == set()

    watch(identifier, range(4, 6), [(1, "412", PLACES[0])])
    unnamed = who(identifier, 1)
    assert unnamed is not None
    assert (unnamed.track_id, unnamed.name, unnamed.candidates) == (1, None, ())
    kept = record(register, unnamed.sighting)
    assert (kept.seen, kept.camera, kept.crops) == (
        "2026-10-01T12:00:00",
        camera_id(SOURCE),
        4,
    )
    assert who(identifier, 2) is None

    # One name sets no threshold, but a person's word on her shows at once,
    # and the event she was in keeps her sighting.
    say(register, {unnamed.sighting: "412"})
    named = who(identifier, 1)
    assert named is not None
    assert (named.sighting, named.name) == (unnamed.sighting, "412")
    [individual] = identifier.identify(event(range(3), [(1, "412", PLACES[0])]))
    assert (individual.sighting, individual.name) == (unnamed.sighting, "412")


def test_tracks_seen_together_are_never_recognised_as_the_same_individual(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)

    # Seen apart, two cows with one coat are each taken for 412.
    watch(identifier, 6, [(1, "412", PLACES[0])])
    watch(identifier, range(8, 14), [(2, "412", PLACES[3])])
    assert [called(identifier, 1), called(identifier, 2)] == ["412", "412"]

    # As soon as they are in one picture, only one of them can be 412.
    both = [(1, "412", PLACES[0]), (2, "412", PLACES[3])]
    watch(identifier, range(14, 15), both)
    assert [called(identifier, 1), called(identifier, 2)].count("412") == 1

    # So it is in an event.
    twins = [(3, "412", PLACES[0]), (4, "412", PLACES[1])]
    watch(identifier, 6, twins, day=3)
    individuals = identifier.identify(event(range(6), twins, day=3))
    assert [individual.name for individual in individuals] == ["412", None]
    assert "412" not in [candidate.name for candidate in individuals[1].candidates]
    assert individuals[1].candidates == who(identifier, 4).candidates


def test_a_cow_with_two_numbers_for_a_moment_stays_one(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    # The tracker gives her a new number while the old one is still there.
    watch(identifier, range(6, 8), [(1, "412", PLACES[0]), (2, "412", PLACES[0])])
    watch(identifier, range(8, 16), [(2, "412", PLACES[0])])
    assert called(identifier, 2) == "412"


def test_only_tracked_boxes_of_the_configured_classes_large_enough_count(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    small, seen = (20, 40, 60, 80), PLACES[0]
    for cows, label in (
        ([(None, "412", seen)], "cow"),
        ([(1, "412", seen)], "person"),
        ([(2, "412", small)], "cow"),
    ):
        watch(identifier, 6, cows, label=label)
        assert identifier.identify(event(range(6), cows, label=label)) == ()
    assert saved(register) == set()


def test_whole_uncovered_pictures_are_chosen_before_larger_cut_off_ones(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    cut_off, whole = (0, 40, 150, 200), (100, 40, 160, 100)
    covered = [(1, "412", (100, 40, 220, 160)), (2, "233", (90, 30, 200, 150))]
    cows = [[(1, "412", cut_off)], covered, [(1, "412", whole)]]
    watch(identifier, 3, lambda second: cows[second])

    [individual, _] = identifier.identify(
        DetectionEvent(SOURCE, tuple(picture(s, cows[s]) for s in range(3)))
    )
    assert [shown.shape for shown in pictures(register, individual)] == [
        (60, 60, 3),
        (160, 150, 3),
        (120, 120, 3),
    ]


def test_a_track_coming_in_from_the_edge_waits_for_a_whole_picture(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    edge = (0, 40, 60, 100)
    watch(identifier, 6, [(1, "412", edge)])
    assert who(identifier, 1) is None
    watch(identifier, range(6, 7), [(1, "412", PLACES[0])])
    saved = who(identifier, 1)
    assert saved is not None and len(pictures(register, saved)) == 4

    # One that never shows whole is saved after a while all the same.
    watch(identifier, range(7, 23), [(2, "233", edge)])
    assert who(identifier, 2) is not None


def test_a_track_gone_before_it_settled_is_saved_with_what_was_seen(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 2, [(1, "412", PLACES[0])])
    watch(identifier, range(2, 12), [(2, "233", PLACES[1])])
    gone = who(identifier, 1)
    assert gone is not None and len(pictures(register, gone)) == 2


def test_pictures_stay_whole_and_the_model_sees_only_inside_the_outline(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    # The box holds two coats; the outline only the first.
    left = ((100, 40), (129, 40), (129, 99), (100, 99))
    cows = [(1, "412", PLACES[1], left)]

    def shown(second):
        seen = picture(second, cows)
        seen.image[40:100, 130:160] = COATS["233"]
        return seen

    for second in range(2):
        identifier.observe(SOURCE, shown(second))
    [individual] = identifier.identify(event(range(2), cows))

    # People see the neighbour too, with the outline of the one this is.
    kept = pictures(register, individual)[0]
    assert kept.shape == (60, 60, 3)
    # JPEG blurs the edge between the halves; their middles keep their colour.
    assert np.abs(kept[30, 10].astype(int) - COATS["412"]).max() < 12
    assert np.abs(kept[30, 50].astype(int) - COATS["233"]).max() < 12
    assert sorted(record(register, individual.sighting).outlines[0]) == [
        (0, 0),
        (0, 59),
        (29, 0),
        (29, 59),
    ]
    # The model saw the neighbour grey, also when it sees the pictures again.
    seen = shown(0).image[40:100, 100:160].copy()
    seen[:, 30:] = 127
    [vectors] = (register.sightings / individual.sighting).glob("vectors-*.npy")
    for _ in range(2):
        for vector in np.load(vectors):
            np.testing.assert_allclose(
                vector, register.model.embed([seen])[0], atol=0.02
            )
        vectors.unlink()
        say(register, {individual.sighting: "412"})
        register.known(latest=True)


def mounting(seconds, box, source=SOURCE):
    """An event of a detector that follows no individuals and analyses the
    camera at twice the size: one box, no tracks."""
    return DetectionEvent(
        source,
        tuple(
            Observation(
                at(second),
                np.full((480, 640, 3), 128, np.uint8),
                {"mounting": 0.9},
                (BoundingBox(*(2 * side for side in box), "mounting", 0.9),),
            )
            for second in seconds
        ),
    )


def test_an_event_of_a_detector_that_follows_none_names_the_tracks_in_its_boxes(
    tmp_path,
):
    register = register_of(tmp_path)
    follower = TrackIdentifier(register)
    watch(follower, 6, EVERYONE)
    identifier = InsideIdentifier({SOURCE: follower})

    # Around the first two cows and a third of the next one.
    around = (20, 40, 200, 100)
    individuals = identifier.identify(mounting(range(2, 5), around))
    assert [individual.track_id for individual in individuals] == [1, 2]
    # Where each was during the event and a second around it, whatever size
    # the event's pictures are.
    assert [individual.places for individual in individuals] == [
        tuple((at(second), place) for second in range(1, 6))
        for place in (
            (20 / 320, 40 / 240, 80 / 320, 100 / 240),
            (100 / 320, 40 / 240, 160 / 320, 100 / 240),
        )
    ]
    for individual in individuals:
        assert who(follower, individual.track_id).sighting == individual.sighting

    # Nobody when the cows were not there then, or on a camera nobody follows.
    assert identifier.identify(mounting(range(30, 33), around)) == ()
    assert identifier.identify(mounting(range(2, 5), around, OTHER)) == ()


def test_a_long_event_names_a_track_that_was_inside_for_a_part_of_it(tmp_path):
    follower = TrackIdentifier(register_of(tmp_path))
    # The tracker follows the first cow under a new number after 4 seconds; the
    # third stands beside the box all the time and the fourth walks through it.
    watch(
        follower,
        20,
        lambda second: [
            (5 if second >= 4 else 1, "412", PLACES[0]),
            (2, "233", PLACES[1]),
            (3, "87", PLACES[2]),
            (4, "15", PLACES[0] if second in (10, 11) else PLACES[3]),
        ],
    )
    individuals = InsideIdentifier({SOURCE: follower}).identify(
        mounting(range(20), (20, 40, 200, 100))
    )
    assert [individual.track_id for individual in individuals] == [2, 5, 1]


def test_an_events_compressed_and_unscored_frames(tmp_path):
    """An event keeps every frame but its best compressed, and frames from
    before it began, which count for nobody."""
    follower = TrackIdentifier(register_of(tmp_path))
    watch(follower, 6, EVERYONE)
    before = replace(picture(1, EVERYONE), confidence={})
    seen = event(range(2, 5), EVERYONE[:2])
    compressed = tuple(
        item if item is seen.best else item.with_encoded_image(encode_jpeg(item.image))
        for item in seen.observations
    )
    individuals = follower.identify(DetectionEvent(SOURCE, (before, *compressed)))
    assert [individual.track_id for individual in individuals] == [1, 2]


def test_a_track_is_recognised_by_every_side_it_shows(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    # At first she shows a side that hardly tells who she is.
    watch(identifier, 6, [(1, (0, 80, 255), PLACES[0])])
    assert called(identifier, 1) is None

    # As she turns, what more is seen of her says it.
    watch(identifier, range(6, 40), [(1, "412", PLACES[0])])
    assert called(identifier, 1) == "412"


def test_a_number_that_moves_to_a_lost_neighbour_takes_her_name(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    watch(identifier, 8, [(1, "412", PLACES[0]), (2, "233", PLACES[1])])
    assert [called(identifier, 1), called(identifier, 2)] == ["412", "233"]

    # The tracker loses her neighbour, and goes on with that one under number 1.
    watch(identifier, range(8, 11), [(1, "233", PLACES[1])])
    assert called(identifier, 1) == "412"
    watch(identifier, range(11, 20), [(1, "233", PLACES[1])])
    assert called(identifier, 1) == "233"

    # An event from before that shows who had the number then.
    [before] = identifier.identify(event(range(6), [(1, "412", PLACES[0])]))
    [after] = identifier.identify(event(range(15, 20), [(1, "233", PLACES[1])]))
    assert [before.name, after.name] == ["412", "233"]


def test_a_lost_neighbours_number_that_comes_back_is_on_the_first(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    watch(identifier, 8, [(1, "412", PLACES[0]), (2, "233", PLACES[1])])
    watch(identifier, range(8, 16), [(1, "233", PLACES[1])])
    watch(identifier, range(16, 19), [(1, "233", PLACES[1]), (2, "412", PLACES[0])])
    assert [called(identifier, 1), called(identifier, 2)] == ["233", "412"]


def test_the_first_is_known_again_beside_the_number_that_moved(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    watch(identifier, 8, [(1, "412", PLACES[0]), (2, "233", PLACES[1])])
    # She goes on under a new number, beside the one that was hers.
    after = [(1, "233", PLACES[1]), (3, "412", PLACES[0])]
    watch(identifier, range(8, 20), after)
    assert [called(identifier, 1), called(identifier, 3)] == ["233", "412"]


def test_a_number_can_move_again(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    cows = [(1, "412", PLACES[0]), (2, "233", PLACES[1]), (3, "87", PLACES[2])]
    watch(identifier, 8, cows)
    # Her neighbours are lost one after the other, and it goes to each.
    watch(identifier, range(8, 20), [(1, "233", PLACES[1])])
    assert called(identifier, 1) == "233"
    watch(identifier, range(20, 32), [(1, "87", PLACES[2])])
    assert called(identifier, 1) == "87"


def test_two_numbers_that_change_places_change_names(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    watch(identifier, 8, [(1, "412", PLACES[0]), (2, "233", PLACES[1])])
    watch(identifier, range(8, 20), [(1, "233", PLACES[1]), (2, "412", PLACES[0])])
    assert [called(identifier, 1), called(identifier, 2)] == ["233", "412"]


def test_a_neighbour_that_is_still_there_keeps_her_name_to_herself(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    watch(identifier, 8, [(1, "412", PLACES[0]), (2, "233", PLACES[1])])
    # Lying side by side, the box of one shows mostly the other.
    watch(identifier, range(8, 30), [(1, "233", PLACES[0]), (2, "233", PLACES[1])])
    assert [called(identifier, 1), called(identifier, 2)] == ["412", "233"]


def test_looks_at_a_track_stay_spread_over_all_its_time(tmp_path, monkeypatch):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    looked = []
    same = register.same
    monkeypatch.setattr(
        register, "same", lambda shown: looked.append(len(shown)) or same(shown)
    )
    watch(identifier, 60, [(1, "412", PLACES[0])])
    # Four pictures at first, then one every two seconds.
    assert looked == [4] + 27 * [1]
    # After ten minutes a look every twenty seconds is enough.
    watch(identifier, range(60, 600, 5), [(1, "412", PLACES[0])])
    looked.clear()
    watch(identifier, range(600, 700, 5), [(1, "412", PLACES[0])])
    assert len(looked) == 4


def test_a_track_recognised_before_keeps_its_name_while_it_hardly_changes(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    # A look of 412 that is just not alike enough to be recognised by.
    faint = (0, 34, 255)
    watch(identifier, 6, [(1, faint, PLACES[0])])
    seen = who(identifier, 1)
    threshold = register.known().colour.threshold
    assert seen is not None and threshold is not None
    assert seen.name is None and seen.candidates[0].name == "412"
    assert threshold - 0.04 < seen.candidates[0].score < threshold

    # One that was recognised stays so when she shows that.
    watch(identifier, range(100, 106), [(2, "412", PLACES[0])])
    assert called(identifier, 2) == "412"
    watch(identifier, range(106, 200), [(2, faint, PLACES[0])])
    held = who(identifier, 2)
    assert held is not None and held.candidates[0].score < threshold
    assert held.name == "412"


def test_a_track_in_infrared_light_is_compared_in_grey(tmp_path):
    register = register_of(tmp_path)
    # In grey the coats differ by how bright they are, as cows do by day.
    for day in (20, 21):
        for name, bright in ("412", 40), ("233", 120), ("87", 250):
            keep(register, name, 3 * (bright,), datetime(2026, 9, day, 12))
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, (90, 90, 90), PLACES[0])], infrared=True)
    seen = who(identifier, 1)
    assert seen is not None
    assert record(register, seen.sighting).monochrome
    known = register.known()
    assert known.infrared is not None
    # Brightness is no direction in colour, so only in grey is it anybody.
    assert known.infrared.gallery.names == ("233", "412", "87")


def test_who_is_on_a_camera_is_written_for_the_web_application(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register)
    cows = [
        (1, "87", PLACES[0]),
        (2, "15", PLACES[1]),
        (3, (200, 220, 240), PLACES[2]),
    ]
    watch(identifier, 11, cows)
    camera = camera_id(SOURCE)
    seen = content(register, "seen.json")
    assert (seen["version"], seen["threshold"] is not None) == (1, True)
    here = seen["cameras"][camera]
    assert (here["names"], here["unnamed"]) == (["15", "87"], 1)
    assert set(seen["last"]) == {"15", "87"}
    assert seen["last"]["15"]["camera"] == camera

    # Once they are gone nobody is there, and where they were seen last stays,
    # as long as a sighting has the name.
    watch(identifier, [40], [])
    seen = content(register, "seen.json")
    assert seen["cameras"][camera] == {
        "updated": "2026-10-01T12:00:40",
        "names": [],
        "unnamed": 0,
    }
    assert set(seen["last"]) == {"15", "87"}
    register.withdraw([one for one, name in provided(register).items() if name == "87"])
    watch(identifier, [80], [])
    assert set(content(register, "seen.json")["last"]) == {"15"}


def test_a_number_used_again_after_a_while_is_another_individual(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    first = who(identifier, 1)
    say(register, {first.sighting: "412"})
    assert called(identifier, 1) == "412"

    watch(identifier, range(30, 36), [(1, "233", PLACES[0])])
    second = who(identifier, 1)
    assert (second.name, second.sighting != first.sighting) == (None, True)
    # An event has the one of its own time.
    [before] = identifier.identify(event(range(3), [(1, "412", PLACES[0])]))
    assert before.sighting == first.sighting


def lost(identifier, coat, place, seconds=range(8, 14), day=1):
    """A red cow is lost after 6 seconds where she stands in the first place;
    then the tracker follows another number."""
    watch(identifier, 6, [(1, "412", PLACES[0])], day=day)
    watch(identifier, seconds, [(2, coat, place)], day=day)
    return who(identifier, 1), who(identifier, 2)


def test_a_new_track_where_one_was_lost_is_the_same_individual(tmp_path):
    register = register_of(tmp_path)
    before, after = lost(TrackIdentifier(register), TURNED, PLACES[0])
    assert before.sighting != after.sighting
    # What a person says of either sighting holds for both.
    for sighting in before.sighting, after.sighting:
        say(register, {sighting: "412"})
        identifier = TrackIdentifier(register_of(tmp_path / sighting))
        before, after = lost(identifier, TURNED, PLACES[0])
        say(identifier.register, {before.sighting: "412"})
        assert [called(identifier, 1), called(identifier, 2)] == ["412", "412"]


def test_a_new_track_that_may_be_another_is_not_taken_for_the_one_lost(tmp_path):
    x1, y1, x2, y2 = PLACES[0]
    for number, (coat, place, seconds) in enumerate(
        (
            # One that does not look like her, or only somewhat; one further
            # away; one long after; one that comes in from the edge.
            ("233", PLACES[0], range(8, 14)),
            ((0, 200, 255), PLACES[0], range(8, 14)),
            ("412", PLACES[2], range(8, 14)),
            ("412", PLACES[0], range(100, 106)),
            ("412", (0, y1, x2 - x1, y2), range(8, 30)),
        )
    ):
        register = register_of(tmp_path / str(number))
        identifier = TrackIdentifier(register)
        before, after = lost(identifier, coat, place, seconds)
        say(register, {before.sighting: "412"})
        assert [called(identifier, 1), called(identifier, 2)] == ["412", None]


def test_of_two_that_look_like_the_one_lost_neither_is_taken_for_her(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    x1, y1, x2, y2 = PLACES[0]
    watch(identifier, 6, [(1, "412", (x1 + 10, y1, x2 + 10, y2))])
    beside = [(2, "412", PLACES[0]), (3, "412", (x2 + 2, y1, x2 + 62, y2))]
    watch(identifier, range(8, 14), beside)
    say(register, {who(identifier, 1).sighting: "412"})
    assert [called(identifier, track) for track in (1, 2, 3)] == ["412", None, None]


def test_one_that_comes_back_beside_the_one_taken_for_it_is_another(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    first, second = lost(identifier, "412", PLACES[0])
    say(register, {first.sighting: "412"})
    assert [called(identifier, 1), called(identifier, 2)] == ["412", "412"]
    # The tracker finds the first again, beside the other.
    both = [(1, "412", PLACES[1]), (2, "412", PLACES[0])]
    watch(identifier, range(14, 25), both)
    assert [called(identifier, 1), called(identifier, 2)] == ["412", None]
    say(register, {first.sighting: "412", second.sighting: "87"})
    assert [called(identifier, 1), called(identifier, 2)] == ["412", "87"]


def test_what_was_said_of_the_other_goes_with_it_when_the_first_comes_back(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    _, second = lost(identifier, "412", PLACES[0])
    say(register, {second.sighting: "87"})
    assert [called(identifier, 1), called(identifier, 2)] == ["87", "87"]
    both = [(1, "412", PLACES[1]), (2, "412", PLACES[0])]
    watch(identifier, range(14, 25), both)
    assert [called(identifier, 1), called(identifier, 2)] == [None, "87"]


def test_without_a_model_that_recognises_a_new_track_is_nobody_known(tmp_path):
    register = register_of(tmp_path, recognising=False)
    identifier = TrackIdentifier(register)
    before, _ = lost(identifier, "412", PLACES[0])
    say(register, {before.sighting: "412"})
    named = who(identifier, 1)
    assert (named.name, [one.name for one in named.candidates]) == ("412", ["412"])
    assert called(identifier, 2) is None
    assert not list(register.sightings.glob("*/*.npy"))


# On two cameras


THIRD = "rtsp://camera.invalid/third"


# A floor that lies in the same places in both pictures.
SAME = [1.0, 0, 0, 0, 1, 0, 0, 0, 1] * 2


def floor(*cameras):
    """Of each two cameras next to each other, that they see one floor."""
    floors = {
        source_key(a): {source_key(b): SAME} for a, b in pairwise(sorted(cameras))
    }
    return Floors(CamerasConfig(**cow()["cameras"]), cameras, floors)


def walk(identifier, seconds, cows, cameras=(SOURCE, OTHER)):
    """The same cows walk past in front of every camera, a step a second."""
    for second in seconds:
        left = 100 + 16 * (second - seconds[0])
        for camera in cameras:
            shown = [
                (track, coat, (left, 40, left + 60, 100))
                for track, coat in cows[camera]
            ]
            identifier.observe(camera, picture(second, shown))
            identifier.register.flush()


def test_one_that_walks_past_two_cameras_is_one_individual(tmp_path):
    register = register_of(tmp_path)
    herd(register)
    identifier = TrackIdentifier(register, floors=floor(SOURCE, OTHER))
    # What the other camera sees of her is not enough to say who she is.
    cows = {SOURCE: [(1, "412")], OTHER: [(1, (0, 50, 255))]}
    for camera, [(track, coat)] in cows.items():
        watch(identifier, 5, [(track, coat, PLACES[1])], camera)
    assert called(identifier, 1) == "412"
    assert called(identifier, 1, OTHER) is None

    walk(identifier, range(5, 14), cows)
    assert called(identifier, 1) == called(identifier, 1, OTHER) == "412"


def test_a_floor_that_is_found_is_used_and_kept_for_the_next_run(tmp_path, monkeypatch):
    register = register_of(tmp_path, recognising=False)
    floors = Floors(CamerasConfig(**cow()["cameras"]), (SOURCE, OTHER), {})
    sources = OTHER, SOURCE
    looks = {None: np.zeros(4)}
    found = Found(np.reshape(SAME, (2, 3, 3)), (looks, looks), 0, 1, np.empty((0, 6)))
    due = iter([(sources, lambda: found)])
    monkeypatch.setattr(floors, "due", lambda: next(due, None))
    identifier = TrackIdentifier(register, floors=floors)
    for camera in sources:
        watch(identifier, 5, [(1, "412", PLACES[1])], camera)
    assert register.floors() == {source_key(OTHER): {source_key(SOURCE): SAME}}
    walk(identifier, range(5, 14), dict.fromkeys(sources, [(1, "412")]))
    say(register, {who(identifier, 1).sighting: "412"})
    assert called(identifier, 1, OTHER) == "412"


def test_a_floor_that_is_found_is_drawn_for_the_web_application(tmp_path, monkeypatch):
    register = register_of(tmp_path)
    rules = CamerasConfig(**cow()["cameras"])
    floors = Floors(rules, (SOURCE, OTHER), {})
    sources = OTHER, SOURCE
    looks = {None: np.zeros(4)}
    met = barn.met_on(
        barn.camera(tilt=35, x=-1, y=-1, turn=35),
        barn.camera(tilt=30, x=15, turn=145),
        barn.standing(300),
    )
    found = Found(np.reshape(SAME, (2, 3, 3)), (looks, looks), 0, 1, met)
    due = iter([None] * 15 + [(sources, lambda: found)])
    monkeypatch.setattr(floors, "due", lambda: next(due, None))
    identifier = TrackIdentifier(register, floors=floors, maps=Maps(rules, []))
    for source in sources:
        watch(identifier, 8, [(1, "412", PLACES[1])], source)
    [(drawn, picture)] = register.maps()
    assert drawn.cameras.keys() == set(map(source_key, sources))
    assert picture is not None


def test_what_is_said_of_one_on_one_camera_holds_on_the_others(tmp_path):
    register = register_of(tmp_path, recognising=False)
    cameras = OTHER, SOURCE, THIRD
    identifier = TrackIdentifier(register, floors=floor(*cameras))
    for camera in cameras:
        watch(identifier, 5, [(1, "412", PLACES[1])], camera)
    walk(identifier, range(5, 14), dict.fromkeys(cameras, [(1, "412")]), cameras)
    _, second, third = (who(identifier, 1, camera) for camera in cameras)

    def names():
        return [called(identifier, 1, camera) for camera in cameras]

    say(register, {second.sighting: "412"})
    assert names() == ["412", "412", "412"]
    # Whom a person calls otherwise is another.
    say(register, {second.sighting: "412", third.sighting: "87"})
    assert names()[1:] == ["412", "87"]
    say(register, {})
    assert names() == [None, None, None]
