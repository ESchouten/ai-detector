"""What a name does that someone gave a track: a robot that let it out, a
reader of its tag, or a person."""

import json

import cv2
import numpy as np

from aidetector.adapters.individuals import tracking as tracking_module
from aidetector.adapters.individuals.exits import ExitFinder
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.tracking import TrackIdentifier
from aidetector.configuration.individuals import DepartureConfig, FindingConfig
from aidetector.contract.individuals import Finding, ReadsFile
from tests.adapters.individuals.helpers import (
    FADED,
    OTHER,
    PLACES,
    SOURCE,
    TURNED,
    at,
    called,
    content,
    event,
    picture,
    provided,
    record,
    records,
    register_of,
    saved,
    say,
    watch,
    who,
)
from tests.support.individuals import cow

DEPARTURE = DepartureConfig(**cow()["places"]["departure"])
# A robot's exit, inside PLACES[0].
EXIT = (0.14, 0.29)


class Robot:
    """A robot that lets out whom it is told, when it is told."""

    name = "robot"

    def __init__(self, *outs):
        # What it said, as when in the first day, who and what for.
        self.outs = [(at(second), name, kind) for second, name, kind in outs]

    def lets_out(self, second, name, kind="visit_ended"):
        self.outs.append((at(second), name, kind))

    def named(self, place, after, until):
        return None

    def serving(self, place, at):
        return False

    def left(self, place, after):
        return [out for out in self.outs if out[0] > after]

    def identified(self, place, after):
        return None


def at_robot(register, robot, **others):
    place = ProviderPlace("Robot 1", robot, DEPARTURE, EXIT)
    return TrackIdentifier(register, {SOURCE: [place]}, **others)


def leave(identifier, start, name, track, *coats, box=PLACES[1], beside=()):
    """The robot lets a cow out, who is seen over its exit a moment later and
    then a second with each of `coats` in `box`; then nobody is seen for a
    while."""
    [place] = identifier._places[SOURCE]
    place.provider.lets_out(start, name)
    cows = [[(track, coats[0], PLACES[0])]]
    cows += [[(track, coat, box), *beside] for coat in coats]
    cows += 12 * [[]]
    watch(
        identifier,
        range(start + 1, start + 1 + len(cows)),
        lambda second: cows[second - start - 1],
    )


def test_a_track_that_leaves_a_robot_has_the_name_and_its_pictures_are_kept(tmp_path):
    register = register_of(tmp_path)
    robot = Robot((4, "412", "visit_ended"))
    identifier = at_robot(register, robot)
    # She comes out, and shows her other side two seconds later.
    watch(identifier, [0], [])
    watch(identifier, range(5, 7), [(1, "412", PLACES[0])])
    watch(identifier, range(7, 11), [(1, "412", PLACES[1])])
    watch(identifier, range(11, 15), [(1, TURNED, PLACES[1])])
    live = who(identifier, 1)
    assert live is not None
    assert (live.name, live.recognised) == ("412", True)
    [individual] = identifier.identify(event(range(5, 15), [(1, "412", PLACES[1])]))
    assert (individual.name, individual.sighting) == ("412", live.sighting)

    # Once she is gone, her two sides are kept under it, each once.
    watch(identifier, range(15, 27), [])
    [(sighting, name)] = provided(register).items()
    kept = record(register, sighting)
    assert (name, kept.track, kept.crops) == ("412", 1, 2)
    assert sighting != live.sighting
    assert register.known(latest=True).colour.gallery.names == ("412",)
    # And the web application reads that the one let out got her name.
    assert content(register, "places.json")["places"] == {
        SOURCE: {"Robot 1": {"left": 1, "named": 1}}
    }


def test_what_a_place_counts_to_find_its_exit_is_kept_for_the_next_run(tmp_path):
    register = register_of(tmp_path)
    assert register.findings() == {}
    robot = Robot((10, "412", "visit_ended"))
    robot.identified = lambda place, after: at(12) if after < at(12) else None
    finder = ExitFinder(
        "Robot 1",
        robot,
        FindingConfig(**cow()["places"]["finding"]),
        DEPARTURE.early_max,
    )
    place = ProviderPlace("Robot 1", robot, DEPARTURE, None, finder)
    # She is first seen a second after the place let her out. What the place
    # counted is kept once it cannot say any more about her.
    watch(
        TrackIdentifier(register, {SOURCE: [place]}),
        45,
        lambda second: [(1, "412", PLACES[1])] if second > 10 else [],
    )
    kept = register.findings()[SOURCE]["Robot 1"]
    # The cell she was first seen in and the eight around it.
    assert [len(let_out.hits) for let_out in kept.let_outs] == [9]
    assert kept.exit is None

    # Only that place's is written, over the file as it is: a person may
    # have had another place's taken out to have it found again.
    register.keep_finding(SOURCE, "Robot 2", Finding(exit=(0.5, 0.4)))
    file = content(register, "exits.json")
    del file["exits"][SOURCE]["Robot 1"]
    (register.directory / "exits.json").write_text(json.dumps(file))
    register.keep_finding(OTHER, "Robot 1", kept)
    findings = register.findings()
    assert {source: list(places) for source, places in findings.items()} == {
        SOURCE: ["Robot 2"],
        OTHER: ["Robot 1"],
    }
    # A file that is not understood is counted anew.
    (register.directory / "exits.json").write_text("{")
    assert register.findings() == {}


def test_a_picture_is_kept_when_it_is_unlike_all_kept_under_the_name(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot())

    def crops(by="robot"):
        return [kept.crops for kept in records(register, by)]

    # However long she looks the same, one picture says it all, and a new
    # look after that is kept.
    leave(identifier, 0, "412", 1, *30 * ["412"], TURNED, TURNED)
    assert crops() == [2]
    # Another time she shows nothing new, so nothing more is kept of her.
    leave(identifier, 100, "412", 2, "412", "412", "412", TURNED)
    assert crops() == [2]
    # Then another look, once.
    leave(identifier, 200, "412", 3, *4 * ["87"])
    leave(identifier, 300, "412", 4, *4 * ["87"])
    assert crops() == [2, 1]
    # What is kept under another name does not count.
    leave(identifier, 400, "15", 5, *4 * ["412"])
    assert list(provided(register).values()) == ["412", "412", "15"]


def test_no_pictures_are_kept_once_a_track_goes_on_with_another(tmp_path, caplog):
    caplog.set_level("INFO")
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot())
    # Blue looks like nothing she showed before; her other side would.
    leave(identifier, 0, "412", 1, *3 * ["412"], *2 * ["87"], *2 * [TURNED])
    [kept] = records(register)
    assert kept.crops == 1
    assert "The track of 412 went on with another individual" in caplog.text


def test_no_picture_is_kept_of_one_that_is_partly_under_another(tmp_path, caplog):
    caplog.set_level("INFO")
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot())
    x1, y1, x2, y2 = PLACES[1]
    over = (x1 + 20, y1, x2 + 20, y2)
    leave(identifier, 0, "412", 1, *6 * ["412"], beside=[(9, "87", over)])
    assert provided(register) == {}
    assert "times without one: 4 partly under another" in caplog.text

    # By the outline of the other and not by its box, of which hers holds as
    # much here.
    left = ((x2 + 10, y1), (x2 + 20, y1), (x2 + 20, y2), (x2 + 10, y2))
    leave(identifier, 100, "412", 2, *6 * ["412"], beside=[(9, "87", over, left)])
    assert [kept.crops for kept in records(register)] == [1]


def test_the_likeness_model_says_which_pictures_differ_and_the_other_who_it_is(
    tmp_path,
):
    looks = ["412", "412", "412", "233", "233", "233"]

    def crops(folder, **model):
        register = register_of(tmp_path / folder, **model)
        leave(at_robot(register, Robot()), 0, "412", 1, *looks)
        return [kept.crops for kept in records(register)]

    # Without a model that recognises, the likeness model says that it is
    # another individual, and her pictures end there.
    assert crops("likeness", recognising=False) == [1]
    # One that finds the two looks alike says it is her: the new one is kept.
    own = {"mean": "0,0,0", "std": "1,1,1"}
    leave_alike = ["412", "412", "412", "15", "15", "15"]
    looks[:] = leave_alike
    assert crops("recognising", metadata=own) == [2]


def test_the_likeness_model_sees_a_picture_in_a_grey_square(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot())
    x1, y1, x2, y2 = PLACES[1]
    wide = (x1, y1, x2 + 60, y2)
    leave(identifier, 0, "412", 1, *3 * ["412"], box=wide)
    leave(identifier, 100, "412", 2, *3 * ["412"], box=wide)
    [kept] = records(register)
    folder = register.sightings / kept.id
    stored = np.load(folder / f"likeness-{register.likeness.key}.npy")

    shown = cv2.imread(str(folder / "crop-1.jpg"))
    assert shown.shape == (60, 120, 3)
    square = np.full((120, 120, 3), 127, np.uint8)
    square[30:90] = shown
    np.testing.assert_allclose(stored, register.likeness.embed([square]), atol=1e-2)
    assert not np.allclose(stored, register.likeness.embed([shown]), atol=5e-2)


def test_what_is_known_of_a_track_still_followed_is_kept_at_the_end(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(identifier, range(1, 3), [(1, "412", PLACES[0])])
    watch(identifier, range(3, 8), [(1, "412", PLACES[1])])
    assert provided(register) == {}
    identifier.close()
    register.close()
    assert [kept.crops for kept in records(register)] == [1]


def test_the_name_and_its_pictures_go_on_with_a_track_that_goes_on(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(identifier, range(1, 4), [(1, "412", PLACES[0])])
    watch(identifier, range(4, 9), [(1, "412", PLACES[1])])
    # The tracker loses her, and follows her under another number.
    watch(identifier, range(9, 20), [(2, TURNED, PLACES[1])])
    assert [called(identifier, 1), called(identifier, 2)] == ["412", "412"]
    watch(identifier, range(20, 32), [])
    assert [(kept.track, kept.crops) for kept in records(register)] == [(1, 1), (2, 1)]


def test_nothing_is_kept_of_one_that_was_taken_for_another(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(identifier, range(1, 4), [(1, "412", PLACES[0])])
    watch(identifier, range(4, 9), [(1, "412", PLACES[1])])
    # The tracker loses her, and another that looks like her goes by her name
    # until she is seen beside it again for a while.
    watch(identifier, range(9, 15), [(2, TURNED, PLACES[1])])
    assert called(identifier, 2) == "412"
    both = [(1, "412", PLACES[2]), (2, TURNED, PLACES[1])]
    watch(identifier, range(15, 26), both)
    assert [called(identifier, 1), called(identifier, 2)] == ["412", None]
    watch(identifier, range(26, 38), [])
    assert [kept.track for kept in records(register)] == [1]


def test_one_first_seen_over_a_robots_exit_is_nobody_that_was_lost(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot((0, "412", "visit_ended")))
    x1, y1, x2, y2 = PLACES[0]
    beside = (x1 + 30, y1, x2 + 30, y2)
    watch(identifier, range(1, 4), [(1, "412", PLACES[0])])
    watch(identifier, range(4, 9), [(1, "412", beside)])
    # The next to come out looks much like her.
    watch(identifier, range(9, 16), [(2, "412", PLACES[0])])
    assert [called(identifier, 1), called(identifier, 2)] == ["412", None]


def test_a_robot_that_refuses_a_cow_again_takes_back_her_first_name(tmp_path):
    register = register_of(tmp_path)
    robot = Robot((0, "412", "refused"))
    identifier = at_robot(register, robot)
    # She shows behind the gate, and the tracker follows her under two numbers.
    watch(identifier, range(1, 4), [(1, "412", PLACES[0])])
    watch(identifier, range(4, 9), [(1, "412", PLACES[1])])
    watch(identifier, range(9, 16), [(2, TURNED, PLACES[1])])
    watch(identifier, range(16, 28), [])
    first, second = provided(register)
    assert called(identifier, 2) == "412"

    # A person has named one of them since.
    say(register, {second: "412"})
    robot.lets_out(40, "412", "refused")
    watch(identifier, [41], [])
    assert first not in saved(register)
    assert (second in saved(register), provided(register)) == (True, {})
    assert called(identifier, 1) is None


def test_a_track_a_person_names_is_followed_like_one_a_robot_named(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    live = who(identifier, 1)
    say(register, {live.sighting: "412"})
    assert called(identifier, 1) == "412"
    watch(identifier, range(6, 12), [(1, FADED, PLACES[0])])
    watch(identifier, range(12, 24), [])
    [(sighting, name)] = provided(register, "person").items()
    assert (name, record(register, sighting).crops) == ("412", 1)
    assert sighting != live.sighting

    # Named otherwise, what was kept under the first name loses it.
    say(register, {live.sighting: "87"})
    assert called(identifier, 1) == "87"
    register.flush()
    assert provided(register, "person") == {}


def test_what_is_kept_after_a_yes_sets_no_threshold_either(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    live = who(identifier, 1)
    say(register, {live.sighting: "412"}, confirmed=[live.sighting])
    who(identifier, 1)
    watch(identifier, range(6, 12), [(1, FADED, PLACES[0])])
    watch(identifier, range(12, 24), [])
    [follow_up] = provided(register, "person")
    names = content(register, "provided.json")["names"]
    assert names[follow_up] == {"name": "412", "by": "person", "confirmed": True}
    assert register.names(latest=True).confirmed == {live.sighting, follow_up}


def test_a_persons_word_stands_above_a_robots(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(identifier, range(1, 4), [(1, "412", PLACES[0])])
    watch(identifier, range(4, 10), [(1, "412", PLACES[1])])
    watch(identifier, range(10, 21), [])
    live = who(identifier, 1)
    [kept] = provided(register)

    # What was kept under the robot's name goes with it.
    say(register, {live.sighting: "87"})
    assert called(identifier, 1) == "87"
    register.flush()
    assert (provided(register), kept in saved(register)) == ({}, True)


def test_a_robots_name_that_a_person_takes_off_is_taken_off_the_track_too(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(identifier, range(1, 4), [(1, "412", PLACES[0])])
    watch(identifier, range(4, 10), [(1, "412", PLACES[1])])
    watch(identifier, range(10, 21), [])
    [kept] = provided(register)
    say(register, unnamed=[kept])
    assert called(identifier, 1) is None


def test_two_tracks_a_person_calls_differently_are_two_individuals(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    watch(identifier, range(7, 14), [(2, TURNED, PLACES[0])])
    first, second = who(identifier, 1).sighting, who(identifier, 2).sighting
    say(register, {first: "412"})
    assert called(identifier, 2) == "412"
    say(register, {first: "412", second: "87"})
    assert [called(identifier, 1), called(identifier, 2)] == ["412", "87"]
    say(register, {second: "87"})
    assert [called(identifier, 1), called(identifier, 2)] == [None, "87"]


# Reading the name an individual carries

WHITE, GREY = (255, 255, 255), (190, 190, 190)
# A cow, with the number on her tag in the corner of her box.
COW, TAG = (60, 40, 260, 200), (70, 50, 130, 70)


def tagged(identifier, seconds, colour=WHITE, tag=TAG, outline=None, beside=()):
    """Observe a cow with a tag once a second, letting the models finish."""
    x1, y1, x2, y2 = tag
    around = () if outline is None else (outline,)
    for second in seconds:
        seen = picture(second, [(1, "412", COW, *around), *beside])
        seen.image[y1:y2, x1:x2] = colour
        identifier.observe(SOURCE, seen)
        identifier.register.flush()


def read(register, individual, reader="ear-tag"):
    """What a reader kept for a sighting, with its pictures by what follows
    `read-<reader>-` in their names."""
    folder = register.sightings / individual.sighting
    try:
        reads = ReadsFile.model_validate_json((folder / "reads.json").read_text())
    except FileNotFoundError:
        return None, []
    start = f"read-{reader}-"
    pictures = sorted(path.name[len(start) :] for path in folder.glob(f"{start}*"))
    return reads.readers[reader], pictures


def test_the_number_on_a_tracks_tag_is_its_name_once_two_pictures_agree(tmp_path):
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    # Saved after 4 seconds, and her tag read on the next picture.
    tagged(identifier, range(6))
    once = who(identifier, 1)
    assert once is not None and once.name is None
    kept, shown = read(register, once)
    assert (kept.name, kept.box, shown) == (None, None, ["1.jpg"])
    assert [(crop.read, crop.confidence > 0.9) for crop in kept.crops] == [
        ("5359", True)
    ]

    # Two seconds on it is read again, and is her name, with the picture it
    # was read from: her box, in which `box` is the word.
    tagged(identifier, range(6, 8))
    twice = who(identifier, 1)
    assert twice is not None
    assert (twice.name, twice.recognised) == ("5359", True)
    kept, shown = read(register, twice)
    assert shown == ["1.jpg", "2.jpg", "found.jpg", "picture.jpg"]
    assert (kept.name, kept.box) == ("5359", (7, 7, 85, 33))
    folder = register.sightings / twice.sighting
    assert cv2.imread(str(folder / "read-ear-tag-picture.jpg")).shape[:2] == (160, 200)
    word = cv2.imread(str(folder / "read-ear-tag-found.jpg"))
    assert word.shape[:2] == (48, 144)
    assert word[24, 61].min() > 240
    # The sighting it was read from is kept under it, as read from her tag.
    assert provided(register, "ear-tag") == {twice.sighting: "5359"}

    # A person who names her otherwise is believed above the reader.
    say(register, {twice.sighting: "412"})
    assert called(identifier, 1) == "412"
    register.flush()
    assert provided(register, "ear-tag") == {}


def test_a_reader_that_reads_another_name_than_the_robot_gave_is_believed(tmp_path):
    register = register_of(tmp_path, tags="5359")
    identifier = at_robot(register, Robot((0, "412", "visit_ended")))
    x1, y1, x2, y2 = PLACES[0]
    watch(identifier, range(1, 4), [(1, "412", PLACES[0])])
    watch(identifier, range(4, 6), [(1, "412", PLACES[1])])
    assert called(identifier, 1) == "412"
    tagged(identifier, range(6, 14))
    assert called(identifier, 1) == "5359"
    identifier.close()
    register.flush()
    # What was kept under the robot's word is not hers.
    assert provided(register) == {}
    assert set(provided(register, "ear-tag").values()) == {"5359"}


def test_what_the_reader_is_not_sure_of_is_kept_but_names_nobody(tmp_path):
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    tagged(identifier, range(12), GREY)
    unsure = who(identifier, 1)
    assert unsure is not None and unsure.name is None
    kept, shown = read(register, unsure)
    assert (kept.name, shown) == (None, ["1.jpg"])
    assert [(crop.read, crop.confidence < 0.9) for crop in kept.crops] == [
        ("5359", True)
    ]


def test_the_name_is_the_part_of_a_read_that_the_pattern_marks(tmp_path):
    # The small check digit after a number, read with it and not surely: the
    # pattern takes four digits and lets a fifth follow.
    register = register_of(tmp_path, tags="5359 6")
    identifier = TrackIdentifier(register)
    tagged(identifier, range(12))
    checked = who(identifier, 1)
    kept, _ = read(register, checked)
    assert (checked.name, kept.name) == ("5359", "5359")
    assert {(crop.read, crop.confidence < 0.9) for crop in kept.crops} == {
        ("53596", True)
    }


def test_what_does_not_match_a_readers_pattern_names_nobody(tmp_path):
    # Two readers are shown the same pictures: one takes any read, the other
    # only two letters and two digits.
    readers = {"number": {"pattern": None}, "plate": {"pattern": "[a-z]{2}\\d{2}"}}
    register = register_of(tmp_path, tags="5359", readers=readers)
    identifier = TrackIdentifier(register)
    tagged(identifier, range(12))
    seen = who(identifier, 1)
    assert seen is not None and seen.name == "5359"
    # Each keeps what it read under its own name, and names under it.
    number, shown = read(register, seen, "number")
    assert number.name == "5359" and "found.jpg" in shown
    plate, shown = read(register, seen, "plate")
    assert plate.name is None and "found.jpg" not in shown
    assert {crop.read for crop in plate.crops} == {"5359"}
    assert provided(register, "number") == {seen.sighting: "5359"}
    assert provided(register, "plate") == {}


def test_what_is_read_is_written_now_and_then_and_only_the_tallest_kept(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "KEEPING", 4)
    register = register_of(tmp_path, tags="5359", readers={"ear-tag": {"kept_max": 3}})
    identifier = TrackIdentifier(register)
    tagged(identifier, range(14), GREY)
    # Read at 5, 7, 9, 11 and 13 seconds; written at 5, 9 and 13.
    kept, shown = read(register, who(identifier, 1))
    assert (len(kept.crops), shown) == (3, ["1.jpg", "2.jpg", "3.jpg"])


def test_a_word_is_read_when_it_hangs_on_one_individual(tmp_path):
    x1, y1, x2, y2 = COW
    middle = (x1 + x2) // 2
    right = ((middle, y1), (x2, y1), (x2, y2), (middle, y2))
    neighbour = [(2, "233", (160, 40, 300, 200))]
    for number, (how, name) in enumerate(
        (
            # Her outline is the right half of her box; the word is far off in
            # the left. Then just outside her box, within twice its height.
            ({"outline": right}, None),
            ({"tag": (10, 50, 56, 66)}, "5359"),
            # A neighbour stands half before her, over the word, and then
            # further from it.
            ({"tag": (165, 50, 225, 70), "beside": neighbour}, None),
            ({"beside": neighbour}, "5359"),
        )
    ):
        register = register_of(tmp_path / str(number), tags="5359")
        identifier = TrackIdentifier(register)
        # Covered so, they are saved after 15 seconds.
        tagged(identifier, range(22), **how)
        seen = who(identifier, 1)
        assert seen is not None
        kept, _ = read(register, seen)
        assert (seen.name, kept is None) == (name, name is None)
        if "beside" in how:
            assert called(identifier, 2) is None


def test_with_a_herd_a_read_names_the_animal_that_carries_it(tmp_path):
    for herd, name in ({"5359": "45"}, "45"), ({"5358": "44"}, None):
        register = register_of(tmp_path / str(name), tags="5359", carrier=herd.get)
        identifier = TrackIdentifier(register)
        tagged(identifier, range(10))
        seen = who(identifier, 1)
        kept, _ = read(register, seen)
        assert (seen.name, kept.name) == (name, name)
        assert {crop.read for crop in kept.crops} == {"5359"}


def test_a_reader_reads_only_the_cameras_it_is_given(tmp_path):
    register = register_of(tmp_path, tags="5359")
    elsewhere = TrackIdentifier(register, reading={SOURCE: [], OTHER: ["ear-tag"]})
    tagged(elsewhere, range(10))
    assert called(elsewhere, 1) is None
    here = TrackIdentifier(register, reading={SOURCE: ["ear-tag"]})
    tagged(here, range(10))
    assert called(here, 1) == "5359"


def test_a_reader_reads_the_picture_as_the_camera_gave_it(tmp_path):
    register = register_of(tmp_path, tags="5359")
    identifier = TrackIdentifier(register)
    # The cow is followed in a shrunk picture, which shows no tag; the
    # picture the camera gave, twice as large, does.
    x1, y1, x2, y2 = (2 * side for side in TAG)
    for second in range(8):
        seen = picture(second, [(1, "412", COW)])
        original = cv2.resize(seen.image, None, fx=2, fy=2)
        original[y1:y2, x1:x2] = WHITE
        identifier.observe(SOURCE, seen, original)
        register.flush()
    named = who(identifier, 1)
    assert named is not None and named.name == "5359"
    # What is kept of the read is of that picture: her box in it, and in
    # that the word.
    kept, _ = read(register, named)
    assert kept.box == (14, 14, 170, 66)
    folder = register.sightings / named.sighting
    assert cv2.imread(str(folder / "read-ear-tag-picture.jpg")).shape[:2] == (320, 400)


def test_without_a_model_a_read_names_all_the_same(tmp_path):
    register = register_of(tmp_path, tags="5359", recognising=False)
    identifier = TrackIdentifier(register)
    tagged(identifier, range(10))
    assert called(identifier, 1) == "5359"
