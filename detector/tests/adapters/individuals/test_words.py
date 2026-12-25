"""What a name does that someone gave a track: a robot that let it out, a
reader of its tag, or a person."""

import gc
import json

import cv2
import numpy as np

from aidetector.adapters.individuals.crops import Seen
from aidetector.contract.individuals import Finding
from aidetector.individuals.exits import ExitFinder
from aidetector.individuals.places import ProviderPlace
from tests.adapters.individuals.helpers import (
    FADED,
    OTHER,
    PLACES,
    PRESET,
    SOURCE,
    TURNED,
    Robot,
    at,
    at_robot,
    called,
    content,
    event,
    follower_of,
    provided,
    record,
    records,
    register_of,
    saved,
    say,
    watch,
    who,
)


def leave(follower, robot, start, name, track, *coats, box=PLACES[1], beside=()):
    """The robot lets a cow out, who is seen over its exit a moment later and
    then a second with each of `coats` in `box`; then nobody is seen for a
    while."""
    robot.lets_out(start, name)
    cows = [[(track, coats[0], PLACES[0])]]
    cows += [[(track, coat, box), *beside] for coat in coats]
    cows += 12 * [[]]
    watch(
        follower,
        range(start + 1, start + 1 + len(cows)),
        lambda second: cows[second - start - 1],
    )


def test_a_track_that_leaves_a_robot_has_the_name_and_its_pictures_are_kept(tmp_path):
    register = register_of(tmp_path)
    robot = Robot((4, "412", "visit_ended"))
    follower = at_robot(register, robot)
    # She comes out, and shows her other side two seconds later.
    watch(follower, [0], [])
    watch(follower, range(5, 7), [(1, "412", PLACES[0])])
    watch(follower, range(7, 11), [(1, "412", PLACES[1])])
    watch(follower, range(11, 15), [(1, TURNED, PLACES[1])])
    live = who(follower, 1)
    assert live is not None
    assert (live.name, live.recognised) == ("412", True)
    [individual] = follower.identify(event(range(5, 15), [(1, "412", PLACES[1])]))
    assert (individual.name, individual.sighting) == ("412", live.sighting)

    # Once she is gone, her two sides are kept under it, each once.
    watch(follower, range(15, 27), [])
    [(sighting, name)] = provided(register).items()
    kept = record(register, sighting)
    assert (name, kept.track, kept.crops) == ("412", 1, 2)
    assert sighting != live.sighting
    assert register.known(latest=True).colour.gallery.names == ("412",)
    # And the web application reads that the one let out got her name.
    assert content(register, "places.json")["places"] == {
        SOURCE: {"Robot 1": {"left": 1, "named": 1}}
    }


def test_a_track_that_is_still_known_holds_no_pictures_once_they_are_saved(tmp_path):
    register = register_of(tmp_path)
    robot = Robot()
    follower = at_robot(register, robot)
    leave(follower, robot, 0, "412", 1, *4 * ["412"], *2 * [TURNED])
    assert (called(follower, 1), len(provided(register))) == ("412", 1)
    assert not [one for one in gc.get_objects() if isinstance(one, Seen)]


def test_what_a_place_counts_to_find_its_exit_is_kept_for_the_next_run(tmp_path):
    register = register_of(tmp_path)
    assert register.notes.findings() == {}
    robot = Robot((10, "412", "visit_ended"))
    robot.identified = lambda place, after: at(12) if after < at(12) else None
    finder = ExitFinder(
        "Robot 1",
        robot,
        PRESET.places.finding,
        PRESET.places.departure.early_max,
    )
    place = ProviderPlace("Robot 1", robot, PRESET.places.departure, None, finder)
    # She is first seen a second after the place let her out. What the place
    # counted is kept once it cannot say any more about her.
    watch(
        follower_of(register, [place]),
        45,
        lambda second: [(1, "412", PLACES[1])] if second > 10 else [],
    )
    kept = register.notes.findings()[SOURCE]["Robot 1"]
    # The cell she was first seen in and the eight around it.
    assert [len(let_out.hits) for let_out in kept.let_outs] == [9]
    assert kept.exit is None

    # Only that place's is written, over the file as it is: a person may
    # have had another place's taken out to have it found again.
    register.notes.keep_finding(SOURCE, "Robot 2", Finding(exit=(0.5, 0.4)))
    file = content(register, "exits.json")
    del file["exits"][SOURCE]["Robot 1"]
    (register.folder.path / "exits.json").write_text(json.dumps(file))
    register.notes.keep_finding(OTHER, "Robot 1", kept)
    findings = register.notes.findings()
    assert {source: list(places) for source, places in findings.items()} == {
        SOURCE: ["Robot 2"],
        OTHER: ["Robot 1"],
    }
    # A file that is not understood is counted anew.
    (register.folder.path / "exits.json").write_text("{")
    assert register.notes.findings() == {}


def test_a_picture_is_kept_when_it_is_unlike_all_kept_under_the_name(tmp_path):
    register = register_of(tmp_path)
    robot = Robot()
    follower = at_robot(register, robot)

    def crops(by="robot"):
        return [kept.crops for kept in records(register, by)]

    # However long she looks the same, one picture says it all, and a new
    # look after that is kept.
    leave(follower, robot, 0, "412", 1, *30 * ["412"], TURNED, TURNED)
    assert crops() == [2]
    # Another time she shows nothing new, so nothing more is kept of her.
    leave(follower, robot, 100, "412", 2, "412", "412", "412", TURNED)
    assert crops() == [2]
    # Then another look, once.
    leave(follower, robot, 200, "412", 3, *4 * ["87"])
    leave(follower, robot, 300, "412", 4, *4 * ["87"])
    assert crops() == [2, 1]
    # What is kept under another name does not count.
    leave(follower, robot, 400, "15", 5, *4 * ["412"])
    assert list(provided(register).values()) == ["412", "412", "15"]


def test_no_pictures_are_kept_once_a_track_goes_on_with_another(tmp_path, caplog):
    caplog.set_level("INFO")
    register = register_of(tmp_path)
    robot = Robot()
    follower = at_robot(register, robot)
    # Blue looks like nothing she showed before; her other side would.
    leave(follower, robot, 0, "412", 1, *3 * ["412"], *2 * ["87"], *2 * [TURNED])
    [kept] = records(register)
    assert kept.crops == 1
    assert "The track of 412 went on with another individual" in caplog.text


def test_no_picture_is_kept_of_one_that_is_partly_under_another(tmp_path, caplog):
    caplog.set_level("INFO")
    register = register_of(tmp_path)
    robot = Robot()
    follower = at_robot(register, robot)
    x1, y1, x2, y2 = PLACES[1]
    over = (x1 + 20, y1, x2 + 20, y2)
    leave(follower, robot, 0, "412", 1, *6 * ["412"], beside=[(9, "87", over)])
    assert provided(register) == {}
    assert "times without one: 4 partly under another" in caplog.text

    # By the outline of the other and not by its box, of which hers holds as
    # much here.
    left = ((x2 + 10, y1), (x2 + 20, y1), (x2 + 20, y2), (x2 + 10, y2))
    leave(follower, robot, 100, "412", 2, *6 * ["412"], beside=[(9, "87", over, left)])
    assert [kept.crops for kept in records(register)] == [1]


def test_the_likeness_model_says_which_pictures_differ_and_the_other_who_it_is(
    tmp_path,
):
    looks = ["412", "412", "412", "233", "233", "233"]

    def crops(folder, **model):
        register = register_of(tmp_path / folder, **model)
        robot = Robot()
        leave(at_robot(register, robot), robot, 0, "412", 1, *looks)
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
    robot = Robot()
    follower = at_robot(register, robot)
    x1, y1, x2, y2 = PLACES[1]
    wide = (x1, y1, x2 + 60, y2)
    leave(follower, robot, 0, "412", 1, *3 * ["412"], box=wide)
    leave(follower, robot, 100, "412", 2, *3 * ["412"], box=wide)
    [kept] = records(register)
    folder = register.sightings.directory / kept.id
    stored = np.load(folder / f"likeness-{register.sightings.likeness.key}.npy")

    shown = cv2.imread(str(folder / "crop-1.jpg"))
    assert shown.shape == (60, 120, 3)
    square = np.full((120, 120, 3), 127, np.uint8)
    square[30:90] = shown
    np.testing.assert_allclose(
        stored, register.sightings.likeness.embed([square]), atol=1e-2
    )
    assert not np.allclose(
        stored, register.sightings.likeness.embed([shown]), atol=5e-2
    )


def test_what_is_known_of_a_track_still_followed_is_kept_at_the_end(tmp_path):
    register = register_of(tmp_path)
    follower = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(follower, range(1, 3), [(1, "412", PLACES[0])])
    watch(follower, range(3, 8), [(1, "412", PLACES[1])])
    assert provided(register) == {}
    follower.close()
    assert [kept.crops for kept in records(register)] == [1]


def test_the_name_and_its_pictures_go_on_with_a_track_that_goes_on(tmp_path):
    register = register_of(tmp_path)
    follower = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(follower, range(1, 4), [(1, "412", PLACES[0])])
    watch(follower, range(4, 9), [(1, "412", PLACES[1])])
    # The tracker loses her, and follows her under another number.
    watch(follower, range(9, 20), [(2, TURNED, PLACES[1])])
    assert [called(follower, 1), called(follower, 2)] == ["412", "412"]
    watch(follower, range(20, 32), [])
    assert [(kept.track, kept.crops) for kept in records(register)] == [(1, 1), (2, 1)]


def test_nothing_is_kept_of_one_that_was_taken_for_another(tmp_path):
    register = register_of(tmp_path)
    follower = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(follower, range(1, 4), [(1, "412", PLACES[0])])
    watch(follower, range(4, 9), [(1, "412", PLACES[1])])
    # The tracker loses her, and another that looks like her goes by her name
    # until she is seen beside it again for a while.
    watch(follower, range(9, 15), [(2, TURNED, PLACES[1])])
    assert called(follower, 2) == "412"
    both = [(1, "412", PLACES[2]), (2, TURNED, PLACES[1])]
    watch(follower, range(15, 26), both)
    assert [called(follower, 1), called(follower, 2)] == ["412", None]
    watch(follower, range(26, 38), [])
    assert [kept.track for kept in records(register)] == [1]


def test_one_first_seen_over_a_robots_exit_is_nobody_that_was_lost(tmp_path):
    register = register_of(tmp_path)
    follower = at_robot(register, Robot((0, "412", "visit_ended")))
    x1, y1, x2, y2 = PLACES[0]
    beside = (x1 + 30, y1, x2 + 30, y2)
    watch(follower, range(1, 4), [(1, "412", PLACES[0])])
    watch(follower, range(4, 9), [(1, "412", beside)])
    # The next to come out looks much like her.
    watch(follower, range(9, 16), [(2, "412", PLACES[0])])
    assert [called(follower, 1), called(follower, 2)] == ["412", None]


def test_a_robot_that_refuses_a_cow_again_takes_back_her_first_name(tmp_path):
    register = register_of(tmp_path)
    robot = Robot((0, "412", "refused"))
    follower = at_robot(register, robot)
    # She shows behind the gate, and the tracker follows her under two numbers.
    watch(follower, range(1, 4), [(1, "412", PLACES[0])])
    watch(follower, range(4, 9), [(1, "412", PLACES[1])])
    watch(follower, range(9, 16), [(2, TURNED, PLACES[1])])
    watch(follower, range(16, 28), [])
    first, second = provided(register)
    assert called(follower, 2) == "412"

    # A person has named one of them since.
    say(register, {second: "412"})
    robot.lets_out(40, "412", "refused")
    watch(follower, [41], [])
    assert first not in saved(register)
    assert (second in saved(register), provided(register)) == (True, {})
    assert called(follower, 1) is None


def test_a_track_a_person_names_is_followed_like_one_a_robot_named(tmp_path):
    register = register_of(tmp_path)
    follower = follower_of(register)
    watch(follower, 6, [(1, "412", PLACES[0])])
    live = who(follower, 1)
    say(register, {live.sighting: "412"})
    assert called(follower, 1) == "412"
    watch(follower, range(6, 12), [(1, FADED, PLACES[0])])
    watch(follower, range(12, 24), [])
    [(sighting, name)] = provided(register, "person").items()
    assert (name, record(register, sighting).crops) == ("412", 1)
    assert sighting != live.sighting

    # Named otherwise, what was kept under the first name loses it.
    say(register, {live.sighting: "87"})
    assert called(follower, 1) == "87"
    register.flush()
    assert provided(register, "person") == {}


def test_what_is_kept_after_a_yes_sets_no_threshold_either(tmp_path):
    register = register_of(tmp_path)
    follower = follower_of(register)
    watch(follower, 6, [(1, "412", PLACES[0])])
    live = who(follower, 1)
    say(register, {live.sighting: "412"}, confirmed=[live.sighting])
    who(follower, 1)
    watch(follower, range(6, 12), [(1, FADED, PLACES[0])])
    watch(follower, range(12, 24), [])
    [follow_up] = provided(register, "person")
    names = content(register, "provided.json")["names"]
    assert names[follow_up] == {"name": "412", "by": "person", "confirmed": True}
    assert register.names(latest=True).confirmed == {live.sighting, follow_up}


def test_a_persons_word_stands_above_a_robots(tmp_path):
    register = register_of(tmp_path)
    follower = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(follower, range(1, 4), [(1, "412", PLACES[0])])
    watch(follower, range(4, 10), [(1, "412", PLACES[1])])
    watch(follower, range(10, 21), [])
    live = who(follower, 1)
    [kept] = provided(register)

    # What was kept under the robot's name goes with it.
    say(register, {live.sighting: "87"})
    assert called(follower, 1) == "87"
    register.flush()
    assert (provided(register), kept in saved(register)) == ({}, True)


def test_a_robots_name_that_a_person_takes_off_is_taken_off_the_track_too(tmp_path):
    register = register_of(tmp_path)
    follower = at_robot(register, Robot((0, "412", "visit_ended")))
    watch(follower, range(1, 4), [(1, "412", PLACES[0])])
    watch(follower, range(4, 10), [(1, "412", PLACES[1])])
    watch(follower, range(10, 21), [])
    [kept] = provided(register)
    say(register, unnamed=[kept])
    assert called(follower, 1) is None


def test_two_tracks_a_person_calls_differently_are_two_individuals(tmp_path):
    register = register_of(tmp_path)
    follower = follower_of(register)
    watch(follower, 6, [(1, "412", PLACES[0])])
    watch(follower, range(7, 14), [(2, TURNED, PLACES[0])])
    first, second = who(follower, 1).sighting, who(follower, 2).sighting
    say(register, {first: "412"})
    assert called(follower, 2) == "412"
    say(register, {first: "412", second: "87"})
    assert [called(follower, 1), called(follower, 2)] == ["412", "87"]
    say(register, {second: "87"})
    assert [called(follower, 1), called(follower, 2)] == [None, "87"]
