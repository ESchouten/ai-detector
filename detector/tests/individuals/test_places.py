from datetime import datetime, timedelta

from aidetector.configuration.individuals import DepartureConfig
from aidetector.individuals.places import ProviderPlace
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12, 0, 0)


def box(x, y, size=0.2):
    """A track's box around a point, by its corners."""
    return (x - size / 2, y - size / 2, x + size / 2, y + size / 2)


INSIDE, OUTSIDE = box(0.25, 0.5), box(0.75, 0.5)
RULES = DepartureConfig(**cow()["places"]["departure"])


def at(second):
    return START + timedelta(seconds=second)


class Robot:
    """A provider that names whoever it was told, at the seconds it was told,
    and lets out whoever it was told then."""

    name = "robot"

    def __init__(self, named=(), visits=(), out=()):
        self.said = [(at(second), name) for second, name in named]
        self.visits = [(at(start), at(end)) for start, end in visits]
        self.out = [
            (at(entry[0]), entry[1], entry[2] if len(entry) == 3 else "visit_ended")
            for entry in out
        ]

    def named(self, place, after, until):
        assert place == "Robot 1"
        said = [*self.said, *((moment, name) for moment, name, _ in self.out if name)]
        names = [name for moment, name in sorted(said) if after < moment <= until]
        return names[-1] if names else None

    def identified(self, place, after):
        return next((moment for moment, _ in self.said if moment > after), None)

    def serving(self, place, at):
        return any(start <= at < end for start, end in self.visits)

    def left(self, place, after):
        return [
            (moment, name, kind) for moment, name, kind in self.out if moment > after
        ]


def rect_outlines(boxes):
    """Rectangular outlines matching each track's box for tests without masks."""
    return {
        track: ((left, top), (right, top), (right, bottom), (left, bottom))
        for track, (left, top, right, bottom) in boxes.items()
    }


def walk(place, steps, start=0):
    """Show one picture a second, each with tracks' boxes; what left when."""
    left = {}
    for second, boxes in enumerate(steps, start):
        words, _ = place.departures(at(second), boxes, rect_outlines(boxes))
        left |= {track: (second, word.name) for track, word in words.items()}
    return left


def show(place, second, *tracks):
    """Show the tracks over the exit; what they are called now, and whose
    name no longer holds."""
    boxes = dict.fromkeys(tracks, COMING)
    words, withdrawn = place.departures(at(second), boxes, rect_outlines(boxes))
    names = {track: word.name for track, word in words.items()}
    return names, None if withdrawn is None else withdrawn.name


# The place's exit is a point at the top of the right half, which the box of
# COMING is over; OUTSIDE is further on.
EXIT = (0.75, 0.2)
COMING = box(0.7, 0.25)


def test_with_an_exit_the_track_first_seen_there_is_who_the_place_let_out():
    robot = Robot(out=[(0, "73"), (10, "412"), (20, "87")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    # She is first seen over the exit, and has her name once followed for two
    # seconds.
    assert walk(place, [{1: COMING}] * 4, start=3) == {1: (5, "73")}
    # One that crosses the exit in less has it as soon, wherever she is then.
    assert walk(place, [{5: COMING}] + [{5: OUTSIDE}] * 3, start=11) == {5: (13, "412")}
    # One that comes into the exit from elsewhere, longer after she was first
    # seen than appeared_max (12 s), did not come out of the place, and the
    # name is still there for the one that does.
    steps = [{3: OUTSIDE}] * 13 + [{3: COMING}] * 4 + [{3: COMING, 4: COMING}] * 3
    assert walk(place, steps, start=21) == {4: (40, "87")}


def test_a_track_first_seen_just_beside_the_exit_a_moment_before_came_out_too():
    robot = Robot(out=[(0, "73")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    # Her first box lies beside the exit; two seconds later it is over it.
    steps = [{1: INSIDE}] * 2 + [{1: COMING}] * 3
    assert walk(place, steps, start=3) == {1: (7, "73")}


# Where one stands while the place serves it, beside the exit.
STALL = box(0.45, 0.25)


def test_one_that_was_followed_in_the_place_is_whom_it_let_out_as_it_walks_off():
    robot = Robot(named=[(5, "73"), (80, "412")], out=[(60, "73"), (140, "412")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    # Seen from before the place read her until she has walked out of it.
    steps = [{1: STALL}] * 69 + [{1: box(0.6, 0.25)}] + [{1: COMING}] * 4
    assert walk(place, steps) == {1: (72, "73")}
    # Another gets there late, but stands there for most of the visit.
    steps = [{2: STALL}] * 40 + [{2: COMING}] * 4
    assert walk(place, steps, start=105) == {2: (147, "412")}


def test_one_that_was_followed_elsewhere_did_not_come_out_of_the_place():
    def named(*steps):
        robot = Robot(named=[(5, "73")], out=[(60, "73")])
        place = ProviderPlace("Robot 1", robot, RULES, EXIT)
        # The next one first seen over the exit still gets the name.
        return walk(place, [*steps, *[{1: COMING}] * 4, *[{2: COMING}] * 4])

    # Beside the exit, but not for most of the visit.
    assert named(*[{}] * 40, *[{1: STALL}] * 30) == {2: (76, "73")}
    # All that time, but it did not walk straight from there to the exit.
    far = box(0.2, 0.7)
    assert named(*[{1: far}] * 69, {1: OUTSIDE}) == {2: (76, "73")}
    # Nor is it known to have after it was out of sight.
    assert named(*[{1: STALL}] * 67, *[{}] * 3) == {2: (76, "73")}


def test_it_is_a_tracks_box_that_comes_over_the_exit_wherever_its_middle_is():
    robot = Robot(out=[(0, "73"), (10, "412")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    # A large individual whose middle lies well beside the exit.
    large = box(0.55, 0.45, size=0.6)
    assert walk(place, [{1: large}] * 4, start=3) == {1: (5, "73")}
    # A box that only comes close to the exit is not over it.
    assert walk(place, [{2: box(0.75, 0.35)}] * 13, start=11) == {}


def test_a_track_that_comes_out_before_the_place_says_so_waits_for_its_word():
    robot = Robot(named=[(0, "73")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    # The place has read 73 and has not let her out yet: that names nobody.
    assert walk(place, [{1: COMING}] * 5, start=3) == {}
    robot.out.append((at(8), "73", "visit_ended"))
    assert walk(place, [{1: COMING}] * 3, start=8) == {1: (8, "73")}
    # One that came out within early_max (20 s) before the let-out still gets it.
    robot.said.append((at(15), "15"))
    assert walk(place, [{4: COMING}] * 13, start=16) == {}
    robot.out.append((at(29), "15", "visit_ended"))
    assert walk(place, [{4: COMING}] * 2, start=29) == {4: (29, "15")}
    # One that came out longer before the place lets the next out is not her.
    robot.said.append((at(40), "412"))
    assert walk(place, [{2: COMING}] * 22, start=41) == {}
    robot.out.append((at(63), "412", "visit_ended"))
    assert walk(place, [{2: COMING}] * 3, start=63) == {}
    assert walk(place, [{3: COMING}] * 3, start=66) == {3: (68, "412")}


def test_whom_a_place_let_out_is_not_who_comes_out_once_it_has_named_the_next():
    robot = Robot(named=[(4, "412")], out=[(0, "73")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    # 73 was never seen coming out; the place has read 412 since.
    assert walk(place, [{1: COMING}] * 17, start=5) == {}
    # 412 is refused and comes out as the place says so.
    robot.out.append((at(23), "412", "refused"))
    assert walk(place, [{2: COMING}] * 4, start=22) == {2: (24, "412")}


def test_one_may_stand_in_a_place_for_minutes_after_it_let_her_out():
    visit = Robot(named=[(0, "73")], visits=[(5, 300)], out=[(300, "73")])
    place = ProviderPlace("Robot 1", visit, RULES, EXIT)
    assert walk(place, [{1: COMING}] * 3, start=500) == {1: (502, "73")}


def gate(*passed):
    """A place that lets each out the moment it identifies it."""
    return ProviderPlace("Robot 1", Robot(named=passed, out=passed), RULES, EXIT)


def test_a_gate_never_gives_one_the_name_of_the_one_behind():
    place = gate((0, "73"), (30, "412"), (60, "87"))
    assert walk(place, [{1: COMING}] * 3, start=5) == {1: (7, "73")}
    # The gate did not identify the second, and 412 passes it right after.
    steps = [{2: COMING}] * 4 + [{2: OUTSIDE, 3: COMING}] * 20
    assert walk(place, steps, start=27) == {3: (33, "412")}
    assert walk(place, [{4: COMING}] * 3, start=62) == {4: (64, "87")}


def test_one_the_camera_missed_at_a_gate_does_not_shift_the_names_after_it():
    # 73 was not seen, so the next one seen may be either of the two.
    place = gate((0, "73"), (30, "412"), (60, "87"))
    assert walk(place, [{1: COMING}] * 24, start=35) == {}
    assert walk(place, [{2: COMING}] * 3, start=62) == {2: (64, "87")}


def test_one_that_waits_behind_a_gate_keeps_her_own_name():
    # The camera sees her a minute after the gate identified her.
    place = gate((0, "73"), (75, "412"))
    assert walk(place, [{1: COMING}] * 3, start=60) == {1: (62, "73")}
    # She stands still beside the exit, and walks on once the next was
    # identified, who comes in behind her.
    place = gate((0, "73"), (18, "412"))
    steps = [{1: INSIDE}] * 15 + [{1: COMING}] * 5 + [{1: OUTSIDE, 2: COMING}] * 3
    assert walk(place, steps, start=2) == {1: (19, "73"), 2: (24, "412")}


def test_a_second_track_of_one_at_a_gate_does_not_take_the_next_name():
    place = gate((0, "73"), (10, "412"))
    assert walk(place, [{1: COMING}] * 10, start=2) == {1: (4, "73")}
    within = box(0.7, 0.25, size=0.15)
    assert walk(place, [{1: COMING, 2: within}] * 5, start=12) == {}
    assert walk(place, [{3: COMING}] * 3, start=17) == {3: (19, "412")}


def test_a_place_tells_how_many_it_let_out_and_how_many_of_them_got_the_name():
    robot = Robot(out=[(2, "15"), (5, "73")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    assert place.tally() == (0, 0)
    # Whoever the place let out before it was watched here is not counted,
    # and 73 not while she may still stand in it.
    assert walk(place, [{}] * 3, start=3) == {}
    assert place.tally() == (0, 0)
    assert walk(place, [{1: COMING}] * 4, start=6) == {1: (8, "73")}
    assert place.tally() == (1, 1)
    # 412 is let out as well, and the camera first sees her elsewhere: she
    # counts once the place lets out the next.
    robot.out.append((at(25), "412", "visit_ended"))
    assert walk(place, [{2: OUTSIDE}] * 5, start=26) == {}
    assert place.tally() == (1, 1)
    robot.out.append((at(40), "87", "visit_ended"))
    assert place.tally() == (2, 1)
    # What the provider no longer remembers is not counted either.
    robot.out = robot.out[2:]
    assert place.tally() == (1, 0)


def test_each_one_a_place_lets_out_names_one_track_that_comes_out():
    robot = Robot(out=[(0, "73"), (4, "412")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    assert walk(place, [{1: COMING}] * 4, start=3) == {1: (5, "73")}
    # 412 was let out since 73 came out, and nobody after her.
    assert walk(place, [{2: COMING}] * 4, start=7) == {2: (9, "412")}
    assert walk(place, [{3: COMING}] * 13, start=11) == {}


def test_a_track_in_the_exit_while_the_place_is_busy_did_not_come_out_of_it():
    robot = Robot(named=[(0, "73")], visits=[(1, 30)], out=[(30, "73")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    assert walk(place, [{2: COMING}] * 4, start=5) == {}
    # It is not who comes out after the visit either, however long it stays;
    # the one first seen there then is.
    steps = [{2: COMING}] * 2 + [{1: COMING, 2: COMING}] * 4
    assert walk(place, steps, start=29) == {1: (33, "73")}


def test_latest_waiting_track_over_the_exit_claims_a_new_let_out_first():
    robot = Robot()
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    # Track 1 appeared 12 s before the let-out, track 2 appeared 4 s before.
    assert walk(place, [{1: COMING}] * 8, start=3) == {}
    assert walk(place, [{1: COMING, 2: COMING}] * 4, start=11) == {}
    robot.out.append((at(15), "45", "visit_ended"))
    assert walk(place, [{1: COMING, 2: COMING}] * 2, start=15) == {2: (15, "45")}


def test_repeated_refusal_within_repeat_max_takes_the_earlier_name_back():
    robot = Robot(out=[(10, "61", "refused")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    show(place, 9)
    assert walk(place, [{1: COMING}] * 4, start=11) == {1: (13, "61")}
    assert place.tally() == (1, 1)
    # Same cow refused again 30 s later while still behind the gate: track 1
    # is not her, and track 2 gets the real exit.
    robot.out.append((at(40), "61", "refused"))
    assert show(place, 41, 2) == ({}, "61")
    assert show(place, 42, 2) == ({}, None)
    assert show(place, 43, 2) == ({2: "61"}, None)
    assert place.tally() == (2, 1)


def test_a_track_still_over_the_exit_is_whom_the_place_refuses_again():
    robot = Robot(out=[(10, "61", "refused")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    assert walk(place, [{1: COMING}] * 4, start=11) == {1: (13, "61")}
    robot.out.append((at(35), "61", "refused"))
    assert show(place, 36, 1) == ({}, "61")
    assert walk(place, [{1: COMING}] * 3, start=37) == {1: (38, "61")}


def test_only_the_same_cow_refused_again_soon_takes_a_name_back():
    for second, name, kind in (
        (30, "73", "refused"),
        (30, "61", "visit_ended"),
        (75, "61", "refused"),
    ):
        robot = Robot(out=[(10, "61", "refused")])
        place = ProviderPlace("Robot 1", robot, RULES, EXIT)
        walk(place, [{1: COMING}] * 4, start=11)
        robot.out.append((at(second), name, kind))
        assert show(place, second + 1) == ({}, None)


class Robots:
    """A provider of several places, each letting out and naming whom it was
    told."""

    name = "agrigate"

    def __init__(self, out, named=()):
        self.out, self.said = out, dict(named)

    def named(self, place, after, until):
        names = [
            name
            for second, name in self.said.get(place, ())
            if after < at(second) <= until
        ]
        return names[-1] if names else None

    def serving(self, place, when):
        return False

    def left(self, place, after):
        return [
            (at(second), name, kind)
            for second, name, kind in self.out.get(place, ())
            if at(second) > after
        ]

    def identified(self, place, after):
        return None


def test_one_that_was_at_another_watched_place_since_is_not_who_comes_out():
    def named(out, said=(), start=20, others=("Robot 1", "Robot 2")):
        place = ProviderPlace("Robot 1", Robots(out, said), RULES, EXIT, others=others)
        return walk(place, [{1: COMING}] * 7, start=start)

    ended = [(10, "80", "visit_ended")]
    # She left the other since, or it named her; then it is the next that
    # comes out, if one does soon.
    other = [(25, "80", "refused"), (30, "12", "visit_ended")]
    assert named({"Robot 1": ended, "Robot 2": other}, start=40) == {}
    following = [*ended, (24, "73", "visit_ended")]
    assert named({"Robot 1": following}, {"Robot 2": [(20, "80")]}) == {1: (22, "73")}

    # Not when the other let her out before, or later than she came out here,
    # nor when it is no place that is watched.
    around = [(10, "80", "refused"), (15, "12", "visit_ended"), (25, "80", "refused")]
    assert named({"Robot 1": ended, "Robot 2": around}) == {1: (22, "80")}
    twin = {"Robot 1": ended, "Melkrobot 1": [(15, "80", "visit_ended")]}
    assert named(twin) == {1: (22, "80")}


def test_it_is_a_tracks_outline_that_comes_over_the_exit():
    # COMING spans x in [0.6, 0.8], y in [0.15, 0.35]; EXIT is (0.75, 0.2).
    miss = ((0.6, 0.35), (0.8, 0.35), (0.8, 0.26), (0.6, 0.26))
    hit = ((0.7, 0.16), (0.79, 0.16), (0.79, 0.25), (0.7, 0.25))

    def named(outlines, boxes=None):
        place = ProviderPlace("Robot 1", Robot(out=[(10, "45")]), RULES, EXIT)
        words = {}
        for second, outline in enumerate(outlines, start=10):
            box = COMING if boxes is None else boxes[second - 10]
            words |= place.departures(at(second), {1: box}, {1: outline})[0]
        return {track: word.name for track, word in words.items()}

    # Neither a corner of the box nor a picture without an outline.
    assert named([miss, (), ((0.75, 0.2), (0.8, 0.2)), miss, miss]) == {}
    # One whose box covered the exit at first is still it when its outline
    # comes over it later, as long as it stayed there.
    assert named([miss] * 14 + [hit] * 3) == {1: "45"}
    away = [COMING] * 2 + [OUTSIDE] * 11 + [COMING] * 4
    assert named([miss] * 13 + [hit] * 4, away) == {}


def test_unnamed_departure_blocks_earlier_and_later_namings_and_breaks_refusal():
    # An unnamed let-out right before the track arrived blocks an unclaimed
    # earlier named let-out (73) and also blocks a later named let-out (88).
    robot = Robot(
        out=[
            (10, "73", "visit_ended"),
            (129, "", "visit_ended"),
            (135, "88", "visit_ended"),
            (150, "", "visit_ended"),
            (160, "91", "visit_ended"),
        ]
    )
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    assert walk(place, [{1: COMING}] * 8, start=130) == {}
    # After the unnamed departure is consumed, the next track gets 88.
    assert walk(place, [{2: COMING}] * 4, start=140) == {2: (142, "88")}
    # Physical departures since watching started (including unnamed 150, excluding
    # the unsettled latest 160) are counted in tally().
    assert place.tally() == (2, 1)

    # An unnamed departure arriving shortly after `came` (within early_max)
    # terminates waiting so a later named cow cannot steal the track.
    after_robot = Robot(out=[(12, "", "visit_ended"), (16, "99", "visit_ended")])
    after_place = ProviderPlace("Robot 1", after_robot, RULES, EXIT)
    assert walk(after_place, [{1: COMING}] * 10, start=10) == {}

    # An unnamed departure between two refusals of the same cow breaks the
    # repeated-refusal cancellation chain.
    chain_robot = Robot(
        out=[(10, "61", "refused"), (20, "", "visit_ended"), (30, "61", "refused")]
    )
    chain_place = ProviderPlace("Robot 1", chain_robot, RULES, EXIT)
    assert walk(chain_place, [{1: COMING}] * 4, start=10) == {1: (12, "61")}
    for second in range(31, 35):
        assert show(chain_place, second, 1)[1] is None
