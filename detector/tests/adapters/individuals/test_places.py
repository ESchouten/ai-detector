from contextlib import ExitStack, nullcontext
from datetime import datetime, timedelta
from types import SimpleNamespace

from aidetector import bootstrap
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.records import Finding
from aidetector.configuration import DepartureConfig, IndividualsConfig
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12, 0, 0)


def box(x, y, size=0.2):
    """A track's box around a point, by its corners."""
    return (x - size / 2, y - size / 2, x + size / 2, y + size / 2)


INSIDE, OUTSIDE = box(0.25, 0.5), box(0.75, 0.5)
RULES = DepartureConfig(**cow()["providers"]["departure"])


def at(second):
    return START + timedelta(seconds=second)


class Robot:
    """A provider that names whoever it was told, at the seconds it was told,
    and lets out whoever it was told then."""

    def __init__(self, named=(), visits=(), out=()):
        self.said = [(at(second), name) for second, name in named]
        self.visits = [(at(start), at(end)) for start, end in visits]
        self.out = [
            (at(entry[0]), entry[1], entry[2] if len(entry) == 3 else "visitEnded")
            for entry in out
        ]

    def named(self, place, after, until):
        assert place == "Robot 1"
        names = [name for moment, name in self.said if after < moment <= until]
        return names[-1] if names else None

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
        for track, name in place.departures(
            at(second), boxes, rect_outlines(boxes)
        ).items():
            left[track] = (second, name)
    return left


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
    robot.out.append((at(8), "73", "visitEnded"))
    assert walk(place, [{1: COMING}] * 3, start=8) == {1: (8, "73")}
    # One that came out within early_max (20 s) before the let-out still gets it.
    robot.said.append((at(15), "15"))
    assert walk(place, [{4: COMING}] * 13, start=16) == {}
    robot.out.append((at(29), "15", "visitEnded"))
    assert walk(place, [{4: COMING}] * 2, start=29) == {4: (29, "15")}
    # One that came out longer before the place lets the next out is not her.
    robot.said.append((at(40), "412"))
    assert walk(place, [{2: COMING}] * 22, start=41) == {}
    robot.out.append((at(63), "412", "visitEnded"))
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
    robot.out.append((at(25), "412", "visitEnded"))
    assert walk(place, [{2: OUTSIDE}] * 5, start=26) == {}
    assert place.tally() == (1, 1)
    robot.out.append((at(40), "87", "visitEnded"))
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
    robot.out.append((at(15), "45", "visitEnded"))
    assert walk(place, [{1: COMING, 2: COMING}] * 2, start=15) == {2: (15, "45")}


def test_repeated_refusal_within_repeat_max_cancels_the_earlier_track():
    robot = Robot(out=[(10, "61", "refused")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    place.departures(at(9), {}, {})
    assert walk(place, [{1: COMING}] * 4, start=11) == {1: (13, "61")}
    assert place.tally() == (1, 1)
    # Same cow refused again 30 s later while still behind the gate: track 1 is
    # cancelled and track 2 gets the real exit.
    robot.out.append((at(40), "61", "refused"))
    assert place.departures(at(41), {2: COMING}, rect_outlines({2: COMING})) == {}
    assert place.take_cancelled() == [1]
    assert place.take_cancelled() == []
    assert walk(place, [{2: COMING}] * 3, start=42) == {2: (43, "61")}
    assert place.tally() == (2, 1)


def test_repeated_refusal_resets_same_track_when_still_over_exit():
    robot = Robot(out=[(10, "61", "refused")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    assert walk(place, [{1: COMING}] * 4, start=11) == {1: (13, "61")}
    robot.out.append((at(35), "61", "refused"))
    assert place.departures(at(36), {1: COMING}, rect_outlines({1: COMING})) == {}
    assert place.take_cancelled() == [1]
    assert walk(place, [{1: COMING}] * 3, start=37) == {1: (38, "61")}


def test_different_cow_served_visit_or_late_refusal_does_not_cancel():
    # Different cow refused shortly after.
    robot = Robot(out=[(10, "61", "refused")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    walk(place, [{1: COMING}] * 4, start=11)
    robot.out.append((at(30), "73", "refused"))
    place.departures(at(31), {}, {})
    assert place.take_cancelled() == []

    # Same cow served (visitEnded) rather than refused again.
    robot = Robot(out=[(10, "61", "refused")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    walk(place, [{1: COMING}] * 4, start=11)
    robot.out.append((at(30), "61", "visitEnded"))
    place.departures(at(31), {}, {})
    assert place.take_cancelled() == []

    # Same cow refused again after repeat_max (60 s).
    robot = Robot(out=[(10, "61", "refused")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    walk(place, [{1: COMING}] * 4, start=11)
    robot.out.append((at(75), "61", "refused"))
    place.departures(at(76), {}, {})
    assert place.take_cancelled() == []


def test_stale_let_out_dropped_when_seen_at_another_watched_place():
    class MultiRobot:
        name = "agrigate"

        def __init__(self, out_by_place, named_by_place=()):
            self._out = {
                p.casefold(): [(at(s), n, k) for s, n, k in items]
                for p, items in out_by_place.items()
            }
            self._named = {
                p.casefold(): [(at(s), n) for s, n in items]
                for p, items in dict(named_by_place).items()
            }

        def named(self, place, after, until):
            hits = [
                n
                for m, n in self._named.get(place.casefold(), ())
                if after < m <= until
            ]
            return hits[-1] if hits else None

        def serving(self, place, when):
            return False

        def left(self, place, after):
            return [e for e in self._out.get(place.casefold(), ()) if e[0] > after]

    # Cow 80 left Robot 1 at t=10, then left Robot 2 at t=25 (followed by cow 12
    # at t=30 so Robot 2's latest named() is no longer 80). Track arrives at t=40
    # -> stale let-out of 80 is dropped, _named_until advances to t=10, and
    # _last_refusal is left untouched.
    provider = MultiRobot(
        {
            "Robot 1": [(10, "80", "visitEnded")],
            "Robot 2": [(25, "80", "refused"), (30, "12", "visitEnded")],
            "Melkrobot 1 (Master)": [(15, "80", "visitEnded")],
        },
        {"Robot 2": [(30, "12")]},
    )
    place = ProviderPlace(
        "Robot 1", provider, RULES, EXIT, peers=["robot 1", "Robot 2"]
    )
    place._last_refusal = (at(10), "80", 99)
    assert walk(place, [{1: COMING}] * 18, start=40) == {}
    assert place._named_until == at(10)
    assert place._last_refusal == (at(10), "80", 99)

    # Drops stale let-out when named() at peer and falls through to a future
    # let-out inside early_max (20 s).
    provider_fallthrough = MultiRobot(
        {"Robot 1": [(10, "80", "visitEnded"), (44, "73", "visitEnded")]},
        {"Robot 2": [(20, "80")]},
    )
    place_ft = ProviderPlace(
        "Robot 1", provider_fallthrough, RULES, EXIT, peers=["Robot 2"]
    )
    assert walk(place_ft, [{1: COMING}] * 7, start=40) == {1: (42, "73")}

    # Same-name peer (different case) and unwatched twin places do NOT suppress.
    provider_same = MultiRobot(
        {
            "Robot 1": [(10, "80", "visitEnded")],
            "Melkrobot 1 (Master)": [(15, "80", "visitEnded")],
        },
        {"robot 1": [(10, "80")]},
    )
    place_same = ProviderPlace("Robot 1", provider_same, RULES, EXIT, peers=["robot 1"])
    assert walk(place_same, [{1: COMING}] * 4, start=20) == {1: (22, "80")}

    # Different cow at peer or activity outside (out_at, came] does NOT suppress.
    provider_other = MultiRobot(
        {
            "Robot 1": [(10, "80", "visitEnded")],
            "Robot 2": [
                (10, "80", "refused"),
                (15, "12", "visitEnded"),
                (25, "80", "refused"),
            ],
        }
    )
    place_other = ProviderPlace(
        "Robot 1", provider_other, RULES, EXIT, peers=["Robot 2"]
    )
    assert walk(place_other, [{1: COMING}] * 4, start=20) == {1: (22, "80")}


def test_exit_uses_outline_when_supplied_without_per_frame_box_fallback():
    # COMING spans x in [0.6, 0.8], y in [0.15, 0.35]; EXIT is (0.75, 0.2).
    corner_miss = ((0.6, 0.35), (0.8, 0.35), (0.8, 0.26), (0.6, 0.26))
    over_exit = ((0.7, 0.16), (0.79, 0.16), (0.79, 0.25), (0.7, 0.25))

    # Empty corner or dropped/short mask frame does not claim the exit.
    place = ProviderPlace("Robot 1", Robot(out=[(10, "45")]), RULES, EXIT)
    frames = [corner_miss, (), ((0.75, 0.2), (0.8, 0.2)), corner_miss, corner_miss]
    for second, outline in enumerate(frames, start=10):
        mapped = {1: outline} if outline else {}
        assert place.departures(at(second), {1: COMING}, mapped) == {}

    # A track whose box covered the exit within appeared_max stays eligible
    # while its box remains over the exit until its outline reaches it.
    delayed = ProviderPlace("Robot 1", Robot(out=[(10, "45")]), RULES, EXIT)
    named = {}
    for second in range(10, 17):
        outline = corner_miss if second < 14 else over_exit
        named |= delayed.departures(at(second), {1: COMING}, {1: outline})
    assert named == {1: "45"}

    # Leaving the exit before the outline covers it disarms an empty-corner birth
    # so walking over the exit later than appeared_max (12 s) after it was first
    # seen cannot claim a let-out.
    wandered = ProviderPlace("Robot 1", Robot(out=[(24, "45")]), RULES, EXIT)
    wander_named = {}
    for second in range(10, 28):
        cur_box = OUTSIDE if 12 <= second < 23 else COMING
        outline = over_exit if second >= 23 else corner_miss
        wander_named |= wandered.departures(at(second), {1: cur_box}, {1: outline})
    assert wander_named == {}

    # Repeated-refusal cancellation only re-arms when the outline still covers
    # the exit.
    refusals = Robot(out=[(10, "61", "refused"), (25, "61", "refused")])
    ref_place = ProviderPlace("Robot 1", refusals, RULES, EXIT)
    for second in range(10, 13):
        ref_place.departures(at(second), {1: COMING}, {1: over_exit})
    assert ref_place.departures(at(26), {1: COMING}, {1: corner_miss}) == {}
    assert ref_place.take_cancelled() == [1]
    assert ref_place._stays[1].left is True


def test_open_places_watches_only_whitelisted_camera_place_pairs(monkeypatch, tmp_path):
    kept = {
        "cam-1": {"Robot 1": Finding(exit=(0.4, 0.4))},
        "cam-2": {"Robot 2": Finding(exit=(0.6, 0.2))},
    }
    log_directories = []

    class StubAgrigate:
        name = "agrigate"

        def __init__(self, _settings, log_directory=None):
            log_directories.append(log_directory)

        def following(self):
            return nullcontext()

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return []

        def identified(self, place, after):
            return None

    monkeypatch.setattr(bootstrap, "Agrigate", StubAgrigate)
    register = SimpleNamespace(findings=lambda: kept, directory=tmp_path)

    def open_with(exits):
        raw = cow()
        raw["providers"]["agrigate"] = {
            "url": "http://localhost:8099",
            "exits": exits,
        }
        with ExitStack() as stack:
            opener = bootstrap._open_places(IndividualsConfig(**raw), register, stack)
            return {cam: opener(cam, cam) for cam in ("cam-1", "cam-2")}

    # Nothing whitelisted watches nothing on either camera, even with kept exits.
    opened = open_with({})
    assert opened == {"cam-1": [], "cam-2": []}

    # Two robots on one camera: one manual and one "auto" (reusing its kept exit
    # without creating a finder, while Robot 2 without a kept exit starts a finder).
    opened = open_with(
        {
            "cam-1": {"Robot 1": "auto", "Robot 2": "auto"},
            "cam-2": {"Robot 3": (0.7, 0.3)},
        }
    )
    assert [
        (p.name, p.exit, p.finding is not None, p.peers) for p in opened["cam-1"]
    ] == [
        ("Robot 1", (0.4, 0.4), False, ("Robot 2", "Robot 3")),
        ("Robot 2", None, True, ("Robot 1", "Robot 3")),
    ]
    assert [
        (p.name, p.exit, p.finding is not None, p.peers) for p in opened["cam-2"]
    ] == [("Robot 3", (0.7, 0.3), False, ("Robot 1", "Robot 2"))]

    # One robot explicitly enabled on both cameras stays active on both.
    opened = open_with({"cam-1": {"Robot 1": (0.5, 0.4)}, "cam-2": {"Robot 1": "auto"}})
    assert [(p.name, p.exit, p.finding is not None) for p in opened["cam-1"]] == [
        ("Robot 1", (0.5, 0.4), False)
    ]
    assert [(p.name, p.exit, p.finding is not None) for p in opened["cam-2"]] == [
        ("Robot 1", None, True)
    ]
    assert log_directories and all(
        directory == tmp_path for directory in log_directories
    )


def test_unnamed_departure_blocks_earlier_and_later_namings_and_breaks_refusal():
    # An unnamed let-out right before the track arrived blocks an unclaimed
    # earlier named let-out (73) and also blocks a later named let-out (88).
    robot = Robot(
        out=[
            (10, "73", "visitEnded"),
            (129, "", "visitEnded"),
            (135, "88", "visitEnded"),
            (150, "", "visitEnded"),
            (160, "91", "visitEnded"),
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
    after_robot = Robot(out=[(12, "", "visitEnded"), (16, "99", "visitEnded")])
    after_place = ProviderPlace("Robot 1", after_robot, RULES, EXIT)
    assert walk(after_place, [{1: COMING}] * 10, start=10) == {}

    # An unnamed departure between two refusals of the same cow breaks the
    # repeated-refusal cancellation chain.
    chain_robot = Robot(
        out=[(10, "61", "refused"), (20, "", "visitEnded"), (30, "61", "refused")]
    )
    chain_place = ProviderPlace("Robot 1", chain_robot, RULES, EXIT)
    assert walk(chain_place, [{1: COMING}] * 4, start=10) == {1: (12, "61")}
    walk(chain_place, [{1: COMING}] * 4, start=31)
    assert chain_place.take_cancelled() == []


def test_forget_prevents_reused_track_id_from_being_rearmed_on_refusal():
    robot = Robot(out=[(10, "61", "refused"), (25, "61", "refused")])
    place = ProviderPlace("Robot 1", robot, RULES, EXIT)
    over_exit = ((0.6, 0.15), (0.8, 0.15), (0.8, 0.35), (0.6, 0.35))
    for second in range(10, 13):
        place.departures(at(second), {1: COMING}, {1: over_exit})
    assert place._stays[1].left is True

    # Retire track 1 before ID 1 reappears as a fresh track.
    place.forget(1)
    assert 1 not in place._stays
    place.departures(at(20), {1: COMING}, {1: over_exit})
    new_stay = place._stays[1]
    new_stay.left = True
    place.departures(at(26), {1: COMING}, {1: over_exit})
    # Repeated refusal still cancels the old track ID, without re-arming the new stay.
    assert place.take_cancelled() == [1]
    assert new_stay.left is True
