from datetime import datetime, timedelta
from random import Random

from aidetector.adapters.individuals.floors import Floors, transfers
from aidetector.adapters.individuals.records import Floor, Given
from aidetector.application.ports import camera_id, source_key
from aidetector.configuration import CamerasConfig
from tests.support.individuals import cow

START = datetime(2026, 10, 1, 12, 0, 0)
RULES = CamerasConfig(**cow()["providers"]["cameras"])
# Two cameras that look at one walkway from its two ends.
NEAR, FAR = "rtsp://near.invalid/stream", "rtsp://far.invalid/stream"
ROBOT = Given(name="412", by="robot")
# Seconds a cow takes to walk the walkway, a step a second.
WALK = 17


def walk(floors, begin, near, far, seconds=WALK):
    """Show both cameras a picture a second while cows walk the walkway, from
    `begin` seconds on: per camera and track, the name it was given and how
    many seconds after `begin` it sets off. The near camera sees a cow go
    from left to right, the far one from right to left and higher up. Which
    tracks took which name."""
    pictures = (
        (NEAR, near, lambda along: (along, 0.5)),
        (
            FAR,
            far,
            lambda along: (1 - along, 0.6),
        ),
    )
    named = {}
    names = {
        (source, tid): given
        for source, tracks, _ in pictures
        for tid, (given, _) in tracks.items()
    }
    late = max(late for tracks in (near, far) for _, late in tracks.values())
    for second in range(seconds + late):
        now = START + timedelta(seconds=begin + second)
        for source, tracks, where in pictures:
            standing = {
                track: where(0.1 + 0.05 * (second - late))
                for track, (_, late) in tracks.items()
                if 0 <= second - late < seconds
            }
            pairs = floors.watch(source, now, standing)
            for target, donor in transfers(pairs, names).items():
                named[target] = names[donor]
    return named


def found(floors, cows=13, far=lambda cow: {100 + cow: (None, 0)}):
    """Cows walk the walkway one after the other, seen by both cameras."""
    for one in range(cows):
        assert walk(floors, 30 * one, {one: (None, 0)}, far(one)) == {}
    return 30 * cows


def test_a_track_takes_the_name_of_the_track_it_walks_in_step_with_on_another_camera():
    floors = Floors(RULES, {})
    # Before the cameras have seen enough cows walk, nobody says that the
    # two see the same floor.
    assert walk(floors, 0, {1: (ROBOT, 0)}, {101: (None, 0)}) == {}
    assert floors.overlaps(NEAR) == {camera_id(FAR): False}
    begin = 30 + found(floors)

    assert walk(floors, begin, {50: (ROBOT, 0)}, {150: (None, 0)}) == {
        (FAR, 150): ROBOT
    }
    # And the other way round: whichever of the two has the name.
    assert walk(floors, begin + 30, {51: (None, 0)}, {151: (ROBOT, 0)}) == {
        (NEAR, 51): ROBOT
    }
    # Two that both have a name keep their own.
    other = Given(name="233", by="person")
    assert walk(floors, begin + 60, {52: (ROBOT, 0)}, {152: (other, 0)}) == {}


def test_nobody_takes_a_name_where_two_walk_together():
    floors = Floors(RULES, {})
    begin = found(floors)

    # The far camera sees one cow where the near camera sees two, one named:
    # nobody says which of the two she is.
    assert walk(floors, begin, {50: (ROBOT, 0), 51: (None, 0)}, {150: (None, 0)}) == {}
    # One that walks a few seconds behind her is another.
    assert walk(floors, begin + 30, {52: (ROBOT, 0)}, {152: (None, 5)}) == {}


def test_cameras_whose_cows_only_walk_at_the_same_times_share_no_floor():
    floors = Floors(RULES, {})
    # On the far camera cows walk past one behind the other all the time: a
    # step there is taken as often ten seconds before or after a step on the
    # near camera as together with it.
    begin = found(
        floors,
        far=lambda cow: {1000 * cow + late: (None, late) for late in (0, 10, 20)},
    )

    assert walk(floors, begin, {50: (ROBOT, 0)}, {150: (None, 0)}) == {}


def test_what_is_counted_of_a_shared_floor_is_kept_for_the_next_run():
    floors = Floors(RULES, {})
    begin = found(floors)
    [(first, second, floor)] = floors.kept(START + timedelta(seconds=begin))
    # The two cameras in order, and nothing to keep again until more is
    # counted.
    assert (first, second) == (source_key(FAR), source_key(NEAR))
    assert floors.kept(START + timedelta(seconds=begin + 120)) == []

    again = Floors(RULES, {first: {second: floor}})
    assert walk(again, begin, {50: (ROBOT, 0)}, {150: (None, 0)}) == {(FAR, 150): ROBOT}

    # Counts for a picture laid out otherwise are counted anew.
    other = RULES.model_copy(update={"columns": 16})
    anew = Floors(other, {first: {second: floor}})
    assert walk(anew, begin, {50: (ROBOT, 0)}, {150: (None, 0)}) == {}


def test_no_name_when_different_cameras_disagree_or_the_same_cow_would_appear_twice():
    here = (NEAR, 1)
    there = (FAR, 2)
    extra = ("rtsp://third.invalid/stream", 3)
    herd = {here: None, there: ROBOT, extra: Given(name="233", by="person")}
    pairs = [(here, there), (here, extra)]
    assert transfers(pairs, herd) == {}
    assert transfers(pairs[::-1], herd) == {}
    other = (NEAR, 4)
    assert (
        transfers(
            [(here, there), (other, there)], {here: None, other: None, there: ROBOT}
        )
        == {}
    )


def test_only_new_steps_count_after_a_camera_gap_or_reused_track_number():
    floors = Floors(RULES, {})
    begin = found(floors)
    # One step is insufficient. Neither a reconnect nor reusing a track
    # number may turn it into the first half of a new match.
    for offset in [0, 5]:
        assert (
            walk(floors, begin + offset, {55: (ROBOT, 0)}, {155: (None, 0)}, seconds=2)
            == {}
        )
    floors.forget(FAR, 155)
    assert walk(floors, begin + 7, {55: (ROBOT, 0)}, {155: (None, 0)}, seconds=2) == {}
    assert walk(floors, begin + 40, {56: (ROBOT, 0)}, {156: (None, 0)}) == {
        (FAR, 156): ROBOT
    }


def test_new_grid_with_the_same_number_of_cells_starts_over():
    floors = Floors(RULES, {})
    found(floors)
    [(first, second, saved)] = floors.kept()
    other = RULES.model_copy(update={"columns": RULES.rows, "rows": RULES.columns})
    again = Floors(other, {first: {second: saved}})
    walk(again, 500, {1: (None, 0)}, {2: (None, 0)}, seconds=3)
    [(_, _, snapshot)] = again.kept()
    assert sum(snapshot.first) == sum(snapshot.second) == 2


def test_missing_cow_or_camera_does_not_step_on_reappearance_or_a_late_picture():
    floors = Floors(RULES, {})
    for camera in (NEAR, FAR):
        floors.watch(camera, START, {1: (0.25, 0.5)})
    # The first camera loses the track. The second stops sending pictures.
    for second in range(1, 5):
        floors.watch(NEAR, START + timedelta(seconds=second), {})
    now = START + timedelta(seconds=5)
    for camera in (NEAR, FAR):
        floors.watch(camera, now, {1: (0.75, 0.5)})
        floors.watch(camera, now - timedelta(seconds=1), {1: (0.50, 0.5)})
        floors.watch(camera, now + timedelta(seconds=1), {1: (0.75, 0.5)})
    assert floors.kept() == []
    for camera in (NEAR, FAR):
        floors.watch(camera, now + timedelta(seconds=2), {1: (0.8, 0.5)})
    [(_, _, snapshot)] = floors.kept()
    assert sum(snapshot.first) == sum(snapshot.second) == 1


def test_delayed_comparison_counts_steps_even_when_a_track_has_ended():
    floors = Floors(RULES, {})
    for second in range(12):
        now = START + timedelta(seconds=second)
        floors.watch(
            NEAR, now, {1: (0.3 if second == 0 else 0.4, 0.5)} if second < 2 else {}
        )
        floors.watch(FAR, now, {2: (0.6 if second < 11 else 0.7, 0.5)})
        if second == 1:
            floors.forget(NEAR, 1)
    [(_, _, snapshot)] = floors.kept()
    assert snapshot.together == []
    assert sum(count for _, _, count in snapshot.apart) == 1


def test_neighbouring_cells_cannot_pool_weak_votes_into_a_shared_floor():
    # Separate walkways with similar timing. Each cell has ten steps, only
    # two coinciding with any one cell across the way. Neighbours together
    # would cast six votes and pass a 50 percent threshold.
    cells = range(4, 18)
    counts = [10 if cell in cells else 0 for cell in range(RULES.columns * RULES.rows)]
    saved = Floor(
        columns=RULES.columns,
        rows=RULES.rows,
        first=counts,
        second=counts,
        together=[(a, b, 2) for a in cells for b in cells if abs(a - b) <= 1],
    )
    floors = Floors(RULES, {source_key(FAR): {source_key(NEAR): saved}})
    for source in (NEAR, FAR):
        floors.watch(source, START, {})
    assert floors.overlaps(NEAR) == {camera_id(FAR): False}


def test_both_cameras_need_enough_distinct_matching_cells():
    # Eight cells on one camera mapped onto just four on the other.
    first = [8] * (RULES.columns * RULES.rows)
    saved = Floor(
        columns=RULES.columns,
        rows=RULES.rows,
        first=first,
        second=first,
        together=[(a, a // 2, 4) for a in range(8)],
    )
    floors = Floors(RULES, {source_key(FAR): {source_key(NEAR): saved}})
    for source in (NEAR, FAR):
        floors.watch(source, START, {})
    assert floors.overlaps(NEAR) == {camera_id(FAR): False}


def test_independent_walkways_with_similar_traffic_do_not_exchange_names():
    # One cow on each walkway every 30 seconds. Independently vary arrival,
    # speed and direction, with jitter and 5% missing boxes at 10 fps.
    rng = Random(76)
    floors = Floors(RULES, {})
    for passage in range(40):
        duration_near = rng.uniform(11, 16)
        start = rng.uniform(2, 7)
        paths = (
            (NEAR, start, duration_near, rng.random() > 0.5),
            (FAR, rng.uniform(0, 12), rng.uniform(11, 16), rng.random() > 0.5),
        )
        for tick in range(300):
            now = START + timedelta(seconds=passage * 30 + tick / 10)
            for source, arrival, duration, reverse in paths:
                position = (tick / 10 - arrival) / duration
                visible = {}
                if 0 <= position <= 1 and rng.random() >= 0.05:
                    along = 1 - position if reverse else position
                    x = 0.1 + 0.8 * along if source == NEAR else 0.9 - 0.8 * along
                    y = 0.52 if source == NEAR else 0.69
                    visible[passage] = (
                        x + rng.gauss(0, 0.002),
                        y + rng.gauss(0, 0.001),
                    )
                assert floors.watch(source, now, visible) == []
        assert floors.overlaps(NEAR) == {camera_id(FAR): False}
