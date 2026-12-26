from datetime import datetime, timedelta

import numpy as np
import pytest

from aidetector.domain.events import EventAssembler
from aidetector.domain.models import BoundingBox, Observation
from aidetector.domain.policy import EventPolicy

START = datetime(2026, 1, 1)
IMAGE = np.zeros((8, 8, 3), dtype=np.uint8)


def observation(second: float, **scores: float) -> Observation:
    return Observation(START + timedelta(seconds=second), IMAGE, scores)


def test_event_keeps_context_but_only_counts_matching_observations():
    events = EventAssembler(EventPolicy(min_frames=2))
    assert events.observe("camera", (observation(0), observation(1, cow=0.8))) == []
    assert events.observe("camera", (observation(2, cow=0.9),)) == []
    [event] = events.finish()
    assert event.camera == "camera"
    assert [item.date for item in event.observations] == [
        START + timedelta(seconds=second) for second in (0, 1, 2)
    ]
    assert event.best.confidence == {"cow": 0.9}
    assert event.duration == 2
    assert events.finish() == []


@pytest.mark.parametrize("every", [0.4, 1, 5, 10])
def test_an_interval_counts_one_picture_at_a_time_however_many_there_are(every):
    policy = EventPolicy(
        min_frames=24, max_duration=360, inactivity_timeout=60, interval=10
    )
    events = EventAssembler(policy)
    seconds = np.arange(0, 400, every, dtype=float).tolist()
    batches = [
        (observation(second - 0.01), observation(second, tail_up=0.8))
        for second in seconds
    ]
    [event] = [event for batch in batches for event in events.observe("camera", batch)]
    # Six minutes, and none of the pictures between them.
    assert len(event.observations) == 36
    assert all(seen.confidence for seen in event.observations)


def test_context_frames_do_not_satisfy_minimum():
    events = EventAssembler(EventPolicy(min_frames=2))
    events.observe("camera", (observation(0), observation(1, cow=0.8)))
    assert events.finish() == []


def test_timeout_uses_last_matching_frame_and_expires_at_boundary():
    events = EventAssembler(EventPolicy(min_frames=1, inactivity_timeout=5))
    events.observe("camera", (observation(0, cow=0.8),))
    events.observe("camera", (observation(1),))
    assert events.advance(START + timedelta(seconds=4.999)) == []
    [event] = events.advance(START + timedelta(seconds=5))
    assert event.end == START + timedelta(seconds=1)


def test_a_clock_that_is_set_back_ends_an_event():
    events = EventAssembler(EventPolicy(min_frames=1, inactivity_timeout=5))
    events.observe("camera", (observation(3600, cow=0.8),))
    # A picture can come a little out of order.
    assert events.observe("camera", (observation(3599),)) == []
    [event] = events.observe("camera", (observation(5, cow=0.8),))
    assert event.start == START + timedelta(hours=1)
    [event] = events.advance(START + timedelta(seconds=10))
    assert event.start == START + timedelta(seconds=5)


def test_subsecond_timeout_is_active_and_expires_at_its_boundary():
    events = EventAssembler(EventPolicy(min_frames=1, inactivity_timeout=0.5))
    events.observe("camera", (observation(0, cow=0.8),))

    assert events.advance(START + timedelta(seconds=0.499)) == []
    [event] = events.advance(START + timedelta(seconds=0.5))

    assert event.camera == "camera"
    assert event.start == event.end == START


def test_trailing_frames_stop_at_configured_duration():
    events = EventAssembler(EventPolicy(min_frames=1, trailing_time=2))
    events.observe("camera", (observation(0, cow=0.8),))
    events.observe("camera", (observation(1), observation(2), observation(3)))
    [event] = events.finish()
    assert [item.date.second for item in event.observations] == [0, 1, 2]


def test_max_duration_splits_before_the_boundary_observation():
    events = EventAssembler(
        EventPolicy(min_frames=1, max_duration=3, inactivity_timeout=0)
    )
    events.observe("camera", (observation(0, cow=0.8),))
    events.observe("camera", (observation(2, cow=0.9),))
    [first] = events.observe("camera", (observation(3, cow=0.7),))
    [second] = events.finish()
    assert first.duration == 2
    assert second.start == START + timedelta(seconds=3)


@pytest.mark.parametrize("batch_sizes", [(3,), (1, 2), (2, 1), (1, 1, 1)])
def test_buffered_trailing_frames_are_saved_before_timeout(batch_sizes):
    events = EventAssembler(EventPolicy(min_frames=1))
    events.observe("camera", (observation(0, cow=0.9),))
    trailing = (observation(1), observation(2), observation(5))
    completed = []
    offset = 0
    for size in batch_sizes:
        completed.extend(events.observe("camera", trailing[offset : offset + size]))
        offset += size

    [event] = completed
    assert [item.date.second for item in event.observations] == [0, 1]
    assert events.finish() == []


@pytest.mark.parametrize("batch_sizes", [(3,), (1, 2), (2, 1), (1, 1, 1)])
def test_buffered_frames_stay_on_their_side_of_the_duration_boundary(batch_sizes):
    events = EventAssembler(
        EventPolicy(min_frames=1, max_duration=3, inactivity_timeout=0, trailing_time=2)
    )
    events.observe("camera", (observation(0, cow=0.9),))
    pending = (observation(1), observation(2), observation(3, cow=0.8))
    completed = []
    offset = 0
    for size in batch_sizes:
        completed.extend(events.observe("camera", pending[offset : offset + size]))
        offset += size
    completed.extend(events.finish())

    assert [
        [item.date.second for item in event.observations] for event in completed
    ] == [
        [0, 1, 2],
        [3],
    ]


def test_matching_observations_in_a_batch_refresh_the_inactivity_timeout():
    events = EventAssembler(EventPolicy(min_frames=3, inactivity_timeout=5))
    events.observe("camera", (observation(0, cow=0.8),))
    assert (
        events.observe("camera", (observation(4, cow=0.9), observation(8, cow=0.7)))
        == []
    )
    [event] = events.advance(START + timedelta(seconds=13))
    assert [item.date.second for item in event.observations] == [0, 4, 8]


def test_one_batch_can_contain_multiple_complete_event_windows():
    events = EventAssembler(
        EventPolicy(min_frames=2, max_duration=3, inactivity_timeout=0)
    )
    completed = events.observe(
        "camera", tuple(observation(second, cow=0.9) for second in range(7))
    )
    assert [
        [item.date.second for item in event.observations] for event in completed
    ] == [
        [0, 1, 2],
        [3, 4, 5],
    ]
    assert events.finish() == []


def test_sources_have_independent_windows():
    events = EventAssembler(EventPolicy(min_frames=1, inactivity_timeout=5))
    events.observe("one", (observation(0, cow=0.8),))
    events.observe("two", (observation(3, cow=0.9),))
    assert [event.camera for event in events.advance(START + timedelta(seconds=5))] == [
        "one"
    ]
    assert [event.camera for event in events.finish()] == ["two"]


def test_finishing_a_source_leaves_other_sources_open():
    events = EventAssembler(EventPolicy(min_frames=1))
    events.observe("one", (observation(0, cow=0.8),))
    events.observe("two", (observation(1, cow=0.9),))

    assert events.finish("unknown") == []
    assert [event.camera for event in events.finish("one")] == ["one"]
    assert events.finish("one") == []
    assert [event.camera for event in events.finish()] == ["two"]


def test_overlapping_context_does_not_duplicate_frames_or_matches():
    events = EventAssembler(EventPolicy(min_frames=3))
    events.observe("camera", (observation(0, cow=0.8), observation(1, cow=0.9)))
    events.observe("camera", (observation(1, cow=0.9), observation(2)))
    assert events.finish() == []


def test_overlapping_context_does_not_discard_later_matches_in_the_same_batch():
    events = EventAssembler(EventPolicy(min_frames=3))
    events.observe("camera", (observation(0, cow=0.8), observation(1, cow=0.9)))
    events.observe("camera", (observation(1, cow=0.9), observation(2, cow=0.8)))

    [event] = events.finish()

    assert [item.date.second for item in event.observations] == [0, 1, 2]


@pytest.mark.parametrize(
    "boxes, expected",
    [
        ((), None),
        ((BoundingBox(10, 20, 30, 40, "cow", 0.9),), BoundingBox(10, 20, 30, 40)),
        (
            (
                BoundingBox(10, 20, 30, 40, "cow", 0.9),
                BoundingBox(50, 5, 80, 70, "horse", 0.8),
                BoundingBox(-5, 30, 12, 60),
            ),
            BoundingBox(-5, 5, 80, 70),
        ),
    ],
)
def test_enclosing_region_covers_every_box_without_a_class_label(boxes, expected):
    assert BoundingBox.enclosing(boxes) == expected


def test_assembler_compresses_non_best_frames_on_admission_and_keeps_best_raw():
    import gc
    from weakref import ref

    calls = []

    def compress(image):
        calls.append(int(image[0, 0, 0]))
        jpeg = bytes([image[0, 0, 0]]) * 16
        return lambda: jpeg

    events = EventAssembler(EventPolicy(min_frames=2), compress_image=compress)

    # Idle batches without a match never spend CPU compressing frames.
    idle = np.full((16, 16, 3), 1, dtype=np.uint8)
    assert events.observe("camera", (Observation(START, idle, {}),)) == []
    assert calls == []

    first_ctx = np.full((16, 16, 3), 10, dtype=np.uint8)
    first_match = np.full((16, 16, 3), 20, dtype=np.uint8)
    tied_match = np.full((16, 16, 3), 30, dtype=np.uint8)
    better_match = np.full((16, 16, 3), 40, dtype=np.uint8)
    trailing_ctx = np.full((16, 16, 3), 50, dtype=np.uint8)
    first_match_ref = ref(first_match)

    events.observe(
        "camera",
        (
            Observation(START + timedelta(seconds=1), first_ctx, {}),
            Observation(START + timedelta(seconds=2), first_match, {"cow": 0.8}),
        ),
    )
    # Context frame was compressed; opening match remains raw as current best.
    assert calls == [10]

    # Tied score keeps the first best raw and compresses the incoming frame.
    events.observe(
        "camera",
        (Observation(START + timedelta(seconds=3), tied_match, {"cow": 0.8}),),
    )
    assert calls == [10, 30]

    # Higher score promotes the new best and compresses + releases the old best.
    events.observe(
        "camera",
        (
            Observation(START + timedelta(seconds=4), better_match, {"cow": 0.95}),
            Observation(START + timedelta(seconds=5), trailing_ctx, {}),
        ),
    )
    assert calls == [10, 30, 20, 50]

    del first_match
    gc.collect()
    assert first_match_ref() is None

    [event] = events.finish()
    assert event.best.image is better_match
    assert event.best.encoded_image is None
    non_best = [item for item in event.observations if item is not event.best]
    assert all(
        item.image is None and item.encoded_image is not None for item in non_best
    )
