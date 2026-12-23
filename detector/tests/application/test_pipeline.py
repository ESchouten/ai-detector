from datetime import datetime, timedelta

import numpy as np

from aidetector.application.pipeline import DetectionPipeline
from aidetector.application.ports import SourceBatch
from aidetector.domain.models import BoundingBox, Frame, Observation
from aidetector.domain.policy import EventPolicy


class ScoringDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frames):
        self.calls += 1
        return {
            source: (Observation(batch[-1].date, batch[-1].image, {"cow": 0.9}),)
            for source, batch in frames.items()
        }


def test_no_detector_emits_only_the_latest_frame_for_each_source():
    pipeline = DetectionPipeline()
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    first = Frame(datetime(2026, 1, 1), image)
    latest = Frame(first.date + timedelta(seconds=1), image.copy())

    events = pipeline.process(SourceBatch({"one": (first, latest), "two": (first,)}))

    assert [event.camera for event in events] == ["one", "two"]
    for event, frame in zip(events, (latest, first), strict=True):
        assert len(event.observations) == 1
        assert event.best.date == frame.date
        assert event.best.image is frame.image
        assert event.best.confidence == {}
        assert event.best.boxes == ()
    assert pipeline.finish() == []


def test_no_detector_has_nothing_to_emit_on_idle_or_source_completion():
    pipeline = DetectionPipeline()

    assert pipeline.process(SourceBatch({}, advance_to=datetime(2026, 1, 1))) == []
    assert pipeline.process(SourceBatch({}, finished=("camera",))) == []
    assert pipeline.finish() == []


def test_idle_live_batch_closes_an_event_without_running_empty_inference():
    detector = ScoringDetector()
    pipeline = DetectionPipeline(detector, lambda _: EventPolicy(min_frames=1))
    frame = Frame(datetime(2026, 1, 1), np.zeros((8, 8, 3), dtype=np.uint8))
    assert pipeline.process(SourceBatch({"camera": (frame,)})) == []
    assert pipeline.process(SourceBatch({}, frame.date + timedelta(seconds=4))) == []

    [event] = pipeline.process(SourceBatch({}, frame.date + timedelta(seconds=5)))

    assert event.camera == "camera"
    assert event.best.image is frame.image
    assert detector.calls == 1
    assert pipeline.finish() == []


def test_source_completion_flushes_only_that_source_and_shutdown_flushes_the_rest():
    detector = ScoringDetector()
    pipeline = DetectionPipeline(detector, lambda _: EventPolicy(min_frames=1))
    frame = Frame(datetime(2026, 1, 1), np.zeros((8, 8, 3), dtype=np.uint8))
    assert pipeline.process(SourceBatch({"one": (frame,), "two": (frame,)})) == []

    [finished] = pipeline.process(SourceBatch({}, finished=("one",)))
    [drained] = pipeline.finish()

    assert finished.camera == "one"
    assert drained.camera == "two"
    assert detector.calls == 1
    assert pipeline.finish() == []


def test_observation_callback_receives_the_analyzed_frame_before_event_completion():
    published = []
    pipeline = DetectionPipeline(
        ScoringDetector(),
        lambda _: EventPolicy(min_frames=3),
        publish_observation=lambda source, result, _: published.append(
            (source, result)
        ),
    )
    frame = Frame(datetime(2026, 1, 1), np.zeros((8, 8, 3), dtype=np.uint8))

    assert pipeline.process(SourceBatch({"camera": (frame,)})) == []

    [(source, result)] = published
    assert source == "camera"
    assert result.image is frame.image
    assert result.date == frame.date
    assert result.confidence == {"cow": 0.9}


def test_observation_callback_receives_the_picture_a_source_kept_as_the_camera_gave_it():
    published = []
    pipeline = DetectionPipeline(
        ScoringDetector(),
        publish_observation=lambda source, _, original: published.append(
            (source, original)
        ),
    )
    frame = Frame(datetime(2026, 1, 1), np.zeros((8, 8, 3), dtype=np.uint8))
    whole = np.zeros((16, 16, 3), dtype=np.uint8)

    pipeline.process(
        SourceBatch({"pen": (frame,), "yard": (frame,)}, originals={"pen": whole})
    )

    assert published == [("pen", whole), ("yard", None)]
    assert published[0][1] is whole


def test_followed_classes_stay_live_without_opening_an_event():
    live = []
    pipeline = DetectionPipeline(
        ScoringDetector(),
        lambda _: EventPolicy(min_frames=1),
        publish_observation=lambda source, observation, _: live.append(observation),
        followed=frozenset({"cow"}),
    )
    frame = Frame(datetime(2026, 1, 1), np.zeros((8, 8, 3), dtype=np.uint8))
    assert pipeline.process(SourceBatch({"pen": (frame,)})) == []
    assert live[0].confidence == {"cow": 0.9}
    assert pipeline.finish() == []


def test_snapshot_pipeline_publishes_without_fabricating_detections():
    published = []
    pipeline = DetectionPipeline(
        publish_observation=lambda source, result, _: published.append(result)
    )
    frame = Frame(datetime(2026, 1, 1), np.zeros((8, 8, 3), dtype=np.uint8))

    pipeline.process(SourceBatch({"camera": (frame,)}))

    [result] = published
    assert result.image is frame.image
    assert result.confidence == {}
    assert result.boxes == ()


def test_pipeline_without_event_assembly_publishes_observations_without_retaining_events():
    published = []
    pipeline = DetectionPipeline(
        ScoringDetector(),
        lambda _: EventPolicy(min_frames=1),
        publish_observation=lambda source, result, _: published.append(
            (source, result)
        ),
        assemble_events=False,
    )
    frame = Frame(datetime(2026, 1, 1), np.zeros((8, 8, 3), dtype=np.uint8))

    assert pipeline.process(SourceBatch({"camera": (frame,)})) == []
    assert pipeline.process(SourceBatch({}, frame.date + timedelta(seconds=10))) == []
    assert pipeline.process(SourceBatch({}, finished=("camera",))) == []
    assert pipeline.finish() == []
    assert len(published) == 1
    assert published[0][0] == "camera"


class ScriptedDetector:
    """Gives each frame the scores scripted for its second."""

    def __init__(self, scores):
        self.scores = scores

    def detect(self, frames):
        return {
            source: tuple(
                Observation(
                    frame.date,
                    frame.image,
                    self.scores[frame.date.second],
                    tuple(
                        BoundingBox(0, 0, 1, 1, label, score)
                        for label, score in self.scores[frame.date.second].items()
                    ),
                )
                for frame in batch
            )
            for source, batch in frames.items()
        }


def test_classes_with_their_own_policy_make_events_of_their_own():
    fast = EventPolicy(min_frames=1, inactivity_timeout=2)
    slow = EventPolicy(min_frames=3, inactivity_timeout=10)
    detector = ScriptedDetector(
        {
            0: {"legs": 0.9, "tail_up": 0.8},
            1: {"tail_up": 0.8},
            2: {},
            3: {"tail_up": 0.7},
        }
    )
    pipeline = DetectionPipeline(
        detector,
        policy=lambda name: slow if name == "tail_up" else fast,
    )
    start = datetime(2026, 1, 1)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    for second in range(4):
        frame = Frame(start + timedelta(seconds=second), image)
        events = pipeline.process(SourceBatch({"camera": (frame,)}, frame.date))
        if second == 2:
            [legs] = events
            assert [obs.confidence for obs in legs.observations] == [{"legs": 0.9}, {}]
            assert {box.label for obs in legs.observations for box in obs.boxes} == {
                "legs"
            }
        else:
            assert events == []
    [tail_up] = pipeline.process(SourceBatch({}, start + timedelta(seconds=13)))
    assert [obs.confidence for obs in tail_up.observations] == [
        {"tail_up": 0.8},
        {"tail_up": 0.8},
        {},
        {"tail_up": 0.7},
    ]
