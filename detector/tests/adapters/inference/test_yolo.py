import gc
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Barrier
from weakref import ref

import cv2
import numpy as np
import onnxruntime as ort
import pytest
from ultralytics import YOLO
from ultralytics.engine.results import Results

from aidetector.adapters.inference import yolo
from aidetector.adapters.inference.loading import TRACKER, LoadedModel
from aidetector.adapters.inference.onnx import ModelRequirements
from aidetector.adapters.inference.runtime import inference_runtime
from aidetector.adapters.inference.yolo import (
    InMemoryStreamBatch,
    OneClass,
    YoloDetector,
    map_observations,
    open_detector,
    resolve_classes,
)
from aidetector.application.pipeline import DetectionPipeline
from aidetector.application.ports import SourceBatch
from aidetector.bootstrap import run_application
from aidetector.configuration.detectors import YoloConfig
from aidetector.configuration.settings import Config, OnnxConfig
from aidetector.domain.models import Frame
from aidetector.domain.policy import EventPolicy
from tests.support.onnx_model import write_detection_model
from tests.support.settings import watching


def result(boxes=(), *, tracking=False):
    return Results(
        orig_img=np.zeros((64, 64, 3), dtype=np.uint8),
        path="frame.jpg",
        names={0: "cow", 1: "horse"},
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 7 if tracking else 6),
    )


def opened(detector):
    [model] = detector.model.models.values()
    return model


def frame(second=0, color=0):
    return Frame(
        datetime(2026, 1, 1) + timedelta(seconds=second),
        np.full((64, 64, 3), color, dtype=np.uint8),
    )


def test_real_ultralytics_results_are_mapped_at_the_boundary():
    observations = map_observations(
        result(
            [
                [10, 20, 30, 40, 0.8, 0],
                [35, 20, 50, 40, 0.6, 0],
                [1, 2, 3, 4, 0.6, 1],
            ]
        ),
        (frame(0), frame(1)),
        {0: ("cow", 0.5), 1: ("horse", 0.7)},
    )
    assert observations[0].confidence == {}
    assert observations[1].confidence["cow"] == pytest.approx(0.8)
    assert len(observations[1].boxes) == 2
    assert observations[1].boxes[0].label == "cow"
    assert observations[1].boxes[0].track_id is None


def test_tracker_ids_are_preserved_without_changing_context_frame_scores():
    observations = map_observations(
        result([[10, 20, 30, 40, 7, 0.8, 0]], tracking=True),
        (frame(0), frame(1)),
        {0: ("cow", 0.5)},
    )
    assert observations[0].confidence == {}
    assert observations[1].confidence == {"cow": pytest.approx(0.8)}
    assert observations[0].boxes == observations[1].boxes
    assert observations[1].boxes[0].track_id == 7


def test_tracked_boxes_of_outlined_classes_carry_their_segmentation_outline():
    import torch

    masks = torch.zeros((3, 64, 64))
    masks[0, 22:38, 12:28] = 1
    masks[1, 22:38, 36:48] = 1
    masks[2, 22:38, 12:28] = 1
    segmented = Results(
        orig_img=np.zeros((64, 64, 3), dtype=np.uint8),
        path="frame.jpg",
        names={0: "cow", 1: "horse"},
        boxes=np.asarray(
            [
                [10, 20, 30, 40, 7, 0.8, 0],
                [35, 20, 50, 40, 8, 0.8, 1],
                [10, 20, 30, 40, 9, 0.8, 0],
            ],
            dtype=np.float32,
        ),
        masks=masks,
    )
    classes = {0: ("cow", 0.5), 1: ("horse", 0.5)}

    [cow, horse, _] = map_observations(
        segmented, (frame(),), classes, outlined=frozenset({"cow"})
    )[0].boxes
    xs, ys = zip(*cow.outline, strict=True)
    assert (min(xs), min(ys), max(xs), max(ys)) == (12, 22, 27, 37)
    assert horse.outline == ()
    unrequested = map_observations(segmented, (frame(),), classes)[0].boxes
    assert all(box.outline == () for box in unrequested)


def test_the_classes_of_one_kind_are_one_class_to_the_tracker(tmp_path, prepared):
    path = tmp_path / "herd.onnx"
    # The same animal as a dog and, less surely, as a cow.
    write_detection_model(path, segment=True, detail=("dog", (10, 10, 41, 50)))
    settings = YoloConfig(
        model=str(path),
        task="segment",
        imgsz=64,
        confidence={"cow": 0.5, "dog": 0.5},
        tracking=True,
    )
    onnx = OnnxConfig(provider="CPUExecutionProvider")
    models = (ModelRequirements(str(path), image_size=64, batch_size=1),)

    def boxes(kinds):
        with (
            inference_runtime(onnx, models, "default", prepared) as runtime,
            open_detector(settings, ("pen",), runtime, kinds=kinds) as detector,
        ):
            for second in range(3):
                seen = detector.detect({"pen": (frame(second),)})
            return seen["pen"][-1].boxes

    assert {box.label for box in boxes([["cow"]])} == {"cow", "dog"}
    [cow] = boxes([["cow", "dog", "sheep"]])
    assert (cow.label, cow.confidence) == ("cow", pytest.approx(0.95))
    assert cow.track_id is not None and cow.outline


def test_neighbours_of_one_class_stay_two_and_a_doubtful_look_alike_does_not_count():
    import torch

    alike = OneClass({1: 0}, {1: 0.6})
    near = [[10, 10, 40, 50, 0.7, 0], [11, 10, 41, 50, 0.6, 0]]
    alone = [[50, 10, 60, 50, 0.9, 1]]
    doubtful = [[0, 0, 9, 9, 0.5, 1]]
    found = result()
    found.update(boxes=torch.tensor(near + alone + doubtful))
    merged = alike.merged(found)
    assert merged.boxes.data.tolist() == [
        pytest.approx(box) for box in [*near, [50, 10, 60, 50, 0.9, 0]]
    ]


def test_no_boxes_still_produce_unscored_observations_for_trailing_footage():
    observations = map_observations(result(), (frame(0), frame(1)), {0: ("cow", 0.5)})
    assert len(observations) == 2
    assert all(not item.confidence and not item.boxes for item in observations)


def test_only_boxes_centred_in_the_area_count():
    left_half = ((0, 0), (0.5, 0), (0.5, 1), (0, 1))
    observations = map_observations(
        result([[10, 20, 30, 40, 0.6, 0], [40, 20, 60, 40, 0.9, 0]]),
        (frame(0), frame(1)),
        {0: ("cow", 0.5)},
        left_half,
    )
    assert [box.x1 for box in observations[1].boxes] == [10]
    assert observations[1].confidence == {"cow": pytest.approx(0.6)}


def test_detector_applies_each_sources_own_area():
    model = Model()
    nowhere = ((0, 0), (0.01, 0), (0, 0.01))
    detector = YoloDetector(
        LoadedModel(model),
        YoloConfig(model="model.onnx", tracking=True),
        ("one", "two"),
        {"one": nowhere},
    )
    observations = detector.detect({"one": (frame(0),), "two": (frame(0),)})
    assert observations["one"][-1].boxes == ()
    assert len(observations["two"][-1].boxes) == 1


class Model:
    names = {0: "cow", 1: "horse"}

    def __init__(self):
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [result() for _ in kwargs["source"]]

    def track(self, **kwargs):
        self.calls.append(kwargs)
        return [result([[1, 2, 3, 4, 0.9, 0]]) for _ in kwargs["source"].sources]


@pytest.mark.parametrize(
    "settings", [{"tracking": {"calf": True}}, {"frames_min": {"calf": 2}}]
)
def test_a_setting_for_a_class_that_the_model_lacks_is_an_error(settings):
    config = YoloConfig(model="barn.pt", **settings)
    with pytest.raises(ValueError, match="Unknown YOLO classes: calf"):
        YoloDetector(LoadedModel(Model()), config, ("pen",))


def test_a_tracking_map_leaves_the_other_classes_unfollowed_and_forgets_who_left():
    class MixedModel(Model):
        boxes = [[5, 6, 9, 10, 0.9, 1], [1, 1, 50, 50, 0.93, 0]]

        def predict(self, **kwargs):
            self.calls.append(kwargs)
            return [result(self.boxes) for _ in kwargs["source"]]

    model = MixedModel()
    detector = YoloDetector(
        LoadedModel(model),
        YoloConfig(model="barn.pt", tracking={"cow": True}),
        ("a", "b"),
    )
    [horse, _] = detector.detect({"a": (frame(),), "b": (frame(),)})["a"][0].boxes
    assert horse.track_id is None
    assert len(model.calls) == 1
    assert model.calls[0]["batch"] == 2
    assert model.calls[0]["classes"] == [0, 1]
    second = detector.detect({"a": (frame(1),), "b": (frame(1),)})
    assert second["a"][0].boxes[0].track_id is None
    first = second["a"][0].boxes[1].track_id
    other = second["b"][0].boxes[1].track_id
    assert first is not None and other is not None
    model.boxes = [[2, 2, 51, 51, 0.9, 0]]
    [back] = detector.detect({"b": (frame(5),)})["b"][0].boxes
    assert back.track_id == other
    model.boxes = []
    for i in range(2, 13):
        assert detector.detect({"a": (frame(i),)})["a"][0].boxes == ()
    model.boxes = [[2, 2, 51, 51, 0.9, 0]]
    detector.detect({"a": (frame(13),)})
    [new] = detector.detect({"a": (frame(14),)})["a"][0].boxes
    assert new.track_id not in {None, first}


def test_mixed_segmentation_keeps_masks_for_identity_and_only_details_in_events(
    tmp_path,
    prepared,
):
    path = tmp_path / "mixed.onnx"
    write_detection_model(path, segment=True, detail=("waterbag", (32, 38, 48, 54)))
    settings = YoloConfig(
        model=str(path),
        task="segment",
        imgsz=64,
        tracking={"cow": True, "waterbag": False},
        confidence={"cow": 0.3, "waterbag": 0.4},
    )
    onnx = OnnxConfig(provider="CPUExecutionProvider")
    models = (ModelRequirements(str(path), image_size=64, batch_size=1),)
    live = []
    with inference_runtime(onnx, models, "default", prepared) as runtime:
        with open_detector(
            settings,
            ("pen",),
            runtime,
            kinds=[["cow"]],
        ) as detector:
            pipeline = DetectionPipeline(
                detector,
                lambda _: EventPolicy(min_frames=1),
                publish_observation=lambda source, obs, _: live.append(obs),
                followed=settings.followed,
            )
            for i in range(2):
                pipeline.process(SourceBatch({"pen": (frame(i),)}))
            [event] = pipeline.finish()
    latest = live[-1]
    (cow,) = [b for b in latest.boxes if b.label == "cow"]
    assert cow.track_id is not None
    assert cow.outline and min(x for x, _ in cow.outline) < 20
    assert event.best.confidence == {"waterbag": pytest.approx(0.95)}
    for obs in event.observations:
        [detail] = obs.boxes
        assert detail.label == "waterbag"
        assert detail.track_id is None and not detail.outline
        assert obs.enclosing_box.x1 == 32


@pytest.mark.parametrize(
    "confidence, classes, minimum",
    [(0, [0, 1], 0), (0.4, [0, 1], 0.4), ({"horse": 0.7, "cow": 0.5}, [1, 0], 0.5)],
)
def test_detector_batches_active_sources_without_tracking(confidence, classes, minimum):
    model = Model()
    detector = YoloDetector(
        LoadedModel(model),
        YoloConfig(model="model.onnx", confidence=confidence),
        ("one", "two"),
    )
    latest = frame(3)
    observations = detector.detect(
        {"one": (frame(0), frame(2), latest), "two": (frame(1),)}
    )
    assert set(observations) == {"one", "two"}
    assert model.calls[0]["batch"] == 2
    assert model.calls[0]["classes"] == classes
    assert model.calls[0]["conf"] == minimum
    # Held, whatever the SDK's own defaults become.
    held = {"iou": 0.7, "max_det": 300, "retina_masks": False}
    assert model.calls[0].items() >= held.items()
    assert "persist" not in model.calls[0]
    assert len(model.calls) == 1
    assert model.calls[0]["source"][0] is latest.image
    assert [item.date for item in observations["one"]] == [
        frame(0).date,
        frame(2).date,
        latest.date,
    ]


def test_tracking_runs_only_active_sources_when_a_camera_is_absent():
    model = Model()
    detector = YoloDetector(
        LoadedModel(model),
        YoloConfig(model="model.onnx", tracking=True),
        ("one", "two"),
    )
    first_frame, second_frame = frame(0, 10), frame(1, 20)
    first = detector.detect({"one": (first_frame,)})
    second = detector.detect({"two": (second_frame,)})
    assert set(first) == {"one"}
    assert set(second) == {"two"}
    first_batch, second_batch = (call["source"] for call in model.calls)
    assert isinstance(first_batch, InMemoryStreamBatch)
    assert first_batch.sources == ["one"]
    assert second_batch.sources == ["two"]
    assert first_batch.images == [first_frame.image]
    assert second_batch.images == [second_frame.image]
    assert all(call["persist"] and call["batch"] == 1 for call in model.calls)


def test_tracking_tells_the_tracker_how_fast_each_active_source_runs():
    model = Model()
    detector = YoloDetector(
        LoadedModel(model),
        YoloConfig(model="model.onnx", tracking=True),
        ("one", "two"),
    )
    detector.detect({"one": (frame(0),), "two": (frame(0),)})
    detector.detect({"one": (frame(0.1), frame(0.5))})
    detector.detect({"one": (frame(0.5),), "two": (frame(4),)})
    first, second, third = (call["source"].fps for call in model.calls)
    # A first frame and a frame given again take next to no time.
    assert first == [yolo.REPEATED, yolo.REPEATED]
    assert second == [pytest.approx(2)]
    assert third == [yolo.REPEATED, pytest.approx(0.25)]


def test_real_onnx_tracking_keeps_independent_per_source_trackers_without_padding(
    tmp_path,
    prepared,
):
    path = tmp_path / "detector.onnx"
    write_detection_model(path)
    settings = YoloConfig(
        model=str(path), imgsz=64, confidence={"cow": 0.5}, tracking=True
    )
    onnx = OnnxConfig(provider="CPUExecutionProvider")
    models = (ModelRequirements(str(path), image_size=64, batch_size=2),)
    seen = {"cow": pytest.approx(0.9)}
    with (
        inference_runtime(onnx, models, "default", prepared) as runtime,
        open_detector(settings, ("0", "1"), runtime) as detector,
    ):
        session = opened(detector).predictor.model.session
        batches: list[int] = []
        original_run = session.run

        def record_run(output_names, input_feed, *args, **kwargs):
            batches.append(next(iter(input_feed.values())).shape[0])
            return original_run(output_names, input_feed, *args, **kwargs)

        session.run = record_run

        # First sighting on each camera separately: neither should inherit the other's tracker.
        first_0 = detector.detect({"0": (frame(0),)})
        first_1 = detector.detect({"1": (frame(0),)})
        assert first_0["0"][0].confidence == {}
        assert first_1["1"][0].confidence == {}

        # Second sighting on each camera separately confirms each track independently.
        second_0 = detector.detect({"0": (frame(1),)})
        second_1 = detector.detect({"1": (frame(1),)})
        assert second_0["0"][0].confidence == seen
        assert second_1["1"][0].confidence == seen
        id_0 = second_0["0"][0].boxes[0].track_id
        id_1 = second_1["1"][0].boxes[0].track_id
        assert id_0 is not None and id_1 is not None

        # A combined batch keeps each camera's existing track identity intact.
        both = detector.detect({"0": (frame(2),), "1": (frame(2),)})
        assert both["0"][0].boxes[0].track_id == id_0
        assert both["1"][0].boxes[0].track_id == id_1
        assert batches == [1, 1, 1, 1, 2]


def test_unknown_model_class_fails_with_available_names():
    with pytest.raises(ValueError, match="Unknown YOLO classes: chicken"):
        resolve_classes({0: "cow"}, {"chicken": 0.8})


@pytest.mark.parametrize("result_count", [1, 3])
def test_sdk_result_count_mismatch_never_discards_sources(monkeypatch, result_count):
    model = Model()
    monkeypatch.setattr(model, "predict", lambda **kwargs: [result()] * result_count)
    detector = YoloDetector(
        LoadedModel(model), YoloConfig(model="model.onnx"), ("one", "two")
    )
    with pytest.raises(ValueError, match="zip"):
        detector.detect({"one": (frame(0),), "two": (frame(1),)})


def test_detectors_run_independently_of_each_other():
    together = Barrier(2)

    class ConcurrentModel(Model):
        def predict(self, **kwargs):
            together.wait(timeout=5)
            return super().predict(**kwargs)

    detectors = [
        YoloDetector(
            LoadedModel(ConcurrentModel()),
            YoloConfig(model="model.onnx"),
            ("camera",),
        )
        for _ in range(2)
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda detector: detector.detect({"camera": (frame(),)}), detectors
            )
        )
    assert all(result["camera"][-1].date == frame().date for result in results)


def test_inference_timing_is_summarised_instead_of_logged_per_batch(
    monkeypatch, caplog
):
    detector = YoloDetector(
        LoadedModel(Model()), YoloConfig(model="model.onnx"), ("one",)
    )
    with caplog.at_level(logging.INFO, logger=yolo.__name__):
        detector.detect({"one": (frame(0),)})
        assert caplog.messages == []
        monkeypatch.setattr(yolo, "SUMMARY_SECONDS", 0)
        detector.detect({"one": (frame(1),)})
    [summary] = caplog.messages
    assert summary.startswith("Inference: 2 frame(s) in 2 batch(es)")


@pytest.mark.parametrize("tracking", [False, True])
def test_real_onnx_yolo_batching_tracking_and_session_lifetime(
    tmp_path, monkeypatch, tracking, caplog, prepared
):
    caplog.set_level(logging.INFO, logger="aidetector.adapters.inference.loading")
    path = tmp_path / "detector.onnx"
    write_detection_model(path)
    config = Config.model_validate(
        {
            "cameras": {"barn": {"source": "0"}, "yard": {"source": "1"}},
            "detectors": {
                "detector-1": {
                    "cameras": {"barn": {}, "yard": {}},
                    "yolo": {
                        "model": str(path),
                        "imgsz": 64,
                        "confidence": {"cow": 0.5},
                        "tracking": tracking,
                    },
                }
            },
            "onnx": {"provider": "CPUExecutionProvider"},
        }
    )
    original = ort.InferenceSession
    sessions = []

    def count_sessions(*args, **kwargs):
        session = original(*args, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(ort, "InferenceSession", count_sessions)
    current = frame()
    image_ref = ref(current.image)
    later = Frame(current.date + timedelta(seconds=1), current.image)
    settings = config.detectors["detector-1"].yolo
    models = (ModelRequirements(str(path), image_size=64, batch_size=2),)
    with inference_runtime(config.onnx, models, "default", prepared) as runtime:
        with open_detector(settings, ("0", "1"), runtime) as detector:
            first = detector.detect({"0": (current,), "1": (current,)})
            second = detector.detect({"1": (later,)})
            assert set(first) == {"0", "1"}
            assert set(second) == {"1"}
            # The tracker shows an object from the second frame it is seen in.
            seen = {"cow": pytest.approx(0.9)}
            assert first["0"][0].confidence == ({} if tracking else seen)
            assert second["1"][0].confidence == seen
            assert second["1"][0].date == later.date
            assert second["1"][0].boxes[0].x1 == 10
            assert (second["1"][0].boxes[0].track_id is not None) is tracking
            # Naming the tracker builds no second backend.
            assert opened(detector).predictor.args.tracker == TRACKER
            assert len(sessions) == 1
            assert "ONNX model providers: ['CPUExecutionProvider']" in caplog.text
            assert "image tensor processing: cpu; I/O binding: False" in caplog.text
            del current, later, first, second
            gc.collect()
            assert image_ref() is not None
        assert opened(detector).predictor is None
        gc.collect()
        assert image_ref() is None
    assert ort.InferenceSession is count_sessions


def test_core_ml_looks_at_each_shape_of_picture_with_a_model_of_its_own():
    class ShapedModel(Model):
        predictor = object()

    square, models = ShapedModel(), {}

    def open_shape(shape):
        return models.setdefault(shape, ShapedModel())

    loaded = LoadedModel(square, 640, open_shape)
    detector = YoloDetector(
        loaded, YoloConfig(model="model.pt", imgsz=640), ("wide", "tall", "beside")
    )

    def pictures(*cameras):
        shapes = {"wide": (720, 1280), "tall": (1280, 720), "beside": (1080, 1920)}
        return {
            camera: (Frame(frame().date, np.zeros((*shapes[camera], 3), np.uint8)),)
            for camera in cameras
        }

    assert list(detector.detect(pictures("wide"))) == ["wide"]
    # The one that was opened at the start is not needed.
    assert square.predictor is None
    assert list(loaded.models.values()) == [models[384, 640]]

    found = detector.detect(pictures("wide", "tall", "beside"))
    assert list(found) == ["wide", "tall", "beside"]
    assert models.keys() == {(384, 640), (640, 384)}
    assert [len(call["source"]) for call in models[384, 640].calls] == [1, 2]
    assert [len(call["source"]) for call in models[640, 384].calls] == [1]

    loaded.close()
    assert all(model.predictor is None for model in models.values())


def test_failed_detector_startup_releases_the_loaded_predictor(tmp_path, monkeypatch):
    model_path = tmp_path / "model.onnx"
    write_detection_model(model_path)
    assert cv2.imwrite(
        str(tmp_path / "input.png"), np.zeros((64, 64, 3), dtype=np.uint8)
    )
    models = []

    def record_model(*args, **kwargs):
        model = YOLO(*args, **kwargs)
        models.append(model)
        return model

    monkeypatch.setattr("aidetector.adapters.inference.loading.YOLO", record_model)
    config = Config.model_validate(
        {
            **watching(
                "input.png",
                yolo={
                    "model": str(model_path),
                    "confidence": {"unknown": 0.5},
                    "imgsz": 64,
                },
            ),
            "onnx": {"provider": "CPUExecutionProvider"},
        }
    )
    with pytest.raises(ValueError, match="Unknown YOLO classes"):
        run_application(config, tmp_path, tmp_path)
    assert len(models) == 1
    assert models[0].predictor is None
