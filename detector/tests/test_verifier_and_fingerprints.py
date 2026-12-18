from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from aidetector.adapters.exporters.archive_metadata import EventMetadata
from aidetector.adapters.exporters.disk import DiskExporter
from aidetector.adapters.inference.classifier import TwoStageDetector
from aidetector.adapters.inference.verifier import (
    CompositeEventValidator,
    FingerprintBank,
    YoloEventValidator,
)
from aidetector.application.ports import camera_id
from aidetector.configuration import (
    ClassifierConfig,
    DiskConfig,
    FingerprintConfig,
    VerifierConfig,
    YoloVerifierRule,
)
from aidetector.domain.models import (
    BoundingBox,
    DetectionEvent,
    EventResult,
    Frame,
    Observation,
    ValidationStatus,
)


class _FakeRunner:
    def __init__(self, name: str, classes: tuple[str, ...], probs: dict[str, float], emb: np.ndarray):
        self.name = name
        self.classes = classes
        self.has_embedding = True
        self._probs = probs
        self._emb = emb / np.linalg.norm(emb)
        self.calls = 0

    def predict_crop(self, crop_bgr):
        self.calls += 1
        return dict(self._probs)

    def predict_crop_with_embedding(self, crop_bgr):
        self.calls += 1
        return dict(self._probs), self._emb.copy()


class _FakeStage1:
    def __init__(self, boxes: tuple[BoundingBox, ...]):
        self._boxes = boxes

    def detect(self, frames):
        out = {}
        for src, flist in frames.items():
            latest = flist[-1]
            out[src] = (
                Observation(latest.date, latest.image, {"cow": 0.9}, boxes=self._boxes),
            )
        return out


class _FakeMedia:
    def image(self, event, kind, individuals=(), extra_boxes=()):
        from aidetector.adapters.media.images import draw_boxes
        img = (
            draw_boxes(event.best, individuals=individuals, extra_boxes=extra_boxes)
            if kind == "annotated"
            else event.best.image
        )
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        return buf.tobytes()

    def video(self, event, width=1280, crf=28, padding=0.1):
        return b"fake-mp4-bytes"


class _FakeYoloBox:
    def __init__(self, cls_id: int, conf: float, xyxy: tuple[float, float, float, float]):
        self.cls = np.array([cls_id], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)
        self.xyxy = np.array([xyxy], dtype=np.float32)


class _FakeYoloBoxes(list):
    def cpu(self):
        return self


class _FakeYoloModel:
    def __init__(self, names: dict[int, str], detections_per_frame: list[list[_FakeYoloBox]]):
        self.names = names
        self._dets = detections_per_frame

    def predict(self, images, **kwargs):
        out = []
        for idx in range(len(images)):
            boxes = self._dets[idx] if idx < len(self._dets) else []
            out.append(SimpleNamespace(boxes=_FakeYoloBoxes(boxes)))
        return out


def _make_event(
    source: str,
    label: str,
    score: float,
    box: BoundingBox,
    n_frames: int = 4,
) -> DetectionEvent:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    t0 = datetime(2026, 12, 17, 13, 0, 0)
    obs = tuple(
        Observation(
            t0 + timedelta(seconds=i),
            img,
            {label: score},
            boxes=(box,),
        )
        for i in range(n_frames)
    )
    return DetectionEvent(source, obs)


class VerifierAndFingerprintTests(unittest.TestCase):
    def test_two_stage_interval_and_preview_merge(self):
        cow_box = BoundingBox(10, 10, 150, 150, "cow", 0.9, track_id=7, outline=((10, 10), (150, 150)))
        runner = _FakeRunner("calvingcatcher-v1", ("legs",), {"legs": 0.92}, np.ones(8, dtype=np.float32))
        cfg = ClassifierConfig(model="dummy.onnx", confidence={"legs": 0.7}, interval=60.0)
        stage1_seen = []
        preview_seen = []
        det = TwoStageDetector(
            _FakeStage1((cow_box,)),
            [(runner, cfg, None)],
            on_stage1=lambda s, o: stage1_seen.append((s, o)),
            on_preview=lambda s, o: preview_seen.append((s, o)),
        )
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        frame1 = {"cam1": (Frame(datetime(2026, 12, 17, 13, 0, 0), img),)}
        frame2 = {"cam1": (Frame(datetime(2026, 12, 17, 13, 0, 1), img),)}

        out1 = det.detect(frame1)
        out2 = det.detect(frame2)

        self.assertEqual(runner.calls, 1)  # 2nd frame throttled by interval=60s
        self.assertEqual(len(stage1_seen), 2)  # TrackIdentifier got BOTH frames
        self.assertEqual(len(preview_seen), 2)  # LivePreview got BOTH frames
        self.assertEqual(len(preview_seen[0][1].boxes), 2)  # cow + legs merged
        self.assertEqual(len(preview_seen[1][1].boxes), 1)  # cow outline kept even when classifier skipped
        self.assertIn("legs", out1["cam1"][-1].confidence)
        self.assertEqual(out2["cam1"][-1].confidence, {})

    def test_fingerprint_bank_match_backfill_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            det_dir = root / "detections"
            status_path = root / "fingerprints_status.json"

            emb_neg = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            emb_pos = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            runner_neg = _FakeRunner("calvingcatcher-v1", ("legs",), {"legs": 0.9}, emb_neg)

            # Create an older reviewed 👎 event WITHOUT fingerprint.json to test lazy backfill
            old_dir = det_dir / "calvings_dinov2" / "unvalidated" / "2026-12-17T07-39-00.000000"
            old_dir.mkdir(parents=True)
            img = np.full((240, 320, 3), 80, dtype=np.uint8)
            cv2.imwrite(str(old_dir / "clean.jpg"), img)
            cam_src = "rtsp://example/cam6"
            meta = {
                "timestamp": "2026-12-17T07-39-00.000000",
                "camera": camera_id(cam_src),
                "validated": None,
                "confidence": 0.95,
                "confidences": {"legs": 0.95},
                "detections": 10,
                "start": "2026-12-17T07:39:00",
                "end": "2026-12-17T07:39:20",
                "duration": 20.0,
                "crop": {"x1": 20, "y1": 20, "x2": 180, "y2": 180},
                "review": {"validated": False, "source": "web", "reviewed_at": "2026-12-17T08:00:00Z"},
            }
            (old_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

            # Also create an approved 👍 event WITH fingerprint.json
            pos_dir = det_dir / "calvings_dinov2" / "approved" / "2026-12-17T09-03-00.000000"
            pos_dir.mkdir(parents=True)
            pos_meta = dict(meta, timestamp="2026-12-17T09-03-00.000000", review={"validated": True, "source": "web", "reviewed_at": "2026-12-17T09:05:00Z"})
            (pos_dir / "metadata.json").write_text(json.dumps(pos_meta), encoding="utf-8")
            (pos_dir / "fingerprint.json").write_text(
                json.dumps({
                    "version": 1,
                    "classifier": "calvingcatcher-v1",
                    "label": "legs",
                    "camera": camera_id(cam_src),
                    "score": 0.96,
                    "embedding": emb_pos.tolist(),
                }),
                encoding="utf-8",
            )

            bank = FingerprintBank(det_dir, status_path, lambda lbl: (runner_neg, 0.25))
            bank.sync(force=True)

            self.assertTrue((old_dir / "fingerprint.json").is_file())
            status = json.loads(status_path.read_text(encoding="utf-8"))
            self.assertEqual(status["total_approved"], 1)
            self.assertEqual(status["total_rejected"], 1)

            # New event matching 👎 prototype -> REJECTED
            ev = _make_event(cam_src, "legs", 0.91, BoundingBox(20, 20, 180, 180, "legs", 0.91))
            fp = bank.compute_event_fingerprint(ev)
            assert fp is not None
            match = bank.match(fp, FingerprintConfig())
            self.assertEqual(match.verdict, "rejected")
            self.assertIn("👎", match.detail or "")

    def test_yolo_verifier_and_composite_and_disk_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            det_dir = root / "detections"
            status_path = root / "fingerprints_status.json"
            emb = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
            runner = _FakeRunner("calvingcatcher-v1", ("legs",), {"legs": 0.9}, emb)
            bank = FingerprintBank(det_dir, status_path, lambda lbl: (runner, 0.25))

            rule = YoloVerifierRule(
                model="CalvingcatcherV11.pt",
                classes=("legs", "waterbag"),
                confirm_classes=("legs", "waterbag"),
                confidence=0.30,
                min_hits=2,
            )
            yolo_val = YoloEventValidator((rule,), {"CalvingcatcherV11.pt": "CalvingcatcherV11.pt"})
            # Inject fake YOLO model confirming 3 of 4 frames overlapping the cow box
            yolo_val._models["CalvingcatcherV11.pt"] = _FakeYoloModel(
                {0: "legs", 1: "waterbag"},
                [
                    [_FakeYoloBox(0, 0.72, (40, 40, 120, 120))],
                    [_FakeYoloBox(0, 0.68, (40, 40, 120, 120))],
                    [_FakeYoloBox(1, 0.55, (40, 40, 120, 120))],
                    [],
                ],
            )
            comp = CompositeEventValidator(
                VerifierConfig(yolo=(rule,)),
                bank,
                yolo_val,
            )

            ev = _make_event("rtsp://example/cam6", "legs", 0.91, BoundingBox(20, 20, 180, 180, "legs", 0.91))
            val = comp.validate(ev)
            self.assertEqual(val.status, ValidationStatus.APPROVED)
            self.assertIn("YOLO bevestigd", val.detail or "")
            self.assertEqual(len(val.boxes), 1)
            self.assertEqual(val.boxes[0].label, "YOLO: legs")

            # Export to disk and verify both metadata.json (with verification_note) and fingerprint.json
            exporter = DiskExporter(
                DiskConfig(directory="calvings_dinov2"),
                det_dir,
                _FakeMedia(),
                fingerprint_provider=bank.get_for_export,
            )
            res = EventResult(ev, val, "a" * 32)
            exporter.export(res)

            archived = list((det_dir / "calvings_dinov2" / "approved").iterdir())
            self.assertEqual(len(archived), 1)
            meta = EventMetadata.model_validate_json((archived[0] / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta.verification_note, val.detail)
            fp_saved = json.loads((archived[0] / "fingerprint.json").read_text(encoding="utf-8"))
            self.assertEqual(fp_saved["label"], "legs")
            self.assertEqual(len(fp_saved["embedding"]), 4)

            # Now test YOLO rejection (0 detections)
            yolo_val._models["CalvingcatcherV11.pt"] = _FakeYoloModel({0: "legs"}, [[], [], [], []])
            val_rej = comp.validate(ev)
            self.assertEqual(val_rej.status, ValidationStatus.REJECTED)
            self.assertIn("YOLO afgekeurd", val_rej.detail or "")

    def test_fast_byte_tracker_persistence_and_recovery(self):
        from aidetector.adapters.inference.fast_tracker import FastByteTracker

        trk = FastByteTracker(high_thresh=0.25, low_thresh=0.10, new_track_thresh=0.25)
        boxes1 = np.array([[10, 10, 110, 110], [200, 50, 320, 170]], dtype=np.float32)
        scores1 = np.array([0.9, 0.85], dtype=np.float32)
        cls1 = np.array([19, 19], dtype=np.int64)
        ids1 = trk.update(boxes1, scores1, cls1, dt=0.2)
        self.assertEqual(ids1.tolist(), [1, 2])

        # Slight movement on frame 2 -> keeps exact IDs
        boxes2 = np.array([[15, 12, 115, 112], [205, 52, 325, 172]], dtype=np.float32)
        ids2 = trk.update(boxes2, scores1, cls1, dt=0.2)
        self.assertEqual(ids2.tolist(), [1, 2])

        # Frame 3: cow 2 drops to low confidence (0.15) -> ByteTrack stage 2 recovers it!
        scores3 = np.array([0.88, 0.15], dtype=np.float32)
        ids3 = trk.update(boxes2 + 3.0, scores3, cls1, dt=0.2)
        self.assertEqual(ids3.tolist(), [1, 2])

        # Frame 4: cow 2 briefly occluded (empty), then reappears on frame 5 -> keeps ID 2
        trk.update(boxes2[:1] + 5.0, np.array([0.9], dtype=np.float32), np.array([19], dtype=np.int64), dt=0.2)
        ids5 = trk.update(boxes2 + 6.0, scores1, cls1, dt=0.2)
        self.assertEqual(ids5.tolist(), [1, 2])

        # Medium-confidence cow (0.28) with slight motion must keep its ID (not reset/flood sightings)
        ids6 = trk.update(boxes2 + 12.0, np.array([0.28, 0.28], dtype=np.float32), cls1, dt=0.2)
        self.assertEqual(ids6.tolist(), [1, 2])

    def test_detector_config_auto_enables_fast_tracker_for_classifiers(self):
        from aidetector.configuration import DetectorConfig

        standalone = DetectorConfig.model_validate(
            {
                "detection": {"source": "0"},
                "yolo": {"model": "yolo.pt", "tracking": True},
            }
        )
        assert standalone.yolo is not None
        self.assertFalse(standalone.yolo.fast_tracker)

        two_stage = DetectorConfig.model_validate(
            {
                "detection": {"source": "0"},
                "yolo": {"model": "yolo.pt", "tracking": True},
                "classifier": {"model": "clf.onnx"},
            }
        )
        assert two_stage.yolo is not None
        self.assertTrue(two_stage.yolo.fast_tracker)

        explicit_off = DetectorConfig.model_validate(
            {
                "detection": {"source": "0"},
                "yolo": {"model": "yolo.pt", "tracking": True, "fast_tracker": False},
                "classifier": {"model": "clf.onnx"},
            }
        )
        assert explicit_off.yolo is not None
        self.assertFalse(explicit_off.yolo.fast_tracker)

    def test_register_gray_wait_false_never_blocks_on_gray_lock(self):
        import threading
        import time

        from aidetector.adapters.individuals import register as register_module
        from aidetector.adapters.individuals.records import Given, SightingRecord
        from tests.adapters.individuals.helpers import register_of

        class _ConstModel:
            key = "const"
            providers = ("CPUExecutionProvider",)

            def embed(self, images):
                return np.tile(
                    np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (len(images), 1)
                )

        orig_max = register_module.SYNC_THRESHOLD_MAX
        register_module.SYNC_THRESHOLD_MAX = 1
        try:
            with tempfile.TemporaryDirectory() as tmp:
                reg = register_of(Path(tmp))
                reg.model = _ConstModel()  # type: ignore[assignment]
                img = np.full((32, 32, 3), 80, np.uint8)
                for i, cow_name in enumerate(("10", "20")):
                    sid = f"{i:032x}"
                    rec = SightingRecord(
                        id=sid,
                        camera="a" * 12,
                        label="cow",
                        track=i + 1,
                        seen=f"2026-10-0{i + 1}T12:00:00",
                        crops=1,
                        monochrome=True,
                    )
                    reg.save(
                        rec,
                        [img],
                        np.array([[1.0, 0.0, 0.0, 0.0]], np.float32),
                        Given(name=cow_name, by="person"),
                    )
                known = reg.known()

                entered = threading.Event()
                release = threading.Event()

                def slow_build_gray(_k, **_kw):
                    entered.set()
                    release.wait(timeout=3.0)
                    return known.gallery, 0.5

                reg._build_gray = slow_build_gray  # type: ignore[method-assign]
                try:
                    t0 = time.monotonic()
                    first = reg.gray(known, wait=False)
                    self.assertIsNone(first)
                    self.assertTrue(entered.wait(timeout=2.0))
                    # Calling gray(wait=False) while _gray_lock is held must return immediately.
                    t1 = time.monotonic()
                    second = reg.gray(known, wait=False)
                    elapsed = time.monotonic() - t1
                    self.assertIsNone(second)
                    self.assertLess(elapsed, 0.25)
                    self.assertLess(time.monotonic() - t0, 2.0)
                finally:
                    release.set()
                    reg.close()
        finally:
            register_module.SYNC_THRESHOLD_MAX = orig_max

    def test_two_stage_event_identifies_tracked_cow_and_puts_id_in_box_label(self):
        from aidetector.adapters.individuals.tracking import TrackIdentifier
        from aidetector.adapters.media.images import draw_boxes
        from aidetector.domain.models import Candidate, Individual
        from tests.adapters.individuals.helpers import register_of

        with tempfile.TemporaryDirectory() as tmp:
            reg = register_of(Path(tmp))
            try:
                ident = TrackIdentifier(reg)
                img = np.zeros((160, 240, 3), dtype=np.uint8)
                t0 = datetime(2026, 12, 17, 17, 56, 0)
                # Stage 1 watches cow track_id=42
                cow_obs = Observation(
                    t0,
                    img,
                    {"cow": 0.92},
                    (BoundingBox(30, 30, 180, 140, "cow", 0.92, track_id=42),),
                )
                ident.observe("rtsp://example/cam1", cow_obs)
                # Stage 2 produces a waterbag event carrying the same cow's track_id=42
                stage2_obs = Observation(
                    datetime(2026, 12, 17, 17, 56, 5),
                    img,
                    {"waterbag": 0.99},
                    (BoundingBox(30, 30, 180, 140, "waterbag", 0.99, track_id=42),),
                )
                ev = DetectionEvent("rtsp://example/cam1", (stage2_obs,))
                found = ident._event_tracks(ev)
                self.assertIn(42, found)

                # Verify bounding box text includes cow number / candidate(s)
                ind = Individual(
                    42,
                    "cow",
                    "a" * 32,
                    (Candidate("108", 0.31), Candidate("36", 0.22)),
                    recognised=False,
                    place=(0.125, 0.1875, 0.75, 0.875),
                )
                rendered = draw_boxes(
                    stage2_obs,
                    individuals=(ind,),
                    extra_boxes=(BoundingBox(50, 50, 120, 110, "YOLO: waterbag", 0.68),),
                )
                self.assertEqual(rendered.shape, img.shape)
                self.assertTrue(np.any(rendered != 0))
            finally:
                reg.close()

    def test_register_persists_and_reuses_threshold_cache_across_restarts(self):
        from aidetector.adapters.individuals.register import THRESHOLDS_CACHE_FILE
        from tests.adapters.individuals.helpers import register_of

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg1 = register_of(root)
            try:
                reg1._cached_colour_threshold = 0.3129
                reg1._cached_colour_names = 80
                reg1._cached_colour_at = 1_766_000_000.0
                reg1._cached_gray_threshold = 0.5043
                reg1._cached_gray_names = 80
                reg1._cached_gray_at = 1_766_000_000.0
                reg1._save_threshold_cache()
                cache_path = reg1.directory / THRESHOLDS_CACHE_FILE
                self.assertTrue(cache_path.is_file())
            finally:
                reg1.close()

            # A fresh Register instance loads both cached thresholds immediately
            reg2 = register_of(root)
            try:
                self.assertAlmostEqual(reg2._cached_colour_threshold, 0.3129, places=4)
                self.assertAlmostEqual(reg2._cached_gray_threshold, 0.5043, places=4)
                # Daytime same-size established herd skips recalibration
                self.assertFalse(
                    reg2._should_recalibrate(
                        reg2._cached_colour_threshold,
                        reg2._cached_colour_names,
                        reg2._cached_colour_at,
                        80,
                        now_ts=1_766_000_060.0,
                        local_now=datetime(2026, 12, 18, 14, 0, 0),
                    )
                )
                # Nightly 03:00 window after >= 20h triggers recalibration
                self.assertTrue(
                    reg2._should_recalibrate(
                        reg2._cached_colour_threshold,
                        reg2._cached_colour_names,
                        reg2._cached_colour_at,
                        80,
                        now_ts=1_766_000_000.0 + 21 * 3600,
                        local_now=datetime(2026, 12, 19, 3, 15, 0),
                    )
                )
            finally:
                reg2.close()


if __name__ == "__main__":
    unittest.main()
