"""Local post-event verification: farmer 👍/👎 FingerprintBank + specialist YOLO verification.

Runs only when a Stage-2 DINOv2 event completes (a few times per day, not every frame):
  1. Computes the 768-D L2-normalized DINOv2 embedding of the event's winning crop.
  2. Checks the farmer's local FingerprintBank built from 👍/👎 reviews in `detections/**/metadata.json`.
     - Strong match with a previous 👎 → immediately REJECTED (silenced from Telegram, archived in `rejected/`).
     - Strong match with a previous 👍 → immediately APPROVED (farmer feedback overrides YOLO uncertainty).
  3. Otherwise runs the matching specialist YOLO verifier (e.g. CalvingcatcherV11 / cowcatcherV17.2)
     on up to 5 peak frames of the event to confirm or reject before Telegram alert delivery.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.inference.classifier import (
    OnnxClassifier,
    TrtClassifier,
    expand_box,
)
from aidetector.application.ports import EventValidator, camera_id
from aidetector.configuration import (
    FingerprintConfig,
    VerifierConfig,
    YoloVerifierRule,
)
from aidetector.domain.models import (
    BoundingBox,
    DetectionEvent,
    Observation,
    ValidationResult,
    ValidationStatus,
)

logger = logging.getLogger(__name__)

StageLookup = Callable[[str], tuple[TrtClassifier | OnnxClassifier, float] | None]


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _decode_observation_image(obs: Observation) -> NDArray[np.uint8] | None:
    if obs.image is not None:
        return obs.image
    if obs.encoded_image is not None:
        buf = np.frombuffer(obs.encoded_image, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            return np.asarray(img, dtype=np.uint8)
    return None


def _winning_label_and_box(obs: Observation) -> tuple[str | None, BoundingBox | None, float]:
    if not obs.confidence:
        return None, None, 0.0
    label, score = max(obs.confidence.items(), key=lambda kv: kv[1])
    best_box: BoundingBox | None = None
    best_box_score = -1.0
    for box in obs.boxes:
        if box.label == label and (box.confidence or 0.0) > best_box_score:
            best_box = box
            best_box_score = box.confidence or 0.0
    if best_box is None and obs.boxes:
        best_box = obs.enclosing_box
    return label, best_box, float(score)


def _boxes_overlap(
    ax1: float,
    ay1: float,
    ax2: float,
    ay2: float,
    bx1: float,
    by1: float,
    bx2: float,
    by2: float,
) -> bool:
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


@dataclass(frozen=True)
class EventFingerprint:
    classifier: str
    label: str
    camera: str
    score: float
    embedding: NDArray[np.float32]

    def to_record(self, detail: str | None = None) -> dict:
        return {
            "version": 1,
            "classifier": self.classifier,
            "label": self.label,
            "camera": self.camera,
            "score": round(self.score, 4),
            "embedding": [round(float(v), 6) for v in self.embedding.tolist()],
            "verdict_detail": detail,
        }


@dataclass(frozen=True)
class _Prototype:
    classifier: str
    label: str
    camera: str
    approved: bool
    timestamp: str
    embedding: NDArray[np.float32]


@dataclass(frozen=True)
class FingerprintMatch:
    verdict: str | None  # "approved" | "rejected" | None
    sim_pos: float
    sim_neg: float
    matched_timestamp: str | None
    detail: str | None


class FingerprintBank:
    """In-memory prototype bank synced lazily from farmer 👍/👎 reviews in detections/."""

    def __init__(
        self,
        detections_dir: Path,
        status_path: Path,
        stage_lookup: StageLookup,
    ):
        self.detections_dir = detections_dir
        self.status_path = status_path
        self._stage_lookup = stage_lookup
        self._lock = Lock()
        self._cache: dict[Path, tuple[float, _Prototype | None]] = {}
        self._recent_matches: deque[dict] = deque(maxlen=20)
        self._pending_by_event: dict[tuple[str, str], dict] = {}
        self._last_sync = 0.0

    def compute_event_fingerprint(self, event: DetectionEvent) -> EventFingerprint | None:
        best = event.best
        label, box, score = _winning_label_and_box(best)
        if label is None or box is None:
            return None
        stage = self._stage_lookup(label)
        if stage is None:
            return None
        runner, padding = stage
        if not runner.has_embedding:
            return None
        img = _decode_observation_image(best)
        if img is None:
            return None
        h, w = img.shape[:2]
        px1, py1, px2, py2 = expand_box(box.x1, box.y1, box.x2, box.y2, padding, w, h)
        crop = img[py1:py2, px1:px2]
        if crop.size == 0:
            return None
        _, emb = runner.predict_crop_with_embedding(crop)
        if emb is None:
            return None
        return EventFingerprint(
            classifier=runner.name,
            label=label,
            camera=camera_id(event.source),
            score=score,
            embedding=emb,
        )

    def remember_for_export(
        self, event: DetectionEvent, fp: EventFingerprint, detail: str | None
    ) -> None:
        key = (event.source, event.start.isoformat())
        with self._lock:
            if len(self._pending_by_event) > 64:
                self._pending_by_event.clear()
            self._pending_by_event[key] = fp.to_record(detail)

    def get_for_export(self, event: DetectionEvent) -> dict | None:
        key = (event.source, event.start.isoformat())
        with self._lock:
            return self._pending_by_event.get(key)

    def sync(self, *, force: bool = False) -> None:
        now = monotonic()
        if not force and (now - self._last_sync) < 3.0:
            return
        with self._lock:
            self._sync_locked()
            self._last_sync = monotonic()

    def _sync_locked(self) -> None:
        if not self.detections_dir.is_dir():
            self._write_status_locked()
            return
        seen: set[Path] = set()
        changed = False
        for category in self.detections_dir.iterdir():
            if category.name.startswith(".") or not category.is_dir():
                continue
            for stage in category.iterdir():
                if stage.name.startswith(".") or not stage.is_dir():
                    continue
                for event_dir in stage.iterdir():
                    if event_dir.name.startswith(".") or not event_dir.is_dir():
                        continue
                    meta_path = event_dir / "metadata.json"
                    if not meta_path.is_file():
                        continue
                    seen.add(meta_path)
                    try:
                        mtime = meta_path.stat().st_mtime
                    except OSError:
                        continue
                    cached = self._cache.get(meta_path)
                    if cached is not None and cached[0] == mtime:
                        continue
                    proto = self._load_reviewed_prototype(event_dir, meta_path)
                    self._cache[meta_path] = (mtime, proto)
                    changed = True

        gone = set(self._cache) - seen
        if gone:
            for key in gone:
                del self._cache[key]
            changed = True

        if changed or not self.status_path.is_file():
            self._write_status_locked()

    def _load_reviewed_prototype(
        self, event_dir: Path, meta_path: Path
    ) -> _Prototype | None:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        review = meta.get("review")
        if not isinstance(review, dict) or not isinstance(review.get("validated"), bool):
            return None
        approved = bool(review["validated"])
        timestamp = str(meta.get("timestamp") or event_dir.name)
        camera = str(meta.get("camera") or "")
        fp_path = event_dir / "fingerprint.json"
        record: dict | None = None
        if fp_path.is_file():
            try:
                record = json.loads(fp_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record = None

        if record is None or not isinstance(record.get("embedding"), list):
            record = self._backfill_fingerprint(event_dir, meta, fp_path)
            if record is None:
                return None

        emb = np.asarray(record["embedding"], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-12:
            return None
        emb = emb / norm
        return _Prototype(
            classifier=str(record.get("classifier") or ""),
            label=str(record.get("label") or ""),
            camera=str(record.get("camera") or camera),
            approved=approved,
            timestamp=timestamp,
            embedding=emb,
        )

    def _backfill_fingerprint(
        self, event_dir: Path, meta: dict, fp_path: Path
    ) -> dict | None:
        """Lazily compute and persist fingerprint.json for older reviewed events missing one."""
        confidences = meta.get("confidences") or {}
        if not isinstance(confidences, dict) or not confidences:
            return None
        label, score = max(confidences.items(), key=lambda kv: float(kv[1]))
        stage = self._stage_lookup(str(label))
        if stage is None:
            return None
        runner, padding = stage
        if not runner.has_embedding:
            return None
        clean_path = event_dir / "clean.jpg"
        crop_meta = meta.get("crop")
        if not clean_path.is_file() or not isinstance(crop_meta, dict):
            return None
        img = cv2.imread(str(clean_path))
        if img is None:
            return None
        h, w = img.shape[:2]
        px1, py1, px2, py2 = expand_box(
            int(crop_meta["x1"]),
            int(crop_meta["y1"]),
            int(crop_meta["x2"]),
            int(crop_meta["y2"]),
            padding,
            w,
            h,
        )
        crop = img[py1:py2, px1:px2]
        if crop.size == 0:
            return None
        try:
            _, emb = runner.predict_crop_with_embedding(crop)
        except Exception as err:
            logger.warning("Could not backfill fingerprint for %s: %s", event_dir.name, err)
            return None
        if emb is None:
            return None
        fp = EventFingerprint(
            classifier=runner.name,
            label=str(label),
            camera=str(meta.get("camera") or ""),
            score=float(score),
            embedding=emb,
        )
        record = fp.to_record(detail=meta.get("verification_note"))
        try:
            _atomic_write_json(fp_path, record)
        except OSError as err:
            logger.warning("Could not save backfilled fingerprint %s: %s", fp_path, err)
        logger.info(
            "Backfilled %s fingerprint for reviewed event %s (%s)",
            "👍" if meta.get("review", {}).get("validated") else "👎",
            event_dir.name,
            label,
        )
        return record

    def match(
        self, fp: EventFingerprint, config: FingerprintConfig
    ) -> FingerprintMatch:
        self.sync(force=True)
        with self._lock:
            prototypes = [
                proto
                for _, proto in self._cache.values()
                if proto is not None
                and proto.classifier == fp.classifier
                and proto.label == fp.label
            ]

        best_pos = 0.0
        best_pos_ts: str | None = None
        best_neg = 0.0
        best_neg_ts: str | None = None
        for proto in prototypes:
            if proto.embedding.shape != fp.embedding.shape:
                continue
            sim = float(np.dot(fp.embedding, proto.embedding))
            if proto.camera and proto.camera == fp.camera:
                sim = min(1.0, sim + float(config.same_camera_bonus))
            if proto.approved:
                if sim > best_pos:
                    best_pos = sim
                    best_pos_ts = proto.timestamp
            else:
                if sim > best_neg:
                    best_neg = sim
                    best_neg_ts = proto.timestamp

        verdict: str | None = None
        matched_ts: str | None = None
        detail: str | None = None
        if best_neg >= config.neg_threshold and best_neg >= best_pos + config.margin:
            verdict = "rejected"
            matched_ts = best_neg_ts
            detail = f"Vingerafdruk 👎 {best_neg:.0%} match"
        elif best_pos >= config.pos_threshold and best_pos >= best_neg + config.margin:
            verdict = "approved"
            matched_ts = best_pos_ts
            detail = f"Vingerafdruk 👍 {best_pos:.0%} match"

        if verdict is not None:
            with self._lock:
                self._recent_matches.appendleft(
                    {
                        "at": datetime.now(UTC).isoformat(),
                        "label": fp.label,
                        "camera": fp.camera,
                        "verdict": verdict,
                        "similarity": round(best_neg if verdict == "rejected" else best_pos, 4),
                        "matched": matched_ts,
                        "detail": detail,
                    }
                )
                self._write_status_locked()

        return FingerprintMatch(
            verdict=verdict,
            sim_pos=best_pos,
            sim_neg=best_neg,
            matched_timestamp=matched_ts,
            detail=detail,
        )

    def _write_status_locked(self) -> None:
        by_label: dict[str, dict[str, int]] = {}
        total_approved = 0
        total_rejected = 0
        for _, proto in self._cache.values():
            if proto is None:
                continue
            bucket = by_label.setdefault(proto.label, {"approved": 0, "rejected": 0})
            if proto.approved:
                bucket["approved"] += 1
                total_approved += 1
            else:
                bucket["rejected"] += 1
                total_rejected += 1
        payload = {
            "version": 1,
            "updated_at": datetime.now(UTC).isoformat(),
            "total_approved": total_approved,
            "total_rejected": total_rejected,
            "by_label": by_label,
            "recent_matches": list(self._recent_matches),
        }
        try:
            _atomic_write_json(self.status_path, payload)
        except OSError as err:
            logger.warning("Could not write fingerprint status %s: %s", self.status_path, err)


class YoloEventValidator:
    """Verifies completed DINOv2 events on peak frames with specialist YOLO models."""

    def __init__(
        self,
        rules: tuple[YoloVerifierRule, ...],
        model_paths: dict[str, str],
    ):
        self.rules = rules
        self._model_paths = model_paths
        self._models: dict[str, object] = {}
        self._lock = Lock()

    def _get_model(self, model_key: str):
        with self._lock:
            model = self._models.get(model_key)
            if model is None:
                from ultralytics import YOLO

                resolved = self._model_paths[model_key]
                logger.info("Loading YOLO verifier model: %s", Path(resolved).name)
                model = YOLO(resolved)
                self._models[model_key] = model
            return model

    def _rule_for(self, label: str) -> YoloVerifierRule | None:
        for rule in self.rules:
            if not rule.classes or label in rule.classes:
                return rule
        return None

    def _sample_observations(
        self, event: DetectionEvent, label: str, max_frames: int
    ) -> list[tuple[Observation, NDArray[np.uint8]]]:
        scored = [
            obs for obs in event.observations if obs.confidence.get(label, 0.0) > 0.0
        ]
        if not scored:
            scored = [event.best]
        # Rank by label score descending, pick up to max_frames spread across the event
        if len(scored) <= max_frames:
            chosen = scored
        else:
            # Always include event.best plus evenly spaced high-scoring frames
            ranked = sorted(
                scored, key=lambda o: o.confidence.get(label, 0.0), reverse=True
            )
            top_pool = ranked[: max(max_frames * 2, len(ranked) // 2)]
            top_pool.sort(key=lambda o: o.date)
            indices = np.linspace(0, len(top_pool) - 1, max_frames).round().astype(int)
            chosen = [top_pool[i] for i in dict.fromkeys(indices.tolist())]
            if event.best not in chosen:
                chosen[-1] = event.best
        out: list[tuple[Observation, NDArray[np.uint8]]] = []
        for obs in chosen:
            img = _decode_observation_image(obs)
            if img is not None:
                out.append((obs, img))
        return out

    def validate(self, event: DetectionEvent) -> ValidationResult:
        label, _, _ = _winning_label_and_box(event.best)
        if label is None:
            return ValidationResult(ValidationStatus.UNVALIDATED)
        rule = self._rule_for(label)
        if rule is None:
            return ValidationResult(ValidationStatus.UNVALIDATED)

        samples = self._sample_observations(event, label, rule.max_frames)
        if not samples:
            return ValidationResult(
                ValidationStatus.UNVALIDATED,
                detail="YOLO verificatie: geen frames beschikbaar",
            )

        import torch

        model = self._get_model(rule.model)
        confirm_set = set(rule.confirm_classes) if rule.confirm_classes else {label}
        allow_anywhere = set(rule.allow_anywhere)

        def threshold_for(cls_name: str) -> float:
            if isinstance(rule.confidence, dict):
                return float(rule.confidence.get(cls_name, min(rule.confidence.values())))
            return float(rule.confidence)

        min_conf = (
            min(float(v) for v in rule.confidence.values())
            if isinstance(rule.confidence, dict)
            else float(rule.confidence)
        )
        # Use a slightly lower inference floor so we can also log near-miss max scores
        infer_conf = min(0.10, min_conf)
        use_cuda = torch.cuda.is_available()
        images = [img for _, img in samples]

        with self._lock:
            results = model.predict(
                images,
                imgsz=rule.imgsz,
                conf=infer_conf,
                device=0 if use_cuda else "cpu",
                half=use_cuda,
                verbose=False,
            )

        names = model.names
        hits = 0
        best_score = 0.0
        best_cls = label
        best_frame_yolo_boxes: list[BoundingBox] = []
        best_obs = event.best
        for (obs, img), res in zip(samples, results, strict=True):
            h, w = img.shape[:2]
            cow_boxes = [
                expand_box(b.x1, b.y1, b.x2, b.y2, rule.overlap_padding, w, h)
                for b in obs.boxes
                if b.label == label
            ]
            if not cow_boxes and obs.enclosing_box is not None:
                eb = obs.enclosing_box
                cow_boxes = [expand_box(eb.x1, eb.y1, eb.x2, eb.y2, rule.overlap_padding, w, h)]

            frame_hit = False
            is_best_frame = obs is best_obs or obs.date == best_obs.date
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                for b in boxes.cpu():
                    cls_id = int(b.cls.item())
                    cls_name = str(names[cls_id])
                    if cls_name not in confirm_set:
                        continue
                    score = float(b.conf.item())
                    x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
                    spatial_ok = (
                        cls_name in allow_anywhere
                        or not cow_boxes
                        or any(
                            _boxes_overlap(x1, y1, x2, y2, cx1, cy1, cx2, cy2)
                            for cx1, cy1, cx2, cy2 in cow_boxes
                        )
                    )
                    if not spatial_ok:
                        continue
                    if score > best_score:
                        best_score = score
                        best_cls = cls_name
                    if score >= threshold_for(cls_name):
                        frame_hit = True
                        if is_best_frame:
                            best_frame_yolo_boxes.append(
                                BoundingBox(
                                    int(round(x1)),
                                    int(round(y1)),
                                    int(round(x2)),
                                    int(round(y2)),
                                    f"YOLO: {cls_name}",
                                    score,
                                )
                            )
            if frame_hit:
                hits += 1

        needed = min(rule.min_hits, len(samples))
        confirmed = hits >= needed or best_score >= rule.high_confidence
        yolo_boxes_tuple = tuple(best_frame_yolo_boxes)
        if confirmed:
            detail = f"YOLO bevestigd: {best_cls} {best_score:.0%} ({hits}/{len(samples)})"
            logger.info("YOLO verifier APPROVED %s: %s", label, detail)
            return ValidationResult(
                ValidationStatus.APPROVED, detail=detail, boxes=yolo_boxes_tuple
            )
        detail = f"YOLO afgekeurd: max {best_cls} {best_score:.0%} ({hits}/{len(samples)})"
        logger.info("YOLO verifier REJECTED %s: %s", label, detail)
        return ValidationResult(
            ValidationStatus.REJECTED, detail=detail, boxes=yolo_boxes_tuple
        )


class CompositeEventValidator:
    """Runs FingerprintBank first, then YoloEventValidator, then optional fallback validator."""

    def __init__(
        self,
        config: VerifierConfig,
        fingerprint_bank: FingerprintBank | None,
        yolo_validator: YoloEventValidator | None,
        fallback: EventValidator | None = None,
    ):
        self.config = config
        self.fingerprint_bank = fingerprint_bank
        self.yolo_validator = yolo_validator
        self.fallback = fallback

    def validate(self, event: DetectionEvent) -> ValidationResult:
        fp: EventFingerprint | None = None
        if self.fingerprint_bank is not None:
            fp = self.fingerprint_bank.compute_event_fingerprint(event)

        if (
            fp is not None
            and self.fingerprint_bank is not None
            and self.config.fingerprint.enabled
        ):
            match = self.fingerprint_bank.match(fp, self.config.fingerprint)
            if match.verdict == "rejected":
                logger.info(
                    "FingerprintBank REJECTED %s (%s)", fp.label, match.detail
                )
                self.fingerprint_bank.remember_for_export(event, fp, match.detail)
                return ValidationResult(ValidationStatus.REJECTED, detail=match.detail)
            if match.verdict == "approved":
                logger.info(
                    "FingerprintBank APPROVED %s (%s)", fp.label, match.detail
                )
                self.fingerprint_bank.remember_for_export(event, fp, match.detail)
                return ValidationResult(ValidationStatus.APPROVED, detail=match.detail)

        if self.yolo_validator is not None:
            result = self.yolo_validator.validate(event)
            if fp is not None and self.fingerprint_bank is not None:
                self.fingerprint_bank.remember_for_export(event, fp, result.detail)
            if result.status is not ValidationStatus.UNVALIDATED or self.fallback is None:
                return result

        if self.fallback is not None:
            result = self.fallback.validate(event)
            if fp is not None and self.fingerprint_bank is not None:
                self.fingerprint_bank.remember_for_export(event, fp, result.detail)
            return result

        if fp is not None and self.fingerprint_bank is not None:
            self.fingerprint_bank.remember_for_export(event, fp, None)
        return ValidationResult(ValidationStatus.UNVALIDATED)
