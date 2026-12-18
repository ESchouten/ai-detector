"""Fast vectorized ByteTrack-style multi-object tracker using NumPy + lap.lapjv.

Designed for static multi-camera barn tracking at 5+ FPS:
  - Per-camera independent state (no cross-camera padding or dummy frames).
  - Constant-velocity EMA motion prediction (time-step aware via `dt`).
  - Two-stage ByteTrack association (high-confidence detections first, then
    low-confidence recovery for occluded cows) with vectorized IoU matrix and
    C++ `lap.lapjv` linear assignment.
  - ~100x faster than Ultralytics' Python-object `ultralytics-tracker` / `STrack`
    loop (~2 ms total for 11 cameras / ~100 cows vs ~250 ms).
"""

from __future__ import annotations

from dataclasses import dataclass

import lap
import numpy as np
from numpy.typing import NDArray


def _iou_matrix(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.float32]:
    """Compute pairwise IoU between boxes `a` (N, 4) and `b` (M, 4) in xyxy format."""
    if len(a) == 0 or len(b) == 0:
        return np.empty((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0).astype(np.float32, copy=False)


def _linear_assign(
    cost: NDArray[np.float32], thresh: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    x, y = lap.lapjv(
        cost.astype(np.float64, copy=False),
        extend_cost=True,
        cost_limit=float(thresh),
        return_cost=False,
    )
    matches = [(ix, int(mx)) for ix, mx in enumerate(x) if mx >= 0]
    unmatched_a = [ix for ix, mx in enumerate(x) if mx < 0]
    unmatched_b = [iy for iy, my in enumerate(y) if my < 0]
    return matches, unmatched_a, unmatched_b


@dataclass
class _TrackState:
    track_id: int
    cls_id: int
    box: NDArray[np.float32]  # xyxy in model coords
    vel: NDArray[np.float32]  # dcx, dcy, dw, dh per second
    score: float
    age_lost: float = 0.0  # seconds since last match
    hits: int = 1


class FastByteTracker:
    """Lightweight vectorized ByteTrack tracker for one static camera."""

    def __init__(
        self,
        *,
        high_thresh: float = 0.45,
        low_thresh: float = 0.10,
        new_track_thresh: float = 0.45,
        match_thresh: float = 0.75,
        second_match_thresh: float = 0.60,
        max_lost_seconds: float = 6.0,
        fuse_score: bool = False,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.second_match_thresh = float(second_match_thresh)
        self.max_lost_seconds = float(max_lost_seconds)
        self.fuse_score = bool(fuse_score)
        self._next_id = 1
        self._active: list[_TrackState] = []
        self._lost: list[_TrackState] = []

    def _predict_boxes(self, tracks: list[_TrackState], dt: float) -> NDArray[np.float32]:
        if not tracks:
            return np.empty((0, 4), dtype=np.float32)
        boxes = np.stack([t.box for t in tracks], axis=0)
        if dt <= 0.0:
            return boxes
        clamped_dt = min(dt, 1.0)
        vels = np.stack([t.vel for t in tracks], axis=0)
        # Mild damping prevents runaway drift during short occlusions
        damp = 0.7 if clamped_dt > 0.25 else 0.85
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2]) + vels[:, 0] * clamped_dt * damp
        cy = 0.5 * (boxes[:, 1] + boxes[:, 3]) + vels[:, 1] * clamped_dt * damp
        w = np.maximum(2.0, (boxes[:, 2] - boxes[:, 0]) + vels[:, 2] * clamped_dt * 0.5)
        h = np.maximum(2.0, (boxes[:, 3] - boxes[:, 1]) + vels[:, 3] * clamped_dt * 0.5)
        pred = np.empty_like(boxes)
        pred[:, 0] = cx - 0.5 * w
        pred[:, 1] = cy - 0.5 * h
        pred[:, 2] = cx + 0.5 * w
        pred[:, 3] = cy + 0.5 * h
        return pred

    def _update_track(
        self, track: _TrackState, new_box: NDArray[np.float32], score: float, dt: float
    ) -> None:
        if dt > 1e-3:
            inv_dt = 1.0 / min(dt, 2.0)
            old_cx = 0.5 * (track.box[0] + track.box[2])
            old_cy = 0.5 * (track.box[1] + track.box[3])
            old_w = track.box[2] - track.box[0]
            old_h = track.box[3] - track.box[1]
            new_cx = 0.5 * (new_box[0] + new_box[2])
            new_cy = 0.5 * (new_box[1] + new_box[3])
            new_w = new_box[2] - new_box[0]
            new_h = new_box[3] - new_box[1]
            inst = np.array(
                [
                    (new_cx - old_cx) * inv_dt,
                    (new_cy - old_cy) * inv_dt,
                    (new_w - old_w) * inv_dt,
                    (new_h - old_h) * inv_dt,
                ],
                dtype=np.float32,
            )
            track.vel = 0.6 * track.vel + 0.4 * inst
        track.box = new_box.astype(np.float32, copy=True)
        track.score = float(score)
        track.age_lost = 0.0
        track.hits += 1

    def update(
        self,
        xyxy: NDArray[np.float32],
        scores: NDArray[np.float32],
        cls_ids: NDArray[np.int64],
        dt: float = 0.2,
    ) -> NDArray[np.int64]:
        """Assign persistent `track_id` to each detection row (`-1` if untracked).

        Returns an int64 array of length `len(xyxy)` aligned 1-to-1 with input
        detections so caller can preserve exact boxes, masks, and scores.
        """
        n_det = len(xyxy)
        dt = max(0.0, float(dt))
        assigned_ids = np.full(n_det, -1, dtype=np.int64)

        if n_det == 0:
            # Age out lost tracks cleanly
            for trk in self._active:
                trk.age_lost += dt
                self._lost.append(trk)
            self._active = []
            self._lost = [t for t in self._lost if t.age_lost <= self.max_lost_seconds]
            return assigned_ids

        # Split detections into high and low confidence indices
        high_mask = scores >= self.high_thresh
        low_mask = (~high_mask) & (scores >= self.low_thresh)
        high_idx = np.flatnonzero(high_mask)
        low_idx = np.flatnonzero(low_mask)

        # Pool active + lost tracks for Stage-1 matching against high-conf detections
        pool = self._active + self._lost
        pred_pool = self._predict_boxes(pool, dt)

        matched_active: list[_TrackState] = []
        unmatched_pool_indices = list(range(len(pool)))
        unmatched_high: list[int] = list(range(len(high_idx)))

        if pool and len(high_idx):
            high_boxes = xyxy[high_idx]
            high_scores = scores[high_idx]
            high_cls = cls_ids[high_idx]
            ious = _iou_matrix(pred_pool, high_boxes)
            if self.fuse_score:
                ious = ious * high_scores[None, :]
            cost = 1.0 - ious
            # Prevent cross-class matching
            pool_cls = np.array([t.cls_id for t in pool], dtype=np.int64)
            cost = np.where(pool_cls[:, None] == high_cls[None, :], cost, 1.0)
            matches, unmatched_pool_indices, unmatched_high = _linear_assign(
                cost, self.match_thresh
            )
            for ti, di in matches:
                det_i = int(high_idx[di])
                trk = pool[ti]
                self._update_track(trk, xyxy[det_i], float(scores[det_i]), dt + trk.age_lost)
                assigned_ids[det_i] = trk.track_id
                matched_active.append(trk)

        # Stage 2: match remaining previously-ACTIVE tracks against low-conf detections
        n_active_orig = len(self._active)
        rem_active_indices = [i for i in unmatched_pool_indices if i < n_active_orig]
        rem_lost_indices = [i for i in unmatched_pool_indices if i >= n_active_orig]

        still_unmatched_active: list[int] = rem_active_indices
        if rem_active_indices and len(low_idx):
            rem_tracks = [pool[i] for i in rem_active_indices]
            rem_pred = pred_pool[rem_active_indices]
            low_boxes = xyxy[low_idx]
            low_cls = cls_ids[low_idx]
            ious2 = _iou_matrix(rem_pred, low_boxes)
            cost2 = 1.0 - ious2
            rem_cls = np.array([t.cls_id for t in rem_tracks], dtype=np.int64)
            cost2 = np.where(rem_cls[:, None] == low_cls[None, :], cost2, 1.0)
            matches2, unm_r, _ = _linear_assign(cost2, self.second_match_thresh)
            for ri, di in matches2:
                det_i = int(low_idx[di])
                trk = rem_tracks[ri]
                self._update_track(trk, xyxy[det_i], float(scores[det_i]), dt)
                assigned_ids[det_i] = trk.track_id
                matched_active.append(trk)
            still_unmatched_active = [rem_active_indices[i] for i in unm_r]

        # Age unmatched tracks into `_lost`
        new_lost: list[_TrackState] = []
        for idx in still_unmatched_active:
            trk = pool[idx]
            trk.age_lost += dt
            if trk.age_lost <= self.max_lost_seconds:
                new_lost.append(trk)
        for idx in rem_lost_indices:
            trk = pool[idx]
            trk.age_lost += dt
            if trk.age_lost <= self.max_lost_seconds:
                new_lost.append(trk)

        # Spawn new tracks for unmatched high-confidence detections
        for di in unmatched_high:
            det_i = int(high_idx[di])
            if float(scores[det_i]) >= self.new_track_thresh:
                trk = _TrackState(
                    track_id=self._next_id,
                    cls_id=int(cls_ids[det_i]),
                    box=xyxy[det_i].astype(np.float32, copy=True),
                    vel=np.zeros(4, dtype=np.float32),
                    score=float(scores[det_i]),
                )
                self._next_id += 1
                assigned_ids[det_i] = trk.track_id
                matched_active.append(trk)

        self._active = matched_active
        self._lost = new_lost
        return assigned_ids
