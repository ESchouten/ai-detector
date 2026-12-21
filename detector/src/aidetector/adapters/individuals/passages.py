"""Causal pre-label passage logging for offline evaluation of individual re-ID.

Records what the standalone visual recognition model predicted for a track at
the exact instant an independent external label (identity provider departure or
tag reader agreement) arrived, scored strictly against the frozen pre-label
modality gallery with no given-name, carry-over, hysteresis or co-occurrence
assistance.

Output is append-only JSONL in `individuals/passages.jsonl`, rotated at
`PASSAGE_MAX_BYTES` to `individuals/passages.jsonl.1`. Records contain only
identifiers, timestamps, camera IDs, gallery counts and finite scores — never
images, embeddings, camera URLs or credentials.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Any, Literal, Protocol
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.scoring import (
    Gallery,
    runner_up_margin,
    usable_rows,
)

logger = logging.getLogger(__name__)

PASSAGE_SCHEMA_VERSION = 1
PASSAGE_FILE = "passages.jsonl"
PASSAGE_ROTATED = "passages.jsonl.1"
PASSAGE_MAX_BYTES = 16 * 1024 * 1024
PASSAGE_CANDIDATES = 3
PASSAGE_QUEUE_MAX = 512
PASSAGE_LOGGED_MAX = 4096

PassageEventKind = Literal["passage", "first_available"]
PassageSourceKind = Literal["provider", "reader"]


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _usable_matrix(vectors: NDArray[np.float32] | None) -> NDArray[np.float32]:
    if vectors is None or vectors.ndim != 2 or not len(vectors):
        return np.empty((0, 0), np.float32)
    mask = usable_rows(vectors)
    if not mask.any():
        return np.empty((0, vectors.shape[1]), np.float32)
    return vectors[mask]


def _usable_later(
    later_vectors: Sequence[NDArray[np.float32]], width: int
) -> NDArray[np.float32]:
    if not later_vectors:
        return np.empty((0, width), np.float32)
    stacked = np.stack(later_vectors).astype(np.float32, copy=False)
    if stacked.ndim != 2 or stacked.shape[1] != width:
        return np.empty((0, width), np.float32)
    mask = usable_rows(stacked)
    if not mask.any():
        return np.empty((0, width), np.float32)
    return stacked[mask]


def score_passage_vectors(
    *,
    event: PassageEventKind,
    passage_id: str,
    at: str,
    camera: str,
    track_id: int | None,
    label: str,
    source_kind: PassageSourceKind,
    by: str,
    place: str | None,
    truth: str,
    sighting_id: str | None,
    monochrome: bool | None,
    vectors: NDArray[np.float32] | None,
    later_vectors: Sequence[NDArray[np.float32]],
    has_model: bool,
    colour_gallery: Gallery,
    colour_threshold: float | None,
    gray_gallery: Gallery | None,
    gray_threshold: float | None,
    gray_stale: bool | None,
    known_sightings: int,
    already_labelled: bool,
    self_enrolled: bool,
    passage_at: str | None = None,
) -> dict[str, Any]:
    """Build a causal pre-label passage or `first_available` record."""
    record: dict[str, Any] = {
        "v": PASSAGE_SCHEMA_VERSION,
        "event": event,
        "id": passage_id,
        "at": at,
        "camera": camera,
        "track_id": track_id,
        "label": label,
        "source_kind": source_kind,
        "by": by,
        "place": place,
        "truth": truth,
        "sighting": sighting_id,
        "modality": (
            None if monochrome is None else ("monochrome" if monochrome else "colour")
        ),
        "status": "no_vectors",
        "already_labelled": already_labelled,
        "self_enrolled": self_enrolled,
        "enrolled": None,
        "gallery_individuals": 0,
        "gallery_sightings": known_sightings,
        "threshold": None,
        "crops": 0,
        "later_crops": 0,
        "predicted": None,
        "recognised": False,
        "top_sim": None,
        "top_margin": None,
        "candidates": [],
    }
    if passage_at is not None:
        record["passage_at"] = passage_at
    if monochrome is True and gray_stale is not None:
        record["gray_stale"] = gray_stale

    if not has_model:
        record["status"] = "no_model"
        return record

    init_ok = _usable_matrix(vectors)
    if not len(init_ok) or monochrome is None:
        record["status"] = "no_vectors"
        return record

    later_ok = _usable_later(later_vectors, init_ok.shape[1])
    record["crops"] = int(len(init_ok))
    record["later_crops"] = int(len(later_ok))

    if monochrome:
        if gray_gallery is None:
            if known_sightings == 0:
                record["enrolled"] = False
                record["status"] = "empty_gallery"
            else:
                record["status"] = "no_gray_gallery"
            return record
        gallery, threshold = gray_gallery, gray_threshold
    else:
        gallery, threshold = colour_gallery, colour_threshold

    record["gallery_individuals"] = len(gallery.names)
    record["enrolled"] = truth in gallery.names
    thr = _finite_or_none(threshold)
    record["threshold"] = thr
    if not gallery.names:
        record["status"] = "empty_gallery"
        return record

    query = np.concatenate([init_ok, later_ok]) if len(later_ok) else init_ok
    sims = gallery.similarities(query)
    margins = runner_up_margin(sims)
    ranked = sorted(
        (
            i
            for i in range(len(gallery.names))
            if math.isfinite(float(sims[i])) and math.isfinite(float(margins[i]))
        ),
        key=lambda i: (-float(margins[i]), -float(sims[i]), gallery.names[i]),
    )
    if not ranked:
        record["status"] = "no_vectors"
        return record

    best = ranked[0]
    top_sim = float(sims[best])
    top_margin = float(margins[best])
    recognised = bool(
        thr is not None and top_sim > 0.0 and top_margin > 0.0 and top_margin >= thr
    )
    record["status"] = "scored"
    record["top_sim"] = top_sim
    record["top_margin"] = top_margin
    record["recognised"] = recognised
    record["predicted"] = gallery.names[best] if recognised else None
    record["candidates"] = [
        [gallery.names[i], float(sims[i]), float(margins[i])]
        for i in ranked[:PASSAGE_CANDIDATES]
    ]
    return record


def cancel_passage_record(
    *,
    passage_id: str,
    at: str,
    camera: str,
    track_id: int | None,
    by: str,
    reason: str = "repeat_refusal",
) -> dict[str, Any]:
    """Build a cancellation record for a previously logged passage."""
    return {
        "v": PASSAGE_SCHEMA_VERSION,
        "event": "cancel",
        "id": passage_id,
        "at": at,
        "camera": camera,
        "track_id": track_id,
        "by": by,
        "reason": reason,
    }


class PassageLog:
    """Thread-safe rotating JSONL writer with bounded pending-work accounting."""

    def __init__(
        self,
        directory: Path,
        *,
        max_bytes: int = PASSAGE_MAX_BYTES,
        queue_max: int = PASSAGE_QUEUE_MAX,
    ) -> None:
        self.directory = directory
        self.max_bytes = max_bytes
        self.queue_max = queue_max
        self._io_lock = Lock()
        self._queue_lock = Lock()
        self._pending = 0
        self.dropped = 0
        self._warned_drop = False
        self._warned_io = False
        # Bounded insertion-ordered set of successfully written parent passage
        # IDs so `first_available` and `cancel` records are never orphaned after
        # a transient parent append failure or queue drop.
        self._logged_ids: dict[str, None] = {}

    @property
    def path(self) -> Path:
        return self.directory / PASSAGE_FILE

    @property
    def rotated(self) -> Path:
        return self.directory / PASSAGE_ROTATED

    def try_acquire(self) -> bool:
        """Reserve one pending slot; returns False when the queue is full."""
        with self._queue_lock:
            if self._pending >= self.queue_max:
                self.dropped += 1
                if not self._warned_drop or self.dropped % 100 == 0:
                    self._warned_drop = True
                    logger.warning(
                        "Passage log queue full (%d pending); dropped %d event(s)",
                        self._pending,
                        self.dropped,
                    )
                return False
            self._pending += 1
            return True

    def release(self) -> None:
        with self._queue_lock:
            if self._pending > 0:
                self._pending -= 1

    def append(self, record: Mapping[str, Any]) -> bool:
        """Append one validated JSON line, rotating at `max_bytes`."""
        try:
            line = json.dumps(record, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as error:
            logger.warning("Skipping non-serialisable passage record: %s", error)
            return False
        with self._io_lock:
            event = record.get("event")
            passage_id = record.get("id")
            if (
                event in ("first_available", "cancel")
                and isinstance(passage_id, str)
                and passage_id not in self._logged_ids
            ):
                return False
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.path
                try:
                    size = path.stat().st_size
                except FileNotFoundError:
                    size = 0
                if size >= self.max_bytes:
                    os.replace(path, self.rotated)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.write("\n")
                    handle.flush()
                self._warned_io = False
                if event == "passage" and isinstance(passage_id, str):
                    self._logged_ids[passage_id] = None
                    if len(self._logged_ids) > PASSAGE_LOGGED_MAX:
                        self._logged_ids.pop(next(iter(self._logged_ids)))
                return True
            except OSError as error:
                if not self._warned_io:
                    self._warned_io = True
                    logger.warning("Cannot write passage log %s: %s", self.path, error)
                return False


GrayCache = tuple[tuple[int, int, int] | None, Gallery, float | None, frozenset[str]]


class _SightingLike(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def monochrome(self) -> bool: ...
    @property
    def vectors(self) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class PassageSnapshot:
    """Immutable pre-label state captured at the instant an independent label
    arrives, for asynchronous standalone visual scoring in `passages.jsonl`."""

    passage_id: str
    at: datetime
    camera: str
    track_id: int | None
    label: str
    source_kind: PassageSourceKind
    by: str
    place: str | None
    truth: str
    known_signature: tuple[int, int, int] | None
    known_sightings: frozenset[str]
    colour_gallery: Gallery
    colour_threshold: float | None
    gray: GrayCache | None
    later: tuple[NDArray[np.float32], ...]
    already_labelled: bool

    def resolve_gray(self, cached: GrayCache | None) -> PassageSnapshot:
        """Strictly preserve the frozen pre-label snapshot, only adopting a
        cached greyscale gallery built for the exact same frozen signature."""
        if (
            self.gray is None
            and self.known_signature is not None
            and cached is not None
            and cached[0] == self.known_signature
        ):
            return replace(self, gray=cached)
        return self

    def score(
        self,
        *,
        event: PassageEventKind,
        at: datetime,
        has_model: bool,
        sighting: _SightingLike | None,
        later: Sequence[NDArray[np.float32]] | None = None,
    ) -> dict[str, Any]:
        gray_gallery = None if self.gray is None else self.gray[1]
        gray_threshold = None if self.gray is None else self.gray[2]
        gray_stale = (
            None if self.gray is None else (self.gray[0] != self.known_signature)
        )
        sighting_id = None if sighting is None else sighting.id
        if sighting is not None and sighting.monochrome and self.gray is not None:
            self_enrolled = sighting.id in self.gray[3]
        else:
            self_enrolled = bool(
                sighting_id is not None and sighting_id in self.known_sightings
            )
        return score_passage_vectors(
            event=event,
            passage_id=self.passage_id,
            at=at.isoformat(),
            camera=self.camera,
            track_id=self.track_id,
            label=self.label,
            source_kind=self.source_kind,
            by=self.by,
            place=self.place,
            truth=self.truth,
            sighting_id=sighting_id,
            monochrome=None if sighting is None else sighting.monochrome,
            vectors=None if sighting is None else sighting.vectors,
            later_vectors=self.later if later is None else later,
            has_model=has_model,
            colour_gallery=self.colour_gallery,
            colour_threshold=self.colour_threshold,
            gray_gallery=gray_gallery,
            gray_threshold=gray_threshold,
            gray_stale=gray_stale,
            known_sightings=len(self.known_sightings),
            already_labelled=self.already_labelled,
            self_enrolled=self_enrolled,
            passage_at=self.at.isoformat() if event == "first_available" else None,
        )


@dataclass
class PendingPassage:
    """Mutable holder for an early-departure snapshot awaiting `first_available`
    vectors; follow-up emission requires that the parent `no_vectors` line was
    successfully written."""

    key: int
    snap: PassageSnapshot
    logged: bool = False


class TrackPassages:
    """Per-track causal passage state and async scoring/cancellation glue."""

    def __init__(self) -> None:
        self._by_key: dict[int, str] = {}
        self._pending: list[PendingPassage] = []

    def hand_over_to(self, other: TrackPassages) -> None:
        """Transfer logged passage IDs and pending snapshots on `_take_over`."""
        other._by_key.update(self._by_key)
        self._by_key.clear()
        other._pending.extend(self._pending)
        self._pending.clear()

    def _clear_unlogged(
        self,
        lock: Lock,
        key: int,
        passage_id: str,
        pending: PendingPassage | None = None,
    ) -> None:
        with lock:
            if pending is not None:
                self._pending = [item for item in self._pending if item is not pending]
            if self._by_key.get(key) == passage_id:
                del self._by_key[key]

    def on_sighting_saved(
        self,
        lock: Lock,
        log: PassageLog,
        *,
        at: datetime,
        has_model: bool,
        sighting: _SightingLike,
    ) -> None:
        """Emit `first_available` lines for early-departure snapshots once the
        track's own label-independent sighting vectors become available."""
        with lock:
            ready = [item.snap for item in self._pending if item.logged]
            self._pending.clear()
        for snap in ready:
            log.append(
                snap.score(
                    event="first_available",
                    at=at,
                    has_model=has_model,
                    sighting=sighting,
                    later=(),
                )
            )

    def _record_early(
        self,
        lock: Lock,
        log: PassageLog,
        submit: Callable[[Callable[[], object]], bool],
        resolve_gray: Callable[[], GrayCache | None],
        *,
        key: int,
        snap: PassageSnapshot,
        has_model: bool,
    ) -> None:
        pending = PendingPassage(key, snap) if has_model else None
        if pending is not None:
            self._pending.append(pending)

        def log_early() -> None:
            current = snap if pending is None else pending.snap
            resolved = current.resolve_gray(resolve_gray())
            ok = log.append(
                resolved.score(
                    event="passage",
                    at=snap.at,
                    has_model=has_model,
                    sighting=None,
                )
            )
            if ok and pending is not None:
                with lock:
                    pending.snap = resolved
                    pending.logged = True
            elif not ok:
                self._clear_unlogged(lock, key, snap.passage_id, pending)

        if not submit(log_early):
            if pending is not None:
                self._pending = [item for item in self._pending if item is not pending]
            self._by_key.pop(key, None)

    def record_provider(
        self,
        lock: Lock,
        log: PassageLog,
        submit: Callable[[Callable[[], object]], bool],
        resolve_gray: Callable[[], GrayCache | None],
        *,
        key: int,
        snap: PassageSnapshot,
        has_model: bool,
        sighting_future: Future[Any] | None,
    ) -> None:
        """Record a provider departure passage asynchronously, holding `lock`."""
        self._by_key[key] = snap.passage_id
        if sighting_future is None:
            self._record_early(
                lock,
                log,
                submit,
                resolve_gray,
                key=key,
                snap=snap,
                has_model=has_model,
            )
            return

        def score_future() -> None:
            sighting: _SightingLike | None = None
            try:
                sighting = sighting_future.result()
            except Exception:
                sighting = None
            resolved = snap.resolve_gray(resolve_gray())
            ok = log.append(
                resolved.score(
                    event="passage",
                    at=snap.at,
                    has_model=has_model,
                    sighting=sighting,
                )
            )
            if not ok:
                self._clear_unlogged(lock, key, snap.passage_id)

        if not submit(score_future):
            self._by_key.pop(key, None)

    def record_reader(
        self,
        lock: Lock,
        log: PassageLog,
        submit: Callable[[Callable[[], object]], bool],
        resolve_gray: Callable[[], GrayCache | None],
        *,
        key: int,
        snap: PassageSnapshot,
        has_model: bool,
        sighting: _SightingLike,
    ) -> None:
        """Record an OCR reader agreement passage asynchronously, holding `lock`."""
        self._by_key[key] = snap.passage_id

        def score_reader() -> None:
            resolved = snap.resolve_gray(resolve_gray())
            ok = log.append(
                resolved.score(
                    event="passage",
                    at=snap.at,
                    has_model=has_model,
                    sighting=sighting,
                )
            )
            if not ok:
                self._clear_unlogged(lock, key, snap.passage_id)

        if not submit(score_reader):
            self._by_key.pop(key, None)

    def cancel(
        self,
        log: PassageLog,
        submit: Callable[[Callable[[], object]], bool],
        *,
        key: int,
        at: datetime,
        camera: str,
        track_id: int | None,
        by: str,
        reason: str = "repeat_refusal",
    ) -> None:
        """Drop pending early snapshots and log a `cancel` record, holding `lock`."""
        self._pending = [item for item in self._pending if item.key != key]
        passage_id = self._by_key.pop(key, None)
        if passage_id is None:
            return
        record = cancel_passage_record(
            passage_id=passage_id,
            at=at.isoformat(),
            camera=camera,
            track_id=track_id,
            by=by,
            reason=reason,
        )
        submit(partial(log.append, record))


def new_passage_id() -> str:
    return uuid4().hex
