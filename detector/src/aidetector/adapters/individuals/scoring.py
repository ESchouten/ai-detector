"""Compare sightings with named individuals and set the naming threshold.

A sighting is the L2-normalised embeddings of one track's pictures. Before
comparing, every picture is adapted to the installation from its own named
sightings (see `Adaptation`). An individual's similarity is the mean of her k
most similar named pictures, averaged over the sighting's pictures, less a
zero-centred gallery-side impostor bias (when at least three individuals have
usable vectors) so generic or heavily-enrolled hubs do not tax the herd's
threshold; her score then subtracts a share of the runner-up's adjusted
similarity, so a sighting that resembles two individuals is named less readily.
Sightings seen together are decided together: one individual is never in two
places at once.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import compress

import numpy as np
from numpy.typing import NDArray

Vectors = NDArray[np.float32]
NEAREST = 2
MARGIN = 0.65
# The share of names the threshold check withholds as strangers. With a quarter
# the adapted gallery named unknown individuals two to three times as often.
STRANGERS = 0.4
FOLDS = 25
# Upper bounds on sessions and asking sightings evaluated in `self_set_threshold`,
# keeping recalculation fast once providers have collected thousands of visits.
SESSIONS_MAX = 12
ASKED_MAX = 240
# Cap each asking sighting in `self_set_threshold` to `QUERY_CROPS_MAX` usable
# embeddings evenly spaced across its stored order (matching `SIGHTING_CROPS`
# in count and spacing; provider visits span a followed visit rather than only
# a track's initial largest clear crops). Every embedding stays in the gallery
# and adaptation.
QUERY_CROPS_MAX = 4
# How far the adaptation damps the directions an individual varies in; lower
# damps harder. The enrolment study found 0.3 halved wrong names on a walkway.
DAMPING = 0.3
# Gallery-side mean-only impostor bias (T-norm): subtracts a damped share of
# each individual's shrunk average similarity to the rest of the gallery,
# zero-centred so the score scale stays invariant across herd sizes.
HUB_WEIGHT = 0.5
HUB_SHRINK = 5
HUB_PROBES = QUERY_CROPS_MAX
# Live-only margin band below threshold that keeps a colour track's previously
# recognised model name from flickering off in live previews and `seen.json`
# while it remains the top candidate and no co-occurring unnamed neighbour
# scores higher for it. Never applied to delivered events.
HOLD_MARGIN = 0.04
# Maximum float32 elements per batched similarity matmul (~64 MB), keeping peak
# memory bounded on large multi-month galleries.
BATCH_ELEMENTS_MAX = 16_000_000
# Mean-centered leave-one-sighting-out outlier quarantine rules for
# provider-named sightings (never applied to person-named sightings).
OUTLIER_OWN_MIN = 3
OUTLIER_OTHER_MIN = 2
OUTLIER_DIFF_MAX = -0.25
OUTLIER_OTHER_MIN_SIM = 0.45
OUTLIER_GAP_MIN = 0.20
# Gap-free strong self-contradiction rule for provider-named sightings with at
# least one other sighting under the same name, preventing multiple mislabels
# of one busy individual from raising runner-up similarity and shielding each
# other. Sightings with `count == 2` also require `OUTLIER_DUP_MIN_NAMES`.
OUTLIER_SURE_OWN_MIN = 2
OUTLIER_SURE_OWN_MAX = 0.15
OUTLIER_SURE_OTHER_MIN_SIM = 0.60
OUTLIER_SURE_DIFF_MAX = -0.55
# Stricter duplicate-alias quarantine for provider-named individuals with fewer
# than OUTLIER_OWN_MIN distinct sessions. Requires at least OUTLIER_OWN_MIN
# total sightings for the matched individual, match evidence reaching
# OUTLIER_DUP_OTHER_MIN_SIM in at least OUTLIER_OTHER_MIN distinct sessions of
# that individual (so a same-day mislabel cluster under another name cannot
# quarantine a clean newcomer on any day), and OUTLIER_DIFF_MAX when a
# cross-session peer sighting exists for the given name.
OUTLIER_DUP_MIN_NAMES = 6
OUTLIER_DUP_OTHER_MIN_SIM = 0.70
OUTLIER_DUP_GAP_MIN = 0.30


@dataclass(frozen=True)
class NamedSighting:
    id: str
    name: str
    # Calendar day for outlier quarantine and multi-day threshold checks, or
    # calendar hour during cold-start threshold calibration.
    session: str
    vectors: Vectors
    # Later pictures of the same track, which show her from more sides. They
    # are only ever compared against: a sighting asks with `vectors` alone, as
    # new tracks do.
    later: Vectors | None = None
    # False when a person only said Yes to the detector's guess. Those are the
    # sightings it finds easy, so they are compared against like any other,
    # but the threshold check never asks with them.
    asks: bool = True

    @property
    def known(self) -> Vectors:
        if self.later is None or not len(self.later):
            return self.vectors
        return np.concatenate([self.vectors, self.later])


def usable_rows(vectors: NDArray[np.floating]) -> NDArray[np.bool_]:
    """Rows that are finite and have positive norm (excludes broken zero rows)."""
    squares = np.einsum("ij,ij->i", vectors, vectors)
    return np.isfinite(squares) & (squares > 0)


def _sighting_mean(vectors: NDArray[np.floating]) -> NDArray[np.float64] | None:
    usable = usable_rows(vectors)
    if not usable.any():
        return None
    return vectors[usable].mean(axis=0, dtype=np.float64)


def _deviations(sightings: Sequence[NamedSighting]) -> dict[str, NDArray[np.float64]]:
    """For each individual named on more than one occasion, how her sightings
    differ from her mean one. Names are in the order they first appear."""
    means: defaultdict[str, list[NDArray[np.float64]]] = defaultdict(list)
    for sighting in sightings:
        mean = _sighting_mean(sighting.vectors)
        if mean is not None:
            means[sighting.name].append(mean)
    return {
        name: np.stack(own) - np.mean(own, axis=0)
        for name, own in means.items()
        if len(own) > 1
    }


def _centred_l2(vectors: Vectors, centre: NDArray[np.float64]) -> Vectors:
    """Centre and L2-normalise usable rows while keeping broken rows at zero."""
    out = np.zeros(vectors.shape, np.float32)
    usable = usable_rows(vectors)
    if usable.any():
        out[usable] = _l2(vectors[usable].astype(np.float64) - centre)
    return out


@dataclass(frozen=True)
class Adaptation:
    """The embedding adapted to one installation, learnt from its sightings.

    Every picture from one place shares its look: floor, light and camera
    angle. The mean sighting is taken off every picture, so that shared look
    no longer makes all individuals seem alike, and the directions in
    which one individual's sightings differ from one occasion to the next are
    damped, so what is left says more about who she is. Along a direction with
    variance v the picture is scaled by sqrt(f / (v + f)), with f `DAMPING`
    times the mean variance, and then back to unit length. Nothing is retrained.
    """

    centre: NDArray[np.float64]
    directions: NDArray[np.float64]
    factors: NDArray[np.float64]
    _centre32: NDArray[np.float32] = field(init=False, repr=False, compare=False)
    _transform32: NDArray[np.float32] | None = field(
        init=False, repr=False, compare=False
    )
    _dirs32: NDArray[np.float32] | None = field(init=False, repr=False, compare=False)
    _scaled_dirs32: NDArray[np.float32] | None = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        dims, rank = self.directions.shape
        object.__setattr__(self, "_centre32", self.centre.astype(np.float32))
        # Choose dense vs low-rank strictly from (rank, dims) — never batch
        # size — so live queries and batched calibration apply the same float32
        # operator.
        if rank * 2 >= dims:
            transform = (
                np.eye(dims, dtype=np.float64)
                + (self.directions * self.factors) @ self.directions.T
            ).astype(np.float32)
            object.__setattr__(self, "_transform32", transform)
            object.__setattr__(self, "_dirs32", None)
            object.__setattr__(self, "_scaled_dirs32", None)
        else:
            object.__setattr__(self, "_transform32", None)
            object.__setattr__(self, "_dirs32", self.directions.astype(np.float32))
            object.__setattr__(
                self,
                "_scaled_dirs32",
                (self.directions * self.factors).astype(np.float32),
            )

    @classmethod
    def of(
        cls, sightings: Sequence[NamedSighting], centre: NDArray[np.floating]
    ) -> Adaptation | None:
        """Learnt from the named sightings around `centre`, the mean sighting.
        None until an individual is named on two occasions that differ, the
        least there is to learn from."""
        return cls.learnt(list(_deviations(sightings).values()), centre)

    @classmethod
    def learnt(
        cls, parts: Sequence[NDArray[np.float64]], centre: NDArray[np.floating]
    ) -> Adaptation | None:
        """Learnt from how each individual's sightings differ (`_deviations`)."""
        if not parts:
            return None
        deviations = np.concatenate(parts)
        rows_count, dims = deviations.shape
        if rows_count >= dims:
            values, axes = np.linalg.eigh(deviations.T @ deviations)
            top = float(values[-1]) if values.size else 0.0
            if top <= 0.0:
                return None
            kept = values > top * 1e-10
            if not kept.any():
                return None
            variance = values[kept] / rows_count
            directions = axes[:, kept]
        else:
            values, left = np.linalg.eigh(deviations @ deviations.T)
            top = float(values[-1]) if values.size else 0.0
            if top <= 0.0:
                return None
            kept = values > top * 1e-10
            if not kept.any():
                return None
            variance = values[kept] / rows_count
            directions = (deviations.T @ left[:, kept]) / np.sqrt(values[kept])
        floor = DAMPING * variance.mean()
        return cls(
            np.asarray(centre, np.float64),
            directions,
            np.sqrt(floor / (variance + floor)) - 1,
        )

    def __call__(self, vectors: Vectors) -> Vectors:
        usable = usable_rows(vectors)
        if usable.all():
            return self._damped(vectors - self._centre32)
        adapted = np.zeros(vectors.shape, np.float32)
        adapted[usable] = self._damped(vectors[usable] - self._centre32)
        return adapted

    def _damped(self, moved: Vectors) -> Vectors:
        """Pictures less the centre, damped and back at unit length."""
        if self._transform32 is not None:
            moved = moved @ self._transform32
        else:
            assert self._scaled_dirs32 is not None and self._dirs32 is not None
            moved = moved + (moved @ self._scaled_dirs32) @ self._dirs32.T
        moved /= np.maximum(
            np.linalg.norm(moved, axis=1, keepdims=True), np.float32(1e-12)
        )
        return moved


@dataclass(frozen=True)
class Gallery:
    """The adapted pictures of named individuals, with the index of each
    picture's name."""

    names: tuple[str, ...]
    vectors: Vectors
    owners: NDArray[np.intp]
    adaptation: Adaptation | None = None
    # Half-open row slices [offsets[o], offsets[o + 1]) in `vectors` per owner
    # when rows are sorted contiguously by owner (always true via `of()`).
    offsets: NDArray[np.intp] = field(default_factory=lambda: np.empty(0, np.intp))
    # Zero-centred per-owner impostor bias subtracted from pooled similarities
    # so generic or heavily-enrolled individuals do not tax the herd threshold.
    bias: NDArray[np.float32] = field(default_factory=lambda: np.empty(0, np.float32))

    @classmethod
    def of(
        cls,
        sightings: Sequence[NamedSighting],
        centre: NDArray[np.floating] | None = None,
    ) -> Gallery:
        """`centre` overrides the gallery mean when cross-validation shares one
        across folds; without it, the named sightings' mean is used."""
        if not sightings:
            return cls(
                (),
                np.empty((0, 0), np.float32),
                np.empty(0, np.intp),
                offsets=np.zeros(1, np.intp),
                bias=np.empty(0, np.float32),
            )
        if centre is None:
            centre = _centre(sightings)
        return _Named.of(sightings, centre).gallery()

    def _adapted(self, vectors: Vectors) -> Vectors:
        return vectors if self.adaptation is None else self.adaptation(vectors)

    def _apply_bias(
        self, scores: NDArray[np.float32], scale: float = 1.0
    ) -> NDArray[np.float32]:
        if len(self.bias) != len(self.names) or scale == 0.0:
            return scores
        return scores - (self.bias if scale == 1.0 else self.bias * scale)

    def scores(self, vectors: Vectors) -> NDArray[np.float32]:
        """One sighting's score per name, in the order of `names`."""
        return runner_up_margin(self.similarities(vectors))

    def similarities(self, vectors: Vectors) -> NDArray[np.float32]:
        """One sighting's score per name before the runner-up's share is taken off."""
        if not self.names:
            return np.empty(0, np.float32)
        usable = usable_rows(vectors)
        if not usable.any():
            return np.zeros(len(self.names), np.float32)
        similarity = self._adapted(vectors) @ self.vectors.T
        pooled = _pool_similarity(
            similarity, self.offsets, self.owners, len(self.names)
        )
        return self._apply_bias(pooled, float(usable.mean()))

    def similarities_batch(
        self, queries: Sequence[Vectors]
    ) -> list[NDArray[np.float32]]:
        """`similarities` for many sightings in chunked batched GEMMs."""
        count = len(self.names)
        if not queries:
            return []
        if not count:
            return [np.empty(0, np.float32) for _ in queries]
        cols = max(1, len(self.vectors))
        row_limit = max(1, BATCH_ELEMENTS_MAX // cols)
        results: list[NDArray[np.float32]] = []
        chunk: list[Vectors] = []
        rows = 0
        for query in queries:
            if chunk and rows + len(query) > row_limit:
                results.extend(self._run_batch(chunk))
                chunk, rows = [], 0
            chunk.append(query)
            rows += len(query)
        if chunk:
            results.extend(self._run_batch(chunk))
        return results

    def _run_batch(self, chunk: Sequence[Vectors]) -> list[NDArray[np.float32]]:
        cuts = np.cumsum([0, *(len(query) for query in chunk)])
        stacked = np.concatenate(chunk)
        usable = usable_rows(stacked)
        similarity = self._adapted(stacked) @ self.vectors.T
        count = len(self.names)
        if len(self.offsets) != count + 1:
            return [
                self._apply_bias(
                    _pool_similarity(
                        similarity[cuts[i] : cuts[i + 1]],
                        self.offsets,
                        self.owners,
                        count,
                    ),
                    float(usable[cuts[i] : cuts[i + 1]].mean()),
                )
                for i in range(len(chunk))
            ]
        per_row = _pool_rows(similarity, self.offsets, count)
        if len(self.bias) == count and usable.any():
            per_row[usable] -= self.bias
        return [per_row[cuts[i] : cuts[i + 1]].mean(axis=0) for i in range(len(chunk))]


@dataclass(frozen=True)
class _Named:
    """Named sightings as a gallery takes them: their pictures in the order of
    their names, and how each individual's sightings differ. The threshold
    check makes many galleries of the same sightings, each without the names
    it withholds, so what those share is gathered once."""

    names: tuple[str, ...]
    # Pictures per name; `pictures` holds them in that order.
    counts: NDArray[np.intp]
    pictures: Vectors
    deviations: dict[str, NDArray[np.float64]]
    centre: NDArray[np.floating]

    @classmethod
    def of(
        cls, sightings: Sequence[NamedSighting], centre: NDArray[np.floating]
    ) -> _Named:
        names = tuple(sorted({sighting.name for sighting in sightings}))
        index = {name: position for position, name in enumerate(names)}
        ordered = sorted(sightings, key=lambda sighting: index[sighting.name])
        pictures = [sighting.known for sighting in ordered]
        counts = np.zeros(len(names), np.intp)
        for sighting, known in zip(ordered, pictures, strict=True):
            counts[index[sighting.name]] += len(known)
        return cls(
            names, counts, np.concatenate(pictures), _deviations(sightings), centre
        )

    def gallery(self, withheld: Collection[str] = ()) -> Gallery:
        kept = np.array([name not in withheld for name in self.names], np.bool_)
        counts = self.counts[kept]
        adaptation = Adaptation.learnt(
            [
                differing
                for name, differing in self.deviations.items()
                if name not in withheld
            ],
            self.centre,
        )
        pictures = (
            self.pictures if kept.all() else self.pictures[np.repeat(kept, self.counts)]
        )
        adapted = pictures if adaptation is None else adaptation(pictures)
        offsets = np.concatenate([np.zeros(1, np.intp), np.cumsum(counts)])
        return Gallery(
            tuple(compress(self.names, kept)),
            adapted,
            np.repeat(np.arange(len(counts), dtype=np.intp), counts),
            adaptation,
            offsets,
            _gallery_bias(adapted, offsets),
        )


def _pool_rows(
    similarity: NDArray[np.float32],
    offsets: NDArray[np.intp],
    count: int,
) -> NDArray[np.float32]:
    """Pool each row's top-`NEAREST` similarities per owner, consuming
    `similarity` in place (callers must pass a freshly allocated buffer)."""
    n_rows = similarity.shape[0]
    per_row = np.empty((n_rows, count), np.float32)
    rows = np.arange(n_rows)
    inv_k = np.float32(1.0 / NEAREST)
    for owner in range(count):
        own = similarity[:, offsets[owner] : offsets[owner + 1]]
        cols = own.shape[1]
        if cols == 0:
            per_row[:, owner] = 0.0
        elif cols <= NEAREST:
            per_row[:, owner] = own.mean(axis=1)
        else:
            acc = np.zeros(n_rows, np.float32)
            for _ in range(NEAREST):
                best = own.argmax(axis=1)
                acc += own[rows, best]
                own[rows, best] = -np.inf
            per_row[:, owner] = acc * inv_k
    return per_row


def _gallery_bias(vectors: Vectors, offsets: NDArray[np.intp]) -> NDArray[np.float32]:
    """Zero-centred, shrunk mean-only impostor bias per owner from gallery-only
    cross-owner similarities (no query leakage)."""
    count = len(offsets) - 1
    if count < 3 or HUB_WEIGHT == 0.0 or not len(vectors):
        return np.zeros(max(0, count), np.float32)
    probes: list[tuple[int, Vectors]] = []
    usable = usable_rows(vectors)
    for owner in range(count):
        first, end = int(offsets[owner]), int(offsets[owner + 1])
        rows = first + np.flatnonzero(usable[first:end])
        if not len(rows):
            continue
        if len(rows) > HUB_PROBES:
            picks = np.linspace(0, len(rows) - 1, HUB_PROBES).round()
            rows = rows[np.unique(picks.astype(int))]
        probes.append((owner, vectors[rows]))
    active_count = len(probes)
    if active_count < 3:
        return np.zeros(count, np.float32)
    row_limit = max(1, BATCH_ELEMENTS_MAX // max(1, len(vectors)))
    col_sum = np.zeros(count, np.float64)
    diag = np.zeros(count, np.float64)
    active = np.zeros(count, np.bool_)
    cursor = 0
    while cursor < active_count:
        batch: list[tuple[int, Vectors]] = []
        rows = 0
        while cursor < active_count:
            owner, probe = probes[cursor]
            if batch and rows + len(probe) > row_limit:
                break
            batch.append((owner, probe))
            rows += len(probe)
            cursor += 1
        cuts = np.cumsum([0, *(len(probe) for _, probe in batch)])
        similarity = np.concatenate([probe for _, probe in batch]) @ vectors.T
        per_row = _pool_rows(similarity, offsets, count)
        for pos, (owner, _) in enumerate(batch):
            means = per_row[cuts[pos] : cuts[pos + 1]].mean(axis=0, dtype=np.float64)
            col_sum += means
            diag[owner] = means[owner]
            active[owner] = True
    mu = np.zeros(count, np.float64)
    mu[active] = (col_sum[active] - diag[active]) / (active_count - 1)
    global_mean = float(mu[active].mean())
    weight = (active_count - 1) / (active_count - 1 + HUB_SHRINK)
    bias = np.zeros(count, np.float32)
    bias[active] = (HUB_WEIGHT * weight * (mu[active] - global_mean)).astype(np.float32)
    return bias


def _top_mean(own: NDArray[np.float32]) -> float:
    cols = own.shape[1]
    if cols <= NEAREST:
        return float(own.mean(axis=1).mean())
    return float(
        np.partition(own, cols - NEAREST, axis=1)[:, -NEAREST:].mean(axis=1).mean()
    )


def _pool_similarity(
    similarity: NDArray[np.float32],
    offsets: NDArray[np.intp],
    owners: NDArray[np.intp],
    count: int,
) -> NDArray[np.float32]:
    scores = np.empty(count, np.float32)
    contiguous = len(offsets) == count + 1
    for owner in range(count):
        own = (
            similarity[:, offsets[owner] : offsets[owner + 1]]
            if contiguous
            else similarity[:, owners == owner]
        )
        scores[owner] = _top_mean(own)
    return scores


def _l2(vectors: NDArray[np.floating]) -> Vectors:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


@dataclass(frozen=True)
class Outlier:
    """A provider-named sighting whose pictures closely match another
    individual while disagreeing with its given name's other sightings."""

    id: str
    given: str
    suggested: str
    own: float
    other: float
    second_other: float


@dataclass(frozen=True)
class Suspect:
    """A provider-named sighting surfaced for a person to check."""

    id: str
    given: str
    suggested: str
    quarantined: bool
    strength: float


def _best_other(
    sub: NDArray[np.float32],
    own_idx: int,
    names: tuple[str, ...],
    offsets: NDArray[np.intp],
) -> tuple[float, float, str]:
    best_sim, second_sim, best_name = -9.0, -9.0, ""
    for other_idx, other_name in enumerate(names):
        if other_idx == own_idx:
            continue
        score = _top_mean(sub[:, int(offsets[other_idx]) : int(offsets[other_idx + 1])])
        if score > best_sim:
            second_sim, best_sim, best_name = best_sim, score, other_name
        elif score > second_sim:
            second_sim = score
    return best_sim, second_sim, best_name


def _matched_sessions(
    pos: int,
    owner_name: str,
    ordered: Sequence[NamedSighting],
    starts: NDArray[np.intp],
    sub: NDArray[np.float32],
    usable_mask: NDArray[np.bool_],
    min_sim: float,
) -> int:
    """Count distinct sessions of `owner_name` whose usable embeddings reach
    `min_sim` against `ordered[pos]`."""
    by_session: defaultdict[str, list[NDArray[np.float32]]] = defaultdict(list)
    for other, candidate in enumerate(ordered):
        if other == pos or candidate.name != owner_name:
            continue
        start, end = int(starts[other]), int(starts[other + 1])
        cols = sub[:, start:end][:, usable_mask[start:end]]
        if cols.shape[1] > 0:
            by_session[candidate.session].append(cols)
    return sum(
        1
        for parts in by_session.values()
        if _top_mean(np.concatenate(parts, axis=1)) >= min_sim
    )


def _check_outlier(
    pos: int,
    ordered: Sequence[NamedSighting],
    own_idx: int,
    starts: NDArray[np.intp],
    sub: NDArray[np.float32],
    usable_mask: NDArray[np.bool_],
    names: tuple[str, ...],
    offsets: NDArray[np.intp],
    counts: Counter[str],
    session_counts: Mapping[str, int],
) -> tuple[Outlier, bool] | None:
    """Return `(outlier, from_strong_branch)` when `ordered[pos]` clearly
    contradicts its provider-assigned name, else `None`."""
    sighting = ordered[pos]
    own_count = counts[sighting.name]
    best_sim, second_sim, best_name = _best_other(sub, own_idx, names, offsets)
    if own_count >= OUTLIER_SURE_OWN_MIN:
        own_a, own_b = int(offsets[own_idx]), int(offsets[own_idx + 1])
        pos_a, pos_b = int(starts[pos]), int(starts[pos + 1])
        own_valid = np.concatenate([usable_mask[own_a:pos_a], usable_mask[pos_b:own_b]])
        own_cols = np.concatenate([sub[:, own_a:pos_a], sub[:, pos_b:own_b]], axis=1)[
            :, own_valid
        ]
        if own_cols.shape[1] > 0:
            own_sim = _top_mean(own_cols)
            if (
                own_count >= OUTLIER_OWN_MIN
                and counts[best_name] >= OUTLIER_OTHER_MIN
                and own_sim - best_sim < OUTLIER_DIFF_MAX
                and best_sim >= OUTLIER_OTHER_MIN_SIM
                and best_sim - second_sim >= OUTLIER_GAP_MIN
            ):
                return (
                    Outlier(
                        sighting.id,
                        sighting.name,
                        best_name,
                        own_sim,
                        best_sim,
                        second_sim,
                    ),
                    False,
                )
            if (
                (own_count >= OUTLIER_OWN_MIN or len(names) >= OUTLIER_DUP_MIN_NAMES)
                and counts[best_name] >= OUTLIER_OWN_MIN
                and own_sim <= OUTLIER_SURE_OWN_MAX
                and best_sim >= OUTLIER_SURE_OTHER_MIN_SIM
                and own_sim - best_sim < OUTLIER_SURE_DIFF_MAX
            ):
                return (
                    Outlier(
                        sighting.id,
                        sighting.name,
                        best_name,
                        own_sim,
                        best_sim,
                        second_sim,
                    ),
                    True,
                )
    if (
        session_counts[sighting.name] >= OUTLIER_OWN_MIN
        or len(names) < OUTLIER_DUP_MIN_NAMES
    ):
        return None
    peer_parts = [
        cols
        for other, candidate in enumerate(ordered)
        if other != pos
        and candidate.name == sighting.name
        and candidate.session != sighting.session
        and (
            cols := sub[:, int(starts[other]) : int(starts[other + 1])][
                :, usable_mask[int(starts[other]) : int(starts[other + 1])]
            ]
        ).shape[1]
        > 0
    ]
    peer_cols = np.concatenate(peer_parts, axis=1) if peer_parts else None
    # Use 0.0 when no independent cross-session peer exists so sort keys and
    # Suspect.strength remain finite (same-session track splits cannot release
    # each other).
    cross_own_sim = (
        0.0 if peer_cols is None or not peer_cols.shape[1] else _top_mean(peer_cols)
    )
    peer_disagrees = (
        peer_cols is None
        or not peer_cols.shape[1]
        or cross_own_sim - best_sim < OUTLIER_DIFF_MAX
    )
    if (
        peer_disagrees
        and session_counts[best_name] >= OUTLIER_OTHER_MIN
        and counts[best_name] >= OUTLIER_OWN_MIN
        and best_sim >= OUTLIER_DUP_OTHER_MIN_SIM
        and best_sim - second_sim >= OUTLIER_DUP_GAP_MIN
        and _matched_sessions(
            pos,
            best_name,
            ordered,
            starts,
            sub,
            usable_mask,
            OUTLIER_DUP_OTHER_MIN_SIM,
        )
        >= OUTLIER_OTHER_MIN
    ):
        return (
            Outlier(
                sighting.id,
                sighting.name,
                best_name,
                cross_own_sim,
                best_sim,
                second_sim,
            ),
            False,
        )
    return None


def _spare_emptied_strong(
    flagged: Sequence[tuple[Outlier, bool]], counts: Mapping[str, int]
) -> list[Outlier]:
    """Keep the gap-free strong branch from removing every sighting of a name."""
    by_name: dict[str, list[tuple[Outlier, bool]]] = defaultdict(list)
    for item, from_strong in flagged:
        by_name[item.given].append((item, from_strong))
    outliers: list[Outlier] = []
    for name, group in by_name.items():
        strong = [item for item, from_strong in group if from_strong]
        spared = (
            min(strong, key=lambda item: (item.other, item.id)).id
            if len(group) == counts[name] and strong
            else None
        )
        outliers.extend(item for item, _ in group if item.id != spared)
    return outliers


def find_outliers(
    sightings: Sequence[NamedSighting], candidates: Collection[str]
) -> list[Outlier]:
    """Flag clearly mislabelled provider-named sightings on mean-centered
    embeddings, leaving each sighting out of its own name.

    Deliberately avoids within-individual whitening (`Adaptation`), because an
    adaptation fitted on the poisoned sightings damps out the exact direction
    that separates the wrong name from the true one. Only sightings whose ID is
    in `candidates` are flagged; person-named sightings are never passed here.
    """
    if not candidates:
        return []
    counts = Counter(sighting.name for sighting in sightings)
    sessions_by_name: dict[str, set[str]] = {name: set() for name in counts}
    for sighting in sightings:
        sessions_by_name[sighting.name].add(sighting.session)
    session_counts = {name: len(seen) for name, seen in sessions_by_name.items()}
    names = tuple(sorted(counts))
    if len(names) < 3:
        return []
    index = {name: position for position, name in enumerate(names)}
    ordered = sorted(sightings, key=lambda sighting: index[sighting.name])
    centre = _centre(ordered).astype(np.float64)
    centred = [_centred_l2(sighting.vectors, centre) for sighting in ordered]
    usable_mask = np.concatenate([usable_rows(vectors) for vectors in centred])
    lengths = [len(vectors) for vectors in centred]
    starts = np.cumsum([0, *lengths])
    owner_counts = np.zeros(len(names), np.intp)
    for sighting, length in zip(ordered, lengths, strict=True):
        owner_counts[index[sighting.name]] += length
    offsets = np.concatenate([np.zeros(1, np.intp), np.cumsum(owner_counts)])
    all_vectors = np.concatenate(centred)
    row_limit = max(1, BATCH_ELEMENTS_MAX // max(1, len(all_vectors)))
    checks = [
        pos
        for pos, sighting in enumerate(ordered)
        if sighting.id in candidates
        and (
            counts[sighting.name] >= OUTLIER_OWN_MIN
            or len(names) >= OUTLIER_DUP_MIN_NAMES
        )
    ]
    flagged: list[tuple[Outlier, bool]] = []
    batch_pos = 0
    while batch_pos < len(checks):
        group_ids: list[int] = []
        rows = 0
        while batch_pos < len(checks):
            pos = checks[batch_pos]
            span = lengths[pos]
            if group_ids and rows + span > row_limit:
                break
            group_ids.append(pos)
            rows += span
            batch_pos += 1
        query = np.concatenate([centred[pos] for pos in group_ids])
        sim = query @ all_vectors.T
        cursor = 0
        for pos in group_ids:
            span = lengths[pos]
            found = _check_outlier(
                pos,
                ordered,
                index[ordered[pos].name],
                starts,
                sim[cursor : cursor + span],
                usable_mask,
                names,
                offsets,
                counts,
                session_counts,
            )
            if found is not None:
                flagged.append(found)
            cursor += span
    return sorted(
        _spare_emptied_strong(flagged, counts), key=lambda item: item.own - item.other
    )


def _suspect_score(
    sighting: NamedSighting,
    own_idx: int,
    span: tuple[int, int],
    sub: NDArray[np.float32],
    gallery: Gallery,
) -> tuple[str, float] | None:
    usable = usable_rows(sighting.vectors)
    if not usable.any():
        return None
    scale = float(usable.mean())
    count = len(gallery.names)
    row = _pool_similarity(sub, gallery.offsets, gallery.owners, count)
    own_a, own_b = int(gallery.offsets[own_idx]), int(gallery.offsets[own_idx + 1])
    start, end = span
    if start == own_a and end == own_b:
        if count < 3:
            return None
        mask = np.ones(count, bool)
        mask[own_idx] = False
        adjusted = gallery._apply_bias(row, scale)
        margins = np.full(count, -np.inf, np.float32)
        margins[mask] = runner_up_margin(adjusted[mask])
    else:
        own_cols = np.concatenate([sub[:, own_a:start], sub[:, end:own_b]], axis=1)
        row[own_idx] = _top_mean(own_cols)
        margins = runner_up_margin(gallery._apply_bias(row, scale))
    top = int(margins.argmax())
    return gallery.names[top], float(margins[top])


def find_suspects(
    sightings: Sequence[NamedSighting],
    candidates: Collection[str],
    gallery: Gallery,
    threshold: float | None,
    outliers: Sequence[Outlier],
    limit: int = 24,
) -> list[Suspect]:
    """Combine auto-quarantined outliers with advisory calibrated suspects
    among `sightings` (the exact sequence used to build `gallery`).

    Advisory suspects include single- or two-sighting individuals whose
    leave-one-sighting-out calibrated margin against the rest of the gallery
    meets `threshold` for a different individual.
    """
    quarantined = [
        Suspect(item.id, item.given, item.suggested, True, item.other - item.own)
        for item in outliers
    ]
    if (
        threshold is None
        or not candidates
        or len(gallery.names) < 2
        or len(quarantined) >= limit
    ):
        return quarantined[:limit]
    index = {name: position for position, name in enumerate(gallery.names)}
    ordered = sorted(sightings, key=lambda sighting: index[sighting.name])
    starts = np.cumsum([0, *(len(sighting.known) for sighting in ordered)])
    quarantined_ids = {item.id for item in outliers}
    checks = [
        pos
        for pos, sighting in enumerate(ordered)
        if sighting.id in candidates and sighting.id not in quarantined_ids
    ]
    advisory: list[Suspect] = []
    if not checks or len(gallery.offsets) != len(gallery.names) + 1:
        return quarantined[:limit]
    row_limit = max(1, BATCH_ELEMENTS_MAX // max(1, len(gallery.vectors)))
    batch_pos = 0
    while batch_pos < len(checks):
        group_ids: list[int] = []
        rows = 0
        while batch_pos < len(checks):
            pos = checks[batch_pos]
            span = len(ordered[pos].vectors)
            if group_ids and rows + span > row_limit:
                break
            group_ids.append(pos)
            rows += span
            batch_pos += 1
        stacked = np.concatenate([ordered[pos].vectors for pos in group_ids])
        sim = gallery._adapted(stacked) @ gallery.vectors.T
        cursor = 0
        for pos in group_ids:
            sighting = ordered[pos]
            span = len(sighting.vectors)
            result = _suspect_score(
                sighting,
                index[sighting.name],
                (int(starts[pos]), int(starts[pos + 1])),
                sim[cursor : cursor + span],
                gallery,
            )
            if (
                result is not None
                and result[0] != sighting.name
                and result[1] >= threshold
            ):
                advisory.append(
                    Suspect(sighting.id, sighting.name, result[0], False, result[1])
                )
            cursor += span
    advisory.sort(key=lambda item: -item.strength)
    return [*quarantined, *advisory][:limit]


def _centre(sightings: Sequence[NamedSighting]) -> NDArray[np.floating]:
    """The mean sighting of the named ones, ignoring unusable zero rows."""
    means = [
        mean
        for sighting in sightings
        if (mean := _sighting_mean(sighting.vectors)) is not None
    ]
    if not means:
        width = sightings[0].vectors.shape[1] if sightings else 0
        return np.zeros(width, np.float32)
    return np.mean(means, axis=0)


def runner_up_margin(similarities: NDArray[np.float32]) -> NDArray[np.float32]:
    """Each score less a share of the best other one."""
    if len(similarities) < 2:
        return similarities
    best = similarities.max()
    second = np.partition(similarities, -2)[-2]
    return similarities - MARGIN * np.where(similarities >= best, second, best)


@dataclass(frozen=True)
class Decision:
    """A sighting's score per name, minus infinity for names out of the
    running, and whether the best is recognised."""

    scores: NDArray[np.float32]
    recognised: bool


def _outranked_by_beside(
    sighting: int,
    best: int,
    best_score: float,
    similarities: Sequence[NDArray[np.float32]],
    margins: Sequence[NDArray[np.float32]],
    beside: Sequence[Collection[int]],
    given: Sequence[int | None],
    taken: Sequence[set[int]],
    decisions: Mapping[int, Decision],
) -> bool:
    """Whether any co-occurring neighbour not already recognised under another
    name has a strictly higher eligible margin for `best`."""
    for other in beside[sighting]:
        if other == sighting or given[other] is not None or best in taken[other]:
            continue
        dec = decisions.get(other)
        if dec is not None:
            if not dec.recognised and float(dec.scores[best]) > best_score:
                return True
            continue
        if similarities[other][best] > 0 and float(margins[other][best]) > best_score:
            return True
    return False


def _veto_neighbours(
    sighting: int,
    best: int,
    beside: Sequence[Collection[int]],
    given: Sequence[int | None],
    taken: Sequence[set[int]],
    decisions: Mapping[int, Decision],
) -> None:
    for other in beside[sighting]:
        if other == sighting:
            continue
        taken[other].add(best)
        prev = decisions.get(other)
        if prev is not None and given[other] is None:
            prev.scores[best] = -np.inf


def decide_together(
    similarities: Sequence[NDArray[np.float32]],
    beside: Sequence[Collection[int]],
    given: Sequence[int | None],
    threshold: float | None,
    held: Sequence[int | None] | None = None,
    release: float = 0.0,
    blocked: Sequence[Collection[int]] | None = None,
) -> list[Decision]:
    """Which of the sightings seen together are recognised, and as whom.

    Every sighting is scored once against the full gallery via
    `runner_up_margin`. `beside` lists, per sighting, the others seen in the
    same picture, and `given` the name a person or provider gave it, if any.
    Given names stand and are decided first; then the surest sightings by
    descending maximum full-gallery margin. Exclusivity is veto-only: once a
    name is claimed (given, recognised, band-held or pre-listed in `blocked`),
    it is masked to `-inf` for co-occurring neighbours without recomputing their
    runner-up margins, so co-occurrence can prevent duplicate names but never
    inflate confidence for an alternative or a stranger. When `held` and a
    positive `release` are supplied, a sighting whose previously recognised
    name remains its top eligible candidate stays recognised while its score is
    at least `threshold - release` and no co-occurring unnamed eligible
    neighbour has a strictly higher margin for that same name.
    """
    margins = [runner_up_margin(row) for row in similarities]
    taken: list[set[int]] = [
        set() if blocked is None else set(blocked[i]) for i in range(len(similarities))
    ]
    order = sorted(
        range(len(similarities)),
        key=lambda i: (given[i] is None, -float(margins[i].max())),
    )
    decisions: dict[int, Decision] = {}
    band = max(0.0, release)
    for sighting in order:
        scores = margins[sighting].copy()
        best = given[sighting]
        if best is None:
            if taken[sighting]:
                scores[list(taken[sighting])] = -np.inf
            # Subtracting a negative runner-up can make a non-positive
            # similarity look positive; require positive similarity to match
            # or suggest. Applied on the copy so single-name caches stay intact.
            scores[similarities[sighting] <= 0] = -np.inf
            best = int(scores.argmax())
            eligible = (
                len(taken[sighting]) < len(scores)
                and best not in taken[sighting]
                and bool(scores[best] > 0)
            )
            if threshold is None or not eligible:
                recognised = False
            elif bool(scores[best] >= threshold):
                recognised = True
            elif (
                held is not None
                and held[sighting] == best
                and band > 0.0
                and bool(scores[best] >= threshold - band)
            ):
                recognised = not _outranked_by_beside(
                    sighting,
                    best,
                    float(scores[best]),
                    similarities,
                    margins,
                    beside,
                    given,
                    taken,
                    decisions,
                )
            else:
                recognised = False
        else:
            # Keep the given name's finite score while masking non-positive
            # secondary suggestions.
            non_positive = similarities[sighting] <= 0
            non_positive[best] = False
            scores[non_positive] = -np.inf
            recognised = True
        decisions[sighting] = Decision(scores, recognised)
        if recognised:
            _veto_neighbours(sighting, best, beside, given, taken, decisions)
    return [decisions[sighting] for sighting in range(len(similarities))]


@dataclass(frozen=True)
class CalibrationAnswer:
    """One leave-one-session-out fold evaluation recorded by `calibrate`."""

    query_id: str
    given: str
    predicted: str
    score: float
    stranger: bool


@dataclass(frozen=True)
class ThresholdBlocker:
    """One asking sighting among the highest-scoring mistakes keeping the
    calibration curve below the requested precision."""

    query_id: str
    given: str
    predicted: str
    score: float
    wrong_folds: int
    asked_folds: int
    stranger_folds: int
    closest_match: str | None = None


@dataclass(frozen=True)
class Calibration:
    """Self-set naming threshold (when achievable) together with every scored
    leave-one-session-out fold answer."""

    threshold: float | None
    answers: tuple[CalibrationAnswer, ...] = ()


def _precision_cuts(
    scores: NDArray[np.float32], correct: NDArray[np.bool_]
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    right = np.cumsum(correct[order])
    named = np.arange(1, len(ranked) + 1)
    # A cut only exists where the score changes; equal scores are named together.
    cuts = np.append(ranked[1:] < ranked[:-1], True)
    return ranked[cuts], right[cuts] / named[cuts]


def threshold_for(
    scores: NDArray[np.float32], correct: NDArray[np.bool_], precision: float
) -> float | None:
    """Lowest score whose names are right at least `precision` of the time."""
    if not len(scores):
        return None
    thresholds, precisions = _precision_cuts(scores, correct)
    good = np.flatnonzero(precisions >= precision)
    return float(thresholds[good[-1]]) if good.size else None


def _closest_gallery_sighting(
    query: NamedSighting,
    predicted: str,
    sightings: Sequence[NamedSighting],
    centre: NDArray[np.floating],
    adaptations: dict[str, Adaptation | None],
) -> str | None:
    gallery = [s for s in sightings if s.session != query.session]
    candidates = [s for s in gallery if s.name == predicted and len(s.known)]
    if not candidates:
        return None
    if query.session not in adaptations:
        adaptations[query.session] = Adaptation.of(gallery, centre)
    adaptation = adaptations[query.session]
    query_vectors = _as_query(query).vectors
    adapted_query = query_vectors if adaptation is None else adaptation(query_vectors)
    best_id: str | None = None
    best_score = -np.inf
    for candidate in sorted(candidates, key=lambda item: item.id):
        known = candidate.known if adaptation is None else adaptation(candidate.known)
        score = _top_mean(adapted_query @ known.T)
        if score > best_score:
            best_score = score
            best_id = candidate.id
    return best_id


def unset_threshold_summary(
    calibration: Calibration,
    sightings: Sequence[NamedSighting],
    limit: int = 3,
) -> tuple[float, list[ThresholdBlocker]] | None:
    """When `calibration` scored answers without reaching its precision target,
    return `(max_precision, top_blockers)` ranked by highest mistaken margin.

    `max_precision` uses the same tied-score cuts as `threshold_for`. Each
    blocker's `closest_match` names the predicted individual's cross-session
    sighting with the highest adapted embedding similarity.
    """
    if calibration.threshold is not None or not calibration.answers:
        return None
    scores = np.asarray([a.score for a in calibration.answers], np.float32)
    correct = np.asarray(
        [not a.stranger and a.predicted == a.given for a in calibration.answers],
        np.bool_,
    )
    _, precisions = _precision_cuts(scores, correct)
    asked: Counter[str] = Counter()
    wrong: Counter[str] = Counter()
    stranger: Counter[str] = Counter()
    peak: dict[str, CalibrationAnswer] = {}
    for answer in calibration.answers:
        asked[answer.query_id] += 1
        if answer.stranger or answer.predicted != answer.given:
            wrong[answer.query_id] += 1
            if answer.stranger:
                stranger[answer.query_id] += 1
            prev = peak.get(answer.query_id)
            if prev is None or (answer.score, prev.predicted) > (
                prev.score,
                answer.predicted,
            ):
                peak[answer.query_id] = answer
    ranked = sorted(
        peak.values(),
        key=lambda item: (-item.score, -wrong[item.query_id], item.query_id),
    )[:limit]
    by_id = {sighting.id: sighting for sighting in sightings}
    centre = _centre(sightings) if sightings and ranked else np.empty(0, np.float32)
    adaptations: dict[str, Adaptation | None] = {}
    blockers = [
        ThresholdBlocker(
            item.query_id,
            item.given,
            item.predicted,
            item.score,
            wrong[item.query_id],
            asked[item.query_id],
            stranger[item.query_id],
            None
            if (query := by_id.get(item.query_id)) is None
            else _closest_gallery_sighting(
                query, item.predicted, sightings, centre, adaptations
            ),
        )
        for item in ranked
    ]
    return float(precisions.max()), blockers


def by_embedding(sighting: NamedSighting, known: Gallery) -> NDArray[np.float32]:
    return known.similarities(sighting.vectors)


def _sample_by_hash[T](
    items: Sequence[T], limit: int, key: Callable[[T], str]
) -> list[T]:
    """Deterministically pick up to `limit` items by key hash so adding one
    beyond the cap replaces at most one existing pick."""
    if len(items) <= limit:
        return sorted(items, key=key)
    picked = sorted(
        items,
        key=lambda item: (
            hashlib.blake2b(key(item).encode(), digest_size=8).digest(),
            key(item),
        ),
    )[:limit]
    return sorted(picked, key=key)


def _as_query(sighting: NamedSighting) -> NamedSighting:
    vectors = sighting.vectors
    usable = usable_rows(vectors)
    if usable.any() and not usable.all():
        vectors = vectors[usable]
    if len(vectors) > QUERY_CROPS_MAX:
        picks = np.linspace(0, len(vectors) - 1, QUERY_CROPS_MAX).round()
        vectors = vectors[np.unique(picks.astype(int))]
    if vectors is sighting.vectors:
        return sighting
    return replace(sighting, vectors=vectors)


def _withheld_folds(
    candidates: Sequence[str], seed: int, session: str
) -> list[frozenset[str]]:
    """Draw `FOLDS` stranger subsets for `session` using a per-session seed."""
    count = round(STRANGERS * len(candidates))
    if len(candidates) > 1:
        # Three names stay where they can: scores against fewer names run
        # higher, and would set a threshold the whole herd never reaches.
        count = min(max(1, count), max(1, len(candidates) - 3))
    if count == 0:
        return [frozenset()]
    digest = hashlib.blake2b(f"{seed}:{session}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    return [
        frozenset(str(name) for name in rng.choice(candidates, count, False))
        for _ in range(FOLDS)
    ]


def _score_fold(
    queries: Sequence[NamedSighting],
    known: Gallery,
    compare: Callable[[NamedSighting, Gallery], NDArray[np.float32]],
) -> list[CalibrationAnswer]:
    known_names = set(known.names)
    rows = (
        known.similarities_batch([query.vectors for query in queries])
        if compare is by_embedding
        else [compare(query, known) for query in queries]
    )
    answers = []
    for query, similarities in zip(queries, rows, strict=True):
        scores = runner_up_margin(similarities)
        top = int(scores.argmax())
        answers.append(
            CalibrationAnswer(
                query.id,
                query.name,
                known.names[top],
                float(scores[top]),
                query.name not in known_names,
            )
        )
    return answers


def calibrate(
    sightings: Sequence[NamedSighting],
    precision: float,
    seed: int = 1,
    compare: Callable[[NamedSighting, Gallery], NDArray[np.float32]] = by_embedding,
    stopped: Callable[[], bool] = lambda: False,
) -> Calibration:
    """Compute the self-set naming threshold together with the fold answers
    scored to choose it (see `self_set_threshold`). Once `stopped` says so,
    asked before every gallery, it gives up and has no threshold."""
    sessions = sorted({sighting.session for sighting in sightings})
    if len(sessions) < 2:
        return Calibration(None)
    asking_sessions = [
        session
        for session in sessions
        if any(sighting.session == session and sighting.asks for sighting in sightings)
    ]
    if not asking_sessions:
        return Calibration(None)
    evaluated = _sample_by_hash(asking_sessions, SESSIONS_MAX, lambda session: session)
    per_session = max(1, ASKED_MAX // len(evaluated))
    centre = _centre(sightings)
    answers: list[CalibrationAnswer] = []
    for session in evaluated:
        queries = [
            _as_query(sighting)
            for sighting in _sample_by_hash(
                [
                    sighting
                    for sighting in sightings
                    if sighting.session == session and sighting.asks
                ],
                per_session,
                lambda sighting: sighting.id,
            )
        ]
        others = _Named.of(
            [sighting for sighting in sightings if sighting.session != session], centre
        )
        if len(others.names) < 2:
            continue
        candidates = sorted({query.name for query in queries} & set(others.names))
        # A small herd can draw the same strangers many times within a session.
        # Reuse their answers in original draw order and weight; a custom
        # comparison still runs for every draw.
        scored: dict[frozenset[str], list[CalibrationAnswer]] = {}
        for strangers in _withheld_folds(candidates, seed, session):
            if (
                compare is by_embedding
                and (cached := scored.get(strangers)) is not None
            ):
                answers.extend(cached)
                continue
            if stopped():
                return Calibration(None)
            known = others.gallery(strangers)
            fold = _score_fold(queries, known, compare) if known.names else []
            if compare is by_embedding:
                scored[strangers] = fold
            answers.extend(fold)
    if not answers:
        return Calibration(None)
    threshold = threshold_for(
        np.asarray([answer.score for answer in answers], np.float32),
        np.asarray(
            [
                not answer.stranger and answer.predicted == answer.given
                for answer in answers
            ],
            np.bool_,
        ),
        precision,
    )
    return Calibration(threshold, tuple(answers))


def self_set_threshold(
    sightings: Sequence[NamedSighting],
    precision: float,
    seed: int = 1,
    compare: Callable[[NamedSighting, Gallery], NDArray[np.float32]] = by_embedding,
) -> float | None:
    """The threshold an installation sets from its own named sightings.

    Up to `SESSIONS_MAX` sessions (and `ASKED_MAX` asking sightings overall,
    both picked by lowest key hash) are asked in turn against those of the
    other sessions, each time with a share of the individuals withheld as
    strangers, and one threshold is set on all answers pooled. Each asking
    sighting queries with at most `QUERY_CROPS_MAX` usable embeddings evenly
    spaced across its stored order (the same count and spacing rule a fresh
    sighting uses), while all of its embeddings remain in the gallery and
    adaptation. Each such gallery adapts
    the embedding from its own names, around the mean of all named sightings;
    centring on the unnamed ones too let the check set the threshold too low
    on a small herd. `compare` gives a sighting's similarity to each name, as
    new tracks are compared. Sightings named by a Yes to the detector's guess
    are only asked against: asking with them, its easy cases, set the threshold
    too low. None until at least two sessions and two individuals have names,
    or when no threshold reaches the precision.
    """
    return calibrate(sightings, precision, seed=seed, compare=compare).threshold
