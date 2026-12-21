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
# Balanced 5-block stranger designs withhold every candidate individual in
# exactly 40% of folds (2 of 5 or 4 of 10), cutting Monte Carlo variance and
# gallery builds once enough asking sightings exist to keep the pooled answer
# count at or above `CALIBRATION_ANSWERS_TARGET`.
BALANCED_BLOCKS = 5
CALIBRATION_ANSWERS_TARGET = 1_000
# Maximum gallery rows transformed per L2/L3-cache streaming chunk in `calibrate`.
CALIBRATION_CHUNK_ROWS = 2048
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


def _centre_and_deviations(
    sightings: Sequence[NamedSighting],
) -> tuple[NDArray[np.floating], dict[str, NDArray[np.float64]]]:
    """Compute the mean sighting and per-individual sighting deviations in one pass."""
    all_means: list[NDArray[np.float64]] = []
    by_name: defaultdict[str, list[NDArray[np.float64]]] = defaultdict(list)
    for sighting in sightings:
        mean = _sighting_mean(sighting.vectors)
        if mean is not None:
            all_means.append(mean)
            by_name[sighting.name].append(mean)
    if all_means:
        centre: NDArray[np.floating] = np.mean(all_means, axis=0)
    else:
        width = sightings[0].vectors.shape[1] if sightings else 0
        centre = np.zeros(width, np.float32)
    deviations = {
        name: np.stack(own) - np.mean(own, axis=0)
        for name, own in by_name.items()
        if len(own) > 1
    }
    return centre, deviations


def _deviations(sightings: Sequence[NamedSighting]) -> dict[str, NDArray[np.float64]]:
    """For each individual named on more than one occasion, how her sightings
    differ from her mean one. Names are in the order they first appear."""
    return _centre_and_deviations(sightings)[1]


def _concat_known(ordered: Sequence[NamedSighting]) -> Vectors:
    """Concatenate every sighting's initial and `later` embeddings in one pass
    without allocating intermediate per-sighting `known` arrays."""
    parts: list[Vectors] = []
    for sighting in ordered:
        parts.append(sighting.vectors)
        if sighting.later is not None and len(sighting.later):
            parts.append(sighting.later)
    return np.concatenate(parts)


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
    _dense: NDArray[np.float32] | None = field(default=None, repr=False, compare=False)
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
        if self._dense is not None:
            object.__setattr__(self, "_transform32", self._dense)
            object.__setattr__(self, "_dirs32", None)
            object.__setattr__(self, "_scaled_dirs32", None)
            return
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
        cls,
        parts: Sequence[NDArray[np.float64]],
        centre: NDArray[np.floating],
        *,
        symmetric: bool = True,
    ) -> Adaptation | None:
        """Learnt from how each individual's sightings differ (`_deviations`).

        When `symmetric` is False and the within-individual Gram matrix is full
        rank, uses an upper-triangular Cholesky factor `R = L^{-T}` (which
        preserves every cosine similarity of `A^{-1/2}` while avoiding an
        O(D^3) eigendecomposition), falling back to `eigh` when rank-deficient.
        """
        if not parts:
            return None
        deviations = np.concatenate(parts)
        rows_count, dims = deviations.shape
        if rows_count >= dims:
            gram = deviations.T @ deviations
            if not symmetric:
                factor = _cholesky_transform(gram)
                if factor is not None:
                    return cls(
                        np.asarray(centre, np.float64),
                        np.empty((dims, 0), np.float64),
                        np.empty(0, np.float64),
                        _dense=factor,
                    )
            values, axes = np.linalg.eigh(gram)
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
        return self._apply_with_usable(vectors, usable_rows(vectors))[0]

    def _apply_with_usable(
        self,
        vectors: Vectors,
        usable: NDArray[np.bool_],
        *,
        in_place: bool = False,
    ) -> tuple[Vectors, NDArray[np.bool_]]:
        if usable.all():
            if in_place and vectors.dtype == np.float32:
                vectors -= self._centre32
                return self._damped_with_usable(vectors)
            return self._damped_with_usable(vectors - self._centre32)
        adapted = np.zeros(vectors.shape, np.float32)
        post = np.zeros(len(vectors), np.bool_)
        if usable.any():
            adapted[usable], post[usable] = self._damped_with_usable(
                vectors[usable] - self._centre32
            )
        return adapted, post

    def _damped_with_usable(self, moved: Vectors) -> tuple[Vectors, NDArray[np.bool_]]:
        """Pictures less the centre, damped and back at unit length, together
        with which adapted rows have positive finite norm."""
        if self._transform32 is not None:
            moved = moved @ self._transform32
        else:
            assert self._scaled_dirs32 is not None and self._dirs32 is not None
            moved = moved + (moved @ self._scaled_dirs32) @ self._dirs32.T
        squares = np.einsum("ij,ij->i", moved, moved)
        post_usable = np.isfinite(squares) & (squares > 0)
        np.sqrt(squares, out=squares)
        np.maximum(squares, np.float32(1e-12), out=squares)
        moved /= squares[:, None]
        return moved, post_usable


def _l2_in_place(vectors: Vectors) -> Vectors:
    """Normalise each row of `vectors` to unit length in place without an
    intermediate copy."""
    norms = np.einsum("ij,ij->i", vectors, vectors)
    np.sqrt(norms, out=norms)
    np.maximum(norms, np.float32(1e-12), out=norms)
    vectors /= norms[:, None]
    return vectors


def _inv_lower_tri(lower: NDArray[np.float64], block: int = 128) -> NDArray[np.float64]:
    """Invert a lower-triangular matrix via recursive block partitioning."""
    size = lower.shape[0]
    if size <= block:
        return np.asarray(np.linalg.inv(lower), np.float64)
    mid = size // 2
    top_inv = _inv_lower_tri(lower[:mid, :mid], block)
    bot_inv = _inv_lower_tri(lower[mid:, mid:], block)
    out = np.zeros_like(lower)
    out[:mid, :mid] = top_inv
    out[mid:, mid:] = bot_inv
    out[mid:, :mid] = -(bot_inv @ lower[mid:, :mid]) @ top_inv
    return out


def _cholesky_transform(
    gram: NDArray[np.float64], certified: bool = False
) -> NDArray[np.float32] | None:
    """Return an upper-triangular float32 factor `R = L^{-T}` satisfying
    `R R^T = (I + G / (DAMPING * trace(G) / D))^{-1}` when `G` is provably full
    rank (`min_eig > trace(G) * 1e-10 >= top_eig * 1e-10`), else `None`.

    When `certified` is True, the caller has already proven `min_eig(G) >
    trace(G) * 1e-10` via Weyl monotonicity from the session's non-candidate
    base Gram matrix.

    Because `R = T Q` for an orthogonal `Q`, `(x R) / ||x R||` preserves every
    cosine similarity of the symmetric square-root whitening `T = A^{-1/2}`
    while avoiding an O(D^3) eigendecomposition.
    """
    dims = gram.shape[0]
    trace = float(np.trace(gram))
    if trace <= 0.0:
        return None
    try:
        if not certified:
            shifted = gram.copy()
            shifted.flat[:: dims + 1] -= trace * 1e-10
            np.linalg.cholesky(shifted)
        n_floor = DAMPING * trace / dims
        scaled = gram / n_floor
        scaled.flat[:: dims + 1] += 1.0
        lower = np.linalg.cholesky(scaled)
    except np.linalg.LinAlgError:
        return None
    return np.ascontiguousarray(_inv_lower_tri(lower).T.astype(np.float32))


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
            centre, deviations = _centre_and_deviations(sightings)
        else:
            deviations = _deviations(sightings)
        names = tuple(sorted({sighting.name for sighting in sightings}))
        index = {name: position for position, name in enumerate(names)}
        ordered = sorted(sightings, key=lambda sighting: index[sighting.name])
        counts = np.zeros(len(names), np.intp)
        for sighting in ordered:
            counts[index[sighting.name]] += len(sighting.vectors) + (
                0 if sighting.later is None else len(sighting.later)
            )
        pictures = _concat_known(ordered)
        adaptation = Adaptation.learnt(
            list(deviations.values()), centre, symmetric=False
        )
        usable = usable_rows(pictures)
        if adaptation is None:
            adapted, post_usable = pictures, usable
        else:
            adapted, post_usable = adaptation._apply_with_usable(
                pictures, usable, in_place=True
            )
        offsets = np.concatenate([np.zeros(1, np.intp), np.cumsum(counts)])
        return cls(
            names,
            adapted,
            np.repeat(np.arange(len(counts), dtype=np.intp), counts),
            adaptation,
            offsets,
            _gallery_bias(adapted, offsets, usable=post_usable),
        )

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
        count = len(self.names)
        if len(self.offsets) == count + 1:
            pooled = _pool_rows(similarity, self.offsets, count).mean(axis=0)
        else:
            pooled = _pool_similarity(similarity, self.offsets, self.owners, count)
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
        counts = np.zeros(len(names), np.intp)
        for sighting in ordered:
            counts[index[sighting.name]] += len(sighting.vectors) + (
                0 if sighting.later is None else len(sighting.later)
            )
        return cls(
            names, counts, _concat_known(ordered), _deviations(sightings), centre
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
            symmetric=False,
        )
        pictures = (
            self.pictures if kept.all() else self.pictures[np.repeat(kept, self.counts)]
        )
        usable = usable_rows(pictures)
        if adaptation is None:
            adapted, post_usable = pictures, usable
        else:
            adapted, post_usable = adaptation._apply_with_usable(
                pictures, usable, in_place=not kept.all()
            )
        offsets = np.concatenate([np.zeros(1, np.intp), np.cumsum(counts)])
        return Gallery(
            tuple(compress(self.names, kept)),
            adapted,
            np.repeat(np.arange(len(counts), dtype=np.intp), counts),
            adaptation,
            offsets,
            _gallery_bias(adapted, offsets, usable=post_usable),
        )


def _pool_rows(
    similarity: NDArray[np.float32],
    offsets: NDArray[np.intp],
    count: int,
    *,
    in_place: bool = True,
) -> NDArray[np.float32]:
    """Pool each row's top-`NEAREST` similarities per owner.

    When `in_place` is True (default), mutates `similarity` in place to avoid
    copies. When `in_place` is False, copies each owner's slice into one
    reusable scratch buffer so `similarity` remains untouched.
    """
    n_rows = similarity.shape[0]
    per_row = np.empty((n_rows, count), np.float32)
    rows = np.arange(n_rows)
    inv_k = np.float32(1.0 / NEAREST)
    scratch: NDArray[np.float32] | None = None
    if count > 0:
        max_cols = int(np.diff(offsets).max())
        if max_cols > NEAREST and (not in_place or similarity.shape[1] > max_cols * 4):
            scratch = np.empty((n_rows, max_cols), np.float32)
    for owner in range(count):
        first, end = int(offsets[owner]), int(offsets[owner + 1])
        cols = end - first
        if cols == 0:
            per_row[:, owner] = 0.0
        elif cols <= NEAREST:
            per_row[:, owner] = similarity[:, first:end].mean(axis=1)
        else:
            if scratch is None:
                own = similarity[:, first:end]
            else:
                own = scratch[:, :cols]
                np.copyto(own, similarity[:, first:end])
            acc = np.zeros(n_rows, np.float32)
            for _ in range(NEAREST - 1):
                best = own.argmax(axis=1)
                acc += own[rows, best]
                own[rows, best] = -np.inf
            acc += own.max(axis=1)
            per_row[:, owner] = acc * inv_k
    return per_row


def _bias_from_totals(
    col_sum: NDArray[np.float64],
    diag: NDArray[np.float64],
    active: NDArray[np.bool_],
) -> NDArray[np.float32]:
    count = len(active)
    active_count = int(active.sum())
    if count < 3 or active_count < 3 or HUB_WEIGHT == 0.0:
        return np.zeros(max(0, count), np.float32)
    mu = np.zeros(count, np.float64)
    mu[active] = (col_sum[active] - diag[active]) / (active_count - 1)
    global_mean = float(mu[active].mean())
    weight = (active_count - 1) / (active_count - 1 + HUB_SHRINK)
    bias = np.zeros(count, np.float32)
    bias[active] = (HUB_WEIGHT * weight * (mu[active] - global_mean)).astype(np.float32)
    return bias


def _gallery_bias(
    vectors: Vectors,
    offsets: NDArray[np.intp],
    *,
    usable: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    """Zero-centred, shrunk mean-only impostor bias per owner from gallery-only
    cross-owner similarities (no query leakage)."""
    count = len(offsets) - 1
    if count < 3 or HUB_WEIGHT == 0.0 or not len(vectors):
        return np.zeros(max(0, count), np.float32)
    probes: list[tuple[int, Vectors]] = []
    if usable is None:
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
        lengths = np.asarray([len(probe) for _, probe in batch], np.intp)
        starts = np.cumsum([0, *lengths[:-1]])
        similarity = np.concatenate([probe for _, probe in batch]) @ vectors.T
        per_row = _pool_rows(similarity, offsets, count)
        means = (
            np.add.reduceat(per_row.astype(np.float64), starts, axis=0)
            / lengths[:, None]
        )
        owners_arr = np.asarray([owner for owner, _ in batch], np.intp)
        col_sum += means.sum(axis=0)
        diag[owners_arr] = means[np.arange(len(batch)), owners_arr]
        active[owners_arr] = True
    return _bias_from_totals(col_sum, diag, active)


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
    best_sim: float,
    second_sim: float,
    best_name: str,
) -> tuple[Outlier, bool] | None:
    """Return `(outlier, from_strong_branch)` when `ordered[pos]` clearly
    contradicts its provider-assigned name, else `None`."""
    sighting = ordered[pos]
    own_count = counts[sighting.name]
    may_branch1 = (
        own_count >= OUTLIER_OWN_MIN
        and counts[best_name] >= OUTLIER_OTHER_MIN
        and best_sim >= OUTLIER_OTHER_MIN_SIM
        and best_sim - second_sim >= OUTLIER_GAP_MIN
    )
    may_branch2 = (
        own_count >= OUTLIER_SURE_OWN_MIN
        and (own_count >= OUTLIER_OWN_MIN or len(names) >= OUTLIER_DUP_MIN_NAMES)
        and counts[best_name] >= OUTLIER_OWN_MIN
        and best_sim >= OUTLIER_SURE_OTHER_MIN_SIM
    )
    if own_count >= OUTLIER_SURE_OWN_MIN and (may_branch1 or may_branch2):
        own_a, own_b = int(offsets[own_idx]), int(offsets[own_idx + 1])
        pos_a, pos_b = int(starts[pos]), int(starts[pos + 1])
        own_valid = np.concatenate([usable_mask[own_a:pos_a], usable_mask[pos_b:own_b]])
        own_cols = np.concatenate([sub[:, own_a:pos_a], sub[:, pos_b:own_b]], axis=1)[
            :, own_valid
        ]
        if own_cols.shape[1] > 0:
            own_sim = _top_mean(own_cols)
            if may_branch1 and own_sim - best_sim < OUTLIER_DIFF_MAX:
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
                may_branch2
                and own_sim <= OUTLIER_SURE_OWN_MAX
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
        or session_counts[best_name] < OUTLIER_OTHER_MIN
        or counts[best_name] < OUTLIER_OWN_MIN
        or best_sim < OUTLIER_DUP_OTHER_MIN_SIM
        or best_sim - second_sim < OUTLIER_DUP_GAP_MIN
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


def _batch_best_others(
    sim: NDArray[np.float32],
    offsets: NDArray[np.intp],
    lengths: Sequence[int],
    group_ids: Sequence[int],
    ordered: Sequence[NamedSighting],
    index: Mapping[str, int],
    count: int,
) -> tuple[
    NDArray[np.intp], NDArray[np.intp], NDArray[np.float32], NDArray[np.float32]
]:
    """Pool `sim` per owner without mutating it and return each batch sighting's
    own index, best other index, best other score, and second-best other score."""
    per_row = _pool_rows(sim, offsets, count, in_place=False)
    batch_lengths = np.asarray([lengths[pos] for pos in group_ids], np.intp)
    batch_starts = np.cumsum([0, *batch_lengths[:-1]])
    batch_scores = (
        np.add.reduceat(per_row, batch_starts, axis=0)
        / batch_lengths.astype(np.float32)[:, None]
    )
    batch_rows = np.arange(len(group_ids))
    own_indices = np.asarray([index[ordered[pos].name] for pos in group_ids], np.intp)
    batch_scores[batch_rows, own_indices] = -np.inf
    best_idx = batch_scores.argmax(axis=1)
    best_sims = batch_scores[batch_rows, best_idx]
    batch_scores[batch_rows, best_idx] = -np.inf
    second_sims = batch_scores.max(axis=1)
    return own_indices, best_idx, best_sims, second_sims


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
    lengths = [len(sighting.vectors) for sighting in ordered]
    starts = np.cumsum([0, *lengths])
    owner_counts = np.zeros(len(names), np.intp)
    for sighting, length in zip(ordered, lengths, strict=True):
        owner_counts[index[sighting.name]] += length
    offsets = np.concatenate([np.zeros(1, np.intp), np.cumsum(owner_counts)])
    all_vectors = _centred_l2(
        np.concatenate([sighting.vectors for sighting in ordered]), centre
    )
    usable_mask = usable_rows(all_vectors)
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
        query = np.concatenate(
            [all_vectors[int(starts[pos]) : int(starts[pos + 1])] for pos in group_ids]
        )
        sim = query @ all_vectors.T
        own_indices, best_idx, best_sims, second_sims = _batch_best_others(
            sim, offsets, lengths, group_ids, ordered, index, len(names)
        )
        cursor = 0
        for bi, pos in enumerate(group_ids):
            span = lengths[pos]
            found = _check_outlier(
                pos,
                ordered,
                int(own_indices[bi]),
                starts,
                sim[cursor : cursor + span],
                usable_mask,
                names,
                offsets,
                counts,
                session_counts,
                float(best_sims[bi]),
                float(second_sims[bi]),
                names[int(best_idx[bi])],
            )
            if found is not None:
                flagged.append(found)
            cursor += span
    return sorted(
        _spare_emptied_strong(flagged, counts), key=lambda item: item.own - item.other
    )


def _mask_suspect_batch(
    sim: NDArray[np.float32],
    ordered: Sequence[NamedSighting],
    group_ids: Sequence[int],
    index: Mapping[str, int],
    starts: NDArray[np.intp],
    offsets: NDArray[np.intp],
) -> tuple[dict[int, float], set[int]]:
    """Mask each sighting's own columns in `sim` when at least `NEAREST` own
    columns remain so `_pool_rows` computes exact leave-one-sighting-out own
    scores in place; return explicit own-score overrides for smaller remainders
    and single-sighting indices."""
    own_override: dict[int, float] = {}
    single_sighting: set[int] = set()
    cursor = 0
    for bi, pos in enumerate(group_ids):
        sighting = ordered[pos]
        span = len(sighting.vectors)
        own_idx = index[sighting.name]
        own_a, own_b = int(offsets[own_idx]), int(offsets[own_idx + 1])
        start, end = int(starts[pos]), int(starts[pos + 1])
        remaining = (own_b - own_a) - (end - start)
        if remaining >= NEAREST:
            sim[cursor : cursor + span, start:end] = -np.inf
        elif remaining > 0:
            sub = sim[cursor : cursor + span]
            own_override[bi] = float(
                (sub[:, own_a:start].sum(axis=1) + sub[:, end:own_b].sum(axis=1)).mean()
                / remaining
            )
        else:
            single_sighting.add(bi)
        cursor += span
    return own_override, single_sighting


def _score_suspect_batch(
    batch_scores: NDArray[np.float32],
    ordered: Sequence[NamedSighting],
    group_ids: Sequence[int],
    index: Mapping[str, int],
    gallery: Gallery,
    threshold: float,
    single_sighting: set[int],
    own_override: Mapping[int, float],
) -> list[Suspect]:
    count = len(gallery.names)
    found: list[Suspect] = []
    for bi, pos in enumerate(group_ids):
        sighting = ordered[pos]
        usable = usable_rows(sighting.vectors)
        if not usable.any():
            continue
        scale = float(usable.mean())
        own_idx = index[sighting.name]
        row = batch_scores[bi]
        if bi in single_sighting:
            if count < 3:
                continue
            mask = np.ones(count, bool)
            mask[own_idx] = False
            adjusted = gallery._apply_bias(row, scale)
            margins = np.full(count, -np.inf, np.float32)
            margins[mask] = runner_up_margin(adjusted[mask])
        else:
            if bi in own_override:
                row[own_idx] = own_override[bi]
            margins = runner_up_margin(gallery._apply_bias(row, scale))
        top = int(margins.argmax())
        suggested = gallery.names[top]
        strength = float(margins[top])
        if suggested != sighting.name and strength >= threshold:
            found.append(
                Suspect(sighting.id, sighting.name, suggested, False, strength)
            )
    return found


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
    count = len(gallery.names)
    if threshold is None or not candidates or count < 2 or len(quarantined) >= limit:
        return quarantined[:limit]
    index = {name: position for position, name in enumerate(gallery.names)}
    ordered = sorted(sightings, key=lambda sighting: index[sighting.name])
    starts = np.cumsum(
        [
            0,
            *(
                len(sighting.vectors)
                + (0 if sighting.later is None else len(sighting.later))
                for sighting in ordered
            ),
        ]
    )
    quarantined_ids = {item.id for item in outliers}
    checks = [
        pos
        for pos, sighting in enumerate(ordered)
        if sighting.id in candidates and sighting.id not in quarantined_ids
    ]
    if not checks or len(gallery.offsets) != count + 1:
        return quarantined[:limit]
    reuse_adapted = int(starts[-1]) == len(gallery.vectors)
    row_limit = max(1, BATCH_ELEMENTS_MAX // max(1, len(gallery.vectors)))
    advisory: list[Suspect] = []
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
        adapted_query = (
            np.concatenate(
                [
                    gallery.vectors[
                        int(starts[pos]) : int(starts[pos]) + len(ordered[pos].vectors)
                    ]
                    for pos in group_ids
                ]
            )
            if reuse_adapted
            else gallery._adapted(
                np.concatenate([ordered[pos].vectors for pos in group_ids])
            )
        )
        sim = adapted_query @ gallery.vectors.T
        own_override, single_sighting = _mask_suspect_batch(
            sim, ordered, group_ids, index, starts, gallery.offsets
        )
        per_row = _pool_rows(sim, gallery.offsets, count)
        batch_lengths = np.asarray(
            [len(ordered[pos].vectors) for pos in group_ids], np.intp
        )
        batch_starts = np.cumsum([0, *batch_lengths[:-1]])
        batch_scores = (
            np.add.reduceat(per_row, batch_starts, axis=0)
            / batch_lengths.astype(np.float32)[:, None]
        )
        advisory.extend(
            _score_suspect_batch(
                batch_scores,
                ordered,
                group_ids,
                index,
                gallery,
                threshold,
                single_sighting,
                own_override,
            )
        )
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


def _fold_count(total_asking: int) -> int:
    """Use balanced 5-fold splits once enough asking sightings keep the pooled
    answer count at or above `CALIBRATION_ANSWERS_TARGET`, else `FOLDS` draws."""
    if total_asking * BALANCED_BLOCKS >= CALIBRATION_ANSWERS_TARGET:
        return BALANCED_BLOCKS
    return FOLDS


def _withheld_folds(
    candidates: Sequence[str], seed: int, session: str, folds: int = FOLDS
) -> list[frozenset[str]]:
    """Draw stranger subsets for `session` using a per-session seed.

    When `folds == BALANCED_BLOCKS` (5) and at least five candidates exist,
    partition `candidates` into five disjoint blocks (with larger blocks
    interleaved so consecutive pair sizes stay balanced) and withhold each
    adjacent pair: every candidate is withheld in exactly 2 of 5 folds (40%)
    with zero leakage and lower per-individual sampling variance.
    """
    count = round(STRANGERS * len(candidates))
    if len(candidates) > 1:
        # Three names stay where they can: scores against fewer names run
        # higher, and would set a threshold the whole herd never reaches.
        count = min(max(1, count), max(1, len(candidates) - 3))
    if count == 0:
        return [frozenset()]
    digest = hashlib.blake2b(f"{seed}:{session}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    if folds == BALANCED_BLOCKS and len(candidates) >= BALANCED_BLOCKS:
        perm = [str(name) for name in rng.permutation(candidates)]
        raw_blocks = [perm[i::BALANCED_BLOCKS] for i in range(BALANCED_BLOCKS)]
        # Interleave larger blocks so consecutive pairs never pair two ceil
        # blocks unnecessarily (e.g. 7 candidates: [2, 1, 2, 1, 1] -> pairs <= 3).
        blocks = [raw_blocks[order] for order in (0, 3, 1, 4, 2)]
        return [
            frozenset(blocks[k] + blocks[(k + 1) % BALANCED_BLOCKS])
            for k in range(BALANCED_BLOCKS)
        ]
    return [
        frozenset(str(name) for name in rng.choice(candidates, count, False))
        for _ in range(FOLDS)
    ]


@dataclass(frozen=True)
class _FoldTransform:
    """Linear whitening operator applied to pre-centred usable rows."""

    dense: NDArray[np.float32] | None
    dirs: NDArray[np.float32] | None
    scaled_dirs: NDArray[np.float32] | None

    def apply(self, centered: Vectors, usable: NDArray[np.bool_]) -> Vectors:
        if self.dense is not None:
            out = centered @ self.dense
        else:
            assert self.dirs is not None and self.scaled_dirs is not None
            out = centered + (centered @ self.scaled_dirs) @ self.dirs.T
        _l2_in_place(out)
        if not usable.all():
            out[~usable] = 0.0
        return out


@dataclass(frozen=True)
class _PrecomputedSighting:
    """One sighting's `known` embeddings pre-centred once for `calibrate`."""

    sighting: NamedSighting
    raw: Vectors
    centered: Vectors
    usable: NDArray[np.bool_]
    mean: NDArray[np.float64] | None


@dataclass(frozen=True)
class _SessionGrams:
    """Within-individual deviation summaries reused across one session's folds."""

    non_cand_parts: tuple[NDArray[np.float64], ...]
    cand_dev: dict[str, NDArray[np.float64]]
    non_cand_rows: int
    full_gram: NDArray[np.float64] | None
    cand_grams: dict[str, NDArray[np.float64]]
    base_full_rank: bool
    small_dev: NDArray[np.float64] | None
    small_inner: NDArray[np.float64] | None
    small_spans: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class _SessionWork:
    """Everything shared across one calibration session's stranger folds."""

    names: tuple[str, ...]
    offsets: NDArray[np.intp]
    ordered_raw: tuple[Vectors, ...]
    centered: Vectors
    usable: NDArray[np.bool_]
    probe_rows: dict[int, NDArray[np.intp]]
    queries: tuple[NamedSighting, ...]
    q_raw: Vectors
    q_centered: Vectors
    q_usable: NDArray[np.bool_]
    q_cuts: NDArray[np.intp]
    q_scale: NDArray[np.float32]
    grams: _SessionGrams
    _raw_cache: list[Vectors] = field(default_factory=list, repr=False)

    @property
    def raw(self) -> Vectors:
        if not self._raw_cache:
            self._raw_cache.append(np.concatenate(self.ordered_raw))
        return self._raw_cache[0]


def _precompute_sightings(
    sightings: Sequence[NamedSighting], centre32: Vectors
) -> list[_PrecomputedSighting]:
    prepared: list[_PrecomputedSighting] = []
    for sighting in sightings:
        raw = sighting.known
        usable = usable_rows(raw)
        centered = raw - centre32
        if not usable.all():
            centered[~usable] = 0.0
        vec_usable = usable[: len(sighting.vectors)]
        mean = (
            sighting.vectors[vec_usable].mean(axis=0, dtype=np.float64)
            if vec_usable.any()
            else None
        )
        prepared.append(_PrecomputedSighting(sighting, raw, centered, usable, mean))
    return prepared


def _owner_probe_rows(
    usable: NDArray[np.bool_], offsets: NDArray[np.intp], count: int
) -> dict[int, NDArray[np.intp]]:
    probe_rows: dict[int, NDArray[np.intp]] = {}
    for owner in range(count):
        first, end = int(offsets[owner]), int(offsets[owner + 1])
        rows = first + np.flatnonzero(usable[first:end])
        if not len(rows):
            continue
        if len(rows) > HUB_PROBES:
            picks = np.linspace(0, len(rows) - 1, HUB_PROBES).round()
            rows = rows[np.unique(picks.astype(int))]
        probe_rows[owner] = rows
    return probe_rows


def _is_full_rank_margin(base_gram: NDArray[np.float64], trace_bound: float) -> bool:
    """Certify `min_eig(base_gram) > trace_bound * 1e-10`. By Weyl monotonicity,
    adding any PSD candidate Gram matrices preserves full rank across folds."""
    if trace_bound <= 0.0:
        return False
    dims = base_gram.shape[0]
    shifted = base_gram.copy()
    shifted.flat[:: dims + 1] -= trace_bound * 1e-10
    try:
        np.linalg.cholesky(shifted)
    except np.linalg.LinAlgError:
        return False
    return True


def _build_session_grams(
    others: Sequence[_PrecomputedSighting],
    candidates: Sequence[str],
    dims: int,
    unique_folds: int,
) -> _SessionGrams:
    means_by_name: defaultdict[str, list[NDArray[np.float64]]] = defaultdict(list)
    for item in others:
        if item.mean is not None:
            means_by_name[item.sighting.name].append(item.mean)
    deviations = {
        name: np.stack(own) - np.mean(own, axis=0)
        for name, own in means_by_name.items()
        if len(own) > 1
    }
    cand_set = set(candidates)
    non_cand_parts = tuple(
        diff for name, diff in deviations.items() if name not in cand_set
    )
    cand_dev = {name: deviations[name] for name in candidates if name in deviations}
    non_cand_rows = sum(len(part) for part in non_cand_parts)
    total_dev_rows = non_cand_rows + sum(len(part) for part in cand_dev.values())

    if total_dev_rows >= dims:
        base_gram = (
            (stacked := np.concatenate(non_cand_parts)).T @ stacked
            if non_cand_parts
            else np.zeros((dims, dims), np.float64)
        )
        if unique_folds > len(cand_dev):
            cand_grams = {name: diff.T @ diff for name, diff in cand_dev.items()}
            full_gram = base_gram.copy()
            for mat in cand_grams.values():
                full_gram += mat
        else:
            cand_grams = {}
            if cand_dev:
                all_cand = np.concatenate(list(cand_dev.values()))
                full_gram = base_gram + all_cand.T @ all_cand
            else:
                full_gram = base_gram
        base_full_rank = non_cand_rows >= dims and _is_full_rank_margin(
            base_gram, float(np.trace(full_gram))
        )
        return _SessionGrams(
            non_cand_parts,
            cand_dev,
            non_cand_rows,
            full_gram,
            cand_grams,
            base_full_rank,
            None,
            None,
            {},
        )
    if total_dev_rows > 0:
        chunks = [*non_cand_parts]
        small_spans: dict[str, tuple[int, int]] = {}
        cursor = non_cand_rows
        for name, diff in cand_dev.items():
            small_spans[name] = (cursor, cursor + len(diff))
            chunks.append(diff)
            cursor += len(diff)
        small_dev = np.concatenate(chunks)
        return _SessionGrams(
            non_cand_parts,
            cand_dev,
            non_cand_rows,
            None,
            {},
            False,
            small_dev,
            small_dev @ small_dev.T,
            small_spans,
        )
    return _SessionGrams(
        non_cand_parts, cand_dev, non_cand_rows, None, {}, False, None, None, {}
    )


def _build_session_work(
    others: Sequence[_PrecomputedSighting],
    queries: Sequence[NamedSighting],
    candidates: Sequence[str],
    centre32: Vectors,
    unique_folds: int,
) -> _SessionWork:
    names = tuple(sorted({item.sighting.name for item in others}))
    index = {name: pos for pos, name in enumerate(names)}
    ordered = sorted(others, key=lambda item: index[item.sighting.name])
    counts = np.zeros(len(names), np.intp)
    for item in ordered:
        counts[index[item.sighting.name]] += len(item.raw)
    offsets = np.concatenate([np.zeros(1, np.intp), np.cumsum(counts)])
    ordered_raw = tuple(item.raw for item in ordered)
    centered = np.concatenate([item.centered for item in ordered])
    usable = np.concatenate([item.usable for item in ordered])

    q_cuts = np.cumsum([0, *(len(query.vectors) for query in queries)])
    q_raw = np.concatenate([query.vectors for query in queries])
    q_usable = usable_rows(q_raw)
    q_scale = np.asarray(
        [
            float(q_usable[q_cuts[i] : q_cuts[i + 1]].mean())
            for i in range(len(queries))
        ],
        np.float32,
    )
    q_centered = q_raw - centre32
    if not q_usable.all():
        q_centered[~q_usable] = 0.0

    return _SessionWork(
        names,
        offsets,
        ordered_raw,
        centered,
        usable,
        _owner_probe_rows(usable, offsets, len(names)),
        tuple(queries),
        q_raw,
        q_centered,
        q_usable,
        q_cuts,
        q_scale,
        _build_session_grams(others, candidates, centered.shape[1], unique_folds),
    )


def _transform_from_eigh(
    values: NDArray[np.float64],
    directions: NDArray[np.float64],
    rows_count: int,
    dims: int,
) -> _FoldTransform:
    variance = values / rows_count
    floor = DAMPING * variance.mean()
    factors = np.sqrt(floor / (variance + floor)) - 1.0
    if len(values) * 3 >= dims:
        dense = (
            np.eye(dims, dtype=np.float64) + (directions * factors) @ directions.T
        ).astype(np.float32)
        return _FoldTransform(dense, None, None)
    return _FoldTransform(
        None,
        directions.astype(np.float32),
        (directions * factors).astype(np.float32),
    )


def _transform_from_gram(
    grams: _SessionGrams, strangers: frozenset[str], dev_rows: int, dims: int
) -> _FoldTransform | None:
    assert grams.full_gram is not None
    sub_gram = grams.full_gram.copy()
    if grams.cand_grams:
        for name in strangers:
            if name in grams.cand_grams:
                sub_gram -= grams.cand_grams[name]
    else:
        str_parts = [
            grams.cand_dev[name] for name in strangers if name in grams.cand_dev
        ]
        if str_parts:
            stacked = np.concatenate(str_parts)
            sub_gram -= stacked.T @ stacked
    dense = _cholesky_transform(sub_gram, certified=grams.base_full_rank)
    if dense is not None:
        return _FoldTransform(dense, None, None)
    values, axes = np.linalg.eigh(sub_gram)
    top = float(values[-1]) if values.size else 0.0
    if top <= 0.0 or not (kept := values > top * 1e-10).any():
        return None
    return _transform_from_eigh(values[kept], axes[:, kept], dev_rows, dims)


def _transform_from_small(
    grams: _SessionGrams, strangers: frozenset[str], dims: int
) -> _FoldTransform | None:
    if grams.small_inner is not None and grams.small_dev is not None:
        mask = np.ones(len(grams.small_dev), np.bool_)
        for name in strangers:
            if name in grams.small_spans:
                start, end = grams.small_spans[name]
                mask[start:end] = False
        sub_dev = grams.small_dev[mask]
        sub_inner = grams.small_inner[np.ix_(mask, mask)]
    else:
        parts = [
            *grams.non_cand_parts,
            *(diff for name, diff in grams.cand_dev.items() if name not in strangers),
        ]
        sub_dev = np.concatenate(parts)
        sub_inner = sub_dev @ sub_dev.T
    values, left = np.linalg.eigh(sub_inner)
    top = float(values[-1]) if values.size else 0.0
    if top <= 0.0 or not (kept := values > top * 1e-10).any():
        return None
    directions = (sub_dev.T @ left[:, kept]) / np.sqrt(values[kept])
    return _transform_from_eigh(values[kept], directions, len(sub_dev), dims)


def _fold_transform(
    work: _SessionWork, strangers: frozenset[str]
) -> _FoldTransform | None:
    dims = work.centered.shape[1]
    grams = work.grams
    dev_rows = grams.non_cand_rows + sum(
        len(diff) for name, diff in grams.cand_dev.items() if name not in strangers
    )
    if dev_rows == 0:
        return None
    if grams.full_gram is not None and dev_rows >= dims:
        return _transform_from_gram(grams, strangers, dev_rows, dims)
    return _transform_from_small(grams, strangers, dims)


def _pool_chunk_spans(
    sim: NDArray[np.float32],
    local_spans: Sequence[tuple[int, int, int]],
    per_row: NDArray[np.float32],
    pq_rows: NDArray[np.intp],
) -> None:
    inv_k = np.float32(1.0 / NEAREST)
    n_rows = len(pq_rows)
    for out_pos, a0, b0 in local_spans:
        cols = b0 - a0
        if cols == 0:
            per_row[:, out_pos] = 0.0
        elif cols <= NEAREST:
            per_row[:, out_pos] = sim[:, a0:b0].mean(axis=1)
        else:
            own = sim[:, a0:b0]
            acc = np.zeros(n_rows, np.float32)
            for _ in range(NEAREST - 1):
                best = own.argmax(axis=1)
                acc += own[pq_rows, best]
                own[pq_rows, best] = -np.inf
            acc += own.max(axis=1)
            per_row[:, out_pos] = acc * inv_k


def _stream_owner_scores(
    work: _SessionWork,
    kept_idx: Sequence[int],
    pq: Vectors,
    transform: _FoldTransform | None,
) -> NDArray[np.float32]:
    k_cnt = len(kept_idx)
    per_row = np.empty((len(pq), k_cnt), np.float32)
    pq_rows = np.arange(len(pq))
    pos = 0
    while pos < k_cnt:
        run_owner = kept_idx[pos]
        run_a = int(work.offsets[run_owner])
        local_spans: list[tuple[int, int, int]] = []
        run_rows = 0
        prev_owner = run_owner - 1
        while pos < k_cnt:
            owner = kept_idx[pos]
            if owner != prev_owner + 1:
                break
            cnt = int(work.offsets[owner + 1] - work.offsets[owner])
            if local_spans and run_rows + cnt > CALIBRATION_CHUNK_ROWS:
                break
            local_spans.append((pos, run_rows, run_rows + cnt))
            run_rows += cnt
            prev_owner = owner
            pos += 1
        if run_rows == 0:
            for out_pos, _, _ in local_spans:
                per_row[:, out_pos] = 0.0
            continue
        run_b = run_a + run_rows
        v_chunk = (
            transform.apply(work.centered[run_a:run_b], work.usable[run_a:run_b])
            if transform is not None
            else work.raw[run_a:run_b]
        )
        _pool_chunk_spans(pq @ v_chunk.T, local_spans, per_row, pq_rows)
    return per_row


def _fold_bias(
    probe_scores: NDArray[np.float32],
    probe_positions: Sequence[int],
    probe_slices: Sequence[NDArray[np.intp]],
    k_cnt: int,
) -> NDArray[np.float32]:
    lengths = np.asarray([len(sl) for sl in probe_slices], np.intp)
    starts = np.cumsum([0, *lengths[:-1]])
    means = (
        np.add.reduceat(probe_scores.astype(np.float64), starts, axis=0)
        / lengths[:, None]
    )
    pos_arr = np.asarray(probe_positions, np.intp)
    col_sum = means.sum(axis=0)
    diag = np.zeros(k_cnt, np.float64)
    diag[pos_arr] = means[np.arange(len(pos_arr)), pos_arr]
    active = np.zeros(k_cnt, np.bool_)
    active[pos_arr] = True
    return _bias_from_totals(col_sum, diag, active)


def _score_fast_fold(
    work: _SessionWork, strangers: frozenset[str]
) -> list[CalibrationAnswer]:
    kept_idx = [pos for pos, name in enumerate(work.names) if name not in strangers]
    k_cnt = len(kept_idx)
    if not k_cnt:
        return []
    kept_names = [work.names[pos] for pos in kept_idx]
    kept_set = set(kept_names)
    transform = _fold_transform(work, strangers)

    probe_positions: list[int] = []
    probe_slices: list[NDArray[np.intp]] = []
    for pos, owner in enumerate(kept_idx):
        if owner in work.probe_rows:
            probe_positions.append(pos)
            probe_slices.append(work.probe_rows[owner])

    use_bias = k_cnt >= 3 and len(probe_positions) >= 3 and HUB_WEIGHT != 0.0
    if use_bias:
        probe_idx = np.concatenate(probe_slices)
        p_adap = (
            transform.apply(work.centered[probe_idx], np.ones(len(probe_idx), np.bool_))
            if transform is not None
            else work.raw[probe_idx]
        )
    else:
        p_adap = np.empty((0, work.centered.shape[1]), np.float32)

    q_adap = (
        transform.apply(work.q_centered, work.q_usable)
        if transform is not None
        else work.q_raw
    )
    n_probes = len(p_adap)
    per_row = _stream_owner_scores(
        work, kept_idx, np.concatenate([p_adap, q_adap]), transform
    )
    bias = (
        _fold_bias(per_row[:n_probes], probe_positions, probe_slices, k_cnt)
        if use_bias
        else np.zeros(k_cnt, np.float32)
    )
    q_lengths = np.diff(work.q_cuts)
    q_sim = (
        np.add.reduceat(per_row[n_probes:], work.q_cuts[:-1], axis=0)
        / q_lengths[:, None]
    ).astype(np.float32)
    sim_fold = q_sim - work.q_scale[:, None] * bias[None, :]
    answers: list[CalibrationAnswer] = []
    for qi, query in enumerate(work.queries):
        scores = runner_up_margin(sim_fold[qi])
        top = int(scores.argmax())
        answers.append(
            CalibrationAnswer(
                query.id,
                query.name,
                kept_names[top],
                float(scores[top]),
                query.name not in kept_set,
            )
        )
    return answers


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


def _calibrate_session_fast(
    others: Sequence[_PrecomputedSighting],
    queries: Sequence[NamedSighting],
    centre32: Vectors,
    seed: int,
    session: str,
    folds: int,
    stopped: Callable[[], bool],
) -> list[CalibrationAnswer] | None:
    other_names = {item.sighting.name for item in others}
    if len(other_names) < 2:
        return []
    candidates = sorted({query.name for query in queries} & other_names)
    stranger_folds = _withheld_folds(candidates, seed, session, folds)
    work = _build_session_work(
        others, queries, candidates, centre32, len(set(stranger_folds))
    )
    scored: dict[frozenset[str], list[CalibrationAnswer]] = {}
    session_answers: list[CalibrationAnswer] = []
    for strangers in stranger_folds:
        if (cached := scored.get(strangers)) is not None:
            session_answers.extend(cached)
            continue
        if stopped():
            return None
        fold = _score_fast_fold(work, strangers)
        scored[strangers] = fold
        session_answers.extend(fold)
    return session_answers


def _calibrate_session_custom(
    other_sightings: Sequence[NamedSighting],
    queries: Sequence[NamedSighting],
    centre: NDArray[np.floating],
    seed: int,
    session: str,
    folds: int,
    compare: Callable[[NamedSighting, Gallery], NDArray[np.float32]],
    stopped: Callable[[], bool],
) -> list[CalibrationAnswer] | None:
    others = _Named.of(other_sightings, centre)
    if len(others.names) < 2:
        return []
    candidates = sorted({query.name for query in queries} & set(others.names))
    session_answers: list[CalibrationAnswer] = []
    for strangers in _withheld_folds(candidates, seed, session, folds):
        if stopped():
            return None
        known = others.gallery(strangers)
        if known.names:
            session_answers.extend(_score_fold(queries, known, compare))
    return session_answers


def _calibration_plan(
    sightings: Sequence[NamedSighting],
    asking: Callable[[NamedSighting], bool] = lambda sighting: sighting.asks,
) -> tuple[list[tuple[str, list[NamedSighting]]], int]:
    sessions = sorted({sighting.session for sighting in sightings})
    if len(sessions) < 2:
        return [], FOLDS
    asking_sessions = [
        session
        for session in sessions
        if any(
            sighting.session == session and asking(sighting) for sighting in sightings
        )
    ]
    if not asking_sessions:
        return [], FOLDS
    evaluated = _sample_by_hash(asking_sessions, SESSIONS_MAX, lambda session: session)
    per_session = max(1, ASKED_MAX // len(evaluated))
    queries_by_session = [
        (
            session,
            [
                _as_query(sighting)
                for sighting in _sample_by_hash(
                    [
                        sighting
                        for sighting in sightings
                        if sighting.session == session and asking(sighting)
                    ],
                    per_session,
                    lambda sighting: sighting.id,
                )
            ],
        )
        for session in evaluated
    ]
    folds = _fold_count(sum(len(queries) for _, queries in queries_by_session))
    return queries_by_session, folds


def _finish_calibration(
    answers: Sequence[CalibrationAnswer], precision: float
) -> Calibration:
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


def _calibrate_plan_fast(
    prepared: Sequence[_PrecomputedSighting],
    plan: Sequence[tuple[str, list[NamedSighting]]],
    centre32: Vectors,
    seed: int,
    folds: int,
    stopped: Callable[[], bool],
) -> list[CalibrationAnswer] | None:
    answers: list[CalibrationAnswer] = []
    for session, queries in plan:
        others = [item for item in prepared if item.sighting.session != session]
        session_answers = _calibrate_session_fast(
            others, queries, centre32, seed, session, folds, stopped
        )
        if session_answers is None:
            return None
        answers.extend(session_answers)
    return answers


def _calibrate_shared_balanced(
    prepared: Sequence[_PrecomputedSighting],
    pooled_plan: Sequence[tuple[str, list[NamedSighting]]],
    subset_plan: Sequence[tuple[str, list[NamedSighting]]],
    centre32: Vectors,
    seed: int,
    stopped: Callable[[], bool],
) -> tuple[list[CalibrationAnswer], list[CalibrationAnswer]] | None:
    pooled_by_session = dict(pooled_plan)
    subset_by_session = dict(subset_plan)
    pooled_answers: list[CalibrationAnswer] = []
    subset_answers: list[CalibrationAnswer] = []
    for session in sorted(pooled_by_session.keys() | subset_by_session.keys()):
        others = [item for item in prepared if item.sighting.session != session]
        q_all = pooled_by_session.get(session, [])
        q_sub = subset_by_session.get(session, [])
        union = list({query.id: query for query in (*q_all, *q_sub)}.values())
        session_answers = _calibrate_session_fast(
            others, union, centre32, seed, session, BALANCED_BLOCKS, stopped
        )
        if session_answers is None:
            return None
        all_ids = {query.id for query in q_all}
        sub_ids = {query.id for query in q_sub}
        pooled_answers.extend(a for a in session_answers if a.query_id in all_ids)
        subset_answers.extend(a for a in session_answers if a.query_id in sub_ids)
    return pooled_answers, subset_answers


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
    queries_by_session, folds = _calibration_plan(sightings)
    if not queries_by_session:
        return Calibration(None)
    centre = _centre(sightings)
    if compare is by_embedding:
        centre32 = np.asarray(centre, np.float32)
        prepared = _precompute_sightings(sightings, centre32)
        answers = _calibrate_plan_fast(
            prepared, queries_by_session, centre32, seed, folds, stopped
        )
        return (
            Calibration(None)
            if answers is None
            else _finish_calibration(answers, precision)
        )
    answers_custom: list[CalibrationAnswer] = []
    for session, queries in queries_by_session:
        other_sightings = [s for s in sightings if s.session != session]
        session_answers = _calibrate_session_custom(
            other_sightings, queries, centre, seed, session, folds, compare, stopped
        )
        if session_answers is None:
            return Calibration(None)
        answers_custom.extend(session_answers)
    return _finish_calibration(answers_custom, precision)


def calibrate_with_subset(
    sightings: Sequence[NamedSighting],
    subset_ids: Collection[str],
    precision: float,
    seed: int = 1,
    stopped: Callable[[], bool] = lambda: False,
) -> tuple[Calibration, Calibration]:
    """Run pooled calibration on `sightings` alongside calibration restricted
    to asking sightings in `subset_ids`, sharing pre-centred embeddings and
    running a single balanced 5-fold pass per overlapping session once both
    populations qualify for balanced folds.

    When either population still uses 25-fold sampling, runs the pooled pass
    first so callers keep the early exit when pooled calibration sets no
    threshold.
    """
    pooled_plan, pooled_folds = _calibration_plan(sightings)
    if not pooled_plan:
        return Calibration(None), Calibration(None)
    subset_plan, subset_folds = _calibration_plan(
        sightings, lambda sighting: sighting.asks and sighting.id in subset_ids
    )
    centre32 = np.asarray(_centre(sightings), np.float32)
    prepared = _precompute_sightings(sightings, centre32)
    if (
        subset_plan
        and pooled_folds == BALANCED_BLOCKS
        and subset_folds == BALANCED_BLOCKS
    ):
        shared = _calibrate_shared_balanced(
            prepared, pooled_plan, subset_plan, centre32, seed, stopped
        )
        if shared is None:
            return Calibration(None), Calibration(None)
        return (
            _finish_calibration(shared[0], precision),
            _finish_calibration(shared[1], precision),
        )
    pooled_answers = _calibrate_plan_fast(
        prepared, pooled_plan, centre32, seed, pooled_folds, stopped
    )
    if pooled_answers is None:
        return Calibration(None), Calibration(None)
    pooled_cal = _finish_calibration(pooled_answers, precision)
    if pooled_cal.threshold is None or not subset_plan:
        return pooled_cal, Calibration(None)
    subset_answers = _calibrate_plan_fast(
        prepared, subset_plan, centre32, seed, subset_folds, stopped
    )
    if subset_answers is None:
        return pooled_cal, Calibration(None)
    return pooled_cal, _finish_calibration(subset_answers, precision)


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
