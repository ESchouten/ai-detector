"""Compare sightings with named individuals.

A sighting is the L2-normalised embeddings of one track's pictures. Before
comparing, every picture is adapted to the installation from its own named
sightings (see `Adaptation`). An individual's similarity is the mean of her two
most similar named pictures, averaged over the sighting's pictures, less what
she resembles everyone (see `_bias`); her score then subtracts a share of the
runner-up's similarity, so a sighting that resembles two individuals is named
less readily.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate, groupby, pairwise

import numpy as np
from numpy.typing import NDArray

Vectors = NDArray[np.float32]
MARGIN = 0.65
# The pictures a sighting asks with, evenly spread over those it has.
QUERY_PICTURES = 4
# How far the adaptation damps the directions an individual varies in; lower
# damps harder. The enrolment study found 0.3 halved wrong names on a walkway.
DAMPING = 0.3
# What share of an individual's resemblance to everyone else is taken off her
# similarities, and how many others it takes before half of it counts.
HUB_WEIGHT = 0.5
HUB_SHRINK = 5
# Similarities calculated at once, about 8 MB (fits L2/L3 cache on Jetson and
# avoids 64 MB peak RAM spikes), and pictures adapted at once.
SIMILARITIES_MAX = 2_000_000
ADAPTED_MAX = 2048


@dataclass(frozen=True, eq=False)
class NamedSighting:
    """The embeddings are only those a model gave a direction (`usable`)."""

    id: str
    name: str
    # When she was seen, as ISO 8601 in local time.
    seen: str
    vectors: Vectors
    # False when a person only said Yes to the detector's guess. Those are the
    # sightings it finds easy, so they are compared against like any other,
    # but the threshold check never asks with them.
    asks: bool = True
    # Whether an identity provider named it. Only its word is ever doubted: a
    # robot can hold another individual than it says.
    provided: bool = False
    # Whether it was taken in infrared light.
    infrared: bool = False

    @cached_property
    def mean(self) -> NDArray[np.float64]:
        return self.vectors.mean(axis=0, dtype=np.float64)

    @property
    def day(self) -> str:
        return self.seen[:10]


def usable_rows(vectors: NDArray[np.floating]) -> NDArray[np.bool_]:
    """Rows that say something: a picture the model gave no direction is zeros."""
    squares = np.einsum("ij,ij->i", vectors, vectors)
    return np.isfinite(squares) & (squares > 0)


def usable(vectors: Vectors) -> Vectors:
    rows = usable_rows(vectors)
    return vectors if rows.all() else vectors[rows]


def spread(rows: Vectors, most: int) -> Vectors:
    """At most `most` rows, evenly spread over them."""
    if len(rows) <= most:
        return rows
    return rows[np.linspace(0, len(rows) - 1, most).round().astype(int)]


def unit(vectors: NDArray[np.floating]) -> Vectors:
    norms = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    return (vectors / np.maximum(norms, 1e-12)[:, None]).astype(np.float32, copy=False)


def nearest(pictures: Sequence[Vectors], one: Vectors) -> float:
    """How like the most alike of the pictures it is."""
    return max((float((known @ one[0]).max()) for known in pictures), default=-1.0)


def centre_of(sightings: Sequence[NamedSighting]) -> NDArray[np.float64]:
    """The mean sighting."""
    return np.mean([sighting.mean for sighting in sightings], axis=0)


def helmert_contrasts(means: NDArray[np.float64]) -> NDArray[np.float64]:
    """Orthonormal (k-1)xD Helmert contrasts whose Gram matrix H.T @ H equals
    the centred within-individual scatter (means - mean).T @ (means - mean)."""
    idx = np.arange(1, len(means), dtype=np.float64)
    running = np.cumsum(means[:-1], axis=0) / idx[:, None]
    scale = np.sqrt(idx / (idx + 1.0))[:, None]
    return scale * (means[1:] - running)


def _cholesky_whitening(
    scatter: NDArray[np.float64],
    count: int,
    rank: int,
    trace: float,
    centre: NDArray[np.float64],
) -> Adaptation:
    dims = scatter.shape[0]
    floor = DAMPING * trace / (count * rank)
    scaled = scatter / (count * floor)
    scaled.flat[:: dims + 1] += 1.0
    chol = np.linalg.cholesky(scaled)
    # R = L^{-T} satisfies R @ R.T == (A / floor + I)^{-1} == W^2.
    inv_t = np.linalg.inv(chol).T
    return Adaptation(centre.astype(np.float32), inv_t.astype(np.float32), None)


def _from_scatter(
    scatter: NDArray[np.float64],
    count: int,
    centre: NDArray[np.float64],
    *,
    symmetric: bool,
    rank: int | None = None,
) -> Adaptation | None:
    """Build an Adaptation from a precomputed within-class scatter matrix
    `rows.T @ rows` of `count` sightings. When `symmetric` is False
    (inner-product invariant callers such as Gallery and calibration), use fast
    Cholesky whitening whenever the exact nonzero rank is certified."""
    dims = scatter.shape[0]
    trace = float(np.trace(scatter))
    if trace <= 0 or count <= 0:
        return None
    if not symmetric:
        if rank is not None and rank > 0:
            try:
                return _cholesky_whitening(scatter, count, rank, trace, centre)
            except np.linalg.LinAlgError:
                pass
        elif count >= dims:
            try:
                # Certify every eigenvalue > 1e-9 * trace >= 1e-9 * v_max > 1e-10 * v_max.
                np.linalg.cholesky(
                    scatter - (1e-9 * trace) * np.eye(dims, dtype=np.float64)
                )
                return _cholesky_whitening(scatter, count, dims, trace, centre)
            except np.linalg.LinAlgError:
                pass
    values, axes = np.linalg.eigh(scatter)
    kept = values > max(values[-1], 0) * 1e-10
    if not kept.any():
        return None
    values, axes = values[kept], axes[:, kept]
    variance = values / count
    floor = DAMPING * variance.mean()
    along = axes * (np.sqrt(floor / (variance + floor)) - 1)
    if 2 * len(values) < dims:
        return Adaptation(
            centre.astype(np.float32),
            along.astype(np.float32),
            axes.T.astype(np.float32),
        )
    whole = np.eye(dims) + along @ axes.T
    return Adaptation(centre.astype(np.float32), whole.astype(np.float32), None)


def _from_contrasts(
    rows: NDArray[np.float64],
    count: int,
    centre: NDArray[np.float64],
    *,
    symmetric: bool,
    scatter: NDArray[np.float64] | None = None,
) -> Adaptation | None:
    df, dims = rows.shape
    if df == 0 or count <= 0:
        return None
    if df >= dims:
        mat = rows.T @ rows if scatter is None else scatter
        return _from_scatter(mat, count, centre, symmetric=symmetric)
    gram = rows @ rows.T
    trace = float(np.trace(gram))
    if trace <= 0:
        return None
    if not symmetric and df > 96:
        try:
            np.linalg.cholesky(gram - (1e-9 * trace) * np.eye(df, dtype=np.float64))
            mat = rows.T @ rows if scatter is None else scatter
            return _cholesky_whitening(mat, count, df, trace, centre)
        except np.linalg.LinAlgError:
            pass
    values, axes = np.linalg.eigh(gram)
    kept = values > max(values[-1], 0) * 1e-10
    if not kept.any():
        return None
    values, axes = values[kept], axes[:, kept]
    directions = (rows.T @ axes) / np.sqrt(values)
    variance = values / count
    floor = DAMPING * variance.mean()
    along = directions * (np.sqrt(floor / (variance + floor)) - 1)
    if 2 * len(values) < dims:
        return Adaptation(
            centre.astype(np.float32),
            along.astype(np.float32),
            directions.T.astype(np.float32),
        )
    whole = np.eye(dims) + along @ directions.T
    return Adaptation(centre.astype(np.float32), whole.astype(np.float32), None)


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

    centre: Vectors
    # What a picture is multiplied with, or, with few directions, what is added
    # to it: its share along each direction, and those directions.
    along: Vectors
    back: Vectors | None

    @classmethod
    def of(
        cls,
        sightings: Sequence[NamedSighting],
        centre: NDArray[np.float64],
        *,
        symmetric: bool = True,
    ) -> Adaptation | None:
        """Learnt from the sightings, which are in the order of their names,
        around `centre`. None until an individual is named on two occasions
        that differ, the least there is to learn from."""
        contrasts = []
        count = 0
        for _, own in groupby(sightings, key=lambda sighting: sighting.name):
            means = np.stack([sighting.mean for sighting in own])
            if len(means) > 1:
                contrasts.append(helmert_contrasts(means))
                count += len(means)
        if not contrasts:
            return None
        return _from_contrasts(
            np.concatenate(contrasts), count, centre, symmetric=symmetric
        )

    @classmethod
    def from_scatter(
        cls,
        scatter: NDArray[np.float64],
        count: int,
        centre: NDArray[np.float64],
        *,
        symmetric: bool = False,
        rank: int | None = None,
    ) -> Adaptation | None:
        return _from_scatter(scatter, count, centre, symmetric=symmetric, rank=rank)

    @classmethod
    def from_contrasts(
        cls,
        rows: NDArray[np.float64],
        count: int,
        centre: NDArray[np.float64],
        *,
        symmetric: bool = False,
        scatter: NDArray[np.float64] | None = None,
    ) -> Adaptation | None:
        return _from_contrasts(
            rows, count, centre, symmetric=symmetric, scatter=scatter
        )

    def apply_centered(self, moved: Vectors) -> Vectors:
        """Adapt vectors that already have `self.centre` subtracted."""
        adapted = np.empty_like(moved)
        for start in range(0, len(moved), ADAPTED_MAX):
            some = slice(start, start + ADAPTED_MAX)
            chunk = moved[some]
            damped = chunk @ self.along
            adapted[some] = unit(
                damped if self.back is None else chunk + damped @ self.back
            )
        return adapted

    def __call__(self, vectors: Vectors) -> Vectors:
        adapted = np.empty_like(vectors)
        for start in range(0, len(vectors), ADAPTED_MAX):
            some = slice(start, start + ADAPTED_MAX)
            moved = vectors[some] - self.centre
            damped = moved @ self.along
            adapted[some] = unit(
                damped if self.back is None else moved + damped @ self.back
            )
        return adapted


def _batches(lengths: Sequence[int], most: int) -> Iterator[slice]:
    """Consecutive items that together have at most `most` rows, or one item."""
    first = rows = 0
    for index, length in enumerate(lengths):
        if index > first and rows + length > most:
            yield slice(first, index)
            first, rows = index, 0
        rows += length
    if len(lengths) > first:
        yield slice(first, len(lengths))


def _two_nearest(similarity: Vectors, offsets: Sequence[int]) -> Vectors:
    """The mean of each row's two highest per name, whose columns lie between
    two `offsets`; the highest where a name has one left, and minus infinity
    where it has none. Overwrites `similarity`."""
    rows = np.arange(len(similarity))
    result = np.empty((len(similarity), len(offsets) - 1), np.float32)
    for name, (start, end) in enumerate(pairwise(offsets)):
        width = end - start
        if width == 1:
            result[:, name] = similarity[:, start]
            continue
        if width == 2:
            a, b = similarity[:, start], similarity[:, start + 1]
            both = (a > -np.inf) & (b > -np.inf)
            result[:, name] = np.where(
                both, (a + b) * np.float32(0.5), np.maximum(a, b)
            )
            continue
        own = similarity[:, start:end]
        nearest = own.argmax(axis=1)
        first = own[rows, nearest]
        own[rows, nearest] = -np.inf
        second = own.max(axis=1)
        result[:, name] = np.where(
            second > -np.inf, (first + second) * np.float32(0.5), first
        )
    return result


def compare(
    queries: Sequence[Vectors],
    vectors: Vectors,
    offsets: Sequence[int],
    hidden: Sequence[slice] | None = None,
) -> Vectors:
    """How alike each query is to each name: the mean of the two most similar
    pictures of that name, between two `offsets` in `vectors`, averaged over
    the query's pictures. `hidden` are the pictures a query may not be compared
    with, for one that is itself among `vectors`."""
    alike = np.empty((len(queries), len(offsets) - 1), np.float32)
    lengths = [len(query) for query in queries]
    for batch in _batches(lengths, SIMILARITIES_MAX // len(vectors)):
        starts = list(accumulate(lengths[batch], initial=0))
        similarity = np.concatenate(queries[batch]) @ vectors.T
        for (start, end), columns in zip(
            pairwise(starts), hidden[batch] if hidden else (), strict=False
        ):
            similarity[start:end, columns] = -np.inf
        sums = np.add.reduceat(_two_nearest(similarity, offsets), starts[:-1])
        alike[batch] = sums / np.diff(starts)[:, None]
    return alike


def _bias(vectors: Vectors, offsets: Sequence[int]) -> Vectors:
    """How much more than the others each individual resembles everyone, of
    which `HUB_WEIGHT` is taken off her similarities. Without it, one with many
    pictures or a plain look attracts strangers, and the threshold of the whole
    herd suffers. Zero on average, so it does not move the scores of a herd."""
    others = len(offsets) - 2
    if others < 2:
        return np.zeros(others + 1, np.float32)
    alike = compare(
        [
            spread(vectors[start:end], QUERY_PICTURES)
            for start, end in pairwise(offsets)
        ],
        vectors,
        offsets,
    )
    resemblance = (alike.sum(axis=0) - alike.diagonal()) / others
    weight = HUB_WEIGHT * others / (others + HUB_SHRINK)
    return weight * (resemblance - resemblance.mean())


@dataclass(frozen=True)
class Gallery:
    """The adapted pictures of named individuals: those of the name at an
    index lie between two `offsets` in `vectors`."""

    names: tuple[str, ...]
    vectors: Vectors
    offsets: tuple[int, ...]
    adaptation: Adaptation | None
    bias: Vectors

    @classmethod
    def of(
        cls,
        sightings: Sequence[NamedSighting],
        centre: NDArray[np.float64] | None = None,
    ) -> Gallery:
        """The threshold check gives its galleries, each of some of the named
        sightings, the `centre` of them all."""
        if not sightings:
            nothing = np.empty((0, 0), np.float32)
            return cls((), nothing, (0,), None, np.empty(0, np.float32))
        ordered = sorted(sightings, key=lambda sighting: sighting.name)
        names, offsets = [], [0]
        for name, own in groupby(ordered, key=lambda sighting: sighting.name):
            names.append(name)
            offsets.append(offsets[-1] + sum(len(s.vectors) for s in own))
        adaptation = Adaptation.of(
            ordered,
            centre_of(ordered) if centre is None else centre,
            symmetric=False,
        )
        vectors = np.concatenate([sighting.vectors for sighting in ordered])
        if adaptation is not None:
            vectors = adaptation(vectors)
        return cls(
            tuple(names), vectors, tuple(offsets), adaptation, _bias(vectors, offsets)
        )

    def similarities(self, queries: Sequence[Vectors]) -> Vectors:
        """How alike each sighting is to each of `names`, before the
        runner-up's share is taken off."""
        if not self.names or not queries:
            return np.empty((len(queries), len(self.names)), np.float32)
        if self.adaptation is not None:
            if len(queries) == 1:
                queries = [self.adaptation(queries[0])]
            else:
                lengths = [len(query) for query in queries]
                adapted = self.adaptation(np.concatenate(queries))
                starts = list(accumulate(lengths, initial=0))
                queries = [adapted[s:e] for s, e in pairwise(starts)]
        return compare(queries, self.vectors, self.offsets) - self.bias


def runner_up_margin(similarities: Vectors) -> Vectors:
    """Each score less a share of the best other one."""
    if len(similarities) < 2:
        return similarities
    second, best = np.partition(similarities, -2)[-2:]
    return similarities - MARGIN * np.where(similarities >= best, second, best)


@dataclass(frozen=True)
class Compared:
    """The named individuals in one light, and from which score on a track is
    recognised as one of them."""

    gallery: Gallery = field(default_factory=lambda: Gallery.of(()))
    threshold: float | None = None
    # The provided sightings that contradict their name, each with whom it
    # looks like: the first are left out of the gallery, the others only look
    # like someone else.
    outliers: Mapping[str, str] = field(default_factory=dict)
    suspects: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Known:
    """What there is to compare with. Infrared is None until it is wanted."""

    colour: Compared = field(default_factory=Compared)
    infrared: Compared | None = None

    @property
    def outliers(self) -> dict[str, str]:
        infrared = {} if self.infrared is None else self.infrared.outliers
        return {**self.colour.outliers, **infrared}

    @property
    def suspects(self) -> dict[str, str]:
        infrared = {} if self.infrared is None else self.infrared.suspects
        return {**self.colour.suspects, **infrared}


NOTHING = Known()
