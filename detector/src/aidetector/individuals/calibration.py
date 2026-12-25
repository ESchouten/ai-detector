"""Set the naming threshold from an installation's own named sightings."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate, groupby, pairwise

import numpy as np
from numpy.typing import NDArray

from aidetector.individuals.scoring import (
    QUERY_PICTURES,
    Adaptation,
    Gallery,
    NamedSighting,
    Vectors,
    _bias,
    centre_of,
    compare,
    helmert_contrasts,
    runner_up_margin,
    spread,
)

_DEFAULT_GALLERY = Gallery

# The names withheld as strangers, two blocks of five at a time. With a quarter
# of them instead of 40 % the adapted gallery named unknown individuals two to
# three times as often.
BLOCKS = 5
# The answers to aim for: a small herd is asked again with other strangers, up
# to so many rounds.
ANSWERS = 1000
ROUNDS_MAX = 5
# The most occasions and sightings asked, so that months of sightings take no
# longer than weeks.
OCCASIONS_MAX = 12
ASKED_MAX = 240
# The surest mistakes shown when there is no threshold.
MISTAKES = 3
# How many infrared sightings it takes to ask with those alone where there are
# any: a picture taken in colour is easier, also when turned grey, and only
# infrared ones are compared there.
INFRARED_MIN = 20
# The least hours to go by while there are few days.
HOURS_MIN = 3
# The characters of an ISO 8601 time that say its day, and its hour.
DAY, HOUR = 10, 13


@dataclass(frozen=True)
class Answer:
    """What one sighting was called, as if it were new."""

    sighting: str
    given: str
    predicted: str
    score: float

    @property
    def right(self) -> bool:
        return self.predicted == self.given

    def __str__(self) -> str:
        return f"{self.sighting[:8]} of {self.given} looks like {self.predicted}"


@dataclass(frozen=True)
class Calibration:
    """The answers, surest first, and the lowest score from which at least
    `precision` of them are right."""

    precision: float
    answers: tuple[Answer, ...] = ()

    @cached_property
    def _reached(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The scores a threshold can be, and the share that is right from each."""
        score = np.asarray([answer.score for answer in self.answers])
        right = np.cumsum([answer.right for answer in self.answers])
        # Equal scores are named together, so only the last of them can be one.
        last = np.append(score[1:] < score[:-1], True)
        return score[last], right[last] / np.arange(1, len(score) + 1)[last]

    @property
    def threshold(self) -> float | None:
        if not self.answers:
            return None
        score, share = self._reached
        good = score[share >= self.precision]
        return float(good[-1]) if len(good) else None

    def __str__(self) -> str:
        if self.threshold is not None:
            return f"{self.threshold:.3f}"
        if not self.answers:
            return "not set yet, for want of individuals named on two occasions"
        wrong = [answer for answer in self.answers if not answer.right][:MISTAKES]
        return (
            f"not set: at most {self._reached[1].max():.1%} of the names are "
            "right, for " + ", ".join(map(str, wrong))
        )


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode(), digest_size=8).digest()


def _sample[T](items: Sequence[T], most: int, key: Callable[[T], str]) -> list[T]:
    """At most `most` items, always the same ones: another item takes the
    place of one at most."""
    return sorted(items, key=lambda item: _digest(key(item)))[:most]


def _occasions(asking: Sequence[NamedSighting]) -> int:
    """How much of `seen` says on which occasion a sighting was: its day once
    half of the sightings asking, counted once a day, are of individuals seen
    on another day too. Until then the hour, when there are a few."""
    days = defaultdict(set)
    for sighting in asking:
        days[sighting.name].add(sighting.day)
    again = sum(len(own) for own in days.values() if len(own) > 1)
    hours = {sighting.seen[:HOUR] for sighting in asking}
    if 2 * again >= sum(map(len, days.values())) or len(hours) < HOURS_MIN:
        return DAY
    return HOUR


def _asked(asking: Sequence[NamedSighting]) -> dict[str, list[NamedSighting]]:
    """Per occasion, the sightings to ask with."""
    occasion = _occasions(asking)
    by_occasion = defaultdict(list)
    for sighting in asking:
        by_occasion[sighting.seen[:occasion]].append(sighting)
    sampled = _sample(sorted(by_occasion), OCCASIONS_MAX, str)
    return {
        when: _sample(
            by_occasion[when], ASKED_MAX // len(sampled), lambda sighting: sighting.id
        )
        for when in sampled
    }


def _strangers(names: Sequence[str], rounds: int, seed: str) -> Iterator[set[str]]:
    """The names to withhold, a few at a time and each equally often. Three
    stay where they can: scores against fewer names are higher, and would set a
    threshold the whole herd never reaches."""
    if len(names) < 2:
        yield set()
    elif len(names) < BLOCKS:
        yield from ({name} for name in names)
    else:
        random = np.random.default_rng(int.from_bytes(_digest(seed), "little"))
        for _ in range(rounds):
            order = [str(name) for name in random.permutation(names)]
            # In this order two of the larger blocks are never withheld together
            # unless there are more of them than smaller ones.
            blocks = [order[first::BLOCKS] for first in (0, 3, 1, 4, 2)]
            for index in range(BLOCKS):
                yield {*blocks[index - 1], *blocks[index]}


@dataclass(frozen=True)
class _OccasionCache:
    """Precomputed per-name centered vectors and Helmert contrasts for one
    occasion, so each stranger fold subtracts withheld scatter via one low-rank
    product without storing per-cow DxD scatter matrices."""

    names: tuple[str, ...]
    by_name: dict[str, Vectors]
    centered: dict[str, Vectors]
    contrasts: dict[str, NDArray[np.float64]]
    counts: dict[str, int]
    total_scatter: NDArray[np.float64] | None
    centre: NDArray[np.float64]
    dims: int

    @classmethod
    def of(
        cls,
        others: Sequence[NamedSighting],
        centre: NDArray[np.float64],
    ) -> _OccasionCache:
        ordered = sorted(others, key=lambda sighting: sighting.name)
        centre_f32 = centre.astype(np.float32)
        names: list[str] = []
        by_name: dict[str, Vectors] = {}
        centered: dict[str, Vectors] = {}
        contrasts: dict[str, NDArray[np.float64]] = {}
        counts: dict[str, int] = {}
        dims = ordered[0].vectors.shape[1]
        for name, own_iter in groupby(ordered, key=lambda s: s.name):
            own = list(own_iter)
            names.append(name)
            vecs = np.concatenate([s.vectors for s in own])
            by_name[name] = vecs
            centered[name] = vecs - centre_f32
            if len(own) > 1:
                means = np.stack([s.mean for s in own])
                contrasts[name] = helmert_contrasts(means)
                counts[name] = len(own)
        total_scatter: NDArray[np.float64] | None = None
        if contrasts:
            all_rows = np.concatenate(list(contrasts.values()))
            if len(all_rows) > 96:
                total_scatter = all_rows.T @ all_rows
        return cls(
            tuple(names),
            by_name,
            centered,
            contrasts,
            counts,
            total_scatter,
            centre,
            dims,
        )

    def _scatter_without(self, strangers: set[str]) -> NDArray[np.float64] | None:
        if self.total_scatter is None:
            return None
        withheld = [self.contrasts[n] for n in strangers if n in self.contrasts]
        if not withheld:
            return self.total_scatter
        dropped = np.concatenate(withheld)
        return self.total_scatter - dropped.T @ dropped

    def _adaptation(self, kept: list[str], strangers: set[str]) -> Adaptation | None:
        count = sum(self.counts[n] for n in kept if n in self.counts)
        if count == 0:
            return None
        df = sum(len(self.contrasts[n]) for n in kept if n in self.contrasts)
        if df >= self.dims:
            scatter = self._scatter_without(strangers)
            if scatter is not None:
                return Adaptation.from_scatter(
                    scatter, count, self.centre, symmetric=False
                )
        rows = np.concatenate([self.contrasts[n] for n in kept if n in self.contrasts])
        scatter = self._scatter_without(strangers) if df > 96 else None
        return Adaptation.from_contrasts(
            rows, count, self.centre, symmetric=False, scatter=scatter
        )

    def similarities(
        self,
        strangers: set[str],
        queries_concat: Vectors,
        queries_centered: Vectors,
        query_slices: Sequence[slice],
    ) -> tuple[tuple[str, ...], Vectors]:
        kept = [name for name in self.names if name not in strangers]
        offsets = [0, *accumulate(len(self.by_name[n]) for n in kept)]
        adaptation = self._adaptation(kept, strangers)
        if adaptation is not None:
            vectors = adaptation.apply_centered(
                np.concatenate([self.centered[n] for n in kept])
            )
            adapted_q = adaptation.apply_centered(queries_centered)
        else:
            vectors = np.concatenate([self.by_name[n] for n in kept])
            adapted_q = queries_concat
        queries = [adapted_q[sl] for sl in query_slices]
        bias = _bias(vectors, offsets)
        return tuple(kept), compare(queries, vectors, offsets) - bias


def _score_occasion(
    asking: Sequence[NamedSighting],
    others: Sequence[NamedSighting],
    strangers_iter: Iterator[set[str]],
    centre: NDArray[np.float64],
    stopped: Callable[[], bool],
) -> list[Answer] | None:
    queries = [spread(sighting.vectors, QUERY_PICTURES) for sighting in asking]
    use_fast = Gallery is _DEFAULT_GALLERY
    cache = _OccasionCache.of(others, centre) if use_fast else None
    queries_concat = (
        np.concatenate(queries) if use_fast else np.empty((0, 0), np.float32)
    )
    queries_centered = (
        queries_concat - centre.astype(np.float32) if use_fast else queries_concat
    )
    starts = list(accumulate((len(q) for q in queries), initial=0))
    query_slices = [slice(s, e) for s, e in pairwise(starts)]

    answers: list[Answer] = []
    for strangers in strangers_iter:
        if stopped():
            return None
        if cache is not None:
            names, rows = cache.similarities(
                strangers, queries_concat, queries_centered, query_slices
            )
        else:
            gallery = Gallery.of([s for s in others if s.name not in strangers], centre)
            names, rows = gallery.names, gallery.similarities(queries)
        for sighting, row in zip(asking, rows, strict=True):
            scores = runner_up_margin(row)
            best = int(scores.argmax())
            answers.append(
                Answer(sighting.id, sighting.name, names[best], float(scores[best]))
            )
    return answers


def calibrate(
    sightings: Sequence[NamedSighting],
    precision: float,
    stopped: Callable[[], bool] = lambda: False,
) -> Calibration:
    """Find the threshold from which `precision` of the names are right.

    The sightings of each occasion are asked against those of the others, each
    time with a share of the individuals withheld as strangers, and one
    threshold is set on all answers. A sighting asks as a new track does, with
    a few of its pictures; all of them are compared against. Each gallery
    adapts the embedding from its own names, around the mean of all named
    sightings. There is no threshold until two individuals are named on two
    occasions, when none reaches the precision, and once `stopped`, asked
    before every gallery, says to give up.
    """
    asking = [sighting for sighting in sightings if sighting.asks]
    infrared = [sighting for sighting in asking if sighting.infrared]
    asked = _asked(infrared if len(infrared) >= INFRARED_MIN else asking)
    if not asked:
        return Calibration(precision)
    centre = centre_of(sightings)
    folds = BLOCKS * sum(map(len, asked.values()))
    rounds = min(ROUNDS_MAX, -(-ANSWERS // folds))
    answers: list[Answer] = []
    for when, asking in asked.items():
        others = [s for s in sightings if not s.seen.startswith(when)]
        names = {sighting.name for sighting in others}
        if len(names) < 2:
            continue
        known = sorted(names & {sighting.name for sighting in asking})
        scored = _score_occasion(
            asking, others, _strangers(known, rounds, when), centre, stopped
        )
        if scored is None:
            return Calibration(precision)
        answers.extend(scored)
    answers.sort(key=lambda answer: -answer.score)
    return Calibration(precision, tuple(answers))
