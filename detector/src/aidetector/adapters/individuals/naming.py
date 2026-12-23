"""Say who the individuals are that one camera sees, all of them together.

Those in one picture, and those seen beside each other for a while before, are
different individuals: a name that one of them has is out of the running for
the others. That only ever takes a name away. The other scores stay as they
were against everyone, so standing beside a known individual never makes a
stranger likelier.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import numpy as np

from aidetector.adapters.individuals.galleries import NOTHING, Known
from aidetector.adapters.individuals.scoring import Vectors, runner_up_margin
from aidetector.adapters.individuals.tracks import Someone, Track
from aidetector.domain.models import Candidate, Individual

# How far below the threshold a name recognised before stays while it is still
# the likeliest one, so it does not flicker.
HOLD = 0.04
# The most names an unknown individual may be.
CANDIDATES = 3


@dataclass(eq=False)
class Asked:
    """An individual, with how sure each name of a gallery is: minus infinity
    for one out of the running."""

    names: Sequence[str]
    scores: Vectors
    threshold: float | None
    # What it is called, or was last recognised as.
    called: str | None
    before: str | None
    beside: set[Asked] = field(default_factory=set)
    name: str | None = None

    @classmethod
    def of(cls, someone: Someone, known: Known) -> Asked:
        """By the pictures of all its tracks, in the light most were taken in."""
        compared, scores = NOTHING.colour, np.empty(0, np.float32)
        most = 0
        for light in (known.colour, known.infrared or NOTHING.colour):
            evidence = [
                track.evidence
                for track in someone.tracks
                if track.evidence is not None
                and track.evidence.gallery is light.gallery
            ]
            if (count := sum(own.pictures for own in evidence)) > most:
                most = count
                alike = np.sum([own.alike for own in evidence], axis=0) / count
                # The runner-up's share of a negative one is a bonus: only an
                # individual it resembles is ever a match or a suggestion.
                scores = np.where(alike > 0, runner_up_margin(alike), -np.inf)
                compared = light
        return cls(
            compared.gallery.names,
            scores,
            compared.threshold,
            someone.name,
            someone.recognised,
        )

    @property
    def likeliest(self) -> int | None:
        if not len(self.scores) or self.scores.max() <= 0:
            return None
        return int(self.scores.argmax())

    def score(self, name: str) -> float:
        return float(self.scores[self.names.index(name)]) if name in self.names else -1

    def rule_out(self, name: str) -> None:
        if name in self.names:
            self.scores[self.names.index(name)] = -np.inf

    def individual(self, kind: str, track: Track, sighting: str) -> Individual:
        """The one of its tracks that has this sighting, with its name."""
        order = np.argsort(-self.scores, kind="stable")[: CANDIDATES + 1]
        candidates = [
            Candidate(self.names[index], float(self.scores[index]))
            for index in order
            if self.scores[index] > 0 and self.names[index] != self.called
        ]
        if self.called is not None:
            candidates.insert(0, Candidate(self.called, 1.0))
        return Individual(
            track.number,
            kind,
            track.label,
            sighting,
            tuple(candidates[:CANDIDATES]),
            self.name is not None,
        )


def decide(asked: Collection[Asked]) -> None:
    """Give each its name, if it has one. What they are called stands; then
    the surest is first."""
    called = [one for one in asked if one.called is not None]
    others = [one for one in asked if one.called is None]
    others.sort(key=lambda one: -one.scores.max(initial=-np.inf))
    for one in (*called, *others):
        name = one.called or _recognised(one)
        if name is None:
            continue
        one.name = name
        for other in one.beside:
            if other.called is None and other.name is None:
                other.rule_out(name)


def _recognised(one: Asked) -> str | None:
    likeliest = one.likeliest
    if one.threshold is None or likeliest is None:
        return None
    name, score = one.names[likeliest], one.scores[likeliest]
    holds = name == one.before and not any(
        other.name is None and other.score(name) > score for other in one.beside
    )
    return name if score >= one.threshold - (HOLD if holds else 0) else None
