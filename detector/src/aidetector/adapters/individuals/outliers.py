"""Find named sightings whose pictures say they are of someone else.

Only a name an identity provider gave is ever doubted: a robot can hold another
individual than it says, and a tag can be read wrong. A person's word stands.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate, groupby, pairwise

import numpy as np

from aidetector.adapters.individuals.scoring import (
    Gallery,
    NamedSighting,
    Vectors,
    centre_of,
    compare,
    runner_up_margin,
    unit,
)

# From this many names in the herd, a name with one or two sightings can be
# doubted too.
NAMES_MIN = 6


@dataclass(frozen=True)
class _Outlier:
    sighting: NamedSighting
    suggested: str
    # How alike it is to the others of its own name, and to the suggested one.
    own: float
    other: float
    # Whether more than one name resembles it, as when several sightings of
    # one individual got other names.
    shared: bool = False


def _rows(groups: Sequence[int]) -> list[slice]:
    return [slice(*ends) for ends in pairwise(accumulate(groups, initial=0))]


def _spared(found: Sequence[_Outlier], count: Counter[str]) -> list[_Outlier]:
    """Without the least sure one of a name whose every sighting would go and
    where more than one name resembled it: one of them may well be right."""
    spared = set()
    for given, flagged in Counter(item.sighting.name for item in found).items():
        shared = [item for item in found if item.shared and item.sighting.name == given]
        if shared and flagged == count[given]:
            least = min(shared, key=lambda item: (item.other, item.sighting.id))
            spared.add(least.sighting.id)
    return [item for item in found if item.sighting.id not in spared]


def find_outliers(sightings: Sequence[NamedSighting]) -> dict[str, str]:
    """The provided sightings that clearly contradict their name, each with
    the name they look like, clearest first.

    The embedding is centred but not adapted: an adaptation learnt from the
    wrong names too damps the very direction that tells them apart.
    """
    count = Counter(sighting.name for sighting in sightings)
    names = sorted(count)
    if len(names) < 3 or not any(sighting.provided for sighting in sightings):
        return {}
    ordered = sorted(sightings, key=lambda sighting: (sighting.name, sighting.day))
    vectors = unit(np.concatenate([s.vectors for s in ordered]) - centre_of(ordered))
    rows = _rows([len(sighting.vectors) for sighting in ordered])

    def alike(checked: Sequence[int], key: Callable[[int], object]) -> Vectors:
        """How alike each is to every group of the others."""
        groups = [list(own) for _, own in groupby(range(len(ordered)), key=key)]
        return compare(
            [vectors[rows[index]] for index in checked],
            vectors,
            [0, *(rows[group[-1]].stop for group in groups)],
            [rows[index] for index in checked],
        )

    checked = [i for i, sighting in enumerate(ordered) if sighting.provided]
    # Of a name seen on two days at most, also per day: a second name for
    # someone known says nothing until another day agrees with one of the two.
    visits = list(dict.fromkeys((s.name, s.day) for s in ordered))
    days = Counter(name for name, _ in visits)
    few = [i for i in checked if len(names) >= NAMES_MIN and days[ordered[i].name] <= 2]
    daily = dict(
        zip(
            few,
            alike(few, lambda i: (ordered[i].name, ordered[i].day)),
            strict=True,
        )
    )
    found = []
    for index, by_name in zip(
        checked, alike(checked, lambda i: ordered[i].name), strict=True
    ):
        sighting = ordered[index]
        given = names.index(sighting.name)
        own = float(by_name[given])
        by_name[given] = -np.inf
        best = int(by_name.argmax())
        other = float(by_name[best])
        lead = other - float(np.partition(by_name, -2)[-2])
        suggested = names[best]
        others = count[sighting.name] - 1
        if (
            others >= 2
            and count[suggested] >= 2
            and other >= 0.45
            and lead >= 0.20
            and own - other < -0.25
        ):
            found.append(_Outlier(sighting, suggested, own, other))
        elif (
            (others >= 2 or (others == 1 and len(names) >= NAMES_MIN))
            and count[suggested] >= 3
            and other >= 0.60
            and own <= 0.15
            and own - other < -0.55
        ):
            found.append(_Outlier(sighting, suggested, own, other, shared=True))
        elif (
            index in daily and count[suggested] >= 3 and other >= 0.70 and lead >= 0.30
        ):
            by_day = dict(zip(visits, daily[index].tolist(), strict=True))
            agreeing = sum(
                name == suggested and then >= 0.70 for (name, _), then in by_day.items()
            )
            own = max(
                (
                    then
                    for (name, day), then in by_day.items()
                    if name == sighting.name and day != sighting.day
                ),
                default=0.0,
            )
            if agreeing >= 2 and own - other < -0.25:
                found.append(_Outlier(sighting, suggested, own, other))
    held = sorted(_spared(found, count), key=lambda item: item.own - item.other)
    return {item.sighting.id: item.suggested for item in held}


def find_suspects(
    sightings: Sequence[NamedSighting], gallery: Gallery, threshold: float | None
) -> dict[str, str]:
    """The provided sightings that `gallery`, which was made of all of
    `sightings`, would recognise as someone else, each with that name, surest
    first. They stay in use: only a person can say who is right."""
    if threshold is None or len(gallery.names) < 3:
        return {}
    ordered = sorted(sightings, key=lambda sighting: sighting.name)
    rows = _rows([len(sighting.vectors) for sighting in ordered])
    checked = [
        (sighting, own)
        for sighting, own in zip(ordered, rows, strict=True)
        if sighting.provided
    ]
    if not checked:
        return {}
    alike = compare(
        [gallery.vectors[own] for _, own in checked],
        gallery.vectors,
        gallery.offsets,
        [own for _, own in checked],
    )
    found = []
    for (sighting, _), similarities in zip(checked, alike - gallery.bias, strict=True):
        scores = runner_up_margin(similarities)
        best = int(scores.argmax())
        if scores[best] >= threshold and gallery.names[best] != sighting.name:
            found.append((float(scores[best]), sighting.id, gallery.names[best]))
    found.sort(key=lambda item: -item[0])
    return {sighting: suggested for _, sighting, suggested in found}
