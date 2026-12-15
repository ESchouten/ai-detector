"""Live-only place-persistence identity carry-over across short mid-frame breaks.

Reuses a new track's already-embedded sighting vectors (zero extra inference),
applies only to live previews and `seen.json` (never delivered events,
`provided.json`, or visits), and stops after `CARRY_HOPS_MAX` hops.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import datetime
from math import hypot
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from aidetector.adapters.individuals.crops import Sighting
from aidetector.adapters.individuals.records import Given
from aidetector.adapters.individuals.register import Known
from aidetector.adapters.individuals.scoring import usable_rows
from aidetector.domain.models import Candidate, Individual

CARRY_LOST_MAX = 30.0
CARRY_DISTANCE_MAX = 0.10
CARRY_SAME_MIN = 0.60
CARRY_MARGIN_MIN = 0.10
CARRY_TAIL_MAX = 8
CARRY_HOPS_MAX = 4


@dataclass(frozen=True)
class Carried:
    """Live-only identity carried from a recently vanished named track."""

    name: str
    from_given: bool
    hops: int
    chain: tuple[int, ...]
    origin_sighting: str | None = None


class _LaterLike(Protocol):
    @property
    def vectors(self) -> Sequence[NDArray[np.float32]]: ...


class _PicturesLike(Protocol):
    @property
    def any(self) -> bool: ...


class TrackLike(Protocol):
    carried: Carried | None

    @property
    def first(self) -> datetime: ...

    @property
    def last(self) -> datetime: ...

    @property
    def seen_count(self) -> int: ...

    @property
    def born(self) -> tuple[float, float] | None: ...

    @property
    def last_center(self) -> tuple[float, float] | None: ...

    @property
    def beside(self) -> Collection[int]: ...

    @property
    def person(self) -> Given | None: ...

    @property
    def provided(self) -> Given | None: ...

    @property
    def sighting(self) -> Future[Sighting | None] | None: ...

    @property
    def pictures(self) -> _PicturesLike: ...

    @property
    def later(self) -> _LaterLike: ...

    @property
    def given(self) -> Given | None: ...

    @property
    def saved(self) -> Sighting | None: ...


class NamingLike(Protocol):
    @property
    def live(self) -> Mapping[int, Individual]: ...

    @property
    def model_names(self) -> Mapping[int, str]: ...


@dataclass(frozen=True)
class CarryCandidate[TTrack: TrackLike]:
    """Recently vanished saved track eligible for place-persistence comparison."""

    distance: float
    track_id: int
    track: TTrack
    identity: Carried | None
    saved: Sighting
    last: datetime
    seen_count: int
    last_center: tuple[float, float]
    gap: float


@dataclass(frozen=True)
class PickedCarry[TTrack: TrackLike]:
    """Winning vanished candidate with its similarity and ready-to-apply identity."""

    alike: float
    candidate: CarryCandidate[TTrack]
    identity: Carried


def carried_valid(
    carried: Carried,
    tracks: Mapping[int, TrackLike],
    known: Known,
    known_names: Collection[str],
    model_names: Mapping[int, str],
) -> bool:
    if (
        carried.origin_sighting is not None
        and known.names.get(carried.origin_sighting) != carried.name
    ):
        return False
    if any(model_names.get(step) not in (None, carried.name) for step in carried.chain):
        return False
    origin = tracks.get(carried.chain[0])
    if carried.from_given:
        if origin is not None:
            return origin.given is not None and origin.given.name == carried.name
        return carried.name in known_names
    if carried.name not in known_names:
        return False
    if origin is None:
        return True
    return (
        origin.given is not None and origin.given.name == carried.name
    ) or model_names.get(carried.chain[0]) == carried.name


def apply_carried(
    individuals: dict[int, Individual],
    saved: Mapping[int, tuple[TrackLike, Sighting]],
    tracks: Mapping[int, TrackLike],
    known: Known,
    model_names: Mapping[int, str],
    beside: Mapping[int, frozenset[int]],
    candidates_max: int,
) -> tuple[dict[int, Individual], list[tuple[int, Carried]]]:
    """Apply live-only carried identities to tracks that have neither a given
    name nor a confident model match, respecting `beside` exclusivity and
    current origin validity. Also returns invalid carries to clear eagerly."""
    known_names = set(known.names.values())
    pending: list[tuple[bool, int, int, Carried]] = []
    invalid: list[tuple[int, Carried]] = []
    for track_id, (track, _) in saved.items():
        carried = track.carried
        if carried is None or track_id not in individuals:
            continue
        if not carried_valid(carried, tracks, known, known_names, model_names):
            invalid.append((track_id, carried))
            continue
        if individuals[track_id].name is None:
            pending.append((not carried.from_given, carried.hops, track_id, carried))
    if not pending:
        return individuals, invalid
    updated = dict(individuals)
    for _, _, track_id, carried in sorted(pending):
        if any(
            (
                (other := updated.get(other_id)) is not None
                and other.name == carried.name
            )
            or (
                (other_track := tracks.get(other_id)) is not None
                and other_track.given is not None
                and other_track.given.name == carried.name
            )
            for other_id in beside.get(track_id, ())
        ):
            continue
        individual = updated[track_id]
        others = (c for c in individual.candidates if c.name != carried.name)
        candidates = (Candidate(carried.name, 1.0), *others)[:candidates_max]
        updated[track_id] = replace(individual, candidates=candidates, recognised=True)
    return updated, invalid


def carry_similarity(
    sighting: Sighting, old: TrackLike, old_saved: Sighting
) -> float | None:
    tail = old.later.vectors[-CARRY_TAIL_MAX:]
    old_vectors = (
        np.concatenate([old_saved.vectors, np.stack(tail)])
        if tail
        else old_saved.vectors
    )
    q_ok, r_ok = usable_rows(sighting.vectors), usable_rows(old_vectors)
    if not q_ok.any() or not r_ok.any():
        return None
    return float((sighting.vectors[q_ok] @ old_vectors[r_ok].T).max())


def pick_carry[TTrack: TrackLike](
    sighting: Sighting, candidates: Sequence[CarryCandidate[TTrack]]
) -> PickedCarry[TTrack] | None:
    """Select the strongest vanished candidate when it is named, clears
    `CARRY_SAME_MIN`, and beats every competing candidate (named or unnamed)
    by at least `CARRY_MARGIN_MIN`."""
    scored = [
        (alike, -cand.distance, cand)
        for cand in candidates
        if (alike := carry_similarity(sighting, cand.track, cand.saved)) is not None
    ]
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_alike, _, best = scored[0]
    ident = best.identity
    if ident is None or best_alike < CARRY_SAME_MIN:
        return None
    runner_up = next(
        (
            alike
            for alike, _, cand in scored[1:]
            if cand.identity is None or cand.identity.name != ident.name
        ),
        None,
    )
    if runner_up is not None and best_alike - runner_up < CARRY_MARGIN_MIN:
        return None
    return PickedCarry(best_alike, best, ident)


def track_identity(
    track_id: int,
    track: TrackLike,
    tracks: Mapping[int, TrackLike],
    naming: NamingLike | None,
) -> Carried | None:
    """Next-hop `Carried` identity for a track eligible to hand on: given name
    first, then pure model recognition, then an unsuppressed carried name."""
    if (given := track.given) is not None:
        person_sighting = (
            None
            if track.person is None or track.provided is not None or track.saved is None
            else track.saved.id
        )
        return Carried(given.name, True, 1, (track_id,), person_sighting)
    model_names = {} if naming is None else naming.model_names
    if (model_name := model_names.get(track_id)) is not None:
        return Carried(model_name, False, 1, (track_id,), None)
    if (carried := track.carried) is None or carried.hops >= CARRY_HOPS_MAX:
        return None
    if (
        naming is not None
        and track_id in naming.live
        and naming.live[track_id].name != carried.name
    ):
        return None
    if any(
        (
            (other := tracks.get(other_id)) is not None
            and other.given is not None
            and other.given.name == carried.name
        )
        or model_names.get(other_id) == carried.name
        for other_id in track.beside
    ):
        return None
    return Carried(
        carried.name,
        carried.from_given,
        carried.hops + 1,
        (*carried.chain, track_id),
        carried.origin_sighting,
    )


def active_names(
    tracks: Mapping[int, TrackLike],
    naming: NamingLike | None,
    since: datetime,
    exclude: int,
) -> set[str]:
    model_names = {} if naming is None else naming.model_names
    live = {} if naming is None else naming.live
    active: set[str] = set()
    for other_id, other in tracks.items():
        if other_id == exclude or other.last < since:
            continue
        if other.given is not None:
            active.add(other.given.name)
        elif (model_name := model_names.get(other_id)) is not None:
            active.add(model_name)
        elif other.carried is not None and (
            other_id not in live or live[other_id].name == other.carried.name
        ):
            active.add(other.carried.name)
    return active


def claimed_parents(tracks: Mapping[int, TrackLike]) -> set[int]:
    return {
        other.carried.chain[-1]
        for other in tracks.values()
        if other.carried is not None
    }


def carry_candidates[TTrack: TrackLike](
    tracks: Mapping[int, TTrack],
    handed: Mapping[int, int],
    naming: NamingLike | None,
    new_id: int,
    track: TTrack,
    sighting: Sighting,
) -> list[CarryCandidate[TTrack]]:
    """All recently vanished saved tracks (named and unnamed) within `track`'s
    birth window and radius in the same modality."""
    if track.born is None or track.given is not None or track.carried is not None:
        return []
    bx, by = track.born
    claimed = claimed_parents(tracks)
    candidates: list[CarryCandidate[TTrack]] = []
    for old_id, old in tracks.items():
        if (
            old_id == new_id
            or old_id in track.beside
            or old_id in handed
            or old_id in claimed
            or old.last_center is None
            or old.last >= track.first
        ):
            continue
        gap = (track.first - old.last).total_seconds()
        if gap > CARRY_LOST_MAX:
            continue
        dist = hypot(bx - old.last_center[0], by - old.last_center[1])
        if dist > CARRY_DISTANCE_MAX:
            continue
        old_saved = old.saved
        if (
            old_saved is None
            or old_saved.monochrome != sighting.monochrome
            or not len(old_saved.vectors)
        ):
            continue
        ident = track_identity(old_id, old, tracks, naming)
        candidates.append(
            CarryCandidate(
                distance=dist,
                track_id=old_id,
                track=old,
                identity=ident,
                saved=old_saved,
                last=old.last,
                seen_count=old.seen_count,
                last_center=old.last_center,
                gap=gap,
            )
        )
    return candidates


def carry_rivals(
    tracks: Mapping[int, TrackLike],
    new_id: int,
    track: TrackLike,
    old_id: int,
    old_last: datetime,
    old_center: tuple[float, float],
    monochrome: bool,
    gone: float,
) -> tuple[bool, list[Sighting]]:
    """Co-occurring mid-frame tracks born near where `old_id` vanished."""
    pending = False
    saved_rivals: list[Sighting] = []
    for other_id in track.beside:
        if other_id == new_id or (other := tracks.get(other_id)) is None:
            continue
        if (
            other.born is None
            or other.given is not None
            or other.carried is not None
            or old_id in other.beside
            or other.first <= old_last
            or (other.first - old_last).total_seconds() > CARRY_LOST_MAX
            or hypot(other.born[0] - old_center[0], other.born[1] - old_center[1])
            > CARRY_DISTANCE_MAX
        ):
            continue
        if (other_saved := other.saved) is None:
            pending_sighting = (
                other.sighting is not None and not other.sighting.done()
            ) or (other.sighting is None and other.pictures.any)
            if pending_sighting and (track.last - other.last).total_seconds() < gone:
                pending = True
        elif other_saved.monochrome == monochrome and len(other_saved.vectors):
            saved_rivals.append(other_saved)
    return pending, saved_rivals


def clear_carried_from(
    tracks: Mapping[int, TrackLike],
    origin: int,
    keep: str | None = None,
    person_sighting: str | None = None,
) -> bool:
    """Drop or refresh live carried names whose chain passes through `origin`.
    Returns True if any track's carried state changed."""
    changed = False
    for other in tracks.values():
        carried = other.carried
        if carried is None or origin not in carried.chain:
            continue
        if keep is not None and carried.name == keep:
            if origin == carried.chain[0] and (
                not carried.from_given or carried.origin_sighting != person_sighting
            ):
                other.carried = replace(
                    carried, from_given=True, origin_sighting=person_sighting
                )
                changed = True
            continue
        other.carried = None
        changed = True
    return changed
