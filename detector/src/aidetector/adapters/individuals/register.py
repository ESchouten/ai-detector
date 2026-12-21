"""Shared on-disk register of sightings, named individuals, and calibrated galleries."""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event, Lock
from time import monotonic, sleep
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from aidetector.adapters.individuals.crops import (
    Image,
    is_monochrome,
    masked,
    model_pictures,
    padded,
    raw_pictures,
    to_gray,
)
from aidetector.adapters.individuals.embedding import EmbeddingModel
from aidetector.adapters.individuals.passages import GrayCache, PassageLog
from aidetector.adapters.individuals.readers import Readings, TextReader
from aidetector.adapters.individuals.records import (
    CameraSeen,
    ExitsFile,
    Finding,
    Floor,
    FloorsFile,
    Given,
    GraySeen,
    LastSeen,
    NamesFile,
    PlacesFile,
    ProvidedFile,
    ReadsRecord,
    SeenFile,
    SightingRecord,
    SuspectSighting,
    Tally,
    ThresholdsFile,
)
from aidetector.adapters.individuals.scoring import (
    QUERY_CROPS_MAX,
    Calibration,
    CalibrationAnswer,
    Gallery,
    NamedSighting,
    Outlier,
    Suspect,
    calibrate,
    calibrate_with_subset,
    find_outliers,
    find_suspects,
    unset_threshold_summary,
    usable_rows,
)
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.images import encode_jpeg
from aidetector.application.ports import IdentificationUnavailable
from aidetector.configuration import IndividualsConfig

logger = logging.getLogger(__name__)
_DEFAULT_CALIBRATE = calibrate
_DEFAULT_FIND_OUTLIERS = find_outliers
SIGHTING_CROPS = QUERY_CROPS_MAX
# Until at least CROSS_DAY_SHARE of asking (individual, calendar-day)
# appearances belong to individuals seen on two or more calendar days (with at
# least two such individuals when two or more asking individuals exist), group
# threshold calibration by hour once asking sightings span DAY_ONE_HOURS
# distinct hours.
DAY_ONE_HOURS = 3
CROSS_DAY_SHARE = 0.5
# Minimum distinct natively monochrome asking sightings before greyscale
# calibration enforces the target precision on native infrared queries alone,
# preventing easier grey-converted daytime sightings from masking IR errors.
GRAY_MONO_ASK_MIN = 20
# Above this many named sightings a gallery is large: its naming threshold
# takes minutes, so it is calculated off the locks and the last one stands
# until then.
SYNC_THRESHOLD_MAX = 50
# By what share a large gallery's named sightings must have grown or shrunk
# before its threshold is calculated again without a person changing a name.
RECALCULATE_SHARE = 0.1
# Pictures the likeness model is given at once.
BATCH = 16
# Maximum `later` vectors kept in memory per named individual; older/excess rows
# are thinned evenly on load without touching disk files.
LATER_PER_NAME_MAX = 512
# Maximum suspect provider-named sightings written to seen.json for review.
SUSPECTS_MAX = 24
# Seconds to wait before putting a sighting's folder in place again: Windows
# refuses while another program, such as a virus scanner, reads a file just
# written in it.
REFUSED = (0.05, 0.2, 0.5)
WAITING_MAX = 4
# Monotonic hold keeping unnamed sightings alive while active on camera, while
# a naming dialog is open, or while a recording finishes encoding. Also delays
# the first unnamed sweep after start so open dialogs survive a restart.
GRACE = 1800.0
# Seconds between background cleanup passes for expired unnamed sightings.
TIDY_INTERVAL = 300.0
# Who gave a name when it was a person, whose word stands above any identity
# provider's.
PERSON = "person"


_ColourKey = tuple[str, tuple[tuple[str, str, bool, bool, int, int], ...]]
_OutlierKey = tuple[str, tuple[tuple[str, str, str, bool, int], ...]]


@dataclass(frozen=True)
class _NamesState:
    names: dict[str, str]
    provided: frozenset[str]
    confirmed: frozenset[str]
    discarded: frozenset[str]
    unnamed: frozenset[str]


@dataclass(frozen=True)
class Known:
    signature: tuple[int, int, int] | None
    names: dict[str, str]
    gallery: Gallery
    threshold: float | None
    # The sightings among `names` whose name an identity provider gave.
    provided: frozenset[str] = frozenset()
    # The sightings among `names` named by answering Yes to a guess.
    confirmed: frozenset[str] = frozenset()
    # The sightings without a name that a person threw away.
    discarded: frozenset[str] = frozenset()
    # Provider-named sightings that strongly resemble another individual:
    # quarantined ones are held out of matching; the rest are advisory only.
    suspects: tuple[SuspectSighting, ...] = ()
    # Uncapped IDs of auto-quarantined provider-named sightings (colour and grey).
    quarantined: frozenset[str] = frozenset()
    # Colour-gallery auto-quarantined IDs only, propagated one-way into the
    # greyscale gallery so colour evidence holds without making greyscale flags
    # sticky across rebuilds.
    colour_quarantined: frozenset[str] = frozenset()
    # Colour-gallery suspects only, preserved separately from merged `suspects`
    # so pure-infrared reloads and background calibrations never lose or resurrect them.
    colour_suspects: tuple[SuspectSighting, ...] = ()
    # Immutable fingerprint of the colour sightings and model that built
    # `gallery`, letting pure-infrared reloads reuse the colour gallery and threshold.
    colour_key: _ColourKey | None = None
    # Provider-named sightings explicitly unnamed by a person in names.json.
    unnamed: frozenset[str] = frozenset()


NOTHING_KNOWN = Known(None, {}, Gallery.of(()), None)


def _said(known: Known) -> tuple[int, int] | None:
    """What people had said when `known` was read: the modification time and
    size of names.json, which only they write."""
    return None if known.signature is None else known.signature[:2]


@dataclass
class _Large:
    """The colour or the infrared greyscale gallery when it is large, as the
    thresholds' thread sees it."""

    kind: str
    # The threshold last calculated, by an earlier run to start with: it
    # stands until the next is.
    threshold: float | None
    # What it was calculated from: what people had said and how many named
    # sightings.
    calculated: tuple[tuple[int, int] | None, int] = (None, 0)
    # What the last gallery built asks of that thread, until it takes it:
    # those before it would only fill memory.
    waiting: Callable[[], None] | None = None


def _comparable(vectors: NDArray[np.floating]) -> bool:
    """Whether a sighting's embeddings can be compared: numbers a model left
    broken would spoil the adaptation and every score."""
    if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
        return False
    usable = usable_rows(vectors)
    return bool(usable.any() and np.linalg.norm(vectors[usable].mean(axis=0)) > 0)


def _session_length(sightings: Iterable[tuple[str, str, bool]]) -> int:
    """Group calibration sightings by calendar day once at least
    CROSS_DAY_SHARE of asking (individual, day) appearances belong to
    individuals seen on two or more calendar days (and at least two such
    individuals when two or more asking individuals exist); until then, group
    by hour once asking sightings span DAY_ONE_HOURS distinct hours."""
    days_by_name: defaultdict[str, set[str]] = defaultdict(set)
    asking_pairs: set[tuple[str, str]] = set()
    asking_names: set[str] = set()
    asking_hours: set[str] = set()
    for name, seen, asks in sightings:
        day = seen[:10]
        days_by_name[name].add(day)
        if asks:
            asking_pairs.add((name, day))
            asking_names.add(name)
            asking_hours.add(seen[:13])
    if len(asking_hours) < DAY_ONE_HOURS:
        return 10
    cross_day_names = sum(1 for name in asking_names if len(days_by_name[name]) >= 2)
    if cross_day_names < min(2, len(asking_names)):
        return 13
    cross_day_pairs = sum(1 for name, _ in asking_pairs if len(days_by_name[name]) >= 2)
    return 10 if cross_day_pairs >= CROSS_DAY_SHARE * len(asking_pairs) else 13


def _calibration_sightings(
    sightings: Sequence[NamedSighting], seen_by_id: Mapping[str, str]
) -> Sequence[NamedSighting]:
    """Return `sightings` with hourly sessions when cold-start hourly
    calibration applies, otherwise leave their calendar-day sessions intact."""
    session_len = _session_length(
        (sighting.name, seen_by_id[sighting.id], sighting.asks)
        for sighting in sightings
    )
    if session_len == 10:
        return sightings
    return [
        replace(sighting, session=seen_by_id[sighting.id][:session_len])
        for sighting in sightings
    ]


def _thin_later(sightings: Sequence[NamedSighting]) -> list[NamedSighting]:
    """Cap in-memory `later` vectors per individual without altering disk files."""
    by_name: dict[str, list[tuple[int, NDArray[np.float32]]]] = {}
    for index, sighting in enumerate(sightings):
        if sighting.later is not None and len(sighting.later):
            by_name.setdefault(sighting.name, []).append((index, sighting.later))
    result = list(sightings)
    for entries in by_name.values():
        total = sum(len(later) for _, later in entries)
        if total <= LATER_PER_NAME_MAX:
            continue
        scale = LATER_PER_NAME_MAX / total
        budget = LATER_PER_NAME_MAX
        for pos, (index, later) in enumerate(entries):
            count = len(later)
            left = len(entries) - pos - 1
            share = min(count, max(1, round(count * scale)))
            if budget - share < 0:
                share = max(0, budget)
            elif left == 0:
                share = min(count, budget)
            budget -= share
            if share == 0:
                result[index] = replace(sightings[index], later=None)
            elif share < count:
                picks = np.linspace(0, count - 1, share).round().astype(int)
                result[index] = replace(sightings[index], later=later[np.unique(picks)])
    return result


def _to_suspect_records(suspects: Sequence[Suspect]) -> tuple[SuspectSighting, ...]:
    return tuple(
        SuspectSighting(
            id=item.id,
            given=item.given,
            suggested=item.suggested,
            quarantined=item.quarantined,
        )
        for item in suspects[:SUSPECTS_MAX]
    )


def _merge_suspects(
    primary: Sequence[SuspectSighting], extra: Sequence[SuspectSighting]
) -> tuple[SuspectSighting, ...]:
    merged: dict[str, SuspectSighting] = {}
    for item in (*primary, *extra):
        existing = merged.get(item.id)
        if existing is None or (item.quarantined and not existing.quarantined):
            merged[item.id] = item
    ordered = sorted(merged.values(), key=lambda item: not item.quarantined)
    return tuple(ordered[:SUSPECTS_MAX])


def _quarantine(
    raw: Sequence[NamedSighting], provided: Collection[str], kind: str = ""
) -> tuple[list[NamedSighting], list[Outlier]]:
    outliers = find_outliers(raw, provided)
    if not outliers:
        return list(raw), []
    dropped = {item.id for item in outliers}
    summary = ", ".join(
        f"{item.id[:8]} ({item.given}->{item.suggested})" for item in outliers[:5]
    )
    suffix = f" (+{len(outliers) - 5} more)" if len(outliers) > 5 else ""
    logger.info(
        "Held %d contradicting provider-named %ssighting(s) out of matching: %s%s",
        len(outliers),
        kind,
        summary,
        suffix,
    )
    return [sighting for sighting in raw if sighting.id not in dropped], outliers


def _quarantine_cached(
    raw: Sequence[NamedSighting],
    provided: Collection[str],
    key: _OutlierKey,
    cached: tuple[_OutlierKey, list[Outlier]] | None,
    kind: str = "",
) -> tuple[
    list[NamedSighting], list[Outlier], tuple[_OutlierKey, list[Outlier]] | None
]:
    """Reuse cached outlier results when non-`later` inputs are unchanged."""
    if (
        find_outliers is _DEFAULT_FIND_OUTLIERS
        and cached is not None
        and cached[0] == key
    ):
        outliers = cached[1]
        dropped = {item.id for item in outliers}
        return (
            [sighting for sighting in raw if sighting.id not in dropped],
            outliers,
            cached,
        )
    clean, outliers = _quarantine(raw, provided, kind)
    next_cache = (key, outliers) if find_outliers is _DEFAULT_FIND_OUTLIERS else cached
    return clean, outliers, next_cache


def _joint_threshold(
    pooled: Sequence[CalibrationAnswer],
    mono: Sequence[CalibrationAnswer],
    precision: float,
    floor: float,
) -> float | None:
    """Lowest candidate score at or above `floor` where both `pooled` and
    `mono` answers reach at least `precision` with at least one accepted answer
    each, sweeping descending in tied-score groups."""
    if not pooled or not mono:
        return None
    p_sorted = sorted(pooled, key=lambda item: item.score, reverse=True)
    m_sorted = sorted(mono, key=lambda item: item.score, reverse=True)
    cuts = sorted(
        {item.score for item in p_sorted} | {item.score for item in m_sorted},
        reverse=True,
    )
    p_idx = p_acc = p_ok = 0
    m_idx = m_acc = m_ok = 0
    best: float | None = None
    for cut in cuts:
        while p_idx < len(p_sorted) and p_sorted[p_idx].score >= cut:
            item = p_sorted[p_idx]
            p_acc += 1
            if not item.stranger and item.predicted == item.given:
                p_ok += 1
            p_idx += 1
        while m_idx < len(m_sorted) and m_sorted[m_idx].score >= cut:
            item = m_sorted[m_idx]
            m_acc += 1
            if not item.stranger and item.predicted == item.given:
                m_ok += 1
            m_idx += 1
        if cut < floor:
            break
        if (
            p_acc > 0
            and m_acc > 0
            and p_ok / p_acc >= precision
            and m_ok / m_acc >= precision
        ):
            best = float(cut)
    return best


def _gray_threshold(
    calibration: Calibration,
    calibration_named: Sequence[NamedSighting],
    monochrome_ids: Collection[str],
    precision: float,
    stopped: Callable[[], bool] = lambda: False,
    mono_calibration: Calibration | None = None,
) -> tuple[float | None, Calibration | None, str]:
    """Enforce `precision` on natively monochrome infrared queries alongside
    pooled greyscale queries once at least `GRAY_MONO_ASK_MIN` distinct native
    IR asking sightings exist in `calibration_named`, preventing easier
    grey-converted daytime sightings from masking IR errors."""
    threshold = calibration.threshold
    if threshold is None or not monochrome_ids:
        return threshold, calibration, "infrared"
    mono_asking = sum(
        1
        for sighting in calibration_named
        if sighting.asks and sighting.id in monochrome_ids
    )
    if mono_asking < GRAY_MONO_ASK_MIN:
        return threshold, calibration, "infrared"
    total_asking = sum(1 for sighting in calibration_named if sighting.asks)
    if mono_asking == total_asking:
        return threshold, calibration, "infrared"
    if mono_calibration is None:
        mono_named = [
            replace(sighting, asks=sighting.asks and sighting.id in monochrome_ids)
            for sighting in calibration_named
        ]
        mono_calibration = calibrate(mono_named, precision, stopped=stopped)
    if not mono_calibration.answers or mono_calibration.threshold is None:
        return None, mono_calibration, "native infrared"
    joint = _joint_threshold(
        calibration.answers,
        mono_calibration.answers,
        precision,
        max(threshold, mono_calibration.threshold),
    )
    if joint is None:
        logger.info(
            "No common infrared threshold reached %.1f%% precision on both pooled "
            "(min %.3f) and native infrared (min %.3f) calibration answers",
            precision * 100,
            threshold,
            mono_calibration.threshold,
        )
        return None, None, "infrared"
    return joint, calibration, "infrared"


def _calculated_gray_threshold(
    named: Sequence[NamedSighting],
    monochrome_ids: Collection[str],
    precision: float,
    stopped: Callable[[], bool] = lambda: False,
) -> float | None:
    """A greyscale gallery's threshold, calculated from its named sightings."""
    mono_calibration: Calibration | None = None
    if calibrate is _DEFAULT_CALIBRATE and monochrome_ids:
        mono_asking = sum(
            1 for sighting in named if sighting.asks and sighting.id in monochrome_ids
        )
        total_asking = sum(1 for sighting in named if sighting.asks)
        if GRAY_MONO_ASK_MIN <= mono_asking < total_asking:
            calibration, mono_calibration = calibrate_with_subset(
                named, monochrome_ids, precision, stopped=stopped
            )
        else:
            calibration = calibrate(named, precision, stopped=stopped)
    else:
        calibration = calibrate(named, precision, stopped=stopped)
    threshold, logged, kind = _gray_threshold(
        calibration,
        named,
        monochrome_ids,
        precision,
        stopped,
        mono_calibration=mono_calibration,
    )
    _log_unset_threshold(kind, logged, named, precision)
    return threshold


def _log_unset_threshold(
    kind: str,
    calibration: Calibration | None,
    sightings: Sequence[NamedSighting],
    target: float,
) -> None:
    """Explain why calibration returned no threshold when answers were scored."""
    if (
        calibration is None
        or (summary := unset_threshold_summary(calibration, sightings)) is None
    ):
        return
    max_precision, blockers = summary
    parts = [
        f"{item.query_id[:8]} ({item.given}->{item.predicted}"
        f"{'' if item.closest_match is None else f' via {item.closest_match[:8]}'}, "
        f"{item.score:.3f}, {item.wrong_folds}/{item.asked_folds} wrong, "
        f"{item.stranger_folds} stranger)"
        for item in blockers
    ]
    logger.info(
        "No %s threshold reached %.1f%% precision (max %.1f%% across %d answer(s)); "
        "top blockers: %s",
        kind,
        target * 100,
        max_precision * 100,
        len(calibration.answers),
        ", ".join(parts) if parts else "none",
    )


def _save_npy(stored: Path, array: NDArray[np.floating]) -> None:
    pending = stored.with_suffix(f".{uuid4().hex}.tmp")
    try:
        with pending.open("wb") as file:
            np.save(file, array)
        pending.replace(stored)
    except OSError:
        pending.unlink(missing_ok=True)
        raise


def _write_json(path: Path, payload: str) -> None:
    """Atomically write UTF-8 JSON to `path` via a sibling temporary file."""
    pending = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending.write_text(payload, encoding="utf-8")
        pending.replace(path)
    except OSError:
        pending.unlink(missing_ok=True)
        raise


class _Spare:
    """Work for one thread that can be skipped: no more is taken while
    WAITING_MAX jobs wait for it."""

    def __init__(self, work: ThreadPoolExecutor, report: Callable[[Future], None]):
        self._work = work
        self._report = report
        self._waiting = 0
        self._counting = Lock()

    @property
    def free(self) -> bool:
        return self._waiting < WAITING_MAX

    def submit(self, job: Callable[[], None]) -> None:
        def run() -> None:
            try:
                job()
            finally:
                with self._counting:
                    self._waiting -= 1

        with self._counting:
            self._waiting += 1
        self._work.submit(run).add_done_callback(self._report)


class Register:
    """Named individuals and saved sightings in one folder, shared by every detector.

    Names are read again whenever names.json changes, so people can name
    sightings while monitoring runs, and whenever an identity provider named
    one. Embeddings are kept per model file; a
    named sighting without one for the current model is embedded again from
    its pictures. Without a model, sightings are saved and named all the same,
    and nothing is recognised: a track goes by the name it was given itself.
    Which pictures of a named track are kept says the likeness model, which
    runs on the processor.
    Sightings are embedded and saved one at a time on the register's
    own thread, so detection never waits for the model. With readers, another
    thread reads the names on tracks' pictures.
    """

    def __init__(
        self,
        directory: Path,
        model: EmbeddingModel | None,
        likeness: EmbeddingModel,
        config: IndividualsConfig,
        readers: Mapping[str, TextReader] | None = None,
        recorded: Callable[[], frozenset[str]] | None = None,
    ):
        self.directory = directory
        self.model = model
        self.likeness = likeness
        self.readers = readers or {}
        self._recorded = recorded or frozenset
        self.labels = frozenset(config.labels)
        self.precision = config.precision
        self.rules = config.pictures
        labels = ", ".join(sorted(self.labels))
        if model is None:
            logger.info(
                "Following individuals of %s in tracking detectors, without a "
                "model that recognises them",
                labels,
            )
        else:
            logger.info(
                "Recognising individuals of %s in tracking detectors; model %s on %s",
                labels,
                model.key,
                ", ".join(model.providers),
            )
        logger.info(
            "Keeping the pictures of a named individual that differ, as model %s "
            "sees them, on the processor",
            likeness.key,
        )
        if self.readers:
            logger.info(
                "Reading names too, with %s",
                ", ".join(self.readers),
            )
        self._lock = Lock()
        self._known = NOTHING_KNOWN
        # The names tracks had when their pictures were kept, oldest first;
        # read from provided.json once.
        self._provided: dict[str, Given] | None = None
        # Per source and place, how the naming at an identity provider's place goes.
        self._tallies: dict[str, dict[str, Tally]] = {}
        self._work = ThreadPoolExecutor(1, thread_name_prefix="individuals")
        # Pictures that can be skipped: a track's later ones, on the register's
        # thread, and those the readers read, on their own.
        self.sides = _Spare(self._work, report_failure)
        self._reading = ThreadPoolExecutor(1, thread_name_prefix="individuals-read")
        self.reading = _Spare(self._reading, _report_reading_failure)
        self._init_caches()
        self._richer = 0
        # Background threshold recomputation (for large galleries), and lazy
        # greyscale gallery builds for monochrome infrared matching on a
        # thread of their own, which never waits for a threshold.
        self._thresholds = ThreadPoolExecutor(
            1, thread_name_prefix="individuals-threshold"
        )
        self._galleries = ThreadPoolExecutor(
            1, thread_name_prefix="individuals-gallery"
        )
        self._gray_lock = Lock()
        self._gray_cache: GrayCache | None = None
        self._gray_pending: tuple[int, int, int] | None = None
        self._colour, self._infrared = self._large()
        self._closing = Event()
        # Latest greyscale-gallery flags (guarded by `self._lock`) so daytime
        # reloads caused by new colour namings do not drop them from seen.json.
        self._gray_outliers: frozenset[str] = frozenset()
        self._gray_suspects: tuple[SuspectSighting, ...] = ()
        # Live snapshot persisted to seen.json; read lazily once on first write.
        self._seen: SeenFile | None = None
        # Append-only causal pre-label passage evaluation log (`passages.jsonl`).
        self.passages = PassageLog(self.directory)
        self._tidying = Lock()
        self._started = monotonic()
        self._tidied = self._started
        self._dirty = False
        self._held: dict[str, float] = {}

    def _init_caches(self) -> None:
        # The later pictures of named sightings, and parsed records/embeddings
        # cached in memory so periodic reloads avoid reading every file again.
        self._later: dict[str, NDArray[np.float32] | None] = {}
        self._records: dict[str, SightingRecord] = {}
        self._monochrome: dict[str, bool] = {}
        self._cached_vectors: dict[str, NDArray[np.float32]] = {}
        self._cached_gray: dict[str, tuple[NDArray[np.float32], bool]] = {}
        self._cached_likeness: dict[str, tuple[str, NDArray[np.float32] | None]] = {}
        self._cache_rev = 0
        self._vectors_rev: dict[str, int] = {}
        self._gray_rev: dict[str, int] = {}
        self._later_rev: dict[str, int] = {}
        self._colour_outliers_cache: tuple[_OutlierKey, list[Outlier]] | None = None
        self._gray_outliers_cache: tuple[_OutlierKey, list[Outlier]] | None = None

    @property
    def sightings(self) -> Path:
        return self.directory / "sightings"

    def _large(self) -> tuple[_Large, _Large]:
        """The large galleries, with the thresholds an earlier run calculated
        when it had this model and precision."""
        try:
            kept = ThresholdsFile.model_validate_json(
                (self.directory / "thresholds.json").read_bytes()
            )
        except (OSError, ValidationError):
            kept = None
        if (
            kept is None
            or self.model is None
            or (kept.model, kept.precision) != (self.model.key, self.precision)
        ):
            return _Large("colour", None), _Large("infrared", None)
        return _Large("colour", kept.colour), _Large("infrared", kept.infrared)

    def _ask(self, large: _Large, asked: Callable[[], None]) -> None:
        """Have the thresholds' thread do what a large gallery just built asks,
        caller holding `self._lock`."""
        large.waiting = asked
        self._thresholds.submit(self._answer, large).add_done_callback(
            _report_threshold_failure
        )

    def _answer(self, large: _Large) -> None:
        with self._lock:
            asked, large.waiting = large.waiting, None
        if asked is not None:
            asked()

    def _calculate(
        self,
        large: _Large,
        known: Known,
        count: int,
        threshold_of: Callable[[Callable[[], bool]], float | None],
    ) -> bool:
        """On the thresholds' thread, calculate the threshold of a large
        gallery with `count` named sightings when that is due: after a person
        changed a name, and once the sightings grew or shrank by
        `RECALCULATE_SHARE`, for a few more hardly move it. It is given up
        when a person changes a name meanwhile or the register closes. Says
        whether `large` has a new threshold."""
        assert self.model is not None
        said = _said(known)

        def stopped() -> bool:
            with self._lock:
                return self._closing.is_set() or _said(self._known) != said

        before, counted = large.calculated
        if stopped() or (
            before == said and abs(count - counted) < RECALCULATE_SHARE * counted
        ):
            return False
        large.calculated = said, count
        logger.info(
            "Calculating the %s naming threshold from %d sighting(s)",
            large.kind,
            count,
        )
        threshold = threshold_of(stopped)
        if stopped():
            return False
        large.threshold = threshold
        kept = ThresholdsFile(
            model=self.model.key,
            precision=self.precision,
            colour=self._colour.threshold,
            infrared=self._infrared.threshold,
        )
        try:
            _write_json(self.directory / "thresholds.json", kept.model_dump_json())
        except OSError as error:
            logger.warning("Cannot keep the naming thresholds: %s", error)
        logger.info(
            "The %s naming threshold is %s",
            large.kind,
            "not set" if threshold is None else f"{threshold:.3f}",
        )
        return True

    def _record(self, sighting_id: str) -> SightingRecord | None:
        cached = self._records.get(sighting_id)
        if cached is not None:
            return cached
        try:
            record = SightingRecord.model_validate_json(
                (self.sightings / sighting_id / "sighting.json").read_bytes()
            )
        except FileNotFoundError:
            return None
        except ValidationError:
            logger.warning("Skipping invalid sighting %s", sighting_id)
            return None
        self._records[sighting_id] = record
        return record

    def _is_monochrome_record(self, record: SightingRecord) -> bool:
        if record.monochrome is not None:
            return record.monochrome
        cached = self._monochrome.get(record.id)
        if cached is not None:
            return cached
        folder = self.sightings / record.id
        if self.model is not None and (folder / f"gray-{self.model.key}.npy").exists():
            self._monochrome[record.id] = False
            return False
        mono = True
        for index in range(1, record.crops + 1):
            image = cv2.imread(str(folder / f"crop-{index}.jpg"))
            if image is None:
                logger.warning(
                    "Cannot inspect crop %d of legacy sighting %s for colour; "
                    "treating as colour",
                    index,
                    record.id,
                )
                mono = False
                break
            if not is_monochrome(np.asarray(image, np.uint8)):
                mono = False
                break
        self._monochrome[record.id] = mono
        return mono

    def _vectors(
        self, model: EmbeddingModel, sighting: Path, record: SightingRecord
    ) -> NDArray[np.float32]:
        cached = self._cached_vectors.get(record.id)
        if cached is not None:
            return cached
        stored = sighting / f"vectors-{model.key}.npy"
        vectors: NDArray[np.float32] | None = None
        if stored.exists():
            try:
                vectors = np.load(stored).astype(np.float32)
            except (OSError, ValueError, EOFError):
                logger.warning(
                    "Rebuilding unreadable embeddings of sighting %s", record.id
                )
        if vectors is None:
            vectors = model.embed(model_pictures(sighting, record))
            _save_npy(stored, vectors)
        self._cached_vectors[record.id] = vectors
        self._cache_rev += 1
        self._vectors_rev[record.id] = self._cache_rev
        return vectors

    def _gray_vectors(
        self, model: EmbeddingModel, record: SightingRecord
    ) -> tuple[NDArray[np.float32], bool]:
        """Greyscale embeddings of a named sighting and whether its saved crops
        are natively monochrome (so its later vectors are already greyscale)."""
        with self._lock:
            cached = self._cached_gray.get(record.id)
        if cached is not None:
            return cached
        folder = self.sightings / record.id
        stored = folder / f"gray-{model.key}.npy"
        loaded: NDArray[np.float32] | None = None
        if stored.exists():
            try:
                loaded = np.load(stored).astype(np.float32)
            except (OSError, ValueError, EOFError):
                logger.warning(
                    "Rebuilding unreadable greyscale embeddings of sighting %s",
                    record.id,
                )
        if loaded is not None:
            result = (loaded, False)
        elif record.monochrome is True:
            with self._lock:
                vectors = self._vectors(model, folder, record)
            result = (vectors, True)
        else:
            images = raw_pictures(folder, record)
            if all(is_monochrome(image) for image in images):
                with self._lock:
                    vectors = self._vectors(model, folder, record)
                result = (vectors, True)
            else:
                outlines = record.outlines or [[]] * record.crops
                grays = [
                    to_gray(masked(image, outline))
                    for image, outline in zip(images, outlines, strict=True)
                ]
                vectors = np.concatenate(
                    [
                        model.embed(grays[start : start + BATCH])
                        for start in range(0, len(grays), BATCH)
                    ]
                )
                _save_npy(stored, vectors)
                result = (vectors, False)
        with self._lock:
            self._cached_gray[record.id] = result
            self._cache_rev += 1
            self._gray_rev[record.id] = self._cache_rev
        return result

    def _build_gray(self, known: Known) -> tuple[Gallery, float | None]:
        """Build the greyscale gallery and threshold for `known`, caller holding
        `self._gray_lock` (and never `self._lock`)."""
        model = self.model
        assert model is not None
        rows: list[tuple[str, str, SightingRecord]] = []
        with self._lock:
            for sighting_id, name in known.names.items():
                if sighting_id in known.colour_quarantined:
                    continue
                record = self._record(sighting_id)
                if record is not None:
                    rows.append((sighting_id, name, record))
        named: list[NamedSighting] = []
        seen_by_id: dict[str, str] = {}
        monochrome_ids: set[str] = set()
        for sighting_id, name, record in rows:
            try:
                vectors, monochrome = self._gray_vectors(model, record)
            except FileNotFoundError:
                continue
            if not _comparable(vectors):
                continue
            with self._lock:
                later = (
                    self._later_vectors(model.key, sighting_id) if monochrome else None
                )
            seen_by_id[sighting_id] = record.seen
            if monochrome:
                monochrome_ids.add(sighting_id)
            named.append(
                NamedSighting(
                    sighting_id,
                    name,
                    record.seen[:10],
                    vectors,
                    later,
                    sighting_id not in known.confirmed,
                )
            )
        with self._lock:
            gray_outlier_key: _OutlierKey = (
                model.key,
                tuple(
                    sorted(
                        (
                            sighting.id,
                            sighting.name,
                            sighting.session,
                            sighting.id in known.provided,
                            self._gray_rev.get(sighting.id, 0),
                        )
                        for sighting in named
                    )
                ),
            )
        clean, outliers, self._gray_outliers_cache = _quarantine_cached(
            named,
            known.provided,
            gray_outlier_key,
            self._gray_outliers_cache,
            "infrared ",
        )
        clean_named = _thin_later(clean)
        calibration_named = _calibration_sightings(clean_named, seen_by_id)
        # Centre on the clean named sightings so live IR scores match calibration.
        gallery = Gallery.of(clean_named)
        threshold = self._gray_gallery_threshold(
            known, calibration_named, monochrome_ids
        )
        gray_suspects = _to_suspect_records(
            find_suspects(
                clean_named,
                known.provided,
                gallery,
                threshold,
                outliers,
                SUSPECTS_MAX,
            )
        )
        gray_quarantined = frozenset(item.id for item in outliers)
        with self._lock:
            self._gray_outliers = gray_quarantined
            self._gray_suspects = gray_suspects
            if self._known.signature == known.signature:
                merged_suspects = _merge_suspects(
                    self._known.colour_suspects, gray_suspects
                )
                merged_quarantined = self._known.colour_quarantined | gray_quarantined
                if (
                    merged_suspects != self._known.suspects
                    or merged_quarantined != self._known.quarantined
                ):
                    self._known = replace(
                        self._known,
                        suspects=merged_suspects,
                        quarantined=merged_quarantined,
                    )
        self._gray_cache = (
            known.signature,
            gallery,
            threshold,
            frozenset(known.names),
        )
        logger.info(
            "Infrared greyscale gallery: %d individual(s) from %d sighting(s); "
            "naming threshold %s",
            len(gallery.names),
            len(clean_named),
            "not set yet" if threshold is None else f"{threshold:.3f}",
        )
        return gallery, threshold

    def _gray_gallery_threshold(
        self,
        known: Known,
        named: Sequence[NamedSighting],
        monochrome_ids: Collection[str],
    ) -> float | None:
        """A greyscale gallery's threshold: calculated here for a small one,
        while a large one keeps the last until `_set_gray_threshold` has another."""
        if len(named) > SYNC_THRESHOLD_MAX:
            with self._lock:
                self._ask(
                    self._infrared,
                    partial(self._set_gray_threshold, known, named, monochrome_ids),
                )
        else:
            self._infrared.threshold = _calculated_gray_threshold(
                named, monochrome_ids, self.precision
            )
        return self._infrared.threshold

    def _set_gray_threshold(
        self,
        known: Known,
        named: Sequence[NamedSighting],
        monochrome_ids: Collection[str],
    ) -> None:
        """Give the greyscale gallery of the moment the threshold calculated
        from a large one's sightings, when one is due (see `_calculate`)."""
        if self._calculate(
            self._infrared,
            known,
            len(named),
            partial(_calculated_gray_threshold, named, monochrome_ids, self.precision),
        ):
            with self._gray_lock:
                if (cached := self._gray_cache) is not None:
                    self._gray_cache = (
                        *cached[:2],
                        self._infrared.threshold,
                        cached[3],
                    )

    def _refresh_gray(self, known: Known) -> None:
        with self._gray_lock:
            try:
                if self._known.signature != known.signature or (
                    self._gray_cache is not None
                    and self._gray_cache[0] == known.signature
                ):
                    return
                self._build_gray(known)
            finally:
                if self._gray_pending == known.signature:
                    self._gray_pending = None

    def gray(
        self, known: Known, *, wait: bool = True
    ) -> tuple[Gallery, float | None] | None:
        """Greyscale gallery and threshold for matching monochrome infrared
        tracks against colour and infrared sightings alike. Built lazily on
        first infrared query; for large galleries with `wait=False`, refreshed in
        the background while returning the last greyscale gallery when one is
        already cached (never falling back to the colour gallery), without
        waiting for a gallery that is being built."""
        if self.model is None or not known.names:
            with self._gray_lock:
                self._gray_cache = None
            with self._lock:
                self._gray_outliers = frozenset()
                self._gray_suspects = ()
            return None
        cached = self._gray_cache
        if cached is not None and cached[0] == known.signature:
            return cached[1], cached[2]
        if not wait and len(known.names) > SYNC_THRESHOLD_MAX:
            if self._gray_lock.acquire(blocking=False):
                try:
                    if self._gray_pending != known.signature:
                        self._gray_pending = known.signature
                        self._galleries.submit(
                            self._refresh_gray, known
                        ).add_done_callback(_report_threshold_failure)
                finally:
                    self._gray_lock.release()
            return None if cached is None else (cached[1], cached[2])
        with self._gray_lock:
            if self._gray_cache is not None and self._gray_cache[0] == known.signature:
                return self._gray_cache[1], self._gray_cache[2]
            return self._build_gray(known)

    def gray_seen(self) -> GraySeen | None:
        """Latest infrared greyscale threshold without blocking on `_gray_lock`;
        None until a monochrome track has triggered building the gallery."""
        cached = self._gray_cache
        return None if cached is None else GraySeen(threshold=cached[2])

    def cached_gray(self, known: Known) -> GrayCache | None:
        """Latest cached greyscale `(signature, gallery, threshold, sighting_ids)`
        without blocking on `_gray_lock`; None when no model, no names or unbuilt."""
        if self.model is None or not known.names:
            return None
        return self._gray_cache

    def submit_passage(self, job: Callable[[], object]) -> bool:
        """Submit a passage scoring/logging job onto `_work` with bounded
        pending accounting so slow disk I/O never grows memory unboundedly."""
        if not self.passages.try_acquire():
            return False

        def run() -> None:
            try:
                job()
            finally:
                self.passages.release()

        try:
            self._work.submit(run).add_done_callback(_report_passage_failure)
        except RuntimeError:
            self.passages.release()
            return False
        return True

    def _later_vectors(self, model: str, sighting: str) -> NDArray[np.float32] | None:
        """A named sighting's later pictures as embeddings, read once."""
        if sighting not in self._later:
            stored = self.sightings / sighting / f"later-{model}.npy"
            if not stored.exists():
                self._later[sighting] = None
                return None
            try:
                vectors = np.load(stored).astype(np.float32)
            except (OSError, ValueError, EOFError):
                logger.warning(
                    "Skipping unreadable later pictures of sighting %s", sighting
                )
                return None
            if vectors.ndim != 2 or not len(vectors):
                return None
            usable = usable_rows(vectors)
            norms = np.linalg.norm(vectors[usable], axis=1, keepdims=True)
            self._later[sighting] = vectors[usable] / norms
            self._cache_rev += 1
            self._later_rev[sighting] = self._cache_rev
        return self._later[sighting]

    def _provided_names(self) -> dict[str, Given]:
        if self._provided is None:
            try:
                content = (self.directory / "provided.json").read_bytes()
            except FileNotFoundError:
                self._provided = {}
            else:
                self._provided = ProvidedFile.model_validate_json(content).names
        return self._provided

    def _prune_caches(self, names: Collection[str]) -> None:
        self._later = {k: v for k, v in self._later.items() if k in names}
        self._records = {k: v for k, v in self._records.items() if k in names}
        self._monochrome = {k: v for k, v in self._monochrome.items() if k in names}
        self._cached_vectors = {
            k: v for k, v in self._cached_vectors.items() if k in names
        }
        self._cached_gray = {k: v for k, v in self._cached_gray.items() if k in names}
        self._cached_likeness = {
            k: v for k, v in self._cached_likeness.items() if k in names
        }
        self._vectors_rev = {k: v for k, v in self._vectors_rev.items() if k in names}
        self._gray_rev = {k: v for k, v in self._gray_rev.items() if k in names}
        self._later_rev = {k: v for k, v in self._later_rev.items() if k in names}

    def _colour_rows(
        self, model: EmbeddingModel, names: Mapping[str, str]
    ) -> tuple[list[tuple[str, str, SightingRecord, NDArray[np.float32]]], int]:
        rows: list[tuple[str, str, SightingRecord, NDArray[np.float32]]] = []
        monochrome_count = 0
        for sighting_id, name in names.items():
            record = self._record(sighting_id)
            if record is None:
                logger.warning("Named sighting %s no longer exists", sighting_id)
                continue
            if self._is_monochrome_record(record):
                monochrome_count += 1
                continue
            row = self._named_row(model, sighting_id, name, record)
            if row is not None:
                rows.append(row)
        return rows, monochrome_count

    @staticmethod
    def _parse_names_state(file: NamesFile, given: Mapping[str, Given]) -> _NamesState:
        """Merge person and provider namings (person names take precedence)."""
        provided = {
            sighting: said.name
            for sighting, said in given.items()
            if sighting not in file.names and sighting not in file.unnamed
        }
        names = provided | file.names
        unnamed = frozenset(file.unnamed)
        discarded = frozenset(file.discarded) - names.keys()
        provided_confirmed = frozenset(
            sighting
            for sighting, said in given.items()
            if sighting in provided and said.confirmed
        )
        confirmed = (frozenset(file.confirmed) | provided_confirmed) & names.keys()
        return _NamesState(names, frozenset(provided), confirmed, discarded, unnamed)

    def _colour_key(
        self,
        model_key: str,
        rows: Sequence[tuple[str, str, SightingRecord, NDArray[np.float32]]],
        confirmed: frozenset[str],
        provided_ids: frozenset[str],
    ) -> _ColourKey:
        return (
            model_key,
            tuple(
                sorted(
                    (
                        sighting_id,
                        name,
                        sighting_id in confirmed,
                        sighting_id in provided_ids,
                        self._vectors_rev.get(sighting_id, 0),
                        self._later_rev.get(sighting_id, 0),
                    )
                    for sighting_id, name, _, _ in rows
                )
            ),
        )

    def _build_colour_known(
        self,
        signature: tuple[int, int, int],
        state: _NamesState,
        colour_key: _ColourKey,
        rows: Sequence[tuple[str, str, SightingRecord, NDArray[np.float32]]],
        later_by_id: Mapping[str, NDArray[np.float32] | None],
        monochrome_count: int,
        gray_suspects: tuple[SuspectSighting, ...],
        gray_quarantined: frozenset[str],
    ) -> Known:
        raw_named = [
            NamedSighting(
                sighting_id,
                name,
                record.seen[:10],
                vectors,
                later_by_id[sighting_id],
                sighting_id not in state.confirmed,
            )
            for sighting_id, name, record, vectors in rows
        ]
        seen_by_id = {sighting_id: record.seen for sighting_id, _, record, _ in rows}
        outlier_key: _OutlierKey = (
            colour_key[0],
            tuple(
                sorted(
                    (
                        sighting_id,
                        name,
                        record.seen[:10],
                        sighting_id in state.provided,
                        self._vectors_rev.get(sighting_id, 0),
                    )
                    for sighting_id, name, record, _ in rows
                )
            ),
        )
        clean, outliers, self._colour_outliers_cache = _quarantine_cached(
            raw_named, state.provided, outlier_key, self._colour_outliers_cache
        )
        clean_named = _thin_later(clean)
        named = _calibration_sightings(clean_named, seen_by_id)
        # Centre on the clean named sightings so live scores match calibration.
        gallery = Gallery.of(named)
        async_threshold = len(named) > SYNC_THRESHOLD_MAX
        calibration = None if async_threshold else calibrate(named, self.precision)
        if calibration is not None:
            self._colour.threshold = calibration.threshold
        # A large gallery keeps the last until `_set_threshold` has another.
        threshold = self._colour.threshold
        colour_suspects = _to_suspect_records(
            find_suspects(
                named,
                state.provided,
                gallery,
                None if async_threshold else threshold,
                outliers,
                SUSPECTS_MAX,
            )
        )
        if async_threshold:
            # Those a threshold finds stay listed until `_set_threshold` has
            # looked for them in this gallery.
            colour_suspects = _merge_suspects(
                colour_suspects,
                tuple(
                    item
                    for item in self._known.colour_suspects
                    if not item.quarantined and item.id in state.provided
                ),
            )
        logger.info(
            "Named individuals: %d from %d colour sighting(s) and %d later picture(s)"
            "%s; naming threshold %s",
            len(gallery.names),
            len(named),
            sum(
                0 if sighting.later is None else len(sighting.later)
                for sighting in named
            ),
            f" ({monochrome_count} monochrome sighting(s) kept for infrared matching)"
            if monochrome_count
            else "",
            "not set yet" if threshold is None else f"{threshold:.3f}",
        )
        _log_unset_threshold("colour", calibration, named, self.precision)
        colour_quarantined = frozenset(item.id for item in outliers)
        known = Known(
            signature,
            state.names,
            gallery,
            threshold,
            state.provided,
            state.confirmed,
            state.discarded,
            _merge_suspects(colour_suspects, gray_suspects),
            colour_quarantined | gray_quarantined,
            colour_quarantined,
            colour_suspects,
            colour_key,
            state.unnamed,
        )
        if async_threshold:
            self._ask(
                self._colour, partial(self._set_threshold, known, named, outliers)
            )
        return known

    def _load(self) -> Known:
        path = self.directory / "names.json"
        given = self._provided_names()
        try:
            status = path.stat()
        except FileNotFoundError:
            status = None
        if status is None and not given:
            return NOTHING_KNOWN
        stamp = (0, 0) if status is None else (status.st_mtime_ns, status.st_size)
        signature = (*stamp, self._richer)
        if signature == self._known.signature:
            return self._known
        file = (
            NamesFile()
            if status is None
            else NamesFile.model_validate_json(path.read_bytes())
        )
        state = self._parse_names_state(file, given)
        if state.discarded - self._known.discarded:
            with self._tidying:
                self._dirty = True
        model = self.model
        if model is None:
            return Known(
                signature,
                state.names,
                Gallery.of(()),
                None,
                provided=state.provided,
                confirmed=state.confirmed,
                discarded=state.discarded,
                unnamed=state.unnamed,
            )
        self._prune_caches(state.names)
        rows, monochrome_count = self._colour_rows(model, state.names)
        later_by_id = {
            sighting_id: self._later_vectors(model.key, sighting_id)
            for sighting_id, _, _, _ in rows
        }
        colour_key = self._colour_key(model.key, rows, state.confirmed, state.provided)
        gray_suspects = tuple(
            item for item in self._gray_suspects if item.id in state.provided
        )
        gray_quarantined = self._gray_outliers & state.provided
        if self._known.colour_key == colour_key:
            return Known(
                signature,
                state.names,
                self._known.gallery,
                self._known.threshold,
                state.provided,
                state.confirmed,
                state.discarded,
                _merge_suspects(self._known.colour_suspects, gray_suspects),
                self._known.colour_quarantined | gray_quarantined,
                self._known.colour_quarantined,
                self._known.colour_suspects,
                colour_key,
                state.unnamed,
            )
        return self._build_colour_known(
            signature,
            state,
            colour_key,
            rows,
            later_by_id,
            monochrome_count,
            gray_suspects,
            gray_quarantined,
        )

    def _named_row(
        self,
        model: EmbeddingModel,
        sighting_id: str,
        name: str,
        record: SightingRecord,
    ) -> tuple[str, str, SightingRecord, NDArray[np.float32]] | None:
        """A named sighting with its embeddings, or None when its embeddings
        cannot be compared."""
        vectors = self._vectors(model, self.sightings / sighting_id, record)
        if not _comparable(vectors):
            logger.warning(
                "Leaving out named sighting %s: its embeddings cannot be compared",
                sighting_id,
            )
            return None
        return sighting_id, name, record, vectors

    def _set_threshold(
        self,
        known: Known,
        named: Sequence[NamedSighting],
        outliers: Sequence[Outlier],
    ) -> None:
        """Off `self._lock`, for a large gallery: give the gallery of the moment
        the threshold calculated from this one's sightings, when one is due
        (see `_calculate`), and look for the suspects the threshold finds here."""

        def calculated(stopped: Callable[[], bool]) -> float | None:
            calibration = calibrate(named, self.precision, stopped=stopped)
            _log_unset_threshold("colour", calibration, named, self.precision)
            return calibration.threshold

        if self._calculate(self._colour, known, len(named), calculated):
            with self._lock:
                self._known = replace(self._known, threshold=self._colour.threshold)
        with self._lock:
            if self._known.gallery is not known.gallery:
                return
            threshold = self._known.threshold
        colour_suspects = _to_suspect_records(
            find_suspects(
                named, known.provided, known.gallery, threshold, outliers, SUSPECTS_MAX
            )
        )
        with self._lock:
            if self._known.gallery is not known.gallery:
                return
            gray_suspects = tuple(
                item for item in self._gray_suspects if item.id in self._known.provided
            )
            self._known = replace(
                self._known,
                suspects=_merge_suspects(colour_suspects, gray_suspects),
                quarantined=self._known.colour_quarantined
                | (self._gray_outliers & self._known.provided),
                colour_suspects=colour_suspects,
            )

    def _refresh(self) -> Known:
        try:
            self._known = self._load()
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot read named sightings: {error}"
            ) from error
        except ValidationError as error:
            raise IdentificationUnavailable("Named sightings are invalid") from error
        return self._known

    def known(self) -> Known:
        """The named individuals; the same object until names.json changes."""
        with self._lock:
            return self._refresh()

    @property
    def latest(self) -> Known:
        """The named individuals as last read, without looking for changes."""
        return self._known

    def hold(self, sightings: Iterable[str]) -> None:
        """Keep unnamed sightings from cleanup until `GRACE` seconds from now."""
        deadline = monotonic() + GRACE
        with self._tidying:
            for sighting in sightings:
                self._held[sighting] = deadline

    def _remove(self, sighting: str) -> None:
        """Take a sighting's folder away whole, so readers never see it half gone."""
        self._records.pop(sighting, None)
        self._monochrome.pop(sighting, None)
        self._cached_vectors.pop(sighting, None)
        self._cached_gray.pop(sighting, None)
        self._cached_likeness.pop(sighting, None)
        self._later.pop(sighting, None)
        self._vectors_rev.pop(sighting, None)
        self._gray_rev.pop(sighting, None)
        self._later_rev.pop(sighting, None)
        staging = self.sightings / ".pending"
        staging.mkdir(parents=True, exist_ok=True)
        removed = staging / f"removed-{sighting}"
        (self.sightings / sighting).rename(removed)
        shutil.rmtree(removed)

    def _expired_unnamed(self, known: Known, excluded: set[str]) -> list[str]:
        if not self.sightings.is_dir():
            return []
        folders = list(self.sightings.iterdir())
        # Snapshot holds after listing so a concurrent save() — which calls
        # hold() before its atomic rename — cannot be missed.
        now = monotonic()
        with self._tidying:
            for sighting in [sid for sid, until in self._held.items() if until <= now]:
                del self._held[sighting]
            held = frozenset(self._held)
        try:
            kept_recorded = self._recorded()
        except OSError as error:
            logger.warning(
                "Skipping unnamed sighting cleanup; cannot read recordings: %s",
                error,
            )
            return []
        return [
            folder.name
            for folder in folders
            if not folder.name.startswith(".")
            and folder.name not in known.names
            and folder.name not in excluded
            and folder.name not in held
            and folder.name not in kept_recorded
            and folder.is_dir()
        ]

    def tidy(self) -> None:
        """Remove discarded sightings, plus unnamed sightings that are no longer
        held live or referenced by a saved recording once `GRACE` has passed."""
        with self._lock:
            known = self._refresh()
            sweep_unnamed = monotonic() - self._started >= GRACE
            try:
                removed = [
                    sighting
                    for sighting in known.discarded
                    if (self.sightings / sighting).is_dir()
                ]
                if sweep_unnamed:
                    removed.extend(self._expired_unnamed(known, set(removed)))
                for sighting in removed:
                    self._remove(sighting)
                if removed:
                    # A person may have taken a provider's name off one of them.
                    provided = self._provided_names()
                    gone = [sighting for sighting in removed if sighting in provided]
                    for sighting in gone:
                        del provided[sighting]
                    if gone:
                        self._keep_provided(provided)
            except (OSError, ValidationError) as error:
                raise IdentificationUnavailable(
                    f"Cannot clean up sightings: {error}"
                ) from error

    def _keep_provided(self, provided: Mapping[str, Given]) -> None:
        _write_json(
            self.directory / "provided.json",
            ProvidedFile(names=dict(provided)).model_dump_json(),
        )

    def findings(self) -> dict[str, dict[str, Finding]]:
        """Per camera source and place, what was kept of finding its exit."""
        try:
            content = (self.directory / "exits.json").read_bytes()
        except FileNotFoundError:
            return {}
        try:
            return ExitsFile.model_validate_json(content).exits
        except ValidationError:
            logger.warning(
                "What was kept of where places let their individuals out is "
                "not understood; finding it again"
            )
            return {}

    def keep_finding(self, source: str, place: str, finding: Finding) -> None:
        """Keep what is counted to find a place's exit on a camera, and the
        exit once found: for the next run, and for the web application to
        show. Only this place's is written, over the file as it is now: a
        person may have had another's taken out to have it found again."""
        try:
            exits = self.findings()
            exits.setdefault(source, {})[place] = finding
            _write_json(
                self.directory / "exits.json",
                ExitsFile(exits=exits).model_dump_json(),
            )
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep where a place lets its individuals out: {error}"
            ) from error

    def floors(self) -> dict[str, dict[str, Floor]]:
        """Read all camera pairs once at startup or before updating the snapshot."""
        try:
            content = (self.directory / "floors.json").read_bytes()
            return FloorsFile.model_validate_json(content).floors
        except FileNotFoundError:
            return {}
        except ValidationError:
            logger.warning("Cannot read floors.json, learning camera overlap again")
            return {}
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot read camera overlaps: {error}"
            ) from error

    def keep_floors(self, changes: Sequence[tuple[str, str, Floor]]) -> None:
        """Merge a detector's changed pairs in one atomic write on the register thread."""
        floors = self.floors()
        for first, second, floor in changes:
            floors.setdefault(first, {})[second] = floor
        try:
            _write_json(
                self.directory / "floors.json",
                FloorsFile(floors=floors).model_dump_json(),
            )
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot save camera overlaps: {error}"
            ) from error

    def keep_tallies(self, source: str, tallies: Mapping[str, tuple[int, int]]) -> None:
        """Write for the web application how many individuals each place on a
        camera let out and how many of them got the name, so a person sees
        whether the place is marked at the right spot."""
        self._tallies[source] = {
            place: Tally(left=left, named=named)
            for place, (left, named) in tallies.items()
        }
        try:
            # The first tally comes before the first sighting makes the folder.
            _write_json(
                self.directory / "places.json",
                PlacesFile(places=self._tallies).model_dump_json(),
            )
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep how a place's naming goes: {error}"
            ) from error

    def alike(self, pictures: Sequence[Image]) -> NDArray[np.float32]:
        """How the likeness model sees pictures that are grey outside their
        outline, a few at a time, so a long visit takes no more memory than a
        short one."""
        return np.concatenate(
            [
                self.likeness.embed(
                    [padded(picture) for picture in pictures[start : start + BATCH]]
                )
                for start in range(0, len(pictures), BATCH)
            ]
        )

    def same(self, pictures: Sequence[Image]) -> NDArray[np.float32]:
        """How such pictures are seen by the model that says whether two show
        one individual: the one that recognises, and without it the likeness
        model."""
        if self.model is None:
            return self.alike(pictures)
        return np.concatenate(
            [
                self.model.embed(pictures[start : start + BATCH])
                for start in range(0, len(pictures), BATCH)
            ]
        )

    def _load_likeness_vectors(
        self, sighting: str, folder: Path, record: SightingRecord, likeness_key: str
    ) -> NDArray[np.float32] | None:
        stored = folder / f"likeness-{likeness_key}.npy"
        vectors: NDArray[np.float32] | None = None
        if stored.exists():
            try:
                vectors = np.load(stored).astype(np.float32)
            except (OSError, ValueError, EOFError):
                logger.warning(
                    "Rebuilding unreadable likeness pictures of sighting %s", sighting
                )
        if vectors is None:
            vectors = self.alike(model_pictures(folder, record)).astype(np.float32)
            _save_npy(stored, vectors)
        if vectors.ndim != 2 or not len(vectors):
            return None
        usable = usable_rows(vectors)
        if not usable.all():
            logger.warning(
                "Ignoring %d unusable likeness embedding(s) of sighting %s",
                int((~usable).sum()),
                sighting,
            )
        return vectors[usable] if usable.any() else None

    def alike_of(self, sighting: str) -> NDArray[np.float32] | None:
        """A saved sighting's pictures as the likeness model sees them, which
        is kept beside the sighting once seen; None once the sighting is
        gone. On the register's thread."""
        likeness_key = self.likeness.key
        with self._lock:
            cached = self._cached_likeness.get(sighting)
            if cached is not None and cached[0] == likeness_key:
                return cached[1]
            record = self._records.get(sighting)
        folder = self.sightings / sighting
        if record is None:
            try:
                record = SightingRecord.model_validate_json(
                    (folder / "sighting.json").read_bytes()
                )
            except FileNotFoundError:
                return None
        result = self._load_likeness_vectors(sighting, folder, record, likeness_key)
        with self._lock:
            if sighting in self._known.names:
                self._cached_likeness[sighting] = (likeness_key, result)
        return result

    def kept_of(
        self, name: str, monochrome: bool | None = None
    ) -> list[NDArray[np.float32]]:
        """Every picture kept under a name as the likeness model sees it, per
        sighting, skipping quarantined sightings and optionally restricting to
        one colour or monochrome modality."""
        with self._lock:
            known = self._refresh()
            named: list[str] = []
            for sighting_id, called in known.names.items():
                if called != name or sighting_id in known.quarantined:
                    continue
                if monochrome is not None:
                    record = self._record(sighting_id)
                    if (
                        record is None
                        or self._is_monochrome_record(record) != monochrome
                    ):
                        continue
                named.append(sighting_id)
        seen = (self.alike_of(sighting) for sighting in named)
        return [vectors for vectors in seen if vectors is not None]

    def vectors_of(self, name: str, monochrome: bool) -> list[NDArray[np.float32]]:
        """Usable recognition embeddings already kept under `name` in the same
        colour or monochrome modality, skipping quarantined sightings."""
        model = self.model
        if model is None:
            return []
        with self._lock:
            known = self._refresh()
            result: list[NDArray[np.float32]] = []
            for sighting_id, called in known.names.items():
                if called != name or sighting_id in known.quarantined:
                    continue
                record = self._record(sighting_id)
                if record is None or self._is_monochrome_record(record) != monochrome:
                    continue
                vectors = self._vectors(model, self.sightings / sighting_id, record)
                usable = usable_rows(vectors)
                if usable.any():
                    result.append(vectors[usable])
            return result

    def provide(self, sighting: str, given: Given) -> None:
        """Give a saved sighting the name its track had."""
        with self._lock:
            try:
                provided = self._provided_names()
                provided[sighting] = given
                self._keep_provided(provided)
            except OSError as error:
                raise IdentificationUnavailable(
                    f"Cannot keep a track's name: {error}"
                ) from error
            self._richer += 1

    def keep_seen(
        self,
        cam: str,
        threshold: float | None,
        camera_seen: CameraSeen,
        known_names: Collection[str],
        suspects: Sequence[SuspectSighting] = (),
        quarantined: Collection[str] = (),
        gray: GraySeen | None = None,
    ) -> None:
        """Write for the web application which recognised individuals are on
        each camera now, where each named individual was last seen, and any
        suspect provider-named sightings awaiting review."""
        path = self.directory / "seen.json"
        if self._seen is None:
            try:
                self._seen = SeenFile.model_validate_json(path.read_bytes())
            except (FileNotFoundError, OSError, ValidationError):
                self._seen = SeenFile()
        self._seen.threshold = threshold
        self._seen.gray = gray
        existing_cam = self._seen.cameras.get(cam)
        if existing_cam is None or (
            datetime.fromisoformat(camera_seen.updated)
            >= datetime.fromisoformat(existing_cam.updated)
        ):
            self._seen.cameras[cam] = camera_seen
        self._seen.suspects = list(suspects)
        self._seen.quarantined = sorted(set(quarantined))
        for ind in camera_seen.individuals:
            previous = self._seen.last.get(ind.name)
            if previous is None or ind.seen >= previous.seen:
                self._seen.last[ind.name] = LastSeen(
                    camera=cam, seen=ind.seen, sighting=ind.sighting
                )
        active = {
            ind.name
            for snapshot in self._seen.cameras.values()
            for ind in snapshot.individuals
        }
        valid = set(known_names) | active
        self._seen.last = {
            name: entry for name, entry in self._seen.last.items() if name in valid
        }
        try:
            _write_json(path, self._seen.model_dump_json())
        except OSError as error:
            raise IdentificationUnavailable(
                f"Cannot keep which individuals are seen: {error}"
            ) from error

    def _person_names(self) -> set[str]:
        try:
            content = (self.directory / "names.json").read_bytes()
        except FileNotFoundError:
            return set()
        return set(NamesFile.model_validate_json(content).names)

    def discard_provided(self, sightings: Collection[str]) -> None:
        """Remove cancelled provider-named sightings (such as repeated refusal
        stubs) unless a person has since named them."""
        if not sightings:
            return
        with self._lock:
            try:
                person = self._person_names()
                provided = self._provided_names()
                drop = [
                    sighting
                    for sighting in sightings
                    if sighting in provided and sighting not in person
                ]
                if not drop:
                    return
                for sighting in drop:
                    del provided[sighting]
                    if (self.sightings / sighting).is_dir():
                        self._remove(sighting)
                self._keep_provided(provided)
            except (OSError, ValidationError) as error:
                raise IdentificationUnavailable(
                    f"Cannot remove cancelled sightings: {error}"
                ) from error
            self._richer += 1

    def mark_confirmed(self, sightings: Collection[str]) -> None:
        """Mark already-saved provider-side sightings as confirmed-only so they
        do not ask in calibration once their independent provider naming is
        withdrawn."""
        if not sightings:
            return
        with self._lock:
            provided = self._provided_names()
            changed = False
            for sighting in sightings:
                entry = provided.get(sighting)
                if entry is not None and not entry.confirmed:
                    provided[sighting] = entry.model_copy(update={"confirmed": True})
                    changed = True
            if not changed:
                return
            try:
                self._keep_provided(provided)
            except OSError as error:
                raise IdentificationUnavailable(
                    f"Cannot mark confirmed sightings: {error}"
                ) from error
            self._richer += 1

    def unname(self, sightings: Collection[str]) -> None:
        """Take off the names these sightings were kept under."""
        with self._lock:
            provided = self._provided_names()
            named = [sighting for sighting in sightings if sighting in provided]
            if not named:
                return
            for sighting in named:
                del provided[sighting]
            try:
                self._keep_provided(provided)
            except OSError as error:
                raise IdentificationUnavailable(
                    f"Cannot take a track's name off: {error}"
                ) from error
            self._richer += 1
            self.hold(named)

    def save(
        self,
        record: SightingRecord,
        images: Sequence[Image],
        vectors: NDArray[np.float32],
        given: Given | None = None,
    ) -> None:
        """Publish a sighting's folder whole, so readers never see it half
        written; with the name its track had, if it had one. Without a model
        there are no embeddings to keep."""
        model = self.model
        staging = self.sightings / ".pending"
        try:
            staging.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix="sighting-", dir=staging
            ) as pending:
                folder = Path(pending)
                for index, image in enumerate(images, start=1):
                    (folder / f"crop-{index}.jpg").write_bytes(encode_jpeg(image, 90))
                if model is not None:
                    np.save(folder / f"vectors-{model.key}.npy", vectors)
                (folder / "sighting.json").write_text(
                    record.model_dump_json(), encoding="utf-8"
                )
                self.hold((record.id,))
                for wait in (*REFUSED, None):
                    try:
                        folder.rename(self.sightings / record.id)
                        break
                    except PermissionError:
                        if wait is None:
                            raise
                        sleep(wait)
        except (OSError, MediaError) as error:
            with self._tidying:
                self._held.pop(record.id, None)
            raise IdentificationUnavailable(f"Cannot save sighting: {error}") from error
        if given is not None:
            self.provide(record.id, given)

    def keep_later(self, sighting: str, vectors: NDArray[np.float32]) -> None:
        """Replace the embeddings of a sighting's later pictures; a sighting
        removed meanwhile keeps nothing."""
        if self.model is None:
            return
        stored = self.sightings / sighting / f"later-{self.model.key}.npy"
        pending = stored.with_suffix(f".{uuid4().hex}.tmp")
        try:
            with pending.open("wb") as file:
                np.save(file, vectors.astype(np.float16))
            pending.replace(stored)
        except FileNotFoundError:
            return
        except OSError as error:
            pending.unlink(missing_ok=True)
            raise IdentificationUnavailable(
                f"Cannot save a sighting's later pictures: {error}"
            ) from error
        with self._lock:
            if sighting in self._known.names:
                self._later[sighting] = vectors
                self._cache_rev += 1
                self._later_rev[sighting] = self._cache_rev
                self._richer += 1
            else:
                self._later.pop(sighting, None)

    def keep_readings(self, sighting: str, readings: Mapping[str, Readings]) -> None:
        """Replace what the readers read for a sighting; a sighting removed
        meanwhile keeps nothing."""
        folder = self.sightings / sighting
        records, files = {}, {}
        for reader, read in readings.items():
            records[reader], pictures = read.record(reader)
            files |= {
                name: encode_jpeg(picture, 90) for name, picture in pictures.items()
            }
        files["reads.json"] = ReadsRecord(readers=records).model_dump_json().encode()
        pending = folder / f"reads.{uuid4().hex}.tmp"
        try:
            # The record last, so it never names a picture that is not there.
            for name, content in files.items():
                pending.write_bytes(content)
                pending.replace(folder / name)
        except FileNotFoundError:
            return
        except OSError as error:
            pending.unlink(missing_ok=True)
            raise IdentificationUnavailable(
                f"Cannot save what was read for a sighting: {error}"
            ) from error

    def submit[T](self, job: Callable[[], T]) -> Future[T]:
        """Run work on the register's thread, after the work submitted before it."""
        return self._work.submit(job)

    def _tidy_in_background(self) -> None:
        try:
            self.tidy()
        except IdentificationUnavailable as error:
            logger.error("Cleaning up sightings failed: %s", error)

    def tidy_soon(self) -> None:
        """Schedule sighting cleanup on the register's thread at most every
        `TIDY_INTERVAL` seconds after `GRACE`, or right away when sightings
        were discarded; cheap enough to call for every observation."""
        now = monotonic()
        with self._tidying:
            if not self._dirty and (
                now - self._started < GRACE or now - self._tidied < TIDY_INTERVAL
            ):
                return
            self._dirty = False
            self._tidied = now
        self._work.submit(self._tidy_in_background)

    def flush(self) -> None:
        """Wait for the sightings being saved, the thresholds and the names
        being read, then clean up due sightings."""
        # Wait four rounds so save -> carry-over -> optional rival retry ->
        # coalesced seen.json refresh all complete before flush returns.
        for _ in range(4):
            self._work.submit(lambda: None).result()
        self._thresholds.submit(lambda: None).result()
        self._reading.submit(lambda: None).result()
        # Drain any `provide`/`rename` jobs submitted by finished reader tasks.
        self._work.submit(lambda: None).result()
        with self._tidying:
            self._dirty = False
            self._tidied = monotonic()
        self.tidy()
        self._galleries.submit(lambda: None).result()
        self._thresholds.submit(lambda: None).result()

    def close(self) -> None:
        self._closing.set()
        try:
            self.flush()
        except IdentificationUnavailable as error:
            logger.error("Cleaning up sightings failed: %s", error)
        finally:
            self._work.shutdown()
            self._galleries.shutdown()
            self._thresholds.shutdown()
            self._reading.shutdown()


def reporting(what: str) -> Callable[[Future], None]:
    def report(future: Future) -> None:
        error = future.exception()
        if isinstance(error, IdentificationUnavailable):
            logger.error("%s failed: %s", what, error)
        elif error is not None:
            logger.error("%s failed", what, exc_info=error)

    return report


report_failure = reporting("Saving a sighting")
_report_reading_failure = reporting("Reading a name")
_report_threshold_failure = reporting("Setting the naming threshold")
_report_passage_failure = reporting("Logging a passage")
