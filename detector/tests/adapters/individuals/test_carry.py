"""Tests for live-only place-persistence identity carry-over."""

import json
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np

from aidetector.adapters.individuals import tracking as tracking_module
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.records import (
    Given,
    SightingRecord,
)
from aidetector.adapters.individuals.tracking import (
    TrackIdentifier,
)
from aidetector.domain.models import DetectionEvent
from tests.adapters.individuals.helpers import (
    COATS,
    DEPARTURE,
    SOURCE,
    TURNED,
    _observe_span,
    _seed_high_threshold,
    _write_names,
    observation,
    register_of,
)


def _give(identifier, track_id, given_name, at, *, by="agrigate"):
    with identifier._lock:
        track = identifier._tracks[SOURCE][track_id]
        identifier._name(SOURCE, track, Given(name=given_name, by=by), at)
        track.leaving = None


def _seen_names(register) -> list[str]:
    seen = json.loads((register.directory / "seen.json").read_text(encoding="utf-8"))
    cam_seen = next(iter(seen["cameras"].values()))
    return [entry["name"] for entry in cam_seen["individuals"]]


def test_carry_over_keeps_given_name_live_only_without_provided_visit_or_events(
    tmp_path,
):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    _give(identifier, 1, "412", start)
    register.flush()

    # Track 2 appears 8s later in the same mid-frame spot with a similar coat.
    _observe_span(identifier, start, range(13, 19), [(2, TURNED, (104, 82, 164, 142))])
    register.flush()

    ind2 = identifier.identity(SOURCE, 2)
    assert ind2 is not None and ind2.name == "412" and ind2.recognised
    assert ind2.sighting not in register.known().provided
    assert _seen_names(register) == ["412"]

    # Delivered events must NEVER receive live-only carried names.
    ev_obs = tuple(
        replace(
            observation(1, 0, [(2, TURNED, (104, 82, 164, 142))]),
            date=start + timedelta(seconds=s),
        )
        for s in range(16, 19)
    )
    delivered = identifier.identify(DetectionEvent(SOURCE, ev_obs), "e" * 32)
    assert len(delivered) == 1 and delivered[0].name is None
    register.close()


def test_carry_over_follows_model_match_and_later_vectors(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Track 1 is model-recognised as "412"; Track 2 carries it at ~0.642 cosine.
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    register.flush()
    assert identifier.identity(SOURCE, 1).name == "412"  # type: ignore[union-attr]
    _observe_span(
        identifier, start, range(10, 16), [(2, (0, 160, 255), (103, 82, 163, 142))]
    )
    register.flush()
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]

    # Carry also matches through `old.later` vectors when the cow turned after settling.
    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(5, "87", spot)])
    _give(identifier, 5, "412", cursor)
    _observe_span(identifier, cursor, [8], [(5, "412", spot)])
    register.flush()
    _observe_span(identifier, cursor, range(12, 18), [(6, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 6).name == "412"  # type: ignore[union-attr]
    register.close()


def test_carry_over_enforces_gates(tmp_path):
    class SilentRobot:
        name = "agrigate"

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return []

    register = register_of(tmp_path)
    _seed_high_threshold(register)
    exit_place = ProviderPlace("Robot 1", SilentRobot(), DEPARTURE, exit=(0.80, 0.50))
    identifier = TrackIdentifier(register, {SOURCE: [exit_place]})
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Rejection gates (each new track genuinely settles and is saved):
    # - too far box (200, 150, 260, 210) stays well outside exit (256, 120)
    # - modality mismatch uses near-grey colour (118, 120, 125) vs mono (~0.99 cosine)
    edge_box = (0, 80, 60, 140)
    exit_box = (230, 90, 290, 150)
    cases = [
        (10, 11, 10, "412", (0, 180, 255), spot, spot, 6, False),  # ~0.554 < 0.60
        (20, 21, 10, "412", TURNED, spot, (200, 150, 260, 210), 6, False),  # too far
        (30, 31, 45, "412", TURNED, spot, spot, 6, False),  # gap > 30s
        (40, 41, 10, "412", TURNED, (10, 80, 70, 140), edge_box, 17, False),  # new edge
        (50, 51, 10, "412", TURNED, exit_box, exit_box, 6, False),  # exit birth
        (60, 61, 10, (118, 120, 125), (120, 120, 120), spot, spot, 6, True),  # modality
    ]
    cursor = start
    for old_id, new_id, gap, old_coat, new_coat, old_box, new_box, span, mono in cases:
        _observe_span(identifier, cursor, range(0, 6), [(old_id, old_coat, old_box)])
        _give(identifier, old_id, "412", cursor)
        register.flush()
        _observe_span(
            identifier,
            cursor,
            range(5 + gap, 5 + gap + span),
            [(new_id, new_coat, new_box)],
            mono=mono,
        )
        register.flush()
        ind = identifier.identity(SOURCE, new_id)
        assert ind is not None, f"track {new_id} did not save"
        assert ind.name is None, f"gate failed for {new_id}"
        cursor += timedelta(minutes=2)

    # Finding 3: vanished track whose LAST box touched the frame edge must not carry.
    _observe_span(identifier, cursor, range(0, 5), [(65, "412", (40, 80, 100, 140))])
    _give(identifier, 65, "412", cursor)
    _observe_span(identifier, cursor, [5], [(65, "412", edge_box)])
    register.flush()
    _observe_span(identifier, cursor, range(10, 16), [(66, TURNED, (10, 80, 70, 140))])
    register.flush()
    assert identifier.identity(SOURCE, 66).name is None  # type: ignore[union-attr]

    # Overlapping (`beside`) and active-elsewhere tracks must not carry.
    cursor += timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(70, "412", spot)])
    _give(identifier, 70, "412", cursor)
    register.flush()
    _observe_span(
        identifier, cursor, [6], [(70, "412", spot), (71, TURNED, (104, 82, 164, 142))]
    )
    _observe_span(identifier, cursor, range(7, 13), [(71, TURNED, (104, 82, 164, 142))])
    register.flush()
    assert identifier.identity(SOURCE, 71).name is None  # type: ignore[union-attr]

    # Active-elsewhere gate WITHOUT co-occurrence (`72` is never in `75.beside`,
    # observed between `75`'s frames at t=9 so 72.last >= 75.first).
    cursor += timedelta(minutes=2)
    _observe_span(
        identifier,
        cursor,
        range(0, 6),
        [(74, "412", spot), (72, "412", (200, 150, 260, 210))],
    )
    _give(identifier, 74, "412", cursor)
    _give(identifier, 72, "412", cursor)
    register.flush()
    _observe_span(identifier, cursor, [8], [(75, TURNED, spot)])
    _observe_span(identifier, cursor, [9], [(72, "412", (200, 150, 260, 210))])
    _observe_span(identifier, cursor, range(10, 15), [(75, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 75).name is None  # type: ignore[union-attr]
    register.close()


def test_carry_over_margin_guards_named_and_unnamed_competitors(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    coat_a, coat_b = (0, 0, 255), (0, 140, 255)

    # Similarity beats distance when both candidates clear 0.60 (0.98 vs 0.84, margin 0.145).
    _observe_span(identifier, start, range(0, 6), [(1, coat_a, (102, 80, 162, 140))])
    _give(identifier, 1, "412", start)
    _observe_span(identifier, start, range(6, 12), [(2, coat_b, (106, 80, 166, 140))])
    _give(identifier, 2, "233", start + timedelta(seconds=6))
    register.flush()
    _observe_span(
        identifier, start, range(14, 20), [(3, (0, 110, 255), (100, 80, 160, 140))]
    )
    register.flush()
    assert identifier.identity(SOURCE, 3).name == "233"  # type: ignore[union-attr]

    # Ambiguous coat between two named vanished tracks (0.922 vs 0.936 -> margin 0.014).
    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(10, coat_a, (100, 80, 160, 140))])
    _give(identifier, 10, "412", cursor)
    _observe_span(identifier, cursor, range(6, 12), [(11, coat_b, (104, 80, 164, 140))])
    _give(identifier, 11, "233", cursor + timedelta(seconds=6))
    register.flush()
    _observe_span(
        identifier, cursor, range(14, 20), [(12, (0, 80, 255), (102, 80, 162, 140))]
    )
    register.flush()
    assert identifier.identity(SOURCE, 12).name is None  # type: ignore[union-attr]

    # Unnamed vanished neighbour (non-overlapping so both tracks genuinely save):
    # - (0, 110, 255): unnamed wins (0.984 > 0.838) -> None
    # - (0,  60, 255): named wins (0.960 > 0.891) but margin 0.069 < 0.10 -> None
    # - (0,  40, 255): named wins with clear margin (0.984 vs 0.838, +0.145) -> "412"
    cursor = start + timedelta(minutes=4)
    for idx, (query_coat, expected) in enumerate(
        (((0, 110, 255), None), ((0, 60, 255), None), ((0, 40, 255), "412"))
    ):
        named_id, unnamed_id, new_id = 20 + idx * 3, 21 + idx * 3, 22 + idx * 3
        _observe_span(
            identifier,
            cursor,
            range(0, 6),
            [
                (named_id, coat_a, (60, 80, 120, 140)),
                (unnamed_id, coat_b, (126, 80, 186, 140)),
            ],
        )
        _give(identifier, named_id, "412", cursor)
        register.flush()
        assert identifier.identity(SOURCE, named_id) is not None
        assert identifier.identity(SOURCE, unnamed_id) is not None
        _observe_span(
            identifier, cursor, range(8, 14), [(new_id, query_coat, (93, 80, 153, 140))]
        )
        register.flush()
        assert identifier.identity(SOURCE, new_id).name == expected  # type: ignore[union-attr]
        cursor += timedelta(minutes=2)
    register.close()


def test_carry_over_handles_simultaneous_staggered_and_tiny_rivals(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    coat_a, coat_b = (0, 0, 255), (0, 140, 255)

    # Same-frame rivals: look-alike listed first (0.73) must not steal from real cow (1.0).
    _observe_span(identifier, start, range(0, 6), [(1, coat_a, (131, 80, 191, 140))])
    _give(identifier, 1, "412", start)
    register.flush()
    _observe_span(
        identifier,
        start,
        range(8, 14),
        [(2, coat_b, (100, 80, 160, 140)), (3, coat_a, (162, 80, 222, 140))],
    )
    register.flush()
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 3).name == "412"  # type: ignore[union-attr]

    # Staggered rivals (flushed per frame so track 11 settles while 12 and 13
    # are still unsaved, genuinely exercising wake-up across two retries).
    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(10, coat_a, (130, 90, 190, 150))])
    _give(identifier, 10, "412", cursor)
    register.flush()
    b1, b2, b3 = (135, 122, 185, 172), (108, 68, 158, 118), (162, 68, 212, 118)
    for sec in range(8, 16):
        cows = [(11, coat_a, b1)]
        if sec >= 9:
            cows.append((12, coat_b, b2))
        if sec >= 10:
            cows.append((13, coat_b, b3))
        _observe_span(identifier, cursor, [sec], cows)
        register.flush()
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 12).name is None  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 13).name is None  # type: ignore[union-attr]

    # Tiny (< SIDE_MIN) co-occurring box within CARRY_DISTANCE_MAX (0.035 diag)
    # must not block carry either while fresh or after PARTIAL (sighting=None).
    cursor = start + timedelta(minutes=4)
    _observe_span(identifier, cursor, range(0, 6), [(20, coat_a, (131, 80, 191, 140))])
    _give(identifier, 20, "412", cursor)
    register.flush()
    tiny_box = (140, 100, 160, 120)
    for sec in range(8, 14):
        _observe_span(
            identifier,
            cursor,
            [sec],
            [(21, coat_a, (162, 80, 222, 140)), (22, coat_b, tiny_box)],
        )
        register.flush()
    assert identifier.identity(SOURCE, 21).name == "412"  # type: ignore[union-attr]

    cursor = start + timedelta(minutes=6)
    _observe_span(identifier, cursor, range(0, 6), [(30, coat_a, (131, 80, 191, 140))])
    _give(identifier, 30, "412", cursor)
    register.flush()
    # Tiny box 32 runs past PARTIAL (15s) so its sighting completes with None.
    _observe_span(identifier, cursor, range(7, 24), [(32, coat_b, tiny_box)])
    register.flush()
    for sec in range(24, 30):
        _observe_span(
            identifier,
            cursor,
            [sec],
            [(31, coat_a, (162, 80, 222, 140)), (32, coat_b, tiny_box)],
        )
        register.flush()
    assert identifier.identity(SOURCE, 31).name == "412"  # type: ignore[union-attr]
    register.close()


def test_carry_over_survives_unrelated_names_reload_for_model_and_multihop(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Model-derived carry (1 -> 2) and 2-hop given carry (10 -> 11 -> 12).
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    register.flush()
    _observe_span(identifier, start, range(10, 16), [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]

    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(10, "412", spot)])
    _give(identifier, 10, "412", cursor)
    register.flush()
    _observe_span(identifier, cursor, range(10, 16), [(11, TURNED, spot)])
    register.flush()
    _observe_span(identifier, cursor, range(20, 26), [(12, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 12).name == "412"  # type: ignore[union-attr]

    # Trigger an unrelated Known reload (e.g. another sighting saved/named):
    # `_decided` runs `_name(track, None)` on tracks without a person name, and
    # must NOT wipe model-derived or multi-hop carries.
    patch = np.full((60, 60, 3), COATS["87"], np.uint8)
    assert register.model is not None
    register.save(
        SightingRecord(
            id="9" * 32,
            camera="a" * 12,
            label="cow",
            track=99,
            seen="2026-10-01T10:10:00",
            crops=1,
            monochrome=False,
        ),
        [patch],
        register.model.embed([patch]),
        Given(name="87", by="agrigate"),
    )
    with register._lock:
        register._known = replace(register._refresh(), threshold=0.95)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 12).name == "412"  # type: ignore[union-attr]
    register.close()


def test_carry_over_ignores_stale_cancelled_cache_and_superseded_or_beside_carried(
    tmp_path,
):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Stale cache after _cancel_provided right before track 2 saves.
    _observe_span(identifier, start, range(0, 6), [(1, TURNED, spot)])
    _give(identifier, 1, "412", start)
    register.flush()
    assert identifier.identity(SOURCE, 1).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(8, 12), [(2, TURNED, spot)])
    with identifier._lock:
        identifier._cancel_provided(SOURCE, identifier._tracks[SOURCE], 1, "agrigate")
    _observe_span(identifier, start, [13], [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]

    # Suppressed carry: track 21's carry is suppressed by beside track 22 -> must not propagate.
    cursor = start + timedelta(minutes=2)
    _observe_span(identifier, cursor, range(0, 6), [(20, "412", spot)])
    _give(identifier, 20, "412", cursor)
    register.flush()
    _observe_span(identifier, cursor, range(8, 14), [(21, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 21).name == "412"  # type: ignore[union-attr]
    _observe_span(
        identifier,
        cursor,
        range(14, 16),
        [(21, TURNED, spot), (22, "412", (200, 150, 260, 210))],
    )
    _give(identifier, 22, "412", cursor + timedelta(seconds=14))
    register.flush()
    assert identifier.identity(SOURCE, 21).name is None  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(18, 24), [(23, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 23).name is None  # type: ignore[union-attr]

    # Superseded carry: track 11 carries "412" first, then a new sighting for
    # "233" lets the model recognise track 11 as "233" (above 0.45); track 12
    # (0.356 model score, below 0.45) must carry "233", NOT the superseded "412".
    cursor = start + timedelta(minutes=4)
    _observe_span(identifier, cursor, range(0, 6), [(10, "412", spot)])
    _give(identifier, 10, "412", cursor)
    register.flush()
    _observe_span(identifier, cursor, range(8, 14), [(11, (0, 140, 255), spot)])
    register.flush()
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    patch_140 = np.full((60, 60, 3), (0, 140, 255), np.uint8)
    assert register.model is not None
    register.save(
        SightingRecord(
            id="3" * 32,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T10:05:00",
            crops=1,
            monochrome=False,
        ),
        [patch_140],
        register.model.embed([patch_140]),
        Given(name="233", by="person"),
    )
    with register._lock:
        register._known = replace(register._refresh(), threshold=0.45)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 11).name == "233"  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(16, 22), [(12, (0, 100, 255), spot)])
    register.flush()
    assert identifier.identity(SOURCE, 12).name == "233"  # type: ignore[union-attr]
    # Verify track 12's "233" came from carry (not model) by checking event delivery.
    ev = DetectionEvent(
        SOURCE,
        tuple(
            replace(
                observation(1, 0, [(12, (0, 100, 255), spot)]),
                date=cursor + timedelta(seconds=s),
            )
            for s in range(19, 22)
        ),
    )
    assert identifier.identify(ev, "d" * 32)[0].name is None
    register.close()


def test_carry_over_handles_confirm_cancel_and_hop_cap(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Confirming a model-derived origin in names.json preserves downstream carry
    # even if `identity()` first sees a stale `Known`, upgrades `from_given` so
    # it survives threshold=None, and tracks `origin_sighting` after forgetting.
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    register.flush()
    ind1 = identifier.identity(SOURCE, 1)
    assert ind1 is not None and ind1.name == "412"
    _observe_span(identifier, start, range(10, 16), [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    _write_names(register, {ind1.sighting: "412"})
    register.known()  # refreshes register.latest ahead of identifier._known
    identifier.identity(SOURCE, 2)  # must NOT eagerly clear on stale Known!
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    with register._lock:
        register._known = replace(register._known, threshold=None)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(20, 621, 8), [(2, TURNED, spot)])
    register.flush()
    _write_names(register, {}, unnamed=[ind1.sighting])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]

    # Hop cap (hops 1..4 pass, hop 5 blocked) + rename/cancel clears downstream chain.
    cursor = start + timedelta(minutes=15)
    _observe_span(identifier, cursor, range(0, 6), [(10, "412", spot)])
    _give(identifier, 10, "412", cursor)
    register.flush()
    t = 10
    for tid in range(11, 16):
        _observe_span(identifier, cursor, range(t, t + 6), [(tid, TURNED, spot)])
        register.flush()
        t += 10
    for tid in range(11, 15):
        assert identifier.identity(SOURCE, tid).name == "412"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 15).name is None  # type: ignore[union-attr]
    _give(identifier, 12, "233", cursor + timedelta(seconds=60), by="agrigate")
    assert identifier.identity(SOURCE, 13).name is None  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 14).name is None  # type: ignore[union-attr]
    with identifier._lock:
        identifier._cancel_provided(SOURCE, identifier._tracks[SOURCE], 10, "agrigate")
    assert identifier.identity(SOURCE, 11).name is None  # type: ignore[union-attr]
    register.close()


def test_carry_over_drops_on_chain_step_model_mismatch(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Intermediate track 21 matches "233" while track 22 stays unnamed by the
    # model -> track 22 must drop its carried "412".
    _observe_span(identifier, start, range(0, 6), [(20, "412", spot)])
    _give(identifier, 20, "412", start)
    register.flush()
    _observe_span(identifier, start, range(8, 14), [(21, (0, 140, 255), spot)])
    register.flush()
    _observe_span(identifier, start, range(16, 22), [(22, (0, 100, 255), spot)])
    register.flush()
    assert identifier.identity(SOURCE, 22).name == "412"  # type: ignore[union-attr]
    patch_140 = np.full((60, 60, 3), (0, 140, 255), np.uint8)
    assert register.model is not None
    register.save(
        SightingRecord(
            id="4" * 32,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T10:05:00",
            crops=1,
            monochrome=False,
        ),
        [patch_140],
        register.model.embed([patch_140]),
        Given(name="233", by="person"),
    )
    with register._lock:
        register._known = replace(register._refresh(), threshold=0.45)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 21).name == "233"  # type: ignore[union-attr]
    assert identifier.identity(SOURCE, 22).name is None  # type: ignore[union-attr]
    register.close()


def test_carry_over_retraction_never_revives_after_forgetting(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Finding 1: model-derived carry retracted when threshold drops to None must
    # stay cleared even after the origin is forgotten (>600s).
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    register.flush()
    assert identifier.identity(SOURCE, 1).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(10, 16), [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    with register._lock:
        register._known = replace(register._known, threshold=None)
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]
    # Advance past FORGOTTEN (600s) keeping track 2 alive so track 1 is forgotten.
    _observe_span(identifier, start, range(20, 621, 8), [(2, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]

    # A valid model-derived carry survives forgetting while the name stays known,
    # and drops once that name is removed from names.json.
    cursor = start + timedelta(minutes=15)
    with register._lock:
        register._known = replace(register._refresh(), threshold=0.95)
    identifier._looked = -tracking_module.LOOKING
    _observe_span(identifier, cursor, range(0, 6), [(5, "412", spot)])
    register.flush()
    assert identifier.identity(SOURCE, 5).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(10, 16), [(6, TURNED, spot)])
    register.flush()
    _observe_span(identifier, cursor, range(20, 621, 8), [(6, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 6).name == "412"  # type: ignore[union-attr]
    _write_names(register, {}, unnamed=["1" * 32])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 6).name is None  # type: ignore[union-attr]
    register.close()


def test_carry_over_tracks_origin_sighting_across_provider_and_person_overlap(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Provider names origin -> person confirms same name -> provider cancelled ->
    # origin forgotten -> person unnames -> carry MUST drop.
    _observe_span(identifier, start, range(0, 6), [(1, "412", spot)])
    _give(identifier, 1, "412", start)
    register.flush()
    sid1 = identifier.identity(SOURCE, 1).sighting  # type: ignore[union-attr]
    _observe_span(identifier, start, range(10, 16), [(2, TURNED, spot)])
    register.flush()
    _write_names(register, {sid1: "412"})
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name == "412"  # type: ignore[union-attr]
    with identifier._lock:
        identifier._cancel_provided(SOURCE, identifier._tracks[SOURCE], 1, "agrigate")
    _observe_span(identifier, start, range(20, 621, 8), [(2, TURNED, spot)])
    register.flush()
    _write_names(register, {}, unnamed=[sid1])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 2).name is None  # type: ignore[union-attr]

    # Person names origin -> provider adds same name -> person unnames -> carry STAYS.
    cursor = start + timedelta(minutes=15)
    _observe_span(identifier, cursor, range(0, 6), [(10, "412", spot)])
    register.flush()
    sid10 = identifier.identity(SOURCE, 10).sighting  # type: ignore[union-attr]
    _write_names(register, {sid10: "412"})
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 10).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(10, 16), [(11, TURNED, spot)])
    register.flush()
    _give(identifier, 10, "412", cursor + timedelta(seconds=16))
    _write_names(register, {}, unnamed=[sid10])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    register.close()


def test_carry_over_forgetting_tracks_person_unname_and_place_delete(tmp_path):
    register = register_of(tmp_path)
    _seed_high_threshold(register)
    identifier = TrackIdentifier(register)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (100, 80, 160, 140)

    # Finding 4a: person-named origin forgotten, then origin sighting moved to
    # `unnamed` while another sighting of "412" remains -> carry MUST drop.
    _observe_span(identifier, start, range(0, 6), [(10, "412", spot)])
    register.flush()
    sid10 = identifier.identity(SOURCE, 10).sighting  # type: ignore[union-attr]
    _write_names(register, {sid10: "412"})
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 10).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(10, 16), [(11, TURNED, spot)])
    register.flush()
    assert identifier.identity(SOURCE, 11).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, start, range(20, 621, 8), [(11, TURNED, spot)])
    register.flush()
    _write_names(register, {}, unnamed=[sid10])
    identifier._looked = -tracking_module.LOOKING
    assert "412" in register.known().names.values()
    assert identifier.identity(SOURCE, 11).name is None  # type: ignore[union-attr]

    # Finding 4b & seen.json: place-named origin keeps carry if its unrelated
    # unnamed initial sighting is discarded, and drops from both identity() and
    # seen.json once forgotten and "412" is deleted from names.json.
    cursor = start + timedelta(minutes=15)
    _observe_span(identifier, cursor, range(0, 6), [(20, "412", spot)])
    _give(identifier, 20, "412", cursor)
    register.flush()
    sid20 = identifier.identity(SOURCE, 20).sighting  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(10, 16), [(21, TURNED, spot)])
    register.flush()
    _write_names(register, {}, discarded=[sid20])
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 21).name == "412"  # type: ignore[union-attr]
    _observe_span(identifier, cursor, range(20, 621, 8), [(21, TURNED, spot)])
    register.flush()
    _write_names(register, {}, unnamed=["1" * 32], discarded=[sid20])
    _observe_span(identifier, cursor, [621], [(21, TURNED, spot)])
    register.flush()
    identifier._looked = -tracking_module.LOOKING
    assert identifier.identity(SOURCE, 21).name is None  # type: ignore[union-attr]
    assert "412" not in _seen_names(register)
    register.close()
