from dataclasses import replace

import numpy as np
import pytest

from aidetector.adapters.individuals.scoring import (
    OUTLIER_SURE_OWN_MAX,
    QUERY_CROPS_MAX,
    SESSIONS_MAX,
    Calibration,
    CalibrationAnswer,
    Gallery,
    NamedSighting,
    Outlier,
    _centre,
    _centred_l2,
    _sample_by_hash,
    _spare_emptied_strong,
    by_embedding,
    calibrate,
    decide_together,
    find_outliers,
    self_set_threshold,
    threshold_for,
    unset_threshold_summary,
)


def unit(*values):
    vector = np.asarray(values, np.float32)
    return vector / np.linalg.norm(vector)


def sighting(name, day, *vectors):
    return NamedSighting(
        f"{name} on day {day}", name, f"2026-10-{day:02d}", np.stack(vectors)
    )


def test_a_sighting_scores_highest_for_the_individual_with_the_nearest_pictures():
    gallery = Gallery.of(
        [
            sighting("412", 1, unit(1, 0, 0), unit(0.9, 0.1, 0)),
            sighting("233", 1, unit(0, 1, 0)),
        ]
    )
    scores = gallery.scores(np.stack([unit(1, 0.05, 0)]))
    assert gallery.names == ("233", "412")
    assert scores.argmax() == 1


def test_a_close_runner_up_lowers_the_best_score():
    alone = Gallery.of(
        [sighting("412", 1, unit(1, 0, 0)), sighting("9", 1, unit(0, 0, 1))]
    )
    look_alike = Gallery.of(
        [sighting("412", 1, unit(1, 0, 0)), sighting("9", 1, unit(1, 0.2, 0))]
    )
    query = np.stack([unit(1, 0.05, 0)])
    assert look_alike.scores(query).max() < alone.scores(query).max()


def test_once_an_individual_is_named_on_two_occasions_the_light_no_longer_decides():
    # Dimensions: the place's look, daylight, and one per individual.
    at_night_412 = sighting("412", 1, unit(3, -1, 1, 0, 0))
    by_day_233 = sighting("233", 2, unit(3, 1, 0, 1, 0))
    by_day_87 = sighting("87", 1, unit(3, 1, 0, 0, 1))
    at_night_87 = sighting("87", 2, unit(3, -1, 0, 0, 1))
    by_day_412 = np.stack([unit(3, 1, 1, 0, 0)])

    once = Gallery.of([at_night_412, by_day_233, by_day_87])
    twice = Gallery.of([at_night_412, by_day_233, by_day_87, at_night_87])

    assert once.names[once.scores(by_day_412).argmax()] != "412"
    assert twice.names[twice.scores(by_day_412).argmax()] == "412"


def test_an_individual_is_recognised_once_among_sightings_seen_together():
    # Similarities to 233, 412 and 87; the first two are seen together.
    rows = [
        np.asarray([0.2, 0.9, 0.1], np.float32),
        np.asarray([0.6, 0.7, 0.1], np.float32),
        np.asarray([0.6, 0.7, 0.1], np.float32),
    ]
    beside = [{1}, {0}, set()]

    surest, beside_it, alone = decide_together(rows, beside, [None] * 3, 0.35)

    assert surest.recognised and surest.scores.argmax() == 1
    assert surest.scores[1] == pytest.approx(0.9 - 0.65 * 0.2)
    # 412 stands beside it so 412 is vetoed without lifting 233's original margin.
    assert not beside_it.recognised
    assert beside_it.scores[1] == -np.inf
    assert beside_it.scores[0] == pytest.approx(0.6 - 0.65 * 0.7)
    # Alone, 412 and 233 are too close to call.
    assert not alone.recognised and alone.scores.argmax() == 1


def test_a_name_a_person_gave_stands_and_is_decided_first():
    rows = [
        np.asarray([0.2, 0.9], np.float32),
        np.asarray([0.1, 0.5], np.float32),
    ]

    sure, named = decide_together(rows, [{1}, {0}], [None, 1], 0.3)

    assert named.recognised and named.scores.argmax() == 1
    # The one a person named 412 stands beside it: 412 is vetoed and 233 stays at
    # its original full-gallery margin (-0.385) rather than getting inflated.
    assert not sure.recognised and sure.scores[1] == -np.inf
    assert sure.scores[0] == pytest.approx(0.2 - 0.65 * 0.9)

    # A given name differing from the model's argmax still stands, propagates the
    # given index (not argmax), and keeps unmasked diagnostic scores.
    peer, overridden = decide_together(
        [
            np.asarray([0.9, 0.2, 0.1], np.float32),
            np.asarray([0.1, 0.9, 0.1], np.float32),
        ],
        [{1}, {0}],
        [None, 0],
        None,
        blocked=[set(), {0}],
    )
    assert overridden.recognised and overridden.scores.argmax() == 1
    assert overridden.scores[0] == pytest.approx(0.1 - 0.65 * 0.9)
    assert not peer.recognised and peer.scores[0] == -np.inf


def test_threshold_is_the_lowest_score_whose_names_are_right_often_enough():
    scores = np.asarray([0.9, 0.8, 0.7, 0.6], np.float32)
    correct = np.asarray([True, True, False, True])
    assert threshold_for(scores, correct, 0.99) == pytest.approx(0.8)
    assert threshold_for(scores, correct, 0.7) == pytest.approx(0.6)
    assert threshold_for(scores, np.zeros(4, bool), 0.99) is None


def herd(days):
    colours = {"412": (1, 0, 0), "233": (0, 1, 0), "87": (0, 0, 1), "15": (1, 1, 0)}
    rng = np.random.default_rng(0)
    return [
        sighting(
            name,
            day,
            *(unit(*(np.asarray(colour) + rng.normal(0, 0.05, 3))) for _ in range(3)),
        )
        for day in days
        for name, colour in colours.items()
    ]


def test_the_threshold_needs_named_sightings_from_two_days():
    assert self_set_threshold(herd([1]), 0.99) is None
    threshold = self_set_threshold(herd([1, 2]), 0.99)
    assert threshold is not None
    # Withheld individuals stand in for strangers: a stranger's best score,
    # against the other individuals only, stays below the threshold.
    others = Gallery.of([s for s in herd([1, 2]) if s.name != "412"])
    assert others.scores(herd([3])[0].vectors).max() < threshold


def test_later_pictures_are_compared_against_but_never_asked_with():
    seen = NamedSighting(
        "seen",
        "412",
        "2026-10-01",
        np.stack([unit(1, 0, 0)]),
        np.stack([unit(0, 1, 0)]),
    )
    other = sighting("233", 1, unit(0, 0, 1))
    gallery = Gallery.of([seen, other])
    assert len(gallery.vectors) == 3
    # Her other side is recognised through a later picture.
    assert gallery.names[gallery.scores(np.stack([unit(0, 1, 0.1)])).argmax()] == "412"

    # A sighting asks with its own pictures only, as new tracks do.
    assert len(seen.vectors) == 1


def test_the_threshold_check_never_asks_with_sightings_named_by_a_yes():
    asked = []

    def compare(sighting, known):
        asked.append(sighting.session)
        return known.similarities(sighting.vectors)

    by_hand, by_yes = herd([1]), [replace(s, asks=False) for s in herd([2])]
    threshold = self_set_threshold(by_hand + by_yes, 0.99, compare=compare)

    # The first day's sightings were asked against the confirmed ones.
    assert threshold is not None
    assert set(asked) == {"2026-10-01"}
    assert self_set_threshold(by_yes + herd([3]), 0.99) is not None
    assert (
        self_set_threshold([replace(s, asks=False) for s in herd([1, 2])], 0.99) is None
    )


def test_the_threshold_is_set_on_sightings_compared_as_new_tracks_are():
    rng = np.random.default_rng(0)
    axes = np.eye(4)
    four = [
        sighting(
            name,
            day,
            *(unit(*(axes[i] + rng.normal(0, 0.05, 4))) for _ in range(3)),
        )
        for day in (1, 2)
        for i, name in enumerate(("412", "233", "87", "15"))
    ]
    plain = self_set_threshold(four, 0.99)
    assert plain is not None

    def compare(sighting, known):
        # Every sighting gets a +0.2 boost on her own name only.
        similarities = known.similarities(sighting.vectors).copy()
        if sighting.name in known.names:
            similarities[known.names.index(sighting.name)] += 0.2
        return similarities

    assert self_set_threshold(four, 0.99, compare=compare) == pytest.approx(
        plain + 0.2, abs=1e-6
    )


def test_single_named_individual_sets_no_threshold():
    one_cow = [
        sighting("412", 1, unit(1, 0, 0)),
        sighting("412", 2, unit(0.95, 0.05, 0)),
    ]
    assert self_set_threshold(one_cow, 0.99) is None


def test_adaptation_matches_svd_for_wide_tall_and_degenerate_galleries():
    from aidetector.adapters.individuals.scoring import DAMPING, Adaptation

    rng = np.random.default_rng(7)
    for n, d in ((6, 16), (24, 8)):
        items = []
        raw = []
        for idx in range(n):
            vec = rng.standard_normal(d).astype(np.float32)
            vec /= np.linalg.norm(vec)
            raw.append(vec)
            items.append(
                NamedSighting(f"s{idx}", str(idx % 3), "2026-10-01", vec[None])
            )
        mat = np.stack(raw)
        centre = mat.mean(axis=0, dtype=np.float64)
        adapted = Adaptation.of(items, centre)
        assert adapted is not None
        means = mat.astype(np.float64)
        devs = np.concatenate(
            [means[c::3] - means[c::3].mean(axis=0) for c in range(3)]
        )
        _, singular, basis = np.linalg.svd(devs, full_matrices=False)
        kept = singular > singular[0] * 1e-5
        var = singular[kept] ** 2 / len(devs)
        floor = DAMPING * var.mean()
        factors = np.sqrt(floor / (var + floor)) - 1
        moved = means - centre
        moved += ((moved @ basis[kept].T) * factors) @ basis[kept]
        expected = (moved / np.linalg.norm(moved, axis=1, keepdims=True)).astype(
            np.float32
        )
        np.testing.assert_allclose(adapted(mat), expected, atol=1e-6)

    same = [sighting("412", d, unit(1, 0, 0)) for d in (1, 2)]
    assert Adaptation.of(same, unit(1, 0, 0)) is None


def test_threshold_check_caps_sessions_and_asked_sightings_deterministically():
    from aidetector.adapters.individuals.scoring import ASKED_MAX, SESSIONS_MAX

    rng = np.random.default_rng(11)
    bases = {str(i): unit(*rng.standard_normal(12)) for i in range(6)}
    many = []
    for day in range(1, 20):
        for cow_name, base in bases.items():
            for rep in range(3):
                vec = unit(*(base + 0.05 * rng.standard_normal(12)))
                many.append(
                    NamedSighting(
                        f"{cow_name}-{day}-{rep}",
                        cow_name,
                        f"2026-10-{day:02d}",
                        vec[None],
                    )
                )
    asked_sessions = set()
    asked_ids = set()

    def compare(s, known):
        asked_sessions.add(s.session)
        asked_ids.add(s.id)
        return known.similarities(s.vectors)

    first = self_set_threshold(many, 0.99, compare=compare)
    second = self_set_threshold(many, 0.99)
    assert first is not None and first == pytest.approx(second, abs=1e-6)
    assert len(asked_sessions) == SESSIONS_MAX
    assert len(asked_ids) <= ASKED_MAX


def test_similarities_batch_matches_single_queries_including_chunked(monkeypatch):
    from aidetector.adapters.individuals import scoring as scoring_module

    rng = np.random.default_rng(7)
    sightings = [
        NamedSighting(
            f"{cow}-{rep}",
            str(cow),
            f"2026-10-{rep + 1:02d}",
            np.stack([unit(*rng.standard_normal(16)) for _ in range(3)]),
        )
        for rep in range(3)
        for cow in (30, 10, 20, 40)
    ]
    gallery = Gallery.of(sightings)
    queries = [
        np.stack([unit(*rng.standard_normal(16)) for _ in range(count)])
        for count in (1, 4, 2, 5, 3)
    ]
    expected = [gallery.similarities(q) for q in queries]
    batched = gallery.similarities_batch(queries)
    for got, want in zip(batched, expected, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-6)

    # Force multi-chunk execution.
    monkeypatch.setattr(scoring_module, "BATCH_ELEMENTS_MAX", 80)
    chunked = gallery.similarities_batch(queries)
    for got, want in zip(chunked, expected, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-6)

    # Manually constructed Gallery without `offsets` still matches.
    manual = Gallery(
        gallery.names,
        gallery.vectors,
        gallery.owners,
        adaptation=gallery.adaptation,
        bias=gallery.bias,
    )
    np.testing.assert_allclose(manual.similarities(queries[1]), expected[1], atol=1e-6)
    np.testing.assert_allclose(
        manual.similarities_batch([queries[1]])[0], expected[1], atol=1e-6
    )


def test_find_outliers_flags_only_poisoned_candidates():
    from aidetector.adapters.individuals.scoring import find_outliers

    rng = np.random.default_rng(3)
    common = np.full(16, 2.0)
    axes = np.eye(16)
    items = []
    for c, name in enumerate(("10", "20", "30", "40")):
        for rep in range(3):
            v = np.stack(
                [
                    unit(*(common + axes[c] + 0.02 * rng.standard_normal(16)))
                    for _ in range(3)
                ]
            )
            items.append(NamedSighting(f"{name}-{rep}", name, f"d{rep}", v))
    # Clean herd has zero outliers.
    assert find_outliers(items, {s.id for s in items}) == []

    # Poisoned sighting labelled "10" that actually looks like "20".
    poison = NamedSighting(
        "poison-1",
        "10",
        "d3",
        np.stack(
            [
                unit(*(common + axes[1] + 0.02 * rng.standard_normal(16)))
                for _ in range(3)
            ]
        ),
    )
    with_poison = [*items, poison]
    found = find_outliers(with_poison, {s.id for s in with_poison})
    assert [(o.id, o.given, o.suggested) for o in found] == [("poison-1", "10", "20")]

    # Person-named (not in `candidates`) is never quarantined.
    assert find_outliers(with_poison, {s.id for s in items}) == []

    # Fewer than 3 distinct names never quarantines.
    two = [s for s in with_poison if s.name in ("10", "20")]
    assert find_outliers(two, {s.id for s in two}) == []


def test_find_suspects_flags_single_sighting_mislabel_without_quarantining():
    from aidetector.adapters.individuals.scoring import find_outliers, find_suspects

    rng = np.random.default_rng(5)
    axes = np.eye(12)
    items = []
    # Five distinct names (below OUTLIER_DUP_MIN_NAMES) stays advisory-only.
    for c, name in enumerate(("10", "20", "30")):
        for rep in range(3):
            v = np.stack(
                [unit(*(axes[c] + 0.02 * rng.standard_normal(12))) for _ in range(3)]
            )
            items.append(NamedSighting(f"{name}-{rep}", name, f"d{rep}", v))
    # Single sighting labelled "99" that is actually cow "20".
    mislabel = NamedSighting(
        "bad-99",
        "99",
        "d4",
        np.stack([unit(*(axes[1] + 0.01 * rng.standard_normal(12))) for _ in range(3)]),
    )
    # Genuine single-sighting stranger cow "88" on its own axis.
    stranger = NamedSighting(
        "real-88",
        "88",
        "d4",
        np.stack([unit(*(axes[7] + 0.01 * rng.standard_normal(12))) for _ in range(3)]),
    )
    all_items = [*items, mislabel, stranger]
    cands = {s.id for s in all_items}
    assert find_outliers(all_items, cands) == []
    gallery = Gallery.of(all_items)
    suspects = find_suspects(all_items, cands, gallery, 0.40, [])
    assert [(s.id, s.given, s.suggested, s.quarantined) for s in suspects] == [
        ("bad-99", "99", "20", False)
    ]


def test_zero_rows_stay_zero_in_adaptation_and_outliers():
    from aidetector.adapters.individuals.scoring import find_outliers

    rng = np.random.default_rng(7)
    axes = np.eye(8)
    items = []
    for c, name in enumerate(("a", "b", "c")):
        for rep in range(3):
            good = unit(*(axes[c] + 0.05 * rng.standard_normal(8)))
            rows = (
                np.stack([good, np.zeros(8, np.float32)])
                if rep == 0 and name in ("a", "b")
                else good[None]
            )
            items.append(NamedSighting(f"{name}-{rep}", name, f"d{rep}", rows))
    gallery = Gallery.of(items)
    assert gallery.adaptation is not None
    # Broken zero rows must remain zero instead of collapsing onto -centre and
    # matching unrelated individuals at cosine ~1.0.
    zero_adapted = gallery.adaptation(np.zeros((1, 8), np.float32))
    assert np.all(zero_adapted == 0)
    sims = gallery.similarities(np.zeros((1, 8), np.float32))
    assert np.all(sims == 0)
    assert find_outliers(items, {s.id for s in items}) == []


def test_find_outliers_quarantines_sparse_duplicate_alias_until_cross_session_peer():
    from aidetector.adapters.individuals.scoring import find_outliers

    rng = np.random.default_rng(11)
    axes = np.eye(12)
    base = []
    for c, name in enumerate(("10", "20", "30", "40", "50")):
        for rep in range(3):
            v = np.stack(
                [unit(*(axes[c] + 0.02 * rng.standard_normal(12))) for _ in range(3)]
            )
            base.append(NamedSighting(f"{name}-{rep}", name, f"d{rep}", v))
    alias_a = NamedSighting(
        "alias-a",
        "67",
        "d3",
        np.stack([unit(*(axes[1] + 0.01 * rng.standard_normal(12))) for _ in range(3)]),
    )
    genuine_new = NamedSighting(
        "new-88",
        "88",
        "d3",
        np.stack([unit(*(axes[8] + 0.01 * rng.standard_normal(12))) for _ in range(3)]),
    )
    # Six distinct names total -> singleton alias matching cow "20" is held with own=0.0.
    with_alias = [*base, alias_a, genuine_new]
    found = find_outliers(with_alias, {s.id for s in with_alias})
    assert [(o.id, o.given, o.suggested, o.own) for o in found] == [
        ("alias-a", "67", "20", 0.0)
    ]
    # Multiple duplicates in the same session (even >= OUTLIER_OWN_MIN) do not release it.
    same_session = [replace(alias_a, id="alias-b"), replace(alias_a, id="alias-b2")]
    with_same_session = [*with_alias, *same_session]
    found_split = find_outliers(with_same_session, {s.id for s in with_same_session})
    assert {o.id for o in found_split} == {"alias-a", "alias-b", "alias-b2"}
    # An agreeing sighting in a different session releases them.
    other_session = replace(alias_a, id="alias-c", session="d4")
    with_other_session = [*with_same_session, other_session]
    assert find_outliers(with_other_session, {s.id for s in with_other_session}) == []
    # Fewer than OUTLIER_DUP_MIN_NAMES (6) does not trigger the singleton rule.
    small = [s for s in base if s.name != "50"] + [alias_a]
    assert find_outliers(small, {s.id for s in small}) == []
    # When all sightings share a single session (e.g. day one), a stray mislabel
    # under another unestablished name holds only the stray and never erases the
    # true individual; likewise a same-day alias never erases an unestablished name.
    single_day = [replace(s, session="d0") for s in base]
    stray = NamedSighting(
        "stray",
        "20",
        "d0",
        np.stack([unit(*(axes[0] + 0.01 * rng.standard_normal(12))) for _ in range(3)]),
    )
    single_with_stray = [*single_day, stray, replace(genuine_new, session="d0")]
    assert [
        o.id
        for o in find_outliers(single_with_stray, {s.id for s in single_with_stray})
    ] == ["stray"]
    same_day_alias = [replace(alias_a, id=f"a-{i}", session="d0") for i in range(3)]
    single_with_alias = [*single_day, *same_day_alias]
    assert find_outliers(single_with_alias, {s.id for s in single_with_alias}) == []


def test_self_set_threshold_is_order_independent_and_hash_sampling_is_stable():
    rng = np.random.default_rng(17)
    axes = np.eye(10)
    sightings = [
        NamedSighting(
            f"s-{day}-{cow}",
            str(cow),
            f"2026-12-0{day}",
            unit(*(axes[cow] + 0.08 * rng.standard_normal(10)))[None],
        )
        for day in (1, 2, 3)
        for cow in range(10)
    ]
    shuffled = list(reversed(sightings))
    first = self_set_threshold(sightings, 0.99)
    assert first is not None
    assert self_set_threshold(shuffled, 0.99) == first

    extra = [
        NamedSighting(
            f"item-{index:03d}", "1", "2026-12-01", axes[0:1].astype(np.float32)
        )
        for index in range(105)
    ]
    for size in range(80, 104):
        before = _sample_by_hash(extra[:size], 80, lambda item: item.id)
        after = _sample_by_hash(extra[: size + 1], 80, lambda item: item.id)
        assert [item.id for item in after] == sorted(item.id for item in after)
        assert len({item.id for item in after} - {item.id for item in before}) <= 1
    wider = {item.id for item in _sample_by_hash(extra, 80, lambda item: item.id)}
    narrower = {item.id for item in _sample_by_hash(extra, 60, lambda item: item.id)}
    assert narrower < wider

    days = [f"2026-12-{day:02d}" for day in range(1, 31)]
    for size in range(SESSIONS_MAX, len(days)):
        before = _sample_by_hash(days[:size], SESSIONS_MAX, lambda day: day)
        after = _sample_by_hash(days[: size + 1], SESSIONS_MAX, lambda day: day)
        assert after == sorted(after)
        assert len(set(after) - set(before)) <= 1

    many_days = [
        NamedSighting(
            f"d-{day:02d}-{cow}",
            str(cow),
            f"2026-12-{day:02d}",
            unit(*(axes[cow] + 0.05 * rng.standard_normal(10)))[None],
        )
        for day in range(1, SESSIONS_MAX + 5)
        for cow in range(4)
    ]

    def evaluated_sessions(items: list[NamedSighting]) -> set[str]:
        seen: set[str] = set()

        def record(item: NamedSighting, gallery: Gallery) -> np.ndarray:
            seen.add(item.session)
            return gallery.similarities(item.vectors)

        self_set_threshold(items, 0.99, compare=record)
        return seen

    prev = evaluated_sessions(many_days[: SESSIONS_MAX * 4])
    assert len(prev) == SESSIONS_MAX
    for day_count in range(SESSIONS_MAX + 1, SESSIONS_MAX + 5):
        current = evaluated_sessions(many_days[: day_count * 4])
        assert len(current) == SESSIONS_MAX
        assert len(current - prev) <= 1
        prev = current


def test_self_set_threshold_caps_query_vectors_but_keeps_full_gallery():
    rng = np.random.default_rng(23)
    axes = np.eye(8, dtype=np.float32)
    total_crops = 9
    expected_picks = [0, 3, 5, 8]
    picked_set = set(expected_picks)
    wide_vectors = np.stack(
        [
            unit(*(axes[0 if i in picked_set else 5] + 0.05 * rng.standard_normal(8)))
            for i in range(total_crops)
        ]
    )
    sightings = [
        NamedSighting("wide", "0", "2026-12-01", wide_vectors),
        *[
            NamedSighting(
                f"s-{day}-{cow}",
                str(cow),
                f"2026-12-0{day}",
                unit(*(axes[cow] + 0.05 * rng.standard_normal(8)))[None],
            )
            for day in (1, 2)
            for cow in range(5)
            if not (day == 1 and cow == 0)
        ],
    ]
    asked_shapes: dict[str, tuple[int, ...]] = {}
    asked_wide: list[np.ndarray] = []
    gallery_wide_counts: set[int] = set()

    def record(item: NamedSighting, gallery: Gallery) -> np.ndarray:
        asked_shapes[item.id] = item.vectors.shape
        if item.id == "wide":
            asked_wide.append(item.vectors.copy())
        if "0" in gallery.names and item.session == "2026-12-02":
            idx = gallery.names.index("0")
            gallery_wide_counts.add(
                int(gallery.offsets[idx + 1] - gallery.offsets[idx])
            )
        return gallery.similarities(item.vectors)

    via_compare = self_set_threshold(sightings, 0.99, compare=record)
    via_batch = self_set_threshold(sightings, 0.99)
    assert asked_shapes["wide"] == (QUERY_CROPS_MAX, 8)
    assert asked_wide
    for rows in asked_wide:
        np.testing.assert_array_equal(rows, wide_vectors[expected_picks])
    assert gallery_wide_counts == {total_crops}
    assert via_compare is not None
    assert via_batch == pytest.approx(via_compare, abs=1e-6)
    uncapped = self_set_threshold(
        sightings,
        0.99,
        compare=lambda item, gallery: gallery.similarities(
            wide_vectors if item.id == "wide" else item.vectors
        ),
    )
    assert uncapped is not None
    assert via_batch != pytest.approx(uncapped, abs=1e-4)

    padded = np.vstack([np.zeros((QUERY_CROPS_MAX, 8), np.float32), wide_vectors])
    with_leading_zeros = [replace(sightings[0], vectors=padded), *sightings[1:]]
    asked_padded: list[np.ndarray] = []

    def record_padded(item: NamedSighting, gallery: Gallery) -> np.ndarray:
        if item.id == "wide":
            asked_padded.append(item.vectors.copy())
        return gallery.similarities(item.vectors)

    self_set_threshold(with_leading_zeros, 0.99, compare=record_padded)
    assert asked_padded
    for rows in asked_padded:
        np.testing.assert_array_equal(rows, wide_vectors[expected_picks])


def test_find_outliers_strong_branch_catches_shielded_and_pair_mislabels():
    axes = np.eye(12, dtype=np.float32)

    def block(name: str, axis: int, days: int = 3) -> list[NamedSighting]:
        return [
            NamedSighting(
                f"{name}-{day}",
                name,
                f"d{day}",
                np.repeat(axes[axis : axis + 1], 2, axis=0),
            )
            for day in range(days)
        ]

    base_five = [
        s
        for idx, name in enumerate(("10", "20", "30", "40", "50"))
        for s in block(name, idx)
    ]
    # Two mislabels of cow "20" placed under two different multi-session names
    # eliminate the top-two gap (`other - second_other ~= 0`), bypassing branch 1.
    poison_a = NamedSighting("poison-a", "10", "d3", np.repeat(axes[1:2], 2, axis=0))
    poison_b = NamedSighting("poison-b", "30", "d3", np.repeat(axes[1:2], 2, axis=0))
    shielded = [*base_five, poison_a, poison_b]
    found = find_outliers(shielded, {s.id for s in shielded})
    assert {item.id for item in found} == {"poison-a", "poison-b"}
    assert all(item.other - item.second_other < 0.05 for item in found)

    # A 2-sighting name qualifies once the herd has at least 6 distinct names.
    pair = [
        NamedSighting("60-real", "60", "d0", np.repeat(axes[5:6], 2, axis=0)),
        NamedSighting("60-fake", "60", "d1", np.repeat(axes[1:2], 2, axis=0)),
    ]
    six_names = [*shielded, *pair]
    found_six = find_outliers(six_names, {s.id for s in six_names})
    assert {item.id for item in found_six} == {"poison-a", "poison-b", "60-fake"}

    # With only 5 distinct names, `count == 2` stays untouched by the strong branch.
    five_with_pair = [s for s in base_five if s.name != "50"] + [poison_b, *pair]
    found_five = find_outliers(five_with_pair, {s.id for s in five_with_pair})
    assert {item.id for item in found_five} == {"poison-b"}


def test_find_outliers_strong_branch_ignores_unusable_peer_rows():
    axes = np.eye(12, dtype=np.float32)
    base = [
        NamedSighting(
            f"{name}-{day}", name, f"d{day}", np.repeat(axes[idx : idx + 1], 2, axis=0)
        )
        for idx, name in enumerate(("10", "20", "30", "40", "50"))
        for day in range(3)
    ]
    # Keep `second_other` tied with `20` so only the gap-free strong branch is in play.
    tie_shield = NamedSighting("30-shield", "30", "d3", np.repeat(axes[1:2], 2, axis=0))
    query_vec = unit(*(0.95 * axes[1] + 0.31 * axes[6]))
    # Single usable peer shares enough direction with `query_vec` to keep centred
    # similarity above OUTLIER_SURE_OWN_MAX (0.15); diluting it with a zero row
    # would halve the top-2 average below 0.15 and trip the strong branch.
    peer_vec = unit(*(0.45 * axes[1] + 0.89 * axes[7]))
    pair_clean = [
        NamedSighting("60-query", "60", "d0", np.stack([query_vec])),
        NamedSighting("60-peer", "60", "d1", np.stack([peer_vec])),
    ]
    pair_with_zero = [
        pair_clean[0],
        NamedSighting(
            "60-peer", "60", "d1", np.stack([peer_vec, np.zeros(12, np.float32)])
        ),
    ]
    items_clean = [*base, tie_shield, *pair_clean]
    items_zero = [*base, tie_shield, *pair_with_zero]
    centre = _centre(items_zero).astype(np.float64)
    centred_sim = float(
        (
            _centred_l2(pair_clean[0].vectors, centre)
            @ _centred_l2(pair_clean[1].vectors, centre).T
        )[0, 0]
    )
    assert OUTLIER_SURE_OWN_MAX < centred_sim < 2 * OUTLIER_SURE_OWN_MAX
    assert {
        item.id for item in find_outliers(items_clean, {s.id for s in items_clean})
    } == {"30-shield"}
    assert {
        item.id for item in find_outliers(items_zero, {s.id for s in items_zero})
    } == {"30-shield"}


def test_find_outliers_strong_branch_never_empties_a_name():
    axes = np.eye(12, dtype=np.float32)
    base = [
        NamedSighting(
            f"{name}-{day}", name, f"d{day}", np.repeat(axes[idx : idx + 1], 2, axis=0)
        )
        for idx, name in enumerate(("10", "20", "30", "40", "50", "60"))
        for day in range(3)
    ]
    # Strictly lower `other` is spared end-to-end even when its id sorts later.
    shields = [
        NamedSighting("40-s", "40", "d3", np.repeat(axes[1:2], 2, axis=0)),
        NamedSighting("50-s", "50", "d3", np.repeat(axes[2:3], 2, axis=0)),
    ]
    stronger_a = NamedSighting("70-a", "70", "d1", np.repeat(axes[1:2], 2, axis=0))
    weaker_b = NamedSighting(
        "70-b",
        "70",
        "d0",
        np.repeat(unit(*(0.9 * axes[2] + 0.43 * axes[9]))[None], 2, axis=0),
    )
    items_weaker = [*base, *shields, weaker_b, stronger_a]
    flagged_weaker = {
        item.id
        for item in find_outliers(items_weaker, {s.id for s in items_weaker})
        if item.given == "70"
    }
    assert flagged_weaker == {"70-a"}

    # Exact ties on `other` break deterministically by lexicographically smallest id.
    tied = [
        (Outlier("70-b", "70", "30", -0.2, 0.9, 0.9), True),
        (Outlier("70-a", "70", "20", -0.2, 0.9, 0.9), True),
    ]
    assert [item.id for item in _spare_emptied_strong(tied, {"70": 2})] == ["70-b"]


def test_calibrate_and_unset_threshold_summary():
    axes = np.eye(10, dtype=np.float32)
    sightings = [
        NamedSighting("10-d1", "10", "2026-10-01", axes[0:1]),
        NamedSighting("10-d2", "10", "2026-10-02", axes[0:1]),
        NamedSighting("20-d1-away", "20", "2026-10-01", axes[7:8]),
        NamedSighting(
            "20-d1-later",
            "20",
            "2026-10-01",
            axes[8:9],
            later=np.repeat(axes[1:2], 2, axis=0),
        ),
        NamedSighting("20-d2", "20", "2026-10-02", axes[1:2]),
        NamedSighting("30-d1", "30", "2026-10-01", axes[2:3]),
        NamedSighting("30-d2", "30", "2026-10-02", axes[2:3]),
        NamedSighting("40-d1", "40", "2026-10-01", axes[3:4]),
        NamedSighting("40-d2", "40", "2026-10-02", axes[3:4]),
        # Present only in session 2: never in `known.names`, so every fold is a stranger.
        NamedSighting("solo-d2", "99", "2026-10-02", axes[1:2]),
    ]
    calibration = calibrate(sightings, 0.999)
    assert calibration.threshold is None
    solo_answers = [a for a in calibration.answers if a.query_id == "solo-d2"]
    assert solo_answers and all(a.stranger for a in solo_answers)

    summary = unset_threshold_summary(calibration, sightings, limit=2)
    assert summary is not None
    max_precision, blockers = summary
    assert max_precision < 0.999
    assert len(blockers) <= 2
    solo_blocker = next(b for b in blockers if b.query_id == "solo-d2")
    assert solo_blocker.given == "99"
    assert solo_blocker.predicted == "20"
    assert (
        solo_blocker.stranger_folds
        == solo_blocker.wrong_folds
        == solo_blocker.asked_folds
    )
    assert solo_blocker.closest_match == "20-d1-later"

    # Tied-score cut: [0.8 right, 0.8 wrong] shares one cut with precision 0.5.
    tied = Calibration(
        None,
        (
            CalibrationAnswer("q1", "10", "10", 0.8, False),
            CalibrationAnswer("q2", "10", "20", 0.8, False),
            CalibrationAnswer("q2", "10", "20", 0.5, True),
            CalibrationAnswer("q2", "10", "10", 0.4, False),
            CalibrationAnswer("q3", "30", "40", 0.7, True),
        ),
    )
    tied_summary = unset_threshold_summary(tied, (), limit=1)
    assert tied_summary is not None
    tied_max, tied_blockers = tied_summary
    assert tied_max == pytest.approx(0.5)
    assert len(tied_blockers) == 1
    assert (
        tied_blockers[0].query_id,
        tied_blockers[0].wrong_folds,
        tied_blockers[0].asked_folds,
        tied_blockers[0].stranger_folds,
        tied_blockers[0].closest_match,
    ) == ("q2", 2, 3, 1, None)

    assert unset_threshold_summary(Calibration(0.3, tied.answers), sightings) is None
    assert unset_threshold_summary(Calibration(None, ()), sightings) is None


def test_gallery_bias_penalizes_hubs_and_matches_chunked_and_mixed_rows(monkeypatch):
    from aidetector.adapters.individuals import scoring as scoring_module

    # Two look-alike hub individuals share a cluster while two others are distinct.
    hub_a = unit(1, 0, 0, 0)
    hub_b = unit(0.99, 0.14, 0, 0)
    distinct_c = unit(0, 0, 1, 0)
    distinct_d = unit(0, 0, 0, 1)
    sightings = [
        sighting(name, day, vec)
        for day in (1, 2)
        for name, vec in (
            ("hub_a", hub_a),
            ("hub_b", hub_b),
            ("dist_c", distinct_c),
            ("dist_d", distinct_d),
        )
    ]
    gallery = Gallery.of(sightings)
    assert len(gallery.bias) == 4
    idx = {name: i for i, name in enumerate(gallery.names)}
    # Hubs have positive impostor bias; distinct individuals have negative bias; mean is 0.
    assert gallery.bias[idx["hub_a"]] > 0
    assert gallery.bias[idx["hub_b"]] > 0
    assert gallery.bias[idx["dist_c"]] < 0
    assert gallery.bias[idx["dist_d"]] < 0
    assert float(gallery.bias.mean()) == pytest.approx(0.0, abs=1e-6)

    # Fewer than three individuals keep zero bias.
    pair = Gallery.of(sightings[:2])
    assert np.all(pair.bias == 0)

    # Chunked bias computation matches unchunked exactly.
    monkeypatch.setattr(scoring_module, "BATCH_ELEMENTS_MAX", 12)
    chunked = Gallery.of(sightings)
    np.testing.assert_allclose(chunked.bias, gallery.bias, atol=1e-6)

    # Mixed usable + broken-zero query matches between single and batched scoring.
    mixed = np.stack([distinct_c, np.zeros(4, np.float32)])
    np.testing.assert_allclose(
        gallery.similarities(mixed), gallery.similarities_batch([mixed])[0], atol=1e-6
    )

    # Compare HUB_WEIGHT=0.5 against HUB_WEIGHT=0.0 on a herd with a look-alike
    # hub cluster: gallery bias lowers a hub-cluster stranger's margin while
    # raising a distinct individual's true-match margin.
    axes = np.eye(6, dtype=np.float32)
    cluster_sightings = [
        sighting(name, day, vec)
        for day in (1, 2)
        for name, vec in (
            ("hub_1", axes[0]),
            ("hub_2", unit(0.98, 0.2, 0, 0, 0, 0)),
            ("hub_3", unit(0.98, -0.2, 0, 0, 0, 0)),
            ("dist_c", axes[2]),
            ("dist_d", axes[3]),
            ("dist_e", axes[4]),
        )
    ]
    with_bias = Gallery.of(cluster_sightings)
    monkeypatch.setattr(scoring_module, "HUB_WEIGHT", 0.0)
    no_bias = Gallery.of(cluster_sightings)
    monkeypatch.undo()
    hub_stranger = unit(0.99, 0.0, 0, 0, 0, 0.14)[None]
    assert with_bias.scores(hub_stranger).max() < no_bias.scores(hub_stranger).max()
    assert with_bias.scores(axes[2:3]).max() > no_bias.scores(axes[2:3]).max()


def test_find_suspects_applies_gallery_bias_consistently():
    from aidetector.adapters.individuals.scoring import find_suspects, runner_up_margin

    hub_a = unit(1, 0, 0, 0)
    hub_b = unit(0.99, 0.14, 0, 0)
    distinct_c = unit(0, 0, 1, 0)
    distinct_d = unit(0, 0, 0, 1)
    sightings = [
        sighting(name, day, vec)
        for day in (1, 2)
        for name, vec in (
            ("hub_a", hub_a),
            ("hub_b", hub_b),
            ("dist_c", distinct_c),
            ("dist_d", distinct_d),
        )
    ]
    mislabeled = NamedSighting("bad-c", "dist_c", "2026-10-03", distinct_d[None])
    with_bad = [*sightings, mislabeled]
    bad_gal = Gallery.of(with_bad)
    suspects = find_suspects(
        with_bad, {"bad-c"}, bad_gal, threshold=0.5, outliers=(), limit=5
    )
    assert len(suspects) == 1
    assert (suspects[0].id, suspects[0].given, suspects[0].suggested) == (
        "bad-c",
        "dist_c",
        "dist_d",
    )
    unbiased_gal = replace(bad_gal, bias=np.zeros(len(bad_gal.names), np.float32))
    unbiased_suspects = find_suspects(
        with_bad, {"bad-c"}, unbiased_gal, threshold=0.5, outliers=(), limit=5
    )
    assert len(unbiased_suspects) == 1
    assert suspects[0].strength != pytest.approx(
        unbiased_suspects[0].strength, abs=1e-3
    )
    adapted_q = bad_gal._adapted(distinct_d[None])
    leave_out_sims = []
    for o_idx, name in enumerate(bad_gal.names):
        if name == "dist_c":
            own_vecs = np.concatenate([s.vectors for s in sightings if s.name == name])
            own_adapted = bad_gal._adapted(own_vecs)
            leave_out_sims.append(float((adapted_q @ own_adapted.T).mean()))
        else:
            a, b = int(bad_gal.offsets[o_idx]), int(bad_gal.offsets[o_idx + 1])
            leave_out_sims.append(float((adapted_q @ bad_gal.vectors[a:b].T).mean()))
    expected_margin = float(
        runner_up_margin(np.asarray(leave_out_sims, np.float32) - bad_gal.bias).max()
    )
    assert suspects[0].strength == pytest.approx(expected_margin, abs=1e-6)


def test_decide_together_hysteresis_holds_top_and_releases_on_drop_switch_or_beside():
    # Two tracks: track 0 previously recognised as 1; track 1 unheld.
    # Margin for 1 on track 0: 0.50 - 0.65 * 0.20 = 0.37 (below threshold 0.40,
    # within release band 0.04 -> >= 0.36).
    near = np.asarray([0.20, 0.50, 0.10], np.float32)
    far = np.asarray([0.20, 0.48, 0.10], np.float32)  # margin 0.35 < 0.36
    switched = np.asarray([0.50, 0.20, 0.10], np.float32)  # top is 0, not held 1
    strong = np.asarray([0.10, 0.70, 0.10], np.float32)  # margin 0.635 >= 0.40
    likelier = np.asarray([0.20, 0.525, 0.10], np.float32)  # margin 0.395 < 0.40

    # Held track stays recognised within `threshold - release`; unheld does not.
    [held_ok, unheld_no] = decide_together(
        [near, near], [set(), set()], [None, None], 0.40, held=[1, None], release=0.04
    )
    assert held_ok.recognised and held_ok.scores.argmax() == 1
    assert not unheld_no.recognised

    # Drops below `threshold - release` -> released.
    [dropped] = decide_together([far], [set()], [None], 0.40, held=[1], release=0.04)
    assert not dropped.recognised

    # Top candidate switches away from held name -> requires full threshold.
    [sw] = decide_together([switched], [set()], [None], 0.40, held=[1], release=0.04)
    assert not sw.recognised and sw.scores.argmax() == 0

    # Co-occurring track claims held name at full threshold -> held track releases it.
    [yielded, winner] = decide_together(
        [near, strong], [{1}, {0}], [None, None], 0.40, held=[1, None], release=0.04
    )
    assert winner.recognised and winner.scores.argmax() == 1
    assert not yielded.recognised and yielded.scores[1] == -np.inf

    # Co-occurring unnamed neighbour with higher running margin for the same name
    # blocks the hold band so neither track is falsely named.
    [blocked, rival] = decide_together(
        [near, likelier], [{1}, {0}], [None, None], 0.40, held=[1, None], release=0.04
    )
    assert not rival.recognised
    assert not blocked.recognised

    # If that neighbour is instead recognised as a different individual (e.g. given 0),
    # it no longer competes for 1 so the held track keeps 1 at its unchanged margin.
    [kept, other_named] = decide_together(
        [near, likelier], [{1}, {0}], [None, 0], 0.40, held=[1, None], release=0.04
    )
    assert other_named.recognised
    assert kept.recognised and kept.scores.argmax() == 1
    assert kept.scores[1] == pytest.approx(0.37)

    # A band-held name bars neighbours from winning that same name without
    # lifting their margin for another name.
    held_a = np.asarray([0.505, 0.20, 0.10], np.float32)  # margin for 0 is 0.375
    knock_on_b = np.asarray([0.50, 0.48, 0.10], np.float32)  # margin for 1 is 0.155
    [kept_a, no_knock_b] = decide_together(
        [held_a, knock_on_b],
        [{1}, {0}],
        [None, None],
        0.40,
        held=[0, None],
        release=0.04,
    )
    assert kept_a.recognised and kept_a.scores.argmax() == 0
    assert not no_knock_b.recognised and no_knock_b.scores[0] == -np.inf
    assert no_knock_b.scores[1] == pytest.approx(0.155)

    # Unset threshold never holds a name.
    [unset] = decide_together([near], [set()], [None], None, held=[1], release=0.04)
    assert not unset.recognised


def test_decide_together_veto_only_contract():
    # 1. Veto equivalence: blocked, recognised, given and band-held all mask
    # index 0 to -inf and leave index 1 at its exact full-gallery margin (0.155).
    target = np.asarray([0.50, 0.48, 0.10], np.float32)
    strong_0 = np.asarray([0.90, 0.10, 0.10], np.float32)
    held_0 = np.asarray([0.505, 0.20, 0.10], np.float32)
    [d_blocked] = decide_together([target], [set()], [None], 0.40, blocked=[{0}])
    _, d_recognised = decide_together(
        [strong_0, target], [{1}, {0}], [None, None], 0.40
    )
    _, d_given = decide_together([held_0, target], [{1}, {0}], [0, None], 0.40)
    _, d_held = decide_together(
        [held_0, target], [{1}, {0}], [None, None], 0.40, held=[0, None], release=0.04
    )
    for dec in (d_blocked, d_recognised, d_given, d_held):
        assert not dec.recognised
        assert dec.scores[0] == -np.inf
        assert dec.scores[1] == pytest.approx(0.155)

    # 2. All-vetoed singleton gallery abstains and never mutates input arrays.
    singleton = np.asarray([0.85], np.float32)
    copy_before = singleton.copy()
    [all_vetoed] = decide_together([singleton], [set()], [None], 0.30, blocked=[{0}])
    assert not all_vetoed.recognised
    assert all_vetoed.scores[0] == -np.inf
    assert np.array_equal(singleton, copy_before)

    # 3. Stronger rival whose claim to the held name is itself vetoed does not
    # outrank the held track; equal scores also keep deterministic hold.
    near = np.asarray([0.20, 0.50, 0.10], np.float32)  # margin 1: 0.37
    rival = np.asarray([0.20, 0.525, 0.10], np.float32)  # margin 1: 0.395
    [held_wins, rival_blocked] = decide_together(
        [near, rival],
        [{1}, {0}],
        [None, None],
        0.40,
        held=[1, None],
        release=0.04,
        blocked=[set(), {1}],
    )
    assert held_wins.recognised and held_wins.scores.argmax() == 1
    assert not rival_blocked.recognised and rival_blocked.scores[1] == -np.inf

    [held_tie, peer_tie] = decide_together(
        [near, near], [{1}, {0}], [None, None], 0.40, held=[1, None], release=0.04
    )
    assert held_tie.recognised and held_tie.scores.argmax() == 1
    assert not peer_tie.recognised and peer_tie.scores[1] == -np.inf

    # Reversed held-tie ordering: index 0 unheld abstains first, index 1 held
    # still keeps its name on equal margins (strictly-higher competition only),
    # and masks index 1 out of index 0's already-decided candidate scores.
    [peer_first, held_second] = decide_together(
        [near, near], [{1}, {0}], [None, None], 0.40, held=[None, 1], release=0.04
    )
    assert held_second.recognised and held_second.scores.argmax() == 1
    assert not peer_first.recognised and peer_first.scores[1] == -np.inf

    # Later claim masks an already-decided abstaining neighbour so it cannot
    # outrank a third track holding that same name or expose the vetoed candidate.
    a_row = np.asarray(
        [0.90, 0.88, 0.10], np.float32
    )  # margin 0: 0.328 (blocked), margin 1: 0.295
    b_row = np.asarray([0.20, 0.44, 0.10], np.float32)  # margin 1: 0.31 >= 0.30
    c_row = np.asarray([0.20, 0.42, 0.10], np.float32)  # margin 1: 0.29 in [0.26, 0.30)
    [dec_a, dec_b, dec_c] = decide_together(
        [a_row, b_row, c_row],
        [{1, 2}, {0}, {0}],
        [None, None, None],
        0.30,
        held=[None, None, 1],
        release=0.04,
        blocked=[{0}, set(), set()],
    )
    assert dec_b.recognised and dec_b.scores.argmax() == 1
    assert not dec_a.recognised and dec_a.scores[1] == -np.inf
    assert dec_c.recognised and dec_c.scores.argmax() == 1

    # 4. When an alternative genuinely clears the original threshold on its own,
    # vetoing the top name still recognises that alternative.
    alt_clear = np.asarray(
        [0.90, 0.85, 0.10], np.float32
    )  # margin 1 = 0.85 - 0.65*0.90 = 0.265
    [alt_dec] = decide_together([alt_clear], [set()], [None], 0.25, blocked=[{0}])
    assert alt_dec.recognised and alt_dec.scores.argmax() == 1
    assert alt_dec.scores[0] == -np.inf
    assert alt_dec.scores[1] == pytest.approx(0.85 - 0.65 * 0.90)


def test_find_outliers_quarantines_duplicate_alias_on_two_session_owner():
    from aidetector.adapters.individuals.scoring import find_outliers

    rng = np.random.default_rng(29)
    axes = np.eye(12)
    base = []
    # Five distinct names across only 2 calendar days ("d0" and "d1"):
    # "20" has 3 sightings across 2 days (eligible); "10" has 2 sightings across
    # 2 days (below OUTLIER_OWN_MIN); "30" has 3 sightings on 1 day (same-day only).
    specs = [
        ("10", 0, ["d0", "d1"]),
        ("20", 1, ["d0", "d1", "d1"]),
        ("30", 2, ["d0", "d0", "d0"]),
        ("40", 3, ["d0", "d1", "d1"]),
        ("50", 4, ["d0", "d1", "d1"]),
    ]
    for name, axis_idx, days in specs:
        for rep, day in enumerate(days):
            v = np.stack(
                [
                    unit(*(axes[axis_idx] + 0.02 * rng.standard_normal(12)))
                    for _ in range(3)
                ]
            )
            base.append(NamedSighting(f"{name}-{rep}", name, day, v))

    def alias(sid: str, given: str, target_axis: int) -> NamedSighting:
        return NamedSighting(
            sid,
            given,
            "d1",
            np.stack(
                [
                    unit(*(axes[target_axis] + 0.01 * rng.standard_normal(12)))
                    for _ in range(3)
                ]
            ),
        )

    # Matching "20" (2 sessions, 3 sightings) -> quarantined on day 2.
    alias_20 = alias("a-20", "67", 1)
    found_20 = find_outliers([*base, alias_20], {s.id for s in [*base, alias_20]})
    assert [(o.id, o.given, o.suggested) for o in found_20] == [("a-20", "67", "20")]

    # Matching "10" (2 sessions, only 2 sightings < OUTLIER_OWN_MIN) -> not quarantined.
    alias_10 = alias("a-10", "68", 0)
    assert find_outliers([*base, alias_10], {s.id for s in [*base, alias_10]}) == []

    # Matching "30" (1 session, 3 sightings < OUTLIER_OTHER_MIN sessions) -> not quarantined.
    alias_30 = alias("a-30", "69", 2)
    assert find_outliers([*base, alias_30], {s.id for s in [*base, alias_30]}) == []

    # Same-day mislabels under an established name cannot quarantine a clean
    # newcomer on ANY day (d0, d1, or d2): "87" has one true d0 sighting
    # (axis 6) plus two d1 mislabels of cow 77 (axis 7), so only one calendar
    # day of "87" actually matches cow 77.
    poisoned_87 = [
        NamedSighting(
            "87-d0",
            "87",
            "d0",
            np.stack(
                [unit(*(axes[6] + 0.01 * rng.standard_normal(12))) for _ in range(3)]
            ),
        ),
        NamedSighting(
            "87-d1-a",
            "87",
            "d1",
            np.stack(
                [unit(*(axes[7] + 0.01 * rng.standard_normal(12))) for _ in range(3)]
            ),
        ),
        NamedSighting(
            "87-d1-b",
            "87",
            "d1",
            np.stack(
                [unit(*(axes[7] + 0.01 * rng.standard_normal(12))) for _ in range(3)]
            ),
        ),
    ]
    for newcomer_day in ("d0", "d1", "d2"):
        clean_newcomer = NamedSighting(
            f"77-{newcomer_day}",
            "77",
            newcomer_day,
            np.stack(
                [unit(*(axes[7] + 0.01 * rng.standard_normal(12))) for _ in range(3)]
            ),
        )
        poisoned_pool = [*base, *poisoned_87, clean_newcomer]
        flagged_ids = {
            o.id for o in find_outliers(poisoned_pool, {s.id for s in poisoned_pool})
        }
        assert clean_newcomer.id not in flagged_ids


def test_pool_rows_matches_partition_with_ties_and_edge_widths():
    from aidetector.adapters.individuals.scoring import NEAREST, _pool_rows

    rng = np.random.default_rng(77)
    widths = [0, 1, 2, 3, 4, 9]
    offsets = np.cumsum([0, *widths], dtype=np.intp)
    sim = rng.uniform(-1.0, 1.0, size=(12, int(offsets[-1]))).astype(np.float32)
    # Inject exact ties in both the 3-column and widest owner slices.
    sim[:, offsets[3] : offsets[3] + 2] = 0.75
    sim[:, offsets[5] + 1 : offsets[5] + 4] = 0.91
    ref = np.empty((sim.shape[0], len(widths)), np.float32)
    for owner in range(len(widths)):
        own = sim[:, offsets[owner] : offsets[owner + 1]]
        cols = own.shape[1]
        if cols == 0:
            ref[:, owner] = 0.0
        elif cols <= NEAREST:
            ref[:, owner] = own.mean(axis=1)
        else:
            ref[:, owner] = np.partition(own, cols - NEAREST, axis=1)[
                :, -NEAREST:
            ].mean(axis=1)
    fast = _pool_rows(sim.copy(), offsets, len(widths))
    np.testing.assert_allclose(fast, ref, atol=2e-7, rtol=0.0)


def test_adaptation_dense_and_low_rank_match_float64_and_are_batch_invariant():
    from aidetector.adapters.individuals.scoring import Adaptation

    rng = np.random.default_rng(91)
    for dims, rank in ((16, 4), (16, 12)):
        q, _ = np.linalg.qr(rng.standard_normal((dims, rank)))
        centre = rng.standard_normal(dims).astype(np.float64) * 0.1
        factors = rng.uniform(-0.7, -0.05, size=rank).astype(np.float64)
        adapt = Adaptation(centre, q, factors)
        assert (adapt._transform32 is not None) == (rank * 2 >= dims)

        batch = rng.standard_normal((120, dims)).astype(np.float32)
        batch /= np.linalg.norm(batch, axis=1, keepdims=True)
        batch[5] = 0.0  # unusable zero row stays zero

        got_batch = adapt(batch)
        assert np.all(got_batch[5] == 0.0)
        # Single-row live query must match the exact same row in a large batch.
        for idx in (0, 7, 55):
            got_one = adapt(batch[idx : idx + 1])
            np.testing.assert_allclose(got_one[0], got_batch[idx], atol=1e-6, rtol=0.0)

        # Reference float64 adaptation.
        usable = np.linalg.norm(batch, axis=1) > 0
        moved = batch[usable].astype(np.float64) - centre
        moved += ((moved @ q) * factors) @ q.T
        ref = np.zeros_like(batch)
        ref[usable] = (
            moved / np.maximum(np.linalg.norm(moved, axis=1, keepdims=True), 1e-12)
        ).astype(np.float32)
        np.testing.assert_allclose(got_batch, ref, atol=1e-5, rtol=0.0)


def test_decide_together_rejects_non_positive_similarity_and_keeps_given_finite():
    # Both similarities are negative, yet runner-up margin of index 0 is
    # -0.10 - 0.65 * (-0.50) = +0.225 > 0. Must neither recognise nor suggest.
    neg_row = np.asarray([-0.10, -0.50], np.float32)
    [neg_dec] = decide_together([neg_row], [set()], [None], 0.10)
    assert not neg_dec.recognised
    assert np.all(neg_dec.scores == -np.inf)

    # Even with threshold == 0.0 and zero similarity, never recognise.
    zero_row = np.asarray([0.0, -0.20], np.float32)
    [zero_dec] = decide_together([zero_row], [set()], [None], 0.0)
    assert not zero_dec.recognised
    assert np.all(zero_dec.scores == -np.inf)

    # Single-name gallery with non-positive similarity must not mutate input.
    single = np.asarray([-0.15], np.float32)
    before = single.copy()
    [single_dec] = decide_together([single], [set()], [None], 0.0)
    assert not single_dec.recognised
    assert single_dec.scores[0] == -np.inf
    assert np.array_equal(single, before)

    # A given name with negative similarity keeps a finite score (never -inf),
    # while masking non-positive secondary candidates.
    [given_dec] = decide_together([neg_row], [set()], [0], 0.10)
    assert given_dec.recognised
    assert np.isfinite(given_dec.scores[0])
    assert given_dec.scores[1] == -np.inf

    # A neighbour with negative similarity for the held name never outranks it
    # even when its raw margin would exceed the held track's score.
    held_row = np.asarray([0.40, 0.30], np.float32)  # margin 0: 0.205
    rival_neg = np.asarray([-0.10, -0.80], np.float32)  # raw margin 0: +0.42
    [kept_held, no_rival] = decide_together(
        [held_row, rival_neg],
        [{1}, {0}],
        [None, None],
        0.22,
        held=[0, None],
        release=0.04,
    )
    assert kept_held.recognised and kept_held.scores.argmax() == 0
    assert not no_rival.recognised
    assert np.all(no_rival.scores == -np.inf)


def test_calibrate_fold_cache_preserves_exact_answers_while_reusing_folds():
    axes = np.eye(4, dtype=np.float32)
    sightings = [
        NamedSighting(f"{name}-{day}", name, f"2026-10-0{day}", axes[i : i + 1])
        for day in (1, 2, 3)
        for i, name in enumerate(("A", "B", "C", "D"))
    ]
    # `stopped` is asked before every gallery that is built.
    builds = []

    def building():
        builds.append(True)
        return False

    cached = calibrate(sightings, 0.99, seed=1, stopped=building)
    cached_builds = len(builds)

    # Passing a custom compare wrapper bypasses the cache for an exact reference.
    builds.clear()
    uncached = calibrate(
        sightings,
        0.99,
        seed=1,
        compare=lambda q, g: by_embedding(q, g),
        stopped=building,
    )

    assert cached.threshold == uncached.threshold
    assert cached.answers == uncached.answers
    # 3 sessions * 25 draws = 75 uncached builds; only 4 unique 1-stranger sets per session.
    assert len(builds) == 75
    assert cached_builds == 12


def test_the_threshold_check_asks_against_the_gallery_those_sightings_make_alone():
    rng = np.random.default_rng(3)

    def pictures(count):
        return _centred_l2(rng.normal(size=(count, 6)).astype(np.float32), np.zeros(6))

    sightings = [
        NamedSighting(
            f"{name}-{day}-{visit}",
            name,
            f"2026-10-0{day}",
            pictures(3),
            pictures(visit) if visit else None,
        )
        for day in (1, 2, 3)
        for name in ("412", "233", "87", "15", "9")
        for visit in range(2)
    ]
    # A picture that could not be embedded stays a row of zeros in the gallery.
    sightings[0].vectors[1] = 0
    centre = _centre(sightings)
    asked = []

    def compare(query, known):
        alone = Gallery.of(
            [
                other
                for other in sightings
                if other.session != query.session and other.name in known.names
            ],
            centre,
        )
        assert known.names == alone.names
        for built, expected in (
            (known.vectors, alone.vectors),
            (known.owners, alone.owners),
            (known.offsets, alone.offsets),
            (known.bias, alone.bias),
        ):
            np.testing.assert_array_equal(built, expected)
        asked.append(len(known.names))
        return by_embedding(query, known)

    calibrate(sightings, 0.9, compare=compare)

    # Two of five names are withheld wherever all five are asked for.
    assert set(asked) == {3}


def test_a_stopped_threshold_calculation_gives_up_without_a_threshold():
    sightings = herd(range(1, 6))
    assert calibrate(sightings, 0.9).threshold is not None
    asked = []

    def stopped():
        asked.append(True)
        return len(asked) > 2

    assert calibrate(sightings, 0.9, stopped=stopped) == Calibration(None)
    assert len(asked) == 3


def test_balanced_withheld_folds_cover_every_candidate_equally():
    from aidetector.adapters.individuals.scoring import (
        BALANCED_BLOCKS,
        CALIBRATION_ANSWERS_TARGET,
        FOLDS,
        _fold_count,
        _withheld_folds,
    )

    assert _fold_count(10) == FOLDS
    assert _fold_count(CALIBRATION_ANSWERS_TARGET // BALANCED_BLOCKS) == BALANCED_BLOCKS

    for n in range(5, 26):
        candidates = [f"id-{i:02d}" for i in range(n)]
        folds = _withheld_folds(candidates, seed=7, session="2026-10-01", folds=5)
        assert len(folds) == 5
        counts = {name: sum(name in fold for fold in folds) for name in candidates}
        # Every candidate is withheld in exactly 2 of 5 folds (40%).
        assert set(counts.values()) == {2}
        # Interleaved block sizes always leave at least three known candidates.
        assert all(n - len(fold) >= 3 for fold in folds)
        # Deterministic across calls.
        assert folds == _withheld_folds(
            candidates, seed=7, session="2026-10-01", folds=5
        )


def test_cholesky_transform_matches_adaptation_and_falls_back_when_rank_deficient():
    from aidetector.adapters.individuals.scoring import (
        Adaptation,
        _cholesky_transform,
    )

    rng = np.random.default_rng(19)
    dims = 24
    parts = [rng.standard_normal((12, dims)) for _ in range(4)]
    parts = [part - part.mean(axis=0) for part in parts]
    stacked = np.concatenate(parts)
    gram = stacked.T @ stacked
    centre = np.zeros(dims, np.float64)

    adaptation = Adaptation.learnt(parts, centre)
    assert adaptation is not None
    factor = _cholesky_transform(gram)
    assert factor is not None

    vectors = rng.standard_normal((40, dims)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    via_eigh = adaptation(vectors)
    via_chol = vectors @ factor
    via_chol /= np.linalg.norm(via_chol, axis=1, keepdims=True)
    np.testing.assert_allclose(via_chol @ via_chol.T, via_eigh @ via_eigh.T, atol=1e-5)

    # Rank-deficient Gram must return None so callers fall back to eigendecomposition.
    low = rng.standard_normal((48, 6)) @ rng.standard_normal((6, dims))
    assert _cholesky_transform(low.T @ low) is None


def test_fast_calibrate_matches_gallery_reference_on_large_balanced_and_degenerate_herds():
    rng = np.random.default_rng(29)
    for degenerate in (False, True):
        dims = 16
        sub_rank = 4 if degenerate else dims
        basis = rng.standard_normal((sub_rank, dims)).astype(np.float32)
        n_cows = 18
        protos = rng.standard_normal((n_cows, sub_rank)).astype(np.float32) @ basis
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)
        sightings: list[NamedSighting] = []
        idx = 0
        # 12 sessions * 18 cows = 216 asking sightings -> triggers balanced 5-fold
        # and full-rank (or rank-deficient fallback) Gram path (`dev_rows >= dims`).
        for day in range(1, 13):
            for cow in range(n_cows):
                noise = (
                    rng.standard_normal((3, sub_rank)).astype(np.float32) @ basis * 0.12
                )
                vecs = protos[cow] + noise
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                if idx == 0:
                    vecs[1] = 0.0
                later = (
                    protos[cow]
                    + rng.standard_normal((2, sub_rank)).astype(np.float32)
                    @ basis
                    * 0.12
                )
                later /= np.linalg.norm(later, axis=1, keepdims=True)
                sightings.append(
                    NamedSighting(
                        f"s-{idx:04d}",
                        f"cow-{cow:02d}",
                        f"2026-10-{day:02d}",
                        vecs,
                        later=later if idx % 2 == 0 else None,
                        asks=idx % 11 != 0,
                    )
                )
                idx += 1

        fast = calibrate(sightings, 0.99, seed=3)
        ref = calibrate(
            sightings, 0.99, seed=3, compare=lambda q, g: by_embedding(q, g)
        )
        assert len(fast.answers) == len(ref.answers)
        assert fast.threshold is not None and ref.threshold is not None
        assert fast.threshold == pytest.approx(ref.threshold, abs=1e-5)
        for a, b in zip(fast.answers, ref.answers, strict=True):
            assert (a.query_id, a.given, a.predicted, a.stranger) == (
                b.query_id,
                b.given,
                b.predicted,
                b.stranger,
            )
            assert a.score == pytest.approx(b.score, abs=1e-5)


def test_batched_find_outliers_and_suspects_match_edge_cases(monkeypatch):
    from aidetector.adapters.individuals import scoring as scoring_module
    from aidetector.adapters.individuals.scoring import (
        find_outliers,
        find_suspects,
    )

    rng = np.random.default_rng(43)
    dims = 12
    n_cows = 7
    protos = rng.standard_normal((n_cows, dims)).astype(np.float32)
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    sightings: list[NamedSighting] = []
    for c in range(n_cows - 1):
        for day in (1, 2, 3):
            vecs = protos[c] + 0.04 * rng.standard_normal((3, dims)).astype(np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            if c == 0 and day == 1:
                vecs[1] = 0.0
            sightings.append(
                NamedSighting(f"clean-{c}-{day}", f"c{c}", f"2026-10-0{day}", vecs)
            )
    # Cow 6 has only 2 sightings of 1 crop each -> tests 0 < remaining < NEAREST in find_suspects.
    for day in (1, 2):
        vecs = protos[6] + 0.04 * rng.standard_normal((1, dims)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        sightings.append(NamedSighting(f"tiny-6-{day}", "c6", f"2026-10-0{day}", vecs))
    # Mislabelled sighting under c0 that actually looks like c1 (hits outlier + suspect paths).
    poisoned_vecs = protos[1] + 0.03 * rng.standard_normal((3, dims)).astype(np.float32)
    poisoned_vecs /= np.linalg.norm(poisoned_vecs, axis=1, keepdims=True)
    sightings.append(NamedSighting("poison-0", "c0", "2026-10-04", poisoned_vecs))
    # Single-sighting mislabel under c7 that looks like c2 (remaining == 0 in find_suspects).
    solo_vecs = protos[2] + 0.03 * rng.standard_normal((2, dims)).astype(np.float32)
    solo_vecs /= np.linalg.norm(solo_vecs, axis=1, keepdims=True)
    sightings.append(NamedSighting("solo-7", "c7", "2026-10-04", solo_vecs))

    cands = {s.id for s in sightings}
    outliers_full = find_outliers(sightings, cands)
    assert any(o.id == "poison-0" and o.suggested == "c1" for o in outliers_full)

    gallery = Gallery.of(sightings)
    suspects_full = find_suspects(sightings, cands, gallery, 0.25, [])
    assert any(s.id == "poison-0" and s.suggested == "c1" for s in suspects_full)
    assert any(s.id == "solo-7" and s.suggested == "c2" for s in suspects_full)

    # Multi-batch execution must match single-batch execution within float32 tolerance.
    monkeypatch.setattr(scoring_module, "BATCH_ELEMENTS_MAX", 120)
    outliers_batched = find_outliers(sightings, cands)
    assert [(o.id, o.given, o.suggested) for o in outliers_batched] == [
        (o.id, o.given, o.suggested) for o in outliers_full
    ]
    for got, want in zip(outliers_batched, outliers_full, strict=True):
        assert got.own == pytest.approx(want.own, abs=1e-6)
        assert got.other == pytest.approx(want.other, abs=1e-6)
        assert got.second_other == pytest.approx(want.second_other, abs=1e-6)
    suspects_batched = find_suspects(sightings, cands, gallery, 0.25, [])
    assert [(s.id, s.given, s.suggested, s.quarantined) for s in suspects_batched] == [
        (s.id, s.given, s.suggested, s.quarantined) for s in suspects_full
    ]
    for got, want in zip(suspects_batched, suspects_full, strict=True):
        assert got.strength == pytest.approx(want.strength, abs=1e-6)


def test_gallery_of_cholesky_matches_symmetric_adaptation_and_post_usable_bias():
    from aidetector.adapters.individuals.scoring import (
        Adaptation,
        _centre,
        _gallery_bias,
    )

    rng = np.random.default_rng(51)
    for rank_deficient in (False, True):
        dims = 12
        sub_rank = 4 if rank_deficient else dims
        basis = rng.standard_normal((sub_rank, dims)).astype(np.float32)
        n_cows = 6
        protos = rng.standard_normal((n_cows, sub_rank)).astype(np.float32) @ basis
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)
        sightings = [
            NamedSighting(
                f"s-{c}-{rep}",
                f"c{c}",
                f"2026-10-0{rep + 1}",
                (
                    v := protos[c]
                    + 0.1
                    * rng.standard_normal((3, sub_rank)).astype(np.float32)
                    @ basis
                )
                / np.linalg.norm(v, axis=1, keepdims=True),
            )
            for c in range(n_cows)
            for rep in range(4)
        ]
        gal = Gallery.of(sightings)
        centre = _centre(sightings)
        sym = Adaptation.of(sightings, centre)
        assert sym is not None and gal.adaptation is not None
        query = rng.standard_normal((4, dims)).astype(np.float32)
        query /= np.linalg.norm(query, axis=1, keepdims=True)
        # Reconstruct symmetric gallery vectors to verify cosine parity.
        ordered = sorted(sightings, key=lambda s: gal.names.index(s.name))
        sym_vecs = sym(np.concatenate([s.known for s in ordered]))
        sym_gal = Gallery(
            gal.names,
            sym_vecs,
            gal.owners,
            sym,
            gal.offsets,
            _gallery_bias(sym_vecs, gal.offsets),
        )
        np.testing.assert_allclose(
            gal.similarities(query), sym_gal.similarities(query), atol=1e-5
        )
        np.testing.assert_allclose(gal.bias, sym_gal.bias, atol=1e-5)

    # A vector equal to the gallery centre becomes zero after centring and must
    # stay excluded from `_gallery_bias` probes.
    v0 = np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)
    v1 = np.array([[0.0, 1.0, 0.0, 0.0]], np.float32)
    midpoint = (v0[0] + v1[0]) / 2.0
    edge = [
        NamedSighting("a1", "A", "2026-10-01", v0),
        NamedSighting("a2", "A", "2026-10-02", v0 * 0.99 + v1 * 0.01),
        NamedSighting("b1", "B", "2026-10-01", v1),
        NamedSighting("c1", "C", "2026-10-01", midpoint[None]),
    ]
    edge_gal = Gallery.of(edge, centre=midpoint)
    np.testing.assert_allclose(
        edge_gal.bias, _gallery_bias(edge_gal.vectors, edge_gal.offsets), atol=1e-6
    )


def test_calibrate_with_subset_shares_balanced_folds_and_matches_small_regime():
    from collections import Counter

    from aidetector.adapters.individuals.scoring import (
        Calibration,
        calibrate_with_subset,
    )

    rng = np.random.default_rng(61)
    # 1) Small regime (<200 subset asking): exact parity with separate calibrate calls.
    dims = 12
    protos = rng.standard_normal((12, dims)).astype(np.float32)
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    small: list[NamedSighting] = []
    small_sub: set[str] = set()
    for day in range(1, 5):
        for c in range(12):
            v = protos[c] + 0.18 * rng.standard_normal((2, dims)).astype(np.float32)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            sid = f"sm-{day}-{c}"
            if (day + c) % 2 == 0:
                small_sub.add(sid)
            small.append(NamedSighting(sid, f"c{c:02d}", f"2026-10-0{day}", v))
    p_small, s_small = calibrate_with_subset(small, small_sub, 0.99, seed=1)
    p_ref = calibrate(small, 0.99, seed=1)
    s_ref = calibrate(
        [
            NamedSighting(
                s.id, s.name, s.session, s.vectors, s.later, s.id in small_sub
            )
            for s in small
        ],
        0.99,
        seed=1,
    )
    assert p_small.threshold == pytest.approx(p_ref.threshold, abs=1e-6)
    assert s_small.threshold == pytest.approx(s_ref.threshold, abs=1e-6)
    assert len(p_small.answers) == len(p_ref.answers)
    assert len(s_small.answers) == len(s_ref.answers)

    # 2) Balanced regime (>=200 asking in both): single 5-fold pass keeps exact
    # 2/5 stranger balance on both populations and honours `stopped`.
    protos_big = rng.standard_normal((36, dims)).astype(np.float32)
    protos_big /= np.linalg.norm(protos_big, axis=1, keepdims=True)
    big: list[NamedSighting] = []
    big_sub: set[str] = set()
    idx = 0
    for day in range(1, 13):
        for c in range(36):
            v = protos_big[c] + 0.18 * rng.standard_normal((2, dims)).astype(np.float32)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            sid = f"bg-{idx:04d}"
            if idx % 2 == 0:
                big_sub.add(sid)
            big.append(NamedSighting(sid, f"c{c:02d}", f"2026-10-{day:02d}", v))
            idx += 1
    p_big, s_big = calibrate_with_subset(big, big_sub, 0.99, seed=1)
    assert p_big.threshold is not None and s_big.threshold is not None
    for ans in (p_big.answers, s_big.answers):
        assert set(Counter(a.query_id for a in ans).values()) == {5}
        assert set(Counter(a.query_id for a in ans if a.stranger).values()) == {2}

    checks = 0

    def stop_soon() -> bool:
        nonlocal checks
        checks += 1
        return checks > 2

    assert calibrate_with_subset(big, big_sub, 0.99, seed=1, stopped=stop_soon) == (
        Calibration(None),
        Calibration(None),
    )
    assert checks == 3
