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
    calibrate,
    decide_together,
    find_outliers,
    self_set_threshold,
    threshold_for,
    unset_threshold_summary,
    with_coat,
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

    surest, beside_it, alone = decide_together(rows, beside, [None] * 3, 0.3)

    assert surest.recognised and surest.scores.argmax() == 1
    # 412 stands beside it, so 233 is left without a close runner-up.
    assert beside_it.recognised and beside_it.scores.argmax() == 0
    assert beside_it.scores[1] == -np.inf
    # Alone, 412 and 233 are too close to call.
    assert not alone.recognised and alone.scores.argmax() == 1


def test_a_name_a_person_gave_stands_and_is_decided_first():
    rows = [
        np.asarray([0.2, 0.9], np.float32),
        np.asarray([0.1, 0.5], np.float32),
    ]

    sure, named = decide_together(rows, [{1}, {0}], [None, 1], 0.3)

    assert named.recognised and named.scores.argmax() == 1
    # The one a person named 412 stands beside it: it can't be 412 too.
    assert not sure.recognised and sure.scores[1] == -np.inf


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


def test_a_coat_check_compares_with_the_saved_pictures_of_the_likeliest_names():
    turned = NamedSighting(
        "turned",
        "412",
        "2026-10-02",
        np.stack([unit(0.2, 1, 0)]),
        # Her later pictures look most like the sighting, but were not saved.
        np.stack([unit(1, 0, 0)]),
    )
    gallery = Gallery.of(
        [
            sighting("412", 1, unit(1, 0.4, 0), unit(1, 0.1, 0), unit(1, 0.3, 0)),
            turned,
            sighting("233", 1, unit(0.6, 0, 1)),
            sighting("87", 1, unit(0.3, 0, 1)),
            sighting("15", 1, unit(0, 0, 1)),
        ]
    )
    asked = np.stack([unit(1, 0, 0), unit(1, 0.1, 0)])

    chosen = gallery.shortlist(asked, gallery.similarities(asked))

    # The three names most like the sighting, best first, each with her three
    # saved pictures most like it.
    assert [gallery.names[owner] for owner in chosen] == ["412", "233", "87"]
    assert chosen[gallery.names.index("412")] == [
        ("412 on day 1", 1),
        ("412 on day 1", 2),
        ("412 on day 1", 0),
    ]
    assert chosen[gallery.names.index("233")] == [("233 on day 1", 0)]


def test_shared_coat_details_settle_what_the_embedding_leaves_too_close_to_call():
    # Similarities to 233 and 412.
    row = np.asarray([0.68, 0.7], np.float32)
    [unsure] = decide_together([row], [set()], [None], 0.3)
    assert not unsure.recognised

    # Details beyond a hundred count no further.
    fused = with_coat(row, {0: 150, 1: 10})
    np.testing.assert_allclose(fused, [0.88, 0.72])
    [sure] = decide_together([fused], [set()], [None], 0.3)
    assert sure.recognised and sure.scores.argmax() == 0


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
    plain = self_set_threshold(herd([1, 2]), 0.99)
    assert plain is not None

    def compare(sighting, known):
        # Every sighting shares all its coat details with her own name only.
        similarities = known.similarities(sighting.vectors)
        if sighting.name not in known.names:
            return similarities
        return with_coat(similarities, {known.names.index(sighting.name): 100})

    assert self_set_threshold(herd([1, 2]), 0.99, compare=compare) == pytest.approx(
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
        gallery.names, gallery.vectors, gallery.owners, adaptation=gallery.adaptation
    )
    np.testing.assert_allclose(manual.similarities(queries[1]), expected[1], atol=1e-6)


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
    suspects = find_suspects(all_items, cands, gallery, 0.35, [])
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
            gallery_wide_counts.add(
                sum(1 for sighting_id, _ in gallery.pictures if sighting_id == "wide")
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
