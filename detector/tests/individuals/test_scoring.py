"""Comparing sightings with named individuals, on made-up embeddings."""

import numpy as np
import pytest

from aidetector.individuals import scoring
from aidetector.individuals.scoring import (
    DAMPING,
    Adaptation,
    Gallery,
    centre_of,
    runner_up_margin,
    usable,
)
from tests.individuals.helpers import direction, embedded


def best(gallery, query):
    [row] = gallery.similarities([np.stack([query])])
    return gallery.names[runner_up_margin(row).argmax()]


def test_a_sighting_is_most_alike_to_the_name_with_the_two_nearest_pictures():
    gallery = Gallery.of(
        [
            embedded("412", 1, direction(1, 0, 0), direction(0.6, 0.8, 0)),
            embedded("233", 1, direction(0.9, 0, 0.1), direction(0.9, 0.1, 0)),
            embedded("87", 1, direction(0, 0, 1)),
        ]
    )
    query = direction(1, 0, 0)
    [row] = gallery.similarities([np.stack([query, query])])
    nearest = {
        "412": (1 + 0.6) / 2,
        "233": (direction(0.9, 0, 0.1)[0] + direction(0.9, 0.1, 0)[0]) / 2,
        # One with a single picture is compared with that.
        "87": 0,
    }
    # What each resembles everyone is taken off.
    assert row + gallery.bias == pytest.approx(
        [nearest[name] for name in gallery.names], abs=1e-6
    )


def test_a_close_runner_up_lowers_the_score_of_the_best():
    assert runner_up_margin(np.asarray([0.2, 0.9, 0.1], np.float32)) == pytest.approx(
        [0.2 - 0.65 * 0.9, 0.9 - 0.65 * 0.2, 0.1 - 0.65 * 0.9]
    )
    assert runner_up_margin(np.asarray([0.9], np.float32)) == pytest.approx([0.9])


def test_once_an_individual_is_named_on_two_occasions_the_light_no_longer_decides():
    # Dimensions: the place's look, daylight, and one per individual.
    at_night_412 = embedded("412", 1, direction(3, -1, 1, 0, 0))
    by_day_233 = embedded("233", 2, direction(3, 1, 0, 1, 0))
    by_day_87 = embedded("87", 1, direction(3, 1, 0, 0, 1))
    at_night_87 = embedded("87", 2, direction(3, -1, 0, 0, 1))
    by_day_412 = direction(3, 1, 1, 0, 0)

    once = Gallery.of([at_night_412, by_day_233, by_day_87])
    twice = Gallery.of([at_night_412, by_day_233, by_day_87, at_night_87])

    assert best(once, by_day_412) != "412"
    assert best(twice, by_day_412) == "412"


@pytest.mark.parametrize(
    ("names", "dims"),
    [(3, 64), (30, 64), (60, 64)],
    ids=["few directions", "half of them", "all of them"],
)
def test_the_adaptation_damps_what_varies_between_sightings_of_one_name(names, dims):
    random = np.random.default_rng(names)
    sightings = [
        embedded(f"{name:02d}", day, direction(*random.standard_normal(dims)))
        for name in range(names)
        for day in (1, 2, 3)
    ]
    centre = centre_of(sightings)
    adaptation = Adaptation.of(sightings, centre)
    assert adaptation is not None
    # As in the definition, by a singular value decomposition.
    means = np.stack([sighting.mean for sighting in sightings]).reshape(names, 3, dims)
    differing = (means - means.mean(axis=1, keepdims=True)).reshape(-1, dims)
    _, values, directions = np.linalg.svd(differing, full_matrices=False)
    kept = values > values[0] * 1e-5
    variance, directions = values[kept] ** 2 / len(differing), directions[kept]
    floor = DAMPING * variance.mean()
    scale = np.sqrt(floor / (variance + floor)) - 1
    query = np.stack([direction(*random.standard_normal(dims)) for _ in range(5)])
    moved = query - centre
    expected = moved + (moved @ directions.T * scale) @ directions
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert adaptation(query) == pytest.approx(expected, abs=1e-5)


def test_one_that_resembles_everyone_is_less_like_each():
    # 9 lies between the others, so everyone finds her alike.
    herd = [
        embedded("1", 1, direction(1, 0, 0, 0.5)),
        embedded("2", 1, direction(0, 1, 0, 0.5)),
        embedded("3", 1, direction(0, 0, 1, 0.5)),
        embedded("9", 1, direction(1, 1, 1, 0.5)),
    ]
    gallery = Gallery.of(herd)
    assert gallery.bias.argmax() == 3
    assert gallery.bias.sum() == pytest.approx(0, abs=1e-6)
    # Between two there is no everyone.
    assert not Gallery.of(herd[:2]).bias.any()


def test_many_sightings_are_compared_in_batches_with_the_same_result(monkeypatch):
    random = np.random.default_rng(1)
    gallery = Gallery.of(
        [
            embedded(
                str(name), day, *(direction(*random.standard_normal(8)) for _ in "ab")
            )
            for name in range(5)
            for day in (1, 2)
        ]
    )
    queries = [
        np.stack([direction(*random.standard_normal(8)) for _ in range(count)])
        for count in (1, 3, 2, 4, 1)
    ]
    at_once = gallery.similarities(queries)
    monkeypatch.setattr(scoring, "SIMILARITIES_MAX", 50)
    assert gallery.similarities(queries) == pytest.approx(at_once, abs=1e-6)
    for query, row in zip(queries, at_once, strict=True):
        assert gallery.similarities([query])[0] == pytest.approx(row, abs=1e-6)


def test_a_gallery_of_nobody_is_alike_to_nobody():
    gallery = Gallery.of(())
    assert gallery.names == ()
    assert gallery.similarities([np.ones((2, 8), np.float32)]).shape == (1, 0)


def test_only_pictures_a_model_gave_a_direction_can_be_compared():
    vectors = np.asarray([[1, 0], [0, 0], [np.nan, 1], [np.inf, 0], [0, 1]], np.float32)
    assert usable(vectors).tolist() == [[1, 0], [0, 1]]


@pytest.mark.parametrize("rank_deficient", [False, True])
def test_cholesky_gallery_matches_symmetric_eigendecomposition(rank_deficient):
    rng = np.random.default_rng(7)
    n_cows, dims = 12, 16
    if rank_deficient:
        centers = rng.standard_normal((n_cows, 4)) @ rng.standard_normal((4, dims))
    else:
        centers = rng.standard_normal((n_cows, dims))
    centers = (centers / np.linalg.norm(centers, axis=1, keepdims=True)).astype(
        np.float32
    )
    sightings = [
        embedded(
            f"cow-{i % n_cows}",
            (i // n_cows) + 1,
            *(
                (lambda v: v / np.linalg.norm(v))(
                    centers[i % n_cows]
                    + 0.2 * rng.standard_normal(dims).astype(np.float32)
                )
                for _ in range(3)
            ),
        )
        for i in range(n_cows * 4)
    ]
    gallery = Gallery.of(sightings)
    ordered = sorted(sightings, key=lambda s: s.name)
    sym = Adaptation.of(ordered, centre_of(ordered), symmetric=True)
    assert sym is not None
    sym_vecs = sym(np.concatenate([s.vectors for s in ordered]))
    sym_gallery = Gallery(
        gallery.names,
        sym_vecs,
        gallery.offsets,
        sym,
        scoring._bias(sym_vecs, gallery.offsets),
    )
    queries = [
        (lambda x: (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32))(
            rng.standard_normal((3, dims))
        )
        for _ in range(5)
    ]
    np.testing.assert_allclose(
        gallery.similarities(queries), sym_gallery.similarities(queries), atol=1e-5
    )
