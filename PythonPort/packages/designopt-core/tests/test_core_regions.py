"""Check labeled-sample boundaries, distance selections, point paths, and region searches.

A boundary sample is a sample whose nearest neighbor has the opposite label. Small point sets
on lines give analytic distances, rankings, and paths.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

from designopt.core.geometry import Box
from designopt.core.regions import (
    DistanceMetricError,
    boundary_samples,
    closest_points_with_different_labels,
    grow_positive_label_region,
    prepare_distance_metric,
    region_limit_line_search,
    select_max_distance,
    sort_min_distance,
)


def test_cross_label_neighbors_are_the_boundary_samples() -> None:
    samples = np.array([[0.0], [1.0], [3.0], [4.0]])
    labels = np.array([False, False, True, True])
    assert_array_equal(
        closest_points_with_different_labels(samples, labels), [False, True, True, False]
    )
    assert np.all(boundary_samples(samples, labels)[[1, 2]])
    assert not np.any(boundary_samples(samples, np.ones(4, dtype=bool)))


def test_boundary_discovery_selects_calculated_opposite_neighbors() -> None:
    """Each point marks its nearest opposite-label point, here 1, 0, 1, 4, 9, and 16.

    No point marks 25, because the only point that could, 16, is closer to 9.
    """
    actual = closest_points_with_different_labels(
        np.array([[0.0], [1.0], [4.0], [9.0], [16.0], [25.0]]),
        np.array([False, True, False, True, False, True]),
        metric="euclidean",
        maximum_pairwise_distances=1,
    )
    assert_array_equal(actual, [True, True, True, True, True, False])


def test_boundary_discovery_chunking_is_exact_for_every_default_metric() -> None:
    """Block-wise minimum distances select the same neighbors as a complete distance matrix."""
    samples = np.random.default_rng(20260823).normal(size=(23, 4))
    labels = np.array([False, True] * 11 + [False])
    metrics = ("euclidean", "seuclidean", "cityblock", "chebyshev", "mahalanobis")
    for metric in metrics:
        dense = closest_points_with_different_labels(
            samples, labels, metric=metric, maximum_pairwise_distances=None
        )
        for maximum in (1, 7, 31):
            chunked = closest_points_with_different_labels(
                samples, labels, metric=metric, maximum_pairwise_distances=maximum
            )
            assert_array_equal(chunked, dense)
    assert_array_equal(
        boundary_samples(samples, labels, metrics, maximum_pairwise_distances=7),
        boundary_samples(samples, labels, metrics, maximum_pairwise_distances=None),
    )
    with pytest.raises(ValueError, match="maximum_pairwise_distances"):
        closest_points_with_different_labels(samples, labels, maximum_pairwise_distances=0)


def test_pooled_boundary_metric_is_independent_of_block_size() -> None:
    samples = np.array([[0, 0], [0, 2], [1, 0], [1.5, 2]])
    labels = np.array([True, True, False, False])
    for maximum in (1, 100):
        result = closest_points_with_different_labels(
            samples,
            labels,
            metric="seuclidean",
            distance_options={"V": [1, 4]},
            maximum_pairwise_distances=maximum,
        )
        assert_array_equal(result, [True, True, True, False])
        pooled = closest_points_with_different_labels(
            samples, labels, metric="seuclidean", maximum_pairwise_distances=maximum
        )
        assert_array_equal(pooled, [True, True, True, True])
    assert_array_equal(
        boundary_samples([[0, 0], [1, 0]], [True, False], degenerate_distance_policy="euclidean"),
        [True, True],
    )


@pytest.mark.parametrize("metric", ["seuclidean", "mahalanobis"])
def test_singular_distance_estimation_requires_explicit_fallback(metric: str) -> None:
    """Collinear samples have zero variance in the second coordinate."""
    samples = np.array([[0, 0], [1, 0], [2, 0]])
    labels = np.array([True, False, False])
    with pytest.raises(ValueError, match="singular"):
        closest_points_with_different_labels(samples, labels, metric=metric)
    expected = closest_points_with_different_labels(samples, labels)
    assert_array_equal(
        closest_points_with_different_labels(
            samples, labels, metric=metric, degenerate_distance_policy="euclidean"
        ),
        expected,
    )
    with pytest.raises(ValueError, match="singular"):
        select_max_distance(samples[:1], samples[1:], metric=metric)
    assert_array_equal(
        select_max_distance(
            samples[:1], samples[1:], metric=metric, degenerate_distance_policy="euclidean"
        ),
        [1, 0],
    )
    with pytest.raises(ValueError, match="singular"):
        sort_min_distance(samples, metric=metric)


def test_public_metric_preparation_has_analytic_pooled_scale_and_covariance() -> None:
    """The sample column variances with divisor n - 1 are 0.5625 and 4/3.

    The four axis points have covariance diag(2/3, 2/3), whose inverse is diag(1.5, 1.5).
    """
    metric, options = prepare_distance_metric([[0, 0], [0, 2], [1, 0], [1.5, 2]], "seuclidean")
    assert metric == "seuclidean"
    assert_allclose(options["V"], [0.5625, 4 / 3], atol=1e-14)
    metric, options = prepare_distance_metric([[-1, 0], [1, 0], [0, -1], [0, 1]], "mahalanobis")
    assert_allclose(options["VI"], [[1.5, 0], [0, 1.5]], atol=1e-14)
    assert_allclose(
        cdist([[0, 0]], [[1, 0], [0, 2]], metric=metric, **options),
        [[np.sqrt(1.5), np.sqrt(6)]],
        atol=1e-14,
    )


@pytest.mark.parametrize(
    ("metric", "options", "token"),
    [
        ("seuclidean", {"V": [1, 0]}, "V"),
        ("seuclidean", {"V": [1 + 1j, 2]}, "V"),
        ("mahalanobis", {"VI": [[1, 1], [0, 1]]}, "VI"),
        ("mahalanobis", {"VI": [[1, 0], [0, -1]]}, "VI"),
    ],
)
def test_distance_preparation_does_not_repair_invalid_supplied_parameters(
    metric: str, options: dict[str, object], token: str
) -> None:
    with pytest.raises(ValueError, match=token):
        prepare_distance_metric(
            [[0, 0], [1, 1]], metric, options, degenerate_distance_policy="euclidean"
        )


@pytest.mark.parametrize("operation", ["path", "selection", "boundary"])
def test_undefined_cosine_distances_raise_owned_error(operation: str) -> None:
    """The zero vector has no direction, so its cosine distance is undefined."""
    with pytest.raises(DistanceMetricError, match="cosine"):
        if operation == "path":
            sort_min_distance([[0.0], [1.0]], normalize_dimensions=False, metric="cosine")
        elif operation == "selection":
            select_max_distance(
                [[1.0]], [[0.0], [2.0]], normalize_dimensions=False, metric="cosine"
            )
        else:
            closest_points_with_different_labels([[0.0], [1.0]], [False, True], metric="cosine")


def test_normalization_cannot_silently_erase_finite_cosine_path() -> None:
    """Normalization maps the first row to the origin, where cosine distance is undefined."""
    with pytest.raises(DistanceMetricError, match="cosine"):
        sort_min_distance([[1.0, 1.0], [2.0, 3.0]], metric="cosine")
    order, distances = sort_min_distance(
        [[1.0, 1.0], [2.0, 3.0]], normalize_dimensions=False, metric="cosine"
    )
    assert set(order) == {0, 1}
    assert np.all(np.isfinite(distances))


def test_unrepresentable_euclidean_distance_raises_owned_error() -> None:
    """The separation 2e308 exceeds the float64 maximum of 1.8e308."""
    with pytest.raises(DistanceMetricError, match="euclidean"):
        sort_min_distance([[-1e308], [1e308]], normalize_dimensions=False)


def test_farthest_selection_orders_rows_by_nearest_selected_distance() -> None:
    """From reference 0, the farthest row is 0.9; then 0.5 is 0.4 from the enlarged set."""
    assert_array_equal(
        select_max_distance([[0]], [[0.1], [0.9], [0.5]], 2, normalize_dimensions=False),
        [1, 2],
    )


def test_farthest_selection_in_two_dimensions_and_zero_count() -> None:
    """The row (0, 2) is 2 from the origin; then (1, 0) is 1 from the origin."""
    selected = select_max_distance(
        [[0.0, 0.0]], [[0.5, 0.0], [1.0, 0.0], [0.0, 2.0]], 2, normalize_dimensions=False
    )
    assert_array_equal(selected, [2, 1])
    assert select_max_distance([[0.0]], [[1.0]], 0).size == 0


def test_scaled_max_distance_uses_one_fixed_reference_population() -> None:
    """Greedy scaled metrics keep the standardization of the initial population.

    The Mahalanobis selection is invariant to a common translation of all rows.
    """
    reference = np.array(
        [
            [-0.5762584752544087, 0.42468119523264947, 0.795246905827343],
            [-1.1405324759339759, -1.5294776768231393, 0.6461033359002301],
        ]
    )
    query = np.array(
        [
            [0.5568911881106291, 4.083468421018759, -0.20243025563915135],
            [-0.08665673205129665, -2.1799982425591726, -0.30142982329985796],
            [-0.2801391698090735, 2.7315074794437892, 0.1018648994039858],
            [0.6730641584696171, 3.835862687872905, 0.3225982931084506],
            [-0.8257144332105302, 4.2666124462232595, 0.02366272371876829],
            [1.0316388475594127, -0.6931483493818547, 0.040590897346737306],
        ]
    )
    mahalanobis = select_max_distance(
        reference, query, 3, normalize_dimensions=False, metric="mahalanobis"
    )
    assert_array_equal(mahalanobis, [0, 1, 5])
    assert_array_equal(
        select_max_distance(
            reference + 1e9, query + 1e9, 3, normalize_dimensions=False, metric="mahalanobis"
        ),
        mahalanobis,
    )
    assert_array_equal(
        select_max_distance(reference, query, 3, normalize_dimensions=False, metric="seuclidean"),
        [0, 1, 4],
    )


def test_max_distance_handles_singular_fixed_covariance() -> None:
    """The pseudoinverse inverts only the nonzero covariance direction of collinear rows."""
    selection = select_max_distance(
        [[0.0, 0.0]],
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
        4,
        normalize_dimensions=False,
        metric="mahalanobis",
        degenerate_distance_policy="pseudoinverse",
    )
    assert_array_equal(selection[:2], [3, 1])
    assert_array_equal(np.sort(selection), [0, 1, 2, 3])


@pytest.mark.parametrize("normalize", [True, False])
def test_path_from_first_point_visits_line_points_in_nearest_order(normalize: bool) -> None:
    """Normalization divides the unit gaps by the range 3."""
    order, distance = sort_min_distance(
        [[0.0], [3.0], [1.0], [2.0]], n_initial_points=1, normalize_dimensions=normalize
    )
    assert_array_equal(order, [0, 2, 3, 1])
    assert_allclose(distance, [0, 1 / 3, 1 / 3, 1 / 3] if normalize else [0, 1, 1, 1], atol=1e-12)


@pytest.mark.parametrize("width", [1, 1_000])
def test_single_point_path_has_zero_distance(width: int) -> None:
    order, distances = sort_min_distance(np.full((1, width), 2.0))
    assert_array_equal(order, [0])
    assert_allclose(distances, [0.0], atol=1e-12)


def test_path_through_unit_spaced_line_has_unit_segments() -> None:
    rows = np.arange(128, dtype=np.float64)[:, None]
    order, distances = sort_min_distance(rows, n_initial_points=1, normalize_dimensions=False)
    assert set(order) == set(range(128))
    assert_allclose(distances[1:], 1.0, atol=1e-12)


def test_wide_point_path_segments_have_euclidean_length() -> None:
    """Unit steps in 1,000 coordinates have length sqrt(1000)."""
    rows = np.repeat(np.array([[0.0], [1.0], [2.0]]), 1_000, axis=1)
    order, distances = sort_min_distance(rows, n_initial_points=1, normalize_dimensions=False)
    assert set(order) == {0, 1, 2}
    assert_allclose(distances[1:], np.sqrt(1_000.0), atol=1e-12)


def test_positive_region_growth_uses_normalized_nearest_distance() -> None:
    expanded, labels = grow_positive_label_region(
        [[0.5, 0.5], [0.8, 0.5]],
        np.array([True, False]),
        Box(np.zeros(2), np.ones(2)),
        0.1,
    )
    assert_allclose(expanded, [[0.5, 0.5], [0.7, 0.5], [0.8, 0.5], [0.9, 0.5]])
    assert_array_equal(labels, [True, False, False, False])


def test_region_growth_is_invariant_to_coordinate_units() -> None:
    samples = np.array([[0.2, 0.3], [0.7, 0.8]])
    labels = np.array([True, False])
    base, base_labels = grow_positive_label_region(samples, labels, Box([0, 0], [1, 1]), 0.1)
    scale = np.array([1e4, 0.01])
    transformed, transformed_labels = grow_positive_label_region(
        samples * scale, labels, Box([0, 0], scale), 0.1
    )
    assert_allclose(transformed / scale, base, atol=1e-14)
    assert_array_equal(transformed_labels, base_labels)


@pytest.mark.parametrize(
    ("options", "width"),
    [
        ({"max_iterations": 25, "tolerance": 1e-9}, 1e-8),
        ({"max_iterations": 12, "first_search": "linear", "tolerance": 1e-3}, 1e-3 + 1e-12),
    ],
    ids=["bracketing", "linear"],
)
def test_region_line_search_brackets_the_analytic_boundary(
    options: dict[str, object], width: float
) -> None:
    """The step from 0.2 along +1 leaves x <= 0.6 at the step length 0.4.

    The bracket width bound allows for the iteration limit when the tolerance is not reached.
    """
    inside, outside = region_limit_line_search(
        lambda points: points[:, 0] <= 0.6, [[0.2]], [[1.0]], Box([0.0], [1.0]), **options
    )
    assert outside is not None
    assert inside[0] <= 0.4 <= outside[0]
    assert outside[0] - inside[0] <= width


def test_region_line_search_with_zero_direction_has_no_outside_step() -> None:
    space = Box([0.0], [1.0])
    zero, absent = region_limit_line_search(None, [[0.2]], [[0.0]], space)
    assert_allclose(zero, [0.0], rtol=1e-12, atol=1e-12)
    assert absent is None
    with pytest.raises(ValueError, match="positive and finite"):
        region_limit_line_search(None, [[0.2]], [[1.0]], space, tolerance=np.inf)
