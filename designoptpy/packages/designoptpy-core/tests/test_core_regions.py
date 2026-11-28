# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check labeled-sample boundaries, distance selections, point paths, and region searches.

Boundary discovery marks samples selected as nearest opposite-label neighbors. Small point sets
on lines give analytic distances, rankings, and paths.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.regions import (
    DistanceMetricError,
    boundary_samples,
    closest_points_with_different_labels,
    prepare_distance_metric,
    region_limit_line_search,
    select_max_distance,
    sort_min_distance,
)


def test_cross_label_neighbors_are_the_boundary_samples() -> None:
    """Check cross label neighbors are the boundary samples.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    On the line, samples at 1 and 3 separate the two label groups. A single label has no
    opposite-label neighbor.

    Regression: Boundary discovery must handle cross-label and uniform-label sets.
    """
    samples = np.array([[0.0], [1.0], [3.0], [4.0]])
    labels = np.array([False, False, True, True])
    assert_array_equal(
        closest_points_with_different_labels(samples, labels), [False, True, True, False]
    )
    assert np.all(boundary_samples(samples, labels)[[1, 2]])
    assert not np.any(boundary_samples(samples, np.ones(4, dtype=bool)))


def test_boundary_discovery_selects_calculated_opposite_neighbors() -> None:
    """Check boundary discovery selects calculated opposite neighbors.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each point marks its nearest opposite-label point, here 1, 0, 1, 4, 9, and 16.

    No point marks 25, because the only point that could, 16, is closer to 9.

    Regression: Blocked discovery must find each nearest opposite-label point.
    """
    actual = closest_points_with_different_labels(
        np.array([[0.0], [1.0], [4.0], [9.0], [16.0], [25.0]]),
        np.array([False, True, False, True, False, True]),
        metric="euclidean",
        maximum_pairwise_distances=1,
    )
    assert_array_equal(actual, [True, True, True, True, True, False])


def test_boundary_discovery_chunking_is_exact_for_every_default_metric() -> None:
    """Check boundary discovery chunking is exact for every default metric.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Block-wise minimum distances select the same neighbors as a complete distance matrix.

    Regression: Boundary blocking must keep labels and reject a zero budget.
    """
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
    """Check pooled boundary metric is independent of block size.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Fixed variance [1, 4] and pooled sample variance give different known selections, each
    independent of block size.

    Regression: Scaled boundary metrics must not estimate statistics separately within each block.
    """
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


def test_boundary_statistics_reach_only_the_metric_that_uses_them() -> None:
    """Check boundary statistics reach only the metric that uses them.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Two rows have zero pooled variance in the second coordinate.

    The explicit variance V reaches only standardized Euclidean distance, and the explicit inverse
    covariance VI reaches only Mahalanobis distance. The other default metrics would reject either
    keyword.

    Regression: Pooled metric options must not leak into distance functions that reject them.
    """
    assert_array_equal(
        boundary_samples(
            [[0, 0], [1, 0]], [True, False], distance_options={"V": [1, 1], "VI": np.eye(2)}
        ),
        [True, True],
    )


@pytest.mark.parametrize("metric", ["seuclidean", "mahalanobis"])
def test_singular_distance_estimation_raises_and_names_an_explicit_metric(metric: str) -> None:
    """Check singular distance estimation raises and names an explicit metric.

    Parameters
    ----------
    metric : str
        Distance metric selected for the stated statistic or validation case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Collinear samples have zero variance in the second coordinate.

    Regression: Singular metric estimates must raise rather than change metrics.
    """
    samples = np.array([[0, 0], [1, 0], [2, 0]])
    labels = np.array([True, False, False])
    with pytest.raises(ValueError, match=r"singular.*'euclidean'"):
        closest_points_with_different_labels(samples, labels, metric=metric)
    with pytest.raises(ValueError, match="singular"):
        select_max_distance(samples[:1], samples[1:], metric=metric)
    with pytest.raises(ValueError, match="singular"):
        sort_min_distance(samples, metric=metric)


def test_public_metric_preparation_has_analytic_pooled_scale_and_covariance() -> None:
    """Check public metric preparation has analytic pooled scale and covariance.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The sample column variances with divisor n - 1 are 0.5625 and 4/3.

    The four axis points have covariance diag(2/3, 2/3), whose inverse is diag(1.5, 1.5).

    Regression: Pooled metric statistics must retain their analytic values.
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
    ("metric", "spelling"),
    [
        ("seuclidean", "se"),
        ("seuclidean", "s"),
        ("seuclidean", "test_seuclidean"),
        ("mahalanobis", "mahal"),
        ("mahalanobis", "mah"),
        ("mahalanobis", "test_mahalanobis"),
        ("euclidean", "euclid"),
        ("euclidean", "eu"),
        ("euclidean", "e"),
        ("sqeuclidean", "sqeuclid"),
        ("sqeuclidean", "sqe"),
        ("cityblock", "cblock"),
        ("cityblock", "cb"),
        ("cityblock", "c"),
        ("chebyshev", "chebychev"),
        ("chebyshev", "cheby"),
        ("chebyshev", "cheb"),
        ("chebyshev", "ch"),
        ("minkowski", "pnorm"),
        ("minkowski", "mi"),
        ("minkowski", "m"),
        ("cosine", "cos"),
        ("correlation", "co"),
        ("jensenshannon", "js"),
        ("hamming", "matching"),
        ("hamming", "hamm"),
        ("hamming", "ha"),
        ("hamming", "h"),
        ("jaccard", "jacc"),
        ("jaccard", "ja"),
        ("jaccard", "j"),
    ],
)
@pytest.mark.parametrize("supplied", [False, True], ids=["pooled", "supplied"])
def test_metric_aliases_measure_the_distances_of_their_metric_name(
    metric: str, spelling: str, supplied: bool
) -> None:
    """Check that a SciPy alias or ``test_`` form measures the distances of its metric name.

    Parameters
    ----------
    metric : str
        SciPy metric name.
    spelling : str
        SciPy alias or ``test_`` form of ``metric``.
    supplied : bool
        True supplies ``V`` and ``VI``. False lets the preparation estimate them from the pooled
        rows.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The preparation uses all six rows, but the distances use only rows 0 to 1 against rows 2
    to 4. Without the prepared ``V`` or ``VI``, SciPy estimates them from these five rows, and
    a supplied value is lost. Both change the standardized Euclidean and Mahalanobis
    distances. The ``test_`` forms run the SciPy reference implementation written in Python,
    whose rounding can differ in the last bit, so the comparison uses a relative tolerance.

    Regression: An alias or a ``test_`` form skipped the preparation and the checks of its
    metric name, so it measured another distance than the metric name.
    """
    pooled = np.array(
        [
            [0.5, 1.0, 2.0],
            [1.5, 3.0, 0.5],
            [0.8, 0.2, 1.1],
            [2.0, 2.5, 0.3],
            [1.1, 0.6, 1.9],
            [0.3, 1.8, 0.7],
        ]
    )
    options = {"V": [1.0, 4.0, 9.0], "VI": np.diag([1.0, 0.25, 4.0])} if supplied else None
    first, second = pooled[:2], pooled[2:5]
    name, name_options = prepare_distance_metric(pooled, metric, options)
    alias, alias_options = prepare_distance_metric(pooled, spelling, options)
    assert_allclose(
        cdist(first, second, metric=alias, **alias_options),
        cdist(first, second, metric=name, **name_options),
        rtol=1e-14,
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("metric", "options", "token"),
    [
        ("seuclidean", {"V": [1, 0]}, "V"),
        ("seuclidean", {"V": [1 + 1j, 2]}, "V"),
        ("mahalanobis", {"VI": [[1, 1], [0, 1]]}, "VI"),
        ("mahalanobis", {"VI": [[1, 0], [0, -1]]}, "VI"),
        ("mahalanobis", {"VI": [[1, 0], [0, 1e-14]]}, "ill-conditioned"),
    ],
    ids=["zero-variance", "complex-variance", "asymmetric", "indefinite", "ill-conditioned"],
)
def test_distance_preparation_does_not_repair_invalid_supplied_parameters(
    metric: str, options: dict[str, list[int | complex] | list[list[float]]], token: str
) -> None:
    """Check distance preparation does not repair invalid supplied parameters.

    Parameters
    ----------
    metric : str
        Distance metric selected for the stated statistic or validation case.
    options : dict of array_like
        Parameterized option mapping or control value for the stated validation case.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The matrix diag(1, 1e-14) has the reciprocal condition 1e-14, below 100 * eps.

    Regression: Invalid explicit metric parameters must not be silently repaired.
    """
    with pytest.raises(ValueError, match=token):
        prepare_distance_metric([[0, 0], [1, 1]], metric, options)


@pytest.mark.parametrize("operation", ["path", "selection", "boundary"])
def test_undefined_cosine_distances_raise_owned_error(operation: str) -> None:
    """Check undefined cosine distances raise owned error.

    Parameters
    ----------
    operation : str
        Selected operation or operation name that must raise the specified error.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The zero vector has no direction, so its cosine distance is undefined.

    Regression: Undefined cosine distances must raise the owned metric error in every consumer.
    """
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
    """Check normalization cannot silently erase finite cosine path.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Normalization maps the first row to the origin, where cosine distance is undefined.

    Regression: Coordinate normalization must not silently hide an undefined cosine path.
    """
    with pytest.raises(DistanceMetricError, match="cosine"):
        sort_min_distance([[1.0, 1.0], [2.0, 3.0]], metric="cosine")
    order, distances = sort_min_distance(
        [[1.0, 1.0], [2.0, 3.0]], normalize_dimensions=False, metric="cosine"
    )
    assert set(order) == {0, 1}
    assert np.all(np.isfinite(distances))


def test_unrepresentable_euclidean_distance_raises_owned_error() -> None:
    """Check unrepresentable euclidean distance raises owned error.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The separation 2e308 exceeds the float64 maximum of 1.8e308.

    Regression: An overflowing Euclidean separation must raise instead of producing a usable path.
    """
    with pytest.raises(DistanceMetricError, match="euclidean"):
        sort_min_distance([[-1e308], [1e308]], normalize_dimensions=False)


def test_farthest_selection_orders_rows_by_nearest_selected_distance() -> None:
    """Check farthest selection orders rows by nearest selected distance.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    From reference 0, the farthest row is 0.9; then 0.5 is 0.4 from the enlarged set.

    Regression: Farthest selection must update distances against the enlarged selected set.
    """
    assert_array_equal(
        select_max_distance([[0]], [[0.1], [0.9], [0.5]], 2, normalize_dimensions=False),
        [1, 2],
    )


def test_farthest_selection_in_two_dimensions_and_zero_count() -> None:
    """Check farthest selection in two dimensions and zero count.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The row (0, 2) is 2 from the origin; then (1, 0) is 1 from the origin.

    Regression: Two-dimensional farthest selection must keep its ranking and support zero requests.
    """
    selected = select_max_distance(
        [[0.0, 0.0]], [[0.5, 0.0], [1.0, 0.0], [0.0, 2.0]], 2, normalize_dimensions=False
    )
    assert_array_equal(selected, [2, 1])
    assert select_max_distance([[0.0]], [[1.0]], 0).size == 0


def test_scaled_max_distance_uses_one_fixed_reference_population() -> None:
    """Check scaled max distance uses one fixed reference population.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Greedy scaled metrics keep the standardization of the initial population.

    The Mahalanobis selection is invariant to a common translation of all rows.

    Regression: Greedy selection must keep one fixed reference standardization.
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


@pytest.mark.parametrize("normalize", [True, False])
def test_path_from_first_point_visits_line_points_in_nearest_order(normalize: bool) -> None:
    """Check path from first point visits line points in nearest order.

    Parameters
    ----------
    normalize : bool
        Whether each coordinate is divided by its observed range before distance evaluation.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Normalization divides the unit gaps by the range 3.

    Regression: Nearest paths must retain ordering and normalized segment lengths.
    """
    order, distance = sort_min_distance(
        [[0.0], [3.0], [1.0], [2.0]], n_initial_points=1, normalize_dimensions=normalize
    )
    assert_array_equal(order, [0, 2, 3, 1])
    assert_allclose(distance, [0, 1 / 3, 1 / 3, 1 / 3] if normalize else [0, 1, 1, 1], atol=1e-12)


@pytest.mark.parametrize("width", [1, 1_000])
def test_single_point_path_has_zero_distance(width: int) -> None:
    """Check single point path has zero distance.

    Parameters
    ----------
    width : int
        Parameterized coordinate width or numerical bound described in Notes.

    Returns
    -------
    None
        No value.

    Notes
    -----
    With one point, its only index is zero and its initial segment length is zero, regardless of
    coordinate width.

    Regression: A one-row path must not require another neighbor or report a nonzero segment.
    """
    order, distances = sort_min_distance(np.full((1, width), 2.0))
    assert_array_equal(order, [0])
    assert_allclose(distances, [0.0], atol=1e-12)


def test_path_through_unit_spaced_line_has_unit_segments() -> None:
    """Check path through unit spaced line has unit segments.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The 128 coordinates are consecutive integers; starting at zero makes each nearest remaining gap
    one.

    Regression: Long line paths must visit every point with unit segments.
    """
    rows = np.arange(128, dtype=np.float64)[:, None]
    order, distances = sort_min_distance(rows, n_initial_points=1, normalize_dimensions=False)
    assert set(order) == set(range(128))
    assert_allclose(distances[1:], 1.0, atol=1e-12)


def test_wide_point_path_segments_have_euclidean_length() -> None:
    """Check wide point path segments have euclidean length.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Unit steps in 1,000 coordinates have length sqrt(1000).

    Regression: Wide-vector paths must use the full Euclidean norm.
    """
    rows = np.repeat(np.array([[0.0], [1.0], [2.0]]), 1_000, axis=1)
    order, distances = sort_min_distance(rows, n_initial_points=1, normalize_dimensions=False)
    assert set(order) == {0, 1, 2}
    assert_allclose(distances[1:], np.sqrt(1_000.0), atol=1e-12)


def _weighted_city_block(first: FloatArray, second: FloatArray) -> FloatArray:
    """Return the city-block distance with weight 1 on the first and 10 on the second coordinate.

    Parameters
    ----------
    first, second : numpy.ndarray
        Point blocks of shape ``(n_first, 2)`` and ``(n_second, 2)``.

    Returns
    -------
    numpy.ndarray
        Distances ``|x1 - y1| + 10 * |x2 - y2|`` of shape ``(n_first, n_second)``.
    """
    differences = np.abs(first[:, np.newaxis, :] - second[np.newaxis, :, :])
    return np.asarray(differences[:, :, 0] + 10.0 * differences[:, :, 1], dtype=np.float64)


def test_distance_function_changes_selections_like_a_named_metric() -> None:
    """Check that every selector accepts a distance function and applies its distances.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The weighted city-block distance ``|x1 - y1| + 10 |x2 - y2|`` makes the second coordinate
    ten times as long. From the reference ``[0, 0]``, the queries ``[1, 0]``, ``[0, 0.5]``, and
    ``[0.5, 0.2]`` are at 1, 5, and 2.5, so the farthest-point order is ``[1, 2, 0]``; Euclidean
    distance gives ``[0, 2, 1]``. For the path through ``[0, 0]``, ``[0, 0.3]``, and ``[1, 0]``,
    the segments are 3, 1, and 4. The start at row 1 gives the longest segment 3, so the order is
    ``[1, 0, 2]`` with the segments ``[0, 3, 1]``. For the labels ``[True, False, False]``, the
    nearest negative row of row 0 is row 1 (distance 1 against 5); Euclidean distance selects
    row 2 (0.5 against 1). The boundary union with the Euclidean metric marks all three rows.

    Regression: A callable ignored or rejected, or a selection rule changed by the metric form.
    """
    assert_array_equal(
        select_max_distance(
            [[0.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.5], [0.5, 0.2]],
            3,
            normalize_dimensions=False,
            metric=_weighted_city_block,
        ),
        [1, 2, 0],
    )
    assert_array_equal(
        select_max_distance(
            [[0.0, 0.0]], [[1.0, 0.0], [0.0, 0.5], [0.5, 0.2]], 3, normalize_dimensions=False
        ),
        [0, 2, 1],
    )
    order, path = sort_min_distance(
        [[0.0, 0.0], [0.0, 0.3], [1.0, 0.0]],
        normalize_dimensions=False,
        metric=_weighted_city_block,
    )
    assert_array_equal(order, [1, 0, 2])
    assert_allclose(path, [0.0, 3.0, 1.0], rtol=1e-12)
    samples = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.5]]
    labels = [True, False, False]
    assert_array_equal(
        closest_points_with_different_labels(samples, labels, metric=_weighted_city_block),
        [True, True, False],
    )
    assert_array_equal(closest_points_with_different_labels(samples, labels), [True, False, True])
    assert_array_equal(
        boundary_samples(samples, labels, metrics=[_weighted_city_block]), [True, True, False]
    )
    assert_array_equal(
        boundary_samples(samples, labels, metrics=["euclidean", _weighted_city_block]),
        [True, True, True],
    )


def test_distance_function_results_are_checked() -> None:
    """Check that the selectors reject wrong shapes, undefined distances, and unused options.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A distance function must return one finite nonnegative distance per pair of rows. A wrong
    shape cannot be matched to the rows, and NaN or a negative value cannot rank points. Only
    ``V`` and ``VI`` may come with a distance function, because they belong to named metrics,
    which ignore them elsewhere too. Any other option would be silently ignored.

    Regression: A malformed distance accepted, or a named-metric option silently dropped.
    """
    points = [[0.0, 0.0], [0.0, 0.3], [1.0, 0.0]]

    def transposed(first: FloatArray, second: FloatArray) -> FloatArray:
        """Return the first column of the transposed distance matrix, a wrong shape.

        Parameters
        ----------
        first, second : numpy.ndarray
            Point blocks of shape ``(n_first, 2)`` and ``(n_second, 2)``.

        Returns
        -------
        numpy.ndarray
            Distances of shape ``(n_second, 1)`` instead of ``(n_first, n_second)``.
        """
        return _weighted_city_block(first, second).T[:, :1]

    def negative(first: FloatArray, second: FloatArray) -> FloatArray:
        """Return the negated weighted city-block distances.

        Parameters
        ----------
        first, second : numpy.ndarray
            Point blocks of shape ``(n_first, 2)`` and ``(n_second, 2)``.

        Returns
        -------
        numpy.ndarray
            Nonpositive values of shape ``(n_first, n_second)``, negative off the diagonal.
        """
        return -_weighted_city_block(first, second)

    def undefined(first: FloatArray, second: FloatArray) -> FloatArray:
        """Return a matrix of NaN values in place of distances.

        Parameters
        ----------
        first, second : numpy.ndarray
            Point blocks of shape ``(n_first, 2)`` and ``(n_second, 2)``.

        Returns
        -------
        numpy.ndarray
            NaN values of shape ``(n_first, n_second)``.
        """
        return np.full((first.shape[0], second.shape[0]), np.nan)

    with pytest.raises(ValueError, match=r"shape \(n_first, n_second\)"):
        sort_min_distance(points, metric=transposed)
    for invalid in (negative, undefined):
        with pytest.raises(DistanceMetricError, match="distance function"):
            sort_min_distance(points, metric=invalid)
    with pytest.raises(ValueError, match="named metrics"):
        sort_min_distance(points, metric=_weighted_city_block, distance_options={"p": 3})
    order, _ = sort_min_distance(
        points,
        normalize_dimensions=False,
        metric=_weighted_city_block,
        distance_options={"V": [1.0, 1.0]},
    )
    assert_array_equal(order, [1, 0, 2])


@pytest.mark.parametrize(
    ("options", "width"),
    [
        ({"max_iterations": 25, "tolerance": 1e-9}, 1e-8),
        ({"max_iterations": 12, "first_search": "linear", "tolerance": 1e-3}, 1e-3 + 1e-12),
    ],
    ids=["bracketing", "linear"],
)
def test_region_line_search_brackets_the_analytic_boundary(
    options: dict[str, int | float | str], width: float
) -> None:
    """Check region line search brackets the analytic boundary.

    Parameters
    ----------
    options : dict[str, int | float | str]
        Parameterized option mapping or control value for the stated validation case.
    width : float
        Parameterized coordinate width or numerical bound described in Notes.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The step from 0.2 along +1 leaves x <= 0.6 at the step length 0.4.

    The bracket width bound allows for the iteration limit when the tolerance is not reached.

    Regression: Region searches must bracket the true boundary within their configured accuracy.
    """
    inside, outside = region_limit_line_search(
        lambda points: points[:, 0] <= 0.6, [[0.2]], [[1.0]], Box([0.0], [1.0]), **options
    )
    assert outside is not None
    assert inside[0] <= 0.4 <= outside[0]
    assert outside[0] - inside[0] <= width


@pytest.mark.parametrize("first_search", ["bracketing", "linear"])
def test_region_line_search_batched_ladder_gives_the_sequential_brackets(
    first_search: str,
) -> None:
    """The one-call probe ladder returns the brackets of the sequential first search.

    Parameters
    ----------
    first_search : str
        Case value: ``'bracketing'``, ``'linear'``.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The rays cross the unit disk boundary early, late, or never, and one ray has a zero
    direction. The last case has the box ``[0, M]`` for the largest float ``M``, the origin
    ``M / 2``, and the direction 3: the sequential search crosses at its first probe, while
    the later probes of the full ladder overflow. The ladder then falls back to the
    sequential search.

    Regression: The batched first search changed a bracket, or raised for a ladder probe
    that the sequential search never evaluates.
    """
    space = Box([-2.0, -2.0], [2.0, 2.0])
    origins = np.array([[0.0, 0.0], [0.9, 0.0], [0.0, 0.0], [-1.5, -1.5], [0.2, 0.1]])
    directions = np.array([[1.0, 0.0], [1.0, 0.2], [0.3, -0.7], [-1.0, 0.0], [0.0, 0.0]])

    def criterion(points: np.ndarray) -> np.ndarray:
        """Return True inside the closed unit disk.

        Parameters
        ----------
        points : numpy.ndarray
            Ray points, one per row.

        Returns
        -------
        numpy.ndarray
            One Boolean per row.
        """
        return np.sum(points**2, axis=1) <= 1.0

    sequential = region_limit_line_search(
        criterion, origins, directions, space, first_search=first_search
    )
    batched = region_limit_line_search(
        criterion, origins, directions, space, first_search=first_search, batch_first_search=True
    )
    assert_array_equal(batched[0], sequential[0])
    assert_array_equal(batched[1], sequential[1])
    largest = np.finfo(float).max
    wide = Box([0.0], [largest])
    options = {"first_search": first_search}
    expected = region_limit_line_search(
        lambda points: points[:, 0] <= largest / 2, [[largest / 2]], [[3.0]], wide, **options
    )
    fallback = region_limit_line_search(
        lambda points: points[:, 0] <= largest / 2,
        [[largest / 2]],
        [[3.0]],
        wide,
        batch_first_search=True,
        **options,
    )
    assert_array_equal(fallback[0], expected[0])
    assert_array_equal(fallback[1], expected[1])


def test_region_line_search_uses_supplied_initial_states() -> None:
    """A supplied start state replaces the criterion row of each initial point.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    One ray searched with its known start state evaluates one criterion row fewer and
    returns the same bracket. A state must be one Boolean per ray, and it needs a criterion.

    Regression: The search evaluated the initial points again although the caller supplied
    their states, or accepted a malformed state.
    """
    rows: list[int] = []

    def criterion(points: np.ndarray) -> np.ndarray:
        """Record the row count and return True for x <= 0.6.

        Parameters
        ----------
        points : numpy.ndarray
            Ray points, one per row.

        Returns
        -------
        numpy.ndarray
            One Boolean per row.
        """
        rows.append(points.shape[0])
        return points[:, 0] <= 0.6

    space = Box([0.0], [1.0])
    plain = region_limit_line_search(criterion, [[0.2]], [[1.0]], space)
    plain_rows = sum(rows)
    rows.clear()
    known = region_limit_line_search(
        criterion, [[0.2]], [[1.0]], space, initial_state=np.array([True])
    )
    assert sum(rows) == plain_rows - 1
    assert_array_equal(known[0], plain[0])
    assert_array_equal(known[1], plain[1])
    with pytest.raises(ValueError, match="one entry per ray"):
        region_limit_line_search(criterion, [[0.2]], [[1.0]], space, initial_state=[1])
    with pytest.raises(ValueError, match="requires a region criterion"):
        region_limit_line_search(None, [[0.2]], [[1.0]], space, initial_state=np.array([True]))


def test_region_line_search_with_zero_direction_has_no_outside_step() -> None:
    """Check region line search with zero direction has no outside step.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A zero vector cannot leave the starting point. A valid stopping tolerance must be finite and
    positive.

    Regression: Zero directions must lack exterior steps; infinite tolerance must fail.
    """
    space = Box([0.0], [1.0])
    zero, absent = region_limit_line_search(None, [[0.2]], [[0.0]], space)
    assert_allclose(zero, [0.0], rtol=1e-12, atol=1e-12)
    assert absent is None
    with pytest.raises(ValueError, match="positive and finite"):
        region_limit_line_search(None, [[0.2]], [[1.0]], space, tolerance=np.inf)
