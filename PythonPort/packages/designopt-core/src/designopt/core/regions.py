"""Select samples by distance, estimate label boundaries, and search along bounded rays.

Use fixed metric parameters from one reference population so block size does not change distance
comparisons. Nearest opposite-class samples approximate boundaries. A predicate is a function
returning true or false for region membership. Line searches find two steps with different
membership states, then narrow the interval between them.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.spatial.distance import cdist

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    IntArray,
    as_float_array,
    as_integer_array,
    as_samples,
)
from designopt.core.geometry.box import Box

RegionCriterion = Callable[[FloatArray], object]


class DistanceMetricError(ValueError):
    """Report a distance that is undefined or cannot be represented in floating-point storage.

    The operation cannot rank points from NaN or infinite implementation distances. Select a
    defined metric/domain, disable origin-changing normalization for an origin-sensitive metric,
    or rescale coordinates before retrying.
    """


def closest_points_with_different_labels(
    samples: object,
    labels: object,
    *,
    metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    maximum_pairwise_distances: int | None = 1_000_000,
    degenerate_distance_policy: str = "error",
) -> BoolArray:
    """Select samples that are nearest to at least one sample with the opposite label.

    Fixed metric parameters keep nearest-neighbor comparisons consistent across processing
    blocks.

    Parameters
    ----------
    samples : array_like
        Finite points stored with one sample per row.
    labels : array_like of bool
        One binary class label per row.
    metric : str, default="euclidean"
        Distance metric understood by :func:`scipy.spatial.distance.cdist`.
    distance_options : mapping, optional
        Additional metric-specific keyword arguments.
    maximum_pairwise_distances : int | None, default=1000000
        Positive maximum count of distance values stored in one block. ``None`` stores the
        complete matrix of opposite-class distances in one block.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit policy for singular pooled scale or covariance. A pseudoinverse inverts
        nonzero covariance directions while leaving unresolved directions zero. This is
        supported for Mahalanobis only; ``"euclidean"`` replaces the metric.

    Returns
    -------
    numpy.ndarray
        Boolean selection mask. For every point in each class, its nearest point in the
        opposite class is marked. A single-class input returns an all-false mask.

    Raises
    ------
    ValueError
        If samples are not finite, labels are not one Boolean per row,
        ``maximum_pairwise_distances`` is not a positive integer or None, or the metric
        settings are invalid or singular under ``"error"``.
    TypeError
        If ``distance_options`` is not a mapping or None.
    DistanceMetricError
        If a distance is undefined or not representable.

    Notes
    -----
    The block size changes memory use, not the result: each block uses the same fixed metric
    parameters, and running minima keep the nearest point found so far. A tie keeps the
    point with the lower index.
    """

    points = as_samples(samples)
    label_array = _labels(labels, points.shape[0])
    positive_indices = np.flatnonzero(label_array)
    negative_indices = np.flatnonzero(~label_array)
    selected = np.zeros(points.shape[0], dtype=np.bool_)
    if maximum_pairwise_distances is not None and (
        isinstance(maximum_pairwise_distances, bool)
        or not isinstance(maximum_pairwise_distances, int)
        or maximum_pairwise_distances <= 0
    ):
        raise ValueError("maximum_pairwise_distances must be a positive integer or None")
    if positive_indices.size == 0 or negative_indices.size == 0:
        return selected
    negative = points[negative_indices]
    positive = points[positive_indices]
    metric, fixed_options = prepare_distance_metric(
        np.vstack((negative, positive)),
        metric,
        distance_options,
        degenerate_distance_policy=degenerate_distance_policy,
    )
    maximum = (
        negative.shape[0] * positive.shape[0]
        if maximum_pairwise_distances is None
        else maximum_pairwise_distances
    )
    negative_block_size = min(negative.shape[0], maximum)
    positive_block_size = min(positive.shape[0], max(1, maximum // negative_block_size))
    nearest_positive = np.zeros(negative.shape[0], dtype=np.int64)
    nearest_positive_distance = np.full(negative.shape[0], np.inf)
    nearest_negative = np.zeros(positive.shape[0], dtype=np.int64)
    nearest_negative_distance = np.full(positive.shape[0], np.inf)
    for negative_start in range(0, negative.shape[0], negative_block_size):
        negative_stop = min(negative_start + negative_block_size, negative.shape[0])
        for positive_start in range(0, positive.shape[0], positive_block_size):
            positive_stop = min(positive_start + positive_block_size, positive.shape[0])
            distances = _distances(
                negative[negative_start:negative_stop],
                positive[positive_start:positive_stop],
                metric,
                fixed_options,
            )
            local_positive = np.argmin(distances, axis=1)
            local_positive_distance = distances[np.arange(distances.shape[0]), local_positive]
            negative_rows = np.arange(negative_start, negative_stop)
            improve_negative = local_positive_distance < nearest_positive_distance[negative_rows]
            nearest_positive_distance[negative_rows[improve_negative]] = local_positive_distance[
                improve_negative
            ]
            nearest_positive[negative_rows[improve_negative]] = (
                positive_start + local_positive[improve_negative]
            )
            local_negative = np.argmin(distances, axis=0)
            local_negative_distance = distances[local_negative, np.arange(distances.shape[1])]
            positive_rows = np.arange(positive_start, positive_stop)
            improve_positive = local_negative_distance < nearest_negative_distance[positive_rows]
            nearest_negative_distance[positive_rows[improve_positive]] = local_negative_distance[
                improve_positive
            ]
            nearest_negative[positive_rows[improve_positive]] = (
                negative_start + local_negative[improve_positive]
            )
    selected[positive_indices[nearest_positive]] = True
    selected[negative_indices[nearest_negative]] = True
    return selected


def boundary_samples(
    samples: object,
    labels: object,
    metrics: Sequence[str] = ("euclidean", "seuclidean", "cityblock", "chebyshev", "mahalanobis"),
    *,
    maximum_pairwise_distances: int | None = 1_000_000,
    degenerate_distance_policy: str = "error",
) -> BoolArray:
    """Estimate a class boundary by selecting nearest opposite-class samples under several metrics.

    Return the union of those selections to include different geometric notions of proximity.

    Parameters
    ----------
    samples : array_like
        Finite points stored with one sample per row.
    labels : array_like of bool
        One class label per row.
    metrics : sequence of str
        Distance metrics combined into the estimate.
    maximum_pairwise_distances : int | None, default=1000000
        Positive maximum count of distance values stored in one metric block. ``None``
        stores each complete distance matrix in one block.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit singular-metric policy forwarded to each boundary selection.

    Returns
    -------
    numpy.ndarray
        Boolean mask equal to the union of the :func:`closest_points_with_different_labels`
        selections for ``metrics``. The defaults combine Euclidean, standardized Euclidean,
        city-block, Chebyshev, and Mahalanobis distance.

    Raises
    ------
    ValueError
        If an input or a metric setting is invalid, as for
        :func:`closest_points_with_different_labels`.
    DistanceMetricError
        If a distance is undefined or not representable.
    """

    points = as_samples(samples)
    label_array = _labels(labels, points.shape[0])
    result = np.zeros(points.shape[0], dtype=np.bool_)
    for metric in metrics:
        result |= closest_points_with_different_labels(
            points,
            label_array,
            metric=metric,
            maximum_pairwise_distances=maximum_pairwise_distances,
            degenerate_distance_policy=degenerate_distance_policy,
        )
    return result


def _distances(
    first: FloatArray,
    second: FloatArray,
    metric: str,
    options: Mapping[str, object] | None = None,
) -> FloatArray:
    """Calculate finite distances using validated, fixed metric parameters.

    Parameters
    ----------
    first, second : numpy.ndarray
        Coordinate matrices with one sample per row with matching widths.
    metric : str
        Effective SciPy metric selected for the operation.
    options : mapping or None
        Operation-fixed keyword parameters from :func:`prepare_distance_metric`.

    Returns
    -------
    numpy.ndarray
        Finite nonnegative matrix with one row per first point and one column per second
        point. Legitimate zero distances are retained.

    Raises
    ------
    DistanceMetricError
        If the implementation yields NaN, infinity, or a negative distance.
    """
    normalized_metric = "chebyshev" if metric.casefold() == "chebychev" else metric.casefold()
    supplied = dict(options or {})
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        distances = np.asarray(
            cdist(first, second, metric=normalized_metric, **supplied),
            dtype=np.float64,
        )
    if np.any(~np.isfinite(distances)) or np.any(distances < 0.0):
        raise DistanceMetricError(
            f"distance metric {normalized_metric!r} produced undefined or "
            "unrepresentable distances; check the metric domain and coordinate scaling"
        )
    return distances


def prepare_distance_metric(
    samples: object,
    metric: str,
    distance_options: Mapping[str, object] | None = None,
    *,
    degenerate_distance_policy: str = "error",
) -> tuple[str, dict[str, object]]:
    """Prepare distance parameters from one pooled reference population.

    Estimate variances or covariance once so later blocks use the same metric. Diagnose singular
    estimates unless an explicit fallback is selected.

    Variance measures squared spread along one coordinate. Covariance also measures how
    coordinates vary together. Standardized Euclidean distance divides squared coordinate
    differences by variances. Mahalanobis distance uses inverse covariance to account for that
    joint variation. A positive-definite matrix gives a positive quadratic form for every
    nonzero difference. A singular covariance has a zero direction and no ordinary inverse.

    Parameters
    ----------
    samples : array_like
        Finite coordinates with one sample per row of all rows participating in the
        operation. Apply any coordinate normalization before preparing this metric, then use
        the same coordinates and returned parameters for every distance block or traversal
        step.
    metric : str
        SciPy distance metric name.
    distance_options : mapping, optional
        Authoritative metric options. Standardized Euclidean accepts a finite positive
        variance vector V; Mahalanobis accepts a finite symmetric positive-definite inverse
        covariance VI.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit response to singular estimated scale/covariance. A pseudoinverse uses only
        covariance directions with nonzero eigenvalues. It applies to Mahalanobis and
        permits a supplied semidefinite VI.

    Returns
    -------
    metric : str
        Effective metric in lower case, including an explicitly selected Euclidean fallback.
        The misspelling ``"chebychev"`` becomes ``"chebyshev"``.
    options : dict
        Fixed options suitable for scipy.spatial.distance.cdist.

    Raises
    ------
    ValueError
        If ``metric`` is not nonempty text, the policy is unknown, or the samples are not
        finite. Also if a supplied ``V`` has the wrong shape or a variance that is not
        positive and finite. Also if a supplied ``VI`` has the wrong shape, is not finite or
        symmetric, or is not positive definite. Under ``"pseudoinverse"``, a positive
        semidefinite ``VI`` is accepted. Also if an estimate is singular and the policy does
        not resolve it: ``"error"``, or ``"pseudoinverse"`` with a standardized Euclidean
        variance or a non-finite covariance.
    TypeError
        If ``distance_options`` is not a mapping or None.

    Notes
    -----
    User-supplied ``V`` and ``VI`` values remain authoritative. Otherwise the standardized
    variance or covariance inverse is derived exactly once from all reference and query rows
    participating in a selection operation. The variance and covariance use the unbiased
    ``n - 1`` divisor. Fewer than two rows give a zero estimate, which counts as singular.
    """

    if not isinstance(metric, str) or not metric:
        raise ValueError("metric must be a nonempty SciPy distance name")
    if distance_options is not None and not isinstance(distance_options, Mapping):
        raise TypeError("distance_options must be a mapping or None")
    reference_population = as_samples(samples)
    normalized_metric = "chebyshev" if metric.casefold() == "chebychev" else metric.casefold()
    if degenerate_distance_policy not in {"error", "euclidean", "pseudoinverse"}:
        raise ValueError("degenerate_distance_policy must be error, euclidean, or pseudoinverse")
    supplied = dict(distance_options or {})
    dimension = reference_population.shape[1]
    if normalized_metric == "seuclidean":
        with np.errstate(over="ignore", invalid="ignore"):
            variance = (
                as_float_array(supplied["V"], name="distance_options V")
                if "V" in supplied
                else np.var(reference_population, axis=0, ddof=1)
                if reference_population.shape[0] > 1
                else np.zeros(dimension)
            )
        if variance.shape != (dimension,):
            raise ValueError("distance_options V must have one variance per dimension")
        if np.any(~np.isfinite(variance)) or np.any(variance <= 0.0):
            if "V" in supplied:
                raise ValueError("distance_options V must contain positive finite variances")
            if "V" not in supplied and degenerate_distance_policy == "euclidean":
                return "euclidean", supplied
            raise ValueError(
                "singular pooled variance; choose degenerate_distance_policy='euclidean'"
            )
        supplied["V"] = variance
    elif normalized_metric == "mahalanobis":
        if "VI" in supplied:
            inverse = as_float_array(supplied["VI"], name="distance_options VI")
            if inverse.shape != (dimension, dimension) or not np.all(np.isfinite(inverse)):
                raise ValueError("distance_options VI must be a finite dimension-sized matrix")
            if not np.allclose(inverse, inverse.T, rtol=1e-12, atol=0.0):
                raise ValueError("distance_options VI must be symmetric")
            eigenvalues = np.linalg.eigvalsh(inverse)
            if np.any(eigenvalues < 0.0) or (
                np.any(eigenvalues <= 0.0) and degenerate_distance_policy != "pseudoinverse"
            ):
                raise ValueError("distance_options VI must be positive definite")
            supplied["VI"] = inverse
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                covariance = (
                    np.atleast_2d(np.cov(reference_population, rowvar=False))
                    if reference_population.shape[0] > 1
                    else np.zeros((dimension, dimension))
                )
            finite = np.all(np.isfinite(covariance))
            singular = not finite or np.linalg.matrix_rank(covariance) < dimension
            if singular:
                if degenerate_distance_policy == "euclidean":
                    return "euclidean", supplied
                if degenerate_distance_policy == "pseudoinverse" and finite:
                    supplied["VI"] = np.linalg.pinv(covariance, hermitian=True)
                else:
                    raise ValueError(
                        "singular pooled covariance; choose degenerate_distance_policy"
                    )
            else:
                supplied["VI"] = np.linalg.inv(covariance)
    return normalized_metric, supplied


def select_max_distance(
    reference: object,
    query: object,
    n_select: int | None = None,
    *,
    normalize_dimensions: bool = True,
    metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    degenerate_distance_policy: str = "error",
) -> IntArray:
    """Select query rows one at a time, each farthest from the references and earlier choices.

    Each step chooses the query row whose nearest distance to the current reference set is
    largest. The chosen row then joins the reference set. Fixed metric parameters preserve the
    distance scale throughout the selection.

    Normalization subtracts a coordinate offset and multiplies by a scale, an affine
    transformation. The next row is chosen from current distances without planning later
    choices; this is a greedy selection rule. It need not maximize overall separation globally.

    Parameters
    ----------
    reference, query : array_like
        Point matrices with one sample per row with equal column counts. ``reference`` may
        have zero rows.
    n_select : int, optional
        Number of query rows to select; defaults to all rows.
    normalize_dimensions : bool, default=True
        Translate and scale pooled points before measuring distances. This changes
        origin-sensitive metrics such as cosine and can create a zero vector for which
        cosine is undefined; disable normalization when the original origin is meaningful.
    metric, distance_options : optional
        SciPy distance name and keyword arguments. When standardized Euclidean or
        Mahalanobis parameters are omitted, they are computed once from the pooled reference
        rows and all query rows, then held fixed throughout selection, which chooses the
        farthest available row at each step.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit fallback for a singular pooled metric estimate.

    Returns
    -------
    numpy.ndarray
        ``n_select`` distinct query-row indices starting at zero, in selection order. Each
        chosen row maximizes its minimum distance to references and earlier selections.
        A tie selects the lowest index.

    Raises
    ------
    ValueError
        If the widths differ, ``n_select`` is not an integer in ``[0, n_query]``, a point is
        not finite, or the metric settings are invalid.
    DistanceMetricError
        If an implementation distance is undefined or unrepresentable.

    Notes
    -----
    With no reference rows, every query row starts at infinite distance, so the first choice
    is query row zero.
    """

    query_points = as_samples(query)
    reference_points = as_samples(reference)
    if reference_points.shape[1] != query_points.shape[1]:
        raise ValueError("reference and query widths must match")
    count = (
        int(query_points.shape[0])
        if n_select is None
        else int(as_integer_array(n_select, name="n_select", ndim=0, minimum=0))
    )
    if count < 0 or count > query_points.shape[0]:
        raise ValueError("n_select must be between zero and the query row count")
    if count == 0:
        return np.empty(0, dtype=np.int64)
    n_reference = int(reference_points.shape[0])
    if normalize_dimensions:
        # The pooled-point bounding box sets the scale, so it follows the supplied rows; the
        # surrogate top-down maximin acquisition divides by fixed design-space lengths instead.
        combined = np.vstack((reference_points, query_points))
        normalized = Box(np.min(combined, axis=0), np.max(combined, axis=0)).unit_coordinates(
            combined
        )
        reference_points = normalized[:n_reference]
        query_points = normalized[n_reference:]
    metric, fixed_distance_options = prepare_distance_metric(
        np.vstack((reference_points, query_points)),
        metric,
        distance_options,
        degenerate_distance_policy=degenerate_distance_policy,
    )
    if reference_points.shape[0] == 0:
        distance = np.full(query_points.shape[0], np.inf)
    else:
        distance = _nearest_distances(
            query_points, reference_points, metric, fixed_distance_options
        )
    selected = np.empty(count, dtype=np.int64)
    for index in range(count):
        chosen = int(np.argmax(distance))
        selected[index] = chosen
        if index == count - 1:
            break
        new_distance = _nearest_distances(
            query_points, query_points[[chosen]], metric, fixed_distance_options
        )
        np.minimum(distance, new_distance, out=distance)
        distance[selected[: index + 1]] = -np.inf
    return selected


def sort_min_distance(
    query: object,
    n_initial_points: int | None = None,
    *,
    normalize_dimensions: bool = True,
    metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    degenerate_distance_policy: str = "error",
) -> tuple[IntArray, FloatArray]:
    """Order samples along a nearest-neighbor path with the smallest longest segment.

    From each tested starting row, build a path that repeatedly moves to the nearest unvisited
    sample. Each path visits every sample once. Return the path whose longest segment is
    shortest.

    Choosing the nearest available row at each step is a greedy rule: it uses the current choice
    without planning future segments. Comparing the tested starts improves this heuristic but
    does not guarantee a globally optimal path.

    Parameters
    ----------
    query : array_like
        Points stored with one sample per row, to be ordered.
    n_initial_points : int, optional
        Number of leading rows to try as starting points. Values are clipped to ``[1,
        n_samples]``; all rows are tried by default.
    normalize_dimensions : bool, default=True
        Translate and scale columns before distance calculation. This changes cosine
        geometry and can create a zero vector; disable it when the original origin is
        meaningful.
    metric, distance_options : optional
        SciPy distance name and keyword arguments.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit fallback for a singular pooled metric estimate.

    Returns
    -------
    order : numpy.ndarray
        Row indices, starting at zero, of the best path from the tested starts.
    path_distance : numpy.ndarray
        Nonnegative distance from the preceding row; the first entry is zero.

    Raises
    ------
    ValueError
        If ``n_initial_points`` is not an integer, a point is not finite, or the metric
        settings are invalid.
    DistanceMetricError
        If any implementation distance is undefined or unrepresentable.

    Notes
    -----
    The default tries every input row. Reduce ``n_initial_points`` to bound traversal work at a
    possible cost in path quality. The effective count is clipped to the available rows, which
    are tried in their given order. Equal longest segments keep the earlier start, and equal
    nearest distances choose the lower row index. The full pairwise distance matrix is kept in
    memory, so memory grows with the square of the row count.

    Examples
    --------
    Try at most four starts for a complete path through a larger collection:

    >>> order, distances = sort_min_distance([[0], [3], [1], [2]], n_initial_points=4)
    >>> set(order) == {0, 1, 2, 3}
    True
    """

    points = as_samples(query)
    n_sample = points.shape[0]
    if n_sample == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if n_sample == 1:
        return np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float64)
    n_initial = (
        n_sample
        if n_initial_points is None
        else min(
            max(int(as_integer_array(n_initial_points, name="n_initial_points", ndim=0)), 1),
            n_sample,
        )
    )
    if normalize_dimensions:
        points = Box(np.min(points, axis=0), np.max(points, axis=0)).unit_coordinates(points)
    metric, fixed_options = prepare_distance_metric(
        points,
        metric,
        distance_options,
        degenerate_distance_policy=degenerate_distance_policy,
    )
    distances = _distances(points, points, metric, fixed_options)
    best_max = np.inf
    best_order = np.empty(0, dtype=np.int64)
    best_path = np.empty(0, dtype=np.float64)
    for start in range(n_initial):
        available = np.ones(n_sample, dtype=np.bool_)
        available[start] = False
        order = np.empty(n_sample, dtype=np.int64)
        path = np.empty(n_sample, dtype=np.float64)
        order[0], path[0] = start, 0.0
        current = start
        for step in range(1, n_sample):
            candidates = np.flatnonzero(available)
            local = int(np.argmin(distances[current, candidates]))
            current = int(candidates[local])
            order[step] = current
            path[step] = distances[order[step - 1], current]
            available[current] = False
        maximum = float(np.max(path))
        if maximum < best_max:
            best_max, best_order, best_path = maximum, order.copy(), path.copy()
    return best_order, best_path


def region_limit_line_search(
    region_criterion: RegionCriterion | None,
    initial_points: object,
    directions: object,
    design_space: Box,
    *,
    max_iterations: int = 20,
    first_search: str = "bracketing",
    tolerance: float | None = None,
) -> tuple[FloatArray, FloatArray | None]:
    """Search bounded rays for an interval with different membership states at its endpoints.

    Find two steps with different membership states, then refine their interval.
    Return the initial-state endpoint first and the changed-state endpoint second.

    The predicate is a callback returning true or false for region membership. It receives all
    candidate rows in one call, called vectorized evaluation.

    Parameters
    ----------
    region_criterion : callable or None
        Vectorized predicate returning one Boolean per sample, optionally as the first
        element of a tuple. ``None`` searches only for the box boundary.
    initial_points, directions : array_like
        Equally shaped matrices. Each row defines ``initial + step * direction``.
    design_space : Box
        Inclusive bounds containing all initial points.
    max_iterations : int, default=20
        Maximum iterations in the initial search and binary refinement (repeated interval
        halving).
    first_search : {"bracketing", "linear", "none"}, default="bracketing"
        Initial probing strategy. ``"bracketing"`` starts at the box-boundary step divided
        by ``2**max_iterations`` and doubles toward that boundary. ``"linear"`` uses steps
        spaced by the box-boundary step divided by ``max_iterations``. ``"none"`` probes
        only the box boundary before refinement.
    tolerance : float, optional
        Positive absolute step-width stopping tolerance for bisection.

    Returns
    -------
    inside_step : numpy.ndarray
        Refined endpoint retaining the initial predicate state.
        If no sampled state change was found, return the box-boundary step.
    outside_step : numpy.ndarray or None
        Refined endpoint with a changed state. Rows without a sampled change are NaN.
        If ``region_criterion`` is absent, return ``None``.

    Raises
    ------
    TypeError
        If ``first_search`` is not a string.
    ValueError
        If the point and direction shapes disagree with the design space, a point or
        direction is not finite, an initial point lies outside the design space,
        ``max_iterations`` is not positive, ``first_search`` names no strategy, ``tolerance``
        is not positive and finite, or the criterion does not return one Boolean per sample.

    Notes
    -----
    Repeatedly halving the detected interval is bisection. It preserves the endpoint states and
    narrows their bracket to the tolerance or iteration limit. The initial state can be true or
    false. Endpoint names refer to agreement with that initial state.

    To interpret the bracket as the nearest boundary, membership must change only once along
    the bounded ray. Multiple crossings or narrow intervals can lie between probes. The search
    can then skip an earlier transition or miss every transition. No sampled state change does
    not prove constant membership along the ray.

    Steps are measured in units of each direction vector, so the point at step ``s`` is
    ``initial + s * direction``. A zero direction has a box-boundary step of zero.
    """

    initial = as_samples(initial_points)
    direction = as_samples(directions)
    if direction.shape != initial.shape or initial.shape[1] != design_space.dimension:
        raise ValueError("initial points, directions, and design space dimensions must match")
    if not np.all(design_space.classify(initial)[0]):
        raise ValueError("initial points must lie inside the design space")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not isinstance(first_search, str):
        raise TypeError(f"first_search must be a string, not {type(first_search).__name__}")
    if first_search.casefold() not in {"bracketing", "linear", "none"}:
        raise ValueError("first_search must be 'bracketing', 'linear', or 'none'")
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance <= 0.0):
        raise ValueError("tolerance must be positive and finite")
    relevant = initial - design_space.lower
    relevant = np.where(direction > 0.0, design_space.upper - initial, relevant)
    with np.errstate(divide="ignore", invalid="ignore"):
        limits = relevant / np.abs(direction)
    limits[direction == 0.0] = np.inf
    maximum = np.min(limits, axis=1)
    maximum[np.all(direction == 0.0, axis=1)] = 0.0
    if region_criterion is None:
        return maximum, None

    initial_state = _criterion_state(region_criterion, initial)
    lower = np.zeros(initial.shape[0], dtype=np.float64)
    mode = first_search.casefold()
    if mode == "bracketing":
        upper = maximum / (2.0**max_iterations)
        increments = None
    elif mode == "linear":
        increments = maximum / max_iterations
        upper = increments.copy()
    else:
        increments = None
        upper = maximum.copy()
    current = _criterion_state(region_criterion, initial + upper[:, None] * direction)
    has_boundary = current != initial_state
    active = (~has_boundary) & (upper < maximum)
    for _ in range(max_iterations):
        if not np.any(active):
            break
        lower[active] = upper[active]
        if mode == "bracketing":
            upper[active] = np.minimum(2.0 * upper[active], maximum[active])
        elif mode == "linear" and increments is not None:
            upper[active] = np.minimum(upper[active] + increments[active], maximum[active])
        else:
            upper[active] = maximum[active]
        active_indices = np.flatnonzero(active)
        current[active] = _criterion_state(
            region_criterion,
            initial[active] + upper[active, None] * direction[active],
        )
        has_boundary[active_indices] = current[active_indices] != initial_state[active_indices]
        active = (~has_boundary) & (upper < maximum)
    lower[~has_boundary] = maximum[~has_boundary]
    upper[~has_boundary] = maximum[~has_boundary]
    outside = np.full(initial.shape[0], np.nan, dtype=np.float64)
    boundary_indices = np.flatnonzero(has_boundary)
    if boundary_indices.size:
        low = lower[has_boundary].copy()
        high = upper[has_boundary].copy()
        origin = initial[has_boundary]
        ray = direction[has_boundary]
        state_zero = initial_state[has_boundary]
        for _ in range(max_iterations):
            if tolerance is not None and np.all(high - low <= tolerance):
                break
            middle = low + (high - low) / 2.0
            state = _criterion_state(region_criterion, origin + middle[:, None] * ray)
            same = state == state_zero
            low[same] = middle[same]
            high[~same] = middle[~same]
        lower[has_boundary] = low
        outside[has_boundary] = high
    return lower, outside


def grow_positive_label_region(
    samples: object,
    labels: object,
    design_space: Box,
    growth_rate: float,
    *,
    metric: str = "euclidean",
    degenerate_distance_policy: str = "error",
) -> tuple[FloatArray, BoolArray]:
    """Grow and shrink samples radially about the positive-sample centroid, then relabel them.

    The centroid is the mean of the positive samples' coordinate vectors. Use normalized box
    coordinates for displacements and nearest-sample labeling so coordinate units do not
    change the result.

    Parameters
    ----------
    samples : array_like
        Original points inside ``design_space``.
    labels : array_like of bool
        One label per point; at least one must be true.
    design_space : Box
        Bounds used for direction scaling and clipping.
    growth_rate : float
        Nonnegative maximum sum of absolute coordinate changes, called L1 length, for each
        normalized radial move. Also the labeling distance threshold under ``metric``.
    metric : str, default="euclidean"
        Distance metric for assigning labels to expanded points. It does not change the
        radial direction normalization.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit fallback for a singular pooled metric estimate.

    Returns
    -------
    expanded_samples : numpy.ndarray
        Unique original, outward-grown, and inward-shrunk points in physical coordinates,
        sorted by ``numpy.unique``.
    expanded_labels : numpy.ndarray
        True where the normalized distance to the nearest original positive sample is at
        most ``growth_rate``.

    Raises
    ------
    ValueError
        If the sample width differs from ``design_space``, a sample lies outside it, a label
        vector is invalid, no label is true, ``growth_rate`` is negative or not finite, or the
        metric settings are invalid.
    DistanceMetricError
        If a labeling distance is undefined or not representable.

    Notes
    -----
    Divide each centroid offset by the sum of its absolute coordinates to form a radial
    direction. This sum is the L1 or Manhattan norm. Each nonzero direction has L1 norm one.
    An unrestricted ray move therefore has L1 length ``growth_rate``. Its Euclidean length can
    be smaller. A direction [0.5, 0.5] with growth_rate 0.2 moves by [0.1, 0.1]. Box
    boundaries shorten moves, and points at the centroid keep zero displacement.

    Compare each expanded point with its nearest original positive sample under ``metric``.
    The same ``growth_rate`` is the acceptance threshold for that separate distance
    calculation. Changing ``metric`` can change labels without changing the radial moves.

    Replacing coordinates below or above an allowed interval with its nearest endpoint is
    clipping. Coordinatewise clipping is the Euclidean projection onto an axis-aligned box: it
    returns the nearest in-box point in that coordinate system. Here final clipping corrects
    rounding after the ray moves have already been bounded.
    """

    points = as_samples(samples)
    label_array = _labels(labels, points.shape[0])
    if points.shape[1] != design_space.dimension:
        raise ValueError("sample width must match design_space")
    if not np.all(design_space.classify(points)[0]):
        raise ValueError("all samples must lie inside design_space")
    if not np.isfinite(growth_rate) or growth_rate < 0.0:
        raise ValueError("growth_rate must be nonnegative and finite")
    positive = points[label_array]
    if positive.shape[0] == 0:
        raise ValueError("at least one positively labeled sample is required")
    unit_points = design_space.unit_coordinates(points)
    unit_positive = unit_points[label_array]
    center = np.mean(unit_positive, axis=0)
    offsets = unit_points - center
    l1_norm = np.linalg.norm(offsets, ord=1, axis=1)
    directions = np.zeros_like(offsets)
    nonzero = l1_norm > 0.0
    directions[nonzero] = offsets[nonzero] / l1_norm[nonzero, None]
    free = design_space.upper > design_space.lower
    unit_space = Box(np.zeros(design_space.dimension), free.astype(np.float64))
    outward_limit, _ = region_limit_line_search(None, unit_points, directions, unit_space)
    inward_limit, _ = region_limit_line_search(None, unit_points, -directions, unit_space)
    grown = unit_points + np.minimum(growth_rate, outward_limit)[:, None] * directions
    shrunk = unit_points - np.minimum(growth_rate, inward_limit)[:, None] * directions
    normalized = np.unique(
        np.clip(np.vstack((unit_points, grown, shrunk)), unit_space.lower, unit_space.upper),
        axis=0,
    )
    expanded = design_space.interpolate(normalized)
    metric, options = prepare_distance_metric(
        np.vstack((normalized, unit_positive)),
        metric,
        degenerate_distance_policy=degenerate_distance_policy,
    )
    distances = _nearest_distances(normalized, unit_positive, metric, options)
    expanded_labels = distances <= growth_rate
    return expanded, np.asarray(expanded_labels, dtype=np.bool_)


def _nearest_distances(
    query: FloatArray,
    reference: FloatArray,
    metric: str,
    options: Mapping[str, object] | None,
) -> FloatArray:
    """Calculate nearest distances in bounded blocks using the same fixed metric parameters.

    Parameters
    ----------
    query, reference : numpy.ndarray
        Finite coordinate matrices with equal widths. References must have at least one row.
    metric : str
        Effective SciPy distance metric from :func:`prepare_distance_metric`.
    options : mapping or None
        Fixed metric parameters for every block.

    Returns
    -------
    numpy.ndarray
        One minimum distance per query row.

    Raises
    ------
    DistanceMetricError
        If a calculated distance is undefined or unrepresentable.

    Notes
    -----
    Each pairwise block holds at most 1024 query rows and 1024 reference rows, so it uses at
    most 8 MiB of float64 distances. Running minima retain one value per query and preserve
    dense tie behavior. Each pair distance and its minimum do not depend on the block size.
    """
    block = 1024
    result = np.full(query.shape[0], np.inf)
    for start in range(0, query.shape[0], block):
        stop = min(start + block, query.shape[0])
        for reference_start in range(0, reference.shape[0], block):
            distances = _distances(
                query[start:stop],
                reference[reference_start : reference_start + block],
                metric,
                options,
            )
            result[start:stop] = np.minimum(result[start:stop], np.min(distances, axis=1))
    return result


def _labels(value: object, size: int) -> BoolArray:
    """Require one Boolean label for each sample.

    Parameters
    ----------
    value : array_like
        Candidate label vector.
    size : int
        Number of samples.

    Returns
    -------
    numpy.ndarray
        Boolean vector with ``size`` entries.

    Raises
    ------
    ValueError
        If the labels do not have a Boolean data type, are not one-dimensional, or have
        another length. Numeric zeros and ones are rejected; convert them to Boolean first.
    """
    labels = np.asarray(value)
    if labels.dtype != np.bool_ or labels.ndim != 1 or labels.size != size:
        raise ValueError("labels must be a boolean vector with one entry per sample")
    return np.asarray(labels, dtype=np.bool_)


def _criterion_state(criterion: RegionCriterion, samples: FloatArray) -> BoolArray:
    """Extract the primary region-predicate output and require Boolean state values.

    Parameters
    ----------
    criterion : callable
        Region predicate called once with all ``samples``. A tuple result stores the
        membership mask first; later entries are ignored.
    samples : numpy.ndarray
        Points to classify, one per row.

    Returns
    -------
    numpy.ndarray
        Flattened Boolean membership vector with one entry per sample.

    Raises
    ------
    ValueError
        If the mask does not have a Boolean data type or has another entry count.

    Notes
    -----
    Requiring a Boolean data type keeps a numeric score, such as a signed distance, from being
    read as a membership state.
    """
    value = criterion(samples)
    if isinstance(value, tuple):
        value = value[0]
    state = np.asarray(value)
    if state.dtype != np.bool_ or state.size != samples.shape[0]:
        raise ValueError("region criterion must return one boolean per sample")
    return np.asarray(state.reshape(-1), dtype=np.bool_)
