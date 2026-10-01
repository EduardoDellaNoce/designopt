"""Distance selection, label boundaries, and region line searches.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isqrt, prod

import numpy as np
from scipy.spatial.distance import cdist

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_integer_array,
    as_samples,
)
from designopt.core.geometry.box import Box
from designopt.core.resources import ResourceBudgetPolicy

RegionCriterion = Callable[[FloatArray], object]


@dataclass(frozen=True, slots=True)
class DesignSpaceGridData(ImmutableArrayRecord):
    """Evaluation points, outputs, and metadata for a design-space grid.

    Parameters
    ----------
    points_evaluated : numpy.ndarray
        Full sample-major design matrix passed to the callback.
    function_values : numpy.ndarray
        Primary scalar output, kept as a one-column sample matrix.
    secondary_function_values : numpy.ndarray, optional
        Secondary scalar output (normally equality constraints), or an empty
        matrix when that constraint channel is absent.
    evaluation_data : object, optional
        Uninterpreted auxiliary callback output.
    """

    points_evaluated: FloatArray
    function_values: FloatArray
    secondary_function_values: FloatArray | None = None
    evaluation_data: object | None = field(
        default=None,
        metadata={"immutable": "opaque"},
    )


def compute_design_space_grid_value(
    function: Callable[..., object],
    design_space: Box,
    *,
    number_points: int | Sequence[int] = 100,
    fixed_variables: object | None = None,
    is_objective_function: bool = False,
    is_constraint_function: bool = False,
    objective_options: Mapping[str, object] | None = None,
    constraint_options: Mapping[str, object] | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> tuple[FloatArray | tuple[FloatArray, FloatArray], DesignSpaceGridData]:
    """Evaluate a callable on a structured one-, two-, or three-dimensional grid.

    Parameters
    ----------
    function : callable
        Vectorized objective, constraint, or general scalar callback.
    design_space : Box
        Axis-aligned bounds for the full design vector.
    number_points : int or sequence of int, default=100
        Positive grid count for each free dimension.
    fixed_variables : array_like, optional
        One value per design dimension. NaN marks a free dimension; finite
        entries fix a dimension within its bounds. Exactly one to three
        dimensions must remain free.
    is_objective_function, is_constraint_function : bool, default=False
        Interpret tuple outputs using the corresponding toolbox convention.
    objective_options, constraint_options : mapping, optional
        Keyword arguments expanded into the selected callback type.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds grid evaluations and deterministic live-array estimates before
        grid allocation or any callback. Defaults to the standard policy.

    Returns
    -------
    grid : numpy.ndarray or tuple of numpy.ndarray
        Coordinate grids with the scalar output in the final axis. Constraints
        return separate inequality and equality grids.
    data : DesignSpaceGridData
        Flattened evaluated points, raw sample-major outputs, and metadata.

    Raises
    ------
    ValueError
        If fixed variables, grid counts, callback rows, or scalar-output
        requirements are invalid.

    Notes
    -----
    A single-output constraint is interpreted as inequalities with an empty
    equality channel.
    """

    fixed = (
        np.full(design_space.dimension, np.nan)
        if fixed_variables is None
        else as_float_array(fixed_variables, name="fixed_variables").reshape(-1)
    )
    if fixed.shape != (design_space.dimension,) or np.any(np.isinf(fixed)):
        raise ValueError("fixed_variables must contain one finite value or NaN per dimension")
    specified = ~np.isnan(fixed)
    if np.any(fixed[specified] < design_space.lower[specified]) or np.any(
        fixed[specified] > design_space.upper[specified]
    ):
        raise ValueError("fixed variables must lie within the design space")
    free = np.flatnonzero(np.isnan(fixed))
    if not 1 <= free.size <= 3:
        raise ValueError("one, two, or three dimensions must remain free")
    raw_counts = as_integer_array(number_points, name="number_points", minimum=1)
    counts = (
        np.full(free.size, int(raw_counts), dtype=np.int64)
        if raw_counts.ndim == 0
        else raw_counts.reshape(-1)
    )
    if counts.shape != (free.size,) or np.any(counts < 1):
        raise ValueError("number_points must be positive and match the free dimensions")
    policy = resource_policy or ResourceBudgetPolicy()
    total = prod(int(count) for count in counts)
    policy.require_at_most(total, "maximum_evaluations", "design-space grid")
    policy.estimate_allocation(
        total,
        design_space.dimension + 2 * int(free.size) + 2,
        copies=2,
        operation="design-space grid",
    )
    intervals = [
        Box(design_space.lower[[index]], design_space.upper[[index]]).interpolate(
            (
                np.asarray([0.5])
                if counts[position] == 1
                else np.linspace(0.0, 1.0, counts[position])
            )[:, None]
        )[:, 0]
        for position, index in enumerate(free)
    ]
    grids = np.meshgrid(*intervals, indexing="xy" if free.size > 1 else "ij")
    free_points = np.column_stack([grid.reshape(-1) for grid in grids])
    points = np.tile(fixed, (free_points.shape[0], 1))
    points[:, free] = free_points
    callback_options = objective_options if is_objective_function else constraint_options
    raw = function(points, **dict(callback_options or {}))
    metadata: object | None = None
    secondary: FloatArray | None = None
    if isinstance(raw, tuple):
        if len(raw) not in {2, 3}:
            raise ValueError("grid function tuple must contain two or three values")
        primary_raw = raw[0]
        if is_objective_function:
            metadata = raw[1]
        else:
            secondary = _grid_values(raw[1], points.shape[0], "secondary values")
            metadata = raw[2] if len(raw) == 3 else None
    else:
        primary_raw = raw
    primary = _grid_values(primary_raw, points.shape[0], "function values")
    if primary.shape[1] != 1 or (secondary is not None and secondary.shape[1] not in {0, 1}):
        raise ValueError("grid visualization requires scalar primary and secondary outputs")

    def full_grid(values: FloatArray) -> FloatArray:
        """Append one output channel to the structured coordinate grids.

        Parameters
        ----------
        values : numpy.ndarray
            Sample-major scalar channel with one row per grid point. An empty
            second dimension requests coordinates without an output channel.

        Returns
        -------
        numpy.ndarray
            Structured grid whose final axis contains the free coordinates and,
            when present, the scalar output values.
        """
        grid_shape = grids[0].shape
        coordinates = [grid.reshape(grid_shape) for grid in grids]
        if values.shape[1] == 0:
            return np.stack(coordinates, axis=-1)
        return np.stack((*coordinates, values[:, 0].reshape(grid_shape)), axis=-1)

    primary_grid = full_grid(primary)
    result: FloatArray | tuple[FloatArray, FloatArray]
    if secondary is None and not is_constraint_function:
        result = primary_grid
    else:
        if secondary is None:
            secondary = np.empty((points.shape[0], 0), dtype=np.float64)
        result = primary_grid, full_grid(secondary)
    return result, DesignSpaceGridData(points, primary, secondary, metadata)


def _grid_values(value: object, count: int, name: str) -> FloatArray:
    """Coerce a grid callback channel to one finite row per point."""
    values = as_float_array(value, name=name)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != count or np.any(~np.isfinite(values)):
        raise ValueError(f"{name} must be finite with one row per grid point")
    return values


def closest_points_with_different_labels(
    samples: object,
    labels: object,
    *,
    metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    maximum_pairwise_distances: int | None = 1_000_000,
    degenerate_distance_policy: str = "error",
) -> BoolArray:
    """Mark samples nearest to at least one opposite-labeled sample.

    Parameters
    ----------
    samples : array_like
        Finite sample-major points.
    labels : array_like of bool
        One binary class label per row.
    metric : str, default="euclidean"
        Distance metric understood by :func:`scipy.spatial.distance.cdist`.
    distance_options : mapping, optional
        Additional metric-specific keyword arguments.
    maximum_pairwise_distances : int | None, default=1000000
        Maximum distances materialized in one block. ``None`` explicitly
        requests the historical dense matrix.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit policy for singular pooled scale or covariance. Pseudoinverse
        is supported for Mahalanobis only; Euclidean replaces the metric.

    Returns
    -------
    numpy.ndarray
        Boolean selection mask. For every point in each class, its nearest
        point in the opposite class is marked. A single-class input returns an
        all-false mask.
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
    """Estimate a class boundary by combining several distance metrics.

    Parameters
    ----------
    samples : array_like
        Sample-major finite points.
    labels : array_like of bool
        One class label per row.
    metrics : sequence of str
        Distance metrics combined into the estimate.
    maximum_pairwise_distances : int | None, default=1000000
        Maximum distances materialized in one metric block. ``None``
        explicitly requests the historical dense matrices.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit singular-metric policy forwarded to each boundary selection.

    Returns
    -------
    numpy.ndarray
        Boolean boundary-selection mask.

    Returns a Boolean mask equal to the union of
    :func:`closest_points_with_different_labels` selections for ``metrics``.
    The defaults combine Euclidean, standardized Euclidean, city-block,
    Chebyshev, and Mahalanobis distance.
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
    """Compute distances using operation-fixed, prevalidated metric parameters."""
    normalized_metric = "chebyshev" if metric.casefold() == "chebychev" else metric.casefold()
    supplied = dict(options or {})
    return np.asarray(
        cdist(first, second, metric=normalized_metric, **supplied),
        dtype=np.float64,
    )


def prepare_distance_metric(
    samples: object,
    metric: str,
    distance_options: Mapping[str, object] | None = None,
    *,
    degenerate_distance_policy: str = "error",
    resource_policy: ResourceBudgetPolicy | None = None,
) -> tuple[str, dict[str, object]]:
    """Prepare a distance metric using one fixed pooled population.

    Parameters
    ----------
    samples : array_like
        Finite sample-major coordinates of all rows participating in the
        operation. Apply any coordinate normalization before preparing this
        metric, then use the same coordinates and returned parameters for
        every distance block or traversal step.
    metric : str
        SciPy distance metric name.
    distance_options : mapping, optional
        Authoritative metric options. Standardized Euclidean accepts a finite
        positive variance vector V; Mahalanobis accepts a finite symmetric
        positive-definite inverse covariance VI.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit response to singular estimated scale/covariance. Pseudoinverse
        applies to Mahalanobis and permits a supplied semidefinite VI.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds population rows and known variance/covariance arrays. Native
        estimation and distance backend workspace is opaque.

    Returns
    -------
    metric : str
        Effective metric, including an explicitly selected Euclidean fallback.
    options : dict
        Fixed options suitable for scipy.spatial.distance.cdist.

    User-supplied ``V`` and ``VI`` values remain authoritative. Otherwise the
    standardized variance or covariance inverse is derived exactly once
    from all reference and query rows participating in a selection operation.
    """

    reference_population = as_samples(samples)
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(
        int(reference_population.shape[0]), "maximum_samples", "pooled metric population"
    )
    normalized_metric = "chebyshev" if metric.casefold() == "chebychev" else metric.casefold()
    if degenerate_distance_policy not in {"error", "euclidean", "pseudoinverse"}:
        raise ValueError("degenerate_distance_policy must be error, euclidean, or pseudoinverse")
    supplied = dict(distance_options or {})
    dimension = reference_population.shape[1]
    if normalized_metric == "mahalanobis":
        policy.estimate_allocation(
            int(dimension), int(dimension), copies=3, operation="pooled covariance arrays"
        )
    elif normalized_metric == "seuclidean":
        policy.estimate_allocation(int(dimension), copies=2, operation="pooled variance arrays")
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
    resource_policy: ResourceBudgetPolicy | None = None,
    degenerate_distance_policy: str = "error",
) -> IntArray:
    """Greedily select query rows farthest from references and prior selections.

    Parameters
    ----------
    reference, query : array_like
        Sample-major point matrices with equal column counts. ``reference`` may
        have zero rows.
    n_select : int, optional
        Number of query rows to select; defaults to all rows.
    normalize_dimensions : bool, default=True
        Translate and scale pooled points before measuring distances.
    metric, distance_options : optional
        SciPy distance name and keyword arguments. When standardized Euclidean
        or Mahalanobis parameters are omitted, they are computed once from the
        pooled reference rows and all query rows, then held fixed throughout
        greedy selection.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit fallback for a singular pooled metric estimate.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds known coordinate/output arrays and planned distance comparisons.
        Opaque SciPy metric workspace is outside deterministic estimates.

    Returns
    -------
    numpy.ndarray
        Zero-based query-row indices in greedy selection order. Each chosen row
        maximizes its minimum distance to references and earlier selections.
    """

    query_points = as_samples(query)
    reference_points = as_samples(reference)
    if reference_points.shape[1] != query_points.shape[1]:
        raise ValueError("reference and query widths must match")
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(int(query_points.shape[0]), "maximum_samples", "distance selection")
    count = (
        int(query_points.shape[0])
        if n_select is None
        else int(as_integer_array(n_select, name="n_select", ndim=0, minimum=0))
    )
    if count < 0 or count > query_points.shape[0]:
        raise ValueError("n_select must be between zero and the query row count")
    if count == 0:
        return np.empty(0, dtype=np.int64)
    n_query, dimension = map(int, query_points.shape)
    n_reference = int(reference_points.shape[0])
    coordinate_bytes = (n_query + n_reference) * dimension * 8 * (3 if normalize_dimensions else 1)
    retained_bytes = coordinate_bytes + n_query * 16 + count * 8 + dimension * dimension * 16
    policy.require_at_most(
        retained_bytes, "maximum_memory_estimate_bytes", "distance coordinates and outputs"
    )
    policy.require_at_most(
        n_query * n_reference + n_query * max(count - 1, 0),
        "maximum_evaluations",
        "distance selection comparisons",
    )
    if normalize_dimensions:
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
        resource_policy=policy,
    )
    if reference_points.shape[0] == 0:
        distance = np.full(query_points.shape[0], np.inf)
    else:
        distance = _nearest_distances(
            query_points,
            reference_points,
            metric,
            fixed_distance_options,
            policy,
            reserved_bytes=retained_bytes,
        )
    selected = np.empty(count, dtype=np.int64)
    for index in range(count):
        chosen = int(np.argmax(distance))
        selected[index] = chosen
        if index == count - 1:
            break
        new_distance = _nearest_distances(
            query_points,
            query_points[[chosen]],
            metric,
            fixed_distance_options,
            policy,
            reserved_bytes=retained_bytes,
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
    resource_policy: ResourceBudgetPolicy | None = None,
    degenerate_distance_policy: str = "error",
) -> tuple[IntArray, FloatArray]:
    """Find a greedy nearest-neighbor path with a small worst segment.

    Parameters
    ----------
    query : array_like
        Sample-major points to order.
    n_initial_points : int, optional
        Number of leading rows to try as starting points. Values are clipped to
        ``[1, n_samples]``; all rows are tried by default.
    normalize_dimensions : bool, default=True
        Normalize columns before distance calculation.
    metric, distance_options : optional
        SciPy distance name and keyword arguments.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit fallback for a singular pooled metric estimate.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds coordinate/path arrays, the dense distance matrix, and planned
        traversal comparisons. Native SciPy workspace is not estimated.

    Returns
    -------
    order : numpy.ndarray
        Zero-based row order of the best greedy path.
    path_distance : numpy.ndarray
        Distance from the preceding row; the first entry is zero.
    """

    points = as_samples(query)
    n_sample = points.shape[0]
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(int(n_sample), "maximum_samples", "nearest-neighbor path samples")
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
    policy.estimate_allocation(
        int(n_sample), int(points.shape[1]), copies=3, operation="nearest-neighbor path coordinates"
    )
    policy.estimate_allocation(n_sample, n_sample, operation="nearest-neighbor path distances")
    policy.require_at_most(
        n_initial * n_sample * n_sample,
        "maximum_evaluations",
        "nearest-neighbor path comparisons; reduce n_initial_points",
    )
    if normalize_dimensions:
        points = Box(np.min(points, axis=0), np.max(points, axis=0)).unit_coordinates(points)
    metric, fixed_options = prepare_distance_metric(
        points,
        metric,
        distance_options,
        degenerate_distance_policy=degenerate_distance_policy,
        resource_policy=policy,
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
    """Find the last same-state and first changed-state steps along bounded rays.

    Parameters
    ----------
    region_criterion : callable or None
        Vectorized predicate returning one Boolean per sample, optionally as the
        first element of a tuple. ``None`` searches only for the box boundary.
    initial_points, directions : array_like
        Equally shaped matrices. Each row defines ``initial + step * direction``.
    design_space : Box
        Inclusive bounds containing all initial points.
    max_iterations : int, default=20
        Iteration budget for the initial search and binary refinement.
    first_search : {"bracketing", "linear", "none"}, default="bracketing"
        Strategy used to find a criterion-state change before bisection.
    tolerance : float, optional
        Positive absolute step-width stopping tolerance for bisection.

    Returns
    -------
    inside_step : numpy.ndarray
        Last step retaining the initial predicate state, or the box-boundary
        step if no state change was found.
    outside_step : numpy.ndarray or None
        First step with a changed state. Rows without a change are NaN. ``None``
        is returned when ``region_criterion`` is absent.
    """

    initial = as_samples(initial_points)
    direction = as_samples(directions)
    if direction.shape != initial.shape or initial.shape[1] != design_space.dimension:
        raise ValueError("initial points, directions, and design space dimensions must match")
    if not np.all(design_space.classify(initial)[0]):
        raise ValueError("initial points must lie inside the design space")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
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
    resource_policy: ResourceBudgetPolicy | None = None,
    degenerate_distance_policy: str = "error",
) -> tuple[FloatArray, BoolArray]:
    """Grow and shrink labeled samples radially around the positive centroid.

    Parameters
    ----------
    samples : array_like
        Original points inside ``design_space``.
    labels : array_like of bool
        One label per point; at least one must be true.
    design_space : Box
        Bounds used for direction scaling and clipping.
    growth_rate : float
        Nonnegative radial displacement and labeling radius in normalized box
        coordinates.
    metric : str, default="euclidean"
        Distance metric for assigning labels to expanded points.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds expanded rows, known coordinate arrays, and labeling comparisons.
    degenerate_distance_policy : {"error", "euclidean", "pseudoinverse"}, default="error"
        Explicit fallback for a singular pooled metric estimate.

    Returns
    -------
    expanded_samples : numpy.ndarray
        Unique original, outward-grown, and inward-shrunk points.
    expanded_labels : numpy.ndarray
        Labels based on normalized distance to the nearest original positive
        sample.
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
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(
        3 * int(points.shape[0]), "maximum_samples", "positive-region growth rows"
    )
    policy.require_at_most(
        3 * int(points.shape[0]) * int(positive.shape[0]),
        "maximum_evaluations",
        "positive-region growth comparisons",
    )
    policy.estimate_allocation(
        3 * int(points.shape[0]),
        int(points.shape[1]),
        copies=6,
        operation="positive-region growth arrays",
    )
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
        resource_policy=policy,
    )
    distances = _nearest_distances(normalized, unit_positive, metric, options, policy)
    expanded_labels = distances <= growth_rate
    return expanded, np.asarray(expanded_labels, dtype=np.bool_)


def _nearest_distances(
    query: FloatArray,
    reference: FloatArray,
    metric: str,
    options: Mapping[str, object] | None,
    policy: ResourceBudgetPolicy,
    *,
    reserved_bytes: int = 0,
) -> FloatArray:
    """Compute exact nearest distances in blocks with a fixed metric population.

    The policy bounds each pairwise block, not opaque metric callback storage.
    Running minima retain one value per query and preserve dense tie behavior.
    """
    policy.estimate_allocation(int(query.shape[0]), operation="nearest-distance minima")
    available_bytes = policy.maximum_memory_estimate_bytes - reserved_bytes
    policy.require_at_most(
        reserved_bytes + 16, "maximum_memory_estimate_bytes", "nearest-distance block"
    )
    block = max(1, min(1024, (isqrt(1 + 4 * (available_bytes // 8)) - 1) // 2))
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
    """Validate one Boolean label per sample."""
    labels = np.asarray(value)
    if labels.dtype != np.bool_ or labels.ndim != 1 or labels.size != size:
        raise ValueError("labels must be a boolean vector with one entry per sample")
    return np.asarray(labels, dtype=np.bool_)


def _criterion_state(criterion: RegionCriterion, samples: FloatArray) -> BoolArray:
    """Extract and validate a region predicate's primary Boolean state."""
    value = criterion(samples)
    if isinstance(value, tuple):
        value = value[0]
    state = np.asarray(value)
    if state.dtype != np.bool_ or state.size != samples.shape[0]:
        raise ValueError("region criterion must return one boolean per sample")
    return np.asarray(state.reshape(-1), dtype=np.bool_)
