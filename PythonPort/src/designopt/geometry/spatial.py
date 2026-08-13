"""Distance selection, label boundaries, and region line searches.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial.distance import cdist

from designopt.core._arrays import BoolArray, FloatArray, IntArray, as_samples
from designopt.core.evaluation import measure_normalization_factor
from designopt.geometry.box import Box

RegionCriterion = Callable[[FloatArray], object]


def closest_points_with_different_labels(
    samples: object,
    labels: object,
    *,
    metric: str = "euclidean",
) -> BoolArray:
    """Mark samples nearest to at least one opposite-labeled sample."""

    points = as_samples(samples)
    label_array = _labels(labels, points.shape[0])
    positive_indices = np.flatnonzero(label_array)
    negative_indices = np.flatnonzero(~label_array)
    selected = np.zeros(points.shape[0], dtype=np.bool_)
    if positive_indices.size == 0 or negative_indices.size == 0:
        return selected
    distances = _distances(points[negative_indices], points[positive_indices], metric)
    selected[positive_indices[np.argmin(distances, axis=1)]] = True
    selected[negative_indices[np.argmin(distances, axis=0)]] = True
    return selected


def boundary_samples(
    samples: object,
    labels: object,
    metrics: Sequence[str] = ("euclidean", "seuclidean", "cityblock", "chebyshev", "mahalanobis"),
) -> BoolArray:
    """Estimate a class boundary by combining nearest points under metrics."""

    points = as_samples(samples)
    label_array = _labels(labels, points.shape[0])
    result = np.zeros(points.shape[0], dtype=np.bool_)
    for metric in metrics:
        result |= closest_points_with_different_labels(points, label_array, metric=metric)
    return result


def _distances(first: FloatArray, second: FloatArray, metric: str) -> FloatArray:
    normalized_metric = "chebyshev" if metric.casefold() == "chebychev" else metric.casefold()
    if normalized_metric == "seuclidean":
        variance = np.var(np.vstack((first, second)), axis=0, ddof=1)
        variance[~np.isfinite(variance) | (variance <= 0.0)] = 1.0
        return np.asarray(cdist(first, second, metric="seuclidean", V=variance), dtype=np.float64)
    if normalized_metric == "mahalanobis":
        covariance = np.cov(np.vstack((first, second)), rowvar=False)
        covariance = np.atleast_2d(covariance)
        inverse = np.linalg.pinv(covariance)
        return np.asarray(cdist(first, second, metric="mahalanobis", VI=inverse), dtype=np.float64)
    return np.asarray(cdist(first, second, metric=normalized_metric), dtype=np.float64)


def select_max_distance(
    reference: object,
    query: object,
    n_select: int | None = None,
    *,
    normalize_dimensions: bool = True,
    metric: str = "euclidean",
) -> IntArray:
    """Greedily select query rows farthest from references and selections."""

    query_points = as_samples(query)
    reference_points = as_samples(reference)
    if reference_points.shape[1] != query_points.shape[1]:
        raise ValueError("reference and query widths must match")
    count = query_points.shape[0] if n_select is None else n_select
    if count < 0 or count > query_points.shape[0]:
        raise ValueError("n_select must be between zero and the query row count")
    if count == 0:
        return np.empty(0, dtype=np.int64)
    if normalize_dimensions:
        combined = np.vstack((reference_points, query_points))
        factor = measure_normalization_factor(combined)
        origin = np.min(combined, axis=0)
        query_points = (query_points - origin) / factor
        reference_points = (reference_points - origin) / factor
    if reference_points.shape[0] == 0:
        distance = np.full(query_points.shape[0], np.inf)
    else:
        distance = np.min(_distances(query_points, reference_points, metric), axis=1)
    selected = np.empty(count, dtype=np.int64)
    for index in range(count):
        chosen = int(np.argmax(distance))
        selected[index] = chosen
        new_distance = _distances(query_points, query_points[[chosen]], metric)[:, 0]
        distance = np.minimum(distance, new_distance)
        distance[selected[: index + 1]] = -np.inf
    return selected


def sort_min_distance(
    query: object,
    n_initial_points: int | None = None,
    *,
    normalize_dimensions: bool = True,
    metric: str = "euclidean",
) -> tuple[IntArray, FloatArray]:
    """Find the greedy nearest-neighbor path with smallest maximum segment."""

    points = as_samples(query)
    n_sample = points.shape[0]
    if n_sample == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if n_sample == 1:
        return np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float64)
    if normalize_dimensions:
        factor = measure_normalization_factor(points)
        points = (points - np.min(points, axis=0)) / factor
    n_initial = n_sample if n_initial_points is None else min(max(n_initial_points, 1), n_sample)
    distances = _distances(points, points, metric)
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
    """Find the last inside and first outside steps along bounded rays."""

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
) -> tuple[FloatArray, BoolArray]:
    """Grow and shrink labeled samples radially around the positive centroid.

    Labels for the expanded unique sample are assigned by normalized distance
    to the nearest original positive point.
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
    center = np.mean(positive, axis=0)
    offsets = points - center
    l1_norm = np.linalg.norm(offsets, ord=1, axis=1)
    directions = np.zeros_like(offsets)
    nonzero = l1_norm > 0.0
    directions[nonzero] = offsets[nonzero] / l1_norm[nonzero, None]
    displacement = design_space.lengths * directions
    outward_limit, _ = region_limit_line_search(None, points, displacement, design_space)
    inward_limit, _ = region_limit_line_search(None, points, -displacement, design_space)
    grown = points + np.minimum(growth_rate, outward_limit)[:, None] * displacement
    shrunk = points - np.minimum(growth_rate, inward_limit)[:, None] * displacement
    expanded = np.unique(
        np.clip(np.vstack((points, grown, shrunk)), design_space.lower, design_space.upper),
        axis=0,
    )
    normalization = design_space.lengths.copy()
    normalization[normalization == 0.0] = 1.0
    distances = _distances(expanded / normalization, positive / normalization, metric)
    expanded_labels = np.min(distances, axis=1) <= growth_rate
    return expanded, np.asarray(expanded_labels, dtype=np.bool_)


def _labels(value: object, size: int) -> BoolArray:
    labels = np.asarray(value)
    if labels.dtype != np.bool_ or labels.ndim != 1 or labels.size != size:
        raise ValueError("labels must be a boolean vector with one entry per sample")
    return np.asarray(labels, dtype=np.bool_)


def _criterion_state(criterion: RegionCriterion, samples: FloatArray) -> BoolArray:
    value = criterion(samples)
    if isinstance(value, tuple):
        value = value[0]
    state = np.asarray(value)
    if state.dtype != np.bool_ or state.size != samples.shape[0]:
        raise ValueError("region criterion must return one boolean per sample")
    return np.asarray(state.reshape(-1), dtype=np.bool_)
