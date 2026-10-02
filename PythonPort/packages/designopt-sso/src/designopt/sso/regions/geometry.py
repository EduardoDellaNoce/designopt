"""Canonical bounded geometry and normalized candidate-set comparisons.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from ..models import FloatArray
from .base import CandidateRegion, _positive_integer


def _sorted_rows(values: FloatArray) -> FloatArray:
    """Return unique rows in canonical lexicographic coordinate order."""
    return np.unique(np.round(values, 12), axis=0)


def _corner_faces(region: CandidateRegion, maximum_cells: int) -> FloatArray:
    """Represent a rectilinear region by merged, exposed coordinate faces.

    A face row contains its axis, normalized plane coordinate, and normalized
    lower/upper coordinates in the other axes. Grid work is checked before
    allocation. Coplanar neighboring rectangles are merged in axis order.
    """
    box = region.sampling_box
    domain = region.bounds
    lower = (box.lower - domain.lower) / domain.lengths
    upper = (box.upper - domain.lower) / domain.lengths
    cuts = region.cuts  # type: ignore[attr-defined]
    axes = tuple(
        np.unique(
            np.r_[
                lower[d],
                upper[d],
                [
                    (cut.anchor[d] - domain.lower[d]) / domain.lengths[d]
                    for cut in cuts
                    if box.lower[d] < cut.anchor[d] < box.upper[d]
                ],
            ]
        )
        for d in range(domain.dimension)
    )
    shape = tuple(max(1, axis.size - 1) for axis in axes)
    count = int(np.prod(shape, dtype=object))
    if count > maximum_cells:
        raise ValueError("geometry exceeds maximum_cells")
    indices = list(product(*(range(size) for size in shape)))
    centers = np.asarray(
        [
            [(axes[d][i] + axes[d][min(i + 1, axes[d].size - 1)]) / 2 for d, i in enumerate(index)]
            for index in indices
        ]
    )
    physical = domain.lower + centers * domain.lengths
    occupied = region.classify(physical).is_inside.reshape(shape)
    faces: list[np.ndarray] = []
    for index in indices:
        if not occupied[index]:
            continue
        for axis in range(domain.dimension):
            other = [d for d in range(domain.dimension) if d != axis]
            for side in (0, 1):
                neighbor = list(index)
                neighbor[axis] += -1 if side == 0 else 1
                if 0 <= neighbor[axis] < shape[axis] and occupied[tuple(neighbor)]:
                    continue
                plane = axes[axis][min(index[axis] + side, axes[axis].size - 1)]
                faces.append(
                    np.r_[
                        axis,
                        plane,
                        [axes[d][index[d]] for d in other],
                        [axes[d][min(index[d] + 1, axes[d].size - 1)] for d in other],
                    ]
                )
    width = 2 * domain.dimension
    rows = _sorted_rows(np.asarray(faces).reshape(-1, width))
    changed = True
    while changed:
        changed = False
        for coordinate in range(domain.dimension - 1):
            for i in range(rows.shape[0]):
                if changed:
                    break
                for j in range(i + 1, rows.shape[0]):
                    lo, hi = 2 + coordinate, 2 + domain.dimension - 1 + coordinate
                    mask = np.ones(width, dtype=bool)
                    mask[[lo, hi]] = False
                    if not np.array_equal(rows[i, mask], rows[j, mask]):
                        continue
                    if rows[i, hi] == rows[j, lo] or rows[j, hi] == rows[i, lo]:
                        merged = rows[i].copy()
                        merged[lo] = min(rows[i, lo], rows[j, lo])
                        merged[hi] = max(rows[i, hi], rows[j, hi])
                        rows = _sorted_rows(np.vstack((np.delete(rows, [i, j], axis=0), merged)))
                        changed = True
                        break
            if changed:
                break
    return rows


def _convex_vertices(region: CandidateRegion, maximum_cells: int) -> FloatArray:
    """Return canonical normalized boundary vertices for convex candidates."""
    from .bounding_box import BoundingBoxRegion
    from .convex_hull import ConvexHullRegion
    from .planar import PlanarRegion

    if isinstance(region, BoundingBoxRegion):
        box = region.box or region.bounds
        if 2**box.dimension > maximum_cells:
            raise ValueError("geometry exceeds maximum_cells")
        points = np.asarray(list(product(*zip(box.lower, box.upper, strict=True))))
    elif isinstance(region, ConvexHullRegion):
        vertices = region.vertices
        if vertices is None:
            return _convex_vertices(
                BoundingBoxRegion(region.bounds, region.sampling_box), maximum_cells
            )
        points = vertices
    elif isinstance(region, PlanarRegion):
        if region.definition is None:
            envelope = region.sampling_box
            region = replace(
                region.generated(np.vstack((envelope.lower, envelope.upper)), region.cuts),
                sampling_bounds=envelope,
            )
        points, _, _ = region.convex_hull(maximum_candidates=maximum_cells)
    else:
        raise ValueError("unsupported candidate geometry comparison")
    normalized = (points - region.bounds.lower) / region.bounds.lengths
    if normalized.shape[0] > normalized.shape[1] and normalized.shape[1] > 1:
        span = np.ptp(normalized, axis=0)
        active = span > 1e-12
        if np.count_nonzero(active) > 1:
            reduced = normalized[:, active]
            if np.linalg.matrix_rank(reduced - reduced[0]) == reduced.shape[1]:
                normalized = normalized[ConvexHull(reduced).vertices]
    return _sorted_rows(normalized)


def geometry_key(region: CandidateRegion, *, maximum_cells: int = 100_000) -> tuple[float, ...]:
    """Return the geometry tie key in normalized declared-variable order.

    Each lower endpoint immediately precedes its upper endpoint in declared
    variable order, followed by sorted convex boundary vertices or canonical
    merged rectilinear faces. Smaller keys win exact
    objective ties. Redundant cuts and evidence rows do not change the key.
    """
    from .corner import CornerRemovalRegion

    maximum_cells = _positive_integer(maximum_cells, "maximum_cells")
    custom_key = getattr(region, "geometry_key", None)
    if callable(custom_key):
        values = np.asarray(custom_key(), dtype=float)
        if (
            values.ndim != 1
            or values.size < 2 * region.bounds.dimension
            or np.any(~np.isfinite(values))
        ):
            raise ValueError(
                "geometry_key must return finite endpoints and canonical geometry values"
            )
        return tuple(float(value) for value in values)
    geometry = (
        _corner_faces(region, maximum_cells)
        if isinstance(region, CornerRemovalRegion)
        else _convex_vertices(region, maximum_cells)
    )
    if isinstance(region, CornerRemovalRegion) and geometry.size:
        endpoints = np.r_[
            [np.min(geometry[geometry[:, 0] == d, 1]) for d in range(region.bounds.dimension)],
            [np.max(geometry[geometry[:, 0] == d, 1]) for d in range(region.bounds.dimension)],
        ]
    else:
        endpoints = (
            np.r_[np.min(geometry, axis=0), np.max(geometry, axis=0)]
            if geometry.size
            else np.full(2 * region.bounds.dimension, np.inf)
        )
    endpoints = endpoints.reshape(2, region.bounds.dimension).T.ravel()
    return tuple(
        float(value) for value in np.round(np.concatenate((endpoints, geometry.ravel())), 12)
    )


def _directed_convex_distance(source: FloatArray, target: FloatArray) -> float:
    """Compute vertex-to-convex-set L-infinity distance with bounded LPs."""
    if not source.size or not target.size:
        return 0.0 if source.shape == target.shape else 1.0
    n, dimension = target.shape
    matrix = np.vstack(
        (np.c_[target.T, -np.ones(dimension)], np.c_[-target.T, -np.ones(dimension)])
    )
    objective = np.r_[np.zeros(n), 1.0]
    distance = 0.0
    for point in source:
        result = linprog(
            objective,
            A_ub=matrix,
            b_ub=np.r_[point, -point],
            A_eq=np.r_[np.ones(n), 0.0][None, :],
            b_eq=[1.0],
            bounds=[(0.0, None)] * (n + 1),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not result.success:
            raise ValueError("candidate geometry distance failed")
        distance = max(distance, float(result.fun))
    return distance


def geometry_change(
    prior: CandidateRegion, current: CandidateRegion, *, maximum_cells: int = 100_000
) -> float:
    """Compare bounded sets in normalized domain coordinates.

    Convex sets use symmetric L-infinity Hausdorff distance. Rectilinear sets
    compare canonical exposed faces; changed face topology conservatively
    returns one, otherwise maximum face endpoint movement is used. Unsupported
    analytical/custom geometry raises rather than certifying convergence.
    """
    from .bounding_box import BoundingBoxRegion
    from .corner import CornerRemovalRegion

    maximum_cells = _positive_integer(maximum_cells, "maximum_cells")
    if not np.array_equal(prior.bounds.as_array(), current.bounds.as_array()):
        raise ValueError("geometry domains must match")
    custom_change = getattr(prior, "geometry_change", None)
    if callable(custom_change):
        value = np.asarray(custom_change(current))
        if value.ndim != 0 or np.iscomplexobj(value) or not np.isfinite(value) or value < 0:
            raise ValueError("geometry_change must return a finite nonnegative real scalar")
        return float(value)
    if isinstance(prior, BoundingBoxRegion) and isinstance(current, BoundingBoxRegion):
        return float(
            np.max(
                np.abs(
                    (
                        (prior.box or prior.bounds).as_array()
                        - (current.box or current.bounds).as_array()
                    )
                    / prior.bounds.lengths
                )
            )
        )
    if isinstance(prior, CornerRemovalRegion) and isinstance(current, CornerRemovalRegion):
        first, second = _corner_faces(prior, maximum_cells), _corner_faces(current, maximum_cells)
        if first.shape != second.shape or not np.array_equal(first[:, 0], second[:, 0]):
            return 1.0
        return float(np.max(np.abs(first[:, 1:] - second[:, 1:]))) if first.size else 0.0
    if isinstance(prior, CornerRemovalRegion) or isinstance(current, CornerRemovalRegion):
        raise ValueError("unsupported mixed candidate geometry comparison")
    first, second = _convex_vertices(prior, maximum_cells), _convex_vertices(current, maximum_cells)
    return max(_directed_convex_distance(first, second), _directed_convex_distance(second, first))


def _geometry_is_subset(
    proposed: CandidateRegion, container: CandidateRegion, *, maximum_cells: int = 100_000
) -> bool:
    """Prove callback containment for convex or same-kind corner candidates.

    Convex comparisons allow the normalized LP feasibility tolerance of 1e-9.
    Corner comparisons check every cell and face in the common axis partition,
    within the explicit point-work cap. Mixed corner/convex containment is an
    unsupported callback contract rather than an unproved containment claim.
    """
    from .corner import CornerRemovalRegion

    maximum_cells = _positive_integer(maximum_cells, "maximum_cells")
    if not np.array_equal(proposed.bounds.as_array(), container.bounds.as_array()):
        return False
    custom_subset = getattr(proposed, "is_geometry_subset_of", None)
    if callable(custom_subset):
        value = custom_subset(container)
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError("is_geometry_subset_of must return bool")
        return bool(value)
    if isinstance(proposed, CornerRemovalRegion) and isinstance(container, CornerRemovalRegion):
        domain = proposed.bounds
        axes = []
        for dimension in range(domain.dimension):
            knots = np.unique(
                np.r_[
                    domain.lower[dimension],
                    domain.upper[dimension],
                    proposed.sampling_box.as_array()[:, dimension],
                    container.sampling_box.as_array()[:, dimension],
                    [
                        cut.anchor[dimension]
                        for cut in (*proposed.cuts, *container.cuts)
                        if domain.lower[dimension] < cut.anchor[dimension] < domain.upper[dimension]
                    ],
                ]
            )
            axes.append(np.sort(np.r_[knots, (knots[:-1] + knots[1:]) / 2]))
        if int(np.prod([axis.size for axis in axes], dtype=object)) > maximum_cells:
            raise ValueError("trimmer geometry exceeds maximum_cells")
        points = np.asarray(list(product(*axes)))
        return not bool(
            np.any(proposed.classify(points).is_inside & ~container.classify(points).is_inside)
        )
    if isinstance(proposed, CornerRemovalRegion) or isinstance(container, CornerRemovalRegion):
        raise ValueError("unsupported mixed trimmer geometry containment")
    source = _convex_vertices(proposed, maximum_cells)
    target = _convex_vertices(container, maximum_cells)
    return _directed_convex_distance(source, target) <= 1e-9
