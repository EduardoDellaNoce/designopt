"""Extract surrogate level-set polygons with marching tetrahedra.

Subdivide each grid cube, interpolate crossed edges, and order the resulting planar polygons.
These shared geometric steps support three-dimensional boundary and progress plots.

A level set contains points with the same predicted response. In three dimensions, this
is an isosurface.
Marching tetrahedra splits each cube into four-corner solids and interpolates edges that
cross the response level.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from math import prod

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray
from designopt.core.resources import ResourceBudgetPolicy


def _crosses_level(scores: FloatArray, level: float) -> bool:
    """Test whether vertex scores intersect a requested isosurface level.

    An isosurface contains points with the same score. The vertex range must reach that
    score for an intersection to exist.
    """
    if not np.isfinite(level):
        raise ValueError("level must be finite")
    return bool(np.min(scores) <= level <= np.max(scores))


_CUBE_VERTICES: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)
_CUBE_TETRAHEDRA: tuple[tuple[int, int, int, int], ...] = (
    (0, 5, 1, 6),
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
)
_TETRAHEDRON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


def _marching_tetrahedra(
    first: FloatArray,
    second: FloatArray,
    third: FloatArray,
    scores: FloatArray,
    level: float,
    *,
    resource_policy: ResourceBudgetPolicy | None = None,
    retained_bytes: int = 0,
) -> list[NDArray[np.float64]]:
    """Generate bounded level-set triangles by subdividing grid cubes into tetrahedra.

    Parameters
    ----------
    first, second, third, scores : ndarray of shape (nx, ny, nz)
        Coordinate grids and response values. Each dimension has at least two nodes.
    level : float
        Finite response level to extract.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds known array bytes for the grids, screening, and retained triangles.
    retained_bytes : int, default=0
        Already planned live array bytes, including the supplied grids and scores.
        Additional caller caches can be included. Zero counts only supplied array bytes.

    Returns
    -------
    list of ndarray of shape (3, 3)
        Triangle vertices, or an empty list when the response range misses the level.

    Raises
    ------
    ValueError
        If the level, grid shapes, or retained byte estimate is invalid.
    OverflowError
        If known array storage exceeds maximum_memory_estimate_bytes.

    Notes
    -----
    A level set contains points with the same score. Each cube splits into six four-corner
    solids, called tetrahedra. Linear edge interpolation locates each level crossing.
    Check screening arrays before allocation and triangle bytes before retaining each face.
    The estimate excludes Python object headers, Matplotlib storage, and external model work.
    Resource rejection returns no partial surface and does not reduce grid resolution.
    """
    if scores.ndim != 3 or any(size < 2 for size in scores.shape):
        raise ValueError("scores must be a three-dimensional grid with at least two nodes per axis")
    if any(grid.shape != scores.shape for grid in (first, second, third)):
        raise ValueError("coordinate grids must match scores")
    if (
        isinstance(retained_bytes, bool)
        or not isinstance(retained_bytes, int)
        or retained_bytes < 0
    ):
        raise ValueError("retained_bytes must be a nonnegative integer")
    policy = resource_policy or ResourceBudgetPolicy()
    input_bytes = sum(array.nbytes for array in (first, second, third, scores))
    retained_bytes = max(retained_bytes, input_bytes)
    policy.require_at_most(retained_bytes, "maximum_memory_estimate_bytes", "boundary input arrays")
    if not _crosses_level(scores, level):
        return []
    triangles: list[NDArray[np.float64]] = []
    cells = prod(size - 1 for size in scores.shape)
    # Eight corner-score arrays, two extrema arrays, an active mask, and index-array copies.
    # A small reserve covers per-cell interpolation and polygon-ordering arrays.
    extraction_bytes = retained_bytes + cells * (8 * 8 + 2 * 8 + 1 + 2 * 3 * 8) + 4096
    policy.require_at_most(
        extraction_bytes, "maximum_memory_estimate_bytes", "boundary screening arrays"
    )
    cell_scores = np.stack(
        [
            scores[
                dx : scores.shape[0] - 1 + dx,
                dy : scores.shape[1] - 1 + dy,
                dz : scores.shape[2] - 1 + dz,
            ]
            for dx, dy, dz in _CUBE_VERTICES
        ]
    )
    active = (cell_scores.min(axis=0) <= level) & (cell_scores.max(axis=0) >= level)
    for first_index, second_index, third_index in np.argwhere(active):
        cube_points = np.asarray(
            [
                [
                    first[first_index + dx, second_index + dy, third_index + dz],
                    second[first_index + dx, second_index + dy, third_index + dz],
                    third[first_index + dx, second_index + dy, third_index + dz],
                ]
                for dx, dy, dz in _CUBE_VERTICES
            ],
            dtype=np.float64,
        )
        cube_scores = np.asarray(
            [
                scores[first_index + dx, second_index + dy, third_index + dz]
                for dx, dy, dz in _CUBE_VERTICES
            ],
            dtype=np.float64,
        )
        for tetrahedron in _CUBE_TETRAHEDRA:
            tetrahedron_indices = np.asarray(tetrahedron, dtype=np.int64)
            intersections = _tetrahedron_intersections(
                cube_points[tetrahedron_indices],
                cube_scores[tetrahedron_indices],
                level,
            )
            if len(intersections) >= 3:
                intersections = _order_coplanar_polygon(intersections)
                for index in range(1, len(intersections) - 1):
                    extraction_bytes += 3 * 3 * np.dtype(np.float64).itemsize
                    policy.require_at_most(
                        extraction_bytes,
                        "maximum_memory_estimate_bytes",
                        "boundary triangle storage",
                    )
                    triangles.append(
                        np.vstack(
                            (
                                intersections[0],
                                intersections[index],
                                intersections[index + 1],
                            )
                        )
                    )
    return triangles


def _tetrahedron_intersections(
    points: FloatArray,
    scores: FloatArray,
    level: float,
) -> list[FloatArray]:
    """Interpolate unique isosurface intersections on tetrahedron edges.

    An isosurface contains points with the same score. A tetrahedron is a solid with
    four corners.
    Linear interpolation estimates each crossing between the two endpoint scores.
    """
    intersections: list[FloatArray] = []
    response_scale = max(float(np.max(np.abs(scores))), abs(level)) or 1.0
    relative_scores = scores / response_scale - level / response_scale
    for first_index, second_index in _TETRAHEDRON_EDGES:
        first_score = relative_scores[first_index]
        second_score = relative_scores[second_index]
        if first_score == 0.0 and second_score == 0.0:
            continue
        if (
            first_score != 0.0
            and second_score != 0.0
            and np.signbit(first_score) == np.signbit(second_score)
        ):
            continue
        magnitude = max(abs(first_score), abs(second_score))
        first_scaled, second_scaled = abs(first_score) / magnitude, abs(second_score) / magnitude
        fraction = first_scaled / (first_scaled + second_scaled)
        intersection = (1.0 - fraction) * points[first_index] + fraction * points[second_index]
        tolerance = 64 * np.finfo(float).eps * np.max(np.ptp(points, axis=0))
        if not any(
            np.max(np.abs(intersection - existing)) <= tolerance for existing in intersections
        ):
            intersections.append(np.asarray(intersection, dtype=np.float64))
    return intersections


def _order_coplanar_polygon(points: list[FloatArray]) -> list[FloatArray]:
    """Order coplanar polygon vertices cyclically for a stable rendered face.

    Coplanar means all vertices lie in one plane. Cyclic ordering places successive
    vertices around the polygon boundary.
    """
    if len(points) <= 3:
        return points
    coordinates = np.asarray(points, dtype=np.float64)
    centroid = np.asarray(np.mean(coordinates, axis=0), dtype=np.float64)
    centered = coordinates - centroid
    first_axis = centered[int(np.argmax(np.linalg.norm(centered, axis=1)))]
    first_axis = first_axis / np.linalg.norm(first_axis)
    normal = np.cross(centered[0], centered[1])
    if np.linalg.norm(normal) == 0.0:
        normal = np.cross(centered[0], centered[2])
    normal = normal / np.linalg.norm(normal)
    second_axis = np.cross(normal, first_axis)
    angles = np.arctan2(centered @ second_axis, centered @ first_axis)
    order = np.argsort(angles)
    return [np.asarray(coordinates[index], dtype=np.float64) for index in order]
