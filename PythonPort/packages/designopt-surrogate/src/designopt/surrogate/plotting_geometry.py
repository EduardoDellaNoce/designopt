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

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray


def _crosses_level(scores: FloatArray, level: float) -> bool:
    """Test whether vertex scores intersect a requested isosurface level.

    Parameters
    ----------
    scores : ndarray
        Real grid scores of any shape. A NaN score makes the test false.
    level : float
        Finite level to test.

    Returns
    -------
    bool
        True when ``min(scores) <= level <= max(scores)``.

    Raises
    ------
    ValueError
        If ``level`` is not finite.

    Notes
    -----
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
) -> list[NDArray[np.float64]]:
    """Generate level-set triangles by subdividing grid cubes into tetrahedra.

    Parameters
    ----------
    first, second, third, scores : ndarray of shape (nx, ny, nz)
        Coordinate grids and response values. Each dimension has at least two nodes.
    level : float
        Finite response level to extract.

    Returns
    -------
    list of ndarray of shape (3, 3)
        Triangle vertices, or an empty list when the response range misses the level.

    Raises
    ------
    ValueError
        If the level or the grid shapes are invalid.

    Notes
    -----
    A level set contains points with the same score. Each cube splits into six four-corner
    solids, called tetrahedra. Linear edge interpolation locates each level crossing.
    Screening stores eight corner-score arrays with one entry per grid cell, about
    ``64 * (nx - 1) * (ny - 1) * (nz - 1)`` bytes. Each retained triangle stores 72 bytes.
    """
    if scores.ndim != 3 or any(size < 2 for size in scores.shape):
        raise ValueError("scores must be a three-dimensional grid with at least two nodes per axis")
    if any(grid.shape != scores.shape for grid in (first, second, third)):
        raise ValueError("coordinate grids must match scores")
    if not _crosses_level(scores, level):
        return []
    triangles: list[NDArray[np.float64]] = []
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

    Parameters
    ----------
    points : ndarray of shape (4, 3)
        Corner coordinates of one tetrahedron.
    scores : ndarray of shape (4,)
        Finite corner scores.
    level : float
        Finite level to extract.

    Returns
    -------
    list of ndarray of shape (3,)
        Distinct crossing points, usually three or four. An edge whose two corners
        both lie exactly on the level adds no point; a single corner on the level adds
        that corner.

    Notes
    -----
    An isosurface contains points with the same score. A tetrahedron is a solid with
    four corners. Linear interpolation estimates each crossing between the two endpoint
    scores.

    Divide the scores and the level by their largest magnitude before subtracting. This
    keeps very large or very small scores from overflowing or underflowing in the
    difference. Two crossings closer than ``64 * eps`` times the tetrahedron extent
    count as one point, where ``eps`` is the float64 machine epsilon.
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

    Parameters
    ----------
    points : list of ndarray of shape (3,)
        Three or more distinct coplanar points.

    Returns
    -------
    list of ndarray of shape (3,)
        The same points, ordered by angle around their centroid. A list of three or
        fewer points is returned unchanged.

    Notes
    -----
    Coplanar means all vertices lie in one plane. Cyclic ordering places successive
    vertices around the polygon boundary. The method builds two in-plane axes from
    the centroid offsets and the plane normal, then sorts the vertices by
    ``arctan2`` angle.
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
