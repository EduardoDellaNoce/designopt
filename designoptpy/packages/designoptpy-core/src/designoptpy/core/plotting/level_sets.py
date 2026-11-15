# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Extract level-set triangles of a gridded score with marching tetrahedra.

Subdivide each grid cube, interpolate crossed edges, and order the resulting planar polygons.
The surrogate boundary plots and the solution space candidate-region plots share these steps.

A level set contains the points where a score equals one value. In three dimensions, this
set is a surface, called an isosurface. Marching tetrahedra splits each grid cube into
four-corner solids and interpolates the edges that cross the level.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray


def crosses_level(scores: FloatArray, level: float) -> bool:
    """Test whether grid scores reach a requested level.

    Parameters
    ----------
    scores : ndarray
        Real grid scores of any nonempty shape. A NaN score makes the test false.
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
    A continuous score that interpolates the grid values takes every value between its
    minimum and maximum (intermediate value theorem). The level set is therefore nonempty
    exactly when the grid range reaches the level.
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
# Array forms of the tables above, for the batch extraction of many cells at once.
_CUBE_VERTEX_OFFSETS: NDArray[np.int64] = np.asarray(_CUBE_VERTICES, dtype=np.int64)
_TETRAHEDRON_CORNERS: NDArray[np.int64] = np.asarray(_CUBE_TETRAHEDRA, dtype=np.int64)
_EDGE_STARTS: NDArray[np.int64] = np.asarray(
    [edge[0] for edge in _TETRAHEDRON_EDGES], dtype=np.int64
)
_EDGE_ENDS: NDArray[np.int64] = np.asarray([edge[1] for edge in _TETRAHEDRON_EDGES], dtype=np.int64)
_EDGE_PAIRS: tuple[tuple[int, int], ...] = tuple(
    itertools.combinations(range(len(_TETRAHEDRON_EDGES)), 2)
)
# Active cells per extraction block. A block of 4096 cells holds 24576 tetrahedra, and its
# largest temporary arrays stay near 4 MB each.
_CELL_BLOCK = 4096


def marching_tetrahedra(
    first: FloatArray,
    second: FloatArray,
    third: FloatArray,
    scores: FloatArray,
    level: float,
) -> list[NDArray[np.float64]]:
    """Return the triangles of a level set of a three-dimensional grid score.

    Parameters
    ----------
    first, second, third : ndarray of shape (nx, ny, nz)
        Finite coordinate grids, as ``numpy.meshgrid(..., indexing="ij")`` returns them.
        Each dimension has at least two nodes with distinct coordinates. A caller with a
        zero-width axis extracts the surface on a unit fraction grid and then maps the
        vertices to physical coordinates. A collapsed quadrilateral has no plane normal for
        its vertex ordering.
    scores : ndarray of shape (nx, ny, nz)
        Finite score at each grid node.
    level : float
        Finite score level to extract.

    Returns
    -------
    list of ndarray of shape (3, 3)
        Triangle vertices, one row per vertex, in grid coordinates. The triangles follow
        the cells in C order and the six tetrahedra of each cell in table order. The list
        is empty when the score range misses the level.

    Raises
    ------
    ValueError
        If the level is not finite or the grid shapes are invalid.

    Notes
    -----
    Each grid cube splits into six tetrahedra, solids with four corners, that share the
    cube diagonal from corner ``(0, 0, 0)`` to corner ``(1, 1, 1)``. On each tetrahedron
    edge whose end scores lie on opposite sides of the level, linear interpolation of the
    two end scores locates the crossing. The crossings of one tetrahedron form a triangle
    or a planar quadrilateral, which is split into triangles.

    The result is exact for an affine score, a weighted sum of the coordinates plus a
    constant: the interpolated crossings then lie on the true plane. For other scores, the
    triangles approximate the surface, and the error falls with the grid spacing.

    Screening keeps a running minimum and maximum of the eight corner scores of every grid
    cell, two arrays with one entry per cell (about ``16 * (nx - 1) * (ny - 1) * (nz - 1)``
    bytes for float64 scores). Only the active cells, whose corner scores reach the level,
    go to extraction. Extraction processes the active cells in blocks of 4096 cells, as
    arrays. The batch steps are the steps of :func:`_tetrahedron_intersections` for all
    tetrahedra of a block at once, and they give the same triangles. Each retained
    triangle stores 72 bytes.
    """
    if scores.ndim != 3 or any(size < 2 for size in scores.shape):
        raise ValueError("scores must be a three-dimensional grid with at least two nodes per axis")
    if any(grid.shape != scores.shape for grid in (first, second, third)):
        raise ValueError("coordinate grids must match scores")
    if not crosses_level(scores, level):
        return []
    corner_views = [
        scores[
            dx : scores.shape[0] - 1 + dx,
            dy : scores.shape[1] - 1 + dy,
            dz : scores.shape[2] - 1 + dz,
        ]
        for dx, dy, dz in _CUBE_VERTICES
    ]
    lowest = np.array(corner_views[0])
    highest = np.array(corner_views[0])
    for view in corner_views[1:]:
        np.minimum(lowest, view, out=lowest)
        np.maximum(highest, view, out=highest)
    active_cells = np.argwhere((lowest <= level) & (highest >= level))
    triangles: list[NDArray[np.float64]] = []
    for start in range(0, active_cells.shape[0], _CELL_BLOCK):
        cells = active_cells[start : start + _CELL_BLOCK]
        # Grid indices of the eight cube corners of each cell, shape (cells, 8, 3).
        nodes = cells[:, np.newaxis, :] + _CUBE_VERTEX_OFFSETS
        node_index = (nodes[..., 0], nodes[..., 1], nodes[..., 2])
        cube_points = np.stack(
            [np.asarray(grid[node_index], dtype=np.float64) for grid in (first, second, third)],
            axis=-1,
        )
        cube_scores = np.asarray(scores[node_index], dtype=np.float64)
        # Corners of the six tetrahedra of each cell, in (cell, tetrahedron) order.
        points = cube_points[:, _TETRAHEDRON_CORNERS].reshape(-1, 4, 3)
        corner_scores = cube_scores[:, _TETRAHEDRON_CORNERS].reshape(-1, 4)
        triangles.extend(_tetrahedra_triangles(points, corner_scores, level))
    return triangles


def _tetrahedra_triangles(
    points: FloatArray,
    scores: FloatArray,
    level: float,
) -> FloatArray:
    """Triangulate the level set inside each tetrahedron of a stack.

    Parameters
    ----------
    points : ndarray of shape (n_tetrahedra, 4, 3)
        Corner coordinates of each tetrahedron.
    scores : ndarray of shape (n_tetrahedra, 4)
        Corner scores of each tetrahedron.
    level : float
        Finite level to extract.

    Returns
    -------
    ndarray of shape (n_triangles, 3, 3)
        Triangle vertices in tetrahedron order. The triangles of one tetrahedron form a fan
        around the first vertex of its ordered polygon.

    Notes
    -----
    The function applies the steps of :func:`_tetrahedron_intersections` to all tetrahedra
    at once. A tetrahedron is regular when its corner data are finite, no corner score
    equals the level, and every two crossings lie farther apart than the duplicate
    tolerance. Its crossings are then the crossed edges in edge order, and each crossing
    is distinct, so the batch arithmetic needs no duplicate test. A regular tetrahedron
    without a crossing adds nothing, and the batch steps skip it before any interpolation
    or extent, as the reference does. Every other tetrahedron goes through
    :func:`_tetrahedron_intersections`, the reference for one tetrahedron.
    The batch path uses the same elementwise floating-point operations as the reference,
    so both paths give the same crossing coordinates.

    A tetrahedron with three crossings gives one triangle. A tetrahedron with four
    crossings gives a quadrilateral, which :func:`_order_coplanar_polygons` orders before
    the fan split into two triangles.
    """
    n_tetrahedra = scores.shape[0]
    response_scale = np.maximum(np.max(np.abs(scores), axis=1), abs(level))
    response_scale[response_scale == 0.0] = 1.0
    relative_scores = scores / response_scale[:, np.newaxis] - level / response_scale[:, np.newaxis]
    regular = np.all(np.isfinite(relative_scores) & (relative_scores != 0.0), axis=1)
    regular &= np.all(np.isfinite(points), axis=(1, 2))
    candidates = np.flatnonzero(regular)
    start_scores = relative_scores[candidates][:, _EDGE_STARTS]
    end_scores = relative_scores[candidates][:, _EDGE_ENDS]
    # No end score is zero here, so an edge crosses exactly when its end signs differ.
    crossed = np.signbit(start_scores) != np.signbit(end_scores)
    # A regular tetrahedron without a crossing adds no polygon, and its vertex count stays
    # zero. As in the reference, no crossing and no extent of it is computed.
    with_crossing = np.any(crossed, axis=1)
    candidates = candidates[with_crossing]
    start_scores = start_scores[with_crossing]
    end_scores = end_scores[with_crossing]
    crossed = crossed[with_crossing]
    candidate_points = points[candidates]
    magnitude = np.maximum(np.abs(start_scores), np.abs(end_scores))
    start_scaled = np.abs(start_scores) / magnitude
    end_scaled = np.abs(end_scores) / magnitude
    fraction = (start_scaled / (start_scaled + end_scaled))[:, :, np.newaxis]
    crossings = (1.0 - fraction) * candidate_points[:, _EDGE_STARTS] + fraction * (
        candidate_points[:, _EDGE_ENDS]
    )
    tolerance = 64 * np.finfo(float).eps * np.max(np.ptp(candidate_points, axis=1), axis=1)
    separated = np.ones(candidates.size, dtype=bool)
    for first_edge, second_edge in _EDGE_PAIRS:
        both_crossed = crossed[:, first_edge] & crossed[:, second_edge]
        distance = np.max(np.abs(crossings[:, first_edge] - crossings[:, second_edge]), axis=1)
        separated &= ~both_crossed | (distance > tolerance)
    regular[candidates[~separated]] = False

    # Polygon vertices of each tetrahedron, padded to the six edges, and their count.
    polygons = np.zeros((n_tetrahedra, len(_TETRAHEDRON_EDGES), 3), dtype=np.float64)
    vertex_counts = np.zeros(n_tetrahedra, dtype=np.int64)
    # Move the crossed edges to the front and keep their edge order, as the reference
    # loop appends them.
    front = np.argsort(~crossed[separated], axis=1, kind="stable")
    polygons[candidates[separated]] = np.take_along_axis(
        crossings[separated], front[:, :, np.newaxis], axis=1
    )
    vertex_counts[candidates[separated]] = np.count_nonzero(crossed[separated], axis=1)
    for index in np.flatnonzero(~regular):
        intersections = _tetrahedron_intersections(points[index], scores[index], level)
        vertex_counts[index] = len(intersections)
        if intersections:
            polygons[index, : len(intersections)] = intersections

    largest = int(np.max(vertex_counts, initial=0))
    if largest < 3:
        return np.empty((0, 3, 3), dtype=np.float64)
    for count in range(4, largest + 1):
        rows = np.flatnonzero(vertex_counts == count)
        if rows.size:
            polygons[rows, :count] = _order_coplanar_polygons(polygons[rows, :count])
    fans = np.stack(
        [
            np.stack((polygons[:, 0], polygons[:, index], polygons[:, index + 1]), axis=1)
            for index in range(1, largest - 1)
        ],
        axis=1,
    )
    present = vertex_counts[:, np.newaxis] >= np.arange(3, largest + 1)
    return np.asarray(fans[present], dtype=np.float64)


def _tetrahedron_intersections(
    points: FloatArray,
    scores: FloatArray,
    level: float,
) -> list[FloatArray]:
    """Interpolate unique level crossings on the edges of one tetrahedron.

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
    Linear interpolation between the two end scores of an edge estimates its crossing.

    Divide the scores and the level by their largest magnitude before subtracting. This
    keeps very large or very small scores from overflowing or underflowing in the
    difference. Two crossings closer than ``64 * eps`` times the tetrahedron extent
    count as one point, where ``eps`` is the float64 machine epsilon.

    This function is the reference for one tetrahedron. :func:`_tetrahedra_triangles`
    applies the same steps to many tetrahedra at once and calls this function for the
    tetrahedra with a corner on the level or with nearly coincident crossings.
    """
    intersections: list[FloatArray] = []
    response_scale = max(float(np.max(np.abs(scores))), abs(level)) or 1.0
    relative_scores = scores / response_scale - level / response_scale
    # The extent is computed at the first crossing. A tetrahedron without a crossing then
    # never forms it, so its coordinate range cannot overflow there.
    tolerance: float | None = None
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
        if tolerance is None:
            tolerance = float(64 * np.finfo(float).eps * np.max(np.ptp(points, axis=0)))
        if not any(
            np.max(np.abs(intersection - existing)) <= tolerance for existing in intersections
        ):
            intersections.append(np.asarray(intersection, dtype=np.float64))
    return intersections


def _order_coplanar_polygons(polygons: FloatArray) -> FloatArray:
    """Order the vertices of coplanar polygons cyclically for stable rendered faces.

    Parameters
    ----------
    polygons : ndarray of shape (n_polygons, n_vertices, 3)
        Polygons with the same vertex count, four or more distinct coplanar vertices each.

    Returns
    -------
    ndarray of shape (n_polygons, n_vertices, 3)
        The same vertices of each polygon, ordered by angle around their centroid.

    Notes
    -----
    Coplanar means all vertices lie in one plane. Cyclic ordering places successive
    vertices around the polygon boundary. For each polygon, the method takes the offset of
    the vertex farthest from the centroid as the first in-plane axis. The cross product of
    the first two vertex offsets gives the plane normal; the third offset replaces the
    second when that product is zero. The cross product of the normal and the first axis
    gives the second in-plane axis. The vertices are then sorted by ``arctan2`` angle.

    A vertex of a symmetric polygon, such as a parallelogram, lies near the angle ``pi``,
    so the last bit of its angle can decide the order. Each axis length and projection
    therefore comes from a stacked matrix product, which evaluates every polygon with the
    same dot-product routines as ``numpy.linalg.norm`` and ``@`` evaluate one vector.
    ``numpy.linalg.norm(..., axis=1)`` sums the squares in another order instead.
    """
    rows = np.arange(polygons.shape[0])
    centroid = np.mean(polygons, axis=1, keepdims=True)
    centered = polygons - centroid
    farthest = np.argmax(np.linalg.norm(centered, axis=2), axis=1)
    first_axis = centered[rows, farthest]
    first_axis = first_axis / _vector_lengths(first_axis)[:, np.newaxis]
    normal = np.cross(centered[:, 0], centered[:, 1])
    collapsed = _vector_lengths(normal) == 0.0
    normal[collapsed] = np.cross(centered[collapsed, 0], centered[collapsed, 2])
    normal = normal / _vector_lengths(normal)[:, np.newaxis]
    second_axis = np.cross(normal, first_axis)
    angles = np.arctan2(
        np.matmul(centered, second_axis[:, :, np.newaxis])[:, :, 0],
        np.matmul(centered, first_axis[:, :, np.newaxis])[:, :, 0],
    )
    order = np.argsort(angles, axis=1)
    ordered = np.take_along_axis(polygons, order[:, :, np.newaxis], axis=1)
    return np.asarray(ordered, dtype=np.float64)


def _vector_lengths(vectors: FloatArray) -> FloatArray:
    """Return the Euclidean length of each row of a stack of vectors.

    Parameters
    ----------
    vectors : ndarray of shape (n_vectors, n_coordinates)
        Real vectors, one per row.

    Returns
    -------
    ndarray of shape (n_vectors,)
        Square root of the dot product of each row with itself. Each value has the same
        bits as ``numpy.linalg.norm`` of that row alone.
    """
    return np.asarray(
        np.sqrt(np.matmul(vectors[:, np.newaxis, :], vectors[:, :, np.newaxis])[:, 0, 0]),
        dtype=np.float64,
    )
