# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the level-set triangles of marching tetrahedra against an analytic plane.

An affine score has a plane as its level set, and linear edge interpolation is exact for it.
The extracted triangles must therefore lie on the plane and tile its cut through the cube.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.core.plotting import marching_tetrahedra


def test_marching_tetrahedra_preserves_analytic_plane_position_and_area() -> None:
    """Check marching tetrahedra preserves analytic plane position and area.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A complete extracted plane has unit area and x = 0.25 for every vertex.

    The level-set extraction has its own geometric contract: its triangles tile the cut of the cube.
    The public plots expose only projected paths, so this direct test checks the tiling through its
    exact area.

    Regression: Marching tetrahedra must neither shift the plane nor omit or duplicate its area.
    """
    grids = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij")
    faces = marching_tetrahedra(*grids, grids[0], 0.25)
    assert faces
    vertices = np.asarray(faces)
    assert_allclose(vertices[..., 0], 0.25, atol=1e-12)
    assert np.all(vertices >= -1e-12) and np.all(vertices <= 1 + 1e-12)
    edges = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    assert_allclose(np.sum(np.linalg.norm(edges, axis=1) / 2), 1, atol=1e-12)


def test_marching_tetrahedra_tiles_a_plane_through_grid_nodes_once() -> None:
    """Check that a level through grid nodes gives a plane cut without duplicate vertices.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The score ``x + y`` has the level 0.5 exactly at the nodes ``(0.5, 0, z)`` and
    ``(0, 0.5, z)``. Tetrahedra that hold such a node have a corner on the level, and the
    other tetrahedra of the same cells are cut in their interior, so one call uses both
    extraction paths. The cut of the plane ``x + y = 0.5`` through the grid box has the
    area ``0.5 * sqrt(2)``. A triangle with a repeated vertex would have zero area.

    Regression: A corner on the level must neither duplicate nor drop level-set triangles.
    """
    grids = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.3, 0.5, 1.0], [0.0, 1.0], indexing="ij")
    faces = marching_tetrahedra(*grids, grids[0] + grids[1], 0.5)
    vertices = np.asarray(faces)
    assert_allclose(vertices[..., 0] + vertices[..., 1], 0.5, atol=1e-12)
    areas = (
        np.linalg.norm(
            np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=1
        )
        / 2
    )
    assert np.all(areas > 1e-3)
    assert_allclose(np.sum(areas), 0.5 * np.sqrt(2.0), atol=1e-12)


def test_constant_score_on_a_wide_grid_returns_no_triangles_without_warnings() -> None:
    """Check that a constant score on the level gives no triangles and no warning.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Every corner score equals the level, so no tetrahedron edge has a crossing. The first
    axis spans ``-1e308`` to ``1e308``. Both bounds are finite, but their difference leaves
    the float64 range. The tetrahedron extent is needed only for a crossing, so the call
    must not form it, and RuntimeWarning is an error here.

    Regression: Before, the duplicate tolerance was computed before any crossing, and each
    tetrahedron raised "overflow encountered in subtract" although no triangle exists.
    """
    grids = np.meshgrid([-1e308, 1e308], [0.0, 1.0], [0.0, 1.0], indexing="ij")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert marching_tetrahedra(*grids, np.zeros((2, 2, 2)), 0.0) == []
