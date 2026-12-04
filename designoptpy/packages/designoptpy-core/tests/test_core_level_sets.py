# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the level-set triangles of marching tetrahedra against analytic planes.

Linear edge interpolation is exact for an affine score, so the triangles must tile the plane cut.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.core.plotting import marching_tetrahedra


def test_marching_tetrahedra_preserves_analytic_plane_position_and_area() -> None:
    """Marching tetrahedra neither shifts a plane nor omits or duplicates its area."""
    grids = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij")
    # The plane x = 0.25 cuts the unit cube in a square of unit area.
    faces = marching_tetrahedra(*grids, grids[0], 0.25)
    assert faces
    vertices = np.asarray(faces)
    assert_allclose(vertices[..., 0], 0.25, atol=1e-12)
    assert np.all(vertices >= -1e-12) and np.all(vertices <= 1 + 1e-12)
    edges = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    assert_allclose(np.sum(np.linalg.norm(edges, axis=1) / 2), 1, atol=1e-12)


def test_marching_tetrahedra_tiles_a_plane_through_grid_nodes_once() -> None:
    """A level through grid nodes neither duplicates nor drops level-set triangles."""
    grids = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.3, 0.5, 1.0], [0.0, 1.0], indexing="ij")
    # The level 0.5 holds at the nodes (0.5, 0, z) and (0, 0.5, z), so corner and interior
    # cuts both occur. The cut of the plane x + y = 0.5 has the area 0.5 * sqrt(2).
    faces = marching_tetrahedra(*grids, grids[0] + grids[1], 0.5)
    vertices = np.asarray(faces)
    assert_allclose(vertices[..., 0] + vertices[..., 1], 0.5, atol=1e-12)
    areas = (
        np.linalg.norm(
            np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=1
        )
        / 2
    )
    # A triangle with a repeated vertex would have zero area.
    assert np.all(areas > 1e-3)
    assert_allclose(np.sum(areas), 0.5 * np.sqrt(2.0), atol=1e-12)


def test_constant_score_on_a_wide_grid_returns_no_triangles_without_warnings() -> None:
    """A constant score on the level gives no triangles and no overflow warning."""
    # The x extent overflows float64. No edge crosses the level, so the call must not form it.
    grids = np.meshgrid([-1e308, 1e308], [0.0, 1.0], [0.0, 1.0], indexing="ij")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert marching_tetrahedra(*grids, np.zeros((2, 2, 2)), 0.0) == []
