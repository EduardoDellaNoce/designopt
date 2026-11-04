# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the level-set triangles of marching tetrahedra against an analytic plane.

An affine score has a plane as its level set, and linear edge interpolation is exact for it.
The extracted triangles must therefore lie on the plane and tile its cut through the cube.
"""

from __future__ import annotations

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
