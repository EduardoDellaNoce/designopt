"""Check surrogate plot geometry through public Matplotlib objects.

Compare projected surfaces with independently defined formula-based polygons.
These expected polygons come from known plane equations, giving analytic references.
Two camera views distinguish spatial coordinates without depending on private storage or triangle
ordering.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.testing import assert_allclose
from scipy.spatial import ConvexHull


def assert_surface_projects_to_polygon(
    surface: Poly3DCollection | Sequence[Poly3DCollection], corners: np.ndarray
) -> None:
    """Check a formula-based planar polygon from two public camera projections.

    The rendered triangle paths must stay inside the expected polygon and
    reach every corner. Two views distinguish spatial coordinates without
    depending on Matplotlib's private storage or triangulation order.
    """
    surfaces = [surface] if isinstance(surface, Poly3DCollection) else list(surface)
    assert surfaces, "the requested boundary has no surface artists"
    axes = surfaces[0].axes
    for elevation, azimuth in ((20.0, 15.0), (40.0, 110.0)):
        axes.view_init(elev=elevation, azim=azimuth)
        axes.figure.canvas.draw()
        paths = [path for item in surfaces for path in item.get_paths()]
        assert paths, "the requested boundary has no rendered geometry"
        actual = np.concatenate([path.vertices for path in paths])
        projected = np.column_stack(proj3d.proj_transform(*corners.T, axes.get_proj())[:2])
        assert np.isfinite(actual).all()
        hull = ConvexHull(projected)
        # Linear level interpolation and projection introduce floating-point roundoff.
        # A projected-coordinate tolerance of 1e-8 is smaller than one displayed pixel.
        assert np.all(actual @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-8)
        for corner in projected:
            assert np.min(np.linalg.norm(actual - corner, axis=1)) < 1e-8
        assert_allclose(actual.min(axis=0), projected.min(axis=0), atol=1e-8, rtol=0.0)
        assert_allclose(actual.max(axis=0), projected.max(axis=0), atol=1e-8, rtol=0.0)
