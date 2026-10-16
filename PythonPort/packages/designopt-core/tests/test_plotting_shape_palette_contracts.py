"""Check plotted ellipse vertices, resampled palette channels, and hull index validation.

A unit circle and the unit RGB interval supply independent expected values.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.typing import NDArray

from designopt.core.plotting import (
    colormap_cmocean,
    colormap_viridis,
    plot_convex_hull_2d,
    plot_ellipse_2d,
)


def test_unit_radius_ellipse_vertices_lie_on_unit_circle() -> None:
    """Place every generated vertex of a unit-radius ellipse on the unit circle."""
    figure, axes = plt.subplots()
    try:
        patch = plot_ellipse_2d(axes, [0.0, 0.0], 1.0, number_points=9)
        vertices = patch.get_xy()
        np.testing.assert_allclose(np.sum(vertices**2, axis=1), 1.0, atol=1e-12)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("palette", [colormap_viridis, colormap_cmocean])
def test_palette_resampling_returns_finite_unit_interval_channels(
    palette: Callable[..., NDArray[np.float64]],
) -> None:
    """Return finite red, green, and blue (RGB) channels inside [0, 1] after resampling."""
    colors = palette(number_levels=10)
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_hull_indices_reject_complex_object_values() -> None:
    """Reject complex object indices with the shared argument-validation diagnostic."""
    figure, axes = plt.subplots()
    try:
        with pytest.raises(ValueError, match="hull_indices"):
            plot_convex_hull_2d(
                axes, [[0.0, 0.0], [1.0, 1.0]], np.asarray([[0, 1 + 0j]], dtype=object)
            )
    finally:
        plt.close(figure)
