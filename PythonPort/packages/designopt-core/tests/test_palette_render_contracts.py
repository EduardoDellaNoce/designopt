"""Authored singleton endpoints and finite interpolated RGB channels.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np

from designopt.core.plotting.colors import colormap_cmocean, colormap_viridis


def test_single_color_selects_first_authored_palette_endpoint() -> None:
    """One requested color retains palette order rather than selecting its end."""
    np.testing.assert_allclose(
        colormap_viridis("viridis", 1), [[0.26700401, 0.00487433, 0.32941519]], atol=1e-8
    )


def test_spline_channels_are_finite_and_valid_rgb() -> None:
    """Overshooting spline interpolation is bounded while endpoints survive."""
    colors = colormap_viridis("cividis", 1001, interpolation_options="spline")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))
    base = colormap_viridis("cividis")
    np.testing.assert_allclose(colors[[0, -1]], base[[0, -1]], atol=1e-12)
    colors = colormap_cmocean("topo", 1001, interpolation_options="spline")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))
