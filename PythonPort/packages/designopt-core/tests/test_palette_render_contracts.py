"""Check palette endpoints, authored intermediate colors, and interpolated channels.

Independent red, green, and blue (RGB) anchors and channel bounds verify palette order and valid
interpolation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np

from designopt.core.plotting.colors import color_palette_tol, colormap_cmocean, colormap_viridis


def test_single_color_selects_first_authored_palette_endpoint() -> None:
    """One requested color retains palette order rather than selecting its end."""
    np.testing.assert_allclose(
        colormap_viridis("viridis", 1), [[0.26700401, 0.00487433, 0.32941519]], atol=1e-8
    )


def test_spline_channels_are_finite_and_valid_rgb() -> None:
    """Overshooting spline interpolation is bounded while endpoints survive.

    Setting interpolated channels below zero to zero and above one to one is clipping. It
    corrects spline overshoot while preserving colors at the authored endpoints.
    """
    colors = colormap_viridis("cividis", 1001, interpolation_options="spline")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))
    base = colormap_viridis("cividis")
    np.testing.assert_allclose(colors[[0, -1]], base[[0, -1]], atol=1e-12)
    colors = colormap_cmocean("topo", 1001, interpolation_options="spline")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_nightfall_and_iridescent_match_authored_intermediate_colors() -> None:
    """Four red, green, and blue (RGB) rows follow Tol's independent Figure 14 and Figure 20
    definitions.
    """
    np.testing.assert_allclose(
        color_palette_tol([9, 12], "nightfall"),
        np.asarray([[240, 230, 178], [253, 154, 68]]) / 255.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        color_palette_tol([9, 14], "iridescent"),
        np.asarray([[155, 210, 225], [136, 165, 221]]) / 255.0,
        atol=1e-12,
    )
