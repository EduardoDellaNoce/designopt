"""Check color conversion, authored palettes, and colormap resampling.

Colors are rows of red, green, and blue (RGB) channels in [0, 1]. Authored eight-bit anchor
values divided by 255 give the expected channels. Resampled colormaps must keep finite channels
in [0, 1] and their endpoints.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from designopt.core.plotting import (
    color_palette_ibm,
    color_palette_okabe_ito,
    color_palette_tol,
    color_palette_tum_lpl,
    colormap_cmocean,
    colormap_viridis,
    convert_base10hexcode_to_rgb,
    convert_color_name_or_hexcode_to_rgb,
    convert_hexcode_to_rgb,
    is_hex_color,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # The toolbox palette defines these colors independently of Cascading Style Sheets (CSS).
        ("green", (0.0, 1.0, 0.0)),
        ("brown", (0.6, 0.4, 0.2)),
        ("salmon", (1.0, 0.55, 0.41)),
        ("red", (1.0, 0.0, 0.0)),
        ("orange", (1.0, 0.65, 0.0)),
        ("indigo", (0.29, 0.0, 0.51)),
        ("lime", (0.0, 1.0, 0.0)),
    ],
)
def test_named_colors_resolve_to_the_public_palette(
    name: str, expected: tuple[float, float, float]
) -> None:
    assert_allclose(convert_color_name_or_hexcode_to_rgb(name), np.asarray([expected]))


def test_named_colors_are_case_insensitive() -> None:
    assert_allclose(
        convert_color_name_or_hexcode_to_rgb("GREEN"), convert_color_name_or_hexcode_to_rgb("green")
    )


def test_unmapped_name_falls_back_to_matplotlib() -> None:
    """The Matplotlib color table defines chartreuse as the RGB bytes (127, 255, 0)."""
    result = convert_color_name_or_hexcode_to_rgb("chartreuse")
    assert_allclose(result, np.asarray([[0.498039, 1.0, 0.0]]), atol=1e-5)


def test_hexcode_resolves_directly() -> None:
    assert_allclose(convert_color_name_or_hexcode_to_rgb("00FF00"), np.asarray([[0.0, 1.0, 0.0]]))


def test_sequence_of_names_and_hex_returns_one_rgb_row_per_color() -> None:
    result = convert_color_name_or_hexcode_to_rgb(["green", "brown", "0000FF"])
    assert_allclose(result, np.asarray([[0.0, 1.0, 0.0], [0.6, 0.4, 0.2], [0.0, 0.0, 1.0]]))


def test_hex_color_predicate_accepts_complete_rgb_triplets() -> None:
    assert is_hex_color("#FF8000")
    assert not is_hex_color("#FFFF")


def test_hex_converter_normalizes_each_eight_bit_channel() -> None:
    """Hexadecimal FF, 80, and 00 represent the channels 255, 128, and zero."""
    assert_allclose(convert_hexcode_to_rgb("#FF8000"), [[1, 128 / 255, 0]])


def test_packed_colors_preserve_channel_order_and_support_wide_channels() -> None:
    """The least significant channel is red. A width of 16 digits gives 16**16 - 1 levels."""
    assert_allclose(
        convert_base10hexcode_to_rgb([[0x0000FF, 0x00FF00, 0xFF0000]]),
        [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
        atol=1e-12,
    )
    for width, expected in ((16, 255 / 18446744073709551615), (17, 255 / 295147905179352825855)):
        assert_allclose(
            convert_base10hexcode_to_rgb(255, width), [expected, 0, 0], rtol=1e-12, atol=1e-30
        )
    assert_allclose(convert_base10hexcode_to_rgb(2**63 - 1, 16), [0.5, 0, 0], atol=1e-12)


@pytest.mark.parametrize(
    ("width", "error"),
    [
        (True, TypeError),
        (np.bool_(False), TypeError),
        (1.5, TypeError),
        ("2", TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_packed_colors_reject_nonpositive_or_noninteger_widths(
    width: object, error: type[Exception]
) -> None:
    """A width of the wrong type raises TypeError; an integer below one raises ValueError."""
    with pytest.raises(error, match="number_digits"):
        convert_base10hexcode_to_rgb(255, width)  # type: ignore[arg-type]


def test_packed_color_channel_scale_beyond_float64_range_raises_value_error() -> None:
    """The scale 16**256 = 2**1024 exceeds the float64 maximum of about 2**1024 - 2**971."""
    with pytest.raises(ValueError, match="number_digits"):
        convert_base10hexcode_to_rgb(255, 256)


@pytest.mark.parametrize("value", [-1, 1.5, True, 2**63, 1 + 1j])
def test_packed_colors_keep_raw_value_validation(value: object) -> None:
    with pytest.raises(ValueError, match="packed colors"):
        convert_base10hexcode_to_rgb(value, 16)


@pytest.mark.parametrize(
    ("palette", "name", "eight_bit"),
    [
        (color_palette_ibm, "blue", [100, 143, 255]),
        (color_palette_okabe_ito, "orange", [230, 159, 0]),
        (color_palette_tum_lpl, "TUM-blue", [0, 101, 189]),
    ],
    ids=["ibm", "okabe-ito", "tum-lpl"],
)
def test_named_palette_colors_have_their_authored_channels(
    palette: Callable[[str], NDArray[np.float64]], name: str, eight_bit: list[int]
) -> None:
    assert_allclose(palette(name), np.array([eight_bit]) / 255)


def test_tol_palette_preserves_named_anchors_and_cyclic_indices() -> None:
    """The sunset index 12 wraps to the first anchor, the same as index 0."""
    assert_allclose(
        color_palette_tol(["blue", "red"]), np.array([[68, 119, 170], [238, 102, 119]]) / 255
    )
    assert_allclose(
        color_palette_tol([0, 12], "sunset"), np.array([[54, 75, 154], [54, 75, 154]]) / 255
    )


def test_nightfall_and_iridescent_match_authored_intermediate_colors() -> None:
    """The rows follow Tol's Figure 14 and Figure 20 definitions."""
    assert_allclose(
        color_palette_tol([9, 12], "nightfall"),
        np.asarray([[240, 230, 178], [253, 154, 68]]) / 255.0,
        atol=1e-12,
    )
    assert_allclose(
        color_palette_tol([9, 14], "iridescent"),
        np.asarray([[155, 210, 225], [136, 165, 221]]) / 255.0,
        atol=1e-12,
    )


def test_tol_smooth_rainbow_contains_finite_unit_rgb_channels() -> None:
    rainbow = color_palette_tol(palette_type="smooth-rainbow")
    assert rainbow.shape[1] == 3
    assert np.all(np.isfinite(rainbow))
    assert np.all((rainbow >= 0.0) & (rainbow <= 1.0))


@pytest.mark.parametrize(("name", "levels"), [(None, 5), ("rocket", 7), ("mako", 9)])
def test_colormap_loading_honors_the_requested_resolution(name: str | None, levels: int) -> None:
    colors = (
        colormap_viridis(number_levels=levels) if name is None else colormap_viridis(name, levels)
    )
    assert colors.shape == (levels, 3)


def test_single_color_selects_first_authored_palette_endpoint() -> None:
    """One requested color keeps palette order and selects the first authored viridis color."""
    assert_allclose(
        colormap_viridis("viridis", 1), [[0.26700401, 0.00487433, 0.32941519]], atol=1e-8
    )


@pytest.mark.parametrize("palette", [colormap_viridis, colormap_cmocean])
def test_palette_resampling_returns_finite_unit_interval_channels(
    palette: Callable[..., NDArray[np.float64]],
) -> None:
    colors = palette(number_levels=10)
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_cubic_channels_are_finite_and_valid_rgb() -> None:
    """Clipping corrects cubic overshoot and keeps the authored endpoint colors."""
    colors = colormap_viridis("cividis", 1001, interpolation_options="cubic")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))
    base = colormap_viridis("cividis")
    assert_allclose(colors[[0, -1]], base[[0, -1]], atol=1e-12)
    colors = colormap_cmocean("topo", 1001, interpolation_options="cubic")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_colormap_interpolation_preserves_endpoints_and_normalized_channels() -> None:
    for name in ("rocket", "mako"):
        native = colormap_viridis(name)
        sampled = colormap_viridis(name, 17)
        assert sampled.shape == (17, 3)
        assert np.all(np.isfinite(sampled))
        assert np.all((sampled >= 0.0) & (sampled <= 1.0))
        assert_allclose(sampled[[0, -1]], native[[0, -1]], atol=1e-12)
        # Both sequential maps progress from dark to light.
        assert np.mean(sampled[0]) < np.mean(sampled[-1])
    base = colormap_viridis("viridis")
    nearest = colormap_viridis("viridis", 4, interpolation_options=("nearest",))
    # Four equally spaced samples select the endpoints and the one-third positions.
    indices = np.rint(np.linspace(0, len(base) - 1, 4)).astype(int)
    assert_allclose(nearest, base[indices], atol=1e-12)


def test_inverted_colormap_reverses_dark_to_light_direction() -> None:
    base_algae = colormap_cmocean("algae", 11)
    inverse = colormap_cmocean("algae", 11, invert=True)
    assert inverse.shape == (11, 3)
    assert np.all(np.isfinite(inverse))
    assert np.all((inverse >= 0.0) & (inverse <= 1.0))
    assert np.mean(base_algae[0]) > np.mean(base_algae[-1])
    assert np.mean(inverse[0]) < np.mean(inverse[-1])
    interpolated = colormap_cmocean("balance", 9, interpolation_options={"method": "linear"})
    base = colormap_cmocean("balance")
    assert interpolated.shape == (9, 3)
    assert_allclose(interpolated[[0, -1]], base[[0, -1]], atol=1e-12)


@pytest.mark.parametrize(
    ("options", "name"),
    [("spline", "spline"), ({"kind": "cubic"}, "kind")],
    ids=["method", "mapping-key"],
)
def test_unsupported_interpolation_options_raise_naming_the_option(
    options: object, name: str
) -> None:
    with pytest.raises(ValueError, match=name):
        colormap_viridis("viridis", 4, interpolation_options=options)


def test_cmocean_rejects_invalid_configuration() -> None:
    with pytest.raises(TypeError, match="invert"):
        colormap_cmocean(invert=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="colormap"):
        colormap_cmocean("unknown-palette")


def test_cmocean_reports_the_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cmocean.cm", None)
    with pytest.raises(ImportError, match=r"designopt-core\[colors\]"):
        colormap_cmocean()


def test_packaged_palette_returns_independent_data_and_rejects_paths() -> None:
    """A changed returned array cannot alter later results, and a name is never a path."""
    original = colormap_viridis()
    changed = colormap_viridis()
    changed[:] = 0
    assert_allclose(colormap_viridis(), original, atol=1e-12)
    with pytest.raises(ValueError, match="colormap"):
        colormap_viridis("../viridis")
