# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check color conversion, authored palettes, and colormap resampling.

Expected channels are authored eight-bit values divided by 255.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from designoptpy.core.plotting import (
    color_palette_ibm,
    color_palette_okabe_ito,
    color_palette_tol,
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
        # Cascading Style Sheets (CSS) bytes: green #008000, brown #A52A2A, salmon #FA8072,
        # red #FF0000, orange #FFA500, indigo #4B0082, lime #00FF00, chartreuse #7FFF00.
        ("green", (0.0, 128 / 255, 0.0)),
        ("brown", (165 / 255, 42 / 255, 42 / 255)),
        ("salmon", (250 / 255, 128 / 255, 114 / 255)),
        ("red", (1.0, 0.0, 0.0)),
        ("orange", (1.0, 165 / 255, 0.0)),
        ("indigo", (75 / 255, 0.0, 130 / 255)),
        ("lime", (0.0, 1.0, 0.0)),
        ("chartreuse", (127 / 255, 1.0, 0.0)),
    ],
)
def test_named_colors_resolve_to_the_css_color_table(
    name: str, expected: tuple[float, float, float]
) -> None:
    """A color name gives its CSS color, not a private table value."""
    assert_allclose(convert_color_name_or_hexcode_to_rgb(name), np.asarray([expected]))


def test_named_colors_are_case_insensitive() -> None:
    """Color-name lookup ignores letter case."""
    assert_allclose(
        convert_color_name_or_hexcode_to_rgb("GREEN"), convert_color_name_or_hexcode_to_rgb("green")
    )


def test_hexcode_resolves_directly() -> None:
    """A bare six-digit hexadecimal color bypasses the name lookup."""
    assert_allclose(convert_color_name_or_hexcode_to_rgb("00FF00"), np.asarray([[0.0, 1.0, 0.0]]))


def test_sequence_of_names_and_hex_returns_one_rgb_row_per_color() -> None:
    """Mixed names and hex strings give one RGB row per color in input order."""
    result = convert_color_name_or_hexcode_to_rgb(["green", "brown", "0000FF"])
    assert_allclose(
        result,
        np.asarray([[0.0, 128 / 255, 0.0], [165 / 255, 42 / 255, 42 / 255], [0.0, 0.0, 1.0]]),
    )


def test_hex_color_predicate_accepts_complete_rgb_triplets() -> None:
    """The hex predicate accepts six digits and rejects an incomplete channel triplet."""
    assert is_hex_color("#FF8000")
    assert not is_hex_color("#FFFF")


def test_hex_converter_normalizes_each_eight_bit_channel() -> None:
    """Hex conversion divides each byte by 255 without swapping channels."""
    assert_allclose(convert_hexcode_to_rgb("#FF8000"), [[1, 128 / 255, 0]])


def test_packed_colors_preserve_channel_order_and_support_wide_channels() -> None:
    """Packed colors keep the red-first channel order, also at wide digit widths."""
    # The least significant channel is red.
    assert_allclose(
        convert_base10hexcode_to_rgb([[0x0000FF, 0x00FF00, 0xFF0000]]),
        [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
        atol=1e-12,
    )
    # A width of 16 digits gives 16**16 - 1 levels per channel.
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
    width: bool | np.bool_ | float | str | int, error: type[Exception]
) -> None:
    """A packed width of the wrong type raises TypeError and one below one raises ValueError."""
    with pytest.raises(error, match="number_digits"):
        convert_base10hexcode_to_rgb(255, width)  # type: ignore[arg-type]


def test_packed_color_channel_scale_beyond_float64_range_raises_value_error() -> None:
    """A packed channel scale beyond the float64 range raises ValueError."""
    with pytest.raises(ValueError, match="number_digits"):
        # 16**256 = 2**1024 exceeds the float64 maximum of about 2**1024 - 2**971.
        convert_base10hexcode_to_rgb(255, 256)


@pytest.mark.parametrize("value", [-1, 1.5, True, 2**63, 1 + 1j])
def test_packed_colors_keep_raw_value_validation(value: int | float | bool | complex) -> None:
    """Packed colors reject negative, fractional, Boolean, out-of-range, and complex values."""
    with pytest.raises(ValueError, match="packed colors"):
        convert_base10hexcode_to_rgb(value, 16)


@pytest.mark.parametrize(
    ("palette", "name", "eight_bit"),
    [
        (color_palette_ibm, "blue", [100, 143, 255]),
        (color_palette_okabe_ito, "orange", [230, 159, 0]),
    ],
    ids=["ibm", "okabe-ito"],
)
def test_named_palette_colors_have_their_authored_channels(
    palette: Callable[[str], NDArray[np.float64]], name: str, eight_bit: list[int]
) -> None:
    """Named palette colors keep their authored eight-bit channels."""
    assert_allclose(palette(name), np.array([eight_bit]) / 255)


def test_tol_palette_preserves_named_anchors_and_cyclic_indices() -> None:
    """The Tol palette keeps its named anchors and wraps indices cyclically."""
    assert_allclose(
        color_palette_tol(["blue", "red"]), np.array([[68, 119, 170], [238, 102, 119]]) / 255
    )
    # The sunset index 12 wraps to the first anchor, the same as index 0.
    assert_allclose(
        color_palette_tol([0, 12], "sunset"), np.array([[54, 75, 154], [54, 75, 154]]) / 255
    )


@pytest.mark.parametrize("request_value", [True, False, [0, True]], ids=["true", "false", "mixed"])
@pytest.mark.parametrize(
    "palette",
    [color_palette_ibm, color_palette_okabe_ito, color_palette_tol],
    ids=["ibm", "okabe-ito", "tol"],
)
def test_palette_functions_reject_boolean_indices(
    palette: Callable[[int | str | Sequence[int | str] | None], NDArray[np.float64]],
    request_value: bool | list[int],
) -> None:
    """Every palette function rejects a Boolean index instead of reading it as 0 or 1."""
    with pytest.raises(ValueError, match="palette indices"):
        palette(request_value)


def test_nightfall_and_iridescent_match_authored_intermediate_colors() -> None:
    """Nightfall and iridescent keep the intermediate colors of Tol's Figures 14 and 20."""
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
    """The Tol smooth rainbow has three finite channels in [0, 1]."""
    rainbow = color_palette_tol(palette_type="smooth-rainbow")
    assert rainbow.shape[1] == 3
    assert np.all(np.isfinite(rainbow))
    assert np.all((rainbow >= 0.0) & (rainbow <= 1.0))


@pytest.mark.parametrize(("name", "levels"), [(None, 5), ("rocket", 7), ("mako", 9)])
def test_colormap_loading_honors_the_requested_resolution(name: str | None, levels: int) -> None:
    """A colormap request returns exactly the requested number of RGB rows."""
    colors = (
        colormap_viridis(number_levels=levels) if name is None else colormap_viridis(name, levels)
    )
    assert colors.shape == (levels, 3)


def test_single_color_selects_first_authored_palette_endpoint() -> None:
    """A single requested color is the first authored viridis color."""
    assert_allclose(
        colormap_viridis("viridis", 1), [[0.26700401, 0.00487433, 0.32941519]], atol=1e-8
    )


@pytest.mark.parametrize("palette", [colormap_viridis, colormap_cmocean])
def test_palette_resampling_returns_finite_unit_interval_channels(
    palette: Callable[..., NDArray[np.float64]],
) -> None:
    """Ten-level palette resampling keeps finite RGB channels in [0, 1]."""
    colors = palette(number_levels=10)
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_cubic_channels_are_finite_and_valid_rgb() -> None:
    """Cubic resampling clips overshoot into [0, 1] and keeps the authored endpoints."""
    colors = colormap_viridis("cividis", 1001, interpolation_options="cubic")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))
    base = colormap_viridis("cividis")
    assert_allclose(colors[[0, -1]], base[[0, -1]], atol=1e-12)
    colors = colormap_cmocean("topo", 1001, interpolation_options="cubic")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_colormap_interpolation_preserves_endpoints_and_normalized_channels() -> None:
    """Colormap resampling keeps endpoints and order, and nearest sampling picks rounded rows."""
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
    """Colormap inversion reverses the dark-to-light order without corrupting endpoints."""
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
    options: str | dict[str, str], name: str
) -> None:
    """An unsupported interpolation method or option key raises ValueError that names it."""
    with pytest.raises(ValueError, match=name):
        colormap_viridis("viridis", 4, interpolation_options=options)


def test_cmocean_rejects_invalid_configuration() -> None:
    """Cmocean rejects a non-Boolean inversion switch and an unknown palette name."""
    with pytest.raises(TypeError, match="invert"):
        colormap_cmocean(invert=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="map_name must be one of"):
        colormap_cmocean("unknown-palette")


def test_cmocean_reports_the_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing cmocean package raises ImportError that names the colors extra."""
    # A None entry in the module cache simulates the absence of cmocean.cm.
    monkeypatch.setitem(sys.modules, "cmocean.cm", None)
    with pytest.raises(ImportError, match=r"designoptpy-core\[colors\]"):
        colormap_cmocean()


def test_packaged_palette_returns_independent_data_and_rejects_paths() -> None:
    """A returned palette does not alias packaged data, and a path is not a palette name."""
    original = colormap_viridis()
    changed = colormap_viridis()
    changed[:] = 0
    assert_allclose(colormap_viridis(), original, atol=1e-12)
    with pytest.raises(ValueError, match="map_name must be one of"):
        colormap_viridis("../viridis")


def test_sso_palette_uses_the_good_bad_and_neutral_style_roles() -> None:
    """SSO feasible, infeasible, and reference colors equal the good, bad, and neutral roles."""
    from designoptpy.core.plotting import SSO_COLORS
    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, ITEM_COLORS, NEUTRAL_COLOR

    # The colors module repeats the role values so that it does not import Matplotlib.
    assert SSO_COLORS["feasible"] == GOOD_COLOR
    assert SSO_COLORS["infeasible"] == BAD_COLOR
    assert SSO_COLORS["reference"] == NEUTRAL_COLOR
    for name in ("candidate", "warning", "accent"):
        assert SSO_COLORS[name] in ITEM_COLORS


def test_signed_colormap_is_grey_at_zero_and_symmetric_in_lightness() -> None:
    """The signed colormap is grey at zero and equally light at equal magnitudes."""
    from matplotlib.colors import to_hex

    from designoptpy.core.plotting.style import SIGNED_COLORMAP, SIGNED_ZERO_COLOR

    def lightness(fraction: float) -> float:
        """Return the CIELAB lightness L* of the colormap color at ``fraction``."""
        channels = np.asarray(SIGNED_COLORMAP(fraction)[:3], dtype=float)
        # Linearize the sRGB channels, weight them into the relative luminance Y, and use
        # L* = 116 * Y ** (1 / 3) - 16, valid above the dark limit.
        linear = np.where(
            channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4
        )
        luminance = float(np.dot([0.2126, 0.7152, 0.0722], linear))
        return 116.0 * float(np.cbrt(luminance)) - 16.0

    assert to_hex(SIGNED_COLORMAP(0.5)).upper() == SIGNED_ZERO_COLOR.upper()
    magnitudes = np.linspace(0.05, 0.5, 10)
    below = np.array([lightness(0.5 - step) for step in magnitudes])
    above = np.array([lightness(0.5 + step) for step in magnitudes])
    assert_allclose(below, above, atol=1.5)
    assert np.all(np.diff(below) < 0.0)
    assert lightness(0.5) > below[0]


# Machado, Oliveira, and Fernandes (2009) simulation matrices at severity 1, applied to linear
# sRGB channels.
_CVD_MATRICES: dict[str, NDArray[np.float64]] = {
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ]
    ),
}


def _simulated_lab(color: str, vision: str) -> NDArray[np.float64]:
    """Return the CIELAB (D65) color of ``color`` as a viewer with ``vision`` sees it."""
    from matplotlib.colors import to_rgb

    encoded = np.asarray(to_rgb(color), dtype=float)
    linear = np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)
    if vision != "normal":
        linear = np.clip(_CVD_MATRICES[vision] @ linear, 0.0, 1.0)
    to_xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = to_xyz @ linear / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _ciede2000(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    """Return the CIEDE2000 color difference of two CIELAB colors (Sharma et al., 2005)."""
    (l1, a1, b1), (l2, a2, b2) = first, second
    mean_chroma = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(mean_chroma**7 / (mean_chroma**7 + 25**7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dh = 0.0 if c1 * c2 == 0 else (h2 - h1 + 180) % 360 - 180
    big_dh = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2))
    mean_l, mean_c = (l1 + l2) / 2, (c1 + c2) / 2
    if c1 * c2 == 0:
        mean_h = h1 + h2
    elif abs(h1 - h2) <= 180:
        mean_h = (h1 + h2) / 2
    else:
        mean_h = (h1 + h2 + 360) / 2 if h1 + h2 < 360 else (h1 + h2 - 360) / 2
    t = (
        1
        - 0.17 * np.cos(np.radians(mean_h - 30))
        + 0.24 * np.cos(np.radians(2 * mean_h))
        + 0.32 * np.cos(np.radians(3 * mean_h + 6))
        - 0.20 * np.cos(np.radians(4 * mean_h - 63))
    )
    rotation = -np.sin(np.radians(60 * np.exp(-(((mean_h - 275) / 25) ** 2)))) * (
        2 * np.sqrt(mean_c**7 / (mean_c**7 + 25**7))
    )
    sl = 1 + 0.015 * (mean_l - 50) ** 2 / np.sqrt(20 + (mean_l - 50) ** 2)
    sc, sh = 1 + 0.045 * mean_c, 1 + 0.015 * mean_c * t
    dl, dc, dh_term = (l2 - l1) / sl, (c2 - c1) / sc, big_dh / sh
    return float(np.sqrt(dl**2 + dc**2 + dh_term**2 + rotation * dc * dh_term))


def test_role_colors_stay_distinct_under_color_vision_deficiency() -> None:
    """Role colors, the signed-map ends, and the ring stay apart under simulated deficiencies."""
    from matplotlib.colors import to_hex

    from designoptpy.core.plotting.style import (
        BAD_COLOR,
        GOOD_COLOR,
        INFEASIBLE_RING_COLOR,
        ITEM_COLORS,
        NEUTRAL_COLOR,
        PHASE_COLOR,
        SIGNED_COLORMAP,
    )

    # Sharma, Wu, and Dalal (2005), test pair 1.
    sharma = _ciede2000(np.array([50.0, 2.6772, -79.7751]), np.array([50.0, 0.0, -82.7485]))
    assert sharma == pytest.approx(2.0425, abs=1e-4)
    visions = ("normal", *_CVD_MATRICES)

    def worst(first: str, second: str) -> float:
        """Return the smallest CIEDE2000 difference of two colors over the visions."""
        return min(
            _ciede2000(_simulated_lab(first, vision), _simulated_lab(second, vision))
            for vision in visions
        )

    roles = [*ITEM_COLORS, GOOD_COLOR, BAD_COLOR, NEUTRAL_COLOR, PHASE_COLOR]
    for index, first in enumerate(roles):
        for second in roles[index + 1 :]:
            # Tol blue and Tol green are 8.6 apart under tritanopia, the rarest deficiency;
            # every other pair is at least 11.7 apart (mauve and light grey, deuteranopia).
            minimum = 8.5 if {first, second} == {ITEM_COLORS[0], GOOD_COLOR} else 11.5
            assert worst(first, second) >= minimum, (first, second)
    signed = [to_hex(SIGNED_COLORMAP(fraction)) for fraction in (0.0, 1.0, 0.45, 0.55)]
    assert worst(signed[0], signed[1]) >= 20.0
    assert worst(signed[2], signed[3]) >= 20.0
    assert worst(INFEASIBLE_RING_COLOR, BAD_COLOR) >= 20.0
