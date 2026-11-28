# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check color conversion, authored palettes, and colormap resampling.

Colors are rows of red, green, and blue (RGB) channels in [0, 1]. Authored eight-bit anchor
values divided by 255 give the expected channels. Resampled colormaps must keep finite channels
in [0, 1] and their endpoints.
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
    """Check named colors resolve to the CSS color table that Matplotlib uses.

    Parameters
    ----------
    name : str
        Parameterized color, palette, or invalid option name for the selected case.
    expected : tuple[float, float, float]
        Literal expected values calculated independently for this parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The expected channels are the CSS byte values divided by 255, an independent source for
    the Matplotlib color names.

    Regression: A color name must give the CSS color, not a private table value.
    """
    assert_allclose(convert_color_name_or_hexcode_to_rgb(name), np.asarray([expected]))


def test_named_colors_are_case_insensitive() -> None:
    """Check named colors are case insensitive.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    GREEN and green identify the same CSS color.

    Regression: Color-name lookup must ignore letter case.
    """
    assert_allclose(
        convert_color_name_or_hexcode_to_rgb("GREEN"), convert_color_name_or_hexcode_to_rgb("green")
    )


def test_hexcode_resolves_directly() -> None:
    """Check hexcode resolves directly.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The bytes 00, FF, 00 give the RGB row [0, 1, 0].

    Regression: Bare six-digit hexadecimal colors must bypass name lookup correctly.
    """
    assert_allclose(convert_color_name_or_hexcode_to_rgb("00FF00"), np.asarray([[0.0, 1.0, 0.0]]))


def test_sequence_of_names_and_hex_returns_one_rgb_row_per_color() -> None:
    """Check sequence of names and hex returns one RGB row per color.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Green, brown, and blue have distinct literal channel triples, so order and row alignment are
    observable.

    Regression: Mixed names and hex strings must preserve input order and one RGB row per color.
    """
    result = convert_color_name_or_hexcode_to_rgb(["green", "brown", "0000FF"])
    assert_allclose(
        result,
        np.asarray([[0.0, 128 / 255, 0.0], [165 / 255, 42 / 255, 42 / 255], [0.0, 0.0, 1.0]]),
    )


def test_hex_color_predicate_accepts_complete_rgb_triplets() -> None:
    """Check hex color predicate accepts complete RGB triplets.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Six hexadecimal digits encode three bytes; the four-digit case is outside this contract.

    Regression: The hex predicate must reject incomplete channel triplets.
    """
    assert is_hex_color("#FF8000")
    assert not is_hex_color("#FFFF")


def test_hex_converter_normalizes_each_eight_bit_channel() -> None:
    """Check hex converter normalizes each eight bit channel.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Hexadecimal FF, 80, and 00 represent the channels 255, 128, and zero.

    Regression: Hex conversion must divide each byte by 255 without swapping channels.
    """
    assert_allclose(convert_hexcode_to_rgb("#FF8000"), [[1, 128 / 255, 0]])


def test_packed_colors_preserve_channel_order_and_support_wide_channels() -> None:
    """Check packed colors preserve channel order and support wide channels.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The least significant channel is red. A width of 16 digits gives 16**16 - 1 levels.

    Regression: Packed colors must preserve red-first channel order at wide digit widths.
    """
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
    width: bool | np.bool_ | float | str | int, error: type[Exception]
) -> None:
    """Check packed colors reject nonpositive or noninteger widths.

    Parameters
    ----------
    width : bool | numpy.bool_ | float | str | int
        Parameterized coordinate width or numerical bound described in Notes.
    error : type[Exception]
        Expected exception class for this invalid input case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A width of the wrong type raises TypeError; an integer below one raises ValueError.

    Regression: Packed widths must distinguish invalid types from nonpositive integers.
    """
    with pytest.raises(error, match="number_digits"):
        convert_base10hexcode_to_rgb(255, width)  # type: ignore[arg-type]


def test_packed_color_channel_scale_beyond_float64_range_raises_value_error() -> None:
    """Check packed color channel scale beyond float64 range raises value error.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The scale 16**256 = 2**1024 exceeds the float64 maximum of about 2**1024 - 2**971.

    Regression: Unrepresentable packed-channel scales must raise a named error.
    """
    with pytest.raises(ValueError, match="number_digits"):
        convert_base10hexcode_to_rgb(255, 256)


@pytest.mark.parametrize("value", [-1, 1.5, True, 2**63, 1 + 1j])
def test_packed_colors_keep_raw_value_validation(value: int | float | bool | complex) -> None:
    """Check packed colors keep raw value validation.

    Parameters
    ----------
    value : int | float | bool | complex
        Raw input value supplied by the stated valid or invalid parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Negative, fractional, Boolean, out-of-int64-range, and complex inputs do not satisfy the
    packed-integer domain.

    Regression: Packed colors must reject invalid raw values before lossy integer conversion.
    """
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
    """Check named palette colors have their authored channels.

    Parameters
    ----------
    palette : Callable[[str], NDArray[numpy.float64]]
        Palette or colormap callable selected for this color-domain check.
    name : str
        Parameterized color, palette, or invalid option name for the selected case.
    eight_bit : list[int]
        Authored red, green, and blue channel bytes, each between zero and 255.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Dividing the specified eight-bit anchors by 255 gives the expected red, green, and blue
    channels.

    Regression: Authored palette anchors must not change during lookup or normalization.
    """
    assert_allclose(palette(name), np.array([eight_bit]) / 255)


def test_tol_palette_preserves_named_anchors_and_cyclic_indices() -> None:
    """Check Tol palette preserves named anchors and cyclic indices.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The sunset index 12 wraps to the first anchor, the same as index 0.

    Regression: Tol palette indices must wrap without changing named anchors.
    """
    assert_allclose(
        color_palette_tol(["blue", "red"]), np.array([[68, 119, 170], [238, 102, 119]]) / 255
    )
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
    """Check that every palette function rejects a Boolean index.

    Parameters
    ----------
    palette : Callable[[int | str | Sequence[int | str] | None], NDArray[numpy.float64]]
        Palette function under test, called with its default palette.
    request_value : bool or list[int]
        ``True``, ``False``, or a sequence that holds a Boolean after a valid index.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Python's ``bool`` is a subclass of ``int``, so ``True`` would read as index 1 and
    ``False`` as index 0. Both error messages contain "palette indices".

    Regression: A Boolean read as index 0 or 1, so a mistaken flag silently selects a color.
    """
    with pytest.raises(ValueError, match="palette indices"):
        palette(request_value)


def test_nightfall_and_iridescent_match_authored_intermediate_colors() -> None:
    """Check nightfall and iridescent match authored intermediate colors.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The rows follow Tol's Figure 14 and Figure 20 definitions.

    Regression: Intermediate nightfall and iridescent anchors must retain their authored values.
    """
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
    """Check tol smooth rainbow contains finite unit RGB channels.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Valid color rows have three finite channels, each in [0, 1].

    Regression: Smooth-rainbow channels must stay finite and within [0, 1].
    """
    rainbow = color_palette_tol(palette_type="smooth-rainbow")
    assert rainbow.shape[1] == 3
    assert np.all(np.isfinite(rainbow))
    assert np.all((rainbow >= 0.0) & (rainbow <= 1.0))


@pytest.mark.parametrize(("name", "levels"), [(None, 5), ("rocket", 7), ("mako", 9)])
def test_colormap_loading_honors_the_requested_resolution(name: str | None, levels: int) -> None:
    """Check colormap loading honors the requested resolution.

    Parameters
    ----------
    name : str | None
        Parameterized color, palette, or invalid option name for the selected case.
    levels : int
        Positive requested number of color rows.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Native and alternate palette names must return exactly levels rows and three channels.

    Regression: Colormap requests must honor each requested number of levels.
    """
    colors = (
        colormap_viridis(number_levels=levels) if name is None else colormap_viridis(name, levels)
    )
    assert colors.shape == (levels, 3)


def test_single_color_selects_first_authored_palette_endpoint() -> None:
    """Check single color selects first authored palette endpoint.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    One requested color keeps palette order and selects the first authored viridis color.

    Regression: A single requested color must keep the first authored endpoint.
    """
    assert_allclose(
        colormap_viridis("viridis", 1), [[0.26700401, 0.00487433, 0.32941519]], atol=1e-8
    )


@pytest.mark.parametrize("palette", [colormap_viridis, colormap_cmocean])
def test_palette_resampling_returns_finite_unit_interval_channels(
    palette: Callable[..., NDArray[np.float64]],
) -> None:
    """Check palette resampling returns finite unit interval channels.

    Parameters
    ----------
    palette : Callable[..., NDArray[numpy.float64]]
        Palette or colormap callable selected for this color-domain check.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Both palette families must preserve the valid color domain after ten-level interpolation.

    Regression: Palette resampling must keep finite RGB channels inside [0, 1].
    """
    colors = palette(number_levels=10)
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_cubic_channels_are_finite_and_valid_rgb() -> None:
    """Check cubic channels are finite and valid RGB.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Clipping corrects cubic overshoot and keeps the authored endpoint colors.

    Regression: Cubic interpolation must clip overshoot while preserving authored endpoints.
    """
    colors = colormap_viridis("cividis", 1001, interpolation_options="cubic")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))
    base = colormap_viridis("cividis")
    assert_allclose(colors[[0, -1]], base[[0, -1]], atol=1e-12)
    colors = colormap_cmocean("topo", 1001, interpolation_options="cubic")
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_colormap_interpolation_preserves_endpoints_and_normalized_channels() -> None:
    """Check colormap interpolation preserves endpoints and normalized channels.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Four equally spaced nearest samples use rounded indices from zero through the last native row.

    Regression: Colormap interpolation must retain endpoint order and nearest-sample selection.
    """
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
    """Check inverted colormap reverses dark to light direction.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Algae reverses its dark-to-light order. Linear balance resampling retains both native endpoint
    rows.

    Regression: Colormap inversion must reverse its direction without corrupting endpoints.
    """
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
    """Check unsupported interpolation options raise naming the option.

    Parameters
    ----------
    options : str | dict[str, str]
        Parameterized option mapping or control value for the stated validation case.
    name : str
        Parameterized color, palette, or invalid option name for the selected case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Neither the spline method nor the kind mapping key belongs to the public interpolation contract.

    Regression: Unsupported interpolation methods and option keys must fail with their names.
    """
    with pytest.raises(ValueError, match=name):
        colormap_viridis("viridis", 4, interpolation_options=options)


def test_cmocean_rejects_invalid_configuration() -> None:
    """Check cmocean rejects invalid configuration.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Integer one is not a Boolean control. An unknown palette cannot select an authored color table.

    Regression: Cmocean must reject a non-Boolean inversion switch and an unknown palette.
    """
    with pytest.raises(TypeError, match="invert"):
        colormap_cmocean(invert=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="map_name must be one of"):
        colormap_cmocean("unknown-palette")


def test_cmocean_reports_the_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check cmocean reports the missing optional dependency.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture that restores patched module state after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Replacing only cmocean.cm in the module cache simulates its absence. Pytest restores that entry
    after the test.

    Regression: A missing optional color package must produce an actionable dependency error.
    """
    monkeypatch.setitem(sys.modules, "cmocean.cm", None)
    with pytest.raises(ImportError, match=r"designoptpy-core\[colors\]"):
        colormap_cmocean()


def test_packaged_palette_returns_independent_data_and_rejects_paths() -> None:
    """Check packaged palette returns independent data and rejects paths.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A changed returned array cannot alter later results, and a name is never a path.

    Regression: Returned palettes must not alias packaged data or accept file paths as names.
    """
    original = colormap_viridis()
    changed = colormap_viridis()
    changed[:] = 0
    assert_allclose(colormap_viridis(), original, atol=1e-12)
    with pytest.raises(ValueError, match="map_name must be one of"):
        colormap_viridis("../viridis")


def test_sso_palette_uses_the_good_bad_and_neutral_style_roles() -> None:
    """Check that the SSO purpose colors equal the color roles of the shared style module.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``designoptpy.core.plotting.colors`` repeats the role values, because it must not import
    Matplotlib through the style module.

    Regression: Feasible and infeasible samples must keep the good (green) and bad (red) colors
    of every other DesignOptPy figure, and the neutral roles must never become green or red.
    """
    from designoptpy.core.plotting import SSO_COLORS
    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, ITEM_COLORS, NEUTRAL_COLOR

    assert SSO_COLORS["feasible"] == GOOD_COLOR
    assert SSO_COLORS["infeasible"] == BAD_COLOR
    assert SSO_COLORS["reference"] == NEUTRAL_COLOR
    for name in ("candidate", "warning", "accent"):
        assert SSO_COLORS[name] in ITEM_COLORS


def test_signed_colormap_is_grey_at_zero_and_symmetric_in_lightness() -> None:
    """Check that the shared signed map shows zero as its grey and magnitude as lightness.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The CIELAB lightness L* of a color follows from its relative luminance Y (sRGB channels
    linearized, then weighted 0.2126, 0.7152, 0.0722): ``L* = 116 * Y ** (1 / 3) - 16`` above
    the dark limit. Equal magnitudes of opposite sign must have equal lightness, and lightness
    must fall from zero to both ends.

    Regression: A zero value must keep the same 3:1 grey in every signed plot, and the sign
    must not change how strong a magnitude looks, also in grayscale print.
    """
    from matplotlib.colors import to_hex

    from designoptpy.core.plotting.style import SIGNED_COLORMAP, SIGNED_ZERO_COLOR

    def lightness(fraction: float) -> float:
        channels = np.asarray(SIGNED_COLORMAP(fraction)[:3], dtype=float)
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
