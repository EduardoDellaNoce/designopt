# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select palettes and colormaps, and convert colors to normalized RGB rows.

RGB means red, green, and blue. A normalized RGB row holds the three channels as floats in
``[0, 1]``: each stored integer channel is divided by the largest value of its width, for
example 255 for two hexadecimal digits.

The Solution Space Optimization (SSO) palette, :data:`SSO_COLORS`, names each color by its
purpose, such as feasible or infeasible samples. Its colors are the color roles of
:mod:`designoptpy.core.plotting.style`, taken from Paul Tol's "bright" palette, which stays
distinguishable for the common forms of color-vision deficiency.

A palette is a short table of distinct colors for categories: :func:`color_palette_ibm`,
:func:`color_palette_okabe_ito`, and :func:`color_palette_tol`. A colormap is an ordered color
sequence for continuous values: :func:`colormap_viridis` and :func:`colormap_cmocean`. Fixed
tables and packaged data hold the channel values. Color names resolve through Matplotlib.
Hexadecimal conversion needs only NumPy.

Resampling a colormap places the requested levels at equally spaced positions across the
source rows and interpolates each channel separately. The ``interpolation_options`` argument of
the colormap functions has one of these forms:

- None selects ``"linear"``.
- A method name, matched under the choice-name rule of :mod:`designoptpy.core.choices`.
- A ``(method, fill_value)`` sequence. ``fill_value`` is the SciPy value for positions outside
  the source range, for example ``"extrapolate"``. It also sets ``bounds_error=False``.
- A mapping with the key ``method`` and the :func:`scipy.interpolate.interp1d` options
  ``bounds_error``, ``fill_value``, ``assume_sorted``, and ``copy``. The keys ignore letter
  case, underscores, and hyphens.

The methods are:

- ``"linear"`` joins adjacent channel values with straight segments.
- ``"nearest"``, ``"nearest-up"``, ``"previous"``, ``"next"``, and ``"zero"`` use constant
  pieces.
- ``"slinear"``, ``"quadratic"``, and ``"cubic"`` use separate polynomials of degree one, two,
  and three in each interval.
- ``"pchip"`` is piecewise cubic Hermite interpolation. Its cubic pieces match the values and
  estimated slopes, so a monotonic channel interval stays monotonic.
- ``"makima"`` is modified Akima interpolation. It estimates each slope from the neighboring
  intervals and fits cubic pieces.

For more than one level, ``"pchip"`` and ``"makima"`` reject ``interp1d`` options.
Higher-order methods can overshoot the channel range, so the resampled channels are clipped to
``[0, 1]``.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib.resources import files
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING:
    from matplotlib.colors import Colormap

type InterpolationMethod = Literal[
    "linear",
    "nearest",
    "nearest-up",
    "previous",
    "next",
    "zero",
    "slinear",
    "quadratic",
    "cubic",
    "pchip",
    "makima",
]
type InterpolationOptions = InterpolationMethod | Sequence[object] | Mapping[str, object] | None

# The values repeat the roles of designoptpy.core.plotting.style. This module does not import
# that module, because the style module loads Matplotlib and color conversion must not.
SSO_COLORS: Final[dict[str, str]] = {
    "feasible": "#228833",  # GOOD_COLOR: Tol green
    "infeasible": "#EE6677",  # BAD_COLOR: Tol red
    "candidate": "#4477AA",  # first item color: Tol blue
    "reference": "#444444",  # NEUTRAL_COLOR: dark grey
    "warning": "#CCBB44",  # Tol yellow
    "accent": "#AA3377",  # Tol purple
}
"""Colors by purpose: green for feasible, red for infeasible, and neutral roles for the rest.

Green and red keep the meanings of ``GOOD_COLOR`` and ``BAD_COLOR`` in
:mod:`designoptpy.core.plotting.style`. Yellow (``"warning"``) is light: give it a darker
outline on white, for example with :func:`designoptpy.core.plotting.style.darker_color`.
"""


def sso_color(name: str) -> str:
    """Return the SSO palette color for a purpose name.

    Parameters
    ----------
    name : str
        Key of :data:`SSO_COLORS` that names the color's purpose, such as ``"feasible"``,
        matched under the choice-name rule of :mod:`designoptpy.core.choices`.

    Returns
    -------
    str
        Six-digit ``#RRGGBB`` color.

    Raises
    ------
    TypeError
        If ``name`` is not a string.
    ValueError
        If ``name`` matches no key of :data:`SSO_COLORS`.
    """
    return SSO_COLORS[parse_choice(name, SSO_COLORS, name="SSO color")]


_IBM = {
    "blue": (100, 143, 255),
    "purple": (120, 94, 240),
    "pink": (220, 38, 127),
    "orange": (254, 97, 0),
    "yellow": (255, 176, 0),
}
_OKABE_ITO = {
    "black": (0, 0, 0),
    "orange": (230, 159, 0),
    "sky-blue": (86, 180, 233),
    "bluish-green": (0, 158, 115),
    "yellow": (240, 228, 66),
    "blue": (0, 114, 178),
    "vermilion": (213, 94, 0),
    "reddish-purple": (204, 121, 167),
}
_TOL_COLORS: Final[dict[str, tuple[tuple[str | None, str], ...]]] = {
    "bright": (
        ("blue", "4477AA"),
        ("red", "EE6677"),
        ("green", "228833"),
        ("yellow", "CCBB44"),
        ("cyan", "66CCEE"),
        ("purple", "AA3377"),
        ("grey", "BBBBBB"),
    ),
    "high-contrast": (
        ("white", "FFFFFF"),
        ("blue", "004488"),
        ("yellow", "DDAA33"),
        ("red", "BB5566"),
        ("black", "000000"),
    ),
    "vibrant": (
        ("orange", "EE7733"),
        ("blue", "0077BB"),
        ("cyan", "33BBEE"),
        ("magenta", "EE3377"),
        ("red", "CC3311"),
        ("teal", "009988"),
        ("grey", "BBBBBB"),
    ),
    "muted": (
        ("rose", "CC6677"),
        ("indigo", "332288"),
        ("sand", "DDCC77"),
        ("green", "117733"),
        ("cyan", "88CCEE"),
        ("wine", "882255"),
        ("purple", "AA4499"),
        ("olive", "999933"),
        ("teal", "44AA99"),
        ("pale-grey", "DDDDDD"),
    ),
    "medium-contrast": (
        ("white", "FFFFFF"),
        ("light-blue", "6699CC"),
        ("dark-blue", "004488"),
        ("light-yellow", "EECC66"),
        ("dark-red", "994455"),
        ("dark-yellow", "997700"),
        ("light-red", "EE99AA"),
        ("black", "000000"),
    ),
    "pale": (
        ("pale-blue", "BBCCEE"),
        ("pale-cyan", "CCEEFF"),
        ("pale-green", "CCDDAA"),
        ("pale-yellow", "EEEEBB"),
        ("pale-red", "FFCCCC"),
        ("pale-grey", "DDDDDD"),
    ),
    "dark": (
        ("dark-blue", "222255"),
        ("dark-cyan", "225555"),
        ("dark-green", "225522"),
        ("dark-yellow", "666633"),
        ("dark-red", "663333"),
        ("dark-grey", "555555"),
    ),
    "light": (
        ("light-blue", "77AADD"),
        ("orange", "EE8866"),
        ("light-yellow", "EEDD88"),
        ("pink", "FFAABB"),
        ("light-cyan", "99DDFF"),
        ("mint", "44BB99"),
        ("pear", "BBCC33"),
        ("olive", "AAAA00"),
        ("pale-grey", "DDDDDD"),
    ),
    "sunset": (
        (None, "364B9A"),
        (None, "4A7BB7"),
        (None, "6EA6CD"),
        (None, "98CAE1"),
        (None, "C2E4EF"),
        (None, "EAECCC"),
        (None, "FEDA8B"),
        (None, "FDB366"),
        (None, "F67E4B"),
        (None, "DD3D2D"),
        (None, "A50026"),
        (None, "FFFFFF"),
    ),
    "nightfall": (
        (None, "125A56"),
        (None, "00767B"),
        (None, "238F9D"),
        (None, "42A7C6"),
        (None, "60BCE9"),
        (None, "9DCCEF"),
        (None, "C6DBED"),
        (None, "DEE6E7"),
        (None, "ECEADA"),
        (None, "F0E6B2"),
        (None, "F9D576"),
        (None, "FFB954"),
        (None, "FD9A44"),
        (None, "F57634"),
        (None, "E94C1F"),
        (None, "D11807"),
        (None, "A01813"),
        (None, "FFFFFF"),
    ),
    "burd": (
        (None, "2166AC"),
        (None, "4393C3"),
        (None, "92C5DE"),
        (None, "D1E5F0"),
        (None, "F7F7F7"),
        (None, "FDDBC7"),
        (None, "F4A582"),
        (None, "D6604D"),
        (None, "B2182B"),
        (None, "FFEE99"),
    ),
    "prgn": (
        (None, "762A83"),
        (None, "9970AB"),
        (None, "C2A5CF"),
        (None, "E7D4E8"),
        (None, "F7F7F7"),
        (None, "D9F0D3"),
        (None, "ACD39E"),
        (None, "5AAE61"),
        (None, "1B7837"),
        (None, "FFEE99"),
    ),
    "ylorbr": (
        (None, "FFFFE5"),
        (None, "FFF7BC"),
        (None, "FEE391"),
        (None, "FEC44F"),
        (None, "FB9A29"),
        (None, "EC7014"),
        (None, "CC4C02"),
        (None, "993404"),
        (None, "662506"),
        (None, "888888"),
    ),
    "iridescent": (
        (None, "FEFBE9"),
        (None, "FCF7D5"),
        (None, "F5F3C1"),
        (None, "EAF0B5"),
        (None, "DDECBF"),
        (None, "D0E7CA"),
        (None, "C2E3D2"),
        (None, "B5DDD8"),
        (None, "A8D8DC"),
        (None, "9BD2E1"),
        (None, "8DCBE4"),
        (None, "81C4E7"),
        (None, "7BBCE7"),
        (None, "7EB2E4"),
        (None, "88A5DD"),
        (None, "9398D2"),
        (None, "9B8AC4"),
        (None, "9D7DB2"),
        (None, "9A709E"),
        (None, "906388"),
        (None, "805770"),
        (None, "684957"),
        (None, "46353A"),
        (None, "999999"),
    ),
    "incandescent": (
        (None, "CEFFFF"),
        (None, "C6F7D6"),
        (None, "A2F49B"),
        (None, "BBE453"),
        (None, "D5CE04"),
        (None, "E7B503"),
        (None, "F19903"),
        (None, "F6790B"),
        (None, "F94902"),
        (None, "E40515"),
        (None, "A80003"),
        (None, "888888"),
    ),
    "discrete-rainbow": (
        (None, "D1BBD7"),
        (None, "AE76A3"),
        (None, "882E72"),
        (None, "1965B0"),
        (None, "5289C7"),
        (None, "7BAFDE"),
        (None, "4EB265"),
        (None, "90C987"),
        (None, "CAE0AB"),
        (None, "F7F056"),
        (None, "F6C141"),
        (None, "F1932D"),
        (None, "E8601C"),
        (None, "DC050C"),
        (None, "777777"),
    ),
    "discrete-rainbow-23": (
        (None, "E8ECFB"),
        (None, "D9CCE3"),
        (None, "CAACCB"),
        (None, "BA8DB4"),
        (None, "AA6F9E"),
        (None, "994F88"),
        (None, "882E72"),
        (None, "1965B0"),
        (None, "437DBF"),
        (None, "6195CF"),
        (None, "7BAFDE"),
        (None, "4EB265"),
        (None, "90C987"),
        (None, "CAE0AB"),
        (None, "F7F056"),
        (None, "F7CB45"),
        (None, "F4A736"),
        (None, "EE8026"),
        (None, "E65518"),
        (None, "DC050C"),
        (None, "A5170E"),
        (None, "72190E"),
        (None, "42150A"),
        (None, "777777"),
    ),
    "smooth-rainbow": (
        (None, "E8ECFB"),
        (None, "DDD8EF"),
        (None, "D1C1E1"),
        (None, "C3A8D1"),
        (None, "B58FC2"),
        (None, "A778B4"),
        (None, "9B62A7"),
        (None, "8C4E99"),
        (None, "6F4C9B"),
        (None, "6059A9"),
        (None, "5568B8"),
        (None, "4E79C5"),
        (None, "4D8AC6"),
        (None, "4E96BC"),
        (None, "549EB3"),
        (None, "59A5A9"),
        (None, "60AB9E"),
        (None, "69B190"),
        (None, "77B77D"),
        (None, "8CBC68"),
        (None, "A6BE54"),
        (None, "BEBC48"),
        (None, "D1B541"),
        (None, "DDAA3C"),
        (None, "E49C39"),
        (None, "E78C35"),
        (None, "E67932"),
        (None, "E4632D"),
        (None, "DF4828"),
        (None, "DA2222"),
        (None, "B8221E"),
        (None, "95211B"),
        (None, "721E17"),
        (None, "521A13"),
        (None, "666666"),
    ),
}
_EXTRA_VIRIDIS_ANCHORS: Final[dict[str, tuple[tuple[float, float, float], ...]]] = {
    "rocket": (
        (0.01060815, 0.01808215, 0.10018654),
        (0.18065495, 0.09009031, 0.22303512),
        (0.37459292, 0.12029443, 0.32294825),
        (0.58422945, 0.10922707, 0.35848469),
        (0.79085854, 0.10184672, 0.31339100),
        (0.92456587, 0.29053388, 0.24242622),
        (0.95879054, 0.52628305, 0.36890904),
        (0.96575293, 0.73235058, 0.59242739),
        (0.98137749, 0.92061729, 0.86536915),
    ),
    "mako": (
        (0.04503935, 0.01482344, 0.02092227),
        (0.16579435, 0.10520905, 0.19960847),
        (0.24286214, 0.20345642, 0.41284840),
        (0.23481130, 0.33173196, 0.59518282),
        (0.20722876, 0.47763224, 0.63711608),
        (0.20721003, 0.61772167, 0.66792838),
        (0.28730160, 0.75717817, 0.67899164),
        (0.58965410, 0.86525320, 0.71154204),
        (0.87218969, 0.95960708, 0.89725384),
    ),
}


def _palette(
    colors: dict[str, tuple[int, int, int]],
    index: int | str | Sequence[int | str] | None,
) -> NDArray[np.float64]:
    """Select palette entries as normalized RGB rows, in request order.

    Parameters
    ----------
    colors : dict
        Color names mapped to three byte-valued channels, in palette order.
    index : int, str, sequence, or None
        See :func:`color_palette_ibm`.

    Returns
    -------
    ndarray of shape (n_colors, 3)
        Selected colors. An empty request gives shape (0, 3).

    Raises
    ------
    ValueError
        If a requested index or color name is absent from the palette, or an index is a
        Boolean.

    Notes
    -----
    Python's ``bool`` is a subclass of ``int``, so ``True`` would otherwise select index 1. A
    Boolean request is almost always a flag or a mask passed by mistake, so it is rejected.
    """
    names = tuple(colors)
    if index is None:
        choices: Sequence[int | str] = names
    elif isinstance(index, (int, str)):
        choices = (index,)
    else:
        choices = index
    selected: list[tuple[int, int, int]] = []
    for choice in choices:
        if isinstance(choice, str):
            selected.append(colors[parse_choice(choice, colors, name="color")])
        elif isinstance(choice, int) and not isinstance(choice, bool) and 0 <= choice < len(names):
            selected.append(colors[names[choice]])
        else:
            raise ValueError("palette indices must be valid zero-based integers or names")
    return np.asarray(selected, dtype=np.float64).reshape(-1, 3) / 255.0


def color_palette_ibm(
    index: int | str | Sequence[int | str] | None = None,
) -> NDArray[np.float64]:
    """Return colors of the IBM palette, which is designed for color-blind accessibility.

    The colors are ``"blue"``, ``"purple"``, ``"pink"``, ``"orange"``, and ``"yellow"``.

    Parameters
    ----------
    index : int, str, sequence, or None, default=None
        An index in ``[0, n_colors)``, a color name (choice-name rule of
        :mod:`designoptpy.core.choices`), or a sequence mixing both. None selects the complete
        palette. A Boolean is not an index.

    Returns
    -------
    numpy.ndarray of shape (n_colors, 3)
        Selected normalized RGB rows, in request order.

    Raises
    ------
    ValueError
        If a requested index or color name is absent from the palette, or an index is a
        Boolean.
    """

    return _palette(_IBM, index)


def color_palette_okabe_ito(
    index: int | str | Sequence[int | str] | None = None,
) -> NDArray[np.float64]:
    """Return colors of the Okabe--Ito palette as normalized RGB rows.

    The colors are ``"black"``, ``"orange"``, ``"sky-blue"``, ``"bluish-green"``,
    ``"yellow"``, ``"blue"``, ``"vermilion"``, and ``"reddish-purple"``.

    Parameters
    ----------
    index : int, str, sequence, or None, default=None
        Selection, as in :func:`color_palette_ibm`.

    Returns
    -------
    numpy.ndarray of shape (n_colors, 3)
        Selected normalized RGB rows, in request order.

    Raises
    ------
    ValueError
        If a requested index or color name is absent from the palette, or an index is a
        Boolean.
    """

    return _palette(_OKABE_ITO, index)


def color_palette_tol(
    index: int | str | Sequence[int | str] | None = None,
    palette_type: str = "bright",
) -> NDArray[np.float64]:
    """Return colors of a Paul Tol palette as normalized RGB rows.

    The eight qualitative palettes (``"bright"``, ``"high-contrast"``, ``"vibrant"``,
    ``"muted"``, ``"medium-contrast"``, ``"pale"``, ``"dark"``, and ``"light"``) name their
    colors. The ordered palettes (``"sunset"``, ``"nightfall"``, ``"burd"``, ``"prgn"``,
    ``"ylorbr"``, ``"iridescent"``, ``"incandescent"``, ``"discrete-rainbow"``,
    ``"discrete-rainbow-23"``, and ``"smooth-rainbow"``) keep their rows as the author lists
    them, including the final bad-data color.

    Parameters
    ----------
    index : int, str, sequence, or None, default=None
        An integer index, a color name of a qualitative palette (choice-name rule of
        :mod:`designoptpy.core.choices`), or a sequence mixing both. None selects the complete
        palette. An index wraps cyclically: index ``n_colors`` selects the first color again,
        and index ``-1`` the last. A Boolean is not an index.
    palette_type : str, default="bright"
        Tol palette name, matched under the choice-name rule.

    Returns
    -------
    numpy.ndarray of shape (n_colors, 3)
        Selected normalized RGB rows, in request order.

    Raises
    ------
    TypeError
        If ``palette_type`` is not a string.
    ValueError
        If the palette name is unknown, a request is neither an integer nor a color name, a
        requested color name is absent from the palette, a named request targets an ordered
        palette, or an index is a Boolean.

    References
    ----------
    Paul Tol, "Colour schemes and templates", https://sronpersonalpages.nl/~pault/ .
    Nightfall and iridescent values follow the author's Figures 14 and 20.
    """

    colors = _TOL_COLORS[parse_choice(palette_type, _TOL_COLORS, name="palette_type")]
    hex_colors = tuple(color for _, color in colors)
    if index is None:
        choices: Sequence[int | str] = tuple(range(len(hex_colors)))
    elif isinstance(index, (int, str)):
        choices = (index,)
    else:
        choices = index
    selected: list[str] = []
    names = tuple(name for name, _ in colors)
    for choice in choices:
        if isinstance(choice, str):
            if any(name is None for name in names):
                raise ValueError(f"Tol palette {palette_type!r} does not define color names")
            color_names = tuple(name for name in names if name is not None)
            color_name = parse_choice(choice, color_names, name="color")
            selected.append(hex_colors[color_names.index(color_name)])
        elif isinstance(choice, int) and not isinstance(choice, bool):
            selected.append(hex_colors[choice % len(hex_colors)])
        else:
            raise ValueError("palette indices must be integers or color names")
    return convert_hexcode_to_rgb(selected)


def is_hex_color(value: object) -> bool:
    """Check whether a value is a hexadecimal RGB string with equal channel widths.

    A leading ``#`` is optional. The three channels have the same positive number of
    hexadecimal digits, such as ``RGB``, ``RRGGBB``, or ``RRRGGGBBB``. An alpha (opacity)
    channel is not supported.

    Parameters
    ----------
    value : object
        Candidate color value.

    Returns
    -------
    bool
        Whether ``value`` has a supported hexadecimal form. Non-text values give False.
    """

    if not isinstance(value, str):
        return False
    text = value[1:] if value.startswith("#") else value
    return bool(text) and len(text) % 3 == 0 and bool(re.fullmatch(r"[0-9a-fA-F]+", text))


def convert_hexcode_to_rgb(value: str | Sequence[str]) -> NDArray[np.float64]:
    """Convert hexadecimal colors to normalized RGB rows.

    Parameters
    ----------
    value : str or sequence of str
        Colors accepted by :func:`is_hex_color`.

    Returns
    -------
    numpy.ndarray of shape (n_colors, 3)
        One row per color, in input order. A single string gives one row.

    Raises
    ------
    ValueError
        If a color is not accepted by :func:`is_hex_color`.
    """

    values = (value,) if isinstance(value, str) else value
    result: list[tuple[float, float, float]] = []
    for entry in values:
        if not is_hex_color(entry):
            raise ValueError(f"invalid RGB hexadecimal color {entry!r}")
        text = entry.removeprefix("#")
        width = len(text) // 3
        scale = 16**width - 1
        result.append(
            tuple(int(text[index * width : (index + 1) * width], 16) / scale for index in range(3))
        )
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def convert_base10hexcode_to_rgb(value: ArrayLike, number_digits: int = 2) -> NDArray[np.float64]:
    """Decode packed decimal integers into normalized RGB channels.

    With base ``B = 16**number_digits``, the packed value is ``red + B * green + B**2 * blue``,
    so red occupies the least significant digits. Each channel is divided by its largest
    value, ``B - 1``.

    Parameters
    ----------
    value : array_like
        Nonnegative packed integers below ``2**63``.
    number_digits : int, default=2
        Hexadecimal digit width per channel, in ``[1, 255]``. Booleans are invalid.

    Returns
    -------
    numpy.ndarray of shape (*value.shape, 3)
        Normalized channels, ordered red, green, blue on the last axis.

    Raises
    ------
    TypeError
        If ``number_digits`` is a Boolean or is not an integer.
    ValueError
        If ``number_digits`` is below one, a packed value is not a nonnegative integer below
        ``2**63``, or a packed value needs more than three channels of the given width. A
        width above 255 gives a channel scale ``16**number_digits - 1`` beyond the float64
        range.

    Notes
    -----
    For a width of sixteen digits or more, ``B`` exceeds every value below ``2**63``, so the
    whole packed value is red, and green and blue are zero.
    """

    number_digits = validate_integer(number_digits, "number_digits", minimum=1)
    raw = np.asarray(value)
    if (
        raw.dtype == np.bool_
        or np.iscomplexobj(raw)
        or not np.issubdtype(raw.dtype, np.number)
        or np.any(~np.isfinite(raw))
        or np.any(raw < 0)
        or np.any(raw >= 2**63)
        or np.any(raw != np.trunc(raw))
    ):
        raise ValueError("packed colors must be nonnegative integers")
    packed = np.asarray(raw, dtype=np.int64)
    if number_digits >= 16:
        # The base 16**16 = 2**64 exceeds int64 storage; packed values below 2**63 are all red.
        with np.errstate(over="ignore"):
            scale = np.float64(16.0) ** number_digits - 1.0
        # Local domain check: the plain division needs a finite channel scale.
        if not np.isfinite(scale):
            raise ValueError(
                f"number_digits={number_digits} gives a channel scale 16**number_digits - 1 "
                "beyond the float64 range, outside the supported domain"
            )
        result = np.zeros((*packed.shape, 3), dtype=np.float64)
        result[..., 0] = packed / scale
        return result
    base = 16 ** int(number_digits)
    red = packed % base
    quotient = packed // base
    green = quotient % base
    blue = quotient // base
    if np.any(blue >= base):
        raise ValueError("packed color exceeds the requested channel width")
    result = np.asarray(np.stack((red, green, blue), axis=-1), dtype=np.float64)
    normalized: NDArray[np.float64] = result / float(base - 1)
    return normalized


def convert_color_name_or_hexcode_to_rgb(
    value: str | Sequence[str],
) -> NDArray[np.float64]:
    """Convert color names or hexadecimal codes to normalized RGB rows.

    Hexadecimal codes are decoded with :func:`convert_hexcode_to_rgb`. Every other entry goes
    to :func:`matplotlib.colors.to_rgb`, which resolves color names in any letter case.

    Parameters
    ----------
    value : str or sequence of str
        Color names or RGB hex strings.

    Returns
    -------
    numpy.ndarray of shape (n_colors, 3)
        One row per entry, in input order. A single string gives one row.

    Raises
    ------
    ValueError
        If an entry is neither a supported hexadecimal color nor a Matplotlib color. The
        Matplotlib error propagates.

    Notes
    -----
    Matplotlib takes its long color names from the Cascading Style Sheets (CSS) color table, so
    ``'green'`` is ``(0, 128/255, 0)``. It also accepts its own forms, such as the one-letter
    codes ``'r'`` and ``'g'``, the cycle colors ``'C0'`` to ``'C9'``, and a gray level such as
    ``'0.45'``.
    """

    # Matplotlib loads on the first color name, so hexadecimal conversion stays NumPy-only.
    from matplotlib.colors import to_rgb

    values = (value,) if isinstance(value, str) else value
    result = []
    for entry in values:
        if is_hex_color(entry):
            result.append(convert_hexcode_to_rgb(entry)[0])
        else:
            result.append(np.asarray(to_rgb(entry)))
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def colormap_viridis(
    map_name: str = "viridis",
    number_levels: int | None = None,
    *,
    interpolation_options: InterpolationOptions = None,
) -> NDArray[np.float64]:
    """Return or resample a colormap of the viridis family as normalized RGB rows.

    The function reads packaged data. When the packaged table is absent, it builds a
    256-level table from Matplotlib instead. The module docstring describes the resampling.

    Parameters
    ----------
    map_name : str, default="viridis"
        ``"viridis"``, ``"plasma"``, ``"magma"``, ``"inferno"``, ``"cividis"``, ``"turbo"``,
        ``"rocket"``, or ``"mako"``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    number_levels : int or None, default=None
        Output row count, at least 1. None returns the source table without interpolation.
        One level selects the first source row.
    interpolation_options : str, sequence, mapping, or None, default=None
        Resampling method and SciPy options (see the module docstring). None selects
        ``"linear"``. Used only when ``number_levels`` is given.

    Returns
    -------
    numpy.ndarray of shape (number_levels, 3)
        New, writable table. With ``number_levels=None``, it has the source row count.

    Raises
    ------
    TypeError
        If ``map_name`` is not a string, ``number_levels`` is not an integer, or
        ``interpolation_options`` has an unsupported type.
    ValueError
        If ``map_name`` or the interpolation settings are invalid, ``number_levels`` is below
        one, or the interpolation gives nonfinite channels.
    """

    normalized_name = parse_choice(
        map_name,
        ("viridis", "plasma", "magma", "inferno", "cividis", "turbo", "rocket", "mako"),
        name="map_name",
    )
    base = _load_first_party_colormap("viridis-rgb", f"{normalized_name}-rgb.csv")
    if base is None:
        base = _matplotlib_viridis_base(normalized_name, map_name)
    return _resample_colormap(base, number_levels, interpolation_options)


def colormap_cmocean(
    map_name: str = "algae",
    number_levels: int | None = None,
    *,
    invert: bool = False,
    interpolation_options: InterpolationOptions = None,
) -> NDArray[np.float64]:
    """Return or resample a cmocean colormap as normalized RGB rows.

    The function reads the color table from the data files of the installed cmocean package.
    The module docstring describes the resampling.

    Parameters
    ----------
    map_name : str, default="algae"
        A name of ``cmocean.cm.cmapnames``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    number_levels : int or None, default=None
        Output row count, at least 1. None returns the source table without interpolation.
        One level selects the first source row.
    invert : bool, default=False
        True reads the inverted table that cmocean supplies for the map.
    interpolation_options : str, sequence, mapping, or None, default=None
        Resampling method and SciPy options (see the module docstring). None selects
        ``"linear"``. Used only when ``number_levels`` is given.

    Returns
    -------
    numpy.ndarray of shape (number_levels, 3)
        New, writable table. With ``number_levels=None``, it has the source row count.

    Raises
    ------
    ImportError
        If the optional cmocean dependency is absent. Install ``designoptpy-core[colors]``.
    TypeError
        If ``invert`` is not a bool, ``map_name`` is not a string, ``number_levels`` is not
        an integer, or ``interpolation_options`` has an unsupported type.
    ValueError
        If ``map_name`` or the interpolation settings are invalid, ``number_levels`` is below
        one, or the interpolation gives nonfinite channels.
    """

    if not isinstance(invert, bool):
        raise TypeError("invert must be bool")
    try:
        # cmocean 3.0.3 builds its colormaps at import with an argument that Matplotlib 3.11
        # deprecates. Hide only that warning of the dependency; this function reads only
        # its name list and data files.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Passing 'N' to ListedColormap is deprecated", module="cmocean"
            )
            import cmocean.cm as cmocean_colormaps
    except ImportError as error:
        raise ImportError(
            "cmocean palettes require the optional dependency: "
            "pip install 'designoptpy-core[colors]'"
        ) from error
    normalized_name = parse_choice(map_name, cmocean_colormaps.cmapnames, name="map_name")
    folder = files("cmocean").joinpath("rgb")
    resource = (
        folder.joinpath("inverted", f"{normalized_name}_i-rgb.txt")
        if invert
        else folder.joinpath(f"{normalized_name}-rgb.txt")
    )
    with resource.open("r", encoding="utf-8") as stream:
        base = np.loadtxt(stream)
    return _resample_colormap(base, number_levels, interpolation_options)


def _matplotlib_viridis_base(normalized_name: str, original_name: str) -> NDArray[np.float64]:
    """Build a 256-level viridis-family table from Matplotlib when packaged data is absent.

    Parameters
    ----------
    normalized_name : str
        Canonical family name.
    original_name : str
        Name as supplied by the caller, used in errors.

    Returns
    -------
    numpy.ndarray of shape (256, 3)
        Normalized RGB table. ``rocket`` and ``mako`` interpolate nine stored anchor colors
        linearly, because Matplotlib does not provide them.

    Raises
    ------
    ValueError
        If Matplotlib does not provide the named color map.
    """

    # Matplotlib loads only for this fallback, which packaged tables normally make unnecessary.
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    colormap: Colormap
    if normalized_name in _EXTRA_VIRIDIS_ANCHORS:
        colormap = LinearSegmentedColormap.from_list(
            normalized_name,
            _EXTRA_VIRIDIS_ANCHORS[normalized_name],
            N=256,
        )
    else:
        try:
            colormap = colormaps[normalized_name]
        except KeyError as error:
            raise ValueError(f"unknown viridis-family colormap {original_name!r}") from error
    return np.asarray(colormap(np.linspace(0.0, 1.0, 256))[:, :3], dtype=np.float64)


def _load_first_party_colormap(folder: str, filename: str) -> NDArray[np.float64] | None:
    """Return an independent, writable copy of packaged palette data.

    Parameters
    ----------
    folder, filename : str
        Resource folder below ``_color_data`` and the comma-separated value (CSV) file name.

    Returns
    -------
    numpy.ndarray or None
        Copy of the cached ``(n_colors, 3)`` table, or None when the resource is absent.

    Raises
    ------
    ValueError
        If the packaged data is not a finite three-column table.
    """
    base = _cached_colormap(folder, filename)
    return None if base is None else base.copy()


@lru_cache(maxsize=16)
def _cached_colormap(folder: str, filename: str) -> NDArray[np.float64] | None:
    """Read palette data from package resources once, and cache it read-only.

    Parameters
    ----------
    folder, filename : str
        Resource folder below ``_color_data`` and the comma-separated value (CSV) file name.
        The file has one header row and three numeric columns.

    Returns
    -------
    numpy.ndarray or None
        Read-only ``(n_colors, 3)`` table, or None when the resource is absent.

    Raises
    ------
    ValueError
        If the data is not a finite three-column table.

    Notes
    -----
    The cached array is read-only, so no caller can change the table that later requests
    receive. :func:`_load_first_party_colormap` returns writable copies.
    """
    resource = files("designoptpy.core.plotting").joinpath("_color_data", folder, filename)
    if not resource.is_file():
        return None
    with resource.open("r", encoding="utf-8") as stream:
        data = np.loadtxt(stream, delimiter=",", skiprows=1)
    if data.ndim != 2 or data.shape[1] != 3 or np.any(~np.isfinite(data)):
        raise ValueError("invalid packaged colormap data")
    data.setflags(write=False)
    return data


def _resample_colormap(
    base: NDArray[np.float64],
    number_levels: int | None,
    interpolation_options: InterpolationOptions,
) -> NDArray[np.float64]:
    """Resample normalized RGB rows to a level count, as the module docstring describes.

    Parameters
    ----------
    base : numpy.ndarray of shape (n_source, 3)
        Finite source table.
    number_levels : int or None
        Output row count, at least 1. None returns a writable copy without interpolation, and
        ``interpolation_options`` is then not checked. One level selects the first source row.
    interpolation_options : str, sequence, mapping, or None
        Resampling method and SciPy interpolation options.

    Returns
    -------
    numpy.ndarray
        New table of shape ``(number_levels, 3)``, or the source shape, clipped to
        ``[0, 1]``.

    Raises
    ------
    TypeError
        If number_levels is not an integer or interpolation_options has an unsupported type.
    ValueError
        If number_levels is below one, interpolation options are invalid, or interpolation
        produces nonfinite channels.
    """

    levels = (
        base.shape[0]
        if number_levels is None
        else validate_integer(number_levels, "number_levels", minimum=1)
    )
    if number_levels is None:
        return base.copy()
    method, options = _parse_interpolation_options(interpolation_options)
    if levels == 1:
        return base[:1].copy()
    # SciPy interpolation loads only for a resampling request; it is slow to import.
    from scipy.interpolate import Akima1DInterpolator, PchipInterpolator, interp1d

    source = np.arange(1, base.shape[0] + 1, dtype=np.float64)
    desired = np.linspace(1.0, float(base.shape[0]), levels)
    if method == "pchip":
        if options:
            raise ValueError("pchip interpolation does not accept interp1d options")
        interpolated = PchipInterpolator(source, base, axis=0)(desired)
    elif method == "makima":
        if options:
            raise ValueError("makima interpolation does not accept interp1d options")
        interpolated = Akima1DInterpolator(source, base, axis=0, method="makima")(desired)
    else:
        interpolator = interp1d(source, base, axis=0, kind=method, **options)
        interpolated = interpolator(desired)
    colors = np.asarray(interpolated, dtype=np.float64)
    if not np.all(np.isfinite(colors)):
        raise ValueError("interpolation must produce finite RGB colors")
    return np.clip(colors, 0.0, 1.0)


def _parse_interpolation_options(
    value: InterpolationOptions,
) -> tuple[InterpolationMethod, dict[str, object]]:
    """Validate interpolation settings and return a method with SciPy keyword options.

    Parameters
    ----------
    value : str, sequence, mapping, or None
        Interpolation settings in a form that the module docstring lists.

    Returns
    -------
    method, options : tuple
        Canonical method name and a new dictionary of ``interp1d`` keyword options.

    Raises
    ------
    TypeError
        If ``value`` has an unsupported type or the first sequence item is not text.
    ValueError
        If the settings name an unsupported method or option, or a sequence has more than two
        items.

    Notes
    -----
    A ``fill_value`` from a sequence also sets ``bounds_error=False``, so that SciPy uses the
    fill value instead of raising outside the source range. Mapping keys are option names,
    not choice names, so they also drop hyphens and underscores.
    """

    method: str = "linear"
    options: dict[str, object] = {}
    if value is None:
        pass
    elif isinstance(value, str):
        method = value
    elif isinstance(value, Mapping):
        normalized = {
            str(name).casefold().replace("_", "").replace("-", ""): item
            for name, item in value.items()
        }
        method = str(normalized.pop("method", "linear"))
        option_aliases = {
            "boundserror": "bounds_error",
            "fillvalue": "fill_value",
            "assumesorted": "assume_sorted",
            "copy": "copy",
        }
        unknown = sorted(set(normalized) - set(option_aliases))
        if unknown:
            raise ValueError(f"unsupported interpolation options: {unknown}")
        options = {option_aliases[name]: item for name, item in normalized.items()}
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        positional = tuple(value)
        if positional:
            if not isinstance(positional[0], str):
                raise TypeError("the first positional interpolation option must be a method")
            method = positional[0]
        if len(positional) > 2:
            raise ValueError("at most a method and extrapolation option are supported")
        if len(positional) == 2:
            options["fill_value"] = positional[1]
            options["bounds_error"] = False
    else:
        raise TypeError("interpolation_options must be text, a sequence, a mapping, or None")
    normalized_method = parse_choice(
        method,
        (
            "linear",
            "nearest",
            "nearest-up",
            "previous",
            "next",
            "zero",
            "slinear",
            "quadratic",
            "cubic",
            "pchip",
            "makima",
        ),
        name="interpolation method",
    )
    return normalized_method, options  # type: ignore[return-value]
