# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select visualization palettes and convert colors to normalized RGB channels.

RGB means red, green, and blue. The original Solution Space Optimization (SSO) palette assigns
colors to names that describe each color's purpose, such as accepted or rejected samples. Other
functions select named palettes, decode hexadecimal values, or interpolate ordered color maps.
Packaged data and fixed name tables keep exact color values, independent of the Matplotlib version.

Supported numeric domain for packed decimal colors: channel widths of at most 255 hexadecimal
digits, so that the channel scale 16**number_digits - 1 is a finite float64 number. A wider
channel raises ValueError that names number_digits.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib.resources import files
from typing import Final, Literal

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Colormap, LinearSegmentedColormap, to_rgb
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator, interp1d

from designoptpy.core.validation import validate_integer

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

SSO_COLORS: Final[dict[str, str]] = {
    "feasible": "#168A75",
    "infeasible": "#D6544D",
    "candidate": "#2E6FBB",
    "reference": "#6E7781",
    "warning": "#D99B2B",
    "accent": "#7457A6",
}


def sso_color(name: str) -> str:
    """Return the Solution Space Optimization (SSO) palette color for a purpose name.

    Parameters
    ----------
    name : str
        Exact, case-sensitive key of :data:`SSO_COLORS` that names the color's purpose, such
        as ``"feasible"``.

    Returns
    -------
    str
        Six-digit ``#RRGGBB`` color.

    Raises
    ------
    ValueError
        If name is absent from SSO_COLORS.
    """
    try:
        return SSO_COLORS[name]
    except KeyError as error:
        raise ValueError(f"unknown SSO color {name!r}") from error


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
_TUM_LPL = {
    "tum-blue": (0, 101, 189),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "tum-light-blue": (0, 82, 147),
    "tum-dark-blue": (0, 51, 89),
    "blue": (100, 160, 200),
    "light-blue": (152, 198, 234),
    "green": (162, 173, 0),
    "vermilion": (227, 114, 34),
    "grey": (218, 215, 203),
    "tum-light-blue-80": (51, 117, 169),
    "tum-light-blue-50": (127, 168, 201),
    "tum-light-blue-20": (204, 220, 233),
    "tum-dark-blue-80": (51, 92, 122),
    "tum-dark-blue-50": (127, 153, 172),
    "tum-dark-blue-20": (204, 214, 222),
    "grey-80": (64, 64, 64),
    "grey-50": (127, 127, 127),
    "grey-20": (217, 217, 217),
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
    """Select palette entries as normalized red, green, and blue (RGB) rows.

    Parameters
    ----------
    colors : dict
        Authored color names mapped to three byte-valued channels in palette order.
    index : int, str, sequence, or None
        Indices starting at zero, case-insensitive names, or None for every palette entry.

    Returns
    -------
    ndarray
        Selected colors of shape (n_colors, 3), including an empty (0, 3) selection.

    Raises
    ------
    ValueError
        If a requested name or integer index is not present in the palette.

    Notes
    -----
    Resolve each request in its supplied order. Divide byte channels by 255 to map their full
    range to [0, 1]. Named palette wrappers share this selection and normalization policy.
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
            name = choice.casefold()
            if name not in colors:
                raise ValueError(f"color {choice!r} is not present in the palette")
            selected.append(colors[name])
        elif isinstance(choice, int) and 0 <= choice < len(names):
            selected.append(colors[names[choice]])
        else:
            raise ValueError("palette indices must be valid zero-based integers or names")
    return np.asarray(selected, dtype=np.float64).reshape(-1, 3) / 255.0


def color_palette_ibm(
    index: int | str | Sequence[int | str] | None = None,
) -> NDArray[np.float64]:
    """Return colors from the IBM palette designed for color-blind accessibility.

    Each row contains normalized red, green, and blue (RGB) channels.

    Parameters
    ----------
    index : int, str, sequence, or None
        An index starting at zero for the first color, a case-insensitive color name, a
        sequence mixing both, or ``None`` for the complete palette.

    Returns
    -------
    numpy.ndarray
        Selected normalized RGB rows with shape ``(n_colors, 3)`` and channels in ``[0, 1]``,
        in request order.

    Raises
    ------
    ValueError
        If a requested index or color name is absent from the palette.

    Notes
    -----
    The function selects authored byte-valued channels and divides them by 255. This retains
    palette order and maps each channel's full byte range to [0, 1].
    """

    return _palette(_IBM, index)


def color_palette_okabe_ito(
    index: int | str | Sequence[int | str] | None = None,
) -> NDArray[np.float64]:
    """Return selected Okabe--Ito colors as normalized red, green, and blue (RGB) rows.

    Parameters
    ----------
    index : int, str, sequence, or None
        An index starting at zero for the first color, a case-insensitive color name, a
        sequence mixing both, or ``None`` for the complete palette.

    Returns
    -------
    numpy.ndarray
        Selected normalized RGB rows with shape ``(n_colors, 3)`` and channels in ``[0, 1]``,
        in request order.

    Raises
    ------
    ValueError
        If a requested index or color name is absent from the palette.

    Notes
    -----
    The function divides the selected authored byte channels by 255 to produce normalized RGB
    values.
    """

    return _palette(_OKABE_ITO, index)


def color_palette_tum_lpl(
    index: int | str | Sequence[int | str] | None = None,
) -> NDArray[np.float64]:
    """Return institutional colors as normalized red, green, and blue (RGB) rows.

    The palette belongs to the Technical University of Munich (TUM), Laboratory for
    Product Development and Lightweight Design (LPL).

    Parameters
    ----------
    index : int, str, sequence, or None
        An index starting at zero for the first color, a case-insensitive color name, a
        sequence mixing both, or ``None`` for the complete palette.

    Returns
    -------
    numpy.ndarray
        Selected normalized RGB rows with shape ``(n_colors, 3)`` and channels in ``[0, 1]``,
        in request order.

    Raises
    ------
    ValueError
        If a requested index or color name is absent from the palette.

    Notes
    -----
    The function divides the selected authored byte channels by 255 to produce normalized RGB
    values.
    """

    return _palette(_TUM_LPL, index)


def color_palette_tol(
    index: int | str | Sequence[int | str] | None = None,
    palette_type: str = "bright",
) -> NDArray[np.float64]:
    """Return selected authored colors from a Paul Tol palette.

    Each row contains normalized red, green, and blue (RGB) channels.

    Parameters
    ----------
    index : int, str, sequence, or None
        Indices starting at zero for the first color or qualitative color names. ``None``
        selects all.
    palette_type : str, default="bright"
        Case-insensitive Tol palette name.

    Returns
    -------
    numpy.ndarray
        Selected normalized RGB rows with shape ``(n_colors, 3)`` and channels in ``[0, 1]``,
        in request order.

    Raises
    ------
    ValueError
        If the palette or selection is invalid, or a named request targets a palette without
        color names.

    Notes
    -----
    Numeric selection uses the remainder after division by the palette length, so indices
    wrap cyclically for positive and negative values. Index ``n`` selects the first color
    again, and index ``-1`` selects the last color. The eight qualitative palettes also
    support named selection. The function decodes the selected authored hexadecimal channels
    and normalizes each channel to [0, 1]. Ordered palettes retain their authored rows.

    References
    ----------
    Paul Tol, "Colour schemes and templates",
    https://sronpersonalpages.nl/~pault/ . Nightfall and iridescent values follow
    the author's Figures 14 and 20, including their final bad-data colors.
    """

    palette_name = palette_type.casefold()
    try:
        colors = _TOL_COLORS[palette_name]
        hex_colors = tuple(color for _, color in colors)
    except KeyError as error:
        raise ValueError(f"unknown Tol palette {palette_type!r}") from error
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
            try:
                normalized_names = tuple(name.casefold() for name in names if name is not None)
                selected.append(hex_colors[normalized_names.index(choice.casefold())])
            except ValueError as error:
                raise ValueError(
                    f"color {choice!r} is not present in Tol palette {palette_type!r}"
                ) from error
        elif isinstance(choice, int) and not isinstance(choice, bool):
            selected.append(hex_colors[choice % len(hex_colors)])
        else:
            raise ValueError("palette indices must be integers or color names")
    return convert_hexcode_to_rgb(selected)


def is_hex_color(value: object) -> bool:
    """Check whether a value is a hexadecimal RGB string with equal channel widths.

    RGB means red, green, and blue.

    Parameters
    ----------
    value : object
        Candidate color value.

    Returns
    -------
    bool
        Whether ``value`` has a supported hexadecimal form. Non-text values give False.

    Notes
    -----
    A leading ``#`` is optional. Each channel may use any equal positive number of hexadecimal
    digits, such as ``RGB``, ``RRGGBB``, or 12-bit channels. An alpha (opacity) channel is not
    supported.
    """

    if not isinstance(value, str):
        return False
    text = value[1:] if value.startswith("#") else value
    return bool(text) and len(text) % 3 == 0 and bool(re.fullmatch(r"[0-9a-fA-F]+", text))


def convert_hexcode_to_rgb(value: str | Sequence[str]) -> NDArray[np.float64]:
    """Convert hexadecimal colors to normalized red, green, and blue (RGB) rows.

    Each channel uses the same number of hexadecimal digits and is divided by that width's
    maximum value.

    Parameters
    ----------
    value : str or sequence of str
        Colors accepted by :func:`is_hex_color`.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_colors, 3)`` with values in ``[0, 1]``.

    Raises
    ------
    ValueError
        If a color has unequal channel widths or contains nonhexadecimal characters.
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
    """Decode packed decimal integers into normalized red, green, and blue (RGB) channels.

    The least significant channel stores red. Each channel occupies the configured hexadecimal
    digit width, followed by green and blue.

    Parameters
    ----------
    value : array_like
        Nonnegative packed integers below ``2**63``.
    number_digits : int, default=2
        Positive hexadecimal digit width per channel, at most 255. Booleans are invalid.

    Returns
    -------
    numpy.ndarray
        Normalized channels in ``[0, 1]``. The output appends a final axis of length three,
        ordered red, green, blue, to the input shape.

    Raises
    ------
    TypeError
        If the channel width is a Boolean or is not an integer.
    ValueError
        If the channel width is below one or a packed value is outside its supported range.
        A width above 255 gives a channel scale ``16**number_digits - 1`` beyond the float64
        range, outside the supported domain.

    Notes
    -----
    Each hexadecimal digit stores four bits. With base ``B = 16**number_digits``, the packed
    value is ``red + B * green + B**2 * blue``. Integer division and remainders therefore
    separate the channels for widths below sixteen. Wider channels contain every supported packed
    value entirely in red, because ``B`` then exceeds every value below ``2**63``. Each
    channel is divided by its largest value, ``B - 1``.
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


#: Color-name table with fixed channel values. Most values agree with
#: Matplotlib names derived from Cascading Style Sheets (CSS). The conversion function
#: uses those names as a fallback. The table values for ``green``, ``brown``,
#: and ``salmon`` differ. Storing every table name here preserves its exact
#: channel values independently of changes in the Matplotlib table.
_COLOR_NAME_TABLE: Final[dict[str, tuple[float, float, float]]] = {
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "cyan": (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
    "gray": (0.5, 0.5, 0.5),
    "orange": (1.0, 0.65, 0.0),
    "pink": (1.0, 0.75, 0.8),
    "purple": (0.5, 0.0, 0.5),
    "brown": (0.6, 0.4, 0.2),
    "lime": (0.0, 1.0, 0.0),
    "navy": (0.0, 0.0, 0.5),
    "teal": (0.0, 0.5, 0.5),
    "olive": (0.5, 0.5, 0.0),
    "maroon": (0.5, 0.0, 0.0),
    "aqua": (0.0, 1.0, 1.0),
    "silver": (0.75, 0.75, 0.75),
    "gold": (1.0, 0.84, 0.0),
    "indigo": (0.29, 0.0, 0.51),
    "violet": (0.93, 0.51, 0.93),
    "coral": (1.0, 0.5, 0.31),
    "salmon": (1.0, 0.55, 0.41),
    "khaki": (0.94, 0.9, 0.55),
    "tan": (0.82, 0.71, 0.55),
    "turquoise": (0.25, 0.88, 0.82),
    "chocolate": (0.82, 0.41, 0.12),
    "crimson": (0.86, 0.08, 0.24),
    "darkgreen": (0.0, 0.39, 0.0),
    "darkblue": (0.0, 0.0, 0.55),
    "darkred": (0.55, 0.0, 0.0),
    "darkgray": (0.66, 0.66, 0.66),
    "lightblue": (0.68, 0.85, 0.9),
    "lightgreen": (0.56, 0.93, 0.56),
    "lightcoral": (0.94, 0.5, 0.5),
    "lightyellow": (1.0, 1.0, 0.88),
    "lightgray": (0.83, 0.83, 0.83),
    "lightpink": (1.0, 0.71, 0.76),
}


def convert_color_name_or_hexcode_to_rgb(
    value: str | Sequence[str],
) -> NDArray[np.float64]:
    """Convert color names or hexadecimal codes to red, green, and blue (RGB) rows.

    The function looks up the fixed name table first, then Matplotlib for other names.
    Hexadecimal codes bypass name lookup.

    Parameters
    ----------
    value : str or sequence of str
        Color names or RGB hex strings.

    Returns
    -------
    numpy.ndarray
        Normalized array with shape ``(n_colors, 3)`` and channels in ``[0, 1]``. A scalar
        string gives a ``(1, 3)`` array; a sequence gives one row per entry.

    Raises
    ------
    ValueError
        If an entry is neither a supported hexadecimal color nor an accepted color name.
        Matplotlib's color-conversion error propagates for an unknown name.

    Notes
    -----
    Names in :data:`_COLOR_NAME_TABLE` (any letter case) use the exact RGB values of that table.
    Some values differ from Matplotlib's Cascading Style Sheets (CSS) table, including
    ``'green'``, ``'brown'``, and ``'salmon'``. For other names, the function calls
    :func:`matplotlib.colors.to_rgb`. It therefore accepts names outside the table.
    """

    values = (value,) if isinstance(value, str) else value
    result = []
    for entry in values:
        if is_hex_color(entry):
            result.append(convert_hexcode_to_rgb(entry)[0])
            continue
        table_rgb = _COLOR_NAME_TABLE.get(entry.lower())
        if table_rgb is not None:
            result.append(np.asarray(table_rgb))
        else:
            result.append(np.asarray(to_rgb(entry)))
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def colormap_viridis(
    map_name: str = "viridis",
    number_levels: int | None = None,
    *,
    interpolation_options: InterpolationOptions = None,
) -> NDArray[np.float64]:
    """Return or resample a color map from the viridis family.

    The function uses packaged red, green, and blue (RGB) data when available. Interpolation
    maps requested levels onto the source color sequence.

    Parameters
    ----------
    map_name : str, default="viridis"
        Case-insensitive family name such as ``viridis``, ``plasma``, ``magma``,
        ``inferno``, ``cividis``, ``turbo``, ``rocket``, or ``mako``.
    number_levels : int, optional
        Positive output row count. ``None`` preserves the base table.
    interpolation_options : str, sequence, or mapping, optional
        Resampling method and accepted SciPy options. The default method is ``"linear"``.
        These controls apply when ``number_levels`` is supplied. See Notes for supported choices.

    Returns
    -------
    numpy.ndarray
        Normalized RGB table with shape ``(number_levels, 3)``, or the source table shape
        when ``number_levels`` is None. Resampled channels are clipped to ``[0, 1]``.

    Raises
    ------
    TypeError
        If number_levels is not an integer or interpolation_options has an unsupported type.
    ValueError
        If map_name or interpolation settings are invalid, or number_levels is below one.

    Notes
    -----
    If ``number_levels`` is ``None``, the function returns packaged base data without
    interpolation. When the packaged table is absent, it uses a 256-level Matplotlib table
    instead.

    ``interpolation_options`` accepts a method name, an ordered ``(method, fill_value)``
    sequence, or a mapping. The second sequence value is the SciPy ``fill_value``, for example
    ``"extrapolate"``. Mappings name the method with ``method``. Additional accepted options
    are ``bounds_error``, ``fill_value``, ``assume_sorted``, and ``copy``.

    The default ``"linear"`` method joins adjacent channel values with straight segments.
    ``"nearest"``, ``"nearest-up"``, ``"previous"``, ``"next"``, and ``"zero"`` use constant
    pieces. ``"slinear"``, ``"quadratic"``, and ``"cubic"`` use separate polynomials in each
    interval. Their degrees are one, two, and three, respectively. ``"pchip"`` fits cubic
    pieces matching values and estimated slopes at support locations. This piecewise cubic
    Hermite interpolation preserves monotonic channel intervals. ``"makima"`` estimates slopes
    from neighboring intervals and fits cubic pieces. This is modified Akima interpolation.
    When resampling multiple levels, ``"pchip"`` and ``"makima"`` reject extra ``interp1d``
    options.

    The function maps equally spaced output positions across the source rows and interpolates
    each channel separately. Higher-order interpolation can exceed the channel range, so the
    function clips interpolated channels to [0, 1]. One output level selects the first source
    row.
    """

    normalized_name = map_name.casefold()
    if normalized_name not in {
        "viridis",
        "plasma",
        "magma",
        "inferno",
        "cividis",
        "turbo",
        "rocket",
        "mako",
    }:
        raise ValueError("unknown viridis-family colormap")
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
    """Return cmocean red, green, and blue (RGB) data, with optional inversion and resampling.

    The optional cmocean dependency supplies its public palette data. An inverted request uses
    the dedicated inverse data.

    Parameters
    ----------
    map_name : str, default="algae"
        Case-insensitive cmocean palette name.
    number_levels : int, optional
        Positive output level count; ``None`` preserves source resolution.
    invert : bool, default=False
        Reverse the palette using its inverted source or colormap.
    interpolation_options : str, sequence, or mapping, optional
        Resampling method and accepted SciPy options. The default method is ``"linear"``.
        These controls apply when ``number_levels`` is supplied. See Notes for supported choices.

    Returns
    -------
    numpy.ndarray
        Normalized RGB table with shape ``(number_levels, 3)``, or the source table shape
        when ``number_levels`` is None. Resampled channels are clipped to ``[0, 1]``.

    Raises
    ------
    ImportError
        If the optional cmocean dependency is absent. Install ``designoptpy-core[colors]``.
    TypeError
        If invert is not Boolean, number_levels is not an integer, or interpolation_options has
        an unsupported type.
    ValueError
        If map_name or the selected interpolation settings are invalid, or number_levels is
        below one.

    Notes
    -----
    The function validates the name against ``cmocean.cm.cmapnames``, then reads the color
    table from the resources of the installed cmocean package. It never searches parent
    directories for data.

    If ``number_levels`` is ``None``, the function preserves the source table without
    interpolation. ``interpolation_options`` accepts a method name, an ordered
    ``(method, fill_value)`` sequence, or a mapping. The second sequence value is the SciPy
    ``fill_value``, for example ``"extrapolate"``. Mappings name the method with ``method``.
    Additional accepted options are ``bounds_error``, ``fill_value``, ``assume_sorted``, and
    ``copy``.

    The default ``"linear"`` method joins adjacent channel values with straight segments.
    ``"nearest"``, ``"nearest-up"``, ``"previous"``, ``"next"``, and ``"zero"`` use constant
    pieces. ``"slinear"``, ``"quadratic"``, and ``"cubic"`` use separate polynomials in each
    interval. Their degrees are one, two, and three, respectively. ``"pchip"`` fits cubic
    pieces matching values and estimated slopes at support locations. This piecewise cubic
    Hermite interpolation preserves monotonic channel intervals. ``"makima"`` estimates slopes
    from neighboring intervals and fits cubic pieces. This is modified Akima interpolation.
    When resampling multiple levels, ``"pchip"`` and ``"makima"`` reject extra ``interp1d``
    options.

    The function maps equally spaced output positions across the source rows and interpolates
    each channel separately. Higher-order interpolation can exceed the channel range, so the
    function clips interpolated channels to [0, 1]. One output level selects the first source
    row.
    """

    if not isinstance(invert, bool):
        raise TypeError("invert must be bool")
    normalized_name = map_name.casefold()
    try:
        import cmocean.cm as cmocean_colormaps
    except ImportError as error:
        raise ImportError(
            "cmocean palettes require the optional dependency: "
            "pip install 'designoptpy-core[colors]'"
        ) from error
    if normalized_name not in cmocean_colormaps.cmapnames:
        raise ValueError("unknown cmocean colormap")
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
        Lower-case family name.
    original_name : str
        Name as supplied by the caller, used in errors.

    Returns
    -------
    numpy.ndarray
        RGB (red, green, blue) table of shape ``(256, 3)`` with channels in ``[0, 1]``.
        ``rocket`` and ``mako`` interpolate nine stored anchor colors linearly, because
        Matplotlib does not provide them.

    Raises
    ------
    ValueError
        If Matplotlib does not provide the named color map.
    """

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

    Package resources avoid dependence on the source checkout location.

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
    """Read palette data from package resources and keep a read-only copy for later requests.

    Retaining a result for later requests with the same arguments is memoization, a form of
    caching. It avoids reading the same packaged table repeatedly.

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
    """Resample red, green, and blue (RGB) rows to the requested level count.

    Estimating colors between source rows is interpolation. Clipping sets channels below zero
    to zero and channels above one to one. It limits spline overshoot to valid RGB
    channels. A request for one color is a singleton request and selects the first source row.

    Parameters
    ----------
    base : numpy.ndarray
        Finite source RGB table of shape ``(n_source, 3)``.
    number_levels : int or None
        Requested positive output count; ``None`` returns a writable copy.
    interpolation_options : str, sequence, mapping, or None
        Resampling method and SciPy interpolation options.

    Returns
    -------
    numpy.ndarray
        Finite clipped RGB output with shape ``(number_levels, 3)`` or the source shape. A
        singleton request selects the first source color.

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
        Method name, method/extrapolation pair, named settings, or default linear interpolation.

    Returns
    -------
    method, options : tuple
        Supported method name and a new dictionary of accepted interp1d settings.

    Raises
    ------
    TypeError
        If value has an unsupported type or the first positional option is not text.
    ValueError
        If settings name an unsupported method or option, or contain too many positional values.

    Notes
    -----
    A text value selects the method. An ordered sequence accepts ``(method, fill_value)``; a
    supplied ``fill_value`` also sets ``bounds_error=False``, so SciPy uses the fill value
    instead of raising outside the source range. A dictionary-like mapping accepts ``method``
    and supported ``interp1d`` options. Method names and mapping keys ignore letter case;
    keys also ignore underscores and hyphens.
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
    normalized_method = method.casefold().replace("_", "-")
    supported = {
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
    }
    if normalized_method not in supported:
        raise ValueError(f"unsupported interpolation method {method!r}")
    return normalized_method, options  # type: ignore[return-value]
