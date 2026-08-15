"""Safe parsing of spreadsheet literals.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

type SpreadsheetScalar = float | bool | str
type SpreadsheetValue = SpreadsheetScalar | NDArray[np.float64] | list[list[object]]

_NUMBER_PATTERN = re.compile(r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eEdD][+-]?\d+)?$")
_SPECIAL_PATTERN = re.compile(r"^[+-]?(?:inf(?:inity)?|nan)$", re.IGNORECASE)


def parse_spreadsheet_value(raw_value: object) -> SpreadsheetValue | object:
    """Parse a safe subset of spreadsheet value literals.

    Parameters
    ----------
    raw_value : object
        Text, numeric scalar, Boolean, or NumPy array read from a cell.

    Returns
    -------
    object
        Existing numeric/Boolean/array values unchanged; parsed Booleans,
        floating-point scalars, quoted text, numeric matrices, or nested cell
        arrays; unrecognized plain text unchanged.

    Raises
    ------
    TypeError
        If the input is neither a supported scalar/text value nor an array.
    ValueError
        If a bracketed literal is malformed, ragged, or contains unsupported
        elements.

    Notes
    -----
    The parser never calls ``eval``. Numeric matrices use whitespace or commas
    between columns and semicolons between rows. Cell arrays use commas and
    semicolons at top-level nesting depth.
    """

    if isinstance(raw_value, (bool, int, float, np.number, np.ndarray)):
        return raw_value
    if not isinstance(raw_value, str):
        raise TypeError("spreadsheet value must be text, numeric, boolean, or an array")
    text = raw_value.strip()
    if not text:
        return ""
    if text.casefold() == "true":
        return True
    if text.casefold() == "false":
        return False
    number = _numeric_scalar(text)
    if number is not None:
        return number
    if _is_quoted(text):
        quote = text[0]
        return text[1:-1].replace(quote * 2, quote)
    if text.startswith("[") or text.endswith("]"):
        if not (text.startswith("[") and text.endswith("]")):
            raise ValueError("numeric array literal has unmatched square brackets")
        return _numeric_array(text[1:-1])
    if text.startswith("{") or text.endswith("}"):
        if not (text.startswith("{") and text.endswith("}")):
            raise ValueError("cell array literal has unmatched curly braces")
        return _cell_array(text[1:-1])
    return raw_value


def _numeric_scalar(text: str) -> float | None:
    """Parse a decimal, exponent, infinity, or NaN token, else return ``None``."""
    if not (_NUMBER_PATTERN.fullmatch(text) or _SPECIAL_PATTERN.fullmatch(text)):
        return None
    return float(re.sub("[dD]", "e", text))


def _numeric_array(contents: str) -> NDArray[np.float64]:
    """Parse the contents of a rectangular bracketed numeric matrix."""
    if not contents.strip():
        return np.empty((0, 0), dtype=np.float64)
    rows: list[list[float]] = []
    width: int | None = None
    for row_text in contents.split(";"):
        current = row_text.strip()
        if not current:
            raise ValueError("numeric array rows cannot be empty")
        tokens = [item for item in re.split(r"(?:\s*,\s*|\s+)", current) if item]
        parsed: list[float] = []
        for token in tokens:
            value = _numeric_scalar(token)
            if value is None:
                raise ValueError(f"invalid numeric literal {token!r} in array")
            parsed.append(value)
        if width is None:
            width = len(parsed)
        elif width != len(parsed):
            raise ValueError("all numeric array rows must have equal width")
        rows.append(parsed)
    return np.asarray(rows, dtype=np.float64)


def _cell_array(contents: str) -> list[list[object]]:
    """Recursively parse a rectangular brace-delimited cell-array body."""
    if not contents.strip():
        return []
    rows: list[list[object]] = []
    width: int | None = None
    for row_text in _split_top_level(contents, ";"):
        elements = _split_top_level(row_text, ",")
        if width is None:
            width = len(elements)
        elif width != len(elements):
            raise ValueError("all cell-array rows must have equal width")
        row: list[object] = []
        for element in elements:
            if not element.strip():
                raise ValueError("cell-array elements cannot be empty; use []")
            row.append(parse_spreadsheet_value(element))
        rows.append(row)
    return rows


def _split_top_level(text: str, separator: str) -> list[str]:
    """Split outside quoted strings and nested square or curly delimiters."""
    parts: list[str] = []
    start = 0
    quote: str | None = None
    square_depth = 0
    curly_depth = 0
    index = 0
    while index < len(text):
        character = text[index]
        if quote is not None:
            if character == quote:
                if index + 1 < len(text) and text[index + 1] == quote:
                    index += 2
                    continue
                quote = None
        elif character in {"'", '"'}:
            quote = character
        elif character == "[":
            square_depth += 1
        elif character == "]":
            square_depth -= 1
        elif character == "{":
            curly_depth += 1
        elif character == "}":
            curly_depth -= 1
        elif character == separator and square_depth == 0 and curly_depth == 0:
            parts.append(text[start:index])
            start = index + 1
        if square_depth < 0 or curly_depth < 0:
            raise ValueError("cell-array literal contains unbalanced delimiters")
        index += 1
    if quote is not None or square_depth != 0 or curly_depth != 0:
        raise ValueError("cell-array literal contains unbalanced quotes or delimiters")
    parts.append(text[start:])
    return parts


def _is_quoted(text: str) -> bool:
    """Return whether text is fully quoted with doubled-quote escaping."""
    if len(text) < 2 or text[0] not in {"'", '"'} or text[-1] != text[0]:
        return False
    quote = text[0]
    index = 1
    while index < len(text) - 1:
        if text[index] == quote:
            if index + 1 < len(text) - 1 and text[index + 1] == quote:
                index += 2
                continue
            return False
        index += 1
    return True
