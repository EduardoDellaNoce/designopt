"""Parse a restricted set of spreadsheet literals without executing code.

Supported text describes numbers, strings, numeric matrices, and cell arrays. Other text remains
unchanged. Text length, nesting depth, and parsed element counts limit parsing work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

from designopt.core.resources import ResourceBudgetPolicy

type SpreadsheetScalar = float | bool | str
type SpreadsheetValue = SpreadsheetScalar | NDArray[np.float64] | list[list[object]]

_NUMBER_PATTERN = re.compile(r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eEdD][+-]?\d+)?$")
_SPECIAL_PATTERN = re.compile(r"^[+-]?(?:inf(?:inity)?|nan)$", re.IGNORECASE)


def parse_spreadsheet_value(
    raw_value: object,
    *,
    maximum_text_length: int = 1_000_000,
    maximum_nesting_depth: int = 32,
    maximum_elements: int = 100_000,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> SpreadsheetValue | object:
    """Parse numbers, strings, numeric matrices, and cell arrays from spreadsheet text.
    text.

    A grammar specifies accepted text forms, such as numbers inside square brackets. This
    restricted grammar treats input as data. It never evaluates expressions or executes code.

    Parameters
    ----------
    raw_value : object
        Text, numeric scalar, Boolean, or NumPy array read from a cell.
    maximum_text_length : int, default=1_000_000
        Maximum number of characters accepted from one text cell.
    maximum_nesting_depth : int, default=32
        Maximum nested cell-array depth.
    maximum_elements : int, default=100_000
        Maximum scalar elements produced or accepted from one cell.
    resource_policy : ResourceBudgetPolicy | None, optional
        Shared policy whose string, literal-depth, and literal-element limits further
        tighten the explicit parser limits.

    Returns
    -------
    object
        Existing numeric/Boolean/array values unchanged; parsed Booleans, floating-point
        scalars, quoted text, numeric matrices, or nested cell arrays; unrecognized plain
        text unchanged.

    Raises
    ------
    TypeError
        If the input, explicit integer limits, or resource_policy has an unsupported type.
    ValueError
        If a bracketed literal is malformed, has unequal row lengths, or contains
        unsupported elements, or exceeds a text, depth, or element limit.

    Notes
    -----
    The parser never calls ``eval``. Numeric matrices use whitespace or commas between columns
    and semicolons between rows. Cell arrays use commas and semicolons at top-level nesting
    depth. ``maximum_elements`` counts scalar values, not containers or bytes held in memory.
    Empty nested containers therefore consume text/depth limits but no scalar-element allowance;
    these limits are not a peak-memory guarantee.
    """

    if resource_policy is not None:
        if not isinstance(resource_policy, ResourceBudgetPolicy):
            raise TypeError("resource_policy must be ResourceBudgetPolicy or None")
        maximum_text_length = min(maximum_text_length, resource_policy.maximum_string_length)
        maximum_nesting_depth = min(
            maximum_nesting_depth,
            resource_policy.maximum_literal_depth,
        )
        maximum_elements = min(maximum_elements, resource_policy.maximum_literal_elements)
    for name, value in (
        ("maximum_text_length", maximum_text_length),
        ("maximum_nesting_depth", maximum_nesting_depth),
        ("maximum_elements", maximum_elements),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be a positive integer")
        if value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    state = [0]
    return _parse_spreadsheet_value(
        raw_value,
        depth=0,
        maximum_text_length=maximum_text_length,
        maximum_nesting_depth=maximum_nesting_depth,
        maximum_elements=maximum_elements,
        state=state,
    )


def _parse_spreadsheet_value(
    raw_value: object,
    *,
    depth: int,
    maximum_text_length: int,
    maximum_nesting_depth: int,
    maximum_elements: int,
    state: list[int],
) -> SpreadsheetValue | object:
    """Parse one value while sharing scalar-element accounting with nested values.

    Parameters
    ----------
    raw_value : object
        Supported scalar, text, or NumPy array. Existing numeric values are returned unchanged.
    depth : int
        Current cell-array nesting depth, starting at zero for the outer value.
    maximum_text_length, maximum_nesting_depth, maximum_elements : int
        Validated positive limits for text, cell-array nesting, and scalar elements.
    state : list of int
        One mutable accumulated element count, shared by all recursive calls.

    Returns
    -------
    object
        Parsed numeric, Boolean, quoted-text, matrix, or cell-array value. Unrecognized plain
        text remains unchanged.

    Raises
    ------
    TypeError
        If raw_value has an unsupported type.
    ValueError
        If syntax or matrix widths are invalid, or a configured limit is exceeded.

    Notes
    -----
    Recognize complete tokens before decoding arrays. Recursive calls share the element count,
    so nested values cannot each consume a separate allowance. Quoted strings remain data;
    no expression is evaluated.
    """
    if depth > maximum_nesting_depth:
        raise ValueError(
            f"spreadsheet literal exceeds maximum nesting depth {maximum_nesting_depth}"
        )
    if isinstance(raw_value, np.ndarray):
        _consume_elements(state, raw_value.size, maximum_elements)
        return raw_value
    if isinstance(raw_value, (bool, int, float, np.number)):
        _consume_elements(state, 1, maximum_elements)
        return raw_value
    if not isinstance(raw_value, str):
        raise TypeError("spreadsheet value must be text, numeric, boolean, or an array")
    if len(raw_value) > maximum_text_length:
        raise ValueError(
            f"spreadsheet text contains {len(raw_value):,} characters; the configured "
            f"limit is {maximum_text_length:,}"
        )
    text = raw_value.strip()
    if not text:
        _consume_elements(state, 1, maximum_elements)
        return ""
    if text.casefold() == "true":
        _consume_elements(state, 1, maximum_elements)
        return True
    if text.casefold() == "false":
        _consume_elements(state, 1, maximum_elements)
        return False
    number = _numeric_scalar(text)
    if number is not None:
        _consume_elements(state, 1, maximum_elements)
        return number
    if _is_quoted(text):
        _consume_elements(state, 1, maximum_elements)
        quote = text[0]
        return text[1:-1].replace(quote * 2, quote)
    if text.startswith("[") or text.endswith("]"):
        if not (text.startswith("[") and text.endswith("]")):
            raise ValueError("numeric array literal has unmatched square brackets")
        return _numeric_array(text[1:-1], state, maximum_elements)
    if text.startswith("{") or text.endswith("}"):
        if not (text.startswith("{") and text.endswith("}")):
            raise ValueError("cell array literal has unmatched curly braces")
        return _cell_array(
            text[1:-1],
            depth=depth,
            maximum_text_length=maximum_text_length,
            maximum_nesting_depth=maximum_nesting_depth,
            maximum_elements=maximum_elements,
            state=state,
        )
    _consume_elements(state, 1, maximum_elements)
    return raw_value


def _consume_elements(state: list[int], count: int, maximum_elements: int) -> None:
    """Count parsed elements and reject a total above the shared limit."""
    state[0] += count
    if state[0] > maximum_elements:
        raise ValueError(f"spreadsheet literal contains more than {maximum_elements:,} elements")


def _numeric_scalar(text: str) -> float | None:
    """Parse a decimal, exponent, infinity, or NaN token, a piece of numeric text.

    If the token is unsupported, return ``None``.
    """
    if not (_NUMBER_PATTERN.fullmatch(text) or _SPECIAL_PATTERN.fullmatch(text)):
        return None
    return float(re.sub("[dD]", "e", text))


def _numeric_array(
    contents: str,
    state: list[int],
    maximum_elements: int,
) -> NDArray[np.float64]:
    """Parse numeric matrix contents and require equal row lengths.

    Parameters
    ----------
    contents : str
        Text inside square brackets, with commas or spaces between columns and semicolon rows.
    state : list of int
        Shared accumulated scalar-element count, updated for each parsed row.
    maximum_elements : int
        Maximum accumulated count across the whole literal.

    Returns
    -------
    ndarray of float
        Row-major numeric matrix, or shape (0, 0) for empty contents.

    Raises
    ------
    ValueError
        If a field is absent or nonnumeric, rows have unequal widths, or the count exceeds its
        limit.

    Notes
    -----
    Split rows before columns and decode each complete numeric token. Equal row widths permit
    direct rectangular array construction. Count values before constructing the final array.
    """
    if not contents.strip():
        return np.empty((0, 0), dtype=np.float64)
    rows: list[list[float]] = []
    width: int | None = None
    for row_text in contents.split(";"):
        current = row_text.strip()
        if not current:
            raise ValueError("numeric array rows cannot be empty")
        if any(not field.strip() for field in current.split(",")):
            raise ValueError("numeric array comma fields cannot be empty")
        tokens = re.split(r"(?:\s*,\s*|\s+)", current)
        parsed: list[float] = []
        for token in tokens:
            value = _numeric_scalar(token)
            if value is None:
                raise ValueError(f"invalid numeric literal {token!r} in array")
            parsed.append(value)
        _consume_elements(state, len(parsed), maximum_elements)
        if width is None:
            width = len(parsed)
        elif width != len(parsed):
            raise ValueError("all numeric array rows must have equal width")
        rows.append(parsed)
    return np.asarray(rows, dtype=np.float64)


def _cell_array(
    contents: str,
    *,
    depth: int,
    maximum_text_length: int,
    maximum_nesting_depth: int,
    maximum_elements: int,
    state: list[int],
) -> list[list[object]]:
    """Parse cell-array contents recursively and require equal row lengths.

    Parameters
    ----------
    contents : str
        Text inside curly braces. Commas separate columns and semicolons separate rows.
    depth : int
        Current enclosing depth. Each contained value is parsed at depth + 1.
    maximum_text_length, maximum_nesting_depth, maximum_elements : int
        Validated positive limits passed unchanged to each contained value.
    state : list of int
        Shared accumulated scalar-element count.

    Returns
    -------
    list of list
        Rectangular rows of parsed values, or an empty list for empty contents.

    Raises
    ------
    ValueError
        If fields, delimiters, or row widths are invalid, or a configured limit is exceeded.

    Notes
    -----
    Split only outside quotes and nested containers. This keeps a nested matrix or quoted
    separator inside its own cell. Recursive parsing enforces one depth and count policy.
    """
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
            row.append(
                _parse_spreadsheet_value(
                    element,
                    depth=depth + 1,
                    maximum_text_length=maximum_text_length,
                    maximum_nesting_depth=maximum_nesting_depth,
                    maximum_elements=maximum_elements,
                    state=state,
                )
            )
        rows.append(row)
    return rows


def _split_top_level(text: str, separator: str) -> list[str]:
    """Split text only outside quoted strings and nested square or curly brackets.

    Parameters
    ----------
    text : str
        Cell-array row or complete contents, without the outer enclosing braces.
    separator : str
        Single-character column or row separator.

    Returns
    -------
    list of str
        Slices between separators at the outer depth. Empty slices remain for validation.

    Raises
    ------
    ValueError
        If quotes or delimiters do not balance.

    Notes
    -----
    Scan once while counting each bracket depth and tracking the active quote.
    Doubled quotes represent a literal quote. Separators inside either state cannot divide cells.
    """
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
    """Check whether quotes enclose all text, with doubled quotes representing literal quote
    characters.
    """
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
