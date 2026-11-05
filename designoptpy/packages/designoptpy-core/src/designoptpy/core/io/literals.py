# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Parse the DesignOptPy spreadsheet literal grammar without executing code.

Supported text describes Booleans, numbers, quoted strings, numeric matrices, and cell arrays.
A cell array is a bracketed list of rows whose entries can hold any value, including another
cell array. Other text remains unchanged. Text length, nesting depth, and parsed element counts
limit parsing work.
"""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.input_limits import InputLimits

type SpreadsheetScalar = float | bool | str
type SpreadsheetValue = SpreadsheetScalar | NDArray[np.float64] | list[list[object]]

# Tokens use ASCII only, as in DesignOptRs. ``[0-9]`` excludes other Unicode digits, and
# ``re.ASCII`` limits IGNORECASE to ASCII letters, so "inf" spelled with a dotless i stays text.
_NUMBER_PATTERN = re.compile(
    r"^[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?)|(?:\.[0-9]+))(?:[eEdD][+-]?[0-9]+)?$"
)
_SPECIAL_PATTERN = re.compile(r"^[+-]?(?:inf(?:inity)?|nan)$", re.IGNORECASE | re.ASCII)


def parse_spreadsheet_value(
    raw_value: object,
    *,
    limits: InputLimits | None = None,
) -> SpreadsheetValue | object:
    """Parse numbers, strings, numeric matrices, and cell arrays from spreadsheet text.

    The accepted text forms are the DesignOptPy spreadsheet literal grammar. A grammar specifies
    accepted text forms, such as numbers inside square brackets. This restricted grammar treats
    input as data. It never evaluates expressions or executes code.

    Parameters
    ----------
    raw_value : object
        Text, numeric scalar, Boolean, or NumPy array read from a cell.
    limits : InputLimits | None, optional
        Input limits for one cell. ``maximum_string_length`` bounds the characters of a text
        cell, ``maximum_literal_depth`` bounds the nested cell-array depth, and
        ``maximum_literal_elements`` bounds the scalar elements that the cell produces or
        holds. ``None`` uses ``InputLimits()``: 1,000,000 characters, depth 32, and 100,000
        elements.

    Returns
    -------
    object
        Existing numeric/Boolean/array values unchanged; parsed Booleans, floating-point
        scalars, quoted text, numeric matrices, or nested cell arrays; unrecognized plain
        text unchanged.

    Raises
    ------
    TypeError
        If the input or ``limits`` has an unsupported type.
    ValueError
        If a bracketed literal is malformed, has unequal row lengths, or contains
        unsupported elements, or exceeds a text, depth, or element limit.

    Notes
    -----
    The parser never calls ``eval``. Text is tested in this order, after surrounding white
    space is removed:

    - empty text gives ``""``;
    - ``true`` and ``false``, in any ASCII letter case, give Booleans;
    - an optionally signed decimal number with an optional ``e``, ``E``, ``d``, or ``D``
      exponent, or an optionally signed ``inf``, ``infinity``, or ``nan`` in any ASCII letter
      case, gives a ``float``;
    - text enclosed in matching single or double quotes gives the text inside, with each
      doubled quote reduced to one quote;
    - ``[...]`` gives a ``float64`` matrix, and ``[]`` gives shape ``(0, 0)``;
    - ``{...}`` gives a list of row lists, and ``{}`` gives an empty list;
    - any other text is returned unchanged, without the white-space removal.

    Tokens use only ASCII characters: the digits 0-9 and ASCII letter case. A token with other
    Unicode digits, such as Arabic-Indic digits, or with a letter that matches only under Unicode
    case folding, such as the dotless i, is ordinary text. DesignOptRs uses the same token rule,
    so one cell gives the same value in both readers.

    Numeric matrices use whitespace or commas between columns and semicolons between rows.
    Cell arrays use commas and semicolons at top-level nesting depth. The element limit counts
    scalar values, not containers or bytes held in memory. Empty nested containers therefore
    consume text/depth limits but no scalar-element allowance; these limits are not a
    peak-memory guarantee.
    """

    if limits is None:
        limits = InputLimits()
    elif not isinstance(limits, InputLimits):
        raise TypeError("limits must be InputLimits or None")
    state = [0]
    return _parse_spreadsheet_value(
        raw_value,
        depth=0,
        maximum_text_length=limits.maximum_string_length,
        maximum_nesting_depth=limits.maximum_literal_depth,
        maximum_elements=limits.maximum_literal_elements,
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
    if _ascii_lower(text) == "true":
        _consume_elements(state, 1, maximum_elements)
        return True
    if _ascii_lower(text) == "false":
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
    """Count parsed elements and reject a total above the shared limit.

    Parameters
    ----------
    state : list of int
        One shared accumulated element count, increased in place.
    count : int
        Number of scalar elements just parsed.
    maximum_elements : int
        Largest accepted total for the whole literal.

    Returns
    -------
    None
        The function updates ``state[0]`` in place. It raises after the update if the total
        exceeds the limit.

    Raises
    ------
    ValueError
        If the new total exceeds ``maximum_elements``.
    """
    state[0] += count
    if state[0] > maximum_elements:
        raise ValueError(f"spreadsheet literal contains more than {maximum_elements:,} elements")


def _ascii_lower(text: str) -> str | None:
    """Lowercase ASCII text for keyword comparison.

    Parameters
    ----------
    text : str
        Candidate keyword without surrounding white space.

    Returns
    -------
    str or None
        The text with ASCII letters lowercased, or None when the text holds a non-ASCII
        character. Non-ASCII text can match a keyword only under Unicode case folding, as
        "false" spelled with the long s (U+017F) folds to ``"false"``. The grammar rejects
        that match.
    """
    return text.lower() if text.isascii() else None


def _numeric_scalar(text: str) -> float | None:
    """Parse one numeric token: a decimal, exponent, infinity, or NaN text.

    Parameters
    ----------
    text : str
        Candidate token without surrounding white space.

    Returns
    -------
    float or None
        The parsed value, or None when the token is not numeric. A ``d`` or ``D`` exponent
        marker, as in Fortran-style ``1d3``, is read as ``e``.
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
    The function splits rows before columns and decodes each complete numeric token. Equal row
    widths permit direct rectangular array construction. It counts values before constructing
    the final array.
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
    """Check whether one pair of matching quotes encloses all of the text.

    Parameters
    ----------
    text : str
        Candidate text without surrounding white space.

    Returns
    -------
    bool
        True when the text starts and ends with the same single or double quote and every
        inner occurrence of that quote is doubled. A doubled quote represents one literal
        quote character.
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
