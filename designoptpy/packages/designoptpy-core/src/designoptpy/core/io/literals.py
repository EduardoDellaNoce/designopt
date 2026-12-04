# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Parse the DesignOptPy spreadsheet literal grammar without executing code.

A spreadsheet cell holds text, but a configuration value can be a number, a matrix, or a list.
A grammar is the set of rules that decides which texts are accepted and what they mean. The
spreadsheet literal grammar is a restricted grammar: it describes data only. The parser never
calls ``eval`` and never evaluates an expression, so a cell cannot run code.

After surrounding white space is removed, a text is tested in this order:

- empty text gives ``""``;
- ``true`` and ``false``, in any ASCII letter case, give Booleans;
- an optionally signed decimal number with an optional ``e``, ``E``, ``d``, or ``D``
  exponent (``d`` is the Fortran exponent marker, as in ``1d3``), or an optionally signed
  ``inf``, ``infinity``, or ``nan`` in any ASCII letter case, gives a ``float``;
- text enclosed in matching single or double quotes gives the text inside, with each doubled
  quote reduced to one quote;
- ``[...]`` gives a ``float64`` matrix. White space or commas separate columns, and
  semicolons separate rows. ``[]`` gives shape ``(0, 0)``;
- ``{...}`` gives a cell array: a list of row lists whose entries can hold any value of the
  grammar, also another cell array. Commas separate columns and semicolons separate rows,
  only outside quotes and nested brackets. ``{}`` gives an empty list;
- any other text is returned unchanged, with its white space.

Matrix and cell-array rows must have equal lengths. Tokens use only ASCII characters: the
digits 0-9 and ASCII letter case. A token with other Unicode digits, such as Arabic-Indic
digits, or with a letter that matches only under Unicode case folding, such as the dotless i
or the long s, is ordinary text.

Text length, cell-array nesting depth, and the count of scalar elements bound the parsing work
(:class:`~designoptpy.core.InputLimits`). Nested values share one element count, so they
cannot each use a separate allowance. The element count does not count containers or bytes,
so empty nested containers use text and depth allowance only. The limits therefore bound the
work, but they are not a guarantee of peak memory.

Examples
--------
>>> parse_spreadsheet_value("[1, 2; 3 4]")
array([[1., 2.],
       [3., 4.]])
>>> parse_spreadsheet_value("{'a;b', TRUE; [], 1d3}")
[['a;b', True], [array([], shape=(0, 0), dtype=float64), 1000.0]]
>>> parse_spreadsheet_value("x + 1")
'x + 1'
"""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.input_limits import InputLimits

type SpreadsheetScalar = float | bool | str
type SpreadsheetValue = SpreadsheetScalar | NDArray[np.float64] | list[list[object]]

# Tokens use ASCII only. ``[0-9]`` excludes other Unicode digits, and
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
    """Parse one spreadsheet cell by the spreadsheet literal grammar of the module docstring.

    Parameters
    ----------
    raw_value : object
        Text, numeric scalar, Boolean, or NumPy array read from a cell.
    limits : InputLimits or None, default=None
        Limits for one cell: ``maximum_string_length`` bounds the characters of a text,
        ``maximum_literal_depth`` the cell-array nesting depth, and ``maximum_literal_elements``
        the scalar elements that the cell holds or produces. None uses ``InputLimits()``.

    Returns
    -------
    object
        A number, Boolean, or array input unchanged; for text, the parsed Boolean, ``float``,
        quoted text, ``float64`` matrix, or cell array, or unrecognized text unchanged.

    Raises
    ------
    TypeError
        If ``raw_value`` or ``limits`` has an unsupported type.
    ValueError
        If a bracketed literal is malformed, has rows of unequal length, or holds an
        unsupported element, or if a text, depth, or element limit is exceeded.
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
    """Parse one value at a cell-array ``depth``, adding its scalar elements to the shared count.

    ``state`` holds one mutable element count, shared by all recursive calls. The three
    ``maximum_*`` limits are validated and positive.

    Raises
    ------
    TypeError
        If ``raw_value`` has an unsupported type.
    ValueError
        If the syntax or the row lengths are invalid, or a limit is exceeded.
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
    """Add ``count`` to the shared element count ``state[0]`` and reject a total above the limit.

    Raises
    ------
    ValueError
        If the new total exceeds ``maximum_elements``. The count is already updated.
    """
    state[0] += count
    if state[0] > maximum_elements:
        raise ValueError(f"spreadsheet literal contains more than {maximum_elements:,} elements")


def _ascii_lower(text: str) -> str | None:
    """Lowercase ASCII text for keyword comparison, or return None for non-ASCII text.

    Non-ASCII text can match a keyword only under Unicode case folding: ``"false"`` spelled
    with the long s (U+017F) folds to ``"false"``. The grammar rejects that match.
    """
    return text.lower() if text.isascii() else None


def _numeric_scalar(text: str) -> float | None:
    """Parse one numeric token, reading ``d`` or ``D`` as ``e``; return None for another token."""
    if not (_NUMBER_PATTERN.fullmatch(text) or _SPECIAL_PATTERN.fullmatch(text)):
        return None
    return float(re.sub("[dD]", "e", text))


def _numeric_array(
    contents: str,
    state: list[int],
    maximum_elements: int,
) -> NDArray[np.float64]:
    """Parse the contents of ``[...]`` into a row-major ``float64`` matrix.

    Empty contents give shape ``(0, 0)``. The function counts each row against the element limit
    before it builds the matrix.

    Raises
    ------
    ValueError
        If a field is empty or not numeric, rows have unequal lengths, or the element limit is
        exceeded.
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
    """Parse the contents of ``{...}`` into rectangular rows; each entry is parsed at ``depth + 1``.

    Raises
    ------
    ValueError
        If an entry is empty, delimiters do not balance, rows have unequal lengths, or a limit
        is exceeded.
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
    """Split text at ``separator`` only outside quoted strings and nested brackets.

    A separator inside a quote or a nested bracket belongs to that entry. A doubled quote is one
    literal quote. Empty slices stay in the result, so that the caller can reject them.

    Raises
    ------
    ValueError
        If quotes, square brackets, or curly braces do not balance.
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
    """Return whether one pair of matching quotes encloses the whole text.

    True requires the same single or double quote at both ends and every inner occurrence of
    that quote doubled.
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
