# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check non-executing spreadsheet literal parsing and field extraction.

The literal parser reads matrices, cells, Booleans, and quoted text as data and never executes
the text. Parser limits bound text length, nesting depth, and element counts.
"""

from __future__ import annotations

from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import InputLimits
from designoptpy.core.io import extract_fields, parse_spreadsheet_value


def test_safe_literal_grammar() -> None:
    """Check safe literal grammar.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Matrix separators, quoted apostrophes, Booleans, and nested cells define data only. The
    import-and-system string must be returned unchanged.

    Regression: Literal parsing must preserve supported data without executing unrecognized text.
    """
    assert_allclose(parse_spreadsheet_value("[1 2; 3,4]"), [[1, 2], [3, 4]])
    assert parse_spreadsheet_value("true") is True
    assert parse_spreadsheet_value("'it''s safe'") == "it's safe"
    cell = parse_spreadsheet_value("{'red', [1 2]; false, {3, 'x'}}")
    assert isinstance(cell, list)
    assert cell[0][0] == "red"
    assert_allclose(cell[0][1], [[1, 2]])
    malicious = "__import__('os').system('bad')"
    assert parse_spreadsheet_value(malicious) == malicious


def test_special_numeric_literals_preserve_unavailable_and_infinite_values() -> None:
    """Check special numeric literals preserve unavailable and infinite values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Case-insensitive numeric tokens map to their floating-point markers without changing matrix
    shape.

    Regression: Special numeric spellings must preserve signed infinity and NaN.
    """
    parsed = parse_spreadsheet_value("[Infinity,-iNfInItY,NaN;1,2,3]")
    assert isinstance(parsed, np.ndarray)
    assert_allclose(parsed, [[np.inf, -np.inf, np.nan], [1, 2, 3]], rtol=1e-12)


def test_number_tokens_use_ascii_digits_only() -> None:
    """Check that number and keyword tokens use only ASCII digits and ASCII letter case.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The Arabic-Indic digits one, zero, zero (U+0661, U+0660, U+0660) are Unicode digits but not
    ASCII digits. The dotless i (U+0131) and the long s (U+017F) match "inf" and "false" only
    under Unicode case folding. Each text is therefore ordinary text, as in DesignOptRs.

    Regression: The two readers parsed the same cell as a number and as text, and a dotless-i
    "inf" raised ``ValueError`` in DesignOptPy only.
    """
    for text in ("\u0661\u0660\u0660", "\u0131nf", "fal\u017fe"):
        assert parse_spreadsheet_value(text) == text
    assert parse_spreadsheet_value("INF") == np.inf
    assert parse_spreadsheet_value("FALSE") is False


@pytest.mark.parametrize(
    ("literal", "token"),
    [
        ("[1 2", "square brackets"),
        ("[1; 2 3]", "equal width"),
        ("{1,}", "elements"),
        ("{1;2,3}", "equal width"),
    ],
)
def test_malformed_literals_raise(literal: str, token: str) -> None:
    """Check malformed literals raise.

    Parameters
    ----------
    literal : str
        Literal source text for the stated grammar or resource-limit case.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Cases omit a closing bracket, use uneven row widths, or omit a cell element; none defines a
    rectangular literal.

    Regression: Malformed matrix and cell syntax must fail with an owned diagnostic.
    """
    with pytest.raises(ValueError, match=token):
        parse_spreadsheet_value(literal)


@pytest.mark.parametrize("literal", ["[1,,2]", "[,,,]", "[,1]", "[1,]", "[1, ,2]"])
def test_numeric_literals_reject_missing_comma_fields(literal: str) -> None:
    """Check numeric literals reject missing comma fields.

    Parameters
    ----------
    literal : str
        Literal source text for the stated grammar or resource-limit case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Consecutive, leading, trailing, and whitespace-only comma fields are malformed rather than
    implicit zeros.

    Regression: Missing comma-separated numeric fields must not be silently ignored.
    """
    with pytest.raises(ValueError, match="comma fields"):
        parse_spreadsheet_value(literal)


@pytest.mark.parametrize(
    ("literal", "input_limit", "token"),
    [
        ("12345", {"maximum_string_length": 4}, "characters"),
        ("{{{{1}}}}", {"maximum_literal_depth": 3}, "nesting"),
        ("[1 2; 3 4]", {"maximum_literal_elements": 3}, "elements"),
        ("{1, {2, 3}}", {"maximum_literal_elements": 2}, "elements"),
    ],
)
def test_literal_resource_limits_reject_oversized_literals(
    literal: str, input_limit: dict[str, int], token: str
) -> None:
    """Check literal resource limits reject oversized literals.

    Parameters
    ----------
    literal : str
        Literal source text for the stated grammar or resource-limit case.
    input_limit : dict[str, int]
        Resource-limit override that is smaller than the supplied literal requires.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each literal exceeds one declared resource limit. Nested cells count toward the same total
    element budget.

    Regression: Parser limits must reject excessive text, nesting, and element counts.
    """
    with pytest.raises(ValueError, match=token):
        parse_spreadsheet_value(literal, limits=InputLimits(**input_limit))


def test_field_extraction_combines_rename_prefix_and_nested_values() -> None:
    """Check field extraction combines rename prefix and nested values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The expected mapping keeps one renamed field, strips the matched prefix, and lifts the requested
    nested field.

    Regression: Field extraction must compose renaming, prefixes, and nested values.
    """
    source = {"keep": 1, "PREFIX_rate": 2, "nested": {"alpha": 3}}
    assert extract_fields(
        source,
        ["keep"],
        rename={"keep": "retained"},
        field_markers=["prefix_"],
        nested_fields=["NESTED"],
    ) == {"retained": 1, "rate": 2, "alpha": 3}


def test_field_extraction_copies_a_callable_default_without_calling_it() -> None:
    """Check field extraction copies a callable default without calling it.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Extraction treats defaults as data, including executable Python objects.

    Regression: A callable default must be copied by identity rather than invoked.
    """

    def callback() -> Never:
        """Raise if field extraction executes its callable default.

        No input arguments.

        Returns
        -------
        Never
            No value; always raises AssertionError.

        Notes
        -----
        A default is data and must retain callable identity without execution.
        """
        raise AssertionError("field extraction invoked supplied callback")

    result = extract_fields({}, ["callback"], defaults={"callback": callback})
    assert result["callback"] is callback


def test_field_missing_and_collision_policies_are_explicit() -> None:
    """Check field missing and collision policies are explicit.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Error policies raise; ignore omits absent fields, and overwrite keeps the later conflicting
    value.

    Regression: Missing fields and name collisions must follow the selected policy.
    """
    with pytest.raises(KeyError, match="absent"):
        extract_fields({}, ["absent"], missing="error")
    assert extract_fields({}, ["absent"], missing="ignore") == {}
    with pytest.raises(ValueError, match="collision"):
        extract_fields({"a": 1, "b": 2}, ["a", "b"], rename={"b": "a"})
    assert extract_fields(
        {"a": 1, "b": 2}, ["a", "b"], rename={"b": "a"}, collision="overwrite"
    ) == {"a": 2}
