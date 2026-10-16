"""Check non-executing spreadsheet literal parsing and field extraction.

The literal parser reads matrices, cells, Booleans, and quoted text as data and never executes
the text. Parser limits bound text length, nesting depth, and element counts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import InputLimits
from designopt.core.io import extract_fields, parse_spreadsheet_value


def test_safe_literal_grammar() -> None:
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
    parsed = parse_spreadsheet_value("[Infinity,-iNfInItY,NaN;1,2,3]")
    assert isinstance(parsed, np.ndarray)
    assert_allclose(parsed, [[np.inf, -np.inf, np.nan], [1, 2, 3]], rtol=1e-12)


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
    with pytest.raises(ValueError, match=token):
        parse_spreadsheet_value(literal)


@pytest.mark.parametrize("literal", ["[1,,2]", "[,,,]", "[,1]", "[1,]", "[1, ,2]"])
def test_numeric_literals_reject_missing_comma_fields(literal: str) -> None:
    with pytest.raises(ValueError, match="comma fields"):
        parse_spreadsheet_value(literal)


@pytest.mark.parametrize(
    ("literal", "keyword_limit", "input_limit", "token"),
    [
        ("12345", {"maximum_text_length": 4}, {"maximum_string_length": 4}, "characters"),
        ("{{{{1}}}}", {"maximum_nesting_depth": 3}, {"maximum_literal_depth": 3}, "nesting"),
        ("[1 2; 3 4]", {"maximum_elements": 3}, {"maximum_literal_elements": 3}, "elements"),
        ("{1, {2, 3}}", {"maximum_elements": 2}, {"maximum_literal_elements": 2}, "elements"),
    ],
)
@pytest.mark.parametrize("form", ["keyword", "input-limits"])
def test_literal_resource_limits_apply_in_both_accepted_forms(
    literal: str,
    keyword_limit: dict[str, int],
    input_limit: dict[str, int],
    token: str,
    form: str,
) -> None:
    options = keyword_limit if form == "keyword" else {"limits": InputLimits(**input_limit)}
    with pytest.raises(ValueError, match=token):
        parse_spreadsheet_value(literal, **options)


def test_field_extraction_combines_rename_prefix_and_nested_values() -> None:
    source = {"keep": 1, "PREFIX_rate": 2, "nested": {"alpha": 3}}
    assert extract_fields(
        source,
        ["keep"],
        rename={"keep": "retained"},
        field_markers=["prefix_"],
        nested_fields=["NESTED"],
    ) == {"retained": 1, "rate": 2, "alpha": 3}


def test_field_extraction_copies_a_callable_default_without_calling_it() -> None:
    def callback() -> int:
        raise AssertionError("field extraction invoked supplied callback")

    result = extract_fields({}, ["callback"], defaults={"callback": callback})
    assert result["callback"] is callback


def test_field_missing_and_collision_policies_are_explicit() -> None:
    with pytest.raises(KeyError, match="absent"):
        extract_fields({}, ["absent"], missing="error")
    assert extract_fields({}, ["absent"], missing="ignore") == {}
    with pytest.raises(ValueError, match="collision"):
        extract_fields({"a": 1, "b": 2}, ["a", "b"], rename={"b": "a"})
    assert extract_fields(
        {"a": 1, "b": 2}, ["a", "b"], rename={"b": "a"}, collision="overwrite"
    ) == {"a": 2}
