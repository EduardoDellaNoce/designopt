"""Check spreadsheet literals, field extraction, and workbook model data.

Small controlled inputs verify numeric grammar, field policies, and paired design and measure
rows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pytest

from designopt.core.io import WorkbookReadLimits, parse_spreadsheet_value, read_workbook_model_data
from designopt.core.io.fields import extract_fields


@pytest.mark.parametrize("literal", ["[1,,2]", "[,,,]", "[,1]", "[1,]", "[1, ,2]"])
def test_numeric_literals_reject_missing_comma_fields(literal: str) -> None:
    """A comma denotes a supplied numeric field, never an omitted column."""
    with pytest.raises(ValueError, match="comma fields"):
        parse_spreadsheet_value(literal)


def test_special_numeric_literals_preserve_unavailable_and_infinite_values() -> None:
    """NaN remains unavailable while signed Infinity retains its sign."""
    parsed = parse_spreadsheet_value("[Infinity,-iNfInItY,NaN;1,2,3]")
    assert isinstance(parsed, np.ndarray)
    np.testing.assert_equal(parsed, [[np.inf, -np.inf, np.nan], [1, 2, 3]])


def test_field_extraction_combines_rename_prefix_and_nested_values() -> None:
    """Selections yield the hand-built output without invoking callables.

    A callable is a function or object that supports parentheses calls. Field extraction copies
    its reference as data; it must not invoke the callable while selecting fields.
    """
    source = {"keep": 1, "PREFIX_rate": 2, "nested": {"alpha": 3}}
    assert extract_fields(
        source,
        ["keep"],
        rename={"keep": "retained"},
        field_markers=["prefix_"],
        nested_fields=["NESTED"],
    ) == {"retained": 1, "rate": 2, "alpha": 3}

    def callback() -> int:
        return 42

    result = extract_fields({}, ["callback"], defaults={"callback": callback})
    assert callable(result["callback"])
    assert result["callback"]() == 42


def test_field_missing_and_collision_policies_are_explicit() -> None:
    """Unresolved fields and ambiguous destinations cannot silently disappear."""
    with pytest.raises(KeyError, match="absent"):
        extract_fields({}, ["absent"], missing="error")
    assert extract_fields({}, ["absent"], missing="ignore") == {}
    with pytest.raises(ValueError, match="collision"):
        extract_fields({"a": 1, "b": 2}, ["a", "b"], rename={"b": "a"})
    assert extract_fields(
        {"a": 1, "b": 2}, ["a", "b"], rename={"b": "a"}, collision="overwrite"
    ) == {"a": 2}


def test_headerless_workbook_retains_first_numeric_row(tmp_path: Path) -> None:
    """An explicit selection of data without a header row retains both paired samples."""
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append([1, 10])
    sheet.append([2, 20])
    filename = tmp_path / "model.xlsx"
    workbook.save(filename)
    workbook.close()
    result = read_workbook_model_data(filename, has_header=False, quantity_columns=[1])
    np.testing.assert_array_equal(result.design_samples, [[1], [2]])
    np.testing.assert_array_equal(result.measure_samples, [[10], [20]])
    with pytest.raises(ValueError, match="rows"):
        read_workbook_model_data(
            filename, has_header=False, limits=WorkbookReadLimits(maximum_rows=1)
        )


def test_two_sheet_models_require_paired_rows(tmp_path: Path) -> None:
    """Unequal independent sheet rows cannot create an unpaired model."""
    workbook = openpyxl.Workbook()
    design = workbook.active
    assert design is not None
    design.append([1])
    design.append([2])
    workbook.create_sheet("Response").append([10])
    filename = tmp_path / "unpaired.xlsx"
    workbook.save(filename)
    workbook.close()
    with pytest.raises(ValueError, match="row counts"):
        read_workbook_model_data(filename, has_header=False)
