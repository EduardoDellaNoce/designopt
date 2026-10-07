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
    np.testing.assert_allclose(parsed, [[np.inf, -np.inf, np.nan], [1, 2, 3]], rtol=1e-12)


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
        """Fail if extraction invokes a callable that must remain a borrowed field value."""
        raise AssertionError("field extraction invoked supplied callback")

    result = extract_fields({}, ["callback"], defaults={"callback": callback})
    assert result["callback"] is callback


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
    filename = tmp_path / "model.xlsx"
    try:
        sheet = workbook.active
        assert sheet is not None
        sheet.append([1, 10])
        sheet.append([2, 20])
        workbook.save(filename)
    finally:
        workbook.close()
    result = read_workbook_model_data(filename, has_header=False, quantity_columns=[1])
    np.testing.assert_allclose(result.design_samples, [[1], [2]], rtol=1e-12)
    np.testing.assert_allclose(result.measure_samples, [[10], [20]], rtol=1e-12)
    with pytest.raises(ValueError, match="rows"):
        read_workbook_model_data(
            filename, has_header=False, limits=WorkbookReadLimits(maximum_rows=1)
        )


def test_two_sheet_models_require_paired_rows(tmp_path: Path) -> None:
    """Unequal independent sheet rows cannot create an unpaired model."""
    workbook = openpyxl.Workbook()
    filename = tmp_path / "unpaired.xlsx"
    try:
        design = workbook.active
        assert design is not None
        design.append([1])
        design.append([2])
        workbook.create_sheet("Response").append([10])
        workbook.save(filename)
    finally:
        workbook.close()
    with pytest.raises(ValueError, match="row counts"):
        read_workbook_model_data(filename, has_header=False)
