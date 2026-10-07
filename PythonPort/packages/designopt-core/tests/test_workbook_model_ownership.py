"""Check workbook column selection, numeric conversion, and resource cleanup.

Small one- and two-sheet fixtures verify paired data and validation before workbook access.
A fixture supplies workbook data that sets up the controlled test conditions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
import unittest
from collections.abc import Iterable, Sequence
from types import ModuleType
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from designopt.core.io import WorkbookReadLimits, read_workbook_model_data


class _FakeWorkbook:
    """Expose controlled worksheets and record whether the reader closes its workbook."""

    def __init__(self, worksheets: Sequence[_FakeWorksheet]) -> None:
        """Retain controlled worksheets and begin with an open lifecycle."""
        self.worksheets = worksheets
        self.closed = False

    def close(self) -> None:
        """Record closure so success and failure paths can verify resource ownership."""
        self.closed = True


class _FakeWorksheet:
    """Yield manually supplied cell rows through the workbook reader's required interface."""

    def __init__(self, rows: Sequence[Sequence[object]]) -> None:
        """Retain controlled cell rows for later iteration."""
        self._rows = rows

    def iter_rows(self, *, values_only: bool) -> Iterable[Sequence[object]]:
        """Yield the controlled scalar rows and reject a request for styled cell objects."""
        if not values_only:
            raise AssertionError("the loader must request scalar values")
        return iter(self._rows)


def _openpyxl_module(workbook: _FakeWorkbook) -> ModuleType:
    """Supply an isolated OpenPyXL module whose loader exposes the controlled workbook."""
    module = ModuleType("openpyxl")

    def load_workbook(**options: object) -> _FakeWorkbook:
        """Accept read-only cached-value loading and return the controlled workbook."""
        if not options.get("read_only") or not options.get("data_only"):
            raise AssertionError("the loader must request read-only cached values")
        return workbook

    module.__dict__["load_workbook"] = load_workbook
    return module


class WorkbookDataTests(unittest.TestCase):
    """Check one- and two-sheet model loading and conversion of each selected column."""

    def test_one_sheet_uses_zero_based_quantity_columns(self) -> None:
        workbook = _FakeWorkbook(
            [_FakeWorksheet((("A", "B", "C"), (1, "3", True), (2, "bad", False)))]
        )
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}):
            data = read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=(1,))
        assert_allclose(data.design_samples, [[1.0, 1.0], [2.0, 0.0]])
        assert_allclose(data.measure_samples[0], [3.0])
        self.assertTrue(np.isnan(data.measure_samples[1, 0]))
        self.assertEqual(data.design_variable_names, ("A", "C"))
        self.assertEqual(data.measure_names, ("B",))
        self.assertTrue(workbook.closed)

    def test_two_sheets_are_design_then_measure(self) -> None:
        workbook = _FakeWorkbook(
            [
                _FakeWorksheet((("x", "y"), (1, 2), (3, 4))),
                _FakeWorksheet((("response",), (5,), (6,))),
            ]
        )
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}):
            data = read_workbook_model_data("unused.xlsx", has_header=True)
        assert_allclose(data.design_samples, [[1, 2], [3, 4]])
        assert_allclose(data.measure_samples, [[5], [6]])
        self.assertEqual(data.design_variable_names, ("x", "y"))
        self.assertEqual(data.measure_names, ("response",))

    def test_quantity_columns_preserve_requested_order(self) -> None:
        workbook = _FakeWorkbook([_FakeWorksheet((("A", "B", "C"), (1, 2, 3), (4, 5, 6)))])
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}):
            data = read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=(2, 0))
        assert_allclose(data.design_samples, [[2], [5]])
        assert_allclose(data.measure_samples, [[3, 1], [6, 4]])
        self.assertEqual(data.design_variable_names, ("B",))
        self.assertEqual(data.measure_names, ("C", "A"))

    def test_scalar_quantity_column_and_heterogeneous_cells_are_supported(self) -> None:
        """A scalar column selects one measure and conversion remains columnwise."""

        workbook = _FakeWorkbook(
            [_FakeWorksheet((("A", "B", "C"), (1, "3", True), (2, "bad", False)))]
        )
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}):
            data = read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=1)
        assert_allclose(data.design_samples, [[1.0, 1.0], [2.0, 0.0]])
        assert_allclose(data.measure_samples[0], [3.0])
        self.assertTrue(np.isnan(data.measure_samples[1, 0]))

    def test_quantity_validation_precedes_workbook_access(self) -> None:
        """Invalid selectors fail before attempting to open the workbook."""
        module = ModuleType("openpyxl")

        def forbidden_workbook(**options: object) -> object:
            """Raise if invalid measure-column selection still reaches the workbook reader."""
            raise AssertionError("invalid quantity selector reached workbook access")

        module.__dict__["load_workbook"] = forbidden_workbook
        with patch.dict(sys.modules, {"openpyxl": module}):
            for value in (-1, 1.5, np.nan, np.inf, 1 + 1j, "1", (1, 1)):
                with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                    read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=value)  # type: ignore[arg-type]

    def test_out_of_range_quantity_column_is_rejected_and_workbook_closed(self) -> None:
        """Workbook-dependent shape validation retains resource cleanup."""

        workbook = _FakeWorkbook([_FakeWorksheet((("A", "B"), (1, 2)))])
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}), self.assertRaises(ValueError):
            read_workbook_model_data("unused.xlsx", has_header=True, quantity_columns=2)
        self.assertTrue(workbook.closed)

    def test_three_sheets_are_rejected_and_closed(self) -> None:
        workbook = _FakeWorkbook([_FakeWorksheet(()) for _ in range(3)])
        module = _openpyxl_module(workbook)
        with patch.dict(sys.modules, {"openpyxl": module}), self.assertRaises(ValueError):
            read_workbook_model_data("unused.xlsx", has_header=True)
        self.assertTrue(workbook.closed)

    def test_workbook_resource_limits_bound_materialization(self) -> None:
        """Rows, columns, cells, and text are checked before large arrays are built."""

        workbook = _FakeWorkbook([_FakeWorksheet((("A",), (1,), (2,)))])
        module = _openpyxl_module(workbook)
        with (
            patch.dict(sys.modules, {"openpyxl": module}),
            self.assertRaisesRegex(ValueError, "maximum_rows"),
        ):
            read_workbook_model_data(
                "unused.xlsx",
                has_header=True,
                limits=WorkbookReadLimits(maximum_rows=2),
            )
        self.assertTrue(workbook.closed)

        text_workbook = _FakeWorkbook([_FakeWorksheet((("A",), ("12345",)))])
        module = _openpyxl_module(text_workbook)
        with (
            patch.dict(sys.modules, {"openpyxl": module}),
            self.assertRaisesRegex(ValueError, "maximum_cell_text_length"),
        ):
            read_workbook_model_data(
                "unused.xlsx",
                has_header=True,
                limits=WorkbookReadLimits(maximum_cell_text_length=4),
            )
        self.assertTrue(text_workbook.closed)
