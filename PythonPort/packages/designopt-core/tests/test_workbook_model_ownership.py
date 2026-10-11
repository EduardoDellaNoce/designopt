"""Check workbook column selection, numeric conversion, and resource cleanup.

Tiny real workbooks verify paired data and sheet-count validation. An explicit loader supplies
controlled workbook resources so lifecycle tests can observe closure after success or failure.
A fixture supplies workbook data that sets up the controlled test conditions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

from designopt.core.io import WorkbookReadLimits, read_workbook_model_data


def _write_workbook(path: Path, sheets: Sequence[Sequence[Sequence[object]]]) -> None:
    """Write small real worksheets and close the fixture's workbook after saving."""

    from openpyxl import Workbook

    workbook = Workbook()
    try:
        for index, rows in enumerate(sheets):
            worksheet = workbook.worksheets[0] if index == 0 else workbook.create_sheet()
            for row in rows:
                worksheet.append(tuple(row))
        workbook.save(path)
    finally:
        workbook.close()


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
    """Yield controlled rows as values or cells without restricting the loading mechanism."""

    def __init__(self, rows: Sequence[Sequence[object]]) -> None:
        """Retain controlled cell rows for later iteration."""
        self._rows = rows

    def iter_rows(self, *, values_only: bool, **_: object) -> Iterable[Sequence[object]]:
        """Yield rows in either supported OpenPyXL form."""
        if values_only:
            return iter(self._rows)
        return (tuple(SimpleNamespace(value=value) for value in row) for row in self._rows)


def _workbook_loader(workbook: _FakeWorkbook) -> Callable[..., _FakeWorkbook]:
    """Supply the workbook resource that a lifecycle test needs to observe."""

    def load_workbook(**_: object) -> _FakeWorkbook:
        """Return the controlled workbook without constraining loader options."""
        return workbook

    return load_workbook


class WorkbookDataTests(unittest.TestCase):
    """Check real workbook values and explicit workbook closure."""

    def setUp(self) -> None:
        """Give each test a private workbook directory with guaranteed cleanup."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "model.xlsx"

    def test_one_sheet_uses_zero_based_quantity_columns(self) -> None:
        """Column one becomes the measure; the other columns remain design variables."""
        _write_workbook(self.path, [(("A", "B", "C"), (1, "3", True), (2, "bad", False))])
        data = read_workbook_model_data(self.path, has_header=True, quantity_columns=(1,))
        assert_allclose(data.design_samples, [[1.0, 1.0], [2.0, 0.0]])
        assert_allclose(data.measure_samples[0], [3.0])
        self.assertTrue(np.isnan(data.measure_samples[1, 0]))
        self.assertEqual(data.design_variable_names, ("A", "C"))
        self.assertEqual(data.measure_names, ("B",))

    def test_two_sheets_are_design_then_measure(self) -> None:
        """Sheet order pairs each design row with its corresponding measure row."""
        _write_workbook(
            self.path,
            [
                (("x", "y"), (1, 2), (3, 4)),
                (("response",), (5,), (6,)),
            ],
        )
        data = read_workbook_model_data(self.path, has_header=True)
        assert_allclose(data.design_samples, [[1, 2], [3, 4]])
        assert_allclose(data.measure_samples, [[5], [6]])
        self.assertEqual(data.design_variable_names, ("x", "y"))
        self.assertEqual(data.measure_names, ("response",))

    def test_quantity_columns_preserve_requested_order(self) -> None:
        """Selected measure columns retain caller order, including their names."""
        _write_workbook(self.path, [(("A", "B", "C"), (1, 2, 3), (4, 5, 6))])
        data = read_workbook_model_data(self.path, has_header=True, quantity_columns=(2, 0))
        assert_allclose(data.design_samples, [[2], [5]])
        assert_allclose(data.measure_samples, [[3, 1], [6, 4]])
        self.assertEqual(data.design_variable_names, ("B",))
        self.assertEqual(data.measure_names, ("C", "A"))

    def test_scalar_quantity_column_and_heterogeneous_cells_are_supported(self) -> None:
        """A scalar column selects one measure and conversion remains columnwise."""
        _write_workbook(self.path, [(("A", "B", "C"), (1, "3", True), (2, "bad", False))])
        data = read_workbook_model_data(self.path, has_header=True, quantity_columns=1)
        assert_allclose(data.design_samples, [[1.0, 1.0], [2.0, 0.0]])
        assert_allclose(data.measure_samples[0], [3.0])
        self.assertTrue(np.isnan(data.measure_samples[1, 0]))

    def test_quantity_validation_precedes_workbook_access(self) -> None:
        """Invalid selectors identify quantity_columns before opening a nonexistent file."""
        for value, error_type in (
            (-1, ValueError),
            (1.5, TypeError),
            (np.nan, TypeError),
            (np.inf, TypeError),
            (1 + 1j, TypeError),
            ("1", TypeError),
            ((1, 1), ValueError),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(error_type, "quantity_columns"):
                read_workbook_model_data(self.path, has_header=True, quantity_columns=value)  # type: ignore[arg-type]

    def test_out_of_range_quantity_column_is_rejected(self) -> None:
        """A valid integer selector must also fit the workbook's column extent."""
        _write_workbook(self.path, [(("A", "B"), (1, 2))])
        with self.assertRaisesRegex(ValueError, "quantity_columns"):
            read_workbook_model_data(self.path, has_header=True, quantity_columns=2)

    def test_three_real_sheets_are_rejected(self) -> None:
        """Only one-sheet and two-sheet model layouts have defined pairing rules."""
        _write_workbook(self.path, [((1,),), ((2,),), ((3,),)])
        with self.assertRaisesRegex(ValueError, "sheets"):
            read_workbook_model_data(self.path, has_header=False)

    def test_reader_closes_workbook_after_success(self) -> None:
        """A returned numeric result does not retain the loader's workbook resource."""
        workbook = _FakeWorkbook([_FakeWorksheet((("x",), (2,)))])
        data = read_workbook_model_data(
            self.path, has_header=True, workbook_loader=_workbook_loader(workbook)
        )
        assert_allclose(data.design_samples, [[2]])
        self.assertTrue(workbook.closed)

    def test_reader_closes_workbook_after_validation_failure(self) -> None:
        """Shape, layout, and resource failures release the loaded workbook."""
        cases = (
            (
                _FakeWorkbook([_FakeWorksheet((("A", "B"), (1, 2)))]),
                {"quantity_columns": 2},
                "quantity_columns",
            ),
            (_FakeWorkbook([_FakeWorksheet(()) for _ in range(3)]), {}, "sheets"),
            (
                _FakeWorkbook(
                    [_FakeWorksheet((("x",), (1,), (2,))), _FakeWorksheet((("y",), (3,)))]
                ),
                {},
                "row counts",
            ),
            (
                _FakeWorkbook([_FakeWorksheet((("A",), (1,), (2,)))]),
                {"limits": WorkbookReadLimits(maximum_rows=2)},
                "maximum_rows",
            ),
            (
                _FakeWorkbook([_FakeWorksheet((("A",), ("12345",)))]),
                {"limits": WorkbookReadLimits(maximum_cell_text_length=4)},
                "maximum_cell_text_length",
            ),
        )
        for workbook, options, token in cases:
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, token):
                read_workbook_model_data(
                    self.path,
                    has_header=True,
                    workbook_loader=_workbook_loader(workbook),
                    **options,
                )
            self.assertTrue(workbook.closed)

    def test_noncallable_loader_is_rejected_before_workbook_access(self) -> None:
        """Reject an unusable loader before opening a nonexistent workbook path."""
        with self.assertRaisesRegex(TypeError, "workbook_loader"):
            read_workbook_model_data(
                self.path,
                has_header=True,
                workbook_loader=3,  # type: ignore[arg-type]
            )
