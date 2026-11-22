# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the surrogate model lessons of ``simple_examples``.

Each lesson teaches one surrogate method on a small problem with a known reference: exact
workbook contents, a true data law, or an analytic bound. The tests compare the returned
records with these references, or check invariants where the lesson draws random data.

Lessons without a figure pass ``results_folder=None`` and write no file. Lessons with figures
record their run in a temporary folder and pass ``show_figures=False``: the figures are saved
there as Portable Network Graphics (PNG) files and closed, and no window opens.
"""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_array_equal

from examples.simple_examples.surrogate_workbook_layouts import run as workbook_lesson

_DESIGNS = np.array(
    [[1.0, 6.0, 11.0], [2.0, 7.0, 12.0], [3.0, 8.0, 13.0], [4.0, 9.0, 14.0], [5.0, 10.0, 15.0]]
)
_MEASURES = np.array(
    [[100.0, 201.0], [101.0, 202.0], [102.0, 203.0], [103.0, 204.0], [104.0, 205.0]]
)


def test_workbook_lesson_reads_equal_data_from_both_layouts_and_flags_a_header_read_as_data() -> (
    None
):
    """The three workbook reads give the documented matrices, names, and row diagnostics.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Both bundled workbooks hold the same five observations, so the one-sheet read (header row,
    measures in the zero-based columns 3 and 4) and the two-sheet read (no header) give equal
    matrices; only the names differ, because headerless columns get the default names
    ``Column1, Column2, ...``. Read with ``has_header=False``, the header text of the
    one-sheet file becomes data row 0 and holds no number, so row 0 is NaN in every column and
    is the only invalid row. The same three cases form the reference vector file
    ``G155-model-data-workbook-layouts.json``.

    Regression: a bundled workbook or a lesson read that no longer gives the documented data,
    names, or diagnostics.
    """
    result = workbook_lesson(results_folder=None)
    for clean in (result.one_sheet, result.two_sheets):
        assert_array_equal(clean.design_samples, _DESIGNS)
        assert_array_equal(clean.measure_samples, _MEASURES)
        assert clean.invalid_design_rows.tolist() == []
        assert clean.invalid_measure_rows.tolist() == []
        assert clean.complete_rows.tolist() == [0, 1, 2, 3, 4]
        assert [rows.tolist() for rows in clean.invalid_design_rows_by_column] == [[], [], []]
        assert [rows.tolist() for rows in clean.invalid_measure_rows_by_column] == [[], []]
    assert result.one_sheet.design_variable_names == ("DV1", "DV2", "DV3")
    assert result.one_sheet.measure_names == ("QOI1", "QOI2")
    assert result.two_sheets.design_variable_names == ("Column1", "Column2", "Column3")
    assert result.two_sheets.measure_names == ("Column1", "Column2")

    shifted = result.header_read_as_data
    assert shifted.design_samples.shape == (6, 3)
    assert shifted.measure_samples.shape == (6, 2)
    assert np.isnan(shifted.design_samples[0]).all()
    assert np.isnan(shifted.measure_samples[0]).all()
    assert_array_equal(shifted.design_samples[1:], _DESIGNS)
    assert_array_equal(shifted.measure_samples[1:], _MEASURES)
    assert shifted.design_variable_names == ("Column1", "Column2", "Column3")
    assert shifted.measure_names == ("Column4", "Column5")
    assert shifted.invalid_design_rows.tolist() == [0]
    assert shifted.invalid_measure_rows.tolist() == [0]
    assert shifted.complete_rows.tolist() == [1, 2, 3, 4, 5]
    assert [rows.tolist() for rows in shifted.invalid_design_rows_by_column] == [[0], [0], [0]]
    assert [rows.tolist() for rows in shifted.invalid_measure_rows_by_column] == [[0], [0]]
