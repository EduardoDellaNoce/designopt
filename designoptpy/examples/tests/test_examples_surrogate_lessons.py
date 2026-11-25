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

from examples.simple_examples.surrogate_formula_versus_network import run as formula_lesson
from examples.simple_examples.surrogate_linear_model import run as linear_lesson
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


def test_linear_lesson_determines_the_slope_sum_of_collinear_designs() -> None:
    """The well-determined coefficient combinations of the collinear designs match the data law.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The designs follow ``[i, 10 + i, 20 + i]`` plus noise of size 0.1, and the responses rise
    by 10 per step of ``i`` from 100 and 300. Along that common direction the affine model
    rises by the slope sum ``b1 + b2 + b3`` and passes ``[0, 10, 20]`` at the shifted intercept
    ``c + 10 b2 + 20 b3``. Over 2000 seeds the slope sums had a standard deviation of 0.044
    (largest deviation 0.19) and the shifted intercepts of 0.27, so the bounds 0.3 and 1.5
    have margin. The response noise is uniform on ``[0, 1)``, so a residual RMSE of 1 or more
    would mean a wrong fit.

    Regression: a lesson whose data no longer follow the documented law, or whose combinations
    are computed from the wrong coefficient rows.
    """
    result = linear_lesson(results_folder=None)
    assert np.all(np.abs(result.slope_sums - 10.0) <= 0.3)
    assert np.all(np.abs(result.shifted_intercepts - np.array([100.0, 300.0])) <= 1.5)
    rmse = np.sqrt(np.mean((result.predictions - result.measures) ** 2, axis=0))
    assert np.all(rmse < 1.0)


def test_formula_lesson_shows_the_missing_cross_term() -> None:
    """The formula without cross term keeps a clear test error; the network learns the term.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The residual ``(x1 - 1/2)(x2 - 1/2)`` is orthogonal to every additive function on the
    unit square, so no formula without interaction has a population RMSE below
    ``1/12 = 0.0833``. A 200-row test estimate lies above 0.057 with a margin of five standard
    deviations, so the bound 0.05 has margin. The cascade-forward network can represent the
    cross term, so its test RMSE is smaller. The default formula is linear in its parameters,
    so its fit converges and uses no fallback.

    Regression: a lesson whose formula silently gains an interaction term or whose network no
    longer learns the cross term.
    """
    result = formula_lesson(results_folder=None)
    assert result.formula_rmse >= 0.05
    assert result.network_rmse < result.formula_rmse
    assert result.formula_model.used_fallback == (False,)
