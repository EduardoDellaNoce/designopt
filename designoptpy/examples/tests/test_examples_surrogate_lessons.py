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

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from examples.simple_examples.surrogate_cross_validation_plots import TRUE_COEFFICIENTS
from examples.simple_examples.surrogate_cross_validation_plots import (
    run as cross_validation_lesson,
)
from examples.simple_examples.surrogate_formula_versus_network import run as formula_lesson
from examples.simple_examples.surrogate_line_search_samplers import run as line_search_lesson
from examples.simple_examples.surrogate_linear_model import run as linear_lesson
from examples.simple_examples.surrogate_svm_classifier_views import run as svm_lesson
from examples.simple_examples.surrogate_weighted_cross_validation import run as weighted_lesson
from examples.simple_examples.surrogate_workbook_layouts import run as workbook_lesson

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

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


def test_weighted_lesson_scores_both_fits_on_identical_folds_and_weighting_lowers_mean_error() -> (
    None
):
    """Both runs hold out the same rows, and the weighted fit is closer on average.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Row ``i`` belongs to fold ``(i mod 5) + 1``, so the zero-based fold index of both records
    is ``i mod 5``. With inverse-variance weights, the weighted least-squares estimate has the
    smallest variance among linear unbiased estimates (the Gauss-Markov theorem in the form of
    Aitken), so its mean coefficient error over 100 data sets is smaller. In 200 studies of
    100 data sets each (seeds 100 to 299), the weighted mean was always smaller, with a
    smallest gap of 0.06.

    Regression: a lesson that scores the two fits on different folds or with different
    validation weights, or that no longer applies the training weights.
    """
    result = weighted_lesson(results_folder=None)
    assert_array_equal(result.ordinary.fold_index, np.arange(60) % 5)
    assert_array_equal(result.weighted.fold_index, result.ordinary.fold_index)
    for fold_rmse in (result.ordinary_fold_rmse, result.weighted_fold_rmse):
        assert fold_rmse.shape == (5,)
        assert np.all(np.isfinite(fold_rmse)) and np.all(fold_rmse >= 0.0)
    assert result.repeated_weighted_errors.mean() < result.repeated_ordinary_errors.mean()


def test_line_search_lesson_proposes_designs_on_and_inside_the_predicted_region() -> None:
    """The limit proposal lies on a limit, and the exploration proposal inside the region.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The quadratic surrogate is exact for ``y = x_1^2 + x_2``, so predicted and true responses
    agree. The limit sampler keeps endpoints within the largest normalized cutoff 0.1 of a
    limit: within ``0.1 * (0.8 - 0.2) = 0.06`` of 0.2 or 0.8. The exploration sampler picks a
    chord point inside ``[0.2, 0.8]``. The top-down run evaluates 12 initial designs and at
    most ``1 + 1 + 2`` proposals in its three rounds, all inside the design space.

    Regression: a lesson whose samplers propose designs off the predicted boundary or outside
    the predicted region, or whose top-down run ignores the configured line-search sampler.
    """
    result = line_search_lesson(results_folder=None)
    limit = result.limit_proposal.designs
    assert limit.shape == (1, 2)
    assert np.all(np.abs(limit) <= 1.0)
    limit_response = limit[0, 0] ** 2 + limit[0, 1]
    assert min(abs(limit_response - 0.2), abs(limit_response - 0.8)) <= 0.06

    exploration = result.exploration_proposal
    assert exploration.designs.shape == (1, 2)
    exploration_response = exploration.designs[0, 0] ** 2 + exploration.designs[0, 1]
    assert 0.2 <= exploration_response <= 0.8
    assert exploration.is_in_requested_region is not None
    assert exploration.is_in_requested_region.tolist() == [True]
    assert exploration.used_region_fallback is False

    assert 12 <= result.training.evaluated_rows <= 16
    for iteration in result.training.iterations:
        assert np.all(np.abs(iteration.selected_designs) <= 1.0)


def test_svm_lesson_fits_both_cases_and_saves_two_figures(tmp_path: Path) -> None:
    """Each reported accuracy is the training accuracy, and both views are saved.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the figures.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Training accuracy is the fraction of training designs whose predicted label equals the
    true label, so it lies in ``[0, 1]``. A two-class SVM fitted to both classes has at least
    one support vector.

    Regression: a lesson that loses a figure or reports an accuracy that is not the training
    accuracy.
    """
    result = svm_lesson(results_folder=tmp_path, show_figures=False)
    for model, designs, labels, accuracy in (
        (result.model_2d, result.designs_2d, result.labels_2d, result.accuracy_2d),
        (result.model_3d, result.designs_3d, result.labels_3d, result.accuracy_3d),
    ):
        assert accuracy == float(np.mean(model.predict(designs).labels == labels))
        assert 0.0 <= accuracy <= 1.0
        assert model.support_vectors_.shape[0] >= 1
    for stem in ("svm_classifier_2d", "svm_classifier_3d"):
        (figure_path,) = tmp_path.glob(f"surrogate_svm_classifier_views/*/{stem}.png")
        assert figure_path.read_bytes().startswith(_PNG_SIGNATURE)


def test_cross_validation_lesson_recovers_affine_slopes_and_saves_three_figures(
    tmp_path: Path,
) -> None:
    """Five folds, fitted slopes near the true slopes, and the three saved views.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the figures.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The slope standard error of the affine fit to 100 noisy rows is about 0.1 for ``f_1`` and
    0.2 for ``f_2``. Over the seeds 100 to 299 the largest slope error was 0.69, so the bound
    1.0 has margin. ``interpolation_points=21`` only coarsens the section lines.

    Regression: a lesson that loses one of its three views or fits the wrong data model.
    """
    result = cross_validation_lesson(
        interpolation_points=21, results_folder=tmp_path, show_figures=False
    )
    cross_validation = result.cross_validation
    assert len(cross_validation.fold_metrics) == 5
    assert_array_equal(np.unique(cross_validation.fold_index), np.arange(5))
    coefficients = getattr(cross_validation.model, "coefficients", None)
    assert coefficients is not None
    assert np.all(np.abs(coefficients[1:] - TRUE_COEFFICIENTS[1:]) <= 1.0)
    for stem in ("data_scatter", "cross_validation_predictions", "model_sections"):
        (figure_path,) = tmp_path.glob(f"surrogate_cross_validation_plots/*/{stem}.png")
        assert figure_path.read_bytes().startswith(_PNG_SIGNATURE)


@pytest.mark.parametrize(
    ("lesson", "keyword", "value", "error"),
    [
        pytest.param(line_search_lesson, "ray_count", 0, ValueError, id="line-search-rays"),
        pytest.param(
            cross_validation_lesson, "number_samples", 9, ValueError, id="cross-validation-samples"
        ),
        pytest.param(
            cross_validation_lesson,
            "interpolation_points",
            1,
            ValueError,
            id="cross-validation-points",
        ),
        pytest.param(weighted_lesson, "repetitions", -1, ValueError, id="weighted-repetitions"),
        pytest.param(formula_lesson, "hidden_units", 0, ValueError, id="formula-hidden-units"),
        pytest.param(svm_lesson, "number_samples", 19, ValueError, id="svm-samples"),
        pytest.param(svm_lesson, "number_samples", True, TypeError, id="svm-boolean-samples"),
    ],
)
def test_surrogate_lessons_reject_invalid_counts_before_creating_a_run_folder(
    lesson: Callable[..., object],
    keyword: str,
    value: int | bool,
    error: type[Exception],
    tmp_path: Path,
) -> None:
    """An invalid count raises before the lesson writes anything.

    Parameters
    ----------
    lesson : callable
        The ``run`` function of one lesson.
    keyword : str
        Count keyword of that lesson.
    value : int or bool
        A value outside the domain of the keyword, or a Boolean, which is not an integer.
    error : type of Exception
        Expected exception: ``ValueError`` for a value outside the domain and ``TypeError``
        for a wrong type.
    tmp_path : Path
        Pytest temporary folder passed as the parent of the run folder; it must stay empty.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each lesson checks its keywords before it opens the run folder, so a rejected call leaves
    no timestamped folder behind and starts no fit. The error message names the keyword.

    Regression: a lesson that starts work or writes a run folder before it rejects an invalid
    input.
    """
    with pytest.raises(error, match=keyword):
        lesson(**{keyword: value}, results_folder=tmp_path)
    assert list(tmp_path.iterdir()) == []
