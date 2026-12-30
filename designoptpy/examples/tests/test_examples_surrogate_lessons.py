# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the surrogate model lessons against known references."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from examples.surrogate_models.surrogate_cross_validation_plots import TRUE_COEFFICIENTS
from examples.surrogate_models.surrogate_cross_validation_plots import (
    run as cross_validation_lesson,
)
from examples.surrogate_models.surrogate_formula_versus_network import run as formula_lesson
from examples.surrogate_models.surrogate_line_search_samplers import run as line_search_lesson
from examples.surrogate_models.surrogate_linear_model import run as linear_lesson
from examples.surrogate_models.surrogate_svm_classifier_views import run as svm_lesson
from examples.surrogate_models.surrogate_weighted_cross_validation import run as weighted_lesson
from examples.surrogate_models.surrogate_workbook_layouts import run as workbook_lesson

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
    """Both workbook layouts give the same data, and a header read as data flags only row 0."""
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
    # Headerless columns get the default names Column1, Column2, and so on.
    assert result.two_sheets.design_variable_names == ("Column1", "Column2", "Column3")
    assert result.two_sheets.measure_names == ("Column1", "Column2")

    # Read without a header, the header text becomes data row 0 and holds no number, so row 0 is
    # NaN.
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
    """The well-determined coefficient combinations of the collinear designs match the data law."""
    result = linear_lesson(results_folder=None)
    # The designs follow [i, 10 + i, 20 + i] plus noise, and the responses rise by 10 per step from
    # 100 and 300. Along that direction the model rises by b1 + b2 + b3 and passes [0, 10, 20] at c
    # + 10 b2 + 20 b3. Over 2000 seeds the slope sums had a standard deviation of 0.044 and the
    # shifted intercepts of 0.27.
    assert np.all(np.abs(result.slope_sums - 10.0) <= 0.3)
    assert np.all(np.abs(result.shifted_intercepts - np.array([100.0, 300.0])) <= 1.5)
    rmse = np.sqrt(np.mean((result.predictions - result.measures) ** 2, axis=0))
    # The response noise is uniform on [0, 1), so an RMSE of 1 or more means a wrong fit.
    assert np.all(rmse < 1.0)


def test_formula_lesson_shows_the_missing_cross_term() -> None:
    """The formula without cross term keeps a clear test error; the network learns the term."""
    result = formula_lesson(results_folder=None)
    # The residual (x1 - 1/2)(x2 - 1/2) is orthogonal to every additive function on the unit square,
    # so an additive formula has a population RMSE of at least 1/12. A 200-row test estimate lies
    # above 0.057 with a margin of five standard deviations.
    assert result.formula_rmse >= 0.05
    assert result.network_rmse < result.formula_rmse
    # The default formula is linear in its parameters, so its fit converges without a fallback.
    assert result.formula_model.used_fallback == (False,)


def test_weighted_lesson_scores_both_fits_on_identical_folds_and_weighting_lowers_mean_error() -> (
    None
):
    """Both fits use the same folds, and the weighted fit has the smaller mean error."""
    result = weighted_lesson(results_folder=None)
    # Row i belongs to the zero-based fold i mod 5.
    assert_array_equal(result.ordinary.fold_index, np.arange(60) % 5)
    assert_array_equal(result.weighted.fold_index, result.ordinary.fold_index)
    for fold_rmse in (result.ordinary_fold_rmse, result.weighted_fold_rmse):
        assert fold_rmse.shape == (5,)
        assert np.all(np.isfinite(fold_rmse)) and np.all(fold_rmse >= 0.0)
    # With inverse-variance weights, the Gauss-Markov theorem (Aitken form) makes the weighted
    # estimate the best linear unbiased one. Over the seeds 100 to 299 the weighted mean was always
    # smaller, with a smallest gap of 0.06.
    assert result.repeated_weighted_errors.mean() < result.repeated_ordinary_errors.mean()


def test_line_search_lesson_proposes_designs_on_and_inside_the_predicted_region() -> None:
    """The limit proposal lies on a limit, and the exploration proposal inside the region."""
    result = line_search_lesson(results_folder=None)
    # The quadratic surrogate is exact for y = x_1^2 + x_2. The limit sampler keeps endpoints within
    # the normalized cutoff 0.1 of a limit: 0.1 * (0.8 - 0.2) = 0.06.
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

    # 12 initial designs plus at most 1 + 1 + 2 proposals in the three rounds.
    assert 12 <= result.training.evaluated_rows <= 16
    for iteration in result.training.iterations:
        assert np.all(np.abs(iteration.selected_designs) <= 1.0)


@pytest.mark.usefixtures("load_svm")
def test_svm_lesson_fits_both_cases_and_saves_two_figures(tmp_path: Path) -> None:
    """Each reported accuracy is the training accuracy, and both views are saved."""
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
    """Five folds, fitted slopes near the true slopes, and the three saved views."""
    result = cross_validation_lesson(
        interpolation_points=21, results_folder=tmp_path, show_figures=False
    )
    cross_validation = result.cross_validation
    assert len(cross_validation.fold_metrics) == 5
    assert_array_equal(np.unique(cross_validation.fold_index), np.arange(5))
    coefficients = getattr(cross_validation.model, "coefficients", None)
    assert coefficients is not None
    # The slope standard errors are about 0.1 and 0.2; over the seeds 100 to 299 the largest slope
    # error was 0.69.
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
    """An invalid count raises an error that names it before the lesson writes anything."""
    with pytest.raises(error, match=keyword):
        lesson(**{keyword: value}, results_folder=tmp_path)
    assert list(tmp_path.iterdir()) == []
