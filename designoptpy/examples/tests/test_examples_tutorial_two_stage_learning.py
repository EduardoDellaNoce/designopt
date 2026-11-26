# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the two-stage hollow-sphere lesson of tutorial 03: validation, refit, and figures.

The calls use small budgets: few iterations, 20 candidates per acquisition, and few
validation designs. They pass ``results_folder=None`` or a temporary folder and
``show_figures=False``, so no window opens.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.tutorials.tutorial_03_surrogate_model import run as two_stage_lesson

PNG_SIGNATURE = b"\x89PNG"


def _sorted_rows(designs: FloatArray) -> FloatArray:
    """Return the rows of a design matrix in lexicographic order.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, n_dimensions)
        Designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples, n_dimensions)
        The same rows, sorted by the first column, then the second, and so on. Repeated rows
        stay repeated, so two matrices compare equal only with the same row multiset.
    """
    return designs[np.lexsort(designs.T[::-1])]


def test_two_stage_lesson_validation_matches_its_predictions() -> None:
    """The stored labels, masks, and rates of one validation design follow its predictions.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    One validation design is either truly good or truly bad, so one class is empty: its
    conditional rate is unavailable (NaN), and the other rate equals the error indicator.
    The true label is ``2 <= |x| <= 5``, and the predicted label applies the same rule to
    the predicted mean of each model. The first-stage record must hold the prediction of
    the first-stage model for the same design.

    Regression: stored labels, masks, or rates that diverge from the predictions; a measured
    zero for an empty class; a first-stage record of another model or other designs.
    """
    result = two_stage_lesson(
        iterations=1,
        candidate_count=20,
        validation_sample_count=1,
        results_folder=None,
        show_figures=False,
    )
    for record, model in (
        (result.validation, result.model),
        (result.first_stage_validation, result.first_stage_model),
    ):
        design = record.designs
        assert design.shape == (1, 3)
        assert_array_equal(design, result.validation.designs)
        distance = float(np.linalg.norm(design[0]))
        prediction = float(model.predict(design).mean[0, 0])
        assert_allclose(record.true_measure, [distance], rtol=1e-15)
        assert_allclose(record.predicted_measure, [prediction], rtol=1e-15)
        truly_good = 2.0 <= distance <= 5.0
        predicted_good = 2.0 <= prediction <= 5.0
        assert record.true_label.tolist() == [truly_good]
        assert record.predicted_label.tolist() == [predicted_good]
        assert record.false_positive.tolist() == [predicted_good and not truly_good]
        assert record.false_negative.tolist() == [truly_good and not predicted_good]
        wrong = float(truly_good != predicted_good)
        assert record.sample_count == 1
        assert record.error_rate == wrong
        empty, filled = (
            (record.false_positive_rate, record.false_negative_rate)
            if truly_good
            else (record.false_negative_rate, record.false_positive_rate)
        )
        assert np.isnan(empty)
        assert filled == wrong


def test_boundary_refit_keeps_the_designs_nearest_the_limits() -> None:
    """The refit selects the band, widened to at least 20 nearest designs, and stage 2 adds to it.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Ten iterations give ``10 + 10 + 10 // 3 = 23`` first-stage designs. The absolute deficit
    of a design is ``a = min(|d - 2|, |d - 5|) / 3``. The refit selects every design with
    ``a <= 0.1`` and, when fewer lie there, the ``min(20, 23)`` designs with the smallest
    ``a``. Stage 2 resumes from the refitted model, so the final model fits the selected
    first-stage designs and the designs that stage 2 evaluated, and nothing else.

    Regression: a refit of far designs, fewer than 20 refit designs, excluded designs kept in
    the final fit, or a wrong total.
    """
    result = two_stage_lesson(
        iterations=10,
        candidate_count=20,
        validation_sample_count=1,
        results_folder=None,
        show_figures=False,
    )
    first, second = result.training
    selection = result.boundary_refit
    assert selection is not None
    distance = first.measures[:, 0]
    assert distance.shape == (23,)
    absolute = np.minimum(np.abs(distance - 2.0), np.abs(distance - 5.0)) / 3.0
    in_band = int(np.count_nonzero(absolute <= 0.1))
    assert selection.design_count == max(in_band, min(20, 23))
    assert selection.is_widened == (in_band < 20)
    assert selection.largest_deficit is not None
    assert_allclose(selection.largest_deficit, np.max(absolute[selection.is_selected]), atol=1e-12)
    if not np.all(selection.is_selected):
        assert np.max(absolute[selection.is_selected]) <= np.min(absolute[~selection.is_selected])
    evaluated = np.vstack([iteration.selected_designs for iteration in second.iterations])
    assert evaluated.shape[0] == second.evaluated_rows
    expected_rows = np.vstack((first.design_samples[selection.is_selected], evaluated))
    assert_array_equal(_sorted_rows(second.design_samples), _sorted_rows(expected_rows))
    assert result.evaluation_count == 23 + second.evaluated_rows


def test_one_stage_lesson_without_a_band_saves_both_figures(tmp_path: Path) -> None:
    """Without a band the lesson runs one stage and saves both figures and its results file.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two iterations evaluate ``10 + 2 + 2 // 3 = 12`` designs. Without a refit, the final
    model is the first-stage model, and its validation record is the first-stage record.
    ``Results.json`` holds the same evaluation count and no refit selection.

    Regression: a second stage without a band, a wrong evaluation count, missing figures, or
    a missing or disagreeing ``Results.json``.
    """
    result = two_stage_lesson(
        boundary_band=None,
        iterations=2,
        candidate_count=20,
        validation_sample_count=50,
        results_folder=tmp_path,
        show_figures=False,
    )
    assert result.boundary_refit is None
    assert len(result.training) == 1
    assert result.model is result.first_stage_model
    assert result.first_stage_validation is result.validation
    assert result.evaluation_count == result.training[0].evaluated_rows == 12
    for name in ("training_data.png", "incorrect_predictions.png"):
        (figure_path,) = tmp_path.rglob(name)
        assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    (results_path,) = tmp_path.rglob(RUN_RESULTS_FILE)
    document = read_run_results(results_path)
    assert document["run_name"] == "tutorial_03_surrogate_model"
    results = document["results"]
    assert isinstance(results, dict)
    assert results["evaluation_count"] == 12
    assert results["boundary_refit"] is None
