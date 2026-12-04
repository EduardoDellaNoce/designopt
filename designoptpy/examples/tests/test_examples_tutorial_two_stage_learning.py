# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the two-stage hollow-sphere lesson of tutorial 03: validation, refit, and figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.tutorials.tutorial_03_surrogate_model import run as two_stage_lesson

PNG_SIGNATURE = b"\x89PNG"


def _sorted_rows(designs: FloatArray) -> FloatArray:
    """Return the rows of a design matrix in lexicographic order, repeated rows kept."""
    return designs[np.lexsort(designs.T[::-1])]


def test_two_stage_lesson_validation_matches_its_predictions() -> None:
    """The labels, masks, and rates of one validation design follow its model predictions."""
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
        # One validation design leaves one class empty, so its conditional rate is unavailable.
        assert np.isnan(empty)
        assert filled == wrong


def test_boundary_refit_keeps_the_designs_nearest_the_limits() -> None:
    """The refit keeps the band, widened to at least 20 nearest designs, and stage 2 adds to it."""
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
    # Ten iterations give 10 + 10 + 10 // 3 first-stage designs.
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
    # Stage 2 resumes from the refitted model, so it fits only the selected and the new designs.
    assert_array_equal(_sorted_rows(second.design_samples), _sorted_rows(expected_rows))
    assert result.evaluation_count == 23 + second.evaluated_rows


def test_one_stage_lesson_without_a_band_saves_both_figures(tmp_path: Path) -> None:
    """Without a band the lesson runs one stage and saves both figures and its results file."""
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
    # Two iterations evaluate 10 + 2 + 2 // 3 designs.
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
