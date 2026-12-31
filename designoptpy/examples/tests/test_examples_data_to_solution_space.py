# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the data-to-model lesson: workbook data, fitted model, records, and both branches."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from designoptpy.core.io import read_run_results
from examples.surrogate_models.data_to_model_to_solution_space import (
    DATA_FILE,
    XRAY_FILE,
    LinearModelRecord,
    XRayProblemRecord,
    run,
)


@pytest.mark.slow
def test_saved_workbook_run_holds_figures_records_and_a_validated_box(tmp_path: Path) -> None:
    """A saved box-branch run fits the packaged data and saves its figures and records."""
    result = run(
        # Two folds exercise held-out predictions and draw one panel per fold.
        cross_validation_folds=2,
        iterations_per_phase=2,
        samples_per_iteration=40,
        validation_samples=500,
        results_folder=tmp_path,
        show_figures=False,
    )
    assert result.data.design_samples.shape == (100, 3)
    assert result.data.measure_samples.shape == (100, 2)
    # The packaged data follow an affine relation within small noise.
    assert np.all(result.cross_validation.metrics.r_squared > 0.85)
    model = result.cross_validation.model
    assert model is not None
    mean = np.mean(result.data.design_samples, axis=0, keepdims=True)
    # The record rebuilds the predictions as [1, x] @ coefficients, the product of the model.
    np.testing.assert_allclose(
        result.model_record.predict(mean), model.predict(mean).mean, rtol=0.0, atol=1e-9
    )
    assert result.model_record.include_intercept
    space = result.problem_record.design_space
    np.testing.assert_array_equal(space.lower, [10.0, 20.0, 30.0])
    np.testing.assert_array_equal(space.upper, [20.0, 30.0, 40.0])
    assert result.solution_space is not None
    box = result.solution_space.candidate_box
    assert np.all(box.lower >= space.lower) and np.all(box.upper <= space.upper)
    assert result.validation is not None
    purity = result.validation.empirical_purity
    # The reference relation checks new designs; 0.9 allows the sampling error of a small search.
    assert purity is not None and purity >= 0.9
    (run_folder,) = (tmp_path / "data_to_model_to_solution_space").iterdir()
    for name in (
        DATA_FILE.name,
        XRAY_FILE.name,
        "data_scatter.png",
        "cross_validation_predictions.png",
        "model_sections.png",
        "solution_box_projections.png",
        "model_record.json",
        "problem_record.json",
        "Results.json",
    ):
        assert (run_folder / name).is_file(), name
    model_json = json.loads((run_folder / "model_record.json").read_text(encoding="utf-8"))
    assert LinearModelRecord.from_json(model_json) == result.model_record
    problem_json = json.loads((run_folder / "problem_record.json").read_text(encoding="utf-8"))
    assert XRayProblemRecord.from_json(problem_json) == result.problem_record
    document = read_run_results(run_folder / "Results.json")
    assert document["run_name"] == "data_to_model_to_solution_space"
    results = document["results"]
    assert isinstance(results, dict)
    assert results["model_record_file"] == "model_record.json"
    # The shortest round-trip text of R-squared reads back equal in value.
    assert results["r_squared"] == result.cross_validation.metrics.r_squared.tolist()


def test_xray_branch_evaluates_the_workbook_projections_of_the_fitted_model() -> None:
    """The X-Ray branch labels the workbook projections by the fitted model and its limits."""
    result = run(use_xray=True, results_folder=None, show_figures=False)
    assert result.solution_space is None
    assert result.optimum is None
    assert result.validation is None
    assert result.session is not None
    model = result.cross_validation.model
    assert model is not None
    projections = result.session.projections
    # The workbook asks for three pairs with 1000 samples each and the limits used below.
    assert [projection.dimensions for projection in projections] == [(0, 1), (0, 2), (1, 2)]
    for projection in projections:
        assert projection.samples.shape == (1000, 3)
        prediction = model.predict(projection.samples).mean
        inside = np.all((prediction >= [260.0, 550.0]) & (prediction <= [275.0, 600.0]), axis=1)
        good = np.all(projection.performance_deficit <= 0.0, axis=1)
        np.testing.assert_array_equal(good, inside)


@pytest.mark.parametrize("count", [0, -1, True, 1.5, np.nan])
def test_independent_validation_requires_positive_integer_count(count: int | float) -> None:
    """An invalid validation sample count fails before the model-to-region workflow starts."""
    with pytest.raises((TypeError, ValueError), match="validation_samples"):
        run(validation_samples=count, results_folder=None, show_figures=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("case", ["negative iterations", "repeated column", "same file name"])
def test_invalid_lesson_inputs_raise_before_the_run_folder(tmp_path: Path, case: str) -> None:
    """An invalid lesson input raises ``ValueError`` and creates no run folder."""
    keywords: dict[str, object]
    if case == "negative iterations":
        keywords = {"iterations_per_phase": -1}
    elif case == "repeated column":
        keywords = {"quantity_columns": (3, 3)}
    else:
        copy_folder = tmp_path / "copy"
        copy_folder.mkdir()
        # Both workbooks are copied into the run folder, so equal names would overwrite one copy.
        keywords = {"xray_file": shutil.copy2(XRAY_FILE, copy_folder / DATA_FILE.name)}
    results = tmp_path / "results"
    with pytest.raises(ValueError):
        run(**keywords, results_folder=results, show_figures=False)  # type: ignore[arg-type]
    assert not results.exists()
