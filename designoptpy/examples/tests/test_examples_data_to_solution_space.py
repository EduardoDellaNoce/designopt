# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the data-to-model lesson: workbook data, fitted model, records, and both branches.

The lesson reads the packaged noisy linear data and X-Ray workbooks, fits an affine model,
writes a model record and a problem record, and then either grows a box solution space or
evaluates the X-Ray projections of the fitted model. Every call passes ``show_figures=False``.
Calls that check no file pass ``results_folder=None``; the others pass pytest's temporary
folder. No test writes into the repository tree.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from designoptpy.core.io import read_run_results
from examples.simple_examples.data_to_model_to_solution_space import (
    DATA_FILE,
    XRAY_FILE,
    LinearModelRecord,
    XRayProblemRecord,
    run,
)


@pytest.mark.slow
def test_saved_workbook_run_holds_figures_records_and_a_validated_box(tmp_path: Path) -> None:
    """A saved box-branch run fits the packaged data and saves its figures and records.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary folder that receives the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The packaged data follow an affine relation within small noise, so the held-out R-squared
    of the affine model is above 0.85 for both measures. The model record rebuilds the
    predictions as ``[1, x] @ coefficients``, the same product that the model computes. The
    reference relation checks the box with new designs; a purity of at least 0.9 allows the
    sampling error of a small search. Both record files must read back to equal records.
    ``Results.json`` names the model record and keeps the held-out R-squared at the shortest
    round-trip text, so it reads back equal in value.

    Regression: fitting the wrong columns, losing the intercept or the design space in the
    records, or losing a saved file, ``Results.json`` included.
    """
    result = run(
        iterations_per_phase=2,
        samples_per_iteration=40,
        validation_samples=500,
        results_folder=tmp_path,
        show_figures=False,
    )
    assert result.data.design_samples.shape == (100, 3)
    assert result.data.measure_samples.shape == (100, 2)
    assert np.all(result.cross_validation.metrics.r_squared > 0.85)
    model = result.cross_validation.model
    assert model is not None
    mean = np.mean(result.data.design_samples, axis=0, keepdims=True)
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
    assert results["r_squared"] == result.cross_validation.metrics.r_squared.tolist()


def test_xray_branch_evaluates_the_workbook_projections_of_the_fitted_model() -> None:
    """The X-Ray branch labels the workbook projections by the fitted model and its limits.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The X-Ray workbook asks for the pairs ``(x1, x2)``, ``(x1, x3)``, and ``(x2, x3)`` with
    1000 samples each. A projection sample is good exactly when the prediction of the fitted
    model meets ``260 <= y1 <= 275`` and ``550 <= y2 <= 600``.

    Regression: an X-Ray branch that evaluates the wrong model or ignores the workbook.
    """
    result = run(use_xray=True, results_folder=None, show_figures=False)
    assert result.solution_space is None
    assert result.optimum is None
    assert result.validation is None
    assert result.session is not None
    model = result.cross_validation.model
    assert model is not None
    projections = result.session.projections
    assert [projection.dimensions for projection in projections] == [(0, 1), (0, 2), (1, 2)]
    for projection in projections:
        assert projection.samples.shape == (1000, 3)
        prediction = model.predict(projection.samples).mean
        inside = np.all((prediction >= [260.0, 550.0]) & (prediction <= [275.0, 600.0]), axis=1)
        good = np.all(projection.performance_deficit <= 0.0, axis=1)
        np.testing.assert_array_equal(good, inside)


@pytest.mark.parametrize("count", [0, -1, True, 1.5, np.nan])
def test_independent_validation_requires_positive_integer_count(count: int | float) -> None:
    """Invalid validation requests fail at the workflow boundary.

    Parameters
    ----------
    count : int | float
        Invalid independent-validation sample count: zero, negative, Boolean, fractional, or
        NaN.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Zero, negative, Boolean, fractional, and nonfinite counts cannot specify independent
    draws.

    Regression: invalid validation counts reaching the expensive model-to-region workflow.
    """
    with pytest.raises((TypeError, ValueError), match="validation_samples"):
        run(validation_samples=count, results_folder=None, show_figures=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("case", ["negative iterations", "repeated column", "same file name"])
def test_invalid_lesson_inputs_raise_before_the_run_folder(tmp_path: Path, case: str) -> None:
    """An invalid lesson input raises ``ValueError`` and creates no run folder.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary folder. The run folder parent is ``tmp_path / "results"``.
    case : str
        The invalid input: ``iterations_per_phase=-1``, ``quantity_columns=(3, 3)``, or an
        X-Ray workbook copy named ``NoisyLinearData.xlsx``, the file name of the data
        workbook. Both workbooks are copied into the run folder, so equal names would make the
        second copy replace the first.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Regression: an invalid input that creates a run folder or reaches the fit.
    """
    keywords: dict[str, object]
    if case == "negative iterations":
        keywords = {"iterations_per_phase": -1}
    elif case == "repeated column":
        keywords = {"quantity_columns": (3, 3)}
    else:
        copy_folder = tmp_path / "copy"
        copy_folder.mkdir()
        keywords = {"xray_file": shutil.copy2(XRAY_FILE, copy_folder / DATA_FILE.name)}
    results = tmp_path / "results"
    with pytest.raises(ValueError):
        run(**keywords, results_folder=results, show_figures=False)  # type: ignore[arg-type]
    assert not results.exists()
