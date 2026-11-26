# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the packaged batch workbook and the workbook-driven batch lesson of tutorial 07.

The workbook declares six box SSO cases of a sensitivity study around the reference case
S001. The lesson runs every case with small caps (one iteration per phase and at most 10
samples), so the checks stay short. The calls pass ``results_folder=None`` or a temporary
folder and ``show_figures=False``, so no window opens.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from designoptpy.sso import CaseLimitsWarning, ComponentOptimizationResult, read_batch_cases
from examples.tutorials.tutorial_07_batch_analysis import WORKBOOK
from examples.tutorials.tutorial_07_batch_analysis import run as batch_lesson


def test_packaged_batch_workbook_declares_the_six_sphere_cases() -> None:
    """The packaged workbook reads as the six declared cases with their exact options.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each case changes one option of S001: the sample count (100 or 300), the growth rate
    (0.1), the consolidation purity (0.85), or the total iteration count (20). The reader
    returns whole-number cells as integers, also the purity 1, so the options compare with
    ``==`` without a type assertion.

    Regression: a lost, renamed, or edited case of the packaged study.
    """
    reference = {
        "number_samples": 200,
        "growth_rate": 0.2,
        "consolidation_purity": 1,
        "maximum_iterations": 40,
        "apply_leanness": "never",
    }
    expected = {
        "S001": reference,
        "S002": {**reference, "number_samples": 100},
        "S003": {**reference, "number_samples": 300},
        "S004": {**reference, "growth_rate": 0.1},
        "S005": {**reference, "consolidation_purity": 0.85},
        "S006": {**reference, "maximum_iterations": 20},
    }
    cases = read_batch_cases(WORKBOOK)
    assert [case.id for case in cases] == list(expected)
    assert [case.reference_id for case in cases] == ["", *["S001"] * 5]
    for case in cases:
        assert dict(case.options) == expected[case.id]


def test_batch_lesson_runs_every_workbook_case_under_the_caps(tmp_path: Path) -> None:
    """Every workbook case runs under the caps, the runner warns, and the run keeps its table.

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
    With ``maximum_iterations=1`` every phase runs at most one iteration, and with
    ``sample_count=10`` every case evaluates at most ``2 * 10 * 1 = 20`` designs. The caps
    give S001 (40 iterations) and S006 (20 iterations) the same executed settings, so the
    runner names them as equal. The executed phase limits come from the effective options of
    each run, and the evaluation counts from its operation summary. ``Results.json`` names
    the case table by its file name and holds the six cases in batch order.

    Regression: lost cases, caps that do not apply, a missing equal-settings warning, a run
    record without its input table, missing summary figures, or a missing or disagreeing
    ``Results.json``.
    """
    with pytest.warns(CaseLimitsWarning) as caught:
        result = batch_lesson(
            maximum_iterations=1,
            sample_count=10,
            case_figures=False,
            results_folder=tmp_path,
            show_figures=False,
        )
    assert [case.id for case in result.cases] == [f"S00{index}" for index in range(1, 7)]
    assert result.case_table == WORKBOOK
    for search in result.batch.optimization_results:
        effective = search.effective_options
        summary = search.operation_summary
        assert effective is not None and summary is not None
        assert effective.maximum_exploration_iterations is not None
        assert effective.maximum_consolidation_iterations is not None
        assert effective.maximum_exploration_iterations <= 1
        assert effective.maximum_consolidation_iterations <= 1
        assert summary.total_evaluations <= 20
    assert any("S001 and S006" in str(warning.message) for warning in caught)
    (run_folder,) = (tmp_path / "tutorial_07_batch_analysis").iterdir()
    assert (run_folder / "batch_tutorial_sphere.xlsx").is_file()
    assert list((run_folder / "batch_metrics").rglob("*.png"))
    document = read_run_results(run_folder / RUN_RESULTS_FILE)
    assert document["run_name"] == "tutorial_07_batch_analysis"
    settings, results = document["settings"], document["results"]
    assert isinstance(settings, dict) and isinstance(results, dict)
    assert settings["case_table"] == "batch_tutorial_sphere.xlsx"
    saved_cases = results["cases"]
    assert isinstance(saved_cases, list)
    assert [case["id"] for case in saved_cases if isinstance(case, dict)] == [
        f"S00{index}" for index in range(1, 7)
    ]


def test_batch_lesson_component_mode_returns_one_region_per_group() -> None:
    """Component mode keeps the two variable groups in every case and obeys the caps.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The groups are ``[x1, x3]`` and ``x2`` (zero-based ``[0, 2]`` and ``[1]``). The caps
    allow at most ``2 * 10 * 1 = 20`` evaluated designs per case.

    Regression: a dropped component group or an exceeded cap.
    """
    with pytest.warns(CaseLimitsWarning):
        result = batch_lesson(
            solution_space_type="component",
            maximum_iterations=1,
            sample_count=10,
            case_figures=False,
            results_folder=None,
            show_figures=False,
        )
    assert len(result.cases) == 6
    for search in result.batch.optimization_results:
        assert isinstance(search, ComponentOptimizationResult)
        assert [group.tolist() for group in search.component_indices] == [[0, 2], [1]]
        summary = search.operation_summary
        assert summary is not None and summary.total_evaluations <= 20
    assert all(not options.adaptive_growth for options in result.executed_options)


def test_batch_lesson_rejects_an_unknown_solution_space_type_before_the_run_folder(
    tmp_path: Path,
) -> None:
    """An unknown solution space type raises before the run folder exists.

    Parameters
    ----------
    tmp_path : Path
        Temporary parent that the failed call must leave empty.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Regression: a run folder for an invalid call.
    """
    with pytest.raises(ValueError, match="solution_space_type"):
        batch_lesson(solution_space_type="hull", results_folder=tmp_path, show_figures=False)
    assert not list(tmp_path.iterdir())
