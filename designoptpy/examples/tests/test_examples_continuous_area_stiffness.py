# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the continuous-area stiffness model and the validation evidence of its study.

A constant section has the stiffness ``E*A/L``, and parallel bars add their stiffnesses. A
linear taper from ``A0`` to ``A1`` has the exact compliance ``L*ln(A1/A0)/(E*(A1 - A0))``, so
the trapezoidal compliance must converge to it as the integration resolution grows. The study
runs every case of its batch, checks every returned region with independent validation draws,
and records a summary table, a results file, and figures when it has a run folder. Every study
call passes ``results_folder=None`` or a temporary folder and ``show_figures=False``, so no test
writes into the repository tree or opens a window.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.io import read_run_results
from designoptpy.sso import BoxOptimizationResult
from examples.application_examples.continuous_area_stiffness import (
    ContinuousAreaSettings,
    run,
    two_bar_continuous_area_stiffness,
)


@pytest.mark.parametrize(
    "designs,parameters,expected",
    [
        ([[2.0, 3.0]], [1.0, 2.0, 5.0, 7.0, 100.0], 20.5),
        ([[6.0, 6.0, 6.0, 6.0]], [2.0, 4.0, 10.0, 20.0, 11.0], 60.0),
    ],
)
def test_constant_sections_recover_parallel_stiffness(
    designs: list[list[float]], parameters: list[float], expected: float
) -> None:
    """Recover the analytic stiffness of two parallel constant-section bars.

    Parameters
    ----------
    designs : list[list[float]]
        Positive constant area samples, one or two values per bar, for one two-bar design.
    parameters : list[float]
        Positive [L1,L2,E1,E2,point_count] configuration, with lengths in metres, moduli in
        pascals, and integer resolution at least two.
    expected : float
        Independent positive stiffness reference E1*A1/L1 + E2*A2/L2, in newtons per metre.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Constant areas give ``E1*A1/L1 + E2*A2/L2``: 5*2/1 + 7*3/2 = 20.5 and 10*6/2 + 20*6/4 =
    60.

    The first case is a hand calculation with one area sample per bar. The second case uses
    two area samples per bar.

    Regression: constant-section integration disagreeing with the parallel-bar stiffness formula.
    """
    assert_allclose(two_bar_continuous_area_stiffness(designs, parameters), [expected], rtol=1e-12)


def test_linear_taper_converges_to_the_analytic_compliance() -> None:
    """Two samples per bar give a linear taper, whose trapezoidal error falls with resolution.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Both bars taper from area 1 to area 3 over length 2 with modulus 5. Each has the exact
    compliance 2*ln(3)/(5*2) = ln(3)/5, so the total stiffness is 2*5/ln(3).

    Regression: area interpolation or integration failing to converge for a linear taper.
    """
    exact = 2.0 * 5.0 / np.log(3.0)
    designs = [[1.0, 3.0, 1.0, 3.0]]
    errors = [
        abs(two_bar_continuous_area_stiffness(designs, [2, 2, 5, 5, count])[0] - exact)
        for count in (11, 101, 2001)
    ]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] <= 1e-6 * exact


@pytest.mark.parametrize(
    "designs,parameters",
    [
        ([[0.0, 0.0]], [2.0, 4.0, 10.0, 20.0, 11.0]),
        ([[1.0, 2.0, 3.0]], [2.0, 4.0, 10.0, 20.0, 11.0]),
        ([[1.0, 1.0]], [2.0, 4.0, 10.0, 20.0, 1.0]),
        ([[1.0, 1.0]], [2.0, 4.0, 10.0, 20.0, 10.5]),
        ([[1.0, 1.0]], [2.0, 4.0, 0.0, 20.0, 11.0]),
    ],
)
def test_invalid_areas_or_parameters_raise(
    designs: list[list[float]], parameters: list[float]
) -> None:
    """A zero area, an odd column count, a resolution below two or not an integer, or a zero
    modulus raises ValueError.

    Parameters
    ----------
    designs : list[list[float]]
        Area samples for two parallel bars in square metres; invalid cases include zero
        areas or an odd column count.
    parameters : list[float]
        [L1,L2,E1,E2,point_count], with lengths in metres and moduli in pascals; invalid
        cases change one requirement.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Compliance integrates 1/(E*A), so E and A must be positive. Each bar needs the same
    area-sample count.

    Regression: invalid area layouts or integration parameters reaching compliance calculations.
    """
    with pytest.raises(ValueError):
        two_bar_continuous_area_stiffness(designs, parameters)


#: Small study budgets of the tests: two division counts, two sample counts, one iteration per
#: phase, and few padding rows and draws. The long study defaults never reach the tests.
_SMALL_STUDY: Final[ContinuousAreaSettings] = {
    "divisions": (1, 2),
    "sample_counts": (16, 24),
    "iterations": 1,
    "interpolation_points": 50,
    "minimum_padding": 16,
    "maximum_padding": 32,
    "validation_samples": 20,
    "random_truss_count": 5,
    "logging_level": None,
}


def test_study_runs_every_case_and_validates_every_region() -> None:
    """The batch holds one run per case, and every method gets all its validation draws.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The runs are ordered by division count, then by sample count. Each run holds the three
    methods in their default order. Every validation draw lies inside its region, so each
    method evaluates all 20 draws, and the purity lies inside its Wilson interval. The call
    keeps the summary figures without a run folder and without windows: one measure figure and
    one area figure per division count, and one tendency figure. Kept figures stay open in
    pyplot; the autouse fixture of this folder closes them.

    Regression: a lost or reordered run, a method that lost validation draws, or a missing or
    closed kept summary figure.
    """
    study = run(**_SMALL_STUDY, results_folder=None, show_figures=False, keep_figures=True)
    assert [(case.divisions, case.samples) for case in study.runs] == [
        (1, 16),
        (1, 24),
        (2, 16),
        (2, 24),
    ]
    assert study.run_folder is None
    assert study.settings["case_figures"] is False
    for case in study.runs:
        assert [search.method for search in case.methods] == ["box", "planar", "corner"]
        for search in case.methods:
            validation = search.validation
            assert validation is not None
            assert validation.in_region_count == 20
            assert validation.design_samples.shape == (20, 2 * case.divisions)
            assert validation.empirical_purity is not None
            assert validation.purity_interval is not None
            lower, upper = validation.purity_interval
            assert 0.0 <= lower <= validation.empirical_purity <= upper <= 1.0
    assert len(study.figures) == 5
    assert all(plt.fignum_exists(figure.number) for figure in study.figures)


def test_study_runs_do_not_depend_on_the_worker_count() -> None:
    """Two worker processes give the measures and validations of the serial study.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each run builds its own evaluator, options, and generators from its seed, so the process
    that runs it cannot change its result, and the study collects the runs in case order.

    Regression: a worker count that changes, drops, or reorders a run of the study.
    """
    serial = run(**_SMALL_STUDY, results_folder=None, show_figures=False)
    pooled = run(**_SMALL_STUDY, results_folder=None, show_figures=False, workers=2)
    assert len(pooled.runs) == len(serial.runs)
    for left, right in zip(serial.runs, pooled.runs, strict=True):
        assert (left.divisions, left.samples, left.seed) == (
            right.divisions,
            right.samples,
            right.seed,
        )
        for first, second in zip(left.methods, right.methods, strict=True):
            assert first.method == second.method
            assert first.normalized_measure == second.normalized_measure
            assert first.validation is not None and second.validation is not None
            assert first.validation.empirical_purity == second.validation.empirical_purity
            np.testing.assert_array_equal(
                first.validation.design_samples, second.validation.design_samples
            )


def test_study_that_keeps_no_figure_plots_none() -> None:
    """A study without a run folder, a window, or kept figures leaves no pyplot figure.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    No file, no window, and no returned record can hold a figure in this call, so the study
    plots none. The figures of each run need a run folder, so ``case_figures=True`` plots none
    either. Before, the metric figures of every run stayed registered in pyplot after the
    study had discarded them.

    Regression: a study that builds figures nobody can read and leaves them open in pyplot.
    """
    open_before = plt.get_fignums()
    study = run(
        **_SMALL_STUDY,
        case_figures=True,
        results_folder=None,
        show_figures=False,
        keep_figures=False,
    )
    assert study.figures == ()
    assert plt.get_fignums() == open_before


def test_recorded_study_writes_its_summary_table_results_file_and_figures(tmp_path: Path) -> None:
    """A recorded study writes one table row per method and run, the results file, and figures.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary pytest folder that receives the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    One division count gives no tendency figure. The case figures are off, so the run folder
    holds the summary figures in PNG and PDF, the console log, the table, and ``Results.json``.
    The summary figures are pyplot figures; without ``keep_figures``, the study closes them
    after saving. ``Results.json`` holds the 18 settings shared by both implementations, so
    ``logging_level`` is absent, and one object per run and method. It keeps each measure at
    the shortest round-trip text, so the measures read back exactly.

    Regression: a recorded study that loses table rows, figure files, its console log, or its
    results file; a results file that loses a run or a method, holds a value that differs from
    the returned record, or holds a setting of this implementation only; or saved figures that
    stay open in pyplot.
    """
    settings: ContinuousAreaSettings = {**_SMALL_STUDY, "divisions": (2,), "sample_counts": (16,)}
    open_before = plt.get_fignums()
    study = run(
        **settings,
        case_figures=False,
        results_folder=tmp_path,
        show_figures=False,
        keep_figures=False,
    )
    assert study.run_folder is not None
    assert study.figures == ()
    assert plt.get_fignums() == open_before
    with (study.run_folder / "Summary.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["method"] for row in rows] == ["box", "planar", "corner"]
    assert all(row["validation_draws"] == "20" for row in rows)
    names = {path.name for path in study.run_folder.iterdir()}
    for stem in ("NormalizedMeasures-02-Divisions", "AreaDistribution-02-Divisions"):
        assert {f"{stem}.png", f"{stem}.pdf"} <= names
    assert "NormalizedMeasureTendency.png" not in names
    assert "Console Output.txt" in names
    document = read_run_results(study.run_folder / "Results.json")
    assert document["run_name"] == "continuous_area_stiffness"
    settings_record = document["settings"]
    assert isinstance(settings_record, dict)
    assert set(settings_record) == {
        "seeds",
        "divisions",
        "bar_lengths",
        "youngs_moduli",
        "area_bounds",
        "interpolation_points",
        "stiffness_lower_factor",
        "stiffness_upper_factor",
        "methods",
        "sample_counts",
        "iterations",
        "growth_rate",
        "minimum_padding",
        "maximum_padding",
        "validation_samples",
        "random_truss_count",
        "case_figures",
        "workers",
    }
    assert settings_record["divisions"] == [2]
    assert settings_record["case_figures"] is False
    results = document["results"]
    assert isinstance(results, dict)
    (run_record,) = results["runs"]
    assert (run_record["divisions"], run_record["samples"], run_record["seed"]) == (2, 16, 4)
    assert [method["method"] for method in run_record["methods"]] == ["box", "planar", "corner"]
    (case,) = study.runs
    for method, search in zip(run_record["methods"], case.methods, strict=True):
        assert method["normalized_measure"] == search.normalized_measure
        assert method["validation_draws"] == 20
        assert method["iterations"] == len(search.result.iterations)
        if isinstance(search.result, BoxOptimizationResult):
            box = search.result.candidate_box
            assert method["box"] == {"lower": box.lower.tolist(), "upper": box.upper.tolist()}
        else:
            assert "box" not in method


def test_study_rejects_repeated_methods_before_the_run_folder_opens(tmp_path: Path) -> None:
    """A method list with a repeated method raises ValueError and writes no run folder.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary pytest folder passed as the results folder; it must stay empty.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A repeated method would run the same search twice and draw the measure figures twice. The
    settings check runs before any search and before the run folder opens.

    Regression: an accepted method list that runs one method twice, or an invalid call that
    leaves a run folder behind.
    """
    with pytest.raises(ValueError, match="methods"):
        run(**_SMALL_STUDY, methods=("box", "box"), results_folder=tmp_path, show_figures=False)
    assert not any(tmp_path.iterdir())
