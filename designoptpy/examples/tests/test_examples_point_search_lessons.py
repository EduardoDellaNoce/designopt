# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the three point-optimization comparison lessons against their analytical minima.

The gradient lesson searches the Rosenbrock valley with the minimum ``[1, 1]``; the constrained
lesson cuts it with ``x1 <= 0.5``, which moves the minimum to ``[0.5, 0.25]`` with the multiplier
1; the population lesson searches the Himmelblau function with four minima. Each test passes
``results_folder=None`` or a temporary folder and ``show_figures=False``, so no window opens.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.simple_examples import (
    point_constrained_search,
    point_gradient_search,
    point_population_search,
)


def test_gradient_lesson_contrasts_curvature_and_steepest_descent() -> None:
    """The curvature methods converge at the minimum; steepest descent uses its whole budget.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The Hessian at ``[1, 1]`` has a condition number of about 2508, so steepest descent
    zig-zags across the valley for its 30 iterations, while quasi-Newton and modified Newton
    use curvature and converge within the budget. Every design lies inside the box.

    Regression: a curvature method that no longer converges in the lesson budget, or a
    steepest-descent run reported as converged.
    """
    result = point_gradient_search.run(results_folder=None, show_figures=False)
    steepest, _, quasi, newton = result.summaries
    for summary in (quasi, newton):
        assert summary.termination_reason == "converged"
        assert summary.reference_distance is not None
        assert summary.reference_distance <= 1e-3
    assert steepest.run.n_iterations == 30
    assert steepest.termination_reason == "max_iterations"
    assert all(summary.feasible is True for summary in result.summaries)


def test_constrained_lesson_reaches_the_optimum_from_the_documented_side() -> None:
    """Each constrained method reaches ``[0.5, 0.25]`` from the side that its mechanism gives.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The quadratic penalty minimizer lies outside the boundary by about ``lambda / p``, so the
    penalty design has ``x1 >= 0.5`` (by about ``9.5e-7``, within the tolerance). The barrier
    keeps its designs strictly inside, ``x1 < 0.5``. The augmented Lagrangian multiplier tends to
    the analytical value 1.

    Regression: a method that approaches from the wrong side, or a multiplier far from the
    analytical value.
    """
    result = point_constrained_search.run(results_folder=None, show_figures=False)
    _, sqp, penalty, augmented, barrier = result.summaries
    assert sqp.feasible is True
    assert sqp.reference_distance is not None
    assert sqp.reference_distance <= 1e-6
    assert penalty.run.point[0] >= 0.5
    assert penalty.feasible is True
    assert barrier.run.point[0] < 0.5
    for summary in (penalty, barrier, augmented):
        assert summary.reference_distance is not None
        assert summary.reference_distance <= 1e-4
    assert augmented.feasible is True
    assert result.augmented_lagrangian_multiplier is not None
    assert abs(result.augmented_lagrangian_multiplier - 1.0) <= 0.05


def test_population_lesson_ends_each_search_in_a_himmelblau_well() -> None:
    """With the documented seed, every population search ends inside a well of a minimum.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The smallest distance between two Himmelblau minima is about 3.89, so a distance below 0.5
    to the nearest minimum identifies one well. The objective error is not tested: differential
    evolution with ten members ends at an error of about 0.1 after 30 generations.

    Regression: a search that ends between wells with the documented settings.
    """
    result = point_population_search.run(results_folder=None, show_figures=False)
    for summary in result.summaries:
        assert summary.feasible is True
        assert summary.reference_distance is not None
        assert summary.reference_distance < 0.5


def test_lesson_run_folder_holds_the_console_and_both_figures(tmp_path: Path) -> None:
    """A saved lesson writes its console log, both comparison figures, and its results file.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that receives the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The run folder is ``<tmp_path>/point_population_search/<timestamp>``. The call closes its
    figures before it returns. ``Results.json`` holds the lesson name, one record per method
    (three), and the default seed 4.

    Regression: a lesson that saves no record, no figure, or no ``Results.json`` with its runs
    and settings.
    """
    point_population_search.run(results_folder=tmp_path, show_figures=False)
    (run_folder,) = (tmp_path / "point_population_search").iterdir()
    console = (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "Himmelblau function, bounds only" in console
    for name in ("search_paths.png", "objective_error.png"):
        assert (run_folder / name).read_bytes().startswith(b"\x89PNG")
    document = read_run_results(run_folder / RUN_RESULTS_FILE)
    settings, results = document["settings"], document["results"]
    assert isinstance(settings, dict) and isinstance(results, dict)
    assert results["lesson"] == "Himmelblau function, bounds only"
    runs = results["runs"]
    assert isinstance(runs, list) and len(runs) == 3
    assert settings["seed"] == 4


def test_invalid_lesson_inputs_create_no_run_folder(tmp_path: Path) -> None:
    """Invalid lesson inputs raise before the run folder exists.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that must stay empty.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The barrier search needs a start strictly inside ``x1 < 0.5``; ``[0.6, 0.5]`` violates it.
    The swarm stability test supports coefficients up to ``1e150``; ``1e200`` exceeds it,
    although the swarm options accept it.

    Regression: a barrier start outside the constraint, a swarm stability test that overflows
    after the run folder opens, or a folder created before validation.
    """
    with pytest.raises(ValueError, match=r"x1 < 0\.5"):
        point_constrained_search.run(
            initial_design=(0.6, 0.5), results_folder=tmp_path, show_figures=False
        )
    with pytest.raises(ValueError, match="1e150"):
        point_population_search.run(
            cognitive=1e200, social=1e200, results_folder=tmp_path, show_figures=False
        )
    assert list(tmp_path.iterdir()) == []
