# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the programming demos and the Pareto demo against their hand-derived references."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.optimization_algorithms.comparisons.programming_solver_demos import (
    first_step_length,
    linear_programming_demo,
    moving_asymptotes_demo,
    quadratic_programming_demo,
    run,
    sequential_linear_programming_demo,
    sequential_quadratic_programming_demo,
)
from examples.optimization_algorithms.tier_13_multiple_objectives.pareto_search import (
    EXACT_FRONT_HYPERVOLUME,
    check_front,
    pareto_search_demo,
)


def test_programming_demos_reach_their_worked_references() -> None:
    """Every default demo reaches its hand-derived reference as a useful completion."""
    # The linear program and its sequential solve reach [4, 8] with -760. The quadratic program
    # and its sequential solve reach [2/3, 4/3] with -74/9. The method of moving asymptotes
    # reaches [4/3, 2/3] with 17/9.
    linear = linear_programming_demo()
    callback, coefficient = quadratic_programming_demo()
    summaries = (
        (linear, [4.0, 8.0]),
        (callback, [2.0 / 3.0, 4.0 / 3.0]),
        (coefficient, [2.0 / 3.0, 4.0 / 3.0]),
        (sequential_linear_programming_demo(), [4.0, 8.0]),
        (sequential_quadratic_programming_demo(), [2.0 / 3.0, 4.0 / 3.0]),
        (moving_asymptotes_demo(), [4.0 / 3.0, 2.0 / 3.0]),
    )
    for summary, reference in summaries:
        assert summary.reference_distance is not None
        assert summary.reference_distance <= 1e-6, summary.run.method
        assert summary.objective_error is not None
        assert summary.objective_error <= 1e-6, summary.run.method
        assert summary.useful_completion is True, summary.run.method
        assert_allclose(summary.run.point, reference, atol=1e-6)
    result = linear.run.result
    assert result is not None
    # The active rows have the multipliers 110/3 and 20/3, and the inactive first row has zero,
    # because 30 x1 + 80 x2 = (110/3)(x1 + 2 x2) + (20/3)(-x1 + x2).
    multipliers = getattr(result, "inequality_multipliers", None)
    assert multipliers is not None
    assert_allclose(multipliers, [0.0, 110.0 / 3.0, 20.0 / 3.0], atol=1e-8)


def test_programming_experiments_show_their_documented_effects() -> None:
    """Each experiment changes its run as the demo states, and a stopped run is not complete."""
    # One pivot stops the simplex at the feasible vertex [0, 4].
    one_pivot = linear_programming_demo(max_iterations=1)
    assert one_pivot.termination_reason == "max_iterations"
    assert one_pivot.feasible is True
    assert one_pivot.useful_completion is False
    # A larger move limit lets the exact linear model take longer steps.
    assert (
        sequential_linear_programming_demo(move_limit=2.0).run.n_iterations
        < sequential_linear_programming_demo().run.n_iterations
    )
    # The finite-difference Hessian costs Hessian evaluations that the BFGS update does not make.
    bfgs = sequential_quadratic_programming_demo()
    difference = sequential_quadratic_programming_demo(use_bfgs=False)
    assert bfgs.run.result is not None and difference.run.result is not None
    bfgs_hessians = bfgs.run.result.counts.hessian
    difference_hessians = difference.run.result.counts.hessian
    assert bfgs_hessians is not None and difference_hessians is not None
    assert difference_hessians > bfgs_hessians
    assert bfgs.useful_completion is True
    assert difference.useful_completion is True
    # Closer asymptotes give the reciprocal model a larger curvature, so the first step is shorter.
    assert first_step_length(
        moving_asymptotes_demo(initial_asymptote_fraction=0.1)
    ) < first_step_length(moving_asymptotes_demo())


def test_programming_demo_run_saves_the_console_and_five_dashboards(tmp_path: Path) -> None:
    """A saved run writes the console log, one dashboard per default demo, and its results file."""
    results = run(results_folder=tmp_path, show_figures=False)
    (run_folder,) = (tmp_path / "programming_solver_demos").iterdir()
    assert "Linear program" in (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    for name in (
        "linear_programming",
        "quadratic_programming",
        "sequential_linear_programming",
        "sequential_quadratic_programming",
        "moving_asymptotes",
    ):
        assert (run_folder / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    assert results.linear_programming.useful_completion is True
    assert results.linear_programming_one_pivot.useful_completion is False
    saved = read_run_results(run_folder / RUN_RESULTS_FILE)["results"]
    assert isinstance(saved, dict)
    assert len(saved) == 10  # One record per checked run.
    linear = saved["linear_programming"]
    assert isinstance(linear, dict)
    assert linear["useful_completion"] is True


def test_pareto_demo_archive_lies_on_the_constrained_front() -> None:
    """A short Pareto search keeps a feasible archive near the analytical front."""
    # The constraint is x1 >= 0.25. The front is sqrt(f1) + sqrt(f2) = 1. A feasible archive is
    # dominated by the front, so its hypervolume up to [1, 1] cannot exceed 1251/1536.
    result = pareto_search_demo(max_iterations=20)
    assert result.pareto_designs.shape[0] > 0
    assert np.all(result.pareto_designs[:, 0] >= 0.25 - 1e-6)
    assert result.front.archive_hypervolume is not None
    assert result.front.archive_hypervolume <= EXACT_FRONT_HYPERVOLUME + 1e-12
    assert result.front.front_residual is not None
    assert result.front.front_residual < 0.05
    assert result.useful_completion is True


def test_pareto_demo_hypervolume_targets() -> None:
    """A target below the exact hypervolume stops the search; a target above it does not."""
    # The exact hypervolume is 1251/1536 = 0.8145, so no archive reaches 0.82.
    reachable = pareto_search_demo(hypervolume_target=0.8, max_iterations=30)
    assert reachable.status == "objective_threshold"
    assert reachable.solver_success is True
    assert reachable.final_hypervolume is not None
    assert reachable.final_hypervolume >= 0.8
    unreachable = pareto_search_demo(hypervolume_target=0.82, max_iterations=5)
    assert unreachable.status == "max_iterations"
    assert unreachable.solver_success is False


# (designs, expected deviation, expected residual, expected hypervolume)
# The cases come from G105-front-checks.json. The deviation is the largest |x2|, the residual the
# largest |sqrt(f1) + sqrt(f2) - 1|, and the hypervolume is up to [1, 1]. The objectives are the
# squared distances to [0, 0] and [1, 0]. The design [0.5, 0.1] lies off the front: x2 = 0.1 and
# 2 sqrt(0.26) - 1 = 0.0198. Four designs on the front give zero deviations.
_FRONT_CASES: list[tuple[list[list[float]], float | None, float | None, float | None]] = [
    ([[0.25, 0.0], [0.5, 0.1], [1.0, 0.0]], 0.1, 0.01980390271855703, 0.63400625),
    ([[0.25, 0.0], [0.5, 0.0], [0.75, 0.0], [1.0, 0.0]], 0.0, 0.0, 0.7265625),
    ([], None, None, None),
]


@pytest.mark.parametrize(("designs", "deviation", "residual", "hypervolume"), _FRONT_CASES)
def test_front_checks_match_reference_vectors(
    designs: list[list[float]],
    deviation: float | None,
    residual: float | None,
    hypervolume: float | None,
) -> None:
    """The front check matches the reference distances, and an empty archive gives None values."""
    points = np.array(designs, dtype=np.float64).reshape(-1, 2)
    objectives = np.column_stack(
        (points[:, 0] ** 2 + points[:, 1] ** 2, (points[:, 0] - 1.0) ** 2 + points[:, 1] ** 2)
    )
    front = check_front(points, objectives)
    for actual, expected in (
        (front.front_design_deviation, deviation),
        (front.front_residual, residual),
        (front.archive_hypervolume, hypervolume),
    ):
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
    assert_allclose(EXACT_FRONT_HYPERVOLUME, 0.814453125, rtol=1e-15)
