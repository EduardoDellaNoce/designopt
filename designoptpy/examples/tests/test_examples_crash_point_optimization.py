# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the result signals of the crash point-optimization demo."""

from __future__ import annotations

import numpy as np
import pytest

from designoptpy.point import OptimizationStatus
from examples.application_examples.crash_point_optimization import run


def test_default_crash_candidates_are_valid_converged_designs() -> None:
    """Both default searches converge to their analytic optima, and both candidates are valid."""
    result = run(results_folder=None, show_figures=False)
    quantity, score = result.quantity_candidate, result.score_candidate
    assert quantity.valid and quantity.converged
    assert score.valid and score.converged
    # With F1 <= F2 the peak acceleration is F2/m; the energy limit F1 + F2 >= E/0.3 gives the
    # smallest F2 at F1 = F2 = 405600 N, so the optimum is 202.8 m/s^2.
    np.testing.assert_allclose(quantity.design, [405600.0, 405600.0], atol=10.0)
    assert quantity.objective == pytest.approx(202.8, abs=1e-3)
    # The product of the energy, acceleration, and order margins is largest here.
    np.testing.assert_allclose(score.design, [405600.0, 553760.0], rtol=1e-3)
    assert result.useful_completion


def test_larger_scales_stop_the_score_search_at_the_bad_start() -> None:
    """A converged score search at a bad start reports its candidate as not valid."""
    # 100 times larger factors put the score gradient at the start below the solver tolerance.
    # The start violates the force order, so it is bad.
    result = run(
        normalization_factors=(5.3e5, 313.92, 1.7e6), results_folder=None, show_figures=False
    )
    score = result.score_candidate
    assert score.converged
    assert score.inside_design_space and score.physically_feasible
    assert not score.good
    assert not score.valid
    assert not score.useful_completion
    assert not result.useful_completion


def test_iteration_limit_reports_a_budget_stop() -> None:
    """An iteration limit gives a budget stop, not convergence, and other solvers reject it."""
    # The default searches need 22 and 37 iterations.
    result = run(max_iterations=10, results_folder=None, show_figures=False)
    assert not result.quantity_candidate.converged
    assert not result.score_candidate.converged
    assert result.quantity_candidate.status is OptimizationStatus.MAX_ITERATIONS
    # The options of the solvers have no common iteration field.
    with pytest.raises(ValueError, match="max_iterations applies only"):
        run(solver="sqp", max_iterations=10, results_folder=None, show_figures=False)
