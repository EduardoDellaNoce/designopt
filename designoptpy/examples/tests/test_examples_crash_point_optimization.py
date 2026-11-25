# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the result signals of the crash point-optimization demo.

The demo optimizes the two-variable crash by peak acceleration and by requirement score and
checks each candidate independently of the solver. Every call passes ``results_folder=None``
and ``show_figures=False``, so no test writes a file, opens a window, or evaluates the score
landscape of the figure.
"""

from __future__ import annotations

import numpy as np
import pytest

from designoptpy.point import OptimizationStatus
from examples.application_examples.crash_point_optimization import run


def test_default_crash_candidates_are_valid_converged_designs() -> None:
    """Both default searches converge to their analytic optima, and both candidates are valid.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    With ``F1 <= F2``, the peak acceleration is ``F2/m``, and the energy constraint
    ``F1 + F2 >= E/0.3`` gives the smallest ``F2`` at ``F1 = F2 = 405600 N``, so the quantity
    optimum has ``202.8 m/s^2``. The score optimum is ``(405600, 553760) N``: there the
    product of the energy, acceleration, and order margins is largest.

    Regression: the demo stops before convergence when the limit allows it, or reports a
    candidate as valid when the model labels it bad.
    """
    result = run(results_folder=None, show_figures=False)
    quantity, score = result.quantity_candidate, result.score_candidate
    assert quantity.valid and quantity.converged
    assert score.valid and score.converged
    np.testing.assert_allclose(quantity.design, [405600.0, 405600.0], atol=10.0)
    assert quantity.objective == pytest.approx(202.8, abs=1e-3)
    np.testing.assert_allclose(score.design, [405600.0, 553760.0], rtol=1e-3)
    assert result.useful_completion


def test_larger_scales_stop_the_score_search_at_the_bad_start() -> None:
    """With 100 times larger factors, the score search converges but its candidate is bad.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The larger factors make the score gradient at the bad start smaller than the optimality
    tolerance of the solver, so it reports convergence there. The start violates the force
    order, so the independent check labels the candidate bad.

    Regression: a convergence claim accepted as evidence of a good design.
    """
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
    """Ten iterations stop both searches at the limit, and other solvers reject the option.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The default searches need 22 and 37 iterations, so a limit of ten stops both. A stop at
    the limit is a budget stop, not convergence. Options records of the solvers have no
    common iteration field, so the limit applies only to the default solver options.

    Regression: an iteration limit that does not reach the solver, or a budget stop reported
    as convergence.
    """
    result = run(max_iterations=10, results_folder=None, show_figures=False)
    assert not result.quantity_candidate.converged
    assert not result.score_candidate.converged
    assert result.quantity_candidate.status is OptimizationStatus.MAX_ITERATIONS
    with pytest.raises(ValueError, match="max_iterations applies only"):
        run(solver="sqp", max_iterations=10, results_folder=None, show_figures=False)
