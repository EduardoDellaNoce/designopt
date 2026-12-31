# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the Bayesian feasibility lesson on a problem with a forbidden interval."""

from __future__ import annotations

from designoptpy.point.methods.bayesian_optimization import BayesianIteration
from examples.optimization_algorithms.tier_14_expensive_evaluations import (
    bayesian_feasibility_search,
)


def test_bayesian_feasibility_lesson_finds_a_feasible_observation() -> None:
    """The lesson seeks feasibility first and ends feasible near an optimum."""
    # The lesson minimizes (x - 0.5)^2 on [0, 1] outside (0.3, 0.7); the exact optima have 0.04.
    # Both initial designs lie in the forbidden interval, so iteration 0 scores feasibility alone.
    result = bayesian_feasibility_search.run(
        trial_batch_size=10, results_folder=None, show_figures=False
    )
    assert result.feasible is True
    # The bound 0.05 admits x in [0.2764, 0.3] or [0.7, 0.7236].
    assert result.objective_value <= 0.05
    first = result.history[0]
    assert isinstance(first, BayesianIteration)
    assert first.acquisition_kind == "feasibility"
    assert len(first.acquisition_optimizer_outputs) == 10
