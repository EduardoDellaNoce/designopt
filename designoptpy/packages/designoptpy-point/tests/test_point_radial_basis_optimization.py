# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check stochastic radial basis search and the evidence for each trial."""

from typing import Literal

import numpy as np
import pytest

from designoptpy.point.benchmarks import hock_schittkowski, sphere
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.radial_basis_optimization import (
    RadialBasisIteration,
    RadialBasisOptions,
    radial_basis_optimization,
)
from designoptpy.point.problem import NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


@pytest.mark.parametrize("policy", ["global-local", "dycors"])
def test_seeded_trials_approach_a_reference_minimum_within_budget(
    policy: Literal["global-local", "dycors"],
) -> None:
    """Neither policy can certify the Hock-Schittkowski 5 minimum from its predictions."""
    reference = hock_schittkowski(5)
    options = RadialBasisOptions(candidates=policy, rng=3, max_evaluations=60)
    result = radial_basis_optimization(reference.problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.objective_value == pytest.approx(reference.value, abs=0.01)
    assert reference.problem.bounds.contains(result.observed_points).all()
    assert result.counts.objective == len(result.observed_points) == options.max_evaluations
    assert result.n_iterations == options.max_evaluations - options.initial_evaluations
    assert result.model_fits == result.n_iterations
    assert result.acquisition_rows == result.n_iterations * options.candidate_count
    replay = radial_basis_optimization(reference.problem, options=options)
    assert replay.history == result.history
    probabilities: list[float] = []
    for step in result.history:
        assert isinstance(step, RadialBasisIteration)
        probabilities.append(step.perturbation_probability)
    if policy == "dycors":
        assert np.all(np.diff(probabilities) < 0)
    else:
        assert all(p == 1 for p in probabilities)


def test_leave_one_out_errors_use_distinct_scaled_designs_and_constraint_merit() -> None:
    """Repeats count against the budget but cannot make the interpolation system singular."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 1] / 1e5) ** 2,
        np.array([[3, 5e4], [3, 0], [3, 5e4], [3, 1e5]]),
        [3, 0],
        [3, 1e5],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 1] / 1e5 - 0.5),
    )
    options = RadialBasisOptions(
        initial_evaluations=4,
        max_evaluations=11,
        rng=2,
        evaluation=EvaluationOptions(inequality_merit_weight=1.0),
    )
    result = radial_basis_optimization(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective == result.counts.constraints == 5
    assert result.feasible and result.final_constraints is not None
    np.testing.assert_allclose(result.final_constraints.inequality, [[-0.5]])
    (step,) = result.history
    assert isinstance(step, RadialBasisIteration)
    assert step.trial_point[0] == 3 and step.prediction_weight > 0
    # The distinct merits in observation order are 0.25, 0 and 1.5.
    # Each two-point fit is the line through the other two observations.
    np.testing.assert_allclose(step.loo_errors, [-0.5, 1, 1])
    assert not step.loo_errors.flags.writeable


def test_exploration_restores_rank_and_keeps_unavailable_folds_visible() -> None:
    """Collinear starts need exploration and the first off-line point is essential."""
    steps: list[RadialBasisIteration] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, RadialBasisIteration)
        steps.append(record)
        return record.iteration == 2

    starts = np.array([[0, 0], [0.5, 0], [1, 0]])
    problem = OptimizationProblem.from_bounds(sphere, starts, [0, 0], [1, 1])
    options = RadialBasisOptions(initial_evaluations=3, stop_callback=stop, history_limit=1, rng=4)
    result = radial_basis_optimization(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and result.counts.objective == 5
    first, second = steps
    assert first.prediction_weight == 0 and np.isposinf(first.loo_errors).all()
    assert first.trial_point[1] > 0
    assert second.prediction_weight > 0 and np.isfinite(second.loo_errors[:3]).all()
    assert np.isposinf(second.loo_errors[3]) and result.history == (second,)


def test_fixed_box_can_only_repeat_the_start() -> None:
    """An empty free space gives no model evidence and no convergence claim."""
    problem = OptimizationProblem.from_bounds(sphere, [1], [1], [1])
    options = RadialBasisOptions(candidates="dycors", initial_evaluations=1, max_iterations=2)
    result = radial_basis_optimization(problem, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.counts.objective == 3 and result.model_fits == 0
    np.testing.assert_array_equal(result.observed_points, np.ones((3, 1)))


def test_invalid_candidate_settings_and_integer_variables_fail_before_search() -> None:
    """Both candidate sources need space in the pool and continuous bounds."""
    with pytest.raises(ValueError, match="candidate_count"):
        RadialBasisOptions(candidate_count=1)
    with pytest.raises(ValueError, match="perturbation_scale"):
        RadialBasisOptions(perturbation_scale=np.nan)
    problem = OptimizationProblem.from_bounds(sphere, [0], [0], [1], integer_variables=[0])
    with pytest.raises(ValueError, match="integer_variables"):
        radial_basis_optimization(problem)
