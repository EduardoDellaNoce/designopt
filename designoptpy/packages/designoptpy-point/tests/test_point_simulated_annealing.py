# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check annealing schedules, accepted observations and local search accounting."""

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import hock_schittkowski, sphere
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.nelder_mead import NelderMeadOptions
from designoptpy.point.methods.simulated_annealing import (
    SimulatedAnnealingIteration,
    SimulatedAnnealingOptions,
    simulated_annealing,
)
from designoptpy.point.problem import (
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_annealing_approaches_the_reference_minimum_without_certifying_it() -> None:
    """Finishing the cooling schedule near the Hock-Schittkowski 5 minimum proves no optimum."""
    reference = hock_schittkowski(5)
    options = SimulatedAnnealingOptions(rng=1, block_size=5, max_reanneals=0)
    result = simulated_annealing(reference.problem, options=options)
    np.testing.assert_allclose(result.point, reference.design, atol=1e-4)
    assert result.objective_value == pytest.approx(reference.value, abs=1e-8)
    assert result.status is OptimizationStatus.EVALUATIONS_COMPLETED
    assert not result.success and not result.budget_exhausted


def test_reannealing_and_schedule_completion_respect_coincident_budgets() -> None:
    """Reheating starts a second cycle, and limits reached on its last block take priority."""
    problem = OptimizationProblem.from_bounds(sphere, [1.0], [-1.0], [1.0])
    options = SimulatedAnnealingOptions(
        initial_temperature=4.0, cooling_rate=0.5, reanneal_ratio=0.4, block_size=1, rng=3
    )
    result = simulated_annealing(problem, options=options)
    blocks = [b for b in result.history if isinstance(b, SimulatedAnnealingIteration)]
    assert [b.temperature for b in blocks] == [4.0, 2.0, 4.0, 2.0]
    assert [b.reannealed for b in blocks] == [False, False, True, False]
    assert result.status is OptimizationStatus.EVALUATIONS_COMPLETED
    for controls, status in (
        (replace(options, max_evaluations=5), OptimizationStatus.MAX_EVALUATIONS),
        (replace(options, max_iterations=4), OptimizationStatus.MAX_ITERATIONS),
    ):
        limited = simulated_annealing(problem, options=controls)
        assert limited.history == result.history
        assert limited.status is status and limited.budget_exhausted and not limited.success
    constrained = replace(problem, constraints=NonlinearConstraints(inequality=lambda x: x - 1))
    spare = simulated_annealing(constrained, options=replace(options, max_evaluations=11))
    assert spare.counts.objective == spare.counts.constraints == 5
    assert spare.status is OptimizationStatus.EVALUATIONS_COMPLETED


def test_fast_annealing_is_the_cauchy_case_of_tsallis_annealing() -> None:
    """A shared Cauchy denominator and inverse-time cooling survive repeated reflections."""

    def constant(points: FloatArray) -> FloatArray:
        assert np.all(points[:, 0] == 3.0)
        assert np.all(np.abs(points[:, 1:]) < 1.0)
        return np.zeros(len(points))

    problem = OptimizationProblem.from_bounds(constant, [3, 0, 0], [3, -1, -1], [3, 1, 1])
    options = SimulatedAnnealingOptions(
        visiting="cauchy",
        visiting_q=2.0,
        schedule="tsallis",
        step_scale=1.0,
        max_iterations=4,
        block_size=6,
        rng=6,
    )
    fast = simulated_annealing(problem, options=options)
    generalized = simulated_annealing(problem, options=replace(options, visiting="tsallis"))
    assert fast.history == generalized.history
    for block in fast.history:
        assert isinstance(block, SimulatedAnnealingIteration)
        assert block.temperature == pytest.approx(1.0 / block.iteration)
        assert block.acceptance_rate == 1.0
        assert not block.current_point.flags.writeable


def test_uphill_moves_change_the_current_design_but_preserve_the_best_observation() -> None:
    """Metropolis accepts a small increase that the Tsallis cutoff excludes."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.where(x[:, 0] == 0.0, 0.0, 0.1), [0], [-1], [1]
    )
    options = SimulatedAnnealingOptions(
        schedule="logarithmic", block_size=1, max_iterations=2, rng=3
    )
    result = simulated_annealing(problem, options=options)
    first, second = result.history
    assert isinstance(first, SimulatedAnnealingIteration)
    assert isinstance(second, SimulatedAnnealingIteration)
    assert first.acceptance_rate == 1.0 and first.current_objective == 0.1
    assert first.objective_value == result.objective_value == 0.0
    assert second.temperature == pytest.approx(np.log(2) / np.log(3))
    restricted = simulated_annealing(problem, options=replace(options, acceptance_q=-10))
    for block in restricted.history:
        assert isinstance(block, SimulatedAnnealingIteration)
        assert block.current_objective == 0.0 and block.acceptance_rate == 0.0


def test_repeated_design_keeps_the_witness_of_the_best_finite_observation() -> None:
    """A rejected infinite merit and later conflicting residuals cannot replace the witness."""
    merits = iter([np.inf, 2.0, np.inf, 3.0])
    residuals = iter([1.0, -1.0, 1.0, 1.0])
    seen: list[int] = []

    def stop(record: IterationRecord) -> bool:
        seen.append(record.iteration)
        return record.iteration == 3

    problem = OptimizationProblem.from_bounds(
        lambda x: PenalizedObjectiveValues(np.full(len(x), next(merits))),
        [0],
        [0],
        [0],
        constraints=NonlinearConstraints(inequality=lambda x: np.full(len(x), next(residuals))),
    )
    options = SimulatedAnnealingOptions(
        rng=1,
        block_size=1,
        max_evaluations=8,
        stop_callback=stop,
        history_limit=1,
        retain_evaluations=True,
    )
    result = simulated_annealing(problem, options=options)
    assert seen == [1, 2, 3] and len(result.history) == 1
    assert result.status is OptimizationStatus.STOPPED
    assert result.feasible and result.objective_value == 2.0
    assert result.final_constraints is not None
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-1.0]])
    assert result.history[0].evaluation is not None
    assert result.history[0].evaluation.constraints == result.final_constraints
    assert result.counts.objective == result.counts.constraints == 4


@pytest.mark.parametrize("limit", [0, 1, 5])
def test_interrupted_block_keeps_only_complete_observations(limit: int) -> None:
    """A short budget cannot split a design or discard an improvement before a block ends."""
    problem = OptimizationProblem.from_bounds(
        sphere,
        [1],
        [0],
        [1],
        evaluation_budget=EvaluationBudget(limit),
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] - 1.0),
    )
    result = simulated_annealing(problem, options=SimulatedAnnealingOptions(rng=4))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and result.n_iterations == 0
    assert result.counts.objective == result.counts.constraints == limit // 2
    if limit < 2:
        assert np.isnan(result.objective_value) and result.feasible is None
    else:
        assert result.feasible and result.objective_value < result.initial_objective_value


def test_local_convergence_and_merit_stay_separate_from_the_outer_result() -> None:
    """A local minimum of the first column can worsen the outer sum of two columns."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0] ** 2, 100 * (x[:, 0] - 0.75) ** 2)),
        [1.0],
        [0.0],
        [1.0],
    )
    options = SimulatedAnnealingOptions(
        local_solver="nelder-mead",
        local_options=NelderMeadOptions(evaluation=EvaluationOptions(scalarizer=lambda f: f[:, 0])),
        block_size=1,
        max_iterations=1,
        rng=7,
    )
    result = simulated_annealing(problem, options=options)
    (run,) = result.local_runs
    assert run.result.status is OptimizationStatus.CONVERGED
    assert run.result.objective_value < 1e-10
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    np.testing.assert_array_equal(result.point, run.start)
    assert result.objective_value == pytest.approx(result.merit_function(result.point)[0])
    assert result.objective_value < result.merit_function(run.result.point)[0]
    assert result.counts.objective == run.counts.objective + 3
    assert result.counts.subproblems == 1
    limited = simulated_annealing(problem, options=replace(options, max_evaluations=5))
    assert limited.status is OptimizationStatus.MAX_EVALUATIONS
    assert limited.counts.objective == 5 and limited.local_runs[0].counts.objective == 2
    assert limited.local_runs[0].result.status is OptimizationStatus.MAX_EVALUATIONS
    assert np.isfinite(limited.local_runs[0].result.merit_function(limited.point)[0])


def test_invalid_annealing_settings_fail_before_sampling() -> None:
    """Invalid scales, distributions and local options cannot enter the cooling loop."""
    with pytest.raises(ValueError, match="visiting_q"):
        SimulatedAnnealingOptions(visiting_q=3.0)
    with pytest.raises(ValueError, match="initial_temperature"):
        SimulatedAnnealingOptions(initial_temperature=np.inf)
    with pytest.raises(ValueError, match="local_solver"):
        SimulatedAnnealingOptions(local_options=NelderMeadOptions())
    with pytest.raises(ValueError, match="local_solver"):
        SimulatedAnnealingOptions(local_solver="sampling")
