"""Check nested barrier rejection and constraint-row scale invariance.

Controlled samples contain one feasible design and rejected barrier designs.
Analytic quadratic optima check that constraint residual units do not change solutions.
Positive row scaling preserves the feasible set and changes only multiplier units.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from functools import partial

import numpy as np
import pytest

from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._constrained import StationarityOptions
from designopt.point.methods.active_set import solve_quadratic_program
from designopt.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designopt.point.methods.penalty_barrier import PenaltyOptions, penalty_barrier
from designopt.point.problem import (
    Bounds,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designopt.point.program_models import QuadraticProgram


@pytest.mark.parametrize("value", [np.nan, -np.inf, 1j])
def test_penalized_values_reject_undefined_arithmetic(value: float | complex) -> None:
    """Explicit rejection values still reject undefined, negative-infinite, and complex results.

    Positive infinity excludes designs from a strict barrier domain.
    The other values cannot rank designs.
    """
    with pytest.raises((TypeError, ValueError), match="penalized objective"):
        PenalizedObjectiveValues(np.array([value]))


def test_nested_evaluation_preserves_explicit_barrier_rejection() -> None:
    """A marked rejection remains positive infinity through a second objective evaluator.

    Raw numeric infinity remains invalid because model outputs must stay finite.
    """
    problem = OptimizationProblem(
        lambda points: PenalizedObjectiveValues(np.where(points[:, 0] < 0.0, np.inf, 2.0)),
        [[0.5]],
        Bounds([-1.0], [1.0]),
    )
    values, records = ObjectiveEvaluator(problem).evaluate([[-0.5], [0.5]])
    assert np.isposinf(values[0])
    assert values[1] == pytest.approx(2.0, abs=1e-12)
    assert np.isposinf(records[0].objective)
    assert np.isposinf(ObjectiveEvaluator(problem).scalar([-0.5]))
    raw_problem = OptimizationProblem(
        lambda points: np.full(len(points), np.inf), [[0.5]], problem.bounds
    )
    with pytest.raises(ValueError, match="objective"):
        ObjectiveEvaluator(raw_problem).scalar([0.5])


def test_barrier_continuation_rejects_samples_and_retains_feasible_seed() -> None:
    """A declared partial of differential evolution keeps a feasible seed beside rejected rows.

    With zero inner generations, comparison alone must reject infinite transformed objectives.
    """
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda points: -points[:, :1]),
    )
    inner = partial(
        differential_evolution,
        options=DifferentialEvolutionOptions(population_size=3, max_iterations=0),
        sampling_function=lambda problem, count, generator, options: np.full((count, 1), -0.5),
    )
    inner.supports_infinite_objective = True  # type: ignore[attr-defined]
    result = penalty_barrier(
        problem,
        base_optimizer=inner,
        barrier=True,
        options=PenaltyOptions(max_iterations=2, stationarity=StationarityOptions(verify=False)),
    )
    np.testing.assert_allclose(result.point, [0.5], atol=1e-12)
    assert result.objective_value == pytest.approx(0.25, abs=1e-12)
    assert bool(result.final_constraints.feasible()[0])
    assert np.any(np.isposinf(result.history[0].inner_result.initial_population_objectives))
    assert np.isfinite(result.history[0].inner_result.objective_value)


def test_default_barrier_solver_accepts_a_feasible_fixed_design() -> None:
    """The default solver supports a barrier problem without extra capability configuration.

    Fixed bounds leave only x=0.5, so the original objective is exactly its square.
    """
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([0.5], [0.5]),
        NonlinearConstraints(inequality=lambda points: -points[:, :1]),
    )
    result = penalty_barrier(
        problem,
        barrier=True,
        options=PenaltyOptions(max_iterations=1, stationarity=StationarityOptions(verify=False)),
    )
    assert result.objective_value == pytest.approx(0.25, abs=1e-12)
    assert bool(result.final_constraints.feasible()[0])


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("equality", [False, True])
def test_qp_row_units_preserve_the_constrained_optimum(scale: float, equality: bool) -> None:
    """The analytic optimum x=0.5 remains fixed when constraint rows change units.

    The gradient at x=0.5 is -1, so its row multiplier times scale must equal 1.
    """
    row = np.array([[scale]])
    rhs = np.array([0.5 * scale])
    program = QuadraticProgram(
        np.array([[1.0]]),
        np.array([-2.0]),
        1.0,
        Bounds([0.0], [2.0]),
        inequality_matrix=None if equality else row,
        inequality_rhs=None if equality else rhs,
        equality_matrix=row if equality else None,
        equality_rhs=rhs if equality else None,
    )
    result = solve_quadratic_program(program, [0.25])
    assert result.success
    np.testing.assert_allclose(result.point, [0.5], atol=1e-9)
    assert result.objective_value == pytest.approx(0.25, abs=1e-9)
    multiplier = result.equality_multipliers[0] if equality else result.inequality_multipliers[0]
    assert scale * multiplier == pytest.approx(1.0, abs=1e-9)
