"""Check Nelder-Mead, covariance matrix adaptation, pattern search, and sampling optimization.

Covariance matrix adaptation evolution strategy (CMA-ES) samples a Gaussian search distribution.
Rotated quadratics have known minima and test movement across correlated coordinates.
Fixed dimensions and box faces restrict every evaluated design.
Complete polls rank qualified candidates. Incomplete polls cannot claim mesh convergence.
Evaluation budgets and retention limits must keep the actual work and termination cause.
The final feasibility verdict uses the constraint values observed with the accepted objective value.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from designopt.point.evaluation import EvaluationOptions
from designopt.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designopt.point.methods.nelder_mead import NelderMeadOptions, nelder_mead
from designopt.point.methods.pattern_search import PatternSearchOptions, pattern_search
from designopt.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designopt.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import OptimizationResult, OptimizationStatus
from designopt.point.workflow_dispatch import solve


def _active_boundary_problem() -> OptimizationProblem:
    """Return a one-dimensional problem with optimum at the active boundary x=1."""

    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=np.array([0.25]),
        lower=np.array([0.0]),
        upper=np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
        name="active_boundary",
    )


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_nelder_mead_and_cma_reach_a_rotated_quadratic_minimum(
    method: Callable[..., OptimizationResult],
) -> None:
    """Learn correlated curvature and approach a known interior minimum."""

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a rotated anisotropic quadratic with known zero minimum."""
        centered = points - [0.2, -0.4]
        return (centered[:, 0] + centered[:, 1]) ** 2 + 30 * (centered[:, 0] - centered[:, 1]) ** 2

    problem = OptimizationProblem.from_bounds(
        objective=objective, initial_design=[2.0, 2.0], lower=[-2.0, -2.0], upper=[2.0, 2.0]
    )
    if method is covariance_matrix_adaptation:
        result = method(
            problem,
            options=CovarianceMatrixAdaptationOptions(
                rng=np.random.default_rng(12),
            ),
        )
    else:
        result = method(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [0.2, -0.4], atol=2e-5)
    assert result.objective_value < 1e-9
    assert np.all(np.diff(result.objective_history) <= 1e-12)


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_evaluated_designs_respect_bounds_and_fixed_coordinates(
    method: Callable[..., OptimizationResult],
) -> None:
    """Every evaluated design respects faces and fixed coordinates."""
    evaluated: list[NDArray[np.float64]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Collect actual designs and minimize at an upper face."""
        evaluated.append(points.copy())
        return (points[:, 0] - 2) ** 2 + points[:, 2] ** 2

    problem = OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=[0.0, 7.0, 1.0],
        lower=[0.0, 7.0, -1.0],
        upper=[1.0, 7.0, 1.0],
    )
    options = (
        CovarianceMatrixAdaptationOptions(rng=np.random.default_rng(3), max_iterations=600)
        if method is covariance_matrix_adaptation
        else NelderMeadOptions()
    )
    result = method(problem, options=options)
    samples = np.vstack(evaluated)
    assert np.all(problem.bounds.contains(samples))
    np.testing.assert_allclose(samples[:, 1], 7.0)
    np.testing.assert_allclose(result.point, [1.0, 7.0, 0.0], atol=2e-4)
    assert result.counts.objective == samples.shape[0]
    assert result.counts.objective_batches == len(evaluated)


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_all_fixed_box_needs_only_one_evaluation(method: Callable[..., OptimizationResult]) -> None:
    """A singleton feasible domain returns its sole design immediately.

    No free coordinate exists, so the solver evaluates the sole feasible design without taking a
    step.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2, initial_design=[2.0], lower=[2.0], upper=[2.0]
    )
    result = method(problem)
    assert result.success
    assert result.counts.objective == 1
    assert result.n_iterations == 0
    assert result.objective_value == pytest.approx(4.0)


@pytest.mark.parametrize("budget", [1, 2, 4, 7, 12])
def test_nelder_mead_evaluation_budget(budget: int) -> None:
    """Initialization, trial choices, and partial shrinks honor row budgets."""
    samples: list[NDArray[np.float64]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """A plateau makes repeated contraction and shrink necessary."""
        samples.append(points.copy())
        return np.ones(points.shape[0])

    problem = OptimizationProblem.from_bounds(
        objective=objective, initial_design=[0.0, 0.0], lower=[-1.0, -1.0], upper=[1.0, 1.0]
    )
    result = nelder_mead(problem, options=NelderMeadOptions(max_evaluations=budget))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective <= budget
    assert result.counts.objective == np.vstack(samples).shape[0]
    assert not result.success


def test_nelder_mead_reports_expansion_and_shrink_geometry() -> None:
    """Useful expansion and plateau shrinking expose interpretable geometry."""
    expansion_problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.8) ** 2,
        initial_design=[0.1],
        lower=[0.0],
        upper=[1.0],
    )
    expanding = nelder_mead(expansion_problem, options=NelderMeadOptions(max_iterations=1))
    assert expanding.history[0].operation == "expansion"
    assert expanding.objective_value < expanding.initial_objective_value
    plateau_problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.ones(points.shape[0]),
        initial_design=[0.5],
        lower=[0.0],
        upper=[1.0],
    )
    shrinking = nelder_mead(plateau_problem, options=NelderMeadOptions(max_iterations=1))
    record = shrinking.history[0]
    assert record.operation == "shrink"
    assert np.ptp(record.simplex[:, 0]) < np.ptp(record.starting_simplex[:, 0])
    np.testing.assert_allclose(record.trial_objectives, 1.0)
    with pytest.raises(ValueError):
        record.simplex[0, 0] = 0.0


def test_nelder_mead_boundary_initialization_does_not_collapse() -> None:
    """A corner start explores both free dimensions rather than clipping them away."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - [0.2, 0.7]) ** 2, axis=1),
        initial_design=[1.0, 1.0],
        lower=[0.0, 0.0],
        upper=[1.0, 1.0],
    )
    result = nelder_mead(problem, options=NelderMeadOptions(initial_step=1.0))
    assert result.success
    np.testing.assert_allclose(result.point, [0.2, 0.7], atol=1e-5)


def test_cma_covariance_and_sampling_trace() -> None:
    """Covariance remains positive definite while sampled points respect the box."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] + points[:, 1]) ** 2 + 20 * points[:, 1] ** 2,
        initial_design=[0.8, 0.8],
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
    )
    result = covariance_matrix_adaptation(
        problem,
        options=CovarianceMatrixAdaptationOptions(
            rng=np.random.default_rng(9),
            max_iterations=20,
        ),
    )
    for record in result.history:
        assert np.all(np.linalg.eigvalsh(record.covariance) > 0.0)
        np.testing.assert_allclose(record.covariance, record.covariance.T, atol=1e-12)
        assert np.all(problem.bounds.contains(record.population))
        np.testing.assert_allclose(
            record.population_objectives, problem.objective(record.population), atol=1e-12
        )
        assert record.step_size > 0.0
        assert np.all(record.recombination_weights > 0.0)
        assert np.sum(record.recombination_weights) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        result.history[0].covariance[0, 0] = 0.0


def test_cma_complete_generation_budget_and_initial_incumbent() -> None:
    """A best initial point is retained and incomplete generations are not sampled.

    Admit generation work as a complete batch. Keep the incumbent (best candidate so far)
    independently of newly sampled
    candidates.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum(points**2, axis=1),
        initial_design=[0.0, 0.0],
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
    )
    result = covariance_matrix_adaptation(
        problem,
        options=CovarianceMatrixAdaptationOptions(
            population_size=6, max_evaluations=14, rng=np.random.default_rng(1)
        ),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective == 13
    assert result.n_iterations == 2
    np.testing.assert_allclose(result.point, [0.0, 0.0], atol=1e-15)
    assert result.objective_value == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("generations", [0, 3])
def test_cma_result_populations_describe_evaluated_designs(generations: int) -> None:
    """Generic population plots receive initial and final evaluated batches."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 0.2) ** 2, axis=1),
        initial_design=[0.0, 0.0],
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
    )
    result = covariance_matrix_adaptation(
        problem,
        options=CovarianceMatrixAdaptationOptions(
            max_iterations=generations, rng=np.random.default_rng(4)
        ),
    )
    np.testing.assert_allclose(result.initial_population, [[0.0, 0.0]])
    np.testing.assert_allclose(result.initial_population_objectives, [0.08], atol=1e-12)
    np.testing.assert_allclose(
        result.final_population_objectives, problem.objective(result.final_population), atol=1e-12
    )
    assert np.all(problem.bounds.contains(result.final_population))
    if generations:
        np.testing.assert_allclose(result.final_population, result.history[-1].population)
    else:
        np.testing.assert_allclose(result.final_population, [[0.0, 0.0]])


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
@pytest.mark.parametrize("budget", [0, 5])
def test_denied_problem_budget_returns_a_max_evaluations_result(
    method: Callable[..., OptimizationResult], budget: int
) -> None:
    """A denied problem budget batch ends the run with a result instead of an exception.

    A zero budget denies the initial batch, so the initial design returns with a NaN objective.
    A budget of five rows admits the initial evaluation and denies a later batch, so the result
    keeps the best evaluated design and its objective value.
    """

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the squared distance from [0.3, 0.3]."""
        return np.sum((points - 0.3) ** 2, axis=1)

    problem = OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=[0.8, 0.8],
        lower=[0.0, 0.0],
        upper=[1.0, 1.0],
        evaluation_budget=EvaluationBudget(total=budget),
    )
    options = (
        CovarianceMatrixAdaptationOptions(rng=np.random.default_rng(6))
        if method is covariance_matrix_adaptation
        else NelderMeadOptions()
    )
    result = method(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert result.counts.objective <= budget
    if budget == 0:
        np.testing.assert_allclose(result.point, [0.8, 0.8])
        assert np.isnan(result.objective_value)
    else:
        assert result.objective_value == pytest.approx(float(objective(result.point[None])[0]))


def test_nelder_mead_denied_expansion_keeps_the_better_reflection() -> None:
    """A problem budget that denies the expansion still returns the evaluated reflection.

    The initial vertices x=0.1 and x=0.15 and the reflection x=0.2 use the three budget rows.
    The reflection value 0.36 beats the best vertex value 0.4225, so the solver requests an
    expansion, and the budget denies it. The result is the reflection, not the old best vertex.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.8) ** 2,
        initial_design=[0.1],
        lower=[0.0],
        upper=[1.0],
        evaluation_budget=EvaluationBudget(total=3),
    )
    result = nelder_mead(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective == 3
    np.testing.assert_allclose(result.point, [0.2], atol=1e-12)
    assert result.objective_value == pytest.approx(0.36)


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_scalarization_and_zero_iteration_result(method: Callable[..., OptimizationResult]) -> None:
    """Scalarized vector objectives and zero-step requests preserve accounting."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1) ** 2)),
        initial_design=[0.5],
        lower=[0.0],
        upper=[1.0],
    )
    evaluation = EvaluationOptions(scalarizer=lambda values: values[:, 0] + 2 * values[:, 1])
    options = (
        CovarianceMatrixAdaptationOptions(max_iterations=0, evaluation=evaluation)
        if method is covariance_matrix_adaptation
        else NelderMeadOptions(max_iterations=0, evaluation=evaluation)
    )
    result = method(problem, options=options)
    assert result.initial_objective_value == pytest.approx(0.75)
    assert result.n_iterations == 0
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.objective_value <= result.initial_objective_value


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_penalty_merit_reaches_the_constrained_minimum_with_one_constraint_row_per_design(
    method: Callable[..., OptimizationResult],
) -> None:
    """Minimize x**2 subject to 0.5 - x <= 0 with the exact penalty 10 * max(0.5 - x, 0).

    The constrained minimizer is x = 0.5 with multiplier 2 * 0.5 = 1. A merit weight above the
    multiplier makes x = 0.5 the exact minimizer of the merit. Each design sends one objective
    row and one constraint row, and the final check reuses the observed constraint row, so the
    constraint rows equal the objective rows.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[0.9],
        lower=[-1.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=lambda points: 0.5 - points[:, 0]),
    )
    evaluation = EvaluationOptions(inequality_merit_weight=10.0)
    options = (
        CovarianceMatrixAdaptationOptions(evaluation=evaluation, rng=np.random.default_rng(3))
        if method is covariance_matrix_adaptation
        else NelderMeadOptions(evaluation=evaluation)
    )
    result = method(problem, options=options)
    assert result.feasible is True
    assert_allclose(result.point, [0.5], atol=1e-5)
    assert result.counts.constraints == result.counts.objective


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
@pytest.mark.parametrize("columns", [1, 2], ids=["scalar_objective", "vector_objective"])
def test_fixed_design_qualifies_within_a_two_row_cap(
    method: Callable[..., OptimizationResult], columns: int
) -> None:
    """A fixed design costs one objective row and one constraint row, the whole cap of two.

    The final feasibility check reuses the constraint row observed with the objective, so it
    needs no third row and the run converges at its only design. A two-column objective, which
    the default linear scalarization sums, keeps the same witness: the witness does not depend
    on the number of objective columns.
    """
    traffic = {"objective": 0, "constraints": 0}

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Count objective rows and return x**2, or the columns x**2 and x."""
        traffic["objective"] += points.shape[0]
        values = np.column_stack((points[:, 0] ** 2, points[:, 0]))
        return values[:, :columns]

    def inequality(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Count constraint rows and return 0.5 - x."""
        traffic["constraints"] += points.shape[0]
        return 0.5 - points[:, 0]

    problem = OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=[0.7],
        lower=[0.7],
        upper=[0.7],
        constraints=NonlinearConstraints(inequality=inequality),
    )
    options = (
        CovarianceMatrixAdaptationOptions(max_evaluations=2, rng=np.random.default_rng(3))
        if method is covariance_matrix_adaptation
        else NelderMeadOptions(max_evaluations=2)
    )
    result = method(problem, options=options)
    assert traffic == {"objective": 1, "constraints": 1}
    assert (result.counts.objective, result.counts.constraints) == (1, 1)
    assert result.objective_value == pytest.approx(0.49 if columns == 1 else 0.49 + 0.7)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.feasible is True
    assert result.success


def test_nelder_mead_qualifies_a_repeated_vertex_by_its_accepted_observation() -> None:
    """A repeated design keeps the constraint witness of its accepted observation.

    The one-dimensional simplex starts at x = 0 and x = 0.25. The reflection of 0.25 through
    the centroid 0 mirrors back to 0.25, so the same coordinates are observed twice. The
    stateful callbacks first return the objective values (1, 2) with the residuals (1, -1), and
    then the objective 0 with the residual 1 for the repeated design. The reflection improves
    the merit, so its observation replaces the vertex and is the accepted observation of the
    returned design. That observation violates the constraint. The earlier feasible
    observation at the same coordinates must not qualify it. The cap of six rows admits the two
    batches and no final query.
    """
    observations: list[tuple[str, list[float], list[float]]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return (1, 2) at the first call and 0 afterwards, and record each output."""
        first = not any(kind == "objective" for kind, _, _ in observations)
        values = np.array([1.0, 2.0]) if first else np.zeros(len(points))
        observations.append(("objective", points[:, 0].tolist(), values.tolist()))
        return values

    def inequality(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return (1, -1) at the first call and 1 afterwards, and record each output."""
        first = not any(kind == "constraint" for kind, _, _ in observations)
        values = np.array([1.0, -1.0]) if first else np.ones(len(points))
        observations.append(("constraint", points[:, 0].tolist(), values.tolist()))
        return values

    problem = OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=[0.0],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=inequality),
    )
    result = nelder_mead(
        problem,
        options=NelderMeadOptions(max_evaluations=6, max_iterations=1, initial_step=0.25),
    )
    assert observations == [
        ("objective", [0.0, 0.25], [1.0, 2.0]),
        ("constraint", [0.0, 0.25], [1.0, -1.0]),
        ("objective", [0.25], [0.0]),
        ("constraint", [0.25], [1.0]),
    ]
    assert_allclose(result.point, [0.25])
    assert result.objective_value == 0.0
    assert result.final_constraints is not None
    assert_allclose(result.final_constraints.inequality, [[1.0]])
    assert result.feasible is False
    assert not result.success
    assert (result.counts.objective, result.counts.constraints) == (3, 3)


@pytest.mark.parametrize(
    "factory, keywords, error",
    [
        (NelderMeadOptions, {"max_iterations": True}, TypeError),
        (NelderMeadOptions, {"initial_step": 0.0}, ValueError),
        (NelderMeadOptions, {"expansion": 1.0}, ValueError),
        (NelderMeadOptions, {"reflection": np.inf}, ValueError),
        (NelderMeadOptions, {"contraction": 1.0}, ValueError),
        (NelderMeadOptions, {"shrink": np.nan}, ValueError),
        (NelderMeadOptions, {"history_stride": 0}, ValueError),
        (CovarianceMatrixAdaptationOptions, {"population_size": 3}, ValueError),
        (CovarianceMatrixAdaptationOptions, {"population_size": 4.5}, TypeError),
        (CovarianceMatrixAdaptationOptions, {"rng": 1.5}, TypeError),
        (CovarianceMatrixAdaptationOptions, {"initial_step_size": np.nan}, ValueError),
        (CovarianceMatrixAdaptationOptions, {"objective_tolerance": -1.0}, ValueError),
        (CovarianceMatrixAdaptationOptions, {"stop_callback": False}, TypeError),
    ],
)
def test_nelder_mead_and_cma_options_reject_invalid_controls(
    factory: Callable[..., object], keywords: dict[str, object], error: type[Exception]
) -> None:
    """Reject controls that would make sampling, geometry, or stopping invalid."""
    with pytest.raises(error, match=next(iter(keywords))):
        factory(**keywords)


def test_pattern_search_converges_and_retains_complete_poll_traces() -> None:
    """Mesh contraction reaches a bounded scalar optimum with inspectable polls."""

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.3) ** 2,
        np.array([0.9]),
        np.array([0.0]),
        np.array([1.0]),
    )
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            max_iterations=50,
            initial_mesh_size=0.25,
            mesh_tolerance=1e-5,
            complete_poll=True,
        ),
    )
    assert result.success
    assert abs(result.point[0] - 0.3) < 2e-3
    assert result.n_iterations > 0
    for record in result.history:
        assert len(record.poll_points) > 0
        assert len(record.poll_points) == len(record.poll_objectives)
        assert_allclose(record.poll_objectives, (record.poll_points[:, 0] - 0.3) ** 2, atol=1e-12)
        assert np.all(problem.bounds.contains(record.poll_points))


def test_pattern_search_uses_feasibility_first_ordering() -> None:
    """An infeasible objective minimizer yields to a feasible bounded point.

    Feasible candidates outrank infeasible candidates before objective values are compared.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.0]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: 0.5 - points[:, [0]]),
    )
    result = solve(
        problem,
        "pattern-search",
        options=PatternSearchOptions(
            max_iterations=40,
            initial_mesh_size=0.25,
            mesh_tolerance=1e-5,
        ),
    )
    assert result.point[0] >= (0.5 - 1e-6)
    assert result.final_constraints.feasible()[0]


@pytest.mark.parametrize("infeasible", [False, True])
def test_complete_poll_ranks_qualified_objectives_without_repeating_threshold(
    infeasible: bool,
) -> None:
    """The values 8 and 7.5 both improve 10 by more than one; select 7.5.

    Equal infeasible residuals preserve the same objective tie-break rule.
    """
    constraints = (
        NonlinearConstraints(inequality=lambda points: np.ones((points.shape[0], 1)))
        if infeasible
        else None
    )
    problem = OptimizationProblem.from_bounds(
        lambda points: 10.0 - 1.25 * points[:, 0] - 56.25 * points[:, 0] ** 2,
        [0.0],
        [-1.0],
        [1.0],
        constraints=constraints,
    )
    result = pattern_search(
        problem,
        options=PatternSearchOptions(complete_poll=True, objective_tolerance=1.0, max_iterations=1),
    )
    np.testing.assert_allclose(result.point, [0.2], atol=1e-12)
    assert result.objective_value == pytest.approx(7.5, abs=1e-12)
    accepted_values = result.history[0].poll_objectives[result.history[0].accepted]
    np.testing.assert_allclose(accepted_values, [7.5], atol=1e-12)


def test_complete_poll_keeps_feasibility_and_violation_priority() -> None:
    """Lower residual violation outranks a lower objective for infeasible candidates."""
    problem = OptimizationProblem.from_bounds(
        lambda points: 10.0 - 1.25 * points[:, 0] - 56.25 * points[:, 0] ** 2,
        [0.0],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: 2.0 - np.abs(points[:, [0]]) + 0.5 * points[:, [0]]
        ),
    )
    result = pattern_search(
        problem,
        options=PatternSearchOptions(complete_poll=True, objective_tolerance=1.0, max_iterations=1),
    )
    np.testing.assert_allclose(result.point, [-0.2], atol=1e-12)
    assert result.objective_value == pytest.approx(8.0, abs=1e-12)
    np.testing.assert_allclose(result.final_constraints.inequality, [[1.7]], atol=1e-12)
    assert not result.success


@pytest.mark.parametrize("complete_poll", [False, True])
def test_budget_truncated_unsuccessful_poll_cannot_claim_mesh_convergence(
    complete_poll: bool,
) -> None:
    """An unexamined improving direction prevents convergence evidence at the row cap."""
    problem = OptimizationProblem.from_bounds(lambda points: -points[:, 0], [0.0], [-1.0], [1.0])
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            complete_poll=complete_poll, max_evaluations=2, mesh_tolerance=0.06
        ),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert result.counts.objective == 2
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)


def test_complete_unsuccessful_poll_can_converge_at_the_exact_row_cap() -> None:
    """A complete unsuccessful poll supplies mesh evidence even when it exhausts the budget."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [0.0], [-1.0], [1.0]
    )
    result = pattern_search(
        problem, options=PatternSearchOptions(max_evaluations=3, mesh_tolerance=0.06)
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success
    assert result.counts.objective == 3
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)


def test_callback_stop_precedes_truncated_poll_budget_status() -> None:
    """A callback can explicitly stop after an incomplete unsuccessful poll."""
    problem = OptimizationProblem.from_bounds(lambda points: -points[:, 0], [0.0], [-1.0], [1.0])
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            max_evaluations=2, mesh_tolerance=0.06, stop_callback=lambda record: True
        ),
    )
    assert result.status is OptimizationStatus.STOPPED
    assert not result.success


def test_pattern_and_sampling_history_caps_preserve_completed_iterations() -> None:
    """A one-record trace retains the endpoint without changing completed work."""
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.4) ** 2, [[0.8]], Bounds([0.0], [1.0]))
    pattern = pattern_search(
        problem, options=PatternSearchOptions(max_iterations=4, history_limit=1)
    )
    sampled = sampling_optimization(
        problem,
        options=SamplingOptions(
            points=np.array([[0.8], [0.6], [0.4], [0.2]]), batch_size=1, history_limit=1
        ),
    )
    for result in (pattern, sampled):
        assert result.n_iterations == 4
        assert len(result.history) <= 1
        assert result.history[-1].iteration == result.n_iterations
        np.testing.assert_allclose(result.history[-1].point, result.point, atol=1e-9)
    np.testing.assert_allclose(sampled.evaluated_points[:, 0], [0.8, 0.6, 0.4, 0.2], atol=1e-9)
    assert sampled.counts.objective == 4


def test_sampling_threshold_stops_on_feasible_point() -> None:
    """Batched sampling only applies the threshold to feasible samples."""

    points = np.array([[1.5], [0.75], [0.25], [1.0]])
    problem = _active_boundary_problem()
    result = sampling_optimization(
        problem,
        options=SamplingOptions(
            points=points,
            max_evaluations=4,
            batch_size=2,
            objective_threshold=2.0,
        ),
    )
    assert result.status == OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.point[0] <= 1.0
    assert result.evaluated_points.shape[0] == 2


def test_sampling_prefers_feasibility_and_stops_at_threshold() -> None:
    """A feasible threshold candidate stops evaluation after the configured batch."""

    feasible_problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.0]),
        np.array([0.0]),
        np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: 1.0 - points[:, [0]]),
    )
    feasible = sampling_optimization(
        feasible_problem,
        options=SamplingOptions(
            points=np.array([[0.0], [1.0], [2.0], [3.0]]),
            objective_threshold=1.1,
            batch_size=2,
        ),
    )
    assert_allclose(feasible.point, np.array([1.0]))
    assert feasible.evaluated_points.shape == (2, 1)
    assert feasible.status == OptimizationStatus.OBJECTIVE_THRESHOLD


def test_sampling_reports_infeasible_fallback_minimum() -> None:
    """An infeasible sample set returns its known raw minimum with its completion status.

    The three supplied points are fewer than ``max_evaluations``, so the sweep completes.
    """

    impossible = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([2.0]),
        np.array([0.0]),
        np.array([2.0]),
        constraints=NonlinearConstraints(inequality=lambda points: np.ones((points.shape[0], 1))),
    )
    fallback = sampling_optimization(
        impossible,
        options=SamplingOptions(points=np.array([[2.0], [0.0], [1.0]])),
    )
    assert_allclose(fallback.point, np.array([0.0]))
    assert fallback.status == OptimizationStatus.EVALUATIONS_COMPLETED


def test_explicit_sweep_rows_outside_the_bounds_are_diagnostics_not_candidates() -> None:
    """Sweep mode evaluates outside points without projection, but they stay infeasible.

    The outside point 2.0 has the lower objective, yet the feasible inside point 0.0 is the
    incumbent. The outside point also reaches the threshold 0 without stopping the sweep.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 2.0) ** 2,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
    )
    result = sampling_optimization(
        problem,
        options=SamplingOptions(
            points=np.array([[2.0], [0.0]]),
            outside_points="sweep",
            batch_size=1,
            objective_threshold=0.0,
        ),
    )
    assert_allclose(result.evaluated_points[:, 0], [2.0, 0.0])
    assert_allclose(result.point, [0.0])
    assert result.objective_value == pytest.approx(4.0, abs=1e-12)
    assert result.feasible
    assert result.status is OptimizationStatus.EVALUATIONS_COMPLETED


def test_sampling_caps_supplied_points_and_names_the_completed_sweep() -> None:
    """``max_evaluations`` caps supplied points; a shorter sweep reports EVALUATIONS_COMPLETED.

    The solver validates every supplied point first, then processes the first
    ``max_evaluations`` rows. A positive-infinity threshold accepts the first batch that
    contains a feasible design.
    """
    problem = OptimizationProblem(lambda x: x[:, 0], [[0.5]], Bounds([0.0], [1.0]))
    points = np.array([[0.8], [0.5], [0.1]])
    capped = sampling_optimization(
        problem, options=SamplingOptions(points=points, max_evaluations=1)
    )
    assert capped.counts.objective == 1
    assert_allclose(capped.point, [0.8])
    assert capped.status is OptimizationStatus.MAX_EVALUATIONS
    with pytest.raises(ValueError, match="points"):
        sampling_optimization(
            problem, options=SamplingOptions(points=np.array([[0.5], [2.0]]), max_evaluations=1)
        )
    complete = sampling_optimization(problem, options=SamplingOptions(points=points))
    assert complete.status is OptimizationStatus.EVALUATIONS_COMPLETED
    assert not complete.success and not complete.budget_exhausted
    assert_allclose(complete.point, [0.1])
    first_feasible = sampling_optimization(
        problem, options=SamplingOptions(points=points, batch_size=1, objective_threshold=np.inf)
    )
    assert first_feasible.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert first_feasible.success
    assert first_feasible.counts.objective == 1


def test_sampling_outside_points_require_explicit_sweep_and_batch_size_is_effective() -> None:
    """Default containment rejects outside queries and sweep batches control actual work."""
    batches = []
    problem = OptimizationProblem(
        lambda x: batches.append(len(x)) or x[:, 0] ** 2, [[0.0]], Bounds([0.0], [1.0])
    )
    with pytest.raises(ValueError, match="points"):
        sampling_optimization(problem, options=SamplingOptions(points=np.array([[2.0]])))
    result = sampling_optimization(
        problem,
        options=SamplingOptions(
            points=np.array([[0.0], [0.5], [1.0], [2.0]]), outside_points="sweep", batch_size=2
        ),
    )
    assert batches == [2, 2]
    assert result.counts.objective == 4
    np.testing.assert_allclose(result.evaluated_objectives, [0.0, 0.25, 1.0, 4.0], atol=1e-9)


def test_sampling_initial_record_belongs_to_the_first_evaluated_row() -> None:
    """An explicit sampling sweep pairs its initial point with that row's value."""
    from designopt.point.methods.sampling_optimization import SamplingOptions, sampling_optimization

    problem = OptimizationProblem(lambda points: -points[:, 0], [[0.5]], Bounds([0.0], [1.0]))
    result = sampling_optimization(
        problem, options=SamplingOptions(points=np.array([[0.0], [0.8]]))
    )
    np.testing.assert_allclose(result.initial_point, [0.0], atol=1e-12)
    assert result.initial_objective_value == pytest.approx(0.0, abs=1e-12)


def test_sampling_injection_receives_remaining_count_and_uses_square_root_batches() -> None:
    """Custom sampling options are forwarded, and the default batch has ceil(sqrt(n)) rows.

    The default batch size does not depend on the threshold, so four planned rows give two
    callback batches of two rows each.
    """

    objective_batches = []
    sampling_requests = []

    def objective(points: np.ndarray) -> np.ndarray:
        objective_batches.append(points.copy())
        return points[:, 0] ** 2

    def sampler(
        _problem: OptimizationProblem,
        count: int,
        _generator: object,
        options: object,
    ) -> np.ndarray:
        sampling_requests.append((count, options))
        return np.array([[-1.0], [0.0], [1.0]])

    problem = OptimizationProblem.from_bounds(
        objective,
        np.array([0.5]),
        np.array([-2.0]),
        np.array([2.0]),
    )
    result = sampling_optimization(
        problem,
        options=SamplingOptions(max_evaluations=4),
        sampling_function=sampler,
        sampling_options={"offset": 2},
    )
    assert sampling_requests
    assert all(count == 3 and payload == {"offset": 2} for count, payload in sampling_requests)
    assert [len(batch) for batch in objective_batches] == [2, 2]
    assert_allclose(np.sort(np.vstack(objective_batches)[:, 0]), [-1.0, 0.0, 0.5, 1.0], atol=1e-12)
    assert_allclose(result.evaluated_objectives, result.evaluated_points[:, 0] ** 2, atol=1e-12)
    assert result.n_iterations == 2
    assert_allclose(result.point, np.array([0.0]))


def test_sampling_budget_options_reject_invalid_domains() -> None:
    """Reject nonpositive and fractional sampling budgets before optimization."""

    for invalid in (
        lambda: SamplingOptions(max_evaluations=0),
        lambda: SamplingOptions(max_evaluations=1.5),
        lambda: SamplingOptions(batch_size=0),
        lambda: SamplingOptions(batch_size=1.5),
    ):
        with pytest.raises((TypeError, ValueError)):
            invalid()
