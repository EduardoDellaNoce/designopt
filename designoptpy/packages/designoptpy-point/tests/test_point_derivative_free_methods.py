# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Nelder-Mead, pattern search, sampling optimization, and the covariance matrix
adaptation evolution strategy (CMA-ES).
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designoptpy.point.methods.nelder_mead import NelderMeadOptions, nelder_mead
from designoptpy.point.methods.pattern_search import (
    PatternSearchIteration,
    PatternSearchOptions,
    pattern_search,
)
from designoptpy.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import OptimizationResult, OptimizationStatus
from designoptpy.point.workflow_dispatch import solve


def _active_boundary_problem() -> OptimizationProblem:
    """Return min (x - 2)^2 on [0, 3] subject to x <= 1 from 0.25; the optimum is x = 1."""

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
    """Nelder-Mead and CMA-ES reach the interior minimum of a rotated quadratic."""

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a rotated quadratic whose two squares vanish together only at (0.2, -0.4)."""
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
    """Every evaluated design stays in the box and keeps the fixed coordinate."""
    evaluated: list[NDArray[np.float64]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the evaluated designs and return (x0 - 2)^2 + x2^2."""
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
    # Projecting the unconstrained minimum (2, 7, 0) onto the box gives (1, 7, 0).
    np.testing.assert_allclose(result.point, [1.0, 7.0, 0.0], atol=2e-4)
    assert result.counts.objective == samples.shape[0]
    assert result.counts.objective_batches == len(evaluated)


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_all_fixed_box_needs_only_one_evaluation(method: Callable[..., OptimizationResult]) -> None:
    """A box with no free coordinate costs one evaluation and no iteration."""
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
    """Nelder-Mead counts every objective row and never exceeds the evaluation budget."""
    samples: list[NDArray[np.float64]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the rows and return a plateau, which forces contractions and partial shrinks."""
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
    """Nelder-Mead records an improving expansion and a plateau shrink with read-only geometry."""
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


def test_nelder_mead_sparse_rank_checks_keep_a_nondegenerate_run() -> None:
    """Sparse rank checks keep the run of a full-rank simplex, and a zero interval is rejected."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 0.3) ** 2 * [1.0, 2.0, 3.0], axis=1),
        initial_design=[0.9, 0.9, 0.9],
        lower=[-1.0] * 3,
        upper=[1.0] * 3,
    )
    every = nelder_mead(problem, options=NelderMeadOptions(max_iterations=80))
    sparse = nelder_mead(
        problem, options=NelderMeadOptions(max_iterations=80, rank_check_interval=10)
    )
    assert [record.operation for record in sparse.history] == [
        record.operation for record in every.history
    ]
    # The weighted quadratic keeps a full-rank simplex, so no rank check triggers a rebuild.
    assert "rebuild" not in {record.operation for record in every.history}
    np.testing.assert_array_equal(sparse.point, every.point)
    with pytest.raises(ValueError, match="rank_check_interval"):
        NelderMeadOptions(rank_check_interval=0)


def test_nelder_mead_boundary_initialization_does_not_collapse() -> None:
    """A corner start builds inward vertices and reaches the interior minimizer (0.2, 0.7)."""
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
    """CMA-ES keeps a symmetric positive definite covariance and samples inside the box."""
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
    """CMA-ES samples only complete generations and keeps a best initial incumbent."""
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
    # The start and two generations of six use 13 rows; a third generation would exceed 14.
    assert result.counts.objective == 13
    assert result.n_iterations == 2
    np.testing.assert_allclose(result.point, [0.0, 0.0], atol=1e-15)
    assert result.objective_value == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("generations", [0, 3])
def test_cma_result_populations_describe_evaluated_designs(generations: int) -> None:
    """CMA-ES result populations hold evaluated initial and final rows with their values."""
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
    # The start (0, 0) has the objective 2 * 0.2**2 = 0.08.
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
    """A denied problem budget batch ends the run with MAX_EVALUATIONS instead of an error."""

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the squared distance from (0.3, 0.3)."""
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
    # A zero budget denies the initial batch, so the start returns with a NaN objective.
    # A budget of five admits the start and denies a later batch.
    if budget == 0:
        np.testing.assert_allclose(result.point, [0.8, 0.8])
        assert np.isnan(result.objective_value)
    else:
        assert result.objective_value == pytest.approx(float(objective(result.point[None])[0]))


def test_nelder_mead_denied_expansion_keeps_the_better_reflection() -> None:
    """A budget that denies the expansion still returns the better evaluated reflection."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.8) ** 2,
        initial_design=[0.1],
        lower=[0.0],
        upper=[1.0],
        evaluation_budget=EvaluationBudget(total=3),
    )
    # The vertices 0.1 and 0.15 and the reflection 0.2 use the three rows. The reflection
    # value 0.36 beats the best vertex value 0.4225, so the denied expansion comes next.
    result = nelder_mead(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective == 3
    np.testing.assert_allclose(result.point, [0.2], atol=1e-12)
    assert result.objective_value == pytest.approx(0.36)


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_scalarization_and_zero_iteration_result(method: Callable[..., OptimizationResult]) -> None:
    """Zero iterations evaluate the scalarized start and report no completed iteration."""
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
    # At x = 0.5 the scalarized objective x**2 + 2 (x - 1)**2 is 0.75.
    assert result.initial_objective_value == pytest.approx(0.75)
    assert result.n_iterations == 0
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.objective_value <= result.initial_objective_value


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_penalty_merit_reaches_the_constrained_minimum_with_one_constraint_row_per_design(
    method: Callable[..., OptimizationResult],
) -> None:
    """The exact penalty merit reaches x = 0.5 with one constraint row per objective row."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[0.9],
        lower=[-1.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=lambda points: 0.5 - points[:, 0]),
    )
    # The multiplier at x = 0.5 is 2 * 0.5 = 1. A merit weight above it makes x = 0.5 the
    # exact minimizer of the merit.
    evaluation = EvaluationOptions(inequality_merit_weight=10.0)
    options = (
        CovarianceMatrixAdaptationOptions(
            evaluation=evaluation, rng=np.random.default_rng(3), constraint_selection="scalar-merit"
        )
        if method is covariance_matrix_adaptation
        else NelderMeadOptions(evaluation=evaluation)
    )
    result = method(problem, options=options)
    assert result.feasible is True
    assert_allclose(result.point, [0.5], atol=1e-5)
    # The final check reuses the observed constraint row, so it adds no row.
    assert result.counts.constraints == result.counts.objective


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
@pytest.mark.parametrize("columns", [1, 2], ids=["scalar_objective", "vector_objective"])
def test_fixed_design_qualifies_within_a_two_row_cap(
    method: Callable[..., OptimizationResult], columns: int
) -> None:
    """A fixed design qualifies with one objective row and one constraint row, a cap of two."""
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
    # The final check reuses the constraint row observed with the objective, so no third row
    # is needed. The number of objective columns does not change this witness.
    assert traffic == {"objective": 1, "constraints": 1}
    assert (result.counts.objective, result.counts.constraints) == (1, 1)
    assert result.objective_value == pytest.approx(0.49 if columns == 1 else 0.49 + 0.7)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.feasible is True
    assert result.success


def test_nelder_mead_qualifies_a_repeated_vertex_by_its_accepted_observation() -> None:
    """A repeated design is qualified by its accepted observation, not an older feasible one."""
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
        # The simplex is 0 and 0.25. The reflection of 0.25 through the centroid 0 mirrors back to
        # 0.25, so the same design is observed twice. The reflection improves the merit and replaces
        # the vertex, but its residual 1 violates the constraint. Six rows admit two batches and no
        # final query.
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


def test_nelder_mead_deferred_witness_keeps_the_path_and_calls_constraints_once() -> None:
    """A deferred constraint witness keeps the simplex path and calls the constraints once."""
    constraint_rows: list[NDArray[np.float64]] = []

    def inequality(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the design rows and return ``x0 - 0.2``."""
        constraint_rows.append(points.copy())
        return points[:, 0] - 0.2

    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 0.3) ** 2 * [1.0, 2.0], axis=1),
        initial_design=[0.9, 0.9],
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
        constraints=NonlinearConstraints(inequality=inequality),
    )
    # The default merit gives the constraint zero weight, so the residuals do not steer the
    # simplex.
    default = nelder_mead(problem, options=NelderMeadOptions(max_iterations=60))
    constraint_rows.clear()
    deferred = nelder_mead(
        problem, options=NelderMeadOptions(max_iterations=60, defer_constraint_witness=True)
    )
    np.testing.assert_array_equal(deferred.point, default.point)
    assert deferred.objective_value == default.objective_value
    assert [record.operation for record in deferred.history] == [
        record.operation for record in default.history
    ]
    assert len(constraint_rows) == 1
    np.testing.assert_array_equal(constraint_rows[0], [deferred.point])
    assert deferred.counts.constraints == 1
    assert deferred.counts.objective == default.counts.objective
    assert deferred.final_constraints is not None
    assert_allclose(deferred.final_constraints.inequality, [[deferred.point[0] - 0.2]])
    # The constraint x0 <= 0.2 is violated near the unconstrained minimum 0.3.
    assert deferred.feasible is False
    assert deferred.status is default.status
    # A positive penalty constant makes the merit read the residuals.
    with pytest.raises(ValueError, match="defer_constraint_witness"):
        NelderMeadOptions(
            defer_constraint_witness=True, evaluation=EvaluationOptions(penalty_constant=1.0)
        )


def test_nelder_mead_initial_simplex_records_follow_the_evaluation_order() -> None:
    """The initial simplex records keep the construction order and only complete observations."""

    def objective(points: FloatArray) -> FloatArray:
        """Return ``(x0 - 0.3)**2 + 2 * (x1 - 1)**2`` for each row."""
        return (points[:, 0] - 0.3) ** 2 + 2.0 * (points[:, 1] - 1.0) ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        [[0.25, 3.0]],
        [0.0, 0.0],
        [1.0, 4.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: points[:, 0] + points[:, 1] - 3.0
        ),
    )
    # The fixture is also the cross-implementation reference G340-nelder-mead-initial-simplex.json.
    # The start [0.25, 3] on [0, 1] x [0, 4] has normalized coordinates [0.25, 0.75]. Vertex 1
    # moves x0 up by 0.05 toward the farther face; vertex 2 moves x1 down by 0.05 * 4 = 0.2.
    vertices = np.array([[0.25, 3.0], [0.3, 3.0], [0.25, 2.8]])
    # max_iterations=0 sorts no vertex. One design costs two rows (objective and constraint),
    # so the cap 4 evaluates two vertices and the cap 1 evaluates none.
    for cap, rows, status in (
        (10_000, 3, OptimizationStatus.MAX_ITERATIONS),
        (4, 2, OptimizationStatus.MAX_EVALUATIONS),
        (1, 0, OptimizationStatus.MAX_EVALUATIONS),
    ):
        result = nelder_mead(
            problem,
            options=NelderMeadOptions(
                max_iterations=0, max_evaluations=cap, retain_evaluations=True
            ),
        )
        assert result.status is status
        assert result.initial_simplex is not None
        assert result.initial_simplex_objectives is not None
        assert result.initial_simplex_evaluations is not None
        assert result.initial_simplex.shape == (rows, 2)
        np.testing.assert_array_equal(result.initial_simplex, vertices[:rows])
        np.testing.assert_array_equal(result.initial_simplex_objectives, objective(vertices[:rows]))
        assert len(result.initial_simplex_evaluations) == rows
        for record, row, value in zip(
            result.initial_simplex_evaluations,
            result.initial_simplex,
            result.initial_simplex_objectives,
            strict=True,
        ):
            np.testing.assert_array_equal(record.point, row)
            assert record.objective == value
            assert record.constraints is not None
            residual = float(record.constraints.inequality[0, 0])
            assert_allclose(residual, row[0] + row[1] - 3.0, rtol=1e-15)
            # The default merit adds no constraint term; the record holds the penalty max(c, 0)**2.
            assert_allclose(record.inequality_penalty, max(residual, 0.0) ** 2, rtol=1e-15)
        if rows:
            assert result.initial_simplex_objectives[0] == result.initial_objective_value

    retained = nelder_mead(
        problem, options=NelderMeadOptions(max_iterations=0, retain_evaluations=True)
    )
    default = nelder_mead(problem, options=NelderMeadOptions(max_iterations=0))
    assert default.initial_simplex is None
    assert default.initial_simplex_objectives is None
    assert default.initial_simplex_evaluations is None
    np.testing.assert_array_equal(default.point, retained.point)
    assert default.objective_value == retained.objective_value
    assert default.status is retained.status
    assert default.counts == retained.counts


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
    factory: type[NelderMeadOptions] | type[CovarianceMatrixAdaptationOptions],
    keywords: dict[str, bool | int | float],
    error: type[Exception],
) -> None:
    """Nelder-Mead and CMA-ES options reject invalid geometry, sampling, and stop controls."""
    with pytest.raises(error, match=next(iter(keywords))):
        factory(**keywords)


def test_pattern_search_converges_and_retains_complete_poll_traces() -> None:
    """Pattern search converges to x = 0.3 and keeps every complete poll with its values."""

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
    """Pattern search prefers a feasible design to an infeasible lower objective."""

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
    """A complete poll selects the best qualified objective, with or without equal violations."""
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
    # The poll values 8 at x = -0.2 and 7.5 at x = 0.2 both improve 10 by more than the
    # tolerance 1. The ranking takes 7.5 without a second threshold test.
    np.testing.assert_allclose(result.point, [0.2], atol=1e-12)
    assert result.objective_value == pytest.approx(7.5, abs=1e-12)
    accepted_values = result.history[0].poll_objectives[result.history[0].accepted]
    np.testing.assert_allclose(accepted_values, [7.5], atol=1e-12)


def test_complete_poll_keeps_feasibility_and_violation_priority() -> None:
    """Among infeasible poll candidates, a lower violation outranks a lower objective."""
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
    # x = -0.2 has the residual 1.7 and the cost 8; x = 0.2 has the residual 1.9 and the cost 7.5.
    np.testing.assert_allclose(result.point, [-0.2], atol=1e-12)
    assert result.objective_value == pytest.approx(8.0, abs=1e-12)
    np.testing.assert_allclose(result.final_constraints.inequality, [[1.7]], atol=1e-12)
    assert not result.success


def test_batch_poll_selects_the_same_rows_with_one_call_per_poll() -> None:
    """A batched complete poll repeats the row-by-row run with one objective call per poll."""
    calls: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the batch size and return a coupled quadratic."""
        calls.append(points.shape[0])
        return (
            (points[:, 0] - 0.3) ** 2
            + (points[:, 1] + 0.2) ** 2
            + 0.5 * points[:, 0] * points[:, 1]
        )

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.8, 0.8],
        [-1.0, -1.0],
        [1.0, 1.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.5),
    )
    rows = pattern_search(
        problem, options=PatternSearchOptions(complete_poll=True, max_iterations=6)
    )
    row_calls = len(calls)
    calls.clear()
    batched = pattern_search(
        problem,
        options=PatternSearchOptions(complete_poll=True, batch_poll=True, max_iterations=6),
    )
    np.testing.assert_array_equal(batched.point, rows.point)
    for batch_record, row_record in zip(batched.history, rows.history, strict=True):
        np.testing.assert_array_equal(batch_record.poll_objectives, row_record.poll_objectives)
        np.testing.assert_array_equal(batch_record.accepted, row_record.accepted)
    assert batched.counts.objective == rows.counts.objective
    # One call at the start, then one call per poll.
    assert len(calls) == 1 + len(batched.history) < row_calls
    # A first-improvement poll stops early, so it cannot batch its rows.
    with pytest.raises(ValueError, match="complete_poll"):
        PatternSearchOptions(batch_poll=True)


@pytest.mark.parametrize("batch", [False, True])
def test_repeated_poll_observations_leave_budget_for_new_designs(batch: bool) -> None:
    """A clipped repeat reuses both values and leaves the last row for the other direction."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.125) ** 2,
        initial_design=[0.125],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=lambda points: 0.0625 - points[:, 0]),
        evaluation_budget=EvaluationBudget(total=8),
    )
    result = pattern_search(
        problem,
        options=PatternSearchOptions(
            initial_mesh_size=0.25,
            mesh_tolerance=0.0625,
            complete_poll=batch,
            batch_poll=batch,
            reuse_poll_values=True,
            max_evaluations=4,
        ),
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.counts.objective == result.counts.constraints == 4
    second = result.history[1]
    assert isinstance(second, PatternSearchIteration)
    assert second.n_reused_values == 1
    assert_allclose(second.poll_points[:, 0], [0.0, 0.25])
    assert_allclose(second.poll_objectives, [0.125**2, 0.125**2])
    assert_allclose(second.poll_violations, [0.0625, 0.0])


def test_poll_rows_are_distinct_and_in_lexicographic_order() -> None:
    """Poll rows at a bound are distinct, in lexicographic order, and keep a signed zero."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), [1.0, -0.0, 0.5], [-1.0] * 3, [1.0] * 3
    )
    result = pattern_search(
        problem, options=PatternSearchOptions(complete_poll=True, max_iterations=1)
    )
    rows = result.history[0].poll_points
    # x0 = 1 lies on its upper bound, so its plus row clips to the start and is dropped.
    assert rows.shape == (5, 3)
    # numpy.unique sorts rows lexicographically and removes duplicates.
    np.testing.assert_array_equal(rows, np.unique(rows, axis=0))
    untouched = rows[:, 1] == 0.0
    assert np.all(np.signbit(rows[untouched, 1]))


@pytest.mark.parametrize("complete_poll", [False, True])
def test_budget_truncated_unsuccessful_poll_cannot_claim_mesh_convergence(
    complete_poll: bool,
) -> None:
    """A poll truncated by the row cap cannot claim mesh convergence."""
    problem = OptimizationProblem.from_bounds(lambda points: -points[:, 0], [0.0], [-1.0], [1.0])
    # The cap admits the start and one poll row. That row does not improve, and the improving
    # direction stays unexamined.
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
    """A complete unsuccessful poll converges even when it uses the last row of the cap."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [0.0], [-1.0], [1.0]
    )
    # x = 0 is the minimum, so the start and two poll rows complete an unsuccessful poll.
    result = pattern_search(
        problem, options=PatternSearchOptions(max_evaluations=3, mesh_tolerance=0.06)
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success
    assert result.counts.objective == 3
    np.testing.assert_allclose(result.point, [0.0], atol=1e-12)


def test_callback_stop_precedes_truncated_poll_budget_status() -> None:
    """A stop callback after a truncated poll gives STOPPED, not the budget status."""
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
    """A history limit of one keeps the last record and changes no completed work."""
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
    """Sampling applies the objective threshold only to feasible samples."""

    # The first batch holds 1.5 (infeasible, cost 0.25) and 0.75 (feasible, cost 1.5625).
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
    """A feasible sample at the threshold beats a lower infeasible sample and stops the run."""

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
    # Row 0 has the lower cost 0 but violates x >= 1; row 1 meets the threshold 1.1.
    assert_allclose(feasible.point, np.array([1.0]))
    assert feasible.evaluated_points.shape == (2, 1)
    assert feasible.status == OptimizationStatus.OBJECTIVE_THRESHOLD


def test_sampling_reports_infeasible_fallback_minimum() -> None:
    """With no feasible sample, sampling returns the raw minimum and EVALUATIONS_COMPLETED."""

    impossible = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([2.0]),
        np.array([0.0]),
        np.array([2.0]),
        constraints=NonlinearConstraints(inequality=lambda points: np.ones((points.shape[0], 1))),
    )
    # Every residual is 1, so no sample is feasible. Three points are fewer than the default
    # max_evaluations, so the sweep completes.
    fallback = sampling_optimization(
        impossible,
        options=SamplingOptions(points=np.array([[2.0], [0.0], [1.0]])),
    )
    assert_allclose(fallback.point, np.array([0.0]))
    assert fallback.status == OptimizationStatus.EVALUATIONS_COMPLETED


def test_explicit_sweep_rows_outside_the_bounds_are_diagnostics_not_candidates() -> None:
    """A sweep evaluates outside rows unprojected but never accepts or stops on them."""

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
    # The outside row 2.0 has the lower objective 0 and meets the threshold 0, but it stays
    # infeasible. The feasible row 0.0 is the incumbent, and the sweep completes.
    assert_allclose(result.point, [0.0])
    assert result.objective_value == pytest.approx(4.0, abs=1e-12)
    assert result.feasible
    assert result.status is OptimizationStatus.EVALUATIONS_COMPLETED


def test_sampling_caps_supplied_points_and_names_the_completed_sweep() -> None:
    """The evaluation cap limits the supplied points; a shorter sweep is EVALUATIONS_COMPLETED."""
    problem = OptimizationProblem(lambda x: x[:, 0], [[0.5]], Bounds([0.0], [1.0]))
    points = np.array([[0.8], [0.5], [0.1]])
    capped = sampling_optimization(
        problem, options=SamplingOptions(points=points, max_evaluations=1)
    )
    assert capped.counts.objective == 1
    assert_allclose(capped.point, [0.8])
    assert capped.status is OptimizationStatus.MAX_EVALUATIONS
    # Every supplied point is validated, also a point beyond the cap.
    with pytest.raises(ValueError, match="points"):
        sampling_optimization(
            problem, options=SamplingOptions(points=np.array([[0.5], [2.0]]), max_evaluations=1)
        )
    complete = sampling_optimization(problem, options=SamplingOptions(points=points))
    assert complete.status is OptimizationStatus.EVALUATIONS_COMPLETED
    assert not complete.success and not complete.budget_exhausted
    assert_allclose(complete.point, [0.1])
    # An infinite threshold accepts the first batch that holds a feasible design.
    first_feasible = sampling_optimization(
        problem, options=SamplingOptions(points=points, batch_size=1, objective_threshold=np.inf)
    )
    assert first_feasible.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert first_feasible.success
    assert first_feasible.counts.objective == 1


def test_sampling_outside_points_require_explicit_sweep_and_batch_size_is_effective() -> None:
    """Outside points need sweep mode, and the batch size sets the callback batches."""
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
    """A sampling sweep pairs its initial point, the first supplied row, with that row's value."""
    from designoptpy.point.methods.sampling_optimization import (
        SamplingOptions,
        sampling_optimization,
    )

    problem = OptimizationProblem(lambda points: -points[:, 0], [[0.5]], Bounds([0.0], [1.0]))
    result = sampling_optimization(
        problem, options=SamplingOptions(points=np.array([[0.0], [0.8]]))
    )
    np.testing.assert_allclose(result.initial_point, [0.0], atol=1e-12)
    assert result.initial_objective_value == pytest.approx(0.0, abs=1e-12)


def test_sampling_injection_receives_remaining_count_and_uses_square_root_batches() -> None:
    """A custom sampler gets its count and options; default batches hold ceil(sqrt(n)) rows."""

    objective_batches = []
    sampling_requests = []

    def objective(points: FloatArray) -> FloatArray:
        """Record each objective batch and return x**2 per row."""
        objective_batches.append(points.copy())
        return points[:, 0] ** 2

    def sampler(
        _problem: OptimizationProblem,
        count: int,
        _generator: np.random.Generator,
        options: dict[str, int],
    ) -> FloatArray:
        """Record the requested count and options, and return three fixed rows."""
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
    # The start 0.5 and the three sampled rows give four rows, so ceil(sqrt(4)) = 2 per batch.
    assert [len(batch) for batch in objective_batches] == [2, 2]
    assert_allclose(np.sort(np.vstack(objective_batches)[:, 0]), [-1.0, 0.0, 0.5, 1.0], atol=1e-12)
    assert_allclose(result.evaluated_objectives, result.evaluated_points[:, 0] ** 2, atol=1e-12)
    assert result.n_iterations == 2
    assert_allclose(result.point, np.array([0.0]))


def test_sampling_budget_options_reject_invalid_domains() -> None:
    """Sampling options reject negative or fractional row budgets and invalid batch sizes."""

    # max_evaluations=0 is valid: it evaluates nothing and reports a budget stop.
    for invalid in (
        lambda: SamplingOptions(max_evaluations=-1),
        lambda: SamplingOptions(max_evaluations=1.5),
        lambda: SamplingOptions(batch_size=0),
        lambda: SamplingOptions(batch_size=1.5),
    ):
        with pytest.raises((TypeError, ValueError)):
            invalid()


def test_pattern_search_reports_rounding_collapse_and_needs_an_unsuccessful_poll_to_converge() -> (
    None
):
    """Rounding collapse is not convergence, and convergence needs an unsuccessful poll."""
    free = OptimizationProblem.from_bounds(lambda x: (x[:, 0] - 3.0) ** 2, [1.0], [0.0], [2.0])
    # At x = 1 a relative mesh of 1e-300 rounds every poll step to the current design.
    collapsed = pattern_search(free, options=PatternSearchOptions(initial_mesh_size=1e-300))
    assert collapsed.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not collapsed.success
    # A fixed box has no motion to test, so it converges without a poll.
    fixed = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1.0], [1.0], [1.0])
    assert pattern_search(fixed).status is OptimizationStatus.CONVERGED
    # A start mesh at the tolerance must keep searching while the polls improve.
    tiny = pattern_search(
        free,
        options=PatternSearchOptions(
            initial_mesh_size=1e-6, mesh_tolerance=1e-6, max_iterations=2000
        ),
    )
    assert tiny.status is OptimizationStatus.CONVERGED
    assert not np.any(tiny.history[-1].accepted)
    assert tiny.point[0] == pytest.approx(2.0)
