# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Nelder-Mead, covariance matrix adaptation, pattern search, and sampling optimization.

Covariance matrix adaptation evolution strategy (CMA-ES) samples a Gaussian search distribution.
Rotated quadratics have known minima and test movement across correlated coordinates.
Fixed dimensions and box faces restrict every evaluated design.
Complete polls rank qualified candidates. Incomplete polls cannot claim mesh convergence.
Evaluation budgets and retention limits must keep the actual work and termination cause.
The final feasibility verdict uses the constraint values observed with the accepted objective value.

Here, feasible means that the configured optimization constraints are satisfied.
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
from designoptpy.point.methods.pattern_search import PatternSearchOptions, pattern_search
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
    """Return a one-dimensional problem with optimum at the active boundary x=1.

    This function takes no arguments.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The domain is [0, 3], started at 0.25, with inequality x <= 1. The unconstrained
    minimum two projects to constrained optimum one with objective one.
    """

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
    """Learn correlated curvature and approach a known interior minimum.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``nelder_mead``, ``covariance_matrix_adaptation``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The rotated sum of positive squares vanishes only at (0.2, -0.4). Both methods
    should approach this interior optimum with nonincreasing incumbent values.

    Regression: Prevent rotated curvature from defeating the known interior quadratic minimum.
    """

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a rotated anisotropic quadratic with known zero minimum.

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        NDArray[np.float64]
            One output row per input design. The values are ``(centered[:, 0] + centered[:, 1])
            ** 2 + 30 * (centered[:, 0] - centered[:, 1]) ** 2``.

        Notes
        -----
        The centered coordinates are measured from (0.2, -0.4). Positive squares of two
        independent rotated directions vanish together only at that minimum.
        """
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
    """Every evaluated design respects faces and fixed coordinates.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``nelder_mead``, ``covariance_matrix_adaptation``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    On [0, 1] x {7} x [-1, 1], projection of the unconstrained bowl gives (1, 7, 0).
    Every sampled callback row must respect that same domain.

    Regression: Prevent trial evaluation from leaving box faces or moving fixed coordinates.
    """
    evaluated: list[NDArray[np.float64]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Collect actual designs and minimize at an upper face.

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 3), for the stated polynomial or
            residual callback.

        Returns
        -------
        NDArray[np.float64]
            Callback values ``(points[:, 0] - 2) ** 2 + points[:, 2] ** 2``, with one
            output row per input design.

        Notes
        -----
        The domain is [0, 1] x {7} x [-1, 1]. Its constrained minimum is (1, 7, 0),
        independent of the fixed coordinate.
        """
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

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``nelder_mead``, ``covariance_matrix_adaptation``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    No free coordinate exists, so the solver evaluates the sole feasible design
    without taking a step.

    Regression: Prevent singleton domains from doing work beyond their sole evaluation.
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
    """Initialization, trial choices, and partial shrinks honor row budgets.

    Parameters
    ----------
    budget : int
        Nonnegative callback-row cap for the selected budget boundary, or None for
        no cap in a fixture. Cases: ``1``, ``2``, ``4``, ``7``, ``12``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A plateau forces contractions and shrinks, including partial work near a cap.
    Every actual objective row must be counted without exceeding the requested
    budget.

    Regression: Prevent simplex initialization or partial shrinks from exceeding row caps.
    """
    samples: list[NDArray[np.float64]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """A plateau makes repeated contraction and shrink necessary.

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        NDArray[np.float64]
            Callback values ``np.ones(points.shape[0])``, with one output row per input
            design.

        Notes
        -----
        A constant objective makes reflection and contraction unable to improve. The
        method must then shrink, exposing partial-shrink budget handling.
        """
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
    """Useful expansion and plateau shrinking expose interpretable geometry.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    An improving reflection may justify expansion. A constant plateau instead forces
    geometric shrinkage; literal trial values and read-only simplex arrays preserve
    that evidence.

    Regression: Prevent expansion or shrink records from losing geometric or cost evidence.
    """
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
    """A rank check every ten updates keeps a run whose simplex never loses rank.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The weighted quadratic keeps a full-rank simplex, so the rank test never triggers a
    rebuild. Fewer tests then change no update. The interval must be a positive integer.

    Regression: Prevent the rank-check interval from changing updates when the simplex keeps its
    rank, or from accepting a zero interval.
    """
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
    assert "rebuild" not in {record.operation for record in every.history}
    np.testing.assert_array_equal(sparse.point, every.point)
    with pytest.raises(ValueError, match="rank_check_interval"):
        NelderMeadOptions(rank_check_interval=0)


def test_nelder_mead_boundary_initialization_does_not_collapse() -> None:
    """A corner start explores both free dimensions rather than clipping them away.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A corner start leaves no room for an outward positive offset. Initialization
    must create inward distinct vertices so both coordinates can reach the interior
    minimizer (0.2, 0.7).

    Regression: Prevent clipped corner initialization from collapsing free simplex directions.
    """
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
    """Covariance remains positive definite while sampled points respect the box.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A Gaussian sampling covariance must remain symmetric positive definite. Positive
    normalized recombination weights and a positive step size define a valid next
    sampling distribution.

    Regression: Prevent invalid covariance, weights, step sizes, or sampled population values.
    """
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

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The method admits generation work only as a complete batch. It keeps the incumbent
    (best candidate so far) independently of newly sampled candidates.

    Regression: Prevent incomplete generations or lost superior initial incumbents.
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
    """Generic population plots receive initial and final evaluated batches.

    Parameters
    ----------
    generations : int
        Number of requested complete covariance-adaptation generations: zero or
        three. Cases: ``0``, ``3``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Generic population rendering uses evaluated initial and final rows. A zero-
    generation result keeps the evaluated start, while a positive run ends with its
    last evaluated population.

    Regression: Prevent retained populations from describing unevaluated or mismatched rows.
    """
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
    """A denied problem budget batch ends the run with a result instead of an
    exception.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``nelder_mead``, ``covariance_matrix_adaptation``.
    budget : int
        Nonnegative callback-row cap for the selected budget boundary, or None for
        no cap in a fixture. Cases: ``0``, ``5``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A zero budget denies the initial batch, so the initial design returns with a NaN
    objective. A budget of five rows admits the initial evaluation and denies a
    later batch, so the result keeps the best evaluated design and its objective
    value.

    Regression: Prevent denied batches from raising or discarding accepted values.
    """

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the squared distance from [0.3, 0.3].

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        NDArray[np.float64]
            Callback values ``np.sum((points - 0.3) ** 2, axis=1)``, with one output row
            per input design.

        Notes
        -----
        The nonnegative squared distance vanishes at (0.3, 0.3). This formula
        independently checks accepted values when a later batch is denied.
        """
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
    """A problem budget that denies the expansion still returns the evaluated
    reflection.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The initial vertices x=0.1 and x=0.15 and the reflection x=0.2 use the three
    budget rows. The reflection value 0.36 beats the best vertex value 0.4225, so
    the solver requests an expansion, and the budget denies it. The result is the
    reflection, not the old best vertex.

    Regression: Prevent a denied expansion from discarding a better reflection already evaluated.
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
    """Scalarized vector objectives and zero-step requests preserve accounting.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``nelder_mead``, ``covariance_matrix_adaptation``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At x = 0.5, x**2 + 2*(x - 1)**2 is 0.75. A zero iteration request may initialize
    evaluations but must not report completed optimization iterations.

    Regression: Prevent zero iterations from losing scalarization or inventing completed work.
    """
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
    """Minimize x**2 subject to 0.5 - x <= 0 with the exact penalty 10 * max(0.5 - x,
    0).

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``nelder_mead``, ``covariance_matrix_adaptation``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The constrained minimizer is x = 0.5 with multiplier 2 * 0.5 = 1. A merit weight
    above the multiplier makes x = 0.5 the exact minimizer of the merit. Each design
    sends one objective row and one constraint row, and the final check reuses the
    observed constraint row, so the constraint rows equal the objective rows.

    Regression: Prevent lost exact-penalty minima or duplicated constraint evaluation rows.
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
        CovarianceMatrixAdaptationOptions(
            evaluation=evaluation, rng=np.random.default_rng(3), constraint_selection="scalar-merit"
        )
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
    """A fixed design costs one objective row and one constraint row, the whole cap of
    two.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``nelder_mead``, ``covariance_matrix_adaptation``.
    columns : int
        Number of objective columns, one or two; default scalarization sums the
        retained columns. Cases: ``1``, ``2``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The final feasibility check reuses the constraint row observed with the
    objective, so it needs no third row and the run converges at its only design. A
    two-column objective, which the default linear scalarization sums, keeps the
    same witness: the witness does not depend on the number of objective columns.

    Regression: Prevent fixed-design qualification from requesting a redundant third row.
    """
    traffic = {"objective": 0, "constraints": 0}

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Count objective rows and return x**2, or the columns x**2 and x.

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        NDArray[np.float64]
            Objective matrix of shape (n_rows, columns): x**2 alone, or x**2 followed by
            x.

        Notes
        -----
        The literal output is ``values[:, :columns]``.
        """
        traffic["objective"] += points.shape[0]
        values = np.column_stack((points[:, 0] ** 2, points[:, 0]))
        return values[:, :columns]

    def inequality(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Count constraint rows and return 0.5 - x.

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        NDArray[np.float64]
            Callback values ``0.5 - points[:, 0]``, with one output row per input
            design.

        Notes
        -----
        The inequality requires x >= 0.5. At the fixed design x = 0.7, the residual is
        -0.2 and needs no repeated qualification row.
        """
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

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The one-dimensional simplex starts at x = 0 and x = 0.25. The reflection of 0.25
    through the centroid 0 mirrors back to 0.25, so the same coordinates are
    observed twice. The stateful callbacks first return the objective values (1, 2)
    with the residuals (1, -1), and then the objective 0 with the residual 1 for the
    repeated design. The reflection improves the merit, so its observation replaces
    the vertex and is the accepted observation of the returned design. That
    observation violates the constraint. The earlier feasible observation at the
    same coordinates must not qualify it. The cap of six rows admits the two batches
    and no final query.

    Regression: Prevent old feasible observations from qualifying accepted infeasible vertices.
    """
    observations: list[tuple[str, list[float], list[float]]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return (1, 2) at the first call and 0 afterwards, and record each output.

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        NDArray[np.float64]
            Objective vector [1, 2] on the first two-row call, then zero for each later
            row. Append each observed design/value pair locally.

        Notes
        -----
        Repeated coordinates have deliberately different objective observations. The
        accepted lower-cost reflection must carry its own constraint observation.
        """
        first = not any(kind == "objective" for kind, _, _ in observations)
        values = np.array([1.0, 2.0]) if first else np.zeros(len(points))
        observations.append(("objective", points[:, 0].tolist(), values.tolist()))
        return values

    def inequality(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return (1, -1) at the first call and 1 afterwards, and record each output.

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        NDArray[np.float64]
            Residual vector [1, -1] on the first two-row call, then one per later row.
            Append each observed design/residual pair locally.

        Notes
        -----
        The repeated reflected vertex receives a violated residual despite an earlier
        feasible residual at the same coordinate. Coordinate equality does not identify
        the accepted observation.
        """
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


def test_nelder_mead_deferred_witness_keeps_the_path_and_calls_constraints_once() -> None:
    """A deferred constraint witness keeps the simplex path and calls the constraints once.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The default merit gives the constraint zero weight, so the simplex comparisons do not read
    the residuals. The deferred run must therefore return the same vertex, objective value, and
    operations as the default run, and call the inequality callback only once, at the returned
    vertex. The inequality ``x0 <= 0.2`` is violated near the unconstrained minimum 0.3, so the
    final call must give the INFEASIBLE verdict. A positive penalty constant makes the merit read
    the residuals, so the options reject the deferred witness with it.

    Regression: Prevent the deferred witness from changing the simplex path, from calling the
    constraints at trials, or from accepting a merit that reads the residuals.
    """
    constraint_rows: list[NDArray[np.float64]] = []

    def inequality(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the design rows and return ``x0 - 0.2``.

        Parameters
        ----------
        points : NDArray[np.float64]
            Finite real design rows, shape (n_rows, 2).

        Returns
        -------
        NDArray[np.float64]
            Residual ``points[:, 0] - 0.2`` per row; positive values violate the constraint.
        """
        constraint_rows.append(points.copy())
        return points[:, 0] - 0.2

    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 0.3) ** 2 * [1.0, 2.0], axis=1),
        initial_design=[0.9, 0.9],
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
        constraints=NonlinearConstraints(inequality=inequality),
    )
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
    assert deferred.feasible is False
    assert deferred.status is default.status
    with pytest.raises(ValueError, match="defer_constraint_witness"):
        NelderMeadOptions(
            defer_constraint_witness=True, evaluation=EvaluationOptions(penalty_constant=1.0)
        )


def test_nelder_mead_initial_simplex_records_follow_the_evaluation_order() -> None:
    """The retained initial simplex keeps the construction order and only complete observations.

    This test takes no arguments. Its fixture is also the cross-implementation reference vector
    ``G340-nelder-mead-initial-simplex.json``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The start ``[0.25, 3.0]`` on ``[0, 1] x [0, 4]`` has normalized coordinates ``[0.25, 0.75]``.
    The first step moves coordinate 0 up by 0.05 (toward the farther face), so vertex 1 is
    ``[0.3, 3.0]``. The second step moves coordinate 1 down by 0.05 of the width 4, so vertex 2
    is ``[0.25, 2.8]``. With ``max_iterations=0`` no update sorts them. One design costs two rows
    (objective and constraint), so a cap of four rows evaluates two vertices and a cap of one row
    evaluates none. The default merit adds no constraint term, so each value is the objective,
    and each record holds the default squared inequality penalty ``max(c, 0)**2``.

    Regression: the records lose the construction order, include a vertex without a complete
    observation, or change the run.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Return ``(x0 - 0.3)**2 + 2 * (x1 - 1)**2`` for each row.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            Objective of each row, shape (n_rows,).
        """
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
    vertices = np.array([[0.25, 3.0], [0.3, 3.0], [0.25, 2.8]])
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
    """Reject controls that would make sampling, geometry, or stopping invalid.

    Parameters
    ----------
    factory : type[NelderMeadOptions] | type[CovarianceMatrixAdaptationOptions]
        Options constructor selected by pytest to validate the accompanying invalid
        control. Cases: ``NelderMeadOptions``,
        ``CovarianceMatrixAdaptationOptions``.
    keywords : dict[str, bool | int | float]
        Deliberately invalid keyword values. The test checks the named field and
        documented exception family. Cases: ``{'max_iterations': True}``,
        ``{'initial_step': 0.0}``, ``{'expansion': 1.0}``, ``{'reflection':
        np.inf}``, ``{'contraction': 1.0}``, ``{'shrink': np.nan}``,
        ``{'history_stride': 0}``, ``{'population_size': 3}``, ``{'population_size':
        4.5}``, ``{'rng': 1.5}``, ``{'initial_step_size': np.nan}``,
        ``{'objective_tolerance': -1.0}``, ``{'stop_callback': False}``.
    error : type[Exception]
        Expected exception class or message fragment for the selected invalid-domain
        case. Cases: ``TypeError``, ``ValueError``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Reflection/expansion/contraction controls define simplex geometry. Population
    size, random-generator type, tolerance, and stop-callback controls must
    separately satisfy their documented domains.

    Regression: Prevent invalid geometry, sampling, or stopping controls from being accepted.
    """
    with pytest.raises(error, match=next(iter(keywords))):
        factory(**keywords)


def test_pattern_search_converges_and_retains_complete_poll_traces() -> None:
    """Mesh contraction reaches a bounded scalar optimum with inspectable polls.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Complete polls evaluate admissible mesh directions before accepting the best.
    Each retained poll coordinate must have its own analytic squared-objective
    value.

    Regression: Prevent mesh searches from losing complete poll coordinates or costs.
    """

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

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Feasible candidates outrank infeasible candidates before objective values are
    compared.

    Regression: Prevent a lower infeasible objective from outranking a feasible poll candidate.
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

    Parameters
    ----------
    infeasible : bool
        True adds equal positive violations so objective ranking is tested among
        infeasible candidates. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Equal infeasible residuals preserve the same objective tie-break rule.

    Regression: Prevent repeated improvement thresholds when ranking already qualified polls.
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
    """Lower residual violation outranks a lower objective for infeasible candidates.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Both poll candidates remain infeasible. The negative direction has smaller
    residual 1.7, so it wins despite cost eight being worse than the other
    candidate's 7.5.

    Regression: Prevent better costs from outranking lower violation in infeasible polls.
    """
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


def test_batch_poll_selects_the_same_rows_with_one_call_per_poll() -> None:
    """A batched complete poll gives the run of the row-by-row complete poll in fewer calls.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The objective is deterministic and row-wise, so one batch returns the values of single-row
    calls. The ranking then accepts the same rows. Each poll is one objective call, plus one call
    at the start. The first-improvement poll stops early, so it cannot batch its rows.

    Regression: Prevent the batch poll from changing the accepted rows or calling per row.
    """
    calls: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the batch size and return a coupled quadratic.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            ``(x0 - 0.3)**2 + (x1 + 0.2)**2 + 0.5 * x0 * x1`` per row.
        """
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
    assert len(calls) == 1 + len(batched.history) < row_calls
    with pytest.raises(ValueError, match="complete_poll"):
        PatternSearchOptions(batch_poll=True)


def test_poll_rows_are_distinct_and_in_lexicographic_order() -> None:
    """A poll at a bound with a signed zero lists its distinct rows in lexicographic order.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The start ``[1, -0, 0.5]`` lies on the upper bound of the first coordinate, so its plus row
    clips back to the start and is dropped. Five rows remain. ``numpy.unique`` sorts rows
    lexicographically and removes duplicates, so it must return the poll rows unchanged. The
    untouched second coordinate keeps its signed zero.

    Regression: Prevent the poll construction from changing the row order, keeping a clipped
    duplicate of the start, or rewriting untouched coordinates.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), [1.0, -0.0, 0.5], [-1.0] * 3, [1.0] * 3
    )
    result = pattern_search(
        problem, options=PatternSearchOptions(complete_poll=True, max_iterations=1)
    )
    rows = result.history[0].poll_points
    assert rows.shape == (5, 3)
    np.testing.assert_array_equal(rows, np.unique(rows, axis=0))
    untouched = rows[:, 1] == 0.0
    assert np.all(np.signbit(rows[untouched, 1]))


@pytest.mark.parametrize("complete_poll", [False, True])
def test_budget_truncated_unsuccessful_poll_cannot_claim_mesh_convergence(
    complete_poll: bool,
) -> None:
    """An unexamined improving direction prevents convergence evidence at the row cap.

    Parameters
    ----------
    complete_poll : bool
        Whether pattern search requests all poll directions instead of stopping
        after improvement. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The cap admits the start and only one poll row. An unexamined improving
    direction remains, so an unsuccessful partial poll supplies no mesh-convergence
    certificate.

    Regression: Prevent incomplete unsuccessful polls from claiming mesh convergence at a row cap.
    """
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
    """A complete unsuccessful poll supplies mesh evidence even when it exhausts the
    budget.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The quadratic is already minimal at zero. Evaluating both directions completes
    an unsuccessful poll, so a small enough mesh certifies convergence exactly at
    the third row.

    Regression: Prevent exact cap hits from hiding convergence evidence from complete polls.
    """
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
    """A callback can explicitly stop after an incomplete unsuccessful poll.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The callback observes the completed partial poll and explicitly requests
    termination. That user stop has priority over the competing row-budget status.

    Regression: Prevent a truncated-poll budget status from overriding an explicit stop callback.
    """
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
    """A one-record trace retains the endpoint without changing completed work.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A history limit affects storage only. Four completed iterations remain four, and
    sampling's full evaluated-row table remains available beside a one-record
    history.

    Regression: Prevent history caps from losing completed work or evaluated sampling rows.
    """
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
    """Batched sampling only applies the threshold to feasible samples.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first two-row batch contains an infeasible lower cost and a feasible
    threshold candidate. Only the feasible candidate can trigger the objective
    threshold.

    Regression: Prevent an infeasible threshold hit from terminating a sampling batch.
    """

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
    """A feasible threshold candidate stops evaluation after the configured batch.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The lower-cost row zero violates x >= 1. Feasible row one reaches the threshold
    and stops after the first configured two-row batch.

    Regression: Prevent a better infeasible sample from replacing the feasible threshold candidate.
    """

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
    """An infeasible sample set returns its known raw minimum with its completion
    status.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The three supplied points are fewer than ``max_evaluations``, so the sweep
    completes.

    All residuals equal one, so none is feasible. The fallback still minimizes the
    raw square over supplied rows and reports completion of their shorter explicit
    sweep.

    Regression: Prevent infeasible sweeps from losing raw minima or completion status.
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
    """Sweep mode evaluates outside points without projection, but they stay
    infeasible.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The outside point 2.0 has the lower objective, yet the feasible inside point 0.0
    is the incumbent. The outside point also reaches the threshold 0 without
    stopping the sweep.

    Regression: Prevent outside sweep rows from becoming feasible or meeting stop thresholds.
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
    """``max_evaluations`` caps supplied points; a shorter sweep reports
    EVALUATIONS_COMPLETED.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The solver validates every supplied point first, then processes the first
    ``max_evaluations`` rows. A positive-infinity threshold accepts the first batch
    that contains a feasible design.

    Regression: Prevent ignored sweep caps, full-point validation, or completion statuses.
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
    """Default containment rejects outside queries and sweep batches control actual
    work.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Outside-point evaluation requires explicit sweep mode. A requested batch size
    two must group four supplied diagnostic rows into exactly two callback calls.

    Regression: Prevent outside samples from bypassing sweep consent or batch-size controls.
    """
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
    """An explicit sampling sweep pairs its initial point with that row's value.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The sweep begins at its first supplied row zero, not the problem's original
    start 0.5. Its initial objective must therefore be zero for -x.

    Regression: Prevent the initial sampling record from pairing a design with another cost.
    """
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
    """Custom sampling options are forwarded, and the default batch has ceil(sqrt(n))
    rows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The default batch size does not depend on the threshold, so four planned rows
    give two callback batches of two rows each.

    Regression: Prevent ignored sampler payloads, remaining counts, or square-root batches.
    """

    objective_batches = []
    sampling_requests = []

    def objective(points: FloatArray) -> FloatArray:
        """Record each objective batch and return x**2 per row.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, 0] ** 2``, with one output row per input design.

        Notes
        -----
        The planned rows include zero, whose squared objective is the analytic minimum.
        Batch copies reveal the default square-root grouping.
        """
        objective_batches.append(points.copy())
        return points[:, 0] ** 2

    def sampler(
        _problem: OptimizationProblem,
        count: int,
        _generator: np.random.Generator,
        options: dict[str, int],
    ) -> FloatArray:
        """Record the requested row count and options, then return three fixed sampling
        rows.

        Parameters
        ----------
        _problem : OptimizationProblem
            Bounded one-variable problem passed to the sampler; this literal sampler
            does not inspect it.
        count : int
            Requested number of generated rows after the supplied start; this fixture
            records and expects three.
        _generator : np.random.Generator
            Local NumPy Generator passed by the sampling interface; this deterministic
            sampler does not draw from it.
        options : dict[str, int]
            Captured sampler payload, {'offset': 2}; the sampler records it without
            changing its literal rows.

        Returns
        -------
        FloatArray
            Fixed design rows [[-1], [0], [1]], shape (3, 1), independent of the random
            generator.

        Notes
        -----
        The supplied start 0.5 plus these three rows form four planned samples. The
        default ceil(sqrt(4)) batch size gives two batches of two.

        The literal output is ``np.array([[-1.0], [0.0], [1.0]])``.
        """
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
    """Reject fractional sampling budgets and nonpositive or fractional batch sizes.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Row and batch counts represent discrete work. A fractional count cannot define a valid
    sampling plan, and a batch needs at least one row. A zero ``max_evaluations`` is valid: it
    evaluates nothing and reports a budget stop, so it is not part of this test.

    Regression: Prevent fractional sampling row budgets and nonpositive or fractional batches.
    """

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
    """Rounding collapse is not convergence, and a small start mesh does not end an improving run.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    With x = 1 and a relative mesh of 1e-300, every poll step rounds to the current design. A
    fixed box has no motion to test, so it alone converges without a poll. A start mesh at the
    tolerance with an improving poll must keep searching, and the search ends only after an
    unsuccessful complete poll.

    Regression: A collapsed poll and an accepted poll at a small mesh both reported CONVERGED.
    """
    free = OptimizationProblem.from_bounds(lambda x: (x[:, 0] - 3.0) ** 2, [1.0], [0.0], [2.0])
    collapsed = pattern_search(free, options=PatternSearchOptions(initial_mesh_size=1e-300))
    assert collapsed.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not collapsed.success
    fixed = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1.0], [1.0], [1.0])
    assert pattern_search(fixed).status is OptimizationStatus.CONVERGED
    tiny = pattern_search(
        free,
        options=PatternSearchOptions(
            initial_mesh_size=1e-6, mesh_tolerance=1e-6, max_iterations=2000
        ),
    )
    assert tiny.status is OptimizationStatus.CONVERGED
    assert not np.any(tiny.history[-1].accepted)
    assert tiny.point[0] == pytest.approx(2.0)
