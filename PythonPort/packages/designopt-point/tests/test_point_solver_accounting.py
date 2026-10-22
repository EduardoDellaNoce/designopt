"""Check evaluation counts, hard budgets, stop callbacks, and history retention across solvers.

Independent callback counters include initial evaluations, derivative probes, and final checks.
The accounting boundary also measures the elapsed time of the call.
A hard budget stops before a callback row exceeds the cap and keeps the best captured design.
Callbacks see every iteration. Retained history keeps stride checkpoints and the last iteration.
Final feasibility uses each configured residual channel and its tolerance.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point import EvaluationBudgetExceededError, solve
from designopt.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designopt.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designopt.point.methods.conjugate_gradient import conjugate_gradient
from designopt.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designopt.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
from designopt.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSOptions,
    limited_memory_bfgs,
)
from designopt.point.methods.modified_newton import ModifiedNewtonOptions, modified_newton
from designopt.point.methods.nelder_mead import NelderMeadOptions, nelder_mead
from designopt.point.methods.pareto_search import ParetoSearchOptions, pareto_search
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designopt.point.methods.sequential_linear_programming import (
    SlpOptions,
    sequential_linear_programming,
)
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.methods.trust_region import TrustRegionOptions, trust_region
from designopt.point.options import LocalOptions, PopulationOptions
from designopt.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    LineSearchResult,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)


def _shifted_bowl(initial: object = np.array([[-1.5, 1.5]])) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl."""

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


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


@pytest.mark.parametrize("solver", [scipy_minimize, sequential_linear_programming])
def test_counts_cover_actual_objective_and_constraint_rows(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Returned counts include initial, Jacobian, callback, and final checking work.

    The same boundary reports the wall-clock time of the call as a finite nonnegative number.
    """
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}

    def objective(points: np.ndarray) -> np.ndarray:
        rows["objective"] += len(points)
        batches["objective"] += 1
        return (points[:, 0] - 0.7) ** 2

    def inequality(points: np.ndarray) -> np.ndarray:
        rows["constraints"] += len(points)
        batches["constraints"] += 1
        return points[:, :1] - 0.8

    problem = OptimizationProblem(
        objective, [[0.2]], Bounds([0.0], [1.0]), NonlinearConstraints(inequality=inequality)
    )
    options = (
        SlpOptions(max_iterations=1)
        if solver is sequential_linear_programming
        else ScipyMinimizeOptions(scipy_options={"maxiter": 2})
    )
    result = solver(problem, options=options)
    assert result.counts.objective == rows["objective"]
    assert result.counts.constraints == rows["constraints"]
    assert result.counts.objective_batches == batches["objective"]
    assert result.counts.constraint_batches == batches["constraints"]
    assert rows["objective"] > 0 and rows["constraints"] > 0
    assert result.elapsed_seconds is not None
    assert 0.0 <= result.elapsed_seconds < np.inf


@pytest.mark.parametrize(
    "solver,controls",
    [
        (steepest_descent, LocalOptions),
        (conjugate_gradient, LocalOptions),
        (quasi_newton, LocalOptions),
        (modified_newton, ModifiedNewtonOptions),
        (differential_evolution, DifferentialEvolutionOptions),
        (sampling_optimization, SamplingOptions),
    ],
)
def test_counts_match_rows_seen_by_separate_callbacks(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
) -> None:
    """Objective and independent constraint callback rows include final validation."""
    observed = {"objective": 0, "inequality": 0, "equality": 0}

    def objective(x: FloatArray) -> FloatArray:
        """Count controlled objective rows."""
        observed["objective"] += len(x)
        return x[:, 0] ** 2

    def inequality(x: FloatArray) -> FloatArray:
        """Count controlled inequality callback rows."""
        observed["inequality"] += len(x)
        return x[:, 0] - 1.0

    def equality(x: FloatArray) -> FloatArray:
        """Count controlled equality callback rows."""
        observed["equality"] += len(x)
        return np.zeros(len(x))

    problem = OptimizationProblem(
        objective,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=inequality, equality=equality),
    )
    options = (
        controls(max_evaluations=3, batch_size=2)
        if controls is SamplingOptions
        else controls(max_iterations=1)
    )
    result = solver(problem, options=options)
    assert result.counts.objective == observed["objective"]
    assert result.counts.constraints == observed["inequality"] + observed["equality"]
    assert result.counts.objective_batches is not None
    assert result.counts.constraint_batches is not None


@pytest.mark.parametrize(
    "solver,controls",
    [
        (steepest_descent, LocalOptions),
        (conjugate_gradient, LocalOptions),
        (quasi_newton, LocalOptions),
        (modified_newton, ModifiedNewtonOptions),
        (differential_evolution, DifferentialEvolutionOptions),
    ],
)
@pytest.mark.parametrize("tolerance,residual,expected", [(1e-10, 5e-7, False), (1e-3, 5e-5, True)])
@pytest.mark.parametrize("channel", ["inequality", "equality"])
def test_final_feasibility_uses_both_configured_channels(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
    tolerance: float,
    residual: float,
    expected: bool,
    channel: str,
) -> None:
    """Strict and relaxed residual tolerances determine final feasibility separately."""
    constraints = NonlinearConstraints(
        inequality=lambda x: np.full(len(x), residual if channel == "inequality" else -1.0),
        equality=lambda x: np.full(len(x), residual if channel == "equality" else 0.0),
        tolerance=tolerance,
    )
    problem = OptimizationProblem(
        lambda x: np.zeros(len(x)), [[0.5]], Bounds([0.0], [1.0]), constraints
    )
    result = solver(problem, options=controls(max_iterations=1))
    assert result.feasible is expected
    assert result.success is expected
    assert result.status is (
        OptimizationStatus.CONVERGED if expected else OptimizationStatus.INFEASIBLE
    )


@pytest.mark.parametrize(
    "method",
    ["sampling", "pareto_search", "bayesian", "steepest_descent", "differential_evolution"],
)
def test_budget_stop_is_never_success(method: str) -> None:
    """A run that ends at its iteration or evaluation budget is not a success.

    The problems have no constraints, so every returned design or archive is feasible.
    ``feasible`` then marks a usable incumbent, while the MAX_* status and ``success=False``
    state that no convergence rule held. An explicit sampling sweep evaluates its whole
    planned set, so it is an evaluation-budget stop too.
    """
    scalar = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [0.8], [0.0], [1.0]
    )
    result: OptimizationResult | MultiobjectiveOptimizationResult
    if method == "sampling":
        result = sampling_optimization(
            scalar, options=SamplingOptions(points=np.array([[0.0], [0.5], [1.0]]))
        )
    elif method == "pareto_search":
        tradeoff = OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
            [[0.0], [1.0]],
            [0.0],
            [1.0],
        )
        result = pareto_search(
            tradeoff,
            options=ParetoSearchOptions(max_iterations=2, population_size=4, rng=default_rng(5)),
        )
    elif method == "bayesian":
        result = bayesian_optimization(
            scalar, options=BayesianOptions(initial_evaluations=1, max_iterations=0)
        )
    elif method == "steepest_descent":
        result = steepest_descent(scalar, options=LocalOptions(max_iterations=1))
    else:
        result = differential_evolution(
            scalar,
            options=DifferentialEvolutionOptions(
                max_iterations=1, population_size=5, rng=default_rng(7)
            ),
        )
    assert result.status in (OptimizationStatus.MAX_ITERATIONS, OptimizationStatus.MAX_EVALUATIONS)
    assert result.feasible
    assert not result.success


def test_hard_budget_reports_nonconvergence_without_exceeding_callback_rows() -> None:
    """A rejected next batch retains a captured feasible incumbent (best candidate so far) and
    actual work.
    """
    observed = []

    def objective(points: np.ndarray) -> np.ndarray:
        observed.extend(points[:, 0])
        return points[:, 0] ** 2

    problem = OptimizationProblem(
        objective, [[0.5]], Bounds([-1.0], [1.0]), evaluation_budget=EvaluationBudget(objective=1)
    )
    with pytest.raises(EvaluationBudgetExceededError) as caught:
        scipy_minimize(problem)
    outcome = caught.value
    assert len(observed) == outcome.rows["objective"] == 1
    assert outcome.status.value == "max_evaluations"
    np.testing.assert_allclose(outcome.incumbent_point, [0.5], atol=1e-12)
    assert outcome.incumbent_objective == pytest.approx(0.25)


def test_native_budget_includes_derivative_and_line_search_rows() -> None:
    """A Python method's numerical work shares the same actual-row cap."""
    rows = []

    def objective(points: np.ndarray) -> np.ndarray:
        rows.extend(points[:, 0])
        return points[:, 0] ** 2

    problem = OptimizationProblem(
        objective, [[0.5]], Bounds([-1.0], [1.0]), evaluation_budget=EvaluationBudget(objective=3)
    )
    with pytest.raises(EvaluationBudgetExceededError) as caught:
        steepest_descent(problem, options=LocalOptions(max_iterations=3))
    assert len(rows) == caught.value.rows["objective"] <= 3


def test_hard_budget_reuses_captured_final_feasibility() -> None:
    """A verified final candidate does not need another constraint row at the cap.

    Previously evaluated constraints can certify the captured candidate without additional model
    work.
    """
    rows = {"objective": 0, "constraints": 0}

    def objective(points: np.ndarray) -> np.ndarray:
        """Evaluate the quadratic objective and observe actual callback rows."""
        rows["objective"] += len(points)
        return points[:, 0] ** 2

    def inequality(points: np.ndarray) -> np.ndarray:
        """Evaluate the one controlled satisfied inequality output group."""
        rows["constraints"] += len(points)
        return points[:, 0] - 1.0

    def solver(problem: OptimizationProblem) -> OptimizationResult:
        """Return one candidate with directly evaluated objective/constraint evidence."""
        point = problem.initial_design[0]
        assert problem.constraints.evaluate(point).feasible()[0]
        value = float(problem.objective(point.reshape(1, -1))[0])
        return OptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=0,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
        )

    problem = OptimizationProblem(
        objective,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(objective=1, constraints=1),
    )
    result = solve(problem, solver)
    assert result.success
    assert result.feasible is True
    assert rows == {"objective": 1, "constraints": 1}
    assert result.counts.objective == rows["objective"]
    assert result.counts.constraints == rows["constraints"]


def test_iterative_solver_families_retain_the_callback_iteration() -> None:
    """Local, population, constrained, sampling, and Bayesian stops share one state."""

    observed: list[IterationRecord] = []

    def stop_after_first(iteration: IterationRecord) -> bool:
        observed.append(iteration)
        return True

    local = steepest_descent(
        _shifted_bowl(),
        options=LocalOptions(max_iterations=5, stop_callback=stop_after_first),
    )
    population = genetic_algorithm(
        _shifted_bowl(),
        options=GeneticAlgorithmOptions(
            max_iterations=5,
            population_size=6,
            rng=default_rng(91),
            stop_callback=stop_after_first,
        ),
    )
    constrained = sequential_linear_programming(
        _active_boundary_problem(),
        options=SlpOptions(max_iterations=5, stop_callback=stop_after_first),
    )
    sampling = sampling_optimization(
        _shifted_bowl(),
        options=SamplingOptions(
            points=np.array([[-1.0, 1.0], [0.0, 0.0]]),
            batch_size=1,
            max_evaluations=2,
            stop_callback=stop_after_first,
        ),
    )
    bayesian_problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.2) ** 2,
        initial_design=np.array([[0.8]]),
        lower=np.array([-1.0]),
        upper=np.array([1.0]),
    )
    bayesian = bayesian_optimization(
        bayesian_problem,
        options=BayesianOptions(
            max_iterations=5,
            initial_evaluations=2,
            trial_batch_size=3,
            rng=default_rng(92),
            stop_callback=stop_after_first,
        ),
    )
    results = (local, population, constrained, sampling, bayesian)
    assert len(observed) == len(results)
    for result, callback_record in zip(results, observed, strict=True):
        assert result.status == OptimizationStatus.STOPPED
        assert not result.success
        assert result.n_iterations == 1
        retained = result.history[-1]
        assert retained.iteration == callback_record.iteration
        assert retained.objective_value == pytest.approx(callback_record.objective_value, abs=5e-8)
        assert_allclose(retained.point, callback_record.point, atol=1e-12)
        assert (retained.evaluation is None) == (callback_record.evaluation is None)
        assert_allclose(result.point, callback_record.point)
        assert result.objective_value == pytest.approx(callback_record.objective_value, abs=5e-8)


_BOWL = OptimizationProblem.from_bounds(
    lambda points: np.sum((points - 0.3) ** 2, axis=1), [0.9, 0.8], [0.0, 0.0], [1.0, 1.0]
)
_ROSENBROCK = OptimizationProblem.from_bounds(
    lambda points: 100 * (points[:, 1] - points[:, 0] ** 2) ** 2 + (1 - points[:, 0]) ** 2,
    [-1.2, 1.0],
    [-3.0, -3.0],
    [3.0, 3.0],
)


def _short_step(
    scalar: Callable[[FloatArray], float],
    point: FloatArray,
    direction: FloatArray,
    maximum: float,
) -> LineSearchResult:
    """Accept a fixed small step, so a steepest-descent run never converges early."""
    return LineSearchResult(step_size=min(0.05, maximum), iterations=(), converged=True)


def _run_family(
    family: str, max_iterations: int, stride: int, stop: Callable[[IterationRecord], bool]
) -> OptimizationResult:
    """Run one solver family with an iteration limit and no convergence stop before it."""
    if family == "steepest_descent":
        return steepest_descent(
            _BOWL,
            options=LocalOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                objective_tolerance=0.0,
                stop_callback=stop,
            ),
            line_search=_short_step,
        )
    if family == "trust_region":
        return trust_region(
            _ROSENBROCK,
            options=TrustRegionOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                gradient_tolerance=0.0,
                stop_callback=stop,
            ),
        )
    if family == "limited_memory_bfgs":
        return limited_memory_bfgs(
            _ROSENBROCK,
            options=LimitedMemoryBFGSOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                gradient_tolerance=0.0,
                stop_callback=stop,
            ),
        )
    if family == "nelder_mead":
        return nelder_mead(
            _BOWL,
            options=NelderMeadOptions(
                max_iterations=max_iterations, history_stride=stride, stop_callback=stop
            ),
        )
    if family == "covariance_matrix_adaptation":
        return covariance_matrix_adaptation(
            _BOWL,
            options=CovarianceMatrixAdaptationOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                point_tolerance=0.0,
                objective_tolerance=0.0,
                rng=default_rng(2),
                stop_callback=stop,
            ),
        )
    if family == "genetic_algorithm":
        return genetic_algorithm(
            _BOWL,
            options=GeneticAlgorithmOptions(
                max_iterations=max_iterations,
                history_stride=stride,
                population_size=6,
                rng=default_rng(3),
                stop_callback=stop,
            ),
            convergence_function=lambda state: False,
        )
    return bayesian_optimization(
        _BOWL,
        options=BayesianOptions(
            max_iterations=max_iterations,
            history_stride=stride,
            initial_evaluations=2,
            trial_batch_size=2,
            allow_repeated_evaluations=True,
            rng=default_rng(4),
            stop_callback=stop,
        ),
    )


@pytest.mark.parametrize(
    "family",
    [
        "steepest_descent",
        "trust_region",
        "limited_memory_bfgs",
        "nelder_mead",
        "covariance_matrix_adaptation",
        "genetic_algorithm",
        "bayesian_optimization",
    ],
)
@pytest.mark.parametrize(
    ("count", "stride", "expected"),
    [(0, 3, []), (1, 3, [1]), (5, 3, [1, 3, 5]), (6, 3, [1, 3, 6]), (4, 9, [1, 4])],
)
def test_retained_history_keeps_stride_checkpoints_and_the_last_iteration(
    family: str, count: int, stride: int, expected: list[int]
) -> None:
    """Retention keeps the first iteration, each stride multiple, and the last iteration.

    Every solver family applies the same rule. The stop callback observes every iteration,
    including the omitted ones, and stops the run at ``count`` before the iteration limit. The
    retained last record is the returned design, and ``n_iterations`` counts the omitted
    iterations too. A zero limit runs no iteration.
    """
    observed: list[int] = []

    def stop_at_count(record: IterationRecord) -> bool:
        """Record every completed iteration and stop at ``count``."""
        observed.append(record.iteration)
        return record.iteration == count

    result = _run_family(family, count + 3 if count else 0, stride, stop_at_count)
    assert observed == list(range(1, count + 1))
    assert result.n_iterations == count
    assert [record.iteration for record in result.history] == expected
    if count:
        assert result.status is OptimizationStatus.STOPPED
        assert_allclose(result.history[-1].point, result.point, atol=1e-12)
