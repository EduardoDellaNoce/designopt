# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check evaluation counts, hard budgets, stop callbacks, and history retention across solvers.

Independent callback counters include initial evaluations, derivative probes, and final checks.
The accounting boundary also measures the elapsed time of the call.
A hard total budget stops before a callback row exceeds the cap and keeps the best captured design.
The local gradient methods and the constrained methods return a budget stop as a MAX_EVALUATIONS
result, and a denied final feasibility check leaves feasibility unavailable. Under a finite budget,
the final check reuses the constraint rows observed with the returned design, so it needs no new
row. A result's own record of that design comes first. Observations of one design with
conflicting verdicts certify nothing, so the final check queries again. An objective batch with a
non-finite value still supplies such observations. Sampling and Bayesian
results read the constraint row of their selected observation, also without a budget. A denied
stationarity check or an inner budget stop is not convergence evidence.
Callbacks see every iteration. Retained history keeps stride checkpoints and the last iteration.
Final feasibility uses each configured constraint residual and its tolerance.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.point import EvaluationBudgetExceededError, solve
from designoptpy.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designoptpy.point.methods.augmented_lagrangian import augmented_lagrangian
from designoptpy.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designoptpy.point.methods.conjugate_gradient import conjugate_gradient
from designoptpy.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designoptpy.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designoptpy.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
from designoptpy.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSOptions,
    limited_memory_bfgs,
)
from designoptpy.point.methods.method_of_moving_asymptotes import method_of_moving_asymptotes
from designoptpy.point.methods.modified_newton import modified_newton
from designoptpy.point.methods.nelder_mead import NelderMeadOptions, nelder_mead
from designoptpy.point.methods.pareto_search import ParetoSearchOptions, pareto_search
from designoptpy.point.methods.particle_swarm import ParticleSwarmOptions, particle_swarm
from designoptpy.point.methods.penalty_barrier import penalty_barrier
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designoptpy.point.methods.sequential_linear_programming import (
    SlpOptions,
    sequential_linear_programming,
)
from designoptpy.point.methods.sequential_quadratic_programming import (
    sequential_quadratic_programming,
)
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.methods.trust_region import TrustRegionOptions, trust_region
from designoptpy.point.options import LocalOptions, PopulationOptions
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import (
    ConstrainedOptimizationResult,
    EvaluationCounts,
    IterationRecord,
    LineSearchResult,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl.

    Parameters
    ----------
    initial : ArrayLike, optional
        Finite initial design rows with two coordinates inside [-2, 2] per coordinate.
        The default is [[-1.5, 1.5]].

    Returns
    -------
    OptimizationProblem
        Squared-distance problem on [-2, 2] in each coordinate, with the supplied
        initial rows, minimum at (0.25, -0.5), and no nonlinear constraints.

    Notes
    -----
    The objective is squared distance to (0.25, -0.5) on [-2, 2] in each coordinate.
    The initial rows affect only the start, not the analytic minimizer.
    """

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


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


@pytest.mark.parametrize("solver", [scipy_minimize, sequential_linear_programming])
def test_counts_cover_actual_objective_and_constraint_rows(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Returned counts include initial, Jacobian, callback, and final checking work.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``scipy_minimize``,
        ``sequential_linear_programming``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The same boundary reports the wall-clock time of the call as a finite
    nonnegative number.

    Regression: Prevent callback or derivative work from being omitted from row/batch counts.
    """
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows and batches while evaluating (x - 0.7)**2.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(points[:, 0] - 0.7) ** 2``, with one output row per input
            design.

        Notes
        -----
        On [0, 1], the quadratic minimum is x = 0.7. Independent row and call counters
        include numerical probes and final checks.
        """
        rows["objective"] += len(points)
        batches["objective"] += 1
        return (points[:, 0] - 0.7) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count inequality rows and batches while evaluating x - 0.8.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, :1] - 0.8``, with one output row per input
            design.

        Notes
        -----
        The inequality x <= 0.8 permits the objective minimum x = 0.7. Count each
        requested batch independently of its row count.
        """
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
        (modified_newton, LocalOptions),
        (differential_evolution, DifferentialEvolutionOptions),
        (sampling_optimization, SamplingOptions),
    ],
)
def test_counts_match_rows_seen_by_separate_callbacks(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
) -> None:
    """Objective and independent constraint callback rows include final validation.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``steepest_descent``, ``conjugate_gradient``,
        ``quasi_newton``, ``modified_newton``, ``differential_evolution``,
        ``sampling_optimization``.
    controls : type[LocalOptions | PopulationOptions | SamplingOptions]
        Options constructor matched to the selected solver family. Cases:
        ``LocalOptions``, ``DifferentialEvolutionOptions``, ``SamplingOptions``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent separate constraint calls from losing their individual row counts.
    """
    observed = {"objective": 0, "inequality": 0, "equality": 0}

    def objective(x: FloatArray) -> FloatArray:
        """Count controlled objective rows.

        Parameters
        ----------
        x : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``x[:, 0] ** 2``, with one output row per input design.

        Notes
        -----
        The domain [0, 1] contains the zero minimum at x = 0. Independent counters
        measure only rows admitted to the user callback.
        """
        observed["objective"] += len(x)
        return x[:, 0] ** 2

    def inequality(x: FloatArray) -> FloatArray:
        """Count controlled inequality callback rows.

        Parameters
        ----------
        x : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``x[:, 0] - 1.0``, with one output row per input design.

        Notes
        -----
        The full box [0, 1] satisfies x - 1 <= 0, so this callback changes accounting
        without obstructing the known minimum.
        """
        observed["inequality"] += len(x)
        return x[:, 0] - 1.0

    def equality(x: FloatArray) -> FloatArray:
        """Count controlled equality callback rows.

        Parameters
        ----------
        x : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or residual
            function.

        Returns
        -------
        FloatArray
            Callback values ``np.zeros(len(x))``, with one output row per input design.

        Notes
        -----
        A zero equality holds for every row. Its separate callback must still contribute
        its own work to the constraint total.
        """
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
        (modified_newton, LocalOptions),
        (differential_evolution, DifferentialEvolutionOptions),
    ],
)
@pytest.mark.parametrize("tolerance,residual,expected", [(1e-10, 5e-7, False), (1e-3, 5e-5, True)])
@pytest.mark.parametrize("callback_kind", ["inequality", "equality"])
def test_final_feasibility_uses_both_configured_channels(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
    tolerance: float,
    residual: float,
    expected: bool,
    callback_kind: str,
) -> None:
    """Strict and relaxed residual tolerances determine final feasibility separately.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``steepest_descent``, ``conjugate_gradient``,
        ``quasi_newton``, ``modified_newton``, ``differential_evolution``.
    controls : type[LocalOptions | PopulationOptions | SamplingOptions]
        Options constructor matched to the selected solver family. Cases:
        ``LocalOptions``, ``DifferentialEvolutionOptions``.
    tolerance : float
        Positive configured residual tolerance, applied independently to the
        selected callback kind. Cases: ``1e-10``, ``0.001``.
    residual : float
        Constant residual compared with the selected strict or relaxed tolerance.
        Cases: ``5e-07``, ``5e-05``.
    expected : bool
        Expected output for the selected case, computed from the literal fixture or
        analytic contract. Cases: ``False``, ``True``.
    callback_kind : str
        Inequality or equality residuals whose residual determines final feasibility.
        Cases: ``'inequality'``, ``'equality'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent either constraint residual type from using a different final feasibility
    tolerance.
    """
    constraints = NonlinearConstraints(
        inequality=lambda x: np.full(len(x), residual if callback_kind == "inequality" else -1.0),
        equality=lambda x: np.full(len(x), residual if callback_kind == "equality" else 0.0),
        tolerance=tolerance,
    )
    problem = OptimizationProblem(
        lambda x: np.zeros(len(x)), [[0.5]], Bounds([0.0], [1.0]), constraints
    )
    result = solver(problem, options=controls(max_iterations=1))
    assert result.feasible is expected
    assert result.success is expected
    # An infeasible population cannot converge, so it reaches its iteration limit instead.
    infeasible_status = (
        OptimizationStatus.MAX_ITERATIONS
        if solver is differential_evolution
        else OptimizationStatus.INFEASIBLE
    )
    assert result.status is (OptimizationStatus.CONVERGED if expected else infeasible_status)


@pytest.mark.parametrize(
    "method",
    ["sampling", "pareto_search", "bayesian", "steepest_descent", "differential_evolution"],
)
def test_budget_stop_is_never_success(method: str) -> None:
    """A run that ends at its iteration or evaluation budget is not a success.

    Parameters
    ----------
    method : str
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``'sampling'``, ``'pareto_search'``, ``'bayesian'``,
        ``'steepest_descent'``, ``'differential_evolution'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problems have no constraints, so every returned design or archive is
    feasible. ``feasible`` then marks a usable incumbent, while the MAX_* status and
    ``success=False`` state that no convergence rule held. Generated sampling
    processes its whole ``max_evaluations`` cap, so it is an evaluation-budget stop
    too.

    Regression: Prevent feasible work-limit incumbents from reporting successful convergence.
    """
    scalar = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [0.8], [0.0], [1.0]
    )
    result: OptimizationResult | MultiobjectiveOptimizationResult
    if method == "sampling":
        result = sampling_optimization(scalar, options=SamplingOptions(max_evaluations=3, rng=1))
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
    """A rejected next batch retains a captured feasible incumbent (best candidate so
    far) and actual work.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent hard-budget denial from exceeding the cap or losing the incumbent.
    """
    observed = []

    def objective(points: FloatArray) -> FloatArray:
        """Record objective rows and return their squared first coordinates.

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
        The total budget admits only the start x = 0.5, whose objective is 0.25. Later
        denied batches must not reach this callback.
        """
        observed.extend(points[:, 0])
        return points[:, 0] ** 2

    problem = OptimizationProblem(
        objective, [[0.5]], Bounds([-1.0], [1.0]), evaluation_budget=EvaluationBudget(total=1)
    )
    outcome = scipy_minimize(problem)
    assert len(observed) == outcome.counts.objective == 1
    assert outcome.status.value == "max_evaluations"
    assert not outcome.success
    np.testing.assert_allclose(outcome.point, [0.5], atol=1e-12)
    assert outcome.objective_value == pytest.approx(0.25)


def test_native_budget_includes_derivative_and_line_search_rows() -> None:
    """A Python method's numerical work shares the same actual-row cap.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Three rows pay for the initial value and the two central gradient probes. The
    first line-search trial does not fit, so the run returns the last accepted
    design, the start, with MAX_EVALUATIONS instead of raising.

    Regression: Prevent derivatives or line searches from escaping the shared callback budget.
    """
    rows = []

    def objective(points: FloatArray) -> FloatArray:
        """Record admitted objective rows while evaluating x**2.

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
        The three-row cap pays for the start and two central gradient probes. Appended
        coordinates reveal any extra line-search work.
        """
        rows.extend(points[:, 0])
        return points[:, 0] ** 2

    problem = OptimizationProblem(
        objective, [[0.5]], Bounds([-1.0], [1.0]), evaluation_budget=EvaluationBudget(total=3)
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=3))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert len(rows) == result.counts.objective == 3
    assert_allclose(result.point, [0.5], atol=0.0)
    assert result.objective_value == pytest.approx(0.25)
    assert result.n_iterations == 0
    assert result.feasible is True


@pytest.mark.parametrize(
    "solver",
    [
        steepest_descent,
        conjugate_gradient,
        quasi_newton,
        modified_newton,
        limited_memory_bfgs,
        trust_region,
        differential_evolution,
        genetic_algorithm,
        particle_swarm,
        partial(bayesian_optimization, options=BayesianOptions(initial_evaluations=1)),
        partial(sampling_optimization, options=SamplingOptions(max_evaluations=4, rng=3)),
    ],
    ids=[
        "steepest_descent",
        "conjugate_gradient",
        "quasi_newton",
        "modified_newton",
        "limited_memory_bfgs",
        "trust_region",
        "differential_evolution",
        "genetic_algorithm",
        "particle_swarm",
        "bayesian_optimization",
        "sampling_optimization",
    ],
)
def test_zero_budget_returns_the_initial_design_without_an_objective(
    solver: Callable[..., OptimizationResult],
) -> None:
    """A budget that denies the initial evaluation returns the start with a NaN
    objective.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``steepest_descent``, ``conjugate_gradient``,
        ``quasi_newton``, ``modified_newton``, ``limited_memory_bfgs``,
        ``trust_region``, ``differential_evolution``, ``genetic_algorithm``,
        ``particle_swarm``, ``partial(bayesian_optimization,
        options=BayesianOptions(initial_evaluations=1))``,
        ``partial(sampling_optimization, options=SamplingOptions(max_evaluations=4,
        rng=3))``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    No design has an accepted value, so the objective is unavailable. The status
    MAX_EVALUATIONS states that the budget, not a convergence test, ended the run.
    The population methods return their first planned row, which is the supplied
    design. No evaluated design exists to qualify, so ``feasible`` is None also
    without constraints.

    Regression: Prevent denied starts from inventing objective or feasibility evidence.
    """
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([-1.0], [1.0]),
        evaluation_budget=EvaluationBudget(total=0),
    )
    result = solver(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert_allclose(result.point, [0.5], atol=0.0)
    assert np.isnan(result.objective_value)
    assert result.feasible is None
    assert result.counts.objective == 0


@pytest.mark.parametrize(
    "solver",
    [
        partial(
            differential_evolution,
            options=DifferentialEvolutionOptions(population_size=4, max_iterations=3, rng=45),
        ),
        partial(
            genetic_algorithm,
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=3, rng=45),
        ),
        partial(
            particle_swarm,
            options=ParticleSwarmOptions(population_size=4, max_iterations=3, rng=45),
        ),
    ],
    ids=["differential_evolution", "genetic_algorithm", "particle_swarm"],
)
def test_finite_budget_qualifies_a_population_design_without_a_new_constraint_row(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Under a finite budget, the final check reuses the constraint rows observed with
    the design.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``partial(differential_evolution,
        options=DifferentialEvolutionOptions(population_size=4, max_iterations=3,
        rng=45))``, ``partial(genetic_algorithm,
        options=GeneticAlgorithmOptions(population_size=4, max_iterations=3,
        rng=45))``, ``partial(particle_swarm,
        options=ParticleSwarmOptions(population_size=4, max_iterations=3,
        rng=45))``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Every objective batch also evaluates the inequality ``0.9 - x1 <= 0``, so each
    objective row costs one constraint row. The merit ignores the constraint
    (penalty constant zero), so the returned population design can be infeasible and
    can come from an earlier generation. The deterministic constraint gives every
    observation of that design the same verdict. The final check therefore reuses
    those observations (its constraint witness) and adds no constraint row.
    ``feasible`` agrees with the constraint at the returned design.

    Regression: Prevent redundant population qualification rows despite reusable observations.
    """
    problem = OptimizationProblem(
        lambda points: np.sum((points - np.array([0.2, 0.8])) ** 2, axis=1),
        [[0.95, 0.1]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=lambda points: 0.9 - points[:, 0]),
        evaluation_budget=EvaluationBudget(total=1000),
    )
    result = solver(problem, convergence_function=lambda state: False)
    assert result.counts.constraints == result.counts.objective
    assert result.feasible is bool(0.9 - result.point[0] <= 1e-6)


def test_conflicting_equal_population_observations_leave_feasibility_unavailable() -> None:
    """Equal population members with conflicting verdicts do not certify the returned
    design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Differential evolution keeps no witness of its own. Its four initial members are
    all x = 0. The first column of the two-column objective, [2, 0, 3, 4], makes
    the second member the accepted best design. The constraint callback returns -1
    (satisfied) for the first row of a four-row batch. It returns +1 (violated) for
    the other rows, so the observations of x = 0 disagree. Coordinate equality cannot
    tell which observation the solver accepted, so the boundary requests the final
    constraint query instead of borrowing the first verdict. The initial objective
    and constraint batches spend the whole total budget of eight rows, so the budget
    denies that query. The result is a budget stop: ``status`` is MAX_EVALUATIONS,
    ``feasible`` is None, ``success`` is False, and ``solver_status`` is the nominal
    CONVERGED.

    Regression: Prevent conflicting equal-coordinate observations from certifying feasibility.
    """
    objective_batches: list[FloatArray] = []
    constraint_batches: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the batch and give the second of four equal designs the lowest objective.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Two objective columns per row. For a four-row batch, the first column is [2,
            0, 3, 4]; otherwise it is one. The second column is zero.

        Notes
        -----
        The literal output is ``np.column_stack((first, np.zeros(len(points))))``.
        """
        objective_batches.append(points.copy())
        first = np.array([2.0, 0.0, 3.0, 4.0]) if len(points) == 4 else np.ones(len(points))
        return np.column_stack((first, np.zeros(len(points))))

    def inequality(points: FloatArray) -> FloatArray:
        """Record the batch, satisfy the first row of a four-row batch, and violate the
        rest.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Residual vector [-1, 1, 1, 1] for four rows; otherwise one per row. Equal
            coordinates deliberately receive conflicting verdicts.

        Notes
        -----
        The literal output is ``np.array([-1.0, 1.0, 1.0, 1.0]) if len(points) == 4 else
        np.ones(len(points))``.
        """
        constraint_batches.append(points.copy())
        return np.array([-1.0, 1.0, 1.0, 1.0]) if len(points) == 4 else np.ones(len(points))

    problem = OptimizationProblem.from_bounds(
        objective,
        np.zeros((4, 1)),
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=8),
    )
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            population_size=4, max_iterations=1, population_tolerance=10.0, rng=0
        ),
    )
    population = np.zeros((4, 1))
    assert len(objective_batches) == 1
    assert np.array_equal(objective_batches[0], population)
    assert len(constraint_batches) == 1
    assert np.array_equal(constraint_batches[0], population)
    assert result.counts.objective == 4
    assert result.counts.constraints == 4
    assert_allclose(result.point, [0.0], atol=0.0)
    # Feasible-first selection takes the observation with the satisfied constraint row.
    assert result.objective_value == pytest.approx(2.0, abs=0.0)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    # Three members violate the constraint, so objective agreement cannot converge.
    assert result.solver_status is OptimizationStatus.MAX_ITERATIONS
    assert result.feasible is None
    assert not result.success


def test_finite_budget_qualifies_a_constrained_result_by_its_own_record() -> None:
    """Under a finite budget, the result's own ``final_constraints`` qualify the
    returned design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The stateful constraint returns +1 (violated) at its first call and -1
    afterwards. The fixture solver accepts its first observation of x = 0.5 and
    records those residuals in ``final_constraints``. It then observes the same
    design once more, feasibly, which also makes that design the feasible incumbent
    of the boundary. The witness of the returned design is the accepted observation.
    The converged result therefore becomes infeasible although the newest
    observation passes. The final check spends no constraint row.

    Regression: Prevent later observations from replacing the accepted constraint witness.
    """
    calls = [0]

    def inequality(points: FloatArray) -> FloatArray:
        """Return a violated residual at the first call and a satisfied one afterwards.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``np.full((len(points), 1), 1.0 if calls[0] == 1 else
            -1.0)``, with one output row per input design.

        Notes
        -----
        The state depends on call order, not coordinates. The first accepted residual
        must remain authoritative despite a later satisfied observation.
        """
        calls[0] += 1
        return np.full((len(points), 1), 1.0 if calls[0] == 1 else -1.0)

    def solver(problem: OptimizationProblem) -> ConstrainedOptimizationResult:
        """Accept the first observation of the design, then observe the design again.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks, bounds, and initial design the fixture
            uses.

        Returns
        -------
        ConstrainedOptimizationResult
            Controlled result retaining the accepted objective and constraint
            observation.

        Notes
        -----
        Both observations have identical coordinates. Only the first residual belongs to
        the returned accepted record; the later observation must not replace it.
        """
        point = np.array([0.5])
        rows = point.reshape(1, -1)
        value = float(np.asarray(problem.objective(rows)).reshape(-1)[0])
        accepted = problem.evaluate_constraints(rows)
        problem.objective(rows)
        problem.evaluate_constraints(rows)
        return ConstrainedOptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=1,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
            final_constraints=accepted,
        )

    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=10),
    )
    result = solve(problem, solver)
    assert result.feasible is False
    assert not result.success
    assert result.status is OptimizationStatus.INFEASIBLE
    assert calls[0] == 2
    assert result.counts.constraints == 2


def test_unlimited_budget_counts_the_same_rows_as_no_budget() -> None:
    """``EvaluationBudget()`` (no total) counts the same callback rows as no budget.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The fixture solver observes x = 0.5 once and records its constraint residuals in
    ``final_constraints``. Only a finite budget lets the final check reuse that record.
    Without a numeric total, the final check makes one counted constraint query, as it does
    without a budget: one objective row and two constraint rows in both runs.

    Regression: Prevent an unlimited ``EvaluationBudget()`` from applying the finite-budget
    witness rules and so skipping the final counted query.
    """

    def solver(problem: OptimizationProblem) -> ConstrainedOptimizationResult:
        """Observe one design and return it with its constraint record.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks the fixture calls once at x = 0.5.

        Returns
        -------
        ConstrainedOptimizationResult
            Converged result at x = 0.5 whose ``final_constraints`` hold the observed residuals.
        """
        point = np.array([0.5])
        rows = point.reshape(1, -1)
        value = float(np.asarray(problem.objective(rows)).reshape(-1)[0])
        return ConstrainedOptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=1,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
            final_constraints=problem.evaluate_constraints(rows),
        )

    def run(budget: EvaluationBudget | None) -> OptimizationResult:
        """Solve the fixture problem x**2 subject to x - 1 <= 0 with one budget setting.

        Parameters
        ----------
        budget : EvaluationBudget | None
            Evaluation budget of the problem, or None for no budget.

        Returns
        -------
        OptimizationResult
            Accounted result of the fixture solver.
        """
        problem = OptimizationProblem(
            lambda points: points[:, 0] ** 2,
            [[0.5]],
            Bounds([0.0], [1.0]),
            NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
            evaluation_budget=budget,
        )
        return solve(problem, solver)

    unbudgeted = run(None)
    unlimited = run(EvaluationBudget())
    assert unbudgeted.feasible is True
    assert unlimited.feasible is True
    assert (unbudgeted.counts.objective, unbudgeted.counts.constraints) == (1, 2)
    assert unlimited.counts == unbudgeted.counts


def test_non_finite_objective_batch_still_counts_as_feasibility_evidence() -> None:
    """A batch with a non-finite objective value still records the constraint rows it
    observed.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The noisy constraint returns -1 (satisfied) at its first call and +1 (violated)
    afterwards. The fixture solver keeps no witness. It observes x = 0.5 alone,
    feasibly. It then observes x = 0.5 in a second batch with x = 0.9, whose
    objective value is NaN. That batch violates the constraint at x = 0.5. The NaN
    row does not remove the second observation of x = 0.5 from the evidence, so the
    two observations conflict and certify nothing. The final check therefore spends
    one more constraint row, which the budget of ten rows allows. The fresh violated
    query makes the converged result infeasible. Without the second observation, the
    boundary would have certified the design from the first observation alone, with
    three constraint rows.

    Regression: Prevent a NaN objective batch from erasing conflicting constraint observations.
    """
    calls = [0]

    def objective(points: FloatArray) -> FloatArray:
        """Return x**2, with NaN at x = 0.9.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``np.where(points[:, 0] == 0.9, np.nan, points[:, 0] **
            2)``, with one output row per input design.

        Notes
        -----
        The NaN at x = 0.9 is deliberate objective evidence. Constraint observations at
        other rows of that batch must still remain visible.
        """
        return np.where(points[:, 0] == 0.9, np.nan, points[:, 0] ** 2)

    def inequality(points: FloatArray) -> FloatArray:
        """Return a satisfied residual at the first call and a violated one afterwards.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``np.full((len(points), 1), -1.0 if calls[0] == 1 else
            1.0)``, with one output row per input design.

        Notes
        -----
        Repeated coordinates deliberately receive conflicting feasibility verdicts.
        Coordinate equality alone cannot identify an accepted observation.
        """
        calls[0] += 1
        return np.full((len(points), 1), -1.0 if calls[0] == 1 else 1.0)

    def solver(problem: OptimizationProblem) -> OptimizationResult:
        """Observe x = 0.5 alone, then with a NaN row, and return it without a witness.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks, bounds, and initial design the fixture
            uses.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The second batch combines an already observed design with a NaN row. Its
        conflicting constraints require fresh final qualification.
        """
        point = np.array([0.5])
        rows = point.reshape(1, -1)
        value = float(np.asarray(problem.objective(rows)).reshape(-1)[0])
        problem.evaluate_constraints(rows)
        pair = np.array([[0.5], [0.9]])
        problem.objective(pair)
        problem.evaluate_constraints(pair)
        return OptimizationResult(
            problem=problem,
            point=point,
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="fixture",
            n_iterations=1,
            counts=EvaluationCounts(),
            initial_point=point,
            initial_objective_value=value,
        )

    problem = OptimizationProblem(
        objective,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=10),
    )
    result = solve(problem, solver)
    assert calls[0] == 3
    assert result.counts.objective == 3
    assert result.counts.constraints == 4
    assert result.feasible is False
    assert not result.success
    assert result.status is OptimizationStatus.INFEASIBLE


def test_sampling_qualifies_its_selected_row_without_a_new_constraint_row() -> None:
    """Sampling feasibility is the observed verdict of the selected row, with or
    without budget.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Four supplied points in batches of two cost four objective rows and four
    constraint rows. The returned design 1.0 is one of the evaluated rows, so the
    final check reads that row and spends no fifth constraint row. The reported
    verdict is the observed verdict of that incumbent row.

    Regression: Prevent sampling qualification from reevaluating its selected observation.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 1.0) ** 2,
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.5),
    )
    points = np.array([[0.0], [0.5], [1.0], [1.5]])
    result = sampling_optimization(problem, options=SamplingOptions(points=points, batch_size=2))
    assert_allclose(result.point, [1.0], atol=0.0)
    assert result.selected_observation_index == 2
    assert result.feasible is True
    assert result.counts.objective == 4
    assert result.counts.constraints == 4


def test_constraint_violation_reports_the_largest_raw_excess_of_the_returned_design() -> None:
    """The result reports the raw excess of the returned design, or None without a verdict.

    Regression: the scalar is missing, or it is measured from another observation or with the
    tolerance subtracted.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Sampling minimizes ``x`` subject to ``0.5 - x <= 0`` (tolerance 1e-6) over the points 0.4999995
    and 0.6. The first point violates the inequality by 5e-7, within the tolerance, so it is the
    returned feasible design, and its raw excess is 5e-7. A zero budget denies the initial batch,
    so no design is qualified and the value is unavailable.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0],
        initial_design=[0.6],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=lambda points: 0.5 - points[:, 0]),
    )
    options = SamplingOptions(points=np.array([[0.4999995], [0.6]]))
    result = sampling_optimization(problem, options=options)
    assert_allclose(result.point, [0.4999995], atol=0.0)
    assert result.feasible is True
    assert result.constraint_violation == pytest.approx(5e-7, abs=1e-12)
    denied = sampling_optimization(
        replace(problem, evaluation_budget=EvaluationBudget(total=0)), options=options
    )
    assert denied.feasible is None
    assert denied.constraint_violation is None


def test_sampling_under_a_smaller_problem_budget_returns_max_evaluations() -> None:
    """A problem budget smaller than the planned rows stops sampling with its
    incumbent.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first batch of two points costs two objective and two constraint rows. The
    second objective batch would exceed the total of five rows, so the run stops
    with MAX_EVALUATIONS and the incumbent 0.5 of the completed batch, instead of
    raising. The message names the denied callback kind.

    Regression: Prevent smaller budgets from losing completed sampling incumbents in errors.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 1.0) ** 2,
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.5),
        evaluation_budget=EvaluationBudget(total=5),
    )
    points = np.array([[0.0], [0.5], [1.0], [1.5]])
    result = sampling_optimization(problem, options=SamplingOptions(points=points, batch_size=2))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert_allclose(result.point, [0.5], atol=0.0)
    assert result.objective_value == pytest.approx(0.25, abs=0.0)
    assert result.feasible is True
    assert result.n_iterations == 1
    assert result.evaluated_points.shape == (2, 1)
    assert "objective" in result.message
    assert result.counts.objective == 2
    assert result.counts.constraints == 2


def test_denied_final_feasibility_check_leaves_feasibility_unavailable() -> None:
    """A budget that denies the final constraint check gives feasible=None and
    MAX_EVALUATIONS.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The fixture solver spends the only row on the objective and reports CONVERGED.
    The final check needs one constraint row, which the total budget denies.
    ``solver_status`` keeps the nominal CONVERGED termination of the solver.

    Regression: Prevent denied final qualification from claiming feasible convergence.
    """
    constraint_rows = []

    def inequality(points: FloatArray) -> FloatArray:
        """Record denied work if the final check ever runs.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, 0] - 1.0``, with one output row per input
            design.

        Notes
        -----
        The one-row budget is already spent on the start objective. This callback should
        remain uncalled, leaving feasibility unavailable.
        """
        constraint_rows.extend(points[:, 0])
        return points[:, 0] - 1.0

    def solver(problem: OptimizationProblem) -> OptimizationResult:
        """Return the start after evaluating only its objective.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks, bounds, and initial design the fixture
            uses.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        A convergence claim without observed residuals is deliberately incomplete. The
        outer boundary must obtain constraint evidence or report a budget stop.
        """
        point = problem.initial_design[0]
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
        lambda points: points[:, 0] ** 2,
        [[0.5]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=1),
    )
    result = solve(problem, solver)
    assert result.feasible is None
    assert not result.success and not result.converged
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.solver_status is OptimizationStatus.CONVERGED
    assert constraint_rows == []
    assert result.counts.objective == 1


@pytest.mark.parametrize(
    "solver",
    [
        sequential_linear_programming,
        sequential_quadratic_programming,
        method_of_moving_asymptotes,
        penalty_barrier,
        augmented_lagrangian,
    ],
    ids=["slp", "sqp", "mma", "penalty_barrier", "augmented_lagrangian"],
)
def test_zero_budget_constrained_methods_return_the_initial_design_without_values(
    solver: Callable[..., ConstrainedOptimizationResult],
) -> None:
    """A budget that denies the initial evaluation returns the start without objective
    or residuals.

    Parameters
    ----------
    solver : Callable[..., ConstrainedOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``sequential_linear_programming``,
        ``sequential_quadratic_programming``, ``method_of_moving_asymptotes``,
        ``penalty_barrier``, ``augmented_lagrangian``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The initial evaluation of a constrained method is the objective and the
    constraints of the start. A denial leaves no accepted design, so the method
    returns the start with a NaN objective, ``final_constraints=None``, and
    MAX_EVALUATIONS instead of raising. No evaluated design exists to qualify, so
    ``feasible`` is None.

    Regression: Prevent constrained zero budgets from inventing objective or residual evidence.
    """
    rows: list[float] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record every objective row that the budget admits.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(points[:, 0] - 1.0) ** 2``, with one output row per input
            design.

        Notes
        -----
        The zero total budget denies every row, including the start. Any appended row
        would violate budget enforcement.
        """
        rows.extend(points[:, 0])
        return (points[:, 0] - 1.0) ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.0],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
        evaluation_budget=EvaluationBudget(total=0),
    )
    result = solver(problem)
    assert isinstance(result, ConstrainedOptimizationResult)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert_allclose(result.point, [0.0], atol=0.0)
    assert np.isnan(result.objective_value)
    assert result.final_constraints is None
    assert result.feasible is None
    assert result.n_iterations == 0
    assert rows == []
    assert result.counts.objective == result.counts.constraints == 0


@pytest.mark.parametrize(
    "solver",
    [
        sequential_linear_programming,
        sequential_quadratic_programming,
        method_of_moving_asymptotes,
    ],
    ids=["slp", "sqp", "mma"],
)
def test_denied_initial_constraint_batch_keeps_the_observed_start_objective(
    solver: Callable[..., ConstrainedOptimizationResult],
) -> None:
    """A budget of one row admits the start objective and denies its constraint batch.

    Parameters
    ----------
    solver : Callable[..., ConstrainedOptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``sequential_linear_programming``,
        ``sequential_quadratic_programming``, ``method_of_moving_asymptotes``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The objective ``(x - 1)**2`` at the start ``x = 0`` is 1. That row was observed
    and charged to the budget, so the result keeps it as ``objective_value`` and
    ``initial_objective_value`` instead of NaN. No residual was observed:
    ``final_constraints`` is None, the final feasibility check is denied too, and
    ``feasible`` is None with MAX_EVALUATIONS.

    Regression: Prevent denied constraints from discarding an already charged start objective.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [0.0],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
        evaluation_budget=EvaluationBudget(total=1),
    )
    result = solver(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert_allclose(result.point, [0.0], atol=0.0)
    assert result.objective_value == 1.0
    assert result.initial_objective_value == 1.0
    assert result.final_constraints is None
    assert result.feasible is None
    assert result.n_iterations == 0
    assert result.counts.objective == 1
    assert result.counts.constraints == 0


def test_denied_stationarity_check_reports_a_budget_stop_at_the_accepted_design() -> None:
    """A budget that denies the final stationarity check gives MAX_EVALUATIONS, not
    CONVERGED.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    sequential linear programming (SLP) minimizes ``(x - 0.6)**2`` subject to ``x <=
    0.5`` with an analytic gradient and a numerical Jacobian. The stationarity check
    reuses the first-iteration gradient for its scale. It also uses the known
    residuals at ``x = 0.5`` as the Jacobian stencil base. It therefore needs
    exactly the two central probe rows of the constraint callback. The unbudgeted
    reference run converges at ``x = 0.5``; its total also includes one fresh final
    feasibility row. A budget of the reference total minus these three rows admits
    the whole solve and denies the check. The claim is then not verified. The run
    keeps the accepted design, its objective, residuals, and history. It reports
    MAX_EVALUATIONS in ``status`` and ``solver_status``. The final feasibility
    check reuses the observed residuals of the design, so ``feasible`` stays
    available. Both runs set ``reuse_final_derivatives=False``: the run ends at the
    design of its last linearization, so the default check would reuse those
    derivatives and need no row that a budget could deny.

    Regression: Prevent denied stationarity checks from certifying accepted designs.
    """

    def problem_with(budget: EvaluationBudget | None) -> OptimizationProblem:
        """Return the bounded one-dimensional problem with the requested budget.

        Parameters
        ----------
        budget : EvaluationBudget | None
            Optional EvaluationBudget that limits actual callback rows. None disables
            that hard cap.

        Returns
        -------
        OptimizationProblem
            Controlled problem with the stated objective, coordinate domain, and
            optional constraints.

        Notes
        -----
        The objective and constraints are literal analytic fixtures. Creating this
        problem does not run a solver.
        """
        return OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.6) ** 2,
            [0.0],
            [-2.0],
            [2.0],
            constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
            evaluation_budget=budget,
        )

    def gradient(scalar: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
        """Return the analytic objective gradient.

        Parameters
        ----------
        scalar : Callable[[FloatArray], float]
            Scalar objective callback required by the derivative or line-search
            interface; analytic fixtures do not call it.
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        FloatArray
            Exact gradient, shape (1,), given by ``2.0 * (point - 0.6)``.

        Notes
        -----
        For (x - 0.6)**2, differentiation gives 2*(x - 0.6). An analytic provider
        removes objective probes from the constrained stationarity check.
        """
        return 2.0 * (point - 0.6)

    # The run ends at the design of its last linearization, so the default check would reuse
    # those derivatives and need no probe row. A fresh check keeps the denied path testable.
    fresh_check = SlpOptions(reuse_final_derivatives=False)
    reference = sequential_linear_programming(
        problem_with(None), options=fresh_check, gradient_function=gradient
    )
    assert reference.status is OptimizationStatus.CONVERGED
    total = reference.counts.objective + reference.counts.constraints - 3
    result = sequential_linear_programming(
        problem_with(EvaluationBudget(total=total)), options=fresh_check, gradient_function=gradient
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.solver_status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert_allclose(result.point, reference.point, atol=0.0)
    assert result.objective_value == reference.objective_value
    assert result.n_iterations == reference.n_iterations
    assert result.final_constraints is not None
    assert result.feasible is True
    assert result.counts.objective + result.counts.constraints == total


@pytest.mark.parametrize(
    "run",
    [
        lambda problem, inner: augmented_lagrangian(problem, inner_optimizer=inner),
        lambda problem, inner: penalty_barrier(problem, base_optimizer=inner),
    ],
    ids=["augmented_lagrangian", "penalty_barrier"],
)
def test_inner_budget_stop_is_not_outer_convergence_evidence(
    run: Callable[
        [OptimizationProblem, Callable[[OptimizationProblem], OptimizationResult]],
        ConstrainedOptimizationResult,
    ],
) -> None:
    """An inner solver that catches a budget denial does not let the outer method
    continue.

    Parameters
    ----------
    run : callable
        Outer-method wrapper that receives the problem and an inner solver with a
        controlled budget denial. Cases: ``lambda problem, inner:
        augmented_lagrangian(problem, inner_optimizer=inner)``, ``lambda problem,
        inner: penalty_barrier(problem, base_optimizer=inner)``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The start ``x = 1`` minimizes ``(x - 1)**2`` and satisfies the inactive ``x <=
    2``, so the outer checks would pass at the inner design. The fixture inner
    solver requests a batch of 100 distinct designs, which the budget of 50 rows
    denies; distinct designs keep the observation memo of the augmented Lagrangian
    method from answering them. It catches
    the denial, evaluates its start, and claims CONVERGED, as a solver that catches
    budget denials returns an early result. The subproblem objective records the
    denial, so the outer method stops with MAX_EVALUATIONS at its last accepted
    design, the start, and keeps no record of the interrupted iteration.

    Regression: Prevent caught inner budget denials from becoming outer convergence evidence.
    """

    def inner(subproblem: OptimizationProblem) -> OptimizationResult:
        """Catch a denied large batch and return the start as a claimed convergence.

        Parameters
        ----------
        subproblem : OptimizationProblem
            Transformed scalar problem supplied by the outer constrained solver.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The denied 100-row request leaves the outer run's budget-denial signal set. A
        later successful scalar query cannot turn that denial into convergence.
        """
        point = subproblem.initial_design[0]
        with pytest.raises(EvaluationBudgetExceededError):
            subproblem.objective(point + np.linspace(0.0, 1e-3, 100).reshape(-1, 1))
        value = float(np.asarray(subproblem.objective(point.reshape(1, -1))).reshape(-1)[0])
        return OptimizationResult(
            problem=subproblem,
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

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [1.0],
        [-3.0],
        [3.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 2.0),
        evaluation_budget=EvaluationBudget(total=50),
    )
    result = run(problem, inner)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success and not result.converged
    assert result.n_iterations == 0
    assert result.history == ()
    assert_allclose(result.point, [1.0], atol=0.0)
    assert result.objective_value == 0.0
    assert result.counts.subproblems == 1


def test_hard_budget_reuses_captured_final_feasibility() -> None:
    """A verified final candidate does not need another constraint row at the cap.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Previously evaluated constraints can certify the captured candidate without
    additional model work.

    Regression: Prevent redundant final constraint rows for already verified capped candidates.
    """
    rows = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate the quadratic objective and observe actual callback rows.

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
        At x = 0.5, the objective is 0.25. The two-row budget allows this value and one
        constraint observation only.
        """
        rows["objective"] += len(points)
        return points[:, 0] ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Evaluate the one controlled satisfied inequality output group.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, 0] - 1.0``, with one output row per input
            design.

        Notes
        -----
        The start x = 0.5 satisfies x <= 1. Its accepted residual can qualify the result
        without another row.
        """
        rows["constraints"] += len(points)
        return points[:, 0] - 1.0

    def solver(problem: OptimizationProblem) -> OptimizationResult:
        """Return one candidate with directly evaluated objective/constraint evidence.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks, bounds, and initial design the fixture
            uses.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        Exactly one objective and one constraint observation certify the returned start.
        The outer final check must reuse that evidence at the cap.
        """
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
        evaluation_budget=EvaluationBudget(total=2),
    )
    result = solve(problem, solver)
    assert result.success
    assert result.feasible is True
    assert rows == {"objective": 1, "constraints": 1}
    assert result.counts.objective == rows["objective"]
    assert result.counts.constraints == rows["constraints"]


def test_iterative_solver_families_retain_the_callback_iteration() -> None:
    """Local, population, constrained, sampling, and Bayesian stops share one state.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent callback stops from returning a different design or history record.
    """

    observed: list[IterationRecord] = []

    def stop_after_first(iteration: IterationRecord) -> bool:
        """Record the completed iteration and request immediate termination.

        Parameters
        ----------
        iteration : IterationRecord
            Completed solver iteration appended to the captured observation list.

        Returns
        -------
        bool
            True on every call, after appending the supplied iteration record.

        Notes
        -----
        The captured observation list is local to the test. Retention limits must not
        hide completed iterations from this callback.
        """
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
    *,
    starting_value: float,
    directional_derivative: float,
) -> LineSearchResult:
    """Accept a fixed small step, so a steepest-descent run never converges early.

    Parameters
    ----------
    scalar : Callable[[FloatArray], float]
        Scalar objective callback required by the derivative or line-search
        interface; analytic fixtures do not call it.
    point : FloatArray
        Finite real design vector, shape (2,), for the stated polynomial or
        derivative callback.
    direction : FloatArray
        Finite line-search direction, accepted by the callback interface but unused
        by this controlled search.
    maximum : float
        Nonnegative permitted step length; cap the fixture's fixed step at this
        value.
    starting_value : float
        Known value at the start of the line, passed by the solver; unused here.
    directional_derivative : float
        Known slope along the direction at the start, passed by the solver; unused here.

    Returns
    -------
    LineSearchResult
        Controlled step length, empty trial history, and the explicitly selected
        acceptance flag.

    Notes
    -----
    The literal output is ``LineSearchResult(step_size=min(0.05, maximum),
    iterations=(), converged=True)``.
    """
    return LineSearchResult(step_size=min(0.05, maximum), iterations=(), converged=True)


def _run_family(
    family: str, max_iterations: int, stride: int, stop: Callable[[IterationRecord], bool]
) -> OptimizationResult:
    """Run one solver family with an iteration limit and no convergence stop before it.

    Parameters
    ----------
    family : str
        Solver branch: steepest_descent, trust_region, limited_memory_bfgs,
        nelder_mead, covariance_matrix_adaptation, genetic_algorithm, or
        bayesian_optimization.
    max_iterations : int
        Nonnegative solver iteration cap. Zero evaluates the start without taking
        optimization steps.
    stride : int
        Positive interval between retained history checkpoints.
    stop : Callable[[IterationRecord], bool]
        Callback that observes every completed iteration and returns True to request
        termination.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    Each branch disables its early convergence rule or uses a short fixed step. The
    stop callback, rather than retained-history length, decides the completed count.
    """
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
    """Retention keeps the first iteration, each stride multiple, and the last
    iteration.

    Parameters
    ----------
    family : str
        Solver family name used by the controlled history-retention run. Cases:
        ``'steepest_descent'``, ``'trust_region'``, ``'limited_memory_bfgs'``,
        ``'nelder_mead'``, ``'covariance_matrix_adaptation'``,
        ``'genetic_algorithm'``, ``'bayesian_optimization'``.
    count : int
        Requested number of completed iterations, or sampler rows remaining after
        the supplied start. Cases: ``0``, ``1``, ``5``, ``6``, ``4``.
    stride : int
        Positive interval between retained history checkpoints. Cases: ``3``, ``9``.
    expected : list[int]
        Expected output for the selected case, computed from the literal fixture or
        analytic contract. Cases: ``[]``, ``[1]``, ``[1, 3, 5]``, ``[1, 3, 6]``,
        ``[1, 4]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Every solver family applies the same rule. The stop callback observes every
    iteration, including the omitted ones, and stops the run at ``count`` before the
    iteration limit. The retained last record is the returned design, and
    ``n_iterations`` counts the omitted iterations too. A zero limit runs no
    iteration.

    Regression: Prevent sparse retention from hiding completed work or the last iteration.
    """
    observed: list[int] = []

    def stop_at_count(record: IterationRecord) -> bool:
        """Record every completed iteration and stop at ``count``.

        Parameters
        ----------
        record : IterationRecord
            Completed outer iteration or solver record appended to the captured
            observation list.

        Returns
        -------
        bool
            True when record.iteration equals the captured requested count; append every
            iteration number before deciding.

        Notes
        -----
        The literal output is ``record.iteration == count``.
        """
        observed.append(record.iteration)
        return record.iteration == count

    result = _run_family(family, count + 3 if count else 0, stride, stop_at_count)
    assert observed == list(range(1, count + 1))
    assert result.n_iterations == count
    assert [record.iteration for record in result.history] == expected
    if count:
        assert result.status is OptimizationStatus.STOPPED
        assert_allclose(result.history[-1].point, result.point, atol=1e-12)
