# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check solver selection, discovery, and the workflow options of solve.

Analytic one-variable problems give known starts, minima, and feasible candidates.
Feasible-start recovery, best-feasible selection, refinement, and logging keep each phase result.
Returned designs pass an independent final check of bounds, residuals, and integer coordinates.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import pickle
import re
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    ActiveSetOptions,
    AugmentedLagrangianOptions,
    BayesianOptions,
    CovarianceMatrixAdaptationOptions,
    FeasibleStartOptions,
    GaussNewtonOptions,
    GeneticAlgorithmOptions,
    LeastSquaresProblem,
    LevenbergMarquardtOptions,
    LimitedMemoryBFGSOptions,
    LinearConstraints,
    LocalOptions,
    MmaOptions,
    MultiobjectiveOptimizationResult,
    NelderMeadOptions,
    NonlinearConstraints,
    OptimizationProblem,
    ParetoSearchOptions,
    ParticleSwarmOptions,
    PatternSearchOptions,
    SamplingOptions,
    SequentialOptimizationResult,
    SlpOptions,
    SqpOptions,
    StationarityOptions,
    TrustRegionOptions,
    backed_off_bounds,
    describe_solver,
    list_solvers,
    sampling_optimization,
    solve,
)
from designoptpy.point.adapters import ScipyDifferentialEvolutionOptions, ScipyMinimizeOptions
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.pattern_search import PatternSearchResult
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import (
    EvaluationCounts,
    GradientOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)
from designoptpy.point.workflow_dispatch import SolverSpec
from designoptpy.point.workflow_logging import ObjectiveLog


def _distance_to_point_two(points: FloatArray) -> FloatArray:
    """Return (x - 0.2)**2 for each one-dimensional design row; pickle needs a module
    function.

    Parameters
    ----------
    points : FloatArray
        Finite real design rows, shape (n_rows, 1), for the stated polynomial or
        residual callback.

    Returns
    -------
    FloatArray
        Callback values ``(points[:, 0] - 0.2) ** 2``, with one output row per input
        design.

    Notes
    -----
    The polynomial is nonnegative and vanishes only at x = 0.2. A module-level
    callback also lets retained workflow results pickle.
    """
    return (points[:, 0] - 0.2) ** 2


def _at_least_point_four(points: FloatArray) -> FloatArray:
    """Return the inequality residual 0.4 - x, so x >= 0.4 is feasible.

    Parameters
    ----------
    points : FloatArray
        Finite real design rows, shape (n_rows, 1), for the stated polynomial or
        residual callback.

    Returns
    -------
    FloatArray
        Callback values ``0.4 - points[:, :1]``, with one output row per input
        design.

    Notes
    -----
    Nonpositive residual means x >= 0.4. A module-level callback keeps recovered
    workflow results serializable.
    """
    return 0.4 - points[:, :1]


def _outside_design_solver(
    problem: OptimizationProblem, *, options: dict[str, int] | None = None
) -> OptimizationResult:
    """Custom solver for a SolverSpec: evaluate x = 0.5 and x = 3, then return x = 3.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem whose callbacks, bounds, and initial design the fixture
        uses.
    options : dict[str, int] | None
        Method options or controlled payload accepted through the solver callback
        interface.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    The returned design lies outside the bounds [0, 1] of the test problem.
    ``options`` is unused; the workflow passes it to every solver of a SolverSpec.
    """
    points = np.array([[0.5], [3.0]])
    values = problem.objective(points)
    return OptimizationResult(
        problem=problem,
        point=points[1],
        objective_value=float(values[1]),
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="fixture",
        n_iterations=1,
        counts=EvaluationCounts(),
        initial_point=points[0],
        initial_objective_value=float(values[0]),
    )


def _upper_bound_solver(
    problem: OptimizationProblem, *, options: dict[str, int] | None = None
) -> OptimizationResult:
    """Custom refinement for a SolverSpec: evaluate the start and the upper bound, return the bound.

    Parameters
    ----------
    problem : OptimizationProblem
        One-variable problem whose objective, initial design, and upper bound the fixture uses.
    options : dict[str, int] | None
        Unused; the workflow passes it to every solver of a SolverSpec.

    Returns
    -------
    OptimizationResult
        Result at the upper bound with status CONVERGED, standing for a refinement that ends
        at a feasible but costlier design.
    """
    points = np.vstack((problem.initial_design[0], problem.bounds.upper))
    values = problem.objective(points)
    return OptimizationResult(
        problem=problem,
        point=points[1],
        objective_value=float(values[1]),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=1,
        counts=EvaluationCounts(),
        initial_point=points[0],
        initial_objective_value=float(values[0]),
    )


def _known_minimum_solver(
    problem: OptimizationProblem, *, options: dict[str, int] | None = None
) -> OptimizationResult:
    """Custom refinement for a SolverSpec: evaluate the start and x = 0.2, return x = 0.2.

    Parameters
    ----------
    problem : OptimizationProblem
        One-variable problem whose minimum is x = 0.2, such as (x - 0.2)**2 on [0, 1].
    options : dict[str, int] | None
        Unused; the workflow passes it to every solver of a SolverSpec.

    Returns
    -------
    OptimizationResult
        Result at x = 0.2 with status CONVERGED and ``feasible`` None, as a custom solver
        that leaves the final check to the workflow returns it.
    """
    points = np.vstack((problem.initial_design[0], [0.2]))
    values = problem.objective(points)
    return OptimizationResult(
        problem=problem,
        point=points[1],
        objective_value=float(values[1]),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=1,
        counts=EvaluationCounts(),
        initial_point=points[0],
        initial_objective_value=float(values[0]),
    )


def _two_point_refinement_solver(
    problem: OptimizationProblem, *, options: dict[str, int] | None = None
) -> OptimizationResult:
    """Custom refinement for a SolverSpec: evaluate x = 0.6 and x = 0.8, return x = 0.6.

    Parameters
    ----------
    problem : OptimizationProblem
        One-variable problem whose objective the fixture evaluates in one batch.
    options : dict[str, int] | None
        Unused; the workflow passes it to every solver of a SolverSpec.

    Returns
    -------
    OptimizationResult
        Result at x = 0.6 with status CONVERGED and ``feasible`` None. The last objective batch
        holds x = 0.8, so no matched observation of x = 0.6 exists.
    """
    points = np.array([[0.6], [0.8]])
    values = problem.objective(points)
    return OptimizationResult(
        problem=problem,
        point=points[0],
        objective_value=float(values[0]),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=1,
        counts=EvaluationCounts(),
        initial_point=points[1],
        initial_objective_value=float(values[1]),
    )


def _nested_backoff_solver(
    problem: OptimizationProblem, *, options: dict[str, int] | None = None
) -> OptimizationResult:
    """Custom refinement for a SolverSpec: a sampling solve with its own back-off of 0.02.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem that the custom solver receives, possibly tightened by an outer back-off.
    options : dict[str, int] | None
        Unused; the workflow passes it to every solver of a SolverSpec.

    Returns
    -------
    OptimizationResult
        Two-phase result: sampling at x = 1.0, then a tightened sampling refinement at x = 0.8.
    """
    return solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[1.0]])),
        refinement="sampling",
        refinement_options=SamplingOptions(points=np.array([[0.8]])),
        constraint_backoff=0.02,
        log_evaluations=True,
    )


def _quasi_newton_pair(
    problem: OptimizationProblem, *, options: LocalOptions | None = None
) -> OptimizationResult:
    """Custom solver for a SolverSpec: a quasi-Newton search refined by quasi-Newton.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem whose callbacks, bounds, and initial design the fixture
        uses.
    options : LocalOptions | None
        Method options or controlled payload accepted through the solver callback
        interface.

    Returns
    -------
    OptimizationResult
        Controlled solve result with its returned design, objective, termination
        status, and available evidence.

    Notes
    -----
    The same LocalOptions configure both phases. This fixture supplies nested
    retained results for recursive callback restoration checks.
    """
    return solve(
        problem,
        "quasi-newton",
        options=options,
        refinement="quasi-newton",
        refinement_options=options,
    )


@pytest.mark.parametrize(
    "solver,options",
    [
        ("trust-region", TrustRegionOptions()),
        ("limited-memory-bfgs", LimitedMemoryBFGSOptions()),
        ("nelder-mead", NelderMeadOptions()),
        (
            "covariance-matrix-adaptation",
            CovarianceMatrixAdaptationOptions(rng=np.random.default_rng(35)),
        ),
    ],
)
def test_named_box_methods_find_known_minimum(
    solver: str,
    options: TrustRegionOptions
    | LimitedMemoryBFGSOptions
    | NelderMeadOptions
    | CovarianceMatrixAdaptationOptions,
) -> None:
    """Public solver selection preserves the known minimum for each Python method.

    Parameters
    ----------
    solver : str
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``'trust-region'``, ``'limited-memory-bfgs'``,
        ``'nelder-mead'``, ``'covariance-matrix-adaptation'``.
    options : options record
        Selected method options or custom-solver payload, passed unchanged by the
        caller. Cases: ``TrustRegionOptions()``, ``LimitedMemoryBFGSOptions()``,
        ``NelderMeadOptions()``,
        ``CovarianceMatrixAdaptationOptions(rng=np.random.default_rng(35))``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The convex scalar square on [0, 1] has unique minimum 0.3. Dispatch must select
    each named method with its own option record without changing that problem.

    Regression: Prevent named box methods from losing matching options or the known minimum.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.3) ** 2,
        initial_design=[0.9],
        lower=[0.0],
        upper=[1.0],
    )
    result = solve(problem, solver, options=options)
    assert isinstance(result, OptimizationResult)
    assert result.success
    assert_allclose(result.point, [0.3], atol=2e-5)
    assert result.counts.objective_batches is not None


def test_augmented_lagrangian_dispatch_keeps_original_objective() -> None:
    """The public constrained route reports the raw cost at the equality optimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The equality fixes x = 1. Its original objective (x - 2)**2 is one, regardless
    of the inner augmented merit used to reach it.

    Regression: Prevent constrained dispatch from returning merit as the original objective.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-3.0],
        upper=[3.0],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
    )
    result = solve(problem, "augmented-lagrangian", options=AugmentedLagrangianOptions())
    assert result.success
    assert_allclose(result.objective_value, 1.0, atol=3e-6)


@pytest.mark.parametrize(
    "solver,options",
    [
        ("gauss-newton", GaussNewtonOptions()),
        ("levenberg_marquardt", LevenbergMarquardtOptions()),
    ],
)
def test_named_residual_methods_fit_inconsistent_data(
    solver: str, options: GaussNewtonOptions | LevenbergMarquardtOptions
) -> None:
    """A valid least-squares optimum can have nonzero residual and cost.

    Parameters
    ----------
    solver : str
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``'gauss-newton'``, ``'levenberg_marquardt'``.
    options : GaussNewtonOptions | LevenbergMarquardtOptions
        Selected method options or custom-solver payload, passed unchanged by the
        caller. Cases: ``GaussNewtonOptions()``, ``LevenbergMarquardtOptions()``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Residuals x - 1 and x - 3 cannot vanish together. Their mean squared cost is
    minimized at x = 2 with cost one.

    Regression: Prevent nonzero optimal residuals from being treated as least-squares failure.
    """
    problem = LeastSquaresProblem(
        residual=lambda points: points[:, :1] - np.array([1.0, 3.0]),
        initial_design=np.array([0.0]),
    )
    result = solve(problem, solver, options=options)
    assert result.success
    assert_allclose(result.point, [2.0], atol=1e-6)
    assert_allclose(result.objective_value, 1.0, atol=1e-10)


def test_dispatch_rejects_incompatible_problem_and_option_families() -> None:
    """Reject incompatible residual or scalar problems and method options.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Residual solvers require LeastSquaresProblem, and scalar methods require
    OptimizationProblem. Method-specific options must match that same dispatched
    family.

    Regression: Prevent incompatible problem or option families from reaching a solver.
    """
    residual_problem = LeastSquaresProblem(lambda points: points, np.array([1.0]))
    scalar_problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[1.0],
        lower=[-2.0],
        upper=[2.0],
    )
    with pytest.raises(TypeError, match="LeastSquaresProblem"):
        solve(scalar_problem, "gauss-newton")
    with pytest.raises(ValueError, match="LeastSquaresProblem"):
        solve(residual_problem, "trust-region")
    with pytest.raises(TypeError, match="GaussNewtonOptions"):
        solve(residual_problem, "gauss-newton", options=TrustRegionOptions())
    with pytest.raises(TypeError, match="TrustRegionOptions"):
        solve(scalar_problem, "trust-region", options=GaussNewtonOptions())


def test_dispatch_rejects_integer_local_solvers_and_runs_sampling() -> None:
    """Unsupported mixed-integer flows fail clearly while supported ones run.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Local continuous methods do not enforce integer coordinates. Sampling projects
    supplied rows 0.2 and 1.8 to integer candidates, whose best square is zero.

    Regression: Prevent unsupported integer local solves or missing sampling projection.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([1.2]),
        np.array([0.0]),
        np.array([3.0]),
        integer_variables=np.array([0]),
    )
    with pytest.raises(ValueError, match="integer_variables"):
        solve(problem, "quasi-newton")
    result = solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[0.2], [1.8]])),
    )
    assert_allclose(result.point, np.array([0.0]))


def test_workflow_options_require_a_named_solver() -> None:
    """Reject workflow controls for anonymous solvers and residual problems.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Logging needs the supported named scalar workflow. Anonymous callable dispatch
    and residual solvers do not provide that workflow.

    Regression: Prevent anonymous or residual routes from accepting scalar workflow controls.
    """
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="workflow"):
        solve(problem, lambda current: solve(current), log_evaluations=True)
    residual = LeastSquaresProblem(residual=lambda x: x - 1.0, initial_design=[0.0])
    with pytest.raises(ValueError, match="workflow"):
        solve(residual, "gauss-newton", log_evaluations=True)


def test_solver_spec_loads_a_small_existing_adapter_with_capability_validation() -> None:
    """A passed read-only spec selects a solver and enforces its option rules.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A SolverSpec loads an existing callable and its declared option type. Its read-
    only description does not grant permission to pass another solver's options.

    Regression: Prevent custom solver descriptions from bypassing options-class validation.
    """
    spec = SolverSpec(
        "analytic-local",
        "designoptpy.point.adapters.scipy_minimize",
        "designoptpy.point.adapters.ScipyMinimizeOptions",
    )
    problem = OptimizationProblem(lambda points: points[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    result = solve(problem, spec, options=ScipyMinimizeOptions(scipy_options={"maxiter": 5}))
    assert result.success
    np.testing.assert_allclose(result.point, [0.0], atol=1e-6)
    with pytest.raises(TypeError, match="ScipyMinimizeOptions"):
        solve(problem, spec, options=LocalOptions())


def test_solve_selects_the_scipy_method_and_seeds_differential_evolution() -> None:
    """The options records reach SciPy: the method choice and the random generator.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Powell reports its final direction set ``direc``; sequential least squares
    programming (SLSQP), the default method, does not. Two differential-evolution
    runs with equal fresh generators draw the same populations.

    Regression: Prevent dispatch from ignoring the selected SciPy method or seeded random generator.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2,
        [0.9, 0.9],
        [0.0, 0.0],
        [1.0, 1.0],
    )
    powell = solve(problem, "scipy-minimize", options=ScipyMinimizeOptions(method="Powell"))
    assert isinstance(powell, OptimizationResult)
    assert "direc" in powell.backend_result
    assert_allclose(powell.point, [0.3, 0.4], atol=1e-5)
    seeded = [
        solve(
            problem,
            "scipy-differential-evolution",
            options=ScipyDifferentialEvolutionOptions(
                rng=default_rng(5), scipy_options={"maxiter": 3, "popsize": 5}
            ),
        )
        for _ in range(2)
    ]
    np.testing.assert_array_equal(seeded[0].point, seeded[1].point)
    assert seeded[0].counts == seeded[1].counts


def test_solver_descriptions_drive_a_bounded_solve() -> None:
    """Read-only discovery exposes usable option references without an attempted solve.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Discovery normalizes solver names and exposes loadable references. Family
    filters must distinguish scalar optimization from least-squares residual solvers
    without executing either.

    Regression: Prevent mutable solver descriptions or unusable discovery references.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), [0.5], [0.0], [1.0]
    )
    description = describe_solver("Pattern_Search")
    assert description.name == "pattern-search"
    assert description.problem_family == "scalar"
    assert description.options_type is not None
    function, options_type = description.load()
    assert callable(function)
    assert options_type is not None
    options = options_type(max_iterations=0)
    result = solve(problem, description, options=options)
    assert isinstance(result, OptimizationResult)
    assert result.n_iterations == 0
    with pytest.raises(FrozenInstanceError):
        description.name = "changed"
    scalar = list_solvers(problem_family="scalar")
    assert description.name in {item.name for item in scalar}
    assert all(item.problem_family == "scalar" for item in scalar)
    assert {"gauss-newton", "levenberg-marquardt"} <= {
        item.name for item in list_solvers(problem_family="residual")
    }


def test_solver_requests_reject_unknown_names_and_problem_families() -> None:
    """Malformed solver requests fail before any solver execution.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Solver and family names select explicit registry entries. Unknown names cannot
    define a valid callable or problem contract.

    Regression: Prevent unknown solver names or problem families from reaching solver execution.
    """
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="solver"):
        solve(problem, "missing-solver")
    with pytest.raises(ValueError, match="solver"):
        describe_solver("missing-solver")
    with pytest.raises(ValueError, match="problem_family"):
        list_solvers(problem_family="unknown")


@pytest.mark.parametrize(
    ("factory", "keywords"),
    [
        (LocalOptions, {"max_iterations": 1.5}),
        (ActiveSetOptions, {"max_iterations": -1}),
        (ActiveSetOptions, {"lagrange_tolerance": 0.0}),
        (SlpOptions, {"move_limit_update": 1.0}),
        (SqpOptions, {"tolerance": np.inf}),
        (MmaOptions, {"move_limit_fraction": 1.0}),
        (BayesianOptions, {"kernel_length_scale": 0.0}),
        (ParticleSwarmOptions, {"velocity_bounds": np.array([[1.0], [-1.0]])}),
    ],
)
def test_solver_options_reject_invalid_iteration_and_tolerance_controls(
    factory: type[LocalOptions]
    | type[ActiveSetOptions]
    | type[SlpOptions]
    | type[SqpOptions]
    | type[MmaOptions]
    | type[BayesianOptions]
    | type[ParticleSwarmOptions],
    keywords: dict[str, int | float | FloatArray],
) -> None:
    """Invalid types and domains fail before an algorithm starts.

    Parameters
    ----------
    factory : type
        Options constructor selected by pytest to validate the accompanying invalid
        control. Cases: ``LocalOptions``, ``ActiveSetOptions``, ``SlpOptions``,
        ``SqpOptions``, ``MmaOptions``, ``BayesianOptions``,
        ``ParticleSwarmOptions``.
    keywords : dict[str, int | float | FloatArray]
        Deliberately invalid keyword values. The test checks the named field and
        documented exception family. Cases: ``{'max_iterations': 1.5}``,
        ``{'max_iterations': -1}``, ``{'lagrange_tolerance': 0.0}``,
        ``{'move_limit_update': 1.0}``, ``{'tolerance': np.inf}``,
        ``{'move_limit_fraction': 1.0}``, ``{'kernel_length_scale': 0.0}``,
        ``{'velocity_bounds': np.array([[1.0], [-1.0]])}``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Counts need integer domains; tolerances and move fractions need their finite
    positive or bounded domains. Validation errors identify the malformed control
    before solving.

    Regression: Prevent invalid iteration, tolerance, or population controls from being accepted.
    """
    with pytest.raises((TypeError, ValueError), match=next(iter(keywords))):
        factory(**keywords)


def test_custom_solver_reports_the_user_rows_it_caused() -> None:
    """A custom solver receives the counted problem and its options value unchanged.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The solver sweeps x = 0 and x = 1 for the minimum of (x - 1)**2 subject to x <=
    0.8. Only x = 0 is feasible, so the result is x = 0 with objective 1. The counts
    report the two objective rows of the sweep, and the constraint rows of the sweep
    plus the final check.

    Regression: Prevent custom dispatch from losing options payloads or callback row counts.
    """
    rows = {"objective": 0, "constraints": 0}
    received: list[dict[str, int]] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count rows of (x - 1)**2.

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
        Only the supplied sweep rows x = 0 and x = 1 are used. Their costs are one and
        zero, respectively.
        """
        rows["objective"] += len(points)
        return (points[:, 0] - 1.0) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows of the residual x - 0.8.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, [0]] - 0.8``, with one output row per input
            design.

        Notes
        -----
        Residual x - 0.8 is nonpositive only for the feasible sweep row x = 0.
        """
        rows["constraints"] += len(points)
        return points[:, [0]] - 0.8

    def custom_solver(
        problem: OptimizationProblem, *, options: dict[str, int]
    ) -> OptimizationResult:
        """Sweep two designs with the bundled sampling method.

        Parameters
        ----------
        problem : OptimizationProblem
            Optimization problem whose callbacks, bounds, and initial design the fixture
            uses.
        options : dict[str, int]
            Method options or controlled payload accepted through the solver callback
            interface.

        Returns
        -------
        OptimizationResult
            Controlled solve result with its returned design, objective, termination
            status, and available evidence.

        Notes
        -----
        The literal sweep evaluates x = 0 and x = 1 through the counted problem. The
        payload is observed unchanged but does not alter sampling.
        """
        received.append(options)
        return sampling_optimization(
            problem, options=SamplingOptions(points=np.array([[0.0], [1.0]]))
        )

    problem = OptimizationProblem.from_bounds(
        objective,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=inequality),
    )
    payload = {"limit": 3}
    result = solve(problem, custom_solver, options=payload)
    assert isinstance(result, OptimizationResult)
    assert received == [payload]
    assert_allclose(result.point, np.array([0.0]))
    assert result.objective_value == pytest.approx(1.0, abs=5e-8)
    # A completed explicit sweep is a budget stop: a usable feasible design, not a success.
    assert result.feasible and not result.success
    assert rows["objective"] == result.counts.objective >= 2
    assert rows["constraints"] == result.counts.constraints >= 2


def test_workflow_options_reach_each_named_solver() -> None:
    """Feasible-start and best-feasible options run the requested methods to the
    minimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Scalar methods minimize the same nonnegative square at 0.2. The two-objective
    tradeoff retains both extreme designs and excludes dominated archive members.

    Regression: Prevent workflow controls from breaking scalar minima or Pareto extremes.
    """

    scalar = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2,
        np.array([0.8]),
        np.array([0.0]),
        np.array([1.0]),
    )
    local = solve(
        scalar,
        "scipy-minimize",
        options=ScipyMinimizeOptions(scipy_options={"maxiter": 50}),
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    genetic = solve(
        replace(scalar, initial_design=np.array([[0.8], [0.2], [0.4], [0.6]])),
        "genetic-algorithm",
        options=GeneticAlgorithmOptions(
            max_iterations=0,
            population_size=4,
            rng=default_rng(70),
        ),
        feasible_start=FeasibleStartOptions(),
    )
    pattern = solve(
        scalar,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=50, mesh_tolerance=1e-5),
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    multi = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
        np.array([[0.0], [1.0]]),
        np.array([0.0]),
        np.array([1.0]),
    )
    pareto = solve(
        multi,
        "pareto-search",
        options=ParetoSearchOptions(
            max_iterations=1,
            population_size=4,
            rng=default_rng(71),
        ),
        feasible_start=FeasibleStartOptions(),
    )
    assert isinstance(pareto, MultiobjectiveOptimizationResult)
    for result in (local, genetic, pattern):
        assert isinstance(result, OptimizationResult)
        assert_allclose(result.point, [0.2], atol=2e-3, rtol=0.0)
        assert result.objective_value < 4e-6
    assert len(pareto.pareto_designs) > 0
    assert np.any(np.isclose(pareto.pareto_designs[:, 0], 0.0))
    assert np.any(np.isclose(pareto.pareto_designs[:, 0], 1.0))
    for first in pareto.pareto_objectives:
        assert not any(
            np.all(second <= first) and np.any(second < first)
            for second in pareto.pareto_objectives
        )


def test_feasible_start_moves_an_infeasible_start_before_the_solver() -> None:
    """The minimum of (x - 1)**2 subject to x <= 0.8 is x = 0.8; the start 0.9 violates
    it.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The infeasible start 0.9 violates x <= 0.8. Recovery must update the main start
    before optimization, whose constrained square minimum is 0.8.

    Regression: Prevent feasible-start recovery from leaving the main solver's start infeasible.
    """
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2,
        [[0.9]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.8),
    )
    plain = solve(problem, "scipy-minimize")
    recovered = solve(problem, "scipy-minimize", feasible_start=FeasibleStartOptions())
    assert isinstance(plain, OptimizationResult) and isinstance(recovered, OptimizationResult)
    assert plain.feasibility_result is None
    np.testing.assert_allclose(plain.initial_point, [0.9], atol=1e-12)
    assert recovered.feasibility_result is not None
    assert recovered.initial_point[0] <= 0.8 + 1e-6
    np.testing.assert_allclose(recovered.point, [0.8], atol=1e-6)


def test_recovery_weights_squared_equality_residuals() -> None:
    """The recovery equality weight moves the compromise start of incompatible constraints.

    Regression: ``FeasibleStartOptions.equality_residual_weight`` does not reach the recovery
    objective, or a zero weight is accepted.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The constraints ``2 - x <= 0`` and ``x - 1 = 0`` cannot hold together. Below ``x = 2`` the
    recovery minimizes ``(2 - x) + w * (x - 1)**2``, whose derivative ``-1 + 2 w (x - 1)`` is zero
    at ``x = 1 + 1 / (2 w)``: 1.25 for ``w = 2`` and 1.5 for ``w = 1``. A zero weight would ignore
    the equality, so the options reject it.
    """
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        [[0.0]],
        Bounds([0.0], [3.0]),
        NonlinearConstraints(
            combined=lambda x: (2.0 - x[:, :1], x[:, :1] - 1.0),
        ),
    )
    for weight, expected in ((2.0, 1.25), (1.0, 1.5)):
        result = solve(
            problem,
            "sqp",
            feasible_start=FeasibleStartOptions(equality_residual_weight=weight),
        )
        assert isinstance(result, OptimizationResult)
        assert result.feasibility_result is not None
        assert result.feasibility_options is not None
        assert result.feasibility_options.equality_residual_weight == weight
        np.testing.assert_allclose(result.feasibility_result.point, [expected], atol=1e-4)
        np.testing.assert_allclose(result.initial_point, result.feasibility_result.point)
        # The retained recovery problem keeps the weight of its objective value.
        assert result.feasibility_result.problem.objective(
            result.feasibility_result.point.reshape(1, -1)
        )[0] == pytest.approx(result.feasibility_result.objective_value, rel=1e-12)
    with pytest.raises(
        ValueError, match=r"^equality_residual_weight must be finite and positive\.$"
    ):
        FeasibleStartOptions(equality_residual_weight=0.0)


def test_recovery_without_stationarity_check_keeps_the_recovered_design() -> None:
    """Turning off the recovery stationarity check saves constraint rows and keeps every design.

    Regression: Prevent ``FeasibleStartOptions.stationarity`` from being ignored, and prevent
    the check from changing the recovered design or the main solve.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The start (0.9, 0.9, 0.9) violates x0 + x1 + x2 <= 1.5, so SLSQP recovery runs. Its
    stationarity check estimates two gradients of the recovery objective, which evaluates the
    constraint callback. Without the check, the run needs fewer constraint rows. The check runs
    after SciPy returns, so the recovered design and the main result stay the same.
    """
    problem = OptimizationProblem(
        lambda x: np.sum((x - 1.0) ** 2, axis=1),
        np.full((1, 3), 0.9),
        Bounds(np.zeros(3), np.full(3, 2.0)),
        NonlinearConstraints(inequality=lambda x: (np.sum(x, axis=1) - 1.5).reshape(-1, 1)),
    )
    checked = solve(problem, "scipy-minimize", feasible_start=FeasibleStartOptions())
    unchecked = solve(
        problem,
        "scipy-minimize",
        feasible_start=FeasibleStartOptions(stationarity=StationarityOptions(verify=False)),
    )
    assert isinstance(checked, OptimizationResult) and isinstance(unchecked, OptimizationResult)
    assert checked.feasibility_result is not None and unchecked.feasibility_result is not None
    assert unchecked.counts.constraints < checked.counts.constraints
    np.testing.assert_array_equal(
        unchecked.feasibility_result.point, checked.feasibility_result.point
    )
    np.testing.assert_array_equal(unchecked.point, checked.point)
    assert unchecked.status is checked.status


def test_seeded_integer_recovery_reuses_generator_and_retains_controls() -> None:
    """Equal fresh seeds reproduce the full recovery/main workflow's observable result.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    One shared generator advances through integer recovery and the main genetic
    search. Equal fresh seeds and equal controls must reproduce both final designs
    and callback counts.

    Regression: Prevent integer recovery from losing seeded results or retained controls.
    """
    problem = OptimizationProblem(
        lambda points: (points[:, 0] - 3.0) ** 2,
        [[0.0]],
        Bounds([0.0], [4.0]),
        NonlinearConstraints(inequality=lambda points: 2.0 - points[:, 0]),
        integer_variables=np.array([0]),
    )
    results = [
        solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(
                rng=np.random.default_rng(12), population_size=8, max_iterations=2
            ),
            feasible_start=FeasibleStartOptions(
                integer_max_iterations=4, integer_population_size=3
            ),
        )
        for _ in range(2)
    ]
    assert all(isinstance(result, OptimizationResult) for result in results)
    np.testing.assert_allclose(results[0].point, results[1].point, atol=1e-12)
    assert results[0].counts == results[1].counts
    assert results[0].feasibility_result is not None
    assert results[0].feasibility_options.integer_max_iterations == 4
    assert results[0].feasibility_options.rng is not None
    assert results[0].problem.constraints.evaluate(results[0].point).feasible()[0]


def test_recovery_has_an_independent_hard_callback_budget() -> None:
    """Preparation stops within its own cap, and the main solver then begins.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Feasible-start preparation owns a separate total-row cap. Once its single
    admitted objective row is spent, another callback batch must be denied. The
    recovery then reports a budget stop, and the main solver runs without that cap.

    Regression: Prevent feasibility preparation from exceeding its independent hard callback budget.
    """
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.0]],
        Bounds([-2.0], [2.0]),
        NonlinearConstraints(inequality=lambda points: 1.0 - points[:, 0]),
    )
    result = solve(
        problem,
        "scipy-minimize",
        feasible_start=FeasibleStartOptions(evaluation_budget=EvaluationBudget(total=1)),
    )
    recovery = result.feasibility_result
    assert recovery is not None
    assert recovery.status is OptimizationStatus.MAX_EVALUATIONS
    assert recovery.counts.objective + recovery.counts.constraints == 1
    assert result.counts.objective > 1


def test_best_feasible_selection_replaces_an_infeasible_final_design() -> None:
    """The start x = 0 is the only feasible candidate after one step to x = 1.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The default penalty constant is zero, so the steepest-descent merit is -x and
    ignores x**2 <= 0.25. On the interval [0, 1] of step lengths, a decreasing
    linear merit has its minimum at the upper end. Thus the one step reaches the
    bound x = 1, which violates the constraint.

    Regression: Prevent an infeasible terminal design from replacing an available feasible start.
    """
    problem = OptimizationProblem(
        lambda x: -x[:, 0],
        [[0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] ** 2 - 0.25),
    )
    one_step = LocalOptions(max_iterations=1)
    final = solve(problem, "steepest-descent", options=one_step)
    selected = solve(problem, "steepest-descent", options=one_step, return_best_feasible=True)
    assert isinstance(final, OptimizationResult) and isinstance(selected, OptimizationResult)
    assert not final.feasible
    np.testing.assert_allclose(selected.point, [0.0], atol=1e-12)
    assert selected.objective_value == pytest.approx(0.0, abs=1e-12)
    assert selected.feasible


@pytest.mark.parametrize(
    ("options", "solver_status"),
    [
        (LocalOptions(max_iterations=1), OptimizationStatus.MAX_ITERATIONS),
        (LocalOptions(), OptimizationStatus.INFEASIBLE),
    ],
)
def test_best_feasible_selection_status_describes_the_returned_design(
    options: LocalOptions, solver_status: OptimizationStatus
) -> None:
    """The merit -x drives steepest descent to the bound x = 1, which violates x**2 <=
    0.25.

    Parameters
    ----------
    options : LocalOptions
        Selected method options or custom-solver payload, passed unchanged by the
        caller. Cases: ``LocalOptions(max_iterations=1)``, ``LocalOptions()``.
    solver_status : OptimizationStatus
        Termination of the original solver before best-feasible replacement. Cases:
        ``OptimizationStatus.MAX_ITERATIONS``, ``OptimizationStatus.INFEASIBLE``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    One step stops at the iteration budget. With the default budget the projected
    gradient is zero at the bound, so the solver converges to an infeasible design.
    Only the start x = 0 is feasible, and the solver did not stop there.

    Regression: Prevent earlier feasible selections from claiming another design's convergence.
    """
    problem = OptimizationProblem(
        lambda x: -x[:, 0],
        [[0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] ** 2 - 0.25),
    )
    selected = solve(problem, "steepest-descent", options=options, return_best_feasible=True)
    assert isinstance(selected, OptimizationResult)
    assert selected.status is OptimizationStatus.BEST_FEASIBLE_SELECTED
    assert selected.solver_status is solver_status
    assert not selected.success
    assert selected.feasible
    np.testing.assert_allclose(selected.point, [0.0], atol=1e-12)


def test_best_feasible_selection_clears_the_final_gradient_norm() -> None:
    """A selected feasible design does not inherit the gradient norm of the solver design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The merit ``(x - 2)**2 + 2 max(0, x - 1)**2`` of the penalty policy has its minimum at
    ``x = 4/3``, which violates ``x - 1 <= 0``. Steepest descent converges there with a known
    projected-gradient norm, so the workflow selects the feasible start ``x = 0``. The solver
    computed no gradient norm that belongs to the start as the returned design.

    Regression: the norm of another design is reported.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-5.0],
        upper=[5.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] - 1.0),
    )
    options = LocalOptions(evaluation=EvaluationOptions(penalty_constant=0.5))
    solver_result = solve(problem, "steepest-descent", options=options)
    assert isinstance(solver_result, GradientOptimizationResult)
    assert solver_result.projected_gradient_norm is not None
    selected = solve(problem, "steepest-descent", options=options, return_best_feasible=True)
    assert isinstance(selected, GradientOptimizationResult)
    assert selected.status is OptimizationStatus.BEST_FEASIBLE_SELECTED
    np.testing.assert_array_equal(selected.point, [0.0])
    assert selected.projected_gradient_norm is None


def test_best_feasible_selection_keeps_a_feasible_converged_result() -> None:
    """The minimum of (x - 0.2)**2 on [0, 1] is x = 0.2; no earlier design is better.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The feasible convex square already converges at 0.2. Selecting the best feasible
    design should preserve the convergence certificate attached to that exact
    terminal point.

    Regression: Prevent best-feasible selection from downgrading a converged feasible optimum.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [0.8], [0.0], [1.0]
    )
    result = solve(problem, "quasi-newton", return_best_feasible=True)
    assert isinstance(result, OptimizationResult)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.solver_status is OptimizationStatus.CONVERGED
    assert result.success
    np.testing.assert_allclose(result.point, [0.2], atol=1e-6)


def test_best_feasible_selection_replaces_a_final_design_outside_the_bounds() -> None:
    """A solver that evaluates x = 0.5 and x = 3 for -x on [0, 1] returns x = 3.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The final design x = 3 has the lower objective -3, but it lies outside the
    bounds. Selection must treat that final design as infeasible and return x = 0.5,
    the best design inside the domain, even though its objective -0.5 is higher. The
    fixture solver stands for any solver that can return a design outside the
    domain; sampling no longer does so while an inside row is feasible. Workflow
    options apply only to named solvers, so a SolverSpec selects the fixture.

    Regression: Prevent out-of-bounds designs from winning feasible selection on cost alone.
    """

    spec = SolverSpec("outside-design", f"{__name__}._outside_design_solver", None)
    problem = OptimizationProblem(lambda points: -points[:, 0], [[0.5]], Bounds([0.0], [1.0]))
    result = solve(problem, spec, return_best_feasible=True)
    assert isinstance(result, OptimizationResult)
    np.testing.assert_allclose(result.point, [0.5], atol=0.0)
    assert result.objective_value == pytest.approx(-0.5, abs=0.0)
    assert result.status is OptimizationStatus.BEST_FEASIBLE_SELECTED
    assert result.feasible
    assert not result.success


def test_pattern_search_workflow_stops_at_the_linear_constraint() -> None:
    """The minimum of (x - 0.9)**2 subject to x <= 0.5 is x = 0.5 with objective 0.16.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The unconstrained square minimum 0.9 violates x <= 0.5. Its closest feasible
    endpoint 0.5 has objective (0.5 - 0.9)**2 = 0.16.

    Regression: Prevent the pattern-search workflow from ignoring an active linear inequality.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.9) ** 2,
        np.array([0.1]),
        np.array([0.0]),
        np.array([1.0]),
        linear_constraints=LinearConstraints(1, [[1.0]], [0.5]),
    )
    constrained = solve(
        problem,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=40, initial_mesh_size=0.25),
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    assert isinstance(constrained, OptimizationResult)
    assert constrained.point[0] <= (0.5 + 1e-6)
    assert constrained.point[0] == pytest.approx(0.5, abs=2e-3)
    assert constrained.objective_value == pytest.approx(0.16, abs=2e-3)


def test_refinement_requires_a_scalar_solver_and_its_own_name() -> None:
    """Reject refinement without a named scalar solver and matching options.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Refinement composes two named scalar solves. A Pareto result has no unique
    scalar design to refine.

    Regression: Prevent invalid refinement families or orphan refinement options.
    """
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="refinement"):
        solve(problem, "pattern-search", refinement="pareto-search")
    with pytest.raises(TypeError, match="refinement"):
        solve(problem, "pattern-search", refinement=solve)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="refinement_options"):
        solve(problem, "pattern-search", refinement_options=ScipyMinimizeOptions())
    with pytest.raises(ValueError, match="refinement"):
        solve(
            OptimizationProblem(
                lambda x: np.column_stack((x[:, 0] ** 2, (1.0 - x[:, 0]) ** 2)),
                [[0.5]],
                Bounds([0.0], [1.0]),
            ),
            "pareto-search",
            options=ParetoSearchOptions(max_iterations=0, population_size=2),
            refinement="scipy-minimize",
        )


def test_repaired_sequential_initial_point_and_value_form_one_coherent_record() -> None:
    """The public initial pair describes the recovered search start.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Recovery changes the search start. A public initial pair must use that recovered
    coordinate and its own square, not the unrecovered start's objective.

    Regression: Prevent recovered sequential starts from retaining the unrecovered cost.
    """
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[0.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(equality=lambda x: x[:, 0] - 1.0),
    )
    result = solve(
        problem,
        "pattern-search",
        refinement="scipy-minimize",
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.initial_objective_value == pytest.approx(
        float(result.initial_point[0] ** 2), abs=1e-6
    )
    np.testing.assert_allclose(result.initial_point, result.search_result.initial_point, atol=1e-6)


def test_feasible_start_logging_and_refinement_retain_each_phase() -> None:
    """Sequential least squares programming (SLSQP) receives a feasible start, and the
    refinement workflow retains both phases.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent recovery or refinement from losing phase results and start continuity.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.25) ** 2,
        np.array([0.9]),
        np.array([0.0]),
        np.array([1.0]),
        linear_constraints=LinearConstraints(1, [[1.0]], [0.8]),
    )
    local = solve(
        problem,
        "scipy-minimize",
        options=ScipyMinimizeOptions(scipy_options={"maxiter": 50}),
        log_evaluations=True,
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    assert isinstance(local, OptimizationResult)
    assert isinstance(local.objective_log, ObjectiveLog)
    assert local.feasibility_result is not None
    assert local.point[0] <= (0.8 + 1e-6)
    assert local.initial_point[0] <= (0.8 + 1e-6)
    assert local.problem.bounds.contains(local.initial_point)[0]
    assert len(local.objective_log.samples) > 0

    constrained = OptimizationProblem.from_bounds(
        problem.objective,
        np.array([0.9]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.8),
    )
    combined = solve(
        constrained,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=4),
        refinement="scipy-minimize",
        refinement_options=ScipyMinimizeOptions(scipy_options={"maxiter": 50}),
        log_evaluations=True,
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    assert isinstance(combined, SequentialOptimizationResult)
    assert combined.objective_log is not None
    assert np.isfinite(combined.search_result.objective_value)
    assert np.isfinite(combined.refinement_result.objective_value)
    assert combined.objective_value == pytest.approx(0.0, abs=5e-7)
    assert_allclose(
        combined.refinement_result.initial_point, combined.search_result.point, atol=1e-6
    )
    assert combined.refinement_result.objective_value <= (
        combined.search_result.objective_value + 1e-6
    )


def test_refinement_merit_matches_its_objective_value() -> None:
    """The merit of a refinement result uses the scalarizer of the refinement phase.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The scalarizer 10 * x**2 + (x - 1)**2 has its minimum 10/11 at x = 1/11. The
    default sum x**2 + (x - 1)**2 would give 101/121 there instead, so a merit that
    fell back to the default policy would disagree with ``objective_value``.

    Regression: Prevent the refinement merit callback from reverting to the default scalarizer.
    """
    problem = OptimizationProblem(
        lambda points: np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1.0) ** 2)),
        [[0.8]],
        Bounds([-2.0], [2.0]),
    )
    evaluation = EvaluationOptions(scalarizer=lambda values: 10.0 * values[:, 0] + values[:, 1])
    result = solve(
        problem,
        "nelder-mead",
        options=NelderMeadOptions(evaluation=evaluation),
        refinement="quasi-newton",
        refinement_options=LocalOptions(evaluation=evaluation),
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.merit_function(result.point)[0] == pytest.approx(
        result.objective_value, abs=1e-15
    )
    assert result.objective_value == pytest.approx(10.0 / 11.0, abs=1e-8)


def test_retained_workflow_results_use_caller_callbacks_after_the_budget_is_used() -> None:
    """Retained phase and recovery results call the caller's model, not the counted
    run.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The refinement workflow starts at the infeasible x = 0.1, so the search phase
    recovers a feasible start first. The second run gets a total budget equal to the
    objective and constraint rows of the first run, so it uses its whole budget.
    Afterwards, the merit of the retained refinement result still returns its
    objective value: it does not charge the finished run. Module-level callbacks let
    the whole result pickle. The restored recovery result evaluates the violation of
    the caller's constraint, 0.4 - 0.1 = 0.3 at the start.

    Regression: Prevent retained phases from charging spent budgets or breaking serialization.
    """

    def problem_with(budget: EvaluationBudget | None) -> OptimizationProblem:
        """Return min (x - 0.2)**2 subject to x >= 0.4 on [0, 1], started at x = 0.1.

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
        return OptimizationProblem(
            _distance_to_point_two,
            [[0.1]],
            Bounds([0.0], [1.0]),
            NonlinearConstraints(inequality=_at_least_point_four),
            evaluation_budget=budget,
        )

    unbudgeted = solve(
        problem_with(None),
        "scipy-minimize",
        refinement="scipy-minimize",
        feasible_start=FeasibleStartOptions(),
    )
    rows = unbudgeted.counts.objective
    total_rows = rows + unbudgeted.counts.constraints
    result = solve(
        problem_with(EvaluationBudget(total=total_rows)),
        "scipy-minimize",
        refinement="scipy-minimize",
        feasible_start=FeasibleStartOptions(),
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.counts.objective == rows
    refinement = result.refinement_result
    for _ in range(2):
        assert refinement.merit_function(refinement.point)[0] == pytest.approx(
            refinement.objective_value, rel=1e-15
        )
    restored = pickle.loads(pickle.dumps(result))
    assert isinstance(restored, SequentialOptimizationResult)
    recovery = restored.search_result.feasibility_result
    assert recovery is not None
    assert recovery.merit_function([0.1])[0] == pytest.approx(0.3, abs=1e-12)
    assert restored.refinement_result.merit_function(restored.point)[0] == pytest.approx(
        restored.objective_value, rel=1e-15
    )


def test_nested_workflow_phases_use_caller_callbacks() -> None:
    """The phases of a workflow result that a custom solver returns also call the
    caller's model.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The custom solver runs its own refinement workflow on the counted problem that
    it receives. The outer workflow rebuilds its retained results recursively. A
    nested phase that kept a counted callback, a local function, would make
    ``pickle`` fail.

    Regression: Prevent nested phases from retaining unserializable counted callbacks.
    """
    spec = SolverSpec(
        "quasi-newton-pair",
        f"{__name__}._quasi_newton_pair",
        "designoptpy.point.options.LocalOptions",
    )
    problem = OptimizationProblem(_distance_to_point_two, [[0.9]], Bounds([0.0], [1.0]))
    settings = LocalOptions(max_iterations=2)
    result = solve(
        problem, spec, options=settings, refinement="quasi-newton", refinement_options=settings
    )
    restored = pickle.loads(pickle.dumps(result))
    assert isinstance(restored, SequentialOptimizationResult)
    nested = restored.search_result
    assert isinstance(nested, SequentialOptimizationResult)
    for phase in (nested.search_result, nested.refinement_result):
        assert phase.merit_function(phase.point)[0] == pytest.approx(
            phase.objective_value, rel=1e-15
        )


def test_sequential_history_uses_completed_search_work_after_retention_cap() -> None:
    """A capped search history cannot restart or shorten the refinement time
    coordinate.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent capped search history from restarting the refinement iteration coordinate.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.37) ** 2, [0.9], [0.0], [1.0]
    )
    result = solve(
        problem,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=4, history_limit=1),
        refinement="scipy-minimize",
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.search_result.n_iterations > len(result.search_result.history)
    assert result.refinement_result.history
    combined = result.history[len(result.search_result.history) :]
    for joined, local in zip(combined, result.refinement_result.history, strict=True):
        assert joined.iteration - local.iteration == result.search_result.n_iterations
        np.testing.assert_allclose(joined.point, local.point, atol=1e-12)
    assert np.all(np.diff([item.iteration for item in result.history]) > 0)
    np.testing.assert_allclose(result.point, [0.37], atol=1e-5)


def test_refinement_caps_combined_logs_without_losing_evaluated_rows() -> None:
    """A final call-record cap includes both phases while work counts remain complete.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Retention caps discard call records, not work. Combined logs must sum both phase
    row totals while keeping the latest refinement call as their final retained
    record.

    Regression: Prevent log caps from losing row totals or the refinement's final call.
    """
    objective_rows = 0
    constraint_rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count real model rows and return an analytic bounded quadratic.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(points[:, 0] - 0.4) ** 2``, with one output row per input
            design.

        Notes
        -----
        The quadratic has its zero minimum at x = 0.4 inside [0, 1]. The local counter
        remains complete after log entries are discarded.
        """
        nonlocal objective_rows
        objective_rows += len(points)
        return (points[:, 0] - 0.4) ** 2

    def constraint(points: FloatArray) -> FloatArray:
        """Count independently called nonlinear rows on a harmless inequality.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``-np.ones(len(points))``, with one output row per input
            design.

        Notes
        -----
        Residual -1 satisfies the inequality for every query. Independent row counts
        detect work omitted by combined logs.
        """
        nonlocal constraint_rows
        constraint_rows += len(points)
        return -np.ones(len(points))

    problem = OptimizationProblem(
        objective, [[0.8]], Bounds([0.0], [1.0]), NonlinearConstraints(inequality=constraint)
    )
    result = solve(
        problem,
        "pattern-search",
        options=PatternSearchOptions(max_iterations=2),
        refinement="scipy-minimize",
        log_evaluations=True,
        log_history_limit=1,
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.success
    np.testing.assert_allclose(result.point, [0.4], atol=1e-5)
    assert result.objective_log is not None and result.constraint_log is not None
    assert len(result.objective_log.inputs) <= 1
    assert len(result.constraint_log.inputs) <= 1
    assert result.objective_log.truncated and result.constraint_log.truncated
    assert result.objective_log.number_of_evaluations == objective_rows
    logged_rows = result.constraint_log.number_of_evaluations
    assert logged_rows is not None
    assert len(result.constraint_log.samples) < logged_rows <= constraint_rows
    assert result.counts.objective == objective_rows
    assert result.counts.constraints == constraint_rows
    # The cap keeps the latest call, which belongs to the refinement phase.
    # The combined row count is the sum of both phase counts.
    for combined, search, refinement in (
        (
            result.objective_log,
            result.search_result.objective_log,
            result.refinement_result.objective_log,
        ),
        (
            result.constraint_log,
            result.search_result.constraint_log,
            result.refinement_result.constraint_log,
        ),
    ):
        assert search is not None and refinement is not None
        np.testing.assert_allclose(combined.inputs[-1], refinement.inputs[-1], atol=0.0)
        assert combined.number_of_evaluations == (
            search.number_of_evaluations + refinement.number_of_evaluations
        )


def test_logged_problem_keeps_one_residual_per_linear_constraint() -> None:
    """The logged copy keeps x <= 1.5 once, so the bounded minimum of (x - 2)**2 is x =
    1.5.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The linear inequality x <= 1.5 has one residual column. The closest feasible
    design to two is 1.5, where that single residual vanishes.

    Regression: Prevent logging from duplicating affine constraint rows in the returned problem.
    """
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 2.0) ** 2,
        [[1.0]],
        Bounds([0.0], [2.0]),
        linear_constraints=LinearConstraints(1, [[1.0]], [1.5]),
    )
    result = solve(
        problem,
        "pattern-search",
        log_evaluations=True,
        options=PatternSearchOptions(max_iterations=40, initial_mesh_size=0.25),
    )
    assert isinstance(result, PatternSearchResult)
    assert result.objective_log is not None
    np.testing.assert_allclose(result.point, [1.5], atol=1e-9)
    assert result.final_constraints.inequality.shape == (1, 1)
    np.testing.assert_allclose(result.final_constraints.inequality, [[0.0]], atol=1e-9)


@pytest.mark.parametrize("solver", ["scipy-minimize", "pattern-search"])
@pytest.mark.parametrize("return_best_feasible", [False, True])
def test_evaluation_logging_leaves_returned_design_and_counts_unchanged(
    solver: str, return_best_feasible: bool
) -> None:
    """A logged run repeats the unlogged arithmetic, so 1e-15 relative covers its
    results.

    Parameters
    ----------
    solver : str
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``'scipy-minimize'``, ``'pattern-search'``.
    return_best_feasible : bool
        Whether the workflow selects the best feasible observed design. Cases:
        ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Logging wraps existing callback calls without adding model arithmetic. Equal
    inputs and controls should therefore preserve final designs, objective values,
    row counts, and batch counts.

    Regression: Prevent optional logging from changing designs, objective values, or work.
    """
    problem = OptimizationProblem(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [[0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda points: points[:, :1] ** 2 - 0.25),
    )
    plain = solve(problem, solver, return_best_feasible=return_best_feasible)
    logged = solve(problem, solver, return_best_feasible=return_best_feasible, log_evaluations=True)
    assert isinstance(plain, OptimizationResult) and isinstance(logged, OptimizationResult)
    assert logged.objective_log is not None and logged.constraint_log is not None
    np.testing.assert_allclose(logged.point, plain.point, rtol=1e-15, atol=0.0)
    assert logged.objective_value == pytest.approx(plain.objective_value, rel=1e-15, abs=0.0)
    assert logged.counts.objective == plain.counts.objective
    assert logged.counts.constraints == plain.counts.constraints
    assert logged.counts.objective_batches == plain.counts.objective_batches
    assert logged.counts.constraint_batches == plain.counts.constraint_batches


def test_logging_counts_each_call_of_separate_constraint_callbacks() -> None:
    """Logged and unlogged runs count exactly the rows that the user callbacks
    received.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    SciPy sequential least squares programming (SLSQP) requests the inequality and
    the equality group in separate calls. The logger keeps the two user callbacks
    separate, so each runs only for its own group, as without logging. The
    constraint log holds one entry per user-callback call.

    Regression: Prevent logging from merging separate constraint calls or miscounting rows.
    """
    received = {"objective": 0, "inequality": 0, "equality": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count rows and return the squared distance to (0.3, 0.4).

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2``,
            with one output row per input design.

        Notes
        -----
        Squared distance to (0.3, 0.4) has a unique zero unconstrained minimum. The
        equality and inequality shift the feasible minimum to (0.3, 0.3).
        """
        received["objective"] += len(points)
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows and return x + y - 0.6, which is feasible when nonpositive.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, :1] + points[:, 1:2] - 0.6``, with one output
            row per input design.

        Notes
        -----
        The residual is nonpositive for x + y <= 0.6. Keeping this callback separate
        exposes duplicate group evaluation.
        """
        received["inequality"] += len(points)
        return points[:, :1] + points[:, 1:2] - 0.6

    def equality(points: FloatArray) -> FloatArray:
        """Count rows and return x - 0.3, which is feasible when zero.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, :1] - 0.3``, with one output row per input
            design.

        Notes
        -----
        The zero residual fixes x = 0.3. With x + y <= 0.6, the closest feasible design
        to (0.3, 0.4) is (0.3, 0.3).
        """
        received["equality"] += len(points)
        return points[:, :1] - 0.3

    problem = OptimizationProblem(
        objective,
        [[0.9, 0.9]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=inequality, equality=equality),
    )
    counts: dict[bool, tuple[int, int, int | None, int | None]] = {}
    for log_evaluations in (False, True):
        received.update(objective=0, inequality=0, equality=0)
        result = solve(problem, "scipy-minimize", log_evaluations=log_evaluations)
        assert isinstance(result, OptimizationResult)
        assert result.counts.objective == received["objective"]
        assert result.counts.constraints == received["inequality"] + received["equality"]
        counts[log_evaluations] = (
            result.counts.objective,
            result.counts.constraints,
            result.counts.objective_batches,
            result.counts.constraint_batches,
        )
    assert counts[True] == counts[False]
    log = result.constraint_log
    assert log is not None
    assert log.number_of_evaluations == result.counts.constraints
    assert log.inequality.shape == (received["inequality"], 1)
    assert log.equality.shape == (received["equality"], 1)
    np.testing.assert_allclose(log.equality, log.equality_samples[:, :1] - 0.3, atol=0.0)


@pytest.mark.parametrize("multiobjective", [False, True])
def test_generated_population_skips_absent_start_and_checks_restrictions(
    multiobjective: bool,
) -> None:
    """Generated designs satisfy bounds, integer coordinates, and both constraint
    sources.

    Parameters
    ----------
    multiobjective : bool
        True returns two response columns; False returns one scalar objective per
        design row. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    An empty initial matrix means no supplied design. Generated rows still need
    bounds, integer projection, and both linear and nonlinear constraint
    qualification.

    Regression: Prevent absent starts from causing empty callbacks or bypassed restrictions.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Return a finite scalar or two finite opposing objectives for every requested
        row.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            One sum-of-squares value per row, or two opposing columns x0**2 and (1 -
            x0)**2 when multiobjective is True.

        Notes
        -----
        The literal output is ``np.sum(points ** 2, axis=1)``.
        """
        assert len(points) > 0, "an absent initial design must not reach the objective"
        if multiobjective:
            return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))
        return np.sum(points**2, axis=1)

    def inequality(points: FloatArray) -> FloatArray:
        """Accept bounded first coordinates and reject an unexpected empty preparation
        batch.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, :1] - 1.0``, with one output row per input
            design.

        Notes
        -----
        Generated rows lie in [0, 1] in each coordinate, so this inequality is
        satisfied. Empty input would expose unwanted preparation of an absent start.
        """
        assert len(points) > 0, "an absent initial design must not reach the constraint"
        return points[:, :1] - 1.0

    problem = OptimizationProblem.from_bounds(
        objective,
        np.empty((0, 2)),
        [0.0, 0.0],
        [1.0, 1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        linear_constraints=LinearConstraints(2, [[1.0, 1.0]], [2.0]),
        integer_variables=[1],
    )
    generator = np.random.default_rng(21)
    if multiobjective:
        result = solve(
            problem,
            "pareto-search",
            options=ParetoSearchOptions(population_size=4, max_iterations=0, rng=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, MultiobjectiveOptimizationResult)
        selected = result.pareto_designs
        assert selected.shape[0] > 0
        assert result.initial_feasible_design.shape == (0, 2)
        assert result.constraint_violation_feasible is None
    else:
        result = solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=0, rng=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, OptimizationResult)
        selected = result.point.reshape(1, -1)
        assert np.isfinite(result.objective_value)
    assert result.feasibility_result is None
    assert result.feasible
    assert np.all(problem.domain_contains(selected))
    assert np.all(result.problem.evaluate_constraints(selected).feasible())


@pytest.mark.parametrize("multiobjective", [False, True])
def test_generated_population_does_not_invent_feasibility(multiobjective: bool) -> None:
    """An always-violated requirement remains infeasible after generating a population.

    Parameters
    ----------
    multiobjective : bool
        True returns two response columns; False returns one scalar objective per
        design row. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The constant residual 0.5 violates every generated row. Population construction
    alone cannot turn an absent feasible candidate into evidence of feasibility.

    Regression: Prevent generated populations from certifying an always-violated requirement.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Return finite objectives so the constraint determines the acceptance outcome.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            One x**2 value per row, or two opposing columns x and 1 - x when
            multiobjective is True.

        Notes
        -----
        The literal output is ``points[:, 0] ** 2``.
        """
        if multiobjective:
            return np.column_stack((points[:, 0], 1.0 - points[:, 0]))
        return points[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        np.empty((0, 1)),
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.full((len(points), 1), 0.5)),
    )
    generator = np.random.default_rng(22)
    if multiobjective:
        result = solve(
            problem,
            "pareto-search",
            options=ParetoSearchOptions(population_size=4, max_iterations=0, rng=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, MultiobjectiveOptimizationResult)
        assert result.pareto_designs.shape == (0, 1)
    else:
        result = solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=0, rng=generator),
            feasible_start=FeasibleStartOptions(),
        )
    assert not result.feasible
    assert not result.success
    assert result.feasibility_result is None


def test_final_check_rejects_a_fractional_returned_integer_design() -> None:
    """Final qualification overrides claimed convergence for a fractional integer
    proposal.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The returned coordinate 0.5 lies inside the box but violates its integer
    restriction. Final domain qualification must override the backend's convergence
    claim.

    Regression: Prevent backend claims from certifying fractional returned integer designs.
    """

    def fractional_solver(problem: OptimizationProblem) -> OptimizationResult:
        """Represent a backend that claims convergence without enforcing integer
        restrictions.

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
        The fixture returns x = 0.5 with a convergence claim despite an integer
        restriction. Final workflow qualification must reject that claim.
        """
        point = np.array([0.5])
        return OptimizationResult(
            problem=problem,
            point=point,
            objective_value=float(problem.objective(point.reshape(1, -1))[0]),
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="Backend claimed convergence.",
            n_iterations=0,
            counts=EvaluationCounts(),
            initial_point=np.array([0.0]),
            initial_objective_value=0.0,
        )

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.0]],
        [0.0],
        [2.0],
        integer_variables=[0],
    )
    result = solve(problem, fractional_solver)
    assert not result.feasible
    assert not result.success
    assert result.status is OptimizationStatus.INFEASIBLE
    assert result.point[0] == pytest.approx(0.5, abs=1e-12)


def test_refinement_workflow_keeps_a_better_search_design() -> None:
    """A costlier or infeasible refinement design does not replace a qualified search design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Pattern search minimizes (x - 0.2)**2 on [0, 1] to x = 0.2. The first refinement fixture
    ends at the feasible upper bound x = 1, with the higher objective 0.64. The second fixture
    ends at x = 3, outside the bounds, so its final check fails. In both cases the workflow
    returns the search design with its own objective and status, and names the search phase.
    The first fixture also refines a Nelder-Mead search, with the merit policy 2 * f in the
    options of both phases, with and without feasible-start recovery. It records no policy in
    its result, so the workflow records the policy of its options, and the selection compares
    the costs instead of treating the phases as having different merit scales.

    Regression: Prevent a failed or costlier refinement from replacing a better qualified
    search design, also when a custom refinement records no merit policy.
    """
    problem = OptimizationProblem(
        lambda points: (points[:, 0] - 0.2) ** 2, [[0.9]], Bounds([0.0], [1.0])
    )
    for fixture in ("_upper_bound_solver", "_outside_design_solver"):
        spec = SolverSpec(fixture, f"{__name__}.{fixture}", None)
        result = solve(problem, "pattern-search", refinement=spec)
        assert isinstance(result, SequentialOptimizationResult)
        assert result.returned_phase == "search"
        assert_allclose(result.point, result.search_result.point, atol=0.0)
        assert result.point[0] == pytest.approx(0.2, abs=1e-5)
        assert result.objective_value == result.search_result.objective_value
        assert result.status is result.search_result.status
        assert result.success is result.search_result.success
        assert result.feasible
    doubled = EvaluationOptions(scalarizer=lambda values: 2.0 * values[:, 0])
    upper = SolverSpec(
        "_upper_bound_solver",
        f"{__name__}._upper_bound_solver",
        "designoptpy.point.options.LocalOptions",
    )
    for feasible_start in (None, FeasibleStartOptions()):
        weighted = solve(
            problem,
            "nelder-mead",
            options=NelderMeadOptions(evaluation=doubled),
            refinement=upper,
            refinement_options=LocalOptions(evaluation=doubled),
            feasible_start=feasible_start,
        )
        assert isinstance(weighted, SequentialOptimizationResult)
        assert weighted.returned_phase == "search"
        assert weighted.point[0] == pytest.approx(0.2, abs=1e-3)
        assert weighted.refinement_result.evaluation_options is doubled


def test_refinement_workflow_returns_a_qualified_refinement_that_costs_no_more() -> None:
    """A qualified refinement design that costs no more than the search design is returned.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Pattern search with two iterations stops away from the minimum x = 0.2 of (x - 0.2)**2.
    SLSQP then reaches x = 0.2 from there, which costs less, so the workflow returns the
    refinement design and names the refinement phase. A custom SolverSpec refinement that
    returns x = 0.2 without its own final check (``feasible`` None) is checked before the
    selection, so it is returned as well.

    Regression: Prevent the phase selection from discarding an improving refinement, also one
    from a custom solver that leaves the final check to the workflow.
    """
    problem = OptimizationProblem(
        lambda points: (points[:, 0] - 0.2) ** 2, [[0.9]], Bounds([0.0], [1.0])
    )
    custom = SolverSpec("_known_minimum_solver", f"{__name__}._known_minimum_solver", None)
    for refinement in ("scipy-minimize", custom):
        result = solve(
            problem,
            "pattern-search",
            options=PatternSearchOptions(max_iterations=2),
            refinement=refinement,
        )
        assert isinstance(result, SequentialOptimizationResult)
        assert result.search_result.objective_value > 1e-4
        assert result.returned_phase == "refinement"
        assert_allclose(result.point, result.refinement_result.point, atol=0.0)
        assert result.point[0] == pytest.approx(0.2, abs=1e-5)
        assert result.feasible


@pytest.mark.parametrize("solver", ["quasi-newton", "steepest-descent"])
def test_best_feasible_selection_reuses_the_residuals_of_gradient_records(solver: str) -> None:
    """Selection reuses stored gradient-record residuals and keeps the selected design.

    Regression: with ``reuse_history_residuals`` (default True) the best-feasible selection must
    evaluate the constraints only at the start, and turning the reuse off must evaluate every
    retained record and the final design again with the same selected design and status.

    Parameters
    ----------
    solver : str
        Bundled gradient method whose records hold the residuals. Cases: ``"quasi-newton"`` and
        ``"steepest-descent"``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The constraint ``x0 + x1 - 1.5 <= 0`` is deterministic, so a stored residual equals a new
    one. The final design equals the last record point, so only the start lacks a record: the
    reuse saves one constraint row per retained record plus one for the final design.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum((points - 1.0) ** 2, axis=1),
        [[-0.5, 0.2]],
        [-2.0, -2.0],
        [2.0, 2.0],
        constraints=NonlinearConstraints(
            inequality=lambda points: points[:, 0] + points[:, 1] - 1.5
        ),
    )
    reused, fresh = (
        solve(problem, solver, return_best_feasible=True, reuse_history_residuals=reuse)
        for reuse in (True, False)
    )
    assert isinstance(reused, OptimizationResult) and isinstance(fresh, OptimizationResult)
    assert reused.history
    assert reused.status is fresh.status
    np.testing.assert_array_equal(reused.point, fresh.point)
    assert reused.objective_value == fresh.objective_value
    assert reused.feasible is fresh.feasible
    assert fresh.counts.constraints - reused.counts.constraints == len(reused.history) + 1
    with pytest.raises(TypeError, match="reuse_history_residuals"):
        solve(problem, solver, reuse_history_residuals=1)  # type: ignore[arg-type]


def _half_bound_problem(upper: float = 1.0) -> OptimizationProblem:
    """Return ``min x`` subject to ``0.5 - x <= 0`` (tolerance 1e-6) on ``[0, upper]``.

    Parameters
    ----------
    upper : float
        Upper bound of the design variable; default 1.

    Returns
    -------
    OptimizationProblem
        One-variable problem whose constrained minimum is ``x = 0.5``, started at ``upper``.
    """
    return OptimizationProblem(
        lambda points: points[:, 0],
        [[upper]],
        Bounds([0.0], [upper]),
        NonlinearConstraints(inequality=lambda points: 0.5 - points[:, :1]),
    )


def test_return_constraint_tolerance_judges_the_returned_design() -> None:
    """A returned-design tolerance of zero rejects a design that the source tolerance accepts.

    Regression: the returned-design check ignores ``return_constraint_tolerance``.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Sampling returns 0.4999995, the cheaper point, because its residual 5e-7 lies within the
    source tolerance 1e-6. With ``return_constraint_tolerance=0.0`` the same design fails the
    exact check. An exhausted sweep is not a converged status, so the status stays; ``success``
    is False in both runs, so ``feasible`` carries the check.
    """
    problem = _half_bound_problem()
    options = SamplingOptions(points=np.array([[0.4999995], [0.6]]))
    default = solve(problem, "sampling", options=options)
    exact = solve(problem, "sampling", options=options, return_constraint_tolerance=0.0)
    assert isinstance(default, OptimizationResult) and isinstance(exact, OptimizationResult)
    assert_allclose(default.point, [0.4999995], atol=0.0)
    assert default.feasible is True
    assert_allclose(exact.point, [0.4999995], atol=0.0)
    assert exact.feasible is False
    assert exact.success is False
    assert exact.status is default.status


def test_return_constraint_tolerance_selects_the_phase_with_one_rule() -> None:
    """One returned-design tolerance judges both phases, so the exact search design wins.

    Regression: the phases are compared with the source tolerance, so a slightly infeasible
    cheaper refinement replaces an exactly feasible search design.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The search samples 0.5 (residual 0), the refinement samples 0.4999995 (residual 5e-7). With
    the source tolerance 1e-6 both pass, and the cheaper refinement is returned. With
    ``return_constraint_tolerance=0.0`` only the search passes, so the search is returned.
    """
    problem = _half_bound_problem()
    search = SamplingOptions(points=np.array([[0.5]]))
    refinement = SamplingOptions(points=np.array([[0.4999995]]))
    default = solve(
        problem, "sampling", options=search, refinement="sampling", refinement_options=refinement
    )
    exact = solve(
        problem,
        "sampling",
        options=search,
        refinement="sampling",
        refinement_options=refinement,
        return_constraint_tolerance=0.0,
    )
    assert isinstance(default, SequentialOptimizationResult)
    assert isinstance(exact, SequentialOptimizationResult)
    assert default.returned_phase == "refinement"
    assert exact.returned_phase == "search"
    assert_allclose(exact.point, [0.5], atol=0.0)
    assert exact.feasible is True
    assert exact.refinement_result.feasible is False


def test_return_constraint_tolerance_must_not_exceed_the_source_tolerance() -> None:
    """A returned-design tolerance above the source tolerance fails before any callback.

    Regression: a looser returned check could turn a design that the search judged infeasible
    into a feasible one, so status and ``feasible`` could disagree.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The source tolerance is 1e-6, so 1e-3 is too large; a negative value and a Pareto solver
    are rejected too.
    """
    problem = _half_bound_problem()
    with pytest.raises(
        ValueError,
        match=r"^return_constraint_tolerance must not exceed the constraint tolerance of the "
        r"problem\.$",
    ):
        solve(problem, "sampling", return_constraint_tolerance=1e-3)
    with pytest.raises(
        ValueError, match=r"^return_constraint_tolerance must be finite and nonnegative\.$"
    ):
        solve(problem, "sampling", return_constraint_tolerance=-1.0)
    with pytest.raises(
        ValueError, match=r"^return_constraint_tolerance applies only to scalar solvers\.$"
    ):
        solve(problem, "pareto-search", return_constraint_tolerance=0.0)


@pytest.mark.parametrize(
    ("lower", "upper", "backoff", "expected_lower", "expected_upper", "expected_smallest"),
    [
        (
            [0.0, -np.inf, 1.0, -2.0],
            [10.0, 5.0, 1.0, np.inf],
            0.1,
            [1.0, -np.inf, 1.0, -1.9],
            [9.0, 4.9, 1.0, np.inf],
            0.1,
        ),
        ([0.0, 0.0], [1.0, 0.001], 0.6, [0.5, 0.0005], [0.5, 0.0005], 0.0005),
        ([0.0, 0.0], [0.01, 100.0], 0.002, [2e-05, 0.2], [0.009980000000000001, 99.8], 2e-05),
        ([-1.0], [1.0], 0.0, [-1.0], [1.0], 0.0),
        ([-1e308], [1e308], 0.25, [-5e307], [5e307], 0.25),
    ],
)
def test_backed_off_bounds_follow_the_width_rule(
    lower: list[float],
    upper: list[float],
    backoff: float,
    expected_lower: list[float],
    expected_upper: list[float],
    expected_smallest: float,
) -> None:
    """Bounds move inward by a width-relative or an absolute back-off, without crossing.

    Regression: a wrong width scale, a missed one-sided bound, a crossing interval, or an
    overflow of the width ``ub - lb``.

    Parameters
    ----------
    lower, upper : list[float]
        Bounds of the case.
    backoff : float
        Back-off ``d``.
    expected_lower, expected_upper : list[float]
        Exact float64 results of the product rule, from the reference vector
        ``G113-backed-off-bounds.json``.
    expected_smallest : float
        Exact smallest back-off.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Case 1: the width-10 coordinate moves by ``0.1 * 10 = 1``, the one-sided coordinates by 0.1,
    and the fixed coordinate stays. Case 2: ``d >= 1/2`` collapses both coordinates to their
    midpoints, and the narrow coordinate gives ``s_min = 0.0005``. Case 3: the narrow coordinate
    moves by ``0.002 * 0.01 = 2e-5``, which is ``s_min``. Case 4: zero back-off returns copies.
    Case 5: ``0.25 * 1e308 - 0.25 * (-1e308) = 5e307`` stays finite, while the width would
    overflow.
    """
    tightened_lower, tightened_upper, smallest = backed_off_bounds(lower, upper, backoff)
    assert tightened_lower.tolist() == expected_lower
    assert tightened_upper.tolist() == expected_upper
    assert smallest == expected_smallest


def test_constraint_backoff_returns_a_design_inside_the_original_constraints() -> None:
    """A back-off returns a design with a margin inside the original constraint.

    Regression: the back-off is ignored, or the final check uses the tightened constraints.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem minimizes ``x`` subject to ``0.5 - x <= 0`` on ``[0, 2]`` from ``x = 1.5``. The
    back-off ``1e-3`` tightens the constraint to ``x >= 0.501`` and the bounds to
    ``[0.002, 1.998]``; ``s_min = 1e-3`` gives the tolerance ``1e-4``. SQP therefore ends within
    ``1e-4`` of 0.501. That design meets the original constraint exactly, so it is feasible also
    with ``return_constraint_tolerance=0.0``, and its raw constraint violation is zero. The logs
    hold the original residuals ``0.5 - x``, which are negative at the tightened designs.
    """
    problem = _half_bound_problem(upper=2.0)
    problem = replace(problem, initial_design=np.array([[1.5]]))
    result = solve(
        problem,
        "sqp",
        constraint_backoff=1e-3,
        return_constraint_tolerance=0.0,
        log_evaluations=True,
    )
    assert isinstance(result, OptimizationResult)
    assert 0.5009 <= result.point[0] <= 0.5011
    assert result.feasible is True
    assert result.constraint_violation == 0.0
    assert result.constraint_log is not None
    assert np.max(result.constraint_log.inequality) < 0.0
    assert result.problem is problem


def test_constraint_backoff_rejects_invalid_requests() -> None:
    """Invalid back-off requests fail before any callback call.

    Regression: an invalid back-off fails late, after model work, or is silently ignored.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A negative back-off has no meaning, a back-off tolerance without a back-off would be an
    unused input, a Pareto archive has no single returned design to qualify, and a back-off of an
    integer coordinate would move it off the integer lattice.
    """
    calls = {"count": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count the call and return the first coordinate.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, 1).

        Returns
        -------
        FloatArray
            First coordinate of each row.
        """
        calls["count"] += 1
        return points[:, 0]

    problem = OptimizationProblem(objective, [[1.0]], Bounds([0.0], [2.0]))
    integer = replace(problem, integer_variables=np.array([0]))
    requests: list[tuple[Callable[[], object], str]] = [
        (
            lambda: solve(problem, "sqp", constraint_backoff=-1e-3),
            "constraint_backoff must be finite and nonnegative.",
        ),
        (
            lambda: solve(problem, "sqp", backoff_tolerance=1e-4),
            "backoff_tolerance requires constraint_backoff > 0.",
        ),
        (
            lambda: solve(problem, "pareto-search", constraint_backoff=1e-3),
            "constraint_backoff applies only to scalar solvers.",
        ),
        (
            lambda: solve(integer, "differential-evolution", constraint_backoff=1e-3),
            "constraint_backoff requires a problem without integer_variables.",
        ),
    ]
    for request, message in requests:
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            request()
    assert calls["count"] == 0


def test_tightened_refinement_phase_keeps_its_tightened_problem() -> None:
    """With refinement, only the refinement phase is tightened, and its result describes that.

    Regression: the search phase is tightened too, or the retained refinement phase mixes the
    tightened bounds with the original constraints after the workflow returns.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The search samples 0.5 on the original constraint ``0.5 - x <= 0``. The tightened refinement
    phase solves ``0.5 - x + 1e-3 <= 0`` on ``[0.002, 1.998]``. After the run, its retained
    problem evaluates the shifted residual through the caller's callback, so the residual at
    ``x = 0.5`` is ``1e-3``, while the search phase and the top-level result keep the original
    problem. The refinement design costs more than the exact search design, so the search is
    returned.
    """
    problem = _half_bound_problem(upper=2.0)
    result = solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[0.5]])),
        refinement="sqp",
        constraint_backoff=1e-3,
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.returned_phase == "search"
    assert result.problem is problem
    refined = result.refinement_result
    assert 0.5009 <= refined.point[0] <= 0.5011
    assert refined.feasible is True
    assert_allclose(refined.problem.bounds.lower, [0.002], rtol=0.0, atol=1e-15)
    shifted = refined.problem.evaluate_constraints([[0.5]])
    assert_allclose(shifted.inequality, [[1e-3]], rtol=1e-12)
    assert_allclose(shifted.inequality_tolerance, [1e-4], rtol=1e-12)
    original = result.search_result.problem.evaluate_constraints([[0.5]])
    assert_allclose(original.inequality, [[0.0]], atol=0.0)


def test_tightened_refinement_check_qualifies_the_returned_design_once() -> None:
    """A returned tightened refinement design keeps its original-constraint check as witness.

    Regression: the workflow boundary queries the same design a second time, so a budget that
    admitted the refinement check ends with MAX_EVALUATIONS and ``feasible=None``.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem minimizes ``x`` subject to ``0.5 - x <= 0`` on ``[0, 2]`` with a budget of five
    rows. Sampling at ``x = 1`` costs two rows. The custom refinement evaluates the objective at
    0.6 and 0.8 (two rows) and returns 0.6; its boundary checks 0.6 against the original
    constraint (the fifth row). That check is the only observation of the constraint at 0.6, so
    the workflow must reuse it.
    """
    problem = replace(
        _half_bound_problem(upper=2.0),
        initial_design=np.array([[1.0]]),
        evaluation_budget=EvaluationBudget(total=5),
    )
    refinement = SolverSpec(
        "two-point-refinement", f"{__name__}._two_point_refinement_solver", None
    )
    result = solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[1.0]])),
        refinement=refinement,
        constraint_backoff=1e-3,
    )
    assert isinstance(result, SequentialOptimizationResult)
    assert result.returned_phase == "refinement"
    assert result.refinement_result.feasible is True
    assert result.status == OptimizationStatus.CONVERGED
    assert result.feasible is True
    assert result.success is True
    assert result.constraint_violation == 0.0
    assert (result.counts.objective, result.counts.constraints) == (3, 2)


def test_nested_tightened_phases_keep_every_back_off_after_the_run() -> None:
    """A back-off inside a tightened phase adds to the outer back-off in the retained problems.

    Regression: the rebuild of the retained nested phases keeps only the inner back-off, so a
    retained problem no longer describes the problem that its solver received.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The outer refinement phase solves ``0.5 - x + 0.1 <= 0``. Its custom solver runs a nested
    sampling solve whose refinement adds the back-off 0.02. At ``x = 0.8`` the original residual
    is -0.3, the outer tightened residual -0.2, and the nested refinement residual -0.18. The
    nested solve logs its calls, so its logged view must keep the outer back-off too.
    """
    problem = replace(_half_bound_problem(upper=2.0), initial_design=np.array([[1.5]]))
    nested = SolverSpec("nested-backoff", f"{__name__}._nested_backoff_solver", None)
    result = solve(
        problem,
        "sampling",
        options=SamplingOptions(points=np.array([[1.5]])),
        refinement=nested,
        constraint_backoff=0.1,
    )
    assert isinstance(result, SequentialOptimizationResult)
    outer = result.refinement_result
    assert isinstance(outer, SequentialOptimizationResult)
    design = np.array([[0.8]])
    assert_allclose(result.problem.evaluate_constraints(design).inequality, [[-0.3]], rtol=1e-12)
    assert_allclose(outer.problem.evaluate_constraints(design).inequality, [[-0.2]], rtol=1e-12)
    assert_allclose(
        outer.search_result.problem.evaluate_constraints(design).inequality, [[-0.2]], rtol=1e-12
    )
    assert_allclose(
        outer.refinement_result.problem.evaluate_constraints(design).inequality,
        [[-0.18]],
        rtol=1e-12,
    )
