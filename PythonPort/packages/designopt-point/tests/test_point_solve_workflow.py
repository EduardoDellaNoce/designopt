"""Check solver selection, discovery, and the workflow options of solve.

Analytic one-variable problems give known starts, minima, and feasible candidates.
Feasible-start recovery, best-feasible selection, refinement, and logging keep each phase result.
Returned designs pass an independent final check of bounds, residuals, and integer coordinates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.point import (
    ActiveSetOptions,
    AugmentedLagrangianOptions,
    BayesianOptions,
    CovarianceMatrixAdaptationOptions,
    EvaluationBudgetExceededError,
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
    TrustRegionOptions,
    describe_solver,
    list_solvers,
    sampling_optimization,
    solve,
)
from designopt.point.methods.pattern_search import PatternSearchResult
from designopt.point.problem import Bounds, EvaluationBudget, FloatArray
from designopt.point.results import EvaluationCounts, OptimizationResult, OptimizationStatus
from designopt.point.workflow_dispatch import SolverSpec
from designopt.point.workflow_logging import ObjectiveLog


@pytest.mark.parametrize(
    "solver,options",
    [
        ("trust-region", TrustRegionOptions()),
        ("limited-memory-bfgs", LimitedMemoryBFGSOptions()),
        ("nelder-mead", NelderMeadOptions()),
        (
            "covariance-matrix-adaptation",
            CovarianceMatrixAdaptationOptions(generator=np.random.default_rng(35)),
        ),
    ],
)
def test_named_box_methods_find_known_minimum(solver: str, options: object) -> None:
    """Public solver selection preserves the known minimum for each Python method."""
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
    """The public constrained route reports the raw cost at the equality optimum."""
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
def test_named_residual_methods_fit_inconsistent_data(solver: str, options: object) -> None:
    """A valid least-squares optimum can have nonzero residual and cost."""
    problem = LeastSquaresProblem(
        residual=lambda points: points[:, :1] - np.array([1.0, 3.0]),
        initial_design=np.array([0.0]),
    )
    result = solve(problem, solver, options=options)
    assert result.success
    assert_allclose(result.point, [2.0], atol=1e-6)
    assert_allclose(result.objective_value, 1.0, atol=1e-10)


def test_dispatch_rejects_incompatible_problem_and_option_families() -> None:
    """Reject incompatible residual or scalar problems and method options."""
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
    """Unsupported mixed-integer flows fail clearly while supported ones run."""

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
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="workflow"):
        solve(problem, lambda current: solve(current), log_evaluations=True)
    residual = LeastSquaresProblem(residual=lambda x: x - 1.0, initial_design=[0.0])
    with pytest.raises(ValueError, match="workflow"):
        solve(residual, "gauss-newton", log_evaluations=True)


def test_solver_spec_loads_a_small_existing_adapter_with_capability_validation() -> None:
    """A passed read-only spec selects a solver and enforces its option rules."""
    spec = SolverSpec("analytic-local", "designopt.point.adapters.scipy_minimize", None)
    problem = OptimizationProblem(lambda points: points[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    result = solve(problem, spec, options={"maxiter": 5})
    assert result.success
    np.testing.assert_allclose(result.point, [0.0], atol=1e-6)
    with pytest.raises(TypeError, match="options"):
        solve(problem, spec, options=LocalOptions())


def test_solver_descriptions_drive_a_bounded_solve() -> None:
    """Read-only discovery exposes usable option references without an attempted solve."""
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
    """Malformed solver requests fail before any solver execution."""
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
        (SlpOptions, {"max_feasibility_retries": 0}),
        (SqpOptions, {"tolerance": np.inf}),
        (MmaOptions, {"move_limit_fraction": 1.0}),
        (BayesianOptions, {"length_scale_bounds": (0.1, np.inf)}),
        (ParticleSwarmOptions, {"velocity_bounds": np.array([[1.0], [-1.0]])}),
    ],
)
def test_solver_options_reject_invalid_iteration_and_tolerance_controls(
    factory: Callable[..., object], keywords: dict[str, object]
) -> None:
    """Invalid types and domains fail before an algorithm starts."""
    with pytest.raises((TypeError, ValueError), match=next(iter(keywords))):
        factory(**keywords)


def test_custom_solver_supports_function_call_style_and_option_forwarding() -> None:
    """Dispatch converts problem records into the selected constrained solver parameter list."""

    observed: list[object] = []

    def custom_solver(
        objective: object,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        constraints: object,
        marker: str,
        *,
        options: object,
    ) -> object:
        observed.extend((marker, options))
        assert_allclose(initial, [[0.5]], atol=1e-12)
        assert_allclose(lower, [0.0], atol=1e-12)
        assert_allclose(upper, [1.0], atol=1e-12)
        assert_allclose(objective(np.array([[0.0], [1.0]])), [1.0, 0.0], atol=1e-12)
        assert_allclose(
            constraints.evaluate(np.array([[0.0], [1.0]])).inequality,
            [[-0.8], [0.2]],
            atol=1e-12,
        )
        forwarded = OptimizationProblem.from_bounds(
            objective, initial, lower, upper, constraints=constraints
        )
        return sampling_optimization(
            forwarded,
            options=SamplingOptions(points=np.array([[0.0], [1.0]])),
        )

    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 1.0) ** 2,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.8),
    )
    result = solve(
        problem,
        custom_solver,
        call_style="constrained",
        solver_arguments=("payload",),
        options={"limit": 3},
    )
    assert observed[-2:] == ["payload", {"limit": 3}]
    assert_allclose(result.point, np.array([0.0]))
    assert result.objective_value == pytest.approx(1.0, abs=5e-8)
    assert result.success
    assert_allclose(result.evaluated_constraints.inequality, [[-0.8], [0.2]], atol=1e-12)


def test_unconstrained_custom_solver_style_rejects_a_constrained_problem() -> None:
    """The unconstrained call style refuses to discard configured constraints."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 1.0) ** 2,
        [0.5],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.8),
    )

    def unconstrained_solver(*arguments: object) -> object:
        """Fail if dispatch calls the solver without the constraints."""
        raise AssertionError("dispatch must reject the call before the solver runs")

    with pytest.raises(ValueError, match="cannot discard"):
        solve(problem, unconstrained_solver, call_style="unconstrained")


def test_workflow_options_reach_each_named_solver() -> None:
    """Feasible-start and best-feasible options run the requested methods to the minimum."""

    scalar = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2,
        np.array([0.8]),
        np.array([0.0]),
        np.array([1.0]),
    )
    local = solve(
        scalar,
        "scipy-minimize",
        options={"maxiter": 50},
        feasible_start=FeasibleStartOptions(),
        return_best_feasible=True,
    )
    genetic = solve(
        replace(scalar, initial_design=np.array([[0.8], [0.2], [0.4], [0.6]])),
        "genetic-algorithm",
        options=GeneticAlgorithmOptions(
            max_iterations=0,
            population_size=4,
            generator=default_rng(70),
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
            generator=default_rng(71),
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
    """The minimum of (x - 1)**2 subject to x <= 0.8 is x = 0.8; the start 0.9 violates it."""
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


def test_seeded_integer_recovery_reuses_generator_and_retains_controls() -> None:
    """Equal fresh seeds reproduce the full recovery/main workflow's observable result."""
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
                generator=np.random.default_rng(12), population_size=8, max_iterations=2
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
    assert results[0].feasibility_options.generator is not None
    assert results[0].problem.constraints.evaluate(results[0].point).feasible()[0]


def test_recovery_has_an_independent_hard_callback_budget() -> None:
    """Preparation terminates within its own cap before the main solver begins."""
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2,
        [[0.0]],
        Bounds([-2.0], [2.0]),
        NonlinearConstraints(inequality=lambda points: 1.0 - points[:, 0]),
    )
    with pytest.raises(EvaluationBudgetExceededError) as caught:
        solve(
            problem,
            "scipy-minimize",
            feasible_start=FeasibleStartOptions(evaluation_budget=EvaluationBudget(objective=1)),
        )
    assert caught.value.rows["objective"] == 1


def test_best_feasible_selection_replaces_an_infeasible_final_design() -> None:
    """The start x = 0 is the only feasible candidate after one step to x = 1.

    The default penalty constant is zero, so the steepest-descent merit is -x and ignores
    x**2 <= 0.25. On the interval [0, 1] of step lengths, a decreasing linear merit has its
    minimum at the upper end. Thus the one step reaches the bound x = 1, which violates the
    constraint.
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
    """The merit -x drives steepest descent to the bound x = 1, which violates x**2 <= 0.25.

    One step stops at the iteration budget. With the default budget the projected gradient is
    zero at the bound, so the solver converges to an infeasible design. Only the start x = 0
    is feasible, and the solver did not stop there.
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


def test_best_feasible_selection_keeps_a_feasible_converged_result() -> None:
    """The minimum of (x - 0.2)**2 on [0, 1] is x = 0.2; no earlier design is better."""
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 0.2) ** 2, [0.8], [0.0], [1.0]
    )
    result = solve(problem, "quasi-newton", return_best_feasible=True)
    assert isinstance(result, OptimizationResult)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.solver_status is OptimizationStatus.CONVERGED
    assert result.success
    np.testing.assert_allclose(result.point, [0.2], atol=1e-6)


def test_pattern_search_workflow_stops_at_the_linear_constraint() -> None:
    """The minimum of (x - 0.9)**2 subject to x <= 0.5 is x = 0.5 with objective 0.16."""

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
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="refinement"):
        solve(problem, "pattern-search", refinement="pareto-search")
    with pytest.raises(TypeError, match="refinement"):
        solve(problem, "pattern-search", refinement=solve)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="refinement_options"):
        solve(problem, "pattern-search", refinement_options={"maxiter": 5})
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
    """The public initial pair describes the recovered search start."""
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
        options={"maxiter": 50},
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
        refinement_options={"maxiter": 50},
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


def test_sequential_history_uses_completed_search_work_after_retention_cap() -> None:
    """A capped search history cannot restart or shorten the refinement time coordinate."""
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
    """A final call-record cap includes both phases while work counts remain complete."""
    objective_rows = 0
    constraint_rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count real model rows and return an analytic bounded quadratic."""
        nonlocal objective_rows
        objective_rows += len(points)
        return (points[:, 0] - 0.4) ** 2

    def constraint(points: FloatArray) -> FloatArray:
        """Count independently called nonlinear rows on a harmless inequality."""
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
    """The logged copy keeps x <= 1.5 once, so the bounded minimum of (x - 2)**2 is x = 1.5."""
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
    """A logged run repeats the unlogged arithmetic, so 1e-15 relative covers its results."""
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


@pytest.mark.parametrize("multiobjective", [False, True])
def test_generated_population_skips_absent_start_and_checks_restrictions(
    multiobjective: bool,
) -> None:
    """Generated designs satisfy bounds, integer coordinates, and both constraint sources."""

    def objective(points: np.ndarray) -> np.ndarray:
        """Return a finite scalar or two finite opposing objectives for every requested row."""
        assert len(points) > 0, "an absent initial design must not reach the objective"
        if multiobjective:
            return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))
        return np.sum(points**2, axis=1)

    def inequality(points: np.ndarray) -> np.ndarray:
        """Accept bounded first coordinates and reject an unexpected empty preparation batch."""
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
            options=ParetoSearchOptions(population_size=4, max_iterations=0, generator=generator),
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
            options=GeneticAlgorithmOptions(
                population_size=4, max_iterations=0, generator=generator
            ),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, OptimizationResult)
        selected = result.point.reshape(1, -1)
        assert np.isfinite(result.objective_value)
    assert result.feasibility_result is None
    assert result.feasible
    assert np.all(problem.domain_contains(selected))
    assert np.all(result.problem.constraints.evaluate(selected).feasible())


@pytest.mark.parametrize("multiobjective", [False, True])
def test_generated_population_does_not_invent_feasibility(multiobjective: bool) -> None:
    """An always-violated requirement remains infeasible after generating a population."""

    def objective(points: np.ndarray) -> np.ndarray:
        """Return finite objectives so the constraint determines the acceptance outcome."""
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
            options=ParetoSearchOptions(population_size=4, max_iterations=0, generator=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, MultiobjectiveOptimizationResult)
        assert result.pareto_designs.shape == (0, 1)
    else:
        result = solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(
                population_size=4, max_iterations=0, generator=generator
            ),
            feasible_start=FeasibleStartOptions(),
        )
    assert not result.feasible
    assert not result.success
    assert result.feasibility_result is None


def test_final_check_rejects_a_fractional_returned_integer_design() -> None:
    """Final qualification overrides claimed convergence for a fractional integer proposal."""

    def fractional_solver(problem: OptimizationProblem) -> OptimizationResult:
        """Represent a backend that claims convergence without enforcing integer restrictions."""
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
