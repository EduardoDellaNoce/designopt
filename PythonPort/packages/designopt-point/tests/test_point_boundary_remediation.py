"""Check constraint output groups, scalar merits, adapters, and evaluation budgets.

Controlled callbacks provide known residual shapes, tolerances, and row counts.
Positive violation weights must preserve worsening order.
Hard budgets include derivative and line-search work and can reuse retained feasibility evidence.
Complex inputs must fail before conversion to real storage.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from typing import Any

import numpy as np
import pytest

from designopt.point._accounting import EvaluationBudgetExceededError
from designopt.point.adapters import scipy_differential_evolution, scipy_minimize
from designopt.point.evaluation import (
    EvaluationOptions,
    ObjectiveEvaluator,
    ScalarizationOptions,
    scalarize_linear,
)
from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.options import FeasibleStartOptions, LocalOptions
from designopt.point.problem import (
    Bounds,
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    normalize_constraint_matrix,
)
from designopt.point.program_models import (
    LinearProgram,
    QuadraticProgram,
    typed_program_to_problem,
)
from designopt.point.programming import (
    optimization_linear_programming,
    optimization_quadratic_programming,
)
from designopt.point.results import EvaluationCounts, OptimizationResult, OptimizationStatus
from designopt.point.workflow_dispatch import SolverSpec, solve
from designopt.point.workflow_logging import ObjectiveLogger
from designopt.point.workflow_mapping import optimize_performance_score


@pytest.mark.parametrize("channel", ["inequality", "equality", "combined"])
@pytest.mark.parametrize("shape", [(0, 2), (3, 0), (1, 0, 2)])
def test_empty_constraint_shapes_cannot_remove_requested_rows(
    channel: str, shape: tuple[int, ...]
) -> None:
    """Malformed empty matrices returned by the supplied function reject on either residual output
    group.
    """

    def callback(points: np.ndarray) -> np.ndarray:
        """Return the malformed controlled output-group shape."""
        return np.empty(shape)

    constraints = (
        NonlinearConstraints(combined=lambda points: (callback(points), []))
        if channel == "combined"
        else NonlinearConstraints(**{channel: callback})
    )
    with pytest.raises(ValueError, match=r"inequality|equality"):
        constraints.evaluate([[0.0], [1.0]])


def test_empty_constraint_batches_preserve_schema_and_absent_channels() -> None:
    """An explicit zero-row matrix keeps width; absent output groups remain aligned."""
    constraints = NonlinearConstraints(combined=lambda points: (np.empty((0, 2)), None))
    values = constraints.evaluate(np.empty((0, 1)))
    assert values.inequality.shape == (0, 2)
    assert values.equality.shape == (0, 0)
    assert normalize_constraint_matrix([], 2).shape == (2, 0)
    assert normalize_constraint_matrix(np.empty((2, 0)), 2).shape == (2, 0)


@pytest.mark.parametrize("linear_tolerance,nonlinear_tolerance", [(1e-8, 1.0), (1.0, 1e-8)])
@pytest.mark.parametrize("channel", ["inequality", "equality"])
def test_composed_sources_keep_their_feasibility_tolerance(
    linear_tolerance: float, nonlinear_tolerance: float, channel: str
) -> None:
    """Adding a satisfied loose source cannot relax a tighter residual source.

    Each source retains its own tolerance before combined feasibility is calculated.
    """
    tight_linear = linear_tolerance < nonlinear_tolerance
    linear_residual = 1e-4 if tight_linear else 0.0
    nonlinear_residual = 0.0 if tight_linear else 1e-4
    linear = LinearConstraints(
        1,
        **{f"{channel}_matrix": [[0.0]], f"{channel}_rhs": [-linear_residual]},
        tolerance=linear_tolerance,
    )
    nonlinear = NonlinearConstraints(
        **{channel: lambda points: np.full((len(points), 1), nonlinear_residual)},
        tolerance=nonlinear_tolerance,
    )
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2, [[0.0]], Bounds([-1.0], [1.0]), nonlinear, linear
    )
    assert not problem.constraints.evaluate([[0.0]]).feasible()[0]
    assert problem.constraints.evaluate([[0.0]]).violation(None)[0] == pytest.approx(9.999e-5)
    result = scipy_minimize(problem, options={"maxiter": 2})
    assert not result.success
    assert result.feasible is False


@pytest.mark.parametrize("logging", [False, True])
@pytest.mark.parametrize("raw", [np.array([1.0 + 0j]), np.array([1.0j], dtype=object)])
def test_logging_preserves_raw_real_objective_rejection(logging: bool, raw: np.ndarray) -> None:
    """Logged and unlogged workflow routes reject identical complex outputs."""
    problem = OptimizationProblem(lambda points: raw, [[0.0]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="objective"):
        solve(
            problem,
            "scipy-minimize",
            log_evaluations=logging,
            feasible_start=FeasibleStartOptions(),
            return_best_feasible=True,
        )


def test_standalone_logger_preserves_scalar_and_sample_major_values() -> None:
    """Real callback outputs retain their scalar or matrix return layout."""
    scalar = ObjectiveLogger(lambda points: 3.0)
    assert scalar(np.array([2.0])) == pytest.approx(3.0, abs=1e-12)
    vectorized = ObjectiveLogger(lambda points: points * 2.0)
    values = vectorized(np.array([[1.0], [2.0]]))
    np.testing.assert_allclose(values, [[2.0], [4.0]], atol=1e-12)
    np.testing.assert_allclose(vectorized.history.objectives, [[2.0], [4.0]], atol=1e-12)


@pytest.mark.parametrize("quadratic", [False, True])
def test_program_adapter_retains_objective_and_affine_feasibility(quadratic: bool) -> None:
    """Replay sees the same inequality/equality evidence as the coefficient model."""
    kwargs = dict(
        linear=np.array([-1.0, 0.0]),
        constant=2.0,
        bounds=Bounds([0.0, 0.0], [1.0, 1.0]),
        inequality_matrix=[[1.0, 0.0]],
        inequality_rhs=[0.5],
        equality_matrix=[[0.0, 1.0]],
        equality_rhs=[0.25],
    )
    program = (
        QuadraticProgram(quadratic=np.eye(2), **kwargs) if quadratic else LinearProgram(**kwargs)
    )
    problem = typed_program_to_problem(program)
    points = np.array([[0.5, 0.25], [0.75, 0.25], [0.5, 0.5]])
    np.testing.assert_array_equal(
        problem.constraints.evaluate(points).feasible(), [True, False, False]
    )
    expected = [1.8125, 1.875, 2.0] if quadratic else [1.5, 1.25, 1.5]
    np.testing.assert_allclose(problem.objective(points), expected, atol=1e-12)


@pytest.mark.parametrize("inactive_only", [False, True])
def test_performance_workflow_keeps_inactive_physical_evidence(inactive_only: bool) -> None:
    """Inactive deficits are neutral while an active physical limit remains effective."""

    class Evaluator:
        def evaluate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            physical = np.full((len(points), 1), -np.inf)
            if not inactive_only:
                physical = np.hstack((physical, points[:, :1] - 0.5))
            return (-points[:, :1], physical)

    result = optimize_performance_score(
        Evaluator(),
        [0.25],
        [0.0],
        [1.0],
        physical_feasibility_weight=2.0,
        response_retention="all",
        options={"maxiter": 50, "ftol": 1e-10},
    )
    assert result.optimization.success
    np.testing.assert_allclose(result.design, [1.0 if inactive_only else 0.5], atol=1e-6)
    assert all(
        np.all(np.isneginf(record.physical_feasibility[:, 0])) for record in result.evaluations
    )


def test_scipy_reports_actual_analytic_derivative_work() -> None:
    """Gradient/Hessian counts match independently observed calls to the supplied function."""
    calls = {"gradient": 0, "hessian": 0}

    def gradient(point: np.ndarray) -> np.ndarray:
        calls["gradient"] += 1
        return 2.0 * point

    def hessian(point: np.ndarray) -> np.ndarray:
        calls["hessian"] += 1
        return np.array([[2.0]])

    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2, [[0.8]], Bounds([-np.inf], [np.inf])
    )
    result = scipy_minimize(problem, method="trust-exact", gradient=gradient, hessian=hessian)
    assert result.success
    assert result.counts.gradient == calls["gradient"] > 0
    assert result.counts.hessian == calls["hessian"] > 0


@pytest.mark.parametrize("kwargs", [dict(normalization=[-1.0]), dict(lower=[2.0], upper=[1.0])])
def test_violation_scalarization_rejects_reversed_sign_policy(kwargs: dict[str, Any]) -> None:
    """Reject target or divisor settings that reward a larger positive violation."""
    with pytest.raises(ValueError, match=r"normalization|lower"):
        ScalarizationOptions(**kwargs)


def test_violation_merit_is_monotone_with_positive_weight_and_divisor() -> None:
    """A hand-calculated upper-target excess grows with the violating output."""
    options = ScalarizationOptions(weights=[2.0], upper=[1.0], normalization=[4.0])
    np.testing.assert_allclose(
        scalarize_linear(np.array([[2.0], [3.0]]), options), [0.5, 1.0], atol=1e-12
    )


def test_missing_objective_column_rejects_but_explicit_zero_is_valid() -> None:
    """A missing output differs from a caller's valid constant-zero objective.

    An empty output group means unavailable data. A numeric zero is a valid measured
    objective.
    """
    problem = OptimizationProblem(
        lambda points: np.empty((len(points), 0)), [[0.0]], Bounds([-1.0], [1.0])
    )
    with pytest.raises(ValueError, match="objective"):
        ObjectiveEvaluator(problem).evaluate([[0.0]])
    zero = OptimizationProblem(lambda points: np.zeros(len(points)), [[0.0]], problem.bounds)
    assert scipy_minimize(zero).success


@pytest.mark.parametrize("dimension", [1, 2])
def test_empty_objective_batch_returns_aligned_values_and_no_records(dimension: int) -> None:
    """Return aligned empty values and no records for either valid design width.

    A vectorized objective can receive an empty batch and return known output columns.
    With no design rows, those columns do not create values or retained records.

    Parameters
    ----------
    dimension : int
        Number of design variables in the controlled problem.
    """

    def empty_objective(points: np.ndarray) -> np.ndarray:
        """Accept only the zero-row batch and expose two known objective columns."""
        assert points.shape == (0, dimension)
        return np.empty((0, 2))

    problem = OptimizationProblem(
        empty_objective,
        np.zeros((1, dimension)),
        Bounds(-np.ones(dimension), np.ones(dimension)),
    )
    values, records = ObjectiveEvaluator(problem).evaluate(np.empty((0, dimension)))
    assert values.shape == (0,)
    assert records == ()


def test_penalty_factor_and_single_column_policy_match_literal_merit() -> None:
    """Penalty divisors and multiplier terms match the documented numeric formula."""

    def scalarizer(values: np.ndarray) -> np.ndarray:
        raise AssertionError("single-column scalarizer should not run")

    problem = OptimizationProblem(
        lambda points: np.full(len(points), 3.0),
        [[0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda points: np.full(len(points), 2.0)),
    )
    controls = EvaluationOptions(
        scalarizer=scalarizer,
        penalty_constant=4.0,
        inequality_lagrange=2.0,
        inequality_merit_weight=3.0,
    )
    values, _ = ObjectiveEvaluator(problem, controls).evaluate([[0.0]])
    np.testing.assert_allclose(values, [14.0], atol=1e-12)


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


@pytest.mark.parametrize("quadratic", [False, True])
@pytest.mark.parametrize("validate", [False, True])
def test_callback_programs_probe_within_domain_and_report_all_model_work(
    quadratic: bool, validate: bool
) -> None:
    """Recovery and independent validation stay bounded and count actual batches/rows."""
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}

    def objective(points: np.ndarray) -> np.ndarray:
        assert np.all((points >= 10.0) & (points <= 20.0))
        rows["objective"] += len(points)
        batches["objective"] += 1
        return (points[:, 0] - 20.0) ** 2 if quadratic else -points[:, 0]

    def constraint(points: np.ndarray) -> np.ndarray:
        assert np.all((points >= 10.0) & (points <= 20.0))
        rows["constraints"] += len(points)
        batches["constraints"] += 1
        return points[:, :1] - 18.0, np.empty((len(points), 0))

    function = optimization_quadratic_programming if quadratic else optimization_linear_programming
    result = function(objective, [15.0], [10.0], [20.0], constraint, validate_model=validate)
    assert result.success
    np.testing.assert_allclose(result.point, [18.0], atol=1e-6)
    assert result.counts.objective == rows["objective"]
    assert result.counts.constraints == rows["constraints"]
    assert result.counts.objective_batches == batches["objective"]
    assert result.counts.constraint_batches == batches["constraints"]
    np.testing.assert_array_equal(
        result.problem.constraints.evaluate([[18.0], [19.0]]).feasible(), [True, False]
    )


@pytest.mark.parametrize(
    "options,token", [({"vectorized": True}, "vectorized"), ({"workers": 2}, "workers")]
)
def test_unsupported_de_modes_reject_before_any_objective_work(
    options: dict[str, Any], token: str
) -> None:
    """Unsupported parallel or vectorized modes fail before model evaluation."""

    def objective(points: np.ndarray) -> np.ndarray:
        raise AssertionError("mode must reject before the model runs")

    problem = OptimizationProblem(objective, [[0.0]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match=token):
        scipy_differential_evolution(problem, options=options)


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


def test_solver_spec_loads_a_small_existing_adapter_with_capability_validation() -> None:
    """A passed read-only spec selects a solver and enforces its option rules."""
    spec = SolverSpec("analytic-local", "designopt.point.adapters.scipy_minimize", None)
    problem = OptimizationProblem(lambda points: points[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    result = solve(problem, spec, options={"maxiter": 5})
    assert result.success
    np.testing.assert_allclose(result.point, [0.0], atol=1e-6)
    with pytest.raises(TypeError, match="options"):
        solve(problem, spec, options=LocalOptions())


@pytest.mark.parametrize("raw", [np.array([0.0 + 0j]), np.array([0j], dtype=object)])
def test_mapped_bound_validation_rejects_complex_before_conversion(raw: np.ndarray) -> None:
    """Mapped bounds use the same raw real rules as ordinary point bounds."""

    class Evaluator:
        def evaluate(self, points: np.ndarray) -> np.ndarray:
            raise AssertionError("bound validation must run first")

    with pytest.raises(ValueError, match="lower"):
        optimize_performance_score(Evaluator(), [0.5], raw, [1.0])


def test_array_records_have_exact_value_equality() -> None:
    """Independent records compare array shape/content without ambiguous truth values."""
    assert Bounds([0.0, 1.0], [2.0, 3.0]) == Bounds(np.array([0.0, 1.0]), np.array([2.0, 3.0]))
    assert Bounds([0.0, 1.0], [2.0, 3.0]) != Bounds([0.0, 1.0], [2.0, 4.0])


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
