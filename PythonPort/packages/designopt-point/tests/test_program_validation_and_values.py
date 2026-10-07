"""Check bounded coefficient validation, scaled line search, and values-only merits.

Analytic polynomials distinguish objective variation from a large constant offset.
Restricted callbacks enforce a submitted row cap during recovery and validation.
Independent callback counters compare complete work with the public resource policy.
Literal merit values check scalarization, constraints, and barrier rejection without timing gates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.core.resources import ResourceBudgetPolicy
from designopt.point.coefficients import (
    CoefficientProbeOptions,
    FunctionEvaluation,
    _evaluate_outputs,
    _objective_model_matches,
    _program_probe_preflight,
    extract_program_coefficients,
)
from designopt.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designopt.point.line_search import backtracking_search, golden_section_search
from designopt.point.methods.active_set import QuadraticProgrammingResult
from designopt.point.problem import (
    Bounds,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designopt.point.programming import (
    optimization_linear_programming,
    optimization_quadratic_programming,
)
from designopt.point.results import LinearProgrammingResult


@pytest.mark.parametrize("quadratic", [False, True])
def test_wrappers_reject_nonlinear_variation_hidden_by_large_constant(quadratic: bool) -> None:
    """Independent samples reject the wrong degree even when complete values look close."""
    if quadratic:
        with pytest.raises(ValueError, match="polynomial degree"):
            optimization_quadratic_programming(
                lambda points: 1e10 + (points[:, 0] - 0.25) ** 4, [0.0], [-1.0], [1.0]
            )
    else:
        with pytest.raises(ValueError, match="polynomial degree"):
            optimization_linear_programming(
                lambda points: 1e10 + points[:, 0] ** 2, [0.0], [-1.0], [1.0]
            )


def test_large_constant_affine_model_keeps_analytic_endpoint() -> None:
    """Callback rounding at a large constant does not reject a valid wide-domain slope."""
    result = optimization_linear_programming(
        lambda points: 1e16 - points[:, 0], [0.0], [0.0], [1000.0]
    )
    assert result.success
    assert_allclose(result.point, [1000.0], atol=1e-7, rtol=0.0)
    assert_allclose(result.objective_value - 1e16, -1000.0, atol=2.0, rtol=0.0)


def test_shared_objective_check_distinguishes_changes_from_offset() -> None:
    """A constant model cannot explain the literal one-unit endpoint changes."""
    points = np.array([[-1.0], [0.0], [1.0]])
    actual = np.array([1e10 + 1.0, 1e10, 1e10 + 1.0])
    assert not _objective_model_matches(points, actual, np.array([0.0]), 1e10, None, 1e-8)
    assert _objective_model_matches(points, actual, np.array([0.0]), 1e10, np.array([[2.0]]), 1e-8)


def test_validation_batches_preserve_adapter_groups_and_row_order() -> None:
    """Bounded validation preserves two numerical groups and an empty output group."""
    points = np.array([[-1.0], [0.0], [2.0]])

    def callback(batch: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return literal polynomial groups while enforcing one submitted row."""
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return (
            batch[:, 0] + 2,
            np.column_stack((batch[:, 0] ** 2, batch[:, 0] ** 3)),
            np.empty((len(batch), 0)),
        )

    def adapter(function: Callable[[FloatArray], object], batch: FloatArray) -> FunctionEvaluation:
        """Retain opaque adapter data without changing numerical output groups."""
        return FunctionEvaluation(function(batch), {"model": "analytic"})

    groups = _evaluate_outputs(callback, points, adapter, CoefficientProbeOptions(batch_size=1))
    assert_allclose(groups[0], [[1], [2], [4]], atol=1e-12)
    assert_allclose(groups[1], [[1, -1], [0, 0], [4, 8]], atol=1e-12)
    assert groups[2].shape == (3, 0)


def test_validation_rejects_width_changes_across_batches() -> None:
    """Changed model width cannot be silently combined into one validation matrix."""
    with pytest.raises(ValueError, match="width"):
        _evaluate_outputs(
            lambda batch: np.ones((len(batch), 1 if batch[0, 0] < 0 else 2)),
            np.array([[-1.0], [1.0]]),
            None,
            CoefficientProbeOptions(batch_size=1),
        )


def test_validation_rejects_changed_output_groups_across_batches() -> None:
    """An extra callback output group cannot change the established schema mid-validation."""
    with pytest.raises(ValueError, match="groups"):
        _evaluate_outputs(
            lambda batch: (batch[:, 0],) if batch[0, 0] < 0 else (batch[:, 0], batch[:, 0] ** 2),
            np.array([[-1.0], [1.0]]),
            None,
            CoefficientProbeOptions(batch_size=1),
        )


@pytest.mark.parametrize("quadratic,limit", [(False, 10), (True, 11)])
def test_program_preflight_counts_only_free_coordinates(quadratic: bool, limit: int) -> None:
    """One movable coordinate needs two affine or three quadratic recovery rows."""
    bounds = Bounds([0.0, 2.0], [1.0, 2.0])
    controls = CoefficientProbeOptions(
        bounds=bounds, resource_policy=ResourceBudgetPolicy(maximum_evaluations=limit)
    )
    _program_probe_preflight(2, quadratic, 1, 3, controls)
    smaller = CoefficientProbeOptions(
        bounds=bounds, resource_policy=ResourceBudgetPolicy(maximum_evaluations=limit - 1)
    )
    with pytest.raises(OverflowError, match="maximum_evaluations"):
        _program_probe_preflight(2, quadratic, 1, 3, smaller)


@pytest.mark.parametrize("quadratic", [False, True])
def test_low_level_validation_honors_objective_constraint_and_adapter_row_caps(
    quadratic: bool,
) -> None:
    """Every callback receives a bounded matrix while the analytic model remains correct."""
    bounds = Bounds([0.0], [1.0])

    def objective(batch: FloatArray) -> FloatArray:
        """Evaluate a valid model only inside its domain and one-row interface."""
        if len(batch) > 1 or not np.all(bounds.contains(batch)):
            raise ValueError("callback row cap or domain")
        return (batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0

    def inequality(batch: FloatArray) -> FloatArray:
        """Keep both inequality outputs in the declared one-row interface."""
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return np.column_stack((batch[:, 0] - 0.8, -batch[:, 0]))

    def equality(batch: FloatArray) -> FloatArray:
        """Retain an independent equality callback and its one-row cap."""
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return batch[:, 0] - 0.5

    def adapter(function: Callable[[FloatArray], object], batch: FloatArray) -> FunctionEvaluation:
        """Apply the same row cap when callers supply an evaluation adapter."""
        if len(batch) > 1:
            raise ValueError("adapter row cap")
        return FunctionEvaluation(function(batch))

    model = extract_program_coefficients(
        objective,
        [inequality],
        equality,
        1,
        programming="quadratic" if quadratic else "linear",
        evaluation_adapter=adapter,
        probe_options=CoefficientProbeOptions(bounds=bounds, batch_size=1),
    )
    assert_allclose(model.linear, [-0.5] if quadratic else [1.0], atol=1e-12)
    assert_allclose(model.inequality, [[1], [-1]], atol=1e-12)
    assert_allclose(model.inequality_bound, [0.8, 0.0], atol=1e-12)
    assert_allclose(model.equality, [[1]], atol=1e-12)
    assert_allclose(model.equality_bound, [0.5], atol=1e-12)
    if quadratic:
        assert_allclose(model.quadratic, [[2.0]], atol=1e-12)


def _counted_wrapper(
    quadratic: bool,
    constrained: bool,
    validate: bool,
    observed: dict[str, int],
    probes: CoefficientProbeOptions,
) -> LinearProgrammingResult | QuadraticProgrammingResult:
    """Solve an analytic scalar problem with independently counted bounded callbacks."""

    def objective(batch: FloatArray) -> FloatArray:
        """Count submitted model rows and reject a batch above the caller's cap."""
        if len(batch) > probes.batch_size:
            raise ValueError("callback row cap")
        observed["objective"] += len(batch)
        return (batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0

    def constraints(batch: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count one combined callback for inequality and equality residuals."""
        if len(batch) > probes.batch_size:
            raise ValueError("callback row cap")
        observed["constraints"] += len(batch)
        return batch[:, 0] - 0.8, batch[:, 0] - 0.5

    solve = optimization_quadratic_programming if quadratic else optimization_linear_programming
    return solve(
        objective,
        [0.5],
        [0.0],
        [1.0],
        constraints if constrained else None,
        validate_model=validate,
        probe_options=probes,
    )


@pytest.mark.parametrize("quadratic", [False, True])
@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("validate", [False, True])
def test_wrapper_total_limit_and_reported_work_cover_complete_operation(
    quadratic: bool, constrained: bool, validate: bool
) -> None:
    """A smaller total cap fails before callbacks; a sufficient cap solves the same problem."""
    observed = {"objective": 0, "constraints": 0}
    baseline = _counted_wrapper(
        quadratic, constrained, validate, observed, CoefficientProbeOptions(batch_size=1)
    )
    expected_point = 0.5 if constrained else 0.25 if quadratic else 0.0
    assert baseline.success
    assert_allclose(baseline.point, [expected_point], atol=1e-7, rtol=0.0)
    assert baseline.counts.objective == observed["objective"]
    assert baseline.counts.constraints == observed["constraints"]
    complete_work = sum(observed.values())
    rejected = {"objective": 0, "constraints": 0}
    with pytest.raises(OverflowError, match="maximum_evaluations"):
        _counted_wrapper(
            quadratic,
            constrained,
            validate,
            rejected,
            CoefficientProbeOptions(
                batch_size=1,
                resource_policy=ResourceBudgetPolicy(maximum_evaluations=complete_work - 1),
            ),
        )
    assert sum(rejected.values()) == 0
    accepted = {"objective": 0, "constraints": 0}
    result = _counted_wrapper(
        quadratic,
        constrained,
        validate,
        accepted,
        CoefficientProbeOptions(
            batch_size=1,
            resource_policy=ResourceBudgetPolicy(maximum_evaluations=complete_work),
        ),
    )
    assert result.success
    assert_allclose(result.point, [expected_point], atol=1e-7, rtol=0.0)
    assert sum(accepted.values()) <= complete_work
    assert result.counts.objective == accepted["objective"]
    assert result.counts.constraints == accepted["constraints"]


@pytest.mark.parametrize("direction,maximum", [(1.0, 1.0), (1e-200, 1e200), (1e200, 1e-200)])
@pytest.mark.parametrize("target", [0.25, 1.0])
def test_golden_search_preserves_equivalent_finite_lines(
    direction: float, maximum: float, target: float
) -> None:
    """Reciprocal scales reach the same analytic interior minimum or boundary endpoint."""
    result = golden_section_search(
        lambda point: float((point[0] - target) ** 2), [0.0], [direction], maximum
    )
    point = result.step_size * direction
    assert result.converged
    assert np.isfinite(point)
    assert_allclose(point, target, atol=1e-6, rtol=0.0)


def test_golden_search_keeps_actual_zero_direction_stationary() -> None:
    """An actual zero direction leaves the initial design and its recorded objective intact."""
    result = golden_section_search(lambda point: float((point[0] - 1) ** 2), [0.0], [0.0], 1.0)
    assert result.converged
    assert_allclose(result.step_size, 0.0, atol=1e-12)
    assert_allclose(result.iterations[-1].point, [0.0], atol=1e-12)
    assert_allclose(result.iterations[-1].objective, 1.0, atol=1e-12)


@pytest.mark.parametrize("backtracking", [False, True])
def test_line_search_objective_receives_one_design_vector(backtracking: bool) -> None:
    """The scalar interface supplies one vector at every evaluated trial design."""

    def objective(point: FloatArray) -> float:
        """Reject a matrix interface and evaluate a known two-dimensional quadratic."""
        if point.shape != (2,):
            raise ValueError("design vector")
        return float(np.sum((point - 1.0) ** 2))

    if backtracking:
        result = backtracking_search(
            objective, [0.0, 0.0], [1.0, 1.0], 1.0, gradient=np.array([-2.0, -2.0])
        )
    else:
        result = golden_section_search(objective, [0.0, 0.0], [1.0, 1.0], 1.0)
    assert result.converged
    assert_allclose(result.step_size, 1.0, atol=1e-6, rtol=0.0)


def test_values_only_merits_keep_scalarization_constraint_terms_and_counts() -> None:
    """Two analytic rows retain the configured merit and all observed callback work."""
    observed = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        observed["objective"] += len(points)
        return np.column_stack((points[:, 0], 2 * points[:, 0]))

    def inequality(points: FloatArray) -> FloatArray:
        observed["constraints"] += len(points)
        return points[:, 0] - 1.0

    def equality(points: FloatArray) -> FloatArray:
        observed["constraints"] += len(points)
        return points[:, 0] - 0.5

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.0],
        [-3.0],
        [3.0],
        constraints=NonlinearConstraints(inequality=inequality, equality=equality),
    )
    evaluator = ObjectiveEvaluator(
        problem,
        EvaluationOptions(penalty_constant=2.0, inequality_lagrange=0.5, equality_lagrange=-1.0),
    )
    values = evaluator.values([[0.0], [2.0]])
    assert_allclose(values, [0.125, 6.625], atol=1e-12)
    retained, records = evaluator.evaluate([[0.0], [2.0]])
    assert_allclose(retained, [0.125, 6.625], atol=1e-12)
    assert_allclose([record.objective for record in records], [0.125, 6.625], atol=1e-12)
    assert evaluator.objective_evaluations == observed["objective"]
    assert evaluator.constraint_evaluations == observed["constraints"]


def test_values_only_merits_preserve_explicit_barrier_rejection() -> None:
    """Marked positive infinity remains rejection; unmarked nonfinite raw output still fails."""
    problem = OptimizationProblem.from_bounds(
        lambda points: PenalizedObjectiveValues(np.where(points[:, 0] < 0, np.inf, 2.0)),
        [0.0],
        [-1.0],
        [1.0],
    )
    values = ObjectiveEvaluator(problem).values([[-0.5], [0.5]])
    assert np.isposinf(values[0])
    assert_allclose(values[1], 2.0, atol=1e-12)
    raw = OptimizationProblem.from_bounds(
        lambda points: np.full(len(points), np.inf), [0.0], [-1.0], [1.0]
    )
    with pytest.raises(ValueError, match="objective"):
        ObjectiveEvaluator(raw).values([[0.5]])
