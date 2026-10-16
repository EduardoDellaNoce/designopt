"""Check mapped responses, retention limits, and actual evaluation counts.

Controlled solvers use literal candidate sequences with known best designs.
Objective and constraint consumers can share the latest response without retaining response history.
Record limits reduce stored evidence while counters still describe every evaluated row.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.core import CallableMapping, DesignEvaluation
from designopt.point import (
    ConstraintLogger,
    ObjectiveLogger,
    SamplingOptions,
    optimize_quantities_of_interest,
)
from designopt.point.problem import NonlinearConstraints, OptimizationProblem
from designopt.point.results import EvaluationCounts, OptimizationResult, OptimizationStatus
from designopt.point.workflow_logging import _merge_constraint_logs, _merge_objective_logs


def _sequence_solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
    """Evaluate four analytic candidates and return their known best design."""
    del options
    for value in (0.8, 0.6, 0.4, 0.2):
        problem.objective(np.array([[value]]))
    return OptimizationResult(
        problem=problem,
        point=np.array([0.2]),
        objective_value=0.04,
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled candidates",
        n_iterations=0,
        counts=EvaluationCounts(objective=4),
        initial_point=np.array([0.8]),
        initial_objective_value=0.64,
    )


def test_performance_only_core_mapping_optimizes_through_point_public_api() -> None:
    """A mapping with no physical-feasibility outputs supports a performance-only objective."""
    mapping = CallableMapping(lambda samples: (samples[:, [0]] - 0.25) ** 2)
    result = optimize_quantities_of_interest(
        mapping,
        [0.5],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0], [0.25], [1]])),
    )
    np.testing.assert_allclose(result.design, [0.25], atol=1e-12)
    assert result.objective == pytest.approx(0, abs=1e-12)
    assert all(record.physical_feasibility.shape[1] == 0 for record in result.evaluations)
    assert result.number_of_evaluations == 3


@pytest.mark.parametrize("policy", ["none", "metrics", "all"])
def test_mapped_response_retention_preserves_result_and_full_work_count(policy: str) -> None:
    """Limiting stored responses preserves mapped outputs and actual evaluation counts."""
    observed: list[np.ndarray] = []

    def model(samples: np.ndarray) -> tuple[np.ndarray, None, np.ndarray]:
        """Return expensive auxiliary evidence for controlled response rows."""
        observed.extend(samples.copy())
        return samples**2, None, np.ones((len(samples), 1000))

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.8],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver=_sequence_solver,
        response_retention=policy,
        maximum_response_records=2,
    )
    np.testing.assert_allclose(result.design, [0.2], atol=1e-12)
    assert result.objective == pytest.approx(0.04, abs=1e-12)
    assert result.number_of_evaluations == len(observed)
    assert result.number_of_evaluations == 4
    assert result.response_retention == policy
    assert len(result.evaluations) <= 2
    if policy == "none":
        assert result.evaluations == ()
    else:
        np.testing.assert_allclose(result.evaluations[-1].designs, [[0.2]], atol=1e-12)
    assert result.responses_truncated == (policy == "all")


def test_scalar_response_and_shaped_empty_batch_are_normalized_at_consumer() -> None:
    """Single-row scalars remain usable response forms."""

    class ScalarMapping:
        """Return a scalar response for controlled one-row objective requests."""

        def response(self, samples: np.ndarray) -> tuple[float, None]:
            """Provide the square of the sole supplied candidate."""
            return float(samples[0, 0] ** 2), None

    result = optimize_quantities_of_interest(
        ScalarMapping(),
        [0.8],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver=_sequence_solver,
    )
    assert result.objective == pytest.approx(0.04, abs=1e-12)
    assert result.evaluations[-1].performance.shape == (1, 1)


def test_response_method_may_return_a_bare_performance_array() -> None:
    class ArrayMapping:
        def response(self, samples: np.ndarray) -> np.ndarray:
            return (samples[:, [0]] - 0.25) ** 2

    result = optimize_quantities_of_interest(
        ArrayMapping(),
        [0.5],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0], [0.25], [1]])),
    )
    np.testing.assert_allclose(result.design, [0.25], atol=1e-12)
    assert all(record.physical_feasibility.shape[1] == 0 for record in result.evaluations)


def test_quantity_workflow_rejects_a_deficit_response() -> None:
    class DeficitMapping:
        def response(self, samples: np.ndarray) -> DesignEvaluation:
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    with pytest.raises(TypeError, match="MappingResult"):
        optimize_quantities_of_interest(
            DeficitMapping(),
            [0.5],
            [0],
            [1],
            lambda performance, physical: performance[:, 0],
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.25]])),
        )


def test_mapped_empty_batch_preserves_known_response_width_without_counting_work() -> None:
    """A processed empty model batch preserves its two-output layout."""
    observed: list[int] = []

    def model(samples: np.ndarray) -> tuple[np.ndarray, None]:
        """Return two declared quantities even when no rows were requested."""
        observed.append(len(samples))
        return np.column_stack((samples[:, 0] ** 2, samples[:, 0])), None

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Exercise the empty callback rules before controlled candidate work."""
        del options
        output = problem.objective(np.empty((0, 1)))
        assert np.asarray(output).shape == (0,)
        return _sequence_solver(problem)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.8],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver=solver,
        response_retention="all",
    )
    assert result.evaluations[0].performance.shape == (0, 2)
    assert result.evaluations[0].physical_feasibility.shape == (0, 0)
    assert result.number_of_evaluations == sum(observed)
    assert result.number_of_evaluations == 4


def test_exact_last_response_cache_remains_independent_of_no_retention() -> None:
    """Objective and constraint consumers reuse a response even with snapshots off."""
    observed: list[np.ndarray] = []

    def model(samples: np.ndarray) -> np.ndarray:
        """Count all model rows actually received."""
        observed.extend(samples.copy())
        return samples**2

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Consume both mapped channels for the same candidate."""
        del options
        point = np.array([[0.2]])
        problem.objective(point)
        problem.constraints.evaluate(point)
        return _sequence_solver(problem)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.8],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        inequality=lambda performance, physical: performance - 1,
        solver=solver,
        response_retention="none",
    )
    assert result.number_of_evaluations == len(observed)
    assert result.number_of_evaluations == 5
    assert result.evaluations == ()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_mapped_retention_limit_rejects_invalid_options_before_model_work(limit: object) -> None:
    """A malformed retention cap is diagnosed before invoking a model."""

    def unexpected(samples: np.ndarray) -> np.ndarray:
        """Reject unintended model invocation."""
        raise AssertionError(f"unexpected rows {len(samples)}")

    with pytest.raises(ValueError, match="maximum_response_records"):
        optimize_quantities_of_interest(
            CallableMapping(unexpected),
            [0.8],
            [0],
            [1],
            lambda p, f: p[:, 0],
            maximum_response_records=limit,
        )


@pytest.mark.parametrize("history_limit", [None, 1])
def test_objective_logger_retains_actual_rows_and_resets_for_reuse(
    history_limit: int | None,
) -> None:
    """Preserve retained values and total evaluated rows through reset and reuse.

    A retention limit discards earlier calls without reducing the evaluation count.
    Reset clears evidence and counters while retaining the objective and limit.

    Parameters
    ----------
    history_limit : int or None
        Retain one call, or retain every call when None.
    """
    logger = ObjectiveLogger(lambda points: np.sum(points**2, axis=1), history_limit=history_limit)
    logger(np.array([[1.0], [2.0]]))
    logger(np.array([[3.0]]))
    expected_samples = [[1], [2], [3]] if history_limit is None else [[3]]
    expected_objectives = [[1], [4], [9]] if history_limit is None else [[9]]
    np.testing.assert_allclose(logger.history.samples, expected_samples, atol=1e-12)
    np.testing.assert_allclose(logger.history.objectives, expected_objectives, atol=1e-12)
    assert logger.history.number_of_evaluations == 3
    assert logger.history.truncated is (history_limit is not None)
    logger.reset()
    assert logger.history.number_of_evaluations == 0
    assert not logger.history.truncated
    assert logger.history.inputs == ()
    assert logger.history.objectives.size == 0
    logger(np.array([[4.0]]))
    np.testing.assert_allclose(logger.history.samples, [[4]], atol=1e-12)
    np.testing.assert_allclose(logger.history.objectives, [[16]], atol=1e-12)
    assert logger.history.number_of_evaluations == 1
    assert not logger.history.truncated


def test_constraint_logger_bounds_calls_preserves_actual_rows_and_reset() -> None:
    """Constraint logging bounds its snapshots without changing residual values."""
    logger = ConstraintLogger(
        NonlinearConstraints(inequality=lambda points: points - 2), history_limit=1
    )
    logger(np.array([[1.0], [2.0]]))
    inequality, equality = logger(np.array([[3.0]]))
    np.testing.assert_allclose(inequality, [[1]], atol=1e-12)
    assert equality.shape == (1, 0)
    np.testing.assert_allclose(logger.history.inequality, [[1]], atol=1e-12)
    assert logger.history.number_of_evaluations == 3
    assert logger.history.truncated
    logger.reset()
    assert logger.history.number_of_evaluations == 0
    assert not logger.history.truncated


@pytest.mark.parametrize("constraint", [False, True])
def test_merged_stage_logs_obey_final_retention_limit_with_full_row_count(constraint: bool) -> None:
    """Two bounded stage logs remain bounded after sequential result assembly."""
    if constraint:
        first = ConstraintLogger(NonlinearConstraints(inequality=lambda points: points - 2))
        second = ConstraintLogger(NonlinearConstraints(inequality=lambda points: points - 2))
        merge = _merge_constraint_logs
    else:
        first = ObjectiveLogger(lambda points: np.sum(points**2, axis=1))
        second = ObjectiveLogger(lambda points: np.sum(points**2, axis=1))
        merge = _merge_objective_logs
    first(np.array([[1.0], [2.0]]))
    second(np.array([[3.0]]))
    second(np.array([[4.0], [5.0]]))
    merged = merge(first.history, second.history, history_limit=1)
    np.testing.assert_allclose(merged.samples, [[4], [5]], atol=1e-12)
    assert merged.number_of_evaluations == 5
    assert merged.truncated


def test_nested_objective_loggers_keep_separate_histories_and_retention() -> None:
    """Nested evaluations retain their own samples, values, and row counts.

    The outer objective adds a sample sum to a shifted inner quadratic.
    Each logger owns its records, so outer retention and reset cannot change inner evidence.
    """
    inner = ObjectiveLogger(lambda points: np.sum(points**2, axis=1))
    outer = ObjectiveLogger(
        lambda points: np.sum(points, axis=1) + inner(points + 1), history_limit=1
    )
    separate = ObjectiveLogger(lambda points: np.prod(points, axis=1))

    np.testing.assert_allclose(outer(np.array([[1.0, 2.0]])), [16], atol=1e-12)
    np.testing.assert_allclose(separate(np.array([[3.0, 4.0]])), [12], atol=1e-12)
    np.testing.assert_allclose(outer(np.array([[5.0, 6.0]])), [96], atol=1e-12)
    np.testing.assert_allclose(outer.history.samples, [[5, 6]], atol=1e-12)
    np.testing.assert_allclose(outer.history.objectives, [[96]], atol=1e-12)
    np.testing.assert_allclose(inner.history.samples, [[2, 3], [6, 7]], atol=1e-12)
    np.testing.assert_allclose(inner.history.objectives, [[13], [85]], atol=1e-12)
    np.testing.assert_allclose(separate.history.objectives, [[12]], atol=1e-12)
    assert outer.history.number_of_evaluations == 2
    assert inner.history.number_of_evaluations == 2
    assert separate.history.number_of_evaluations == 1

    outer.reset()
    np.testing.assert_allclose(inner.history.objectives, [[13], [85]], atol=1e-12)
    np.testing.assert_allclose(separate.history.objectives, [[12]], atol=1e-12)


def test_interleaved_constraint_loggers_keep_independent_residual_histories() -> None:
    """Alternating constraint loggers preserve independent residual rows and counts.

    Separate nonlinear constraint providers calculate inequalities and equalities.
    Reset clears only its owning logger because each instance stores its own call records.
    """
    inequality_logger = ConstraintLogger(NonlinearConstraints(inequality=lambda points: points - 1))
    equality_logger = ConstraintLogger(
        NonlinearConstraints(equality=lambda points: points[:, [0]] - points[:, [1]])
    )
    inequality_logger(np.array([[1.0, 2.0], [3.0, 4.0]]))
    equality_logger(np.array([[2.0, 5.0]]))
    inequality_logger(np.array([[5.0, 6.0]]))

    np.testing.assert_allclose(
        inequality_logger.history.inequality, [[0, 1], [2, 3], [4, 5]], atol=1e-12
    )
    np.testing.assert_allclose(equality_logger.history.equality, [[-3]], atol=1e-12)
    assert inequality_logger.history.number_of_evaluations == 3
    assert equality_logger.history.number_of_evaluations == 1

    inequality_logger.reset()
    np.testing.assert_allclose(equality_logger.history.equality, [[-3]], atol=1e-12)
