# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check objective and constraint loggers: call histories, retention limits, counts, and reset."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import ConstraintLogger, ObjectiveLogger
from designoptpy.point.problem import NonlinearConstraints
from designoptpy.point.results import EvaluationBudgetExceededError


def test_instance_loggers_preserve_exact_calls_and_flattened_history() -> None:
    """Separate logger instances keep their own calls and aligned flattened histories."""

    objective = ObjectiveLogger(lambda points: np.sum(points**2, axis=1))
    objective(np.array([[1.0, 2.0], [3.0, 4.0]]))
    objective(np.array([[5.0, 6.0]]))
    assert len(objective.history.inputs) == 2
    assert objective.history.samples.shape == (3, 2)
    assert_allclose(objective.history.objectives.reshape(-1), np.array([5.0, 25.0, 61.0]))

    constraints = ConstraintLogger(
        NonlinearConstraints(combined=lambda points: (points[:, [0]] - 1.0, points[:, [1]]))
    )
    constraints(np.array([[0.0, 0.5]]))
    assert_allclose(constraints.history.inequality, np.array([[-1.0]]))
    assert_allclose(constraints.history.equality, np.array([[0.5]]))


def test_standalone_logger_preserves_scalar_and_sample_major_values() -> None:
    """Logging keeps scalar and sample-major callback return layouts unchanged."""
    scalar = ObjectiveLogger(lambda points: 3.0)
    assert scalar(np.array([2.0])) == pytest.approx(3.0, abs=1e-12)
    vectorized = ObjectiveLogger(lambda points: points * 2.0)
    values = vectorized(np.array([[1.0], [2.0]]))
    np.testing.assert_allclose(values, [[2.0], [4.0]], atol=1e-12)
    np.testing.assert_allclose(vectorized.history.objectives, [[2.0], [4.0]], atol=1e-12)


@pytest.mark.parametrize("history_limit", [None, 1, 0])
def test_objective_logger_retains_actual_rows_and_resets_for_reuse(
    history_limit: int | None,
) -> None:
    """A retention limit drops old calls but keeps the full row count, and reset clears both."""
    logger = ObjectiveLogger(lambda points: np.sum(points**2, axis=1), history_limit=history_limit)
    logger(np.array([[1.0], [2.0]]))
    logger(np.array([[3.0]]))
    retained = {None: [1.0, 2.0, 3.0], 1: [3.0], 0: []}[history_limit]
    np.testing.assert_allclose(logger.history.samples.reshape(-1), retained, atol=1e-12)
    np.testing.assert_allclose(
        logger.history.objectives.reshape(-1), np.square(retained), atol=1e-12
    )
    # Retention limits count calls; the evaluation count includes the rows of discarded calls.
    assert logger.history.number_of_evaluations == 3
    assert logger.history.truncated is (history_limit is not None)
    logger.reset()
    assert logger.history.number_of_evaluations == 0
    assert not logger.history.truncated
    assert logger.history.inputs == ()
    assert logger.history.objectives.size == 0
    logger(np.array([[4.0]]))
    retained = [] if history_limit == 0 else [4.0]
    np.testing.assert_allclose(logger.history.samples.reshape(-1), retained, atol=1e-12)
    np.testing.assert_allclose(
        logger.history.objectives.reshape(-1), np.square(retained), atol=1e-12
    )
    assert logger.history.number_of_evaluations == 1
    assert logger.history.truncated is (history_limit == 0)


def test_constraint_logger_bounds_calls_preserves_actual_rows_and_reset() -> None:
    """Constraint logging bounds its snapshots, keeps residuals and row counts, and resets."""
    logger = ConstraintLogger(
        NonlinearConstraints(inequality=lambda points: points - 2), history_limit=1
    )
    logger(np.array([[1.0], [2.0]]))
    inequality, equality = logger(np.array([[3.0]]))
    np.testing.assert_allclose(inequality, [[1]], atol=1e-12)
    # Absent equality residuals have zero columns and one row per submitted design.
    assert equality.shape == (1, 0)
    np.testing.assert_allclose(logger.history.inequality, [[1]], atol=1e-12)
    assert logger.history.number_of_evaluations == 3
    assert logger.history.truncated
    logger.reset()
    assert logger.history.number_of_evaluations == 0
    assert not logger.history.truncated


def test_nested_objective_loggers_keep_separate_histories_and_retention() -> None:
    """Nested objective loggers keep separate histories through outer retention and reset."""
    inner = ObjectiveLogger(lambda points: np.sum(points**2, axis=1))
    outer = ObjectiveLogger(
        lambda points: np.sum(points, axis=1) + inner(points + 1), history_limit=1
    )
    separate = ObjectiveLogger(lambda points: np.prod(points, axis=1))

    # The inner quadratic at the shifted rows gives 13 and 85; the outer sums add 3 and 11.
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
    """Resetting one constraint logger keeps the residual history of another logger."""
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


def _failing_on_second_call(
    error: Exception,
) -> tuple[
    Callable[[FloatArray], FloatArray], Callable[[FloatArray], tuple[FloatArray, FloatArray]]
]:
    """Return an objective and a combined constraint that raise ``error`` on their second call."""
    calls = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Return ``x0``, or raise on the second call."""
        calls["objective"] += 1
        if calls["objective"] == 2:
            raise error
        return points[:, 0]

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``x0 - 1`` and an empty equality group, or raise on the second call."""
        calls["constraints"] += 1
        if calls["constraints"] == 2:
            raise error
        return points[:, :1] - 1.0, np.empty((len(points), 0))

    return objective, combined


def test_loggers_count_failed_calls_but_record_only_successful_calls() -> None:
    """A failed callback call counts as model work but adds no history entry."""
    objective, combined = _failing_on_second_call(RuntimeError("model failure"))
    objective_logger = ObjectiveLogger(objective)
    constraint_logger = ConstraintLogger(NonlinearConstraints(combined=combined))
    for logger in (objective_logger, constraint_logger):
        logger(np.array([[0.5]]))
        with pytest.raises(RuntimeError, match="model failure"):
            logger(np.array([[0.7]]))
        history = logger.history
        # The second call raised after the model may have done work, so both calls count.
        assert history.number_of_calls == 2
        assert history.number_of_evaluations == 2
        assert len(history.inputs) == 1
        logger.reset()
        assert logger.history.number_of_calls == 0


def test_loggers_do_not_count_a_budget_denied_call() -> None:
    """A budget-denied call counts neither as a call nor as evaluated rows."""
    # In a workflow, the accounting boundary raises this error inside the logged callback,
    # before any model work.
    denial = EvaluationBudgetExceededError("objective", 1, {"objective": 1}, {"objective": 1})
    objective, combined = _failing_on_second_call(denial)
    objective_logger = ObjectiveLogger(objective)
    constraint_logger = ConstraintLogger(NonlinearConstraints(combined=combined))
    for logger in (objective_logger, constraint_logger):
        logger(np.array([[0.5]]))
        with pytest.raises(EvaluationBudgetExceededError):
            logger(np.array([[0.7]]))
        history = logger.history
        assert history.number_of_calls == 1
        assert history.number_of_evaluations == 1
        assert len(history.inputs) == 1
