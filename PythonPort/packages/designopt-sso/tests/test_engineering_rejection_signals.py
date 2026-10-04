"""Check mapping and compensation handling of explicit engineering rejection.

Mapping limits cannot hide raw positive-infinity rejection. Compensation requires a usable model
result from both requirement groups, independently of the performance score.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.core import DesignEvaluation
from designopt.sso import CompensationEvaluator, MappingEvaluator, label_evaluation
from designopt.sso.evaluation import CompensationScoring, scipy_compensation_optimizer


def test_unbounded_mapping_columns_retain_raw_rejection() -> None:
    """A fully inactive requirement cannot make a rejected mapping row acceptable."""
    evaluator = MappingEvaluator(
        lambda rows: np.where(rows == 0.0, -np.inf, np.where(rows == 1.0, np.inf, 2.0)),
        performance_upper=np.inf,
    )
    result = evaluator.evaluate(np.array([[0.0], [1.0], [2.0]]))
    np.testing.assert_array_equal(result.model_rejected, [False, True, False])
    assert np.isneginf(result.performance_deficit[[0, 2]]).all()
    assert np.isposinf(result.performance_deficit[1]).all()
    assert np.isposinf(result.metadata.performance_measure[1]).all()
    assert result.metadata.bottom_up_mapping_output is None
    labels = label_evaluation(result)
    np.testing.assert_array_equal(labels.is_good_performance, [True, False, True])
    assert np.isposinf(labels.score[1])


def test_physical_rejection_keeps_separate_performance_score() -> None:
    """Group scoring remains separate while compensation rejects either model group."""
    result = MappingEvaluator(
        lambda rows: (np.full((len(rows), 1), -1.0), np.full((len(rows), 1), np.inf))
    ).evaluate(np.array([[0.0]]))
    labels = label_evaluation(result)
    assert labels.is_good_performance[0]
    assert not labels.is_physically_feasible[0]
    np.testing.assert_allclose(labels.score, [-1.0], atol=1e-12)
    assert np.isposinf(CompensationScoring().score(result))


def test_compensation_cannot_accept_rejected_performance_without_physical_columns() -> None:
    """Explicit performance rejection never becomes a compensation witness."""
    evaluator = CompensationEvaluator(
        lambda rows: DesignEvaluation(np.full((len(rows), 1), np.inf), np.empty((len(rows), 0))),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        maximum_optimizations=0,
        save_performance_score_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    assert result.model_rejected[0]
    assert np.isposinf(result.metadata.performance_score_optimal[0])


def test_scipy_compensation_returns_raw_rejection_evidence() -> None:
    """Finite solver callbacks cannot hide a rejected selected design in returned evidence."""

    def rejected(point: np.ndarray) -> DesignEvaluation:
        """Return physically rejected model output at every bounded point."""
        return DesignEvaluation([[-1.0]], [[np.inf]])

    result = scipy_compensation_optimizer(
        rejected,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        minimize_options={"maxiter": 1},
    )
    assert result.evaluation.model_rejected[0]
    assert np.isposinf(result.score)
