"""Test declared multifidelity layouts and explicit calibration decisions.

Controlled models isolate row replacement, neutral validity, and raw evidence.
Declarations describe requirement meanings without expensive model evaluation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from designopt.sso import DesignEvaluation, EvaluationSchema
from designopt.sso.evaluation import (
    FastForwardEvaluator,
    MultiFidelityEvaluator,
    score_threshold_decision,
)
from designopt.sso.evaluation_schema import combine_schemas, observed_schema


class _IdentityPredictor:
    """Expose a known one-output training layout and predict the query coordinate."""

    design_samples = np.array([[-1.0], [0.0]])
    measures = np.array([[-1.0], [0.0]])

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return finite identity predictions with one output per input row."""
        return samples.copy()


def _exact(samples: np.ndarray) -> DesignEvaluation:
    """Return identity deficits in both groups with no model-range requirement."""
    return DesignEvaluation(samples.copy(), samples.copy())


def _forbidden(*args: object) -> DesignEvaluation:
    """Reject model or decision work that declarations make unnecessary."""
    raise AssertionError("unexpected model work")


def test_high_only_range_roles_are_present_before_low_only_decision() -> None:
    """High declarations pad both low groups before a callback examines their roles."""
    high = FastForwardEvaluator(
        performance_model=_IdentityPredictor(),
        physical_model=_IdentityPredictor(),
        treat_designs_outside_prediction_range_as_bad=True,
    )

    def decision(samples: np.ndarray, result: DesignEvaluation) -> np.ndarray:
        """Request refinement only for positive combined range requirements."""
        del samples
        return (result.performance_deficit[:, 1] > 0) | (
            result.physical_feasibility_deficit[:, 1] > 0
        )

    result = MultiFidelityEvaluator(_exact, high, decision).evaluate(np.array([[-0.5], [2.0]]))
    assert result.performance_deficit.shape == (2, 2)
    assert result.physical_feasibility_deficit.shape == (2, 2)
    np.testing.assert_allclose(result.performance_deficit[:, 0], [-0.5, 2.0], atol=1e-12)
    np.testing.assert_allclose(result.physical_feasibility_deficit[:, 0], [-0.5, 2.0], atol=1e-12)
    assert np.all(np.isneginf(result.performance_deficit[:, 1]))
    assert np.all(np.isneginf(result.physical_feasibility_deficit[:, 1]))
    assert result.metadata.high_output is None
    assert result.metadata.performance_validity_column == 1
    np.testing.assert_allclose(result.metadata.raw_performance_deficit, [[-0.5], [2.0]], atol=1e-12)


@pytest.mark.parametrize("mask", [[False, True], [True, True], [False, False]])
def test_selection_changes_values_but_preserves_declared_group_widths(mask: list[bool]) -> None:
    """Low-only, high-only, and mixed selections preserve both validity roles."""
    high = FastForwardEvaluator(
        performance_model=_IdentityPredictor(),
        physical_model=_IdentityPredictor(),
        treat_designs_outside_prediction_range_as_bad=True,
    )
    result = MultiFidelityEvaluator(
        _exact, high, lambda samples, evaluation: np.array(mask)
    ).evaluate(np.array([[-0.5], [2.0]]))
    assert result.performance_deficit.shape == (2, 2)
    assert result.physical_feasibility_deficit.shape == (2, 2)
    np.testing.assert_allclose(result.performance_deficit[:, 0], [-0.5, 2.0], atol=1e-12)
    np.testing.assert_allclose(result.metadata.raw_performance_deficit, [[-0.5], [2.0]], atol=1e-12)
    assert np.isneginf(result.performance_deficit[0, 1])
    if mask[1]:
        assert result.performance_deficit[1, 1] > 0
        assert result.physical_feasibility_deficit[1, 1] > 0
    else:
        assert np.isneginf(result.performance_deficit[1, 1])
        assert result.metadata.high_output is None


def test_untagged_high_results_remove_low_model_range_rejection() -> None:
    """An exact replacement inherits a neutral validity role from the combined schema."""
    low = FastForwardEvaluator(
        performance_model=_IdentityPredictor(),
        physical_model=_IdentityPredictor(),
        treat_designs_outside_prediction_range_as_bad=True,
    )
    result = MultiFidelityEvaluator(
        low,
        _exact,
        lambda samples, evaluation: np.ones(len(samples), dtype=bool),
        high_schema=EvaluationSchema(1, 1),
    ).evaluate(np.array([[2.0]]))
    np.testing.assert_allclose(result.performance_deficit[:, 0], [2.0], atol=1e-12)
    assert np.all(np.isneginf(result.performance_deficit[:, 1]))
    assert np.all(np.isneginf(result.physical_feasibility_deficit[:, 1]))


def test_empty_declared_batch_skips_model_and_decision_callbacks() -> None:
    """Known empty layouts need no physical model work and retain ordinary evidence widths."""
    evaluator = MultiFidelityEvaluator(
        _forbidden,
        _forbidden,
        _forbidden,
        low_schema=EvaluationSchema(1, 1),
        high_schema=EvaluationSchema(2, 2, 1, 1),
    )
    result = evaluator.evaluate(np.empty((0, 1)))
    assert result.performance_deficit.shape == (0, 2)
    assert result.physical_feasibility_deficit.shape == (0, 2)
    assert result.metadata.raw_performance_deficit.shape == (0, 1)
    assert result.metadata.raw_physical_feasibility_deficit.shape == (0, 1)
    assert result.metadata.low_output is None
    assert result.metadata.high_output is None
    assert result.metadata.model_work.total_rows == 0


def test_incompatible_known_schema_fails_before_model_work() -> None:
    """A false selection cannot hide incompatible ordinary requirement meanings."""
    evaluator = MultiFidelityEvaluator(
        _forbidden,
        _forbidden,
        _forbidden,
        low_schema=EvaluationSchema(1, 0),
        high_schema=EvaluationSchema(2, 0),
    )
    with pytest.raises(ValueError, match="schemas"):
        evaluator.evaluate(np.array([[0.0]]))


def test_observed_width_and_role_must_agree_with_known_schema() -> None:
    """Known declarations reject malformed observed layouts independently of selection."""
    wrong_width = MultiFidelityEvaluator(
        _exact,
        _forbidden,
        lambda samples, evaluation: np.zeros(1, dtype=bool),
        low_schema=EvaluationSchema(2, 1),
    )
    with pytest.raises(ValueError, match="declared schema"):
        wrong_width.evaluate(np.array([[0.0]]))
    declared = EvaluationSchema(2, 0, 1)
    wrong_role = DesignEvaluation(
        [[-1.0, -np.inf]], np.empty((1, 0)), SimpleNamespace(performance_validity_column=None)
    )
    with pytest.raises(ValueError, match="validity role"):
        observed_schema(wrong_role, declared)


@pytest.mark.parametrize("role", [True, 1.0, np.array([1])])
def test_runtime_validity_roles_require_integer_scalar_indices(role: object) -> None:
    """A matching numerical value cannot hide an invalid role type."""
    evaluation = DesignEvaluation(
        [[-1.0, -np.inf]],
        np.empty((1, 0)),
        SimpleNamespace(performance_validity_column=role),
    )
    with pytest.raises(TypeError, match="integer"):
        observed_schema(evaluation, EvaluationSchema(2, 0, 1))


def test_nested_composition_retains_raw_selected_row_association() -> None:
    """Nested range padding preserves ordinary margins without duplicating validity columns."""
    high = FastForwardEvaluator(
        performance_model=_IdentityPredictor(),
        physical_model=_IdentityPredictor(),
        treat_designs_outside_prediction_range_as_bad=True,
    )
    inner = MultiFidelityEvaluator(
        _exact,
        high,
        lambda samples, evaluation: samples[:, 0] > 0,
        low_schema=EvaluationSchema(1, 1),
    )

    def replacement(samples: np.ndarray) -> DesignEvaluation:
        """Return manually distinguishable exact margins for selected outer rows."""
        return DesignEvaluation(samples - 4, samples - 2)

    result = MultiFidelityEvaluator(
        inner,
        replacement,
        lambda samples, evaluation: samples[:, 0] < 0,
        high_schema=EvaluationSchema(1, 1),
    ).evaluate(np.array([[-0.5], [2.0]]))
    np.testing.assert_allclose(result.performance_deficit[:, 0], [-4.5, 2.0], atol=1e-12)
    np.testing.assert_allclose(result.metadata.raw_performance_deficit, [[-4.5], [2.0]], atol=1e-12)
    np.testing.assert_allclose(
        result.metadata.raw_physical_feasibility_deficit, [[-2.5], [2.0]], atol=1e-12
    )
    assert np.isneginf(result.performance_deficit[0, 1])
    assert result.performance_deficit[1, 1] > 0


def test_explicit_rejected_design_signal_survives_selected_replacement() -> None:
    """A selected rejected row retains positive infinity in effective and raw evidence."""

    def high(samples: np.ndarray) -> DesignEvaluation:
        """Return the explicit rejection signal for every selected design."""
        return DesignEvaluation(
            np.full((len(samples), 1), np.inf), np.full((len(samples), 1), np.inf)
        )

    accepted_layout = MultiFidelityEvaluator(
        _exact,
        high,
        lambda samples, evaluation: samples[:, 0] > 0,
        low_schema=EvaluationSchema(1, 1),
        high_schema=EvaluationSchema(1, 1),
    ).evaluate(np.array([[-0.5], [2.0]]))
    np.testing.assert_allclose(accepted_layout.performance_deficit[0], [-0.5], atol=1e-12)
    assert np.isposinf(accepted_layout.performance_deficit[1, 0])
    assert np.isposinf(accepted_layout.physical_feasibility_deficit[1, 0])
    assert np.isposinf(accepted_layout.metadata.raw_performance_deficit[1, 0])
    assert np.isposinf(accepted_layout.metadata.raw_physical_feasibility_deficit[1, 0])


def test_schema_discovery_preserves_unknowns_and_uses_surrogate_training_width() -> None:
    """Known surrogate layout discovery performs no prediction work."""
    high = FastForwardEvaluator(
        performance_model=_IdentityPredictor(),
        treat_designs_outside_prediction_range_as_bad=True,
    )
    known = MultiFidelityEvaluator(
        _forbidden,
        high,
        _forbidden,
        low_schema=EvaluationSchema(1, 0),
    ).get_channel_schema()
    assert known.performance_width == 2
    assert known.performance_validity_column == 1
    assert known.physical_width == 0
    unknown = combine_schemas(EvaluationSchema(), high.get_channel_schema())
    assert unknown.performance_width is None
    assert unknown.performance_validity_column is None


@pytest.mark.parametrize("status", ["NoErrorsObserved", "InsufficientEvidence"])
def test_unavailable_calibration_with_explicit_status_selects_all(status: str) -> None:
    """Lack of observed calibration errors never silently certifies untested predictions."""
    samples = np.zeros((3, 1))
    evaluation = DesignEvaluation([[-4.0], [-0.1], [2.0]], np.empty((3, 0)))
    selected = score_threshold_decision(samples, evaluation, performance_calibration_status=status)
    np.testing.assert_array_equal(selected, [True, True, True])
    np.testing.assert_array_equal(
        score_threshold_decision(samples, evaluation), [False, False, False]
    )


def test_empirical_no_error_policy_requires_and_uses_an_explicit_interval() -> None:
    """An explicit empirical band selects only its scored rows and rejects an unavailable band."""
    samples = np.zeros((3, 1))
    evaluation = DesignEvaluation([[-4.0], [-0.1], [2.0]], np.empty((3, 0)))
    with pytest.raises(ValueError, match="explicit interval"):
        score_threshold_decision(
            samples,
            evaluation,
            performance_calibration_status="NoErrorsObserved",
            no_errors_observed_policy="empirical",
        )
    selected = score_threshold_decision(
        samples,
        evaluation,
        performance_threshold=0.2,
        performance_calibration_status="NoErrorsObserved",
        no_errors_observed_policy="empirical",
    )
    np.testing.assert_array_equal(selected, [False, True, False])


def test_physical_calibration_status_and_interval_are_independent() -> None:
    """Physical calibration can force refinement independently of disabled performance rules."""
    samples = np.zeros((2, 1))
    evaluation = DesignEvaluation([[-4.0], [-2.0]], [[-3.0], [0.1]])
    selected = score_threshold_decision(
        samples, evaluation, physical_calibration_status="NoErrorsObserved"
    )
    np.testing.assert_array_equal(selected, [True, True])
    selected = score_threshold_decision(
        samples,
        evaluation,
        physical_threshold=0.2,
        physical_calibration_status="ObservedErrors",
    )
    np.testing.assert_array_equal(selected, [False, True])


def test_conservative_calibration_still_validates_supplied_intervals() -> None:
    """A conservative selection does not hide invalid configuration values."""
    samples = np.zeros((1, 1))
    evaluation = DesignEvaluation([[-1.0]], np.empty((1, 0)))
    with pytest.raises(ValueError, match="lower bound"):
        score_threshold_decision(
            samples,
            evaluation,
            performance_threshold=(1.0, -1.0),
            performance_calibration_status="NoErrorsObserved",
        )
