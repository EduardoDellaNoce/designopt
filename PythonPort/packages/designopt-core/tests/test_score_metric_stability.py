"""Check numeric stability of requirement scores and classification ratios.

Analytic extreme-value results and scaling invariants distinguish intermediate overflow from
unrepresentable final values.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np
import pytest

from designopt.core.evaluation import deficit_to_label_score
from designopt.core.metrics import classification_evaluation_metrics


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_violation_norm_keeps_representable_extreme_magnitudes(scale: float) -> None:
    """A two-component norm matches its analytic length and remains positive."""
    labels, scores = deficit_to_label_score([[scale, scale, -np.inf]])
    assert not labels[0]
    np.testing.assert_allclose(scores, [np.sqrt(2.0) * scale], rtol=2e-14, atol=0.0)
    assert scores[0] > 0.0


def test_unrepresentable_violation_score_reports_failure() -> None:
    """Report an unrepresentable final norm separately from avoidable intermediate overflow."""
    with pytest.raises(ValueError, match="nonfinite"):
        deficit_to_label_score([[np.finfo(float).max, np.finfo(float).max]])


@pytest.mark.parametrize("weights", [[1.0, 1.0], [1e308, 1e308], [1e-200, 1e-200]])
def test_geometric_score_is_invariant_to_common_weight_scale(weights: list[float]) -> None:
    """Equal margins preserve their value under common weight scaling."""
    _, scores = deficit_to_label_score([[-4.0, -4.0]], weights)
    np.testing.assert_allclose(scores, [-4.0], rtol=2e-14)


def test_geometric_score_balances_large_and_small_margins() -> None:
    """The geometric mean of reciprocal margins is one."""
    _, scores = deficit_to_label_score([[-1e200, -1e-200]])
    np.testing.assert_allclose(scores, [-1.0], rtol=2e-14)


def test_inactive_requirement_weights_are_neutral() -> None:
    """An inactive dominant weight cannot dilute a finite margin."""
    _, scores = deficit_to_label_score([[-4.0, -np.inf]], [1e-308, 1e308])
    np.testing.assert_allclose(scores, [-4.0], rtol=2e-14)


def test_custom_good_score_can_omit_inactive_requirement_markers() -> None:
    """Custom good scoring receives neutral NaN markers and retains active weighted margins."""

    def score_good(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Omit inactive channels while summing signed weighted margins."""
        return np.nansum(deficits * weights, axis=1)

    labels, scores = deficit_to_label_score([[-2.0, -np.inf]], [3.0, 100.0], score_good=score_good)
    assert labels[0]
    np.testing.assert_allclose(scores, [-6.0], rtol=1e-12, atol=1e-12)


def test_active_zero_margin_sets_geometric_score_to_zero() -> None:
    """Even an extremely small positive active weight retains a zero margin."""
    labels, scores = deficit_to_label_score([[0.0, -4.0]], [1e-308, 1e308])
    assert labels[0]
    np.testing.assert_allclose(scores, [0.0], rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("mode", [None, "worst-case", "max"])
@pytest.mark.parametrize("deficits", [np.full((2, 2), -np.inf), np.empty((2, 0))])
def test_all_inactive_built_in_modes_use_satisfying_sentinel(
    mode: str | None, deficits: np.ndarray
) -> None:
    """No active requirement yields good labels and the finite -1 marker for a satisfied row."""
    labels, scores = deficit_to_label_score(deficits, score_good=mode)
    assert np.all(labels)
    np.testing.assert_allclose(scores, [-1.0, -1.0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("count", [1e-200, 1.0, 1e308])
def test_equal_classification_counts_give_half(count: float) -> None:
    """All five ratios have the hand-computed value one half."""
    actual = classification_evaluation_metrics(count, count, count, count)
    np.testing.assert_allclose(actual, [0.5] * 5, rtol=2e-14)


def test_classification_pair_ratios_ignore_irrelevant_large_counts() -> None:
    """True negatives do not erase the precision, recall, or F1 inputs."""
    _, precision, recall, _, f1 = classification_evaluation_metrics(1e-200, 1e-200, 1e-200, 1e308)
    np.testing.assert_allclose([precision, recall, f1], [0.5, 0.5, 0.5], rtol=2e-14)


def test_zero_classification_denominators_remain_undefined() -> None:
    """Scaling does not turn a mathematically undefined metric into zero."""
    assert np.all(np.isnan(classification_evaluation_metrics(0.0, 0.0, 0.0, 0.0)))


def test_complex_custom_score_is_rejected_before_float_conversion() -> None:
    """A scorer cannot silently discard its imaginary output component."""
    with pytest.raises(ValueError, match="custom score"):
        deficit_to_label_score([[-1.0]], score_good=lambda deficits, weights: np.array([1j]))
