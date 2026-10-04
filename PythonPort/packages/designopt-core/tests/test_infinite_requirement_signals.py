"""Check engineering response signals and finite solver adaptations.

Negative infinity is neutral for an upper-only requirement. Positive infinity records explicit
model rejection. NaN and arithmetic overflow remain diagnostic errors.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from designopt.core import (
    CallableMapping,
    DesignEvaluation,
    MappingResult,
    SurrogateMapping,
    deficit_to_label_score,
    finite_solver_residuals,
    measure_normalization_factor,
    measure_to_deficit,
)


def test_callable_mapping_preserves_signed_signals_and_absent_group() -> None:
    """A mixed callback batch retains row pairing and an unavailable output group."""
    result = CallableMapping(
        lambda rows: (np.where(rows == 0.0, -np.inf, np.where(rows == 1.0, np.inf, 2.0)), None)
    ).response([[0.0], [1.0], [2.0]])
    assert np.isneginf(result.performance[0, 0])
    assert np.isposinf(result.performance[1, 0])
    np.testing.assert_allclose(result.performance[2], [2.0], atol=1e-12)
    assert result.physical_feasibility is None
    assert result.metadata is None


def test_model_rejection_combines_both_deficit_groups() -> None:
    """Physical-only rejection is distinct from an ordinary positive performance deficit."""
    result = DesignEvaluation([[-1.0], [np.inf], [1.0]], [[np.inf], [-np.inf], [-1.0]])
    np.testing.assert_array_equal(result.model_rejected, [True, True, False])
    assert result.metadata is None


def test_signed_responses_obey_upper_and_lower_limits() -> None:
    """An upper-only requirement accepts negative infinity; a finite lower limit rejects it."""
    deficit, _ = measure_to_deficit([[-np.inf], [np.inf], [0.0]], upper_limit=1.0)
    assert np.isneginf(deficit[0, 0])
    assert np.isposinf(deficit[1, 0])
    np.testing.assert_allclose(deficit[2], [-1.0], atol=1e-12)
    lower_deficit, _ = measure_to_deficit([[-np.inf]], lower_limit=0.0, upper_limit=np.inf)
    assert np.isposinf(lower_deficit[0, 0])


def test_inactive_bounds_never_subtract_matching_infinities() -> None:
    """Both inactive limits yield neutral deficits without invalid floating-point arithmetic."""
    with np.errstate(invalid="raise"):
        deficits, factors = measure_to_deficit(
            [[-np.inf, np.inf]], upper_limit=np.inf, normalization_factor=1.0
        )
    assert np.isneginf(deficits).all()
    np.testing.assert_allclose(factors, [1.0, 1.0], atol=1e-12)


def test_observed_scales_ignore_infinite_signals() -> None:
    """Finite observations determine scale; an entirely unavailable column uses unit scale."""
    factors = measure_normalization_factor(
        [[1.0, -np.inf], [5.0, np.inf], [np.inf, -np.inf]],
        upper_limit=np.inf,
        normalize_with_measure=True,
    )
    np.testing.assert_allclose(factors, [4.0, 1.0], atol=1e-12)


def test_rejected_rows_skip_custom_bad_scorer() -> None:
    """Custom scoring receives usable violations only; rejected rows retain infinite scores."""

    def score_bad(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Require finite violations and add a controlled ranking offset."""
        assert np.isfinite(deficits).all()
        return np.sum(deficits * weights, axis=1) + 4.0

    labels, scores = deficit_to_label_score([[np.inf, 2.0], [3.0, -np.inf]], score_bad=score_bad)
    np.testing.assert_array_equal(labels, [False, False])
    assert np.isposinf(scores[0])
    np.testing.assert_allclose(scores[1:], [7.0], atol=1e-12)


def test_finite_solver_residuals_preserve_sign_and_weighted_magnitude() -> None:
    """The solver view stays finite without modifying the raw rejection evidence."""
    raw = np.array([[-np.inf, np.inf, -0.5]])
    residuals = finite_solver_residuals(raw, [2.0, 0.5, 4.0])
    np.testing.assert_allclose(residuals, [[-2.0, 0.5, -2.0]], atol=1e-12)
    assert np.isneginf(raw[0, 0])
    assert np.isposinf(raw[0, 1])


@pytest.mark.parametrize("shape", [(0, 2), (3, 0)])
def test_empty_channels_preserve_declared_dimensions(shape: tuple[int, int]) -> None:
    """Conversion and finite solver adaptation retain empty schemas."""
    deficits, factors = measure_to_deficit(np.empty(shape))
    assert deficits.shape == shape
    assert factors.shape == (shape[1],)
    assert finite_solver_residuals(deficits).shape == shape
    labels, scores = deficit_to_label_score(deficits)
    assert labels.shape == (shape[0],)
    if shape[1] == 0:
        assert labels.all()
        np.testing.assert_allclose(scores, [-1.0, -1.0, -1.0], atol=1e-12)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: MappingResult([[np.nan]]),
        lambda: CallableMapping(lambda rows: [[np.nan]]).response([[0.0]]),
        lambda: DesignEvaluation([[np.nan]], np.empty((1, 0))),
        lambda: measure_to_deficit([[np.nan]]),
        lambda: deficit_to_label_score([[np.nan]]),
        lambda: finite_solver_residuals([[np.nan]]),
    ],
)
def test_nan_remains_malformed_response_data(operation: Callable[[], object]) -> None:
    """Signed-infinity support does not admit malformed NaN callback values."""
    with pytest.raises(ValueError, match="NaN"):
        operation()


@pytest.mark.parametrize("value", [-np.inf, np.inf, np.nan])
def test_surrogate_predictions_remain_finite(value: float) -> None:
    """A numerical prediction cannot use a structural rejection or neutral sentinel."""
    with pytest.raises(ValueError, match="finite"):
        SurrogateMapping(performance_model=lambda rows: [[value]]).response([[0.0]])


def test_finite_input_overflow_is_diagnostic() -> None:
    """Overflowing arithmetic is not an explicitly supplied rejection signal."""
    with pytest.raises(ValueError, match="representable"):
        measure_to_deficit([[1e308]], upper_limit=-1e308, normalization_factor=1.0)
    with pytest.raises(ValueError, match="nonfinite"):
        deficit_to_label_score([[np.finfo(float).max, np.finfo(float).max]])
    with pytest.raises(ValueError, match="representable"):
        finite_solver_residuals([[np.finfo(float).max]], 2.0)
