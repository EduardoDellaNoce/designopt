# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test multifidelity evaluators, refinement decisions, and threshold decision bands."""

from __future__ import annotations

from functools import partial
from typing import Never

import numpy as np
import pytest

from designoptpy.core import DeficitScoringPolicy, DesignEvaluation
from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.sso import (
    FastForwardEvaluator,
    MeasureDeficitOptions,
    MultiFidelityEvaluator,
    score_threshold_decision,
)
from designoptpy.sso.evaluation import MultiFidelityEvaluationMetadata


class CircleEvaluator:
    """Evaluate the performance deficit sum(x**2) - 0.5 with no physical requirements."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return the squared distance minus 0.5 as one performance column."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


def _constant(samples: FloatArray) -> DesignEvaluation:
    """Return one satisfied performance deficit of -1 per row and no physical columns."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _exact(samples: FloatArray) -> DesignEvaluation:
    """Return copies of the design coordinates as performance and physical deficits."""
    return DesignEvaluation(samples.copy(), samples.copy())


def _forbidden(*args: FloatArray | DesignEvaluation) -> Never:
    """Raise AssertionError to mark model or decision work that must not happen."""
    raise AssertionError("unexpected model work")


class _Prediction:
    """Provide a constant surrogate prediction."""

    def predict(self, samples: FloatArray) -> FloatArray:
        """Return the raw measure -4 for every row."""
        return np.full((len(samples), 1), -4.0)


def test_multifidelity_substitution() -> None:
    """High fidelity replaces only the selected rows and keeps the low-fidelity rest."""
    low = CircleEvaluator()

    class High:
        """Return a satisfied -2 deficit to identify rows replaced by high-fidelity evaluation."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return the performance deficit -2 for each row."""
            return DesignEvaluation(
                np.full((samples.shape[0], 1), -2.0),
                np.empty((samples.shape[0], 0)),
            )

    evaluator = MultiFidelityEvaluator(
        low, High(), lambda samples, result: result.performance_deficit[:, 0] > 0
    )
    output = evaluator.evaluate(np.array([[0.0, 0.0], [1.0, 1.0]]))
    # The origin keeps its low-fidelity deficit -0.5; only the violating outer row receives -2.
    np.testing.assert_allclose(output.performance_deficit[:, 0], [-0.5, -2.0])


def test_multifidelity_calls_every_decision_with_sample_and_evaluation() -> None:
    """Decisions receive samples and the low evaluation, and both channels are replaced."""

    class Fixed:
        """Shift the first coordinate into opposite performance and physical deficit signs."""

        def __init__(self, offset: float) -> None:
            """Store the offset added to the first coordinate."""
            self.offset = offset

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return x0 + offset as performance deficit and its negative as physical deficit."""
            return DesignEvaluation(
                samples[:, :1] + self.offset,
                -samples[:, :1] - self.offset,
            )

    seen: dict[str, np.ndarray] = {}

    def decision(samples: FloatArray, evaluation: DesignEvaluation) -> BoolArray:
        """Record the samples and select rows whose first coordinate exceeds one."""
        seen["samples"] = samples
        return np.asarray(samples[:, 0] > 1.0, dtype=bool)

    # The second row is selected from its design coordinate, not from its low-fidelity response.
    design_sample = np.array([[0.0], [2.0]])
    output = MultiFidelityEvaluator(Fixed(0.0), Fixed(10.0), decision).evaluate(design_sample)
    np.testing.assert_allclose(output.performance_deficit, [[0.0], [12.0]])
    np.testing.assert_allclose(output.physical_feasibility_deficit, [[0.0], [-12.0]])
    assert isinstance(output.metadata, MultiFidelityEvaluationMetadata)
    np.testing.assert_array_equal(output.metadata.is_uncertain, [False, True])
    np.testing.assert_allclose(seen["samples"], design_sample)

    # The band [-1, 1] contains only the first row's low-fidelity score 0.
    threshold = MultiFidelityEvaluator(
        Fixed(0.0),
        Fixed(10.0),
        partial(score_threshold_decision, performance_threshold=1.0),
    ).evaluate(design_sample)
    np.testing.assert_allclose(threshold.performance_deficit, [[10.0], [2.0]])

    # A single-argument decision is not adapted.
    with pytest.raises(TypeError):
        MultiFidelityEvaluator(
            Fixed(0.0),
            Fixed(10.0),
            lambda evaluation: np.asarray(evaluation.performance_deficit[:, 0] > 1.0),
        ).evaluate(design_sample)


@pytest.mark.parametrize("decision", [[np.nan, 0], [1, 0], ["yes", "no"]])
def test_multifidelity_rejects_nonboolean_masks_before_high_work(
    decision: list[float | int] | list[str],
) -> None:
    """A numeric or string decision mask raises before any high-fidelity work."""

    def low(samples: FloatArray) -> DesignEvaluation:
        """Return the performance deficit -1 for each row."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    def unexpected(samples: FloatArray) -> Never:
        """Raise AssertionError if a malformed decision reaches high fidelity."""
        raise AssertionError(f"unexpected high rows {len(samples)}")

    with pytest.raises(TypeError, match="Boolean"):
        MultiFidelityEvaluator(low, unexpected, lambda samples, evaluation: decision).evaluate(
            np.array([[0.0], [1.0]])
        )


@pytest.mark.parametrize(
    "value, diagnostic", [(np.nan, "finite"), (np.inf, "finite"), (1j, "real")]
)
def test_multifidelity_rejects_invalid_samples_before_any_model_work(
    value: float | complex, diagnostic: str
) -> None:
    """A nonfinite or complex design raises before it reaches either fidelity model."""

    def unexpected(samples: FloatArray) -> Never:
        """Raise AssertionError if an evaluator is called."""
        raise AssertionError(f"unexpected rows {len(samples)}")

    with pytest.raises(ValueError, match=diagnostic):
        MultiFidelityEvaluator(
            unexpected, unexpected, lambda samples, evaluation: np.array([True])
        ).evaluate(np.array([[value]]))


def test_multifidelity_sends_rejected_low_fidelity_rows_to_high_fidelity() -> None:
    """A low-fidelity ``+inf`` row goes to high fidelity even when the decision skips it."""
    high_rows: list[np.ndarray] = []

    def low(samples: FloatArray) -> DesignEvaluation:
        """Return the fixed performance deficits -2, +inf, and 3 for three rows."""
        return DesignEvaluation(np.array([[-2.0], [np.inf], [3.0]]), np.empty((3, 0)))

    def high(samples: FloatArray) -> DesignEvaluation:
        """Record the rows and return the performance deficit -5 for each."""
        high_rows.append(samples.copy())
        return DesignEvaluation(np.full((len(samples), 1), -5.0), np.empty((len(samples), 0)))

    # The band [-0.5, 0.5] selects none of the scores -2, +inf, and 3.
    # Only the rejected row 1 reaches high fidelity.
    result = MultiFidelityEvaluator(
        low, high, partial(score_threshold_decision, performance_threshold=0.5)
    ).evaluate(np.array([[0.0], [1.0], [2.0]]))
    np.testing.assert_array_equal(result.metadata.is_uncertain, [False, True, False])
    np.testing.assert_allclose(np.vstack(high_rows), [[1.0]], atol=0)
    np.testing.assert_allclose(result.performance_deficit, [[-2.0], [-5.0], [3.0]], atol=0)
    assert np.count_nonzero(result.metadata.is_uncertain) == 1


def test_out_of_range_fast_forward_row_reaches_high_fidelity() -> None:
    """A surrogate row outside its trusted range goes to high fidelity without selection."""
    low = FastForwardEvaluator(
        performance_model=_Prediction(),
        performance_deficit_options=MeasureDeficitOptions(normalization_factor=1),
        performance_trusted_range=np.array([[0.0], [1.0]]),
    )

    def high(samples: FloatArray) -> DesignEvaluation:
        """Return the detailed-model performance deficit -1 for each row."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    # The query 2 is outside the trusted range [0, 1], so its fast-forward deficit is +inf.
    result = MultiFidelityEvaluator(
        low, high, lambda samples, evaluation: np.zeros(len(samples), dtype=bool)
    ).evaluate(np.array([[0.5], [2.0]]))
    np.testing.assert_array_equal(result.metadata.is_uncertain, [False, True])
    np.testing.assert_allclose(result.performance_deficit, [[-4.0], [-1.0]], atol=1e-12)


def test_multifidelity_rejects_different_requirement_widths() -> None:
    """A high-fidelity evaluation with a different requirement width raises."""

    def high(samples: FloatArray) -> DesignEvaluation:
        """Return two performance columns, unlike the one-column low model."""
        return DesignEvaluation(-np.ones((len(samples), 2)), np.empty((len(samples), 0)))

    with pytest.raises(ValueError, match="widths"):
        MultiFidelityEvaluator(
            _constant, high, lambda samples, evaluation: np.array([True])
        ).evaluate(np.array([[2.0]]))


def test_empty_batch_calls_low_fidelity_but_no_decision() -> None:
    """An empty batch keeps the low-fidelity widths and calls no decision or high model."""
    result = MultiFidelityEvaluator(_constant, _forbidden, _forbidden).evaluate(np.empty((0, 1)))
    assert result.performance_deficit.shape == (0, 1)
    assert result.physical_feasibility_deficit.shape == (0, 0)
    assert result.metadata.high_fidelity_evaluation_metadata is None


def test_explicit_rejected_design_signal_survives_selected_replacement() -> None:
    """A selected row that high fidelity rejects keeps ``+inf`` in both requirement groups."""

    def high(samples: FloatArray) -> DesignEvaluation:
        """Return ``+inf`` performance and physical deficits for each row."""
        return DesignEvaluation(
            np.full((len(samples), 1), np.inf), np.full((len(samples), 1), np.inf)
        )

    result = MultiFidelityEvaluator(
        _exact, high, lambda samples, evaluation: samples[:, 0] > 0
    ).evaluate(np.array([[-0.5], [2.0]]))
    np.testing.assert_allclose(result.performance_deficit[0], [-0.5], atol=1e-12)
    assert np.isposinf(result.performance_deficit[1, 0])
    assert np.isposinf(result.physical_feasibility_deficit[1, 0])


def test_multifidelity_threshold_weights_and_independent_bounds() -> None:
    """Threshold decisions apply deficit weights and one-sided physical bound overrides."""

    evaluation = DesignEvaluation(
        np.array([[0.1, 0.1], [-0.3, -0.3], [0.8, 0.8]]),
        np.array([[-2.0], [0.0], [2.0]]),
    )
    samples = np.zeros((3, 1))
    unweighted = score_threshold_decision(samples, evaluation, performance_threshold=0.2)
    # The weight 10 raises the first row's score above the band.
    weighted = score_threshold_decision(
        samples,
        evaluation,
        performance_threshold=0.2,
        performance_deficit_weight=[10.0, 1.0],
    )
    one_sided = score_threshold_decision(
        samples,
        evaluation,
        physical_lower_threshold=-0.1,
        physical_upper_threshold=0.1,
    )
    np.testing.assert_array_equal(unweighted, [True, False, False])
    np.testing.assert_array_equal(weighted, [False, False, False])
    np.testing.assert_array_equal(one_sided, [False, True, False])


def test_multifidelity_threshold_rejects_invalid_contracts() -> None:
    """Negative or reversed bands, absent channels, and mis-sized weights raise."""

    samples = np.zeros((2, 1))
    evaluation = DesignEvaluation(np.zeros((2, 1)), np.empty((2, 0)))
    with pytest.raises(ValueError, match="nonnegative"):
        score_threshold_decision(samples, evaluation, performance_threshold=-1.0)
    with pytest.raises(ValueError, match="must not exceed"):
        score_threshold_decision(samples, evaluation, performance_threshold=(2.0, 1.0))
    with pytest.raises(ValueError, match="at least one deficit"):
        score_threshold_decision(samples, evaluation, physical_threshold=0.1)
    with pytest.raises(ValueError, match="weights"):
        score_threshold_decision(
            samples,
            evaluation,
            performance_threshold=0.1,
            performance_deficit_weight=[1.0, 2.0],
        )


@pytest.mark.parametrize("channel", ["performance", "physical"])
def test_threshold_decision_uses_the_configured_channel_scoring(channel: str) -> None:
    """Threshold selection uses the scoring policy configured for each channel."""
    # Deficits [3, 3] score 3 under worst-case scoring but sqrt(18) under Euclidean scoring.
    deficits = np.array([[3.0, 3.0]])
    empty = np.empty((1, 0))
    evaluation = DesignEvaluation(
        deficits if channel == "performance" else empty,
        deficits if channel == "physical" else empty,
    )
    band = {f"{channel}_threshold": (2.5, 3.5)}
    samples = np.zeros((1, 1))
    assert not score_threshold_decision(samples, evaluation, **band)[0]
    assert score_threshold_decision(
        samples,
        evaluation,
        **band,
        **{f"{channel}_scoring": DeficitScoringPolicy(score_bad="worst-case")},
    )[0]


def test_explicit_infinite_threshold_selects_all_while_omission_disables() -> None:
    """An explicit infinite threshold selects every row; an omitted threshold selects none."""
    samples = np.zeros((2, 1))
    evaluation = DesignEvaluation([[-1], [1]], np.empty((2, 0)))
    np.testing.assert_array_equal(score_threshold_decision(samples, evaluation), [False, False])
    np.testing.assert_array_equal(
        score_threshold_decision(samples, evaluation, performance_threshold=np.inf), [True, True]
    )


@pytest.mark.parametrize("status", ["NoErrorsObserved", "InsufficientEvidence"])
def test_unavailable_calibration_with_explicit_status_selects_all(status: str) -> None:
    """Absent calibration evidence selects every row for refinement."""
    samples = np.zeros((3, 1))
    evaluation = DesignEvaluation([[-4.0], [-0.1], [2.0]], np.empty((3, 0)))
    selected = score_threshold_decision(samples, evaluation, performance_calibration_status=status)
    np.testing.assert_array_equal(selected, [True, True, True])
    np.testing.assert_array_equal(
        score_threshold_decision(samples, evaluation), [False, False, False]
    )


def test_empirical_no_error_policy_requires_and_uses_an_explicit_interval() -> None:
    """The empirical no-error policy requires an explicit band and selects only rows inside it."""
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
    """Physical calibration status and band select rows independently of performance rules."""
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
    """A reversed band raises even when the calibration status selects every row."""
    samples = np.zeros((1, 1))
    evaluation = DesignEvaluation([[-1.0]], np.empty((1, 0)))
    with pytest.raises(ValueError, match="lower bound"):
        score_threshold_decision(
            samples,
            evaluation,
            performance_threshold=(1.0, -1.0),
            performance_calibration_status="NoErrorsObserved",
        )
