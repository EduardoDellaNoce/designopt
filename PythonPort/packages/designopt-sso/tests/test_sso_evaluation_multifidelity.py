"""Test multifidelity evaluators and refinement decisions.

A multifidelity evaluator sends selected designs to a more accurate model. A decision function
selects those designs. A low-fidelity deficit of positive infinity rejects a design without an
estimate, for example outside a surrogate's trusted range, so such a design always goes to the
more accurate model.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from designopt.core import DeficitScoringPolicy, DesignEvaluation
from designopt.sso import (
    FastForwardEvaluator,
    MeasureDeficitOptions,
    ModelWorkLimitError,
    ModelWorkPolicy,
    MultiFidelityEvaluator,
    score_threshold_decision,
)
from designopt.sso.evaluation import MultiFidelityOutput


class CircleEvaluator:
    """Evaluate squared distance against the squared-radius requirement 0.5.

    The disk has radius sqrt(0.5). Nonpositive deficits satisfy its performance requirement.
    An empty physical-deficit matrix means that no physical requirements were supplied.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Subtract the squared-radius limit from each sample's squared distance."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


def _constant(samples: np.ndarray) -> DesignEvaluation:
    """Return a satisfying one-requirement evaluation for controlled rows."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _exact(samples: np.ndarray) -> DesignEvaluation:
    """Return the design coordinates as deficits in both requirement groups."""
    return DesignEvaluation(samples.copy(), samples.copy())


def _forbidden(*args: object) -> DesignEvaluation:
    """Fail when called; it marks model or decision work that must not happen."""
    raise AssertionError("unexpected model work")


class _Prediction:
    """Provide a known fitted range and a constant prediction."""

    design_samples = np.array([[0.0], [1.0]])
    measures = np.array([[-4.0], [-4.0]])

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return a finite negative measure for every requested row."""
        return np.full((len(samples), 1), -4.0)


def test_multifidelity_substitution() -> None:
    low = CircleEvaluator()

    class High:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            return DesignEvaluation(
                np.full((samples.shape[0], 1), -2.0),
                np.empty((samples.shape[0], 0)),
            )

    evaluator = MultiFidelityEvaluator(
        low, High(), lambda samples, result: result.performance_deficit[:, 0] > 0
    )
    output = evaluator.evaluate(np.array([[0.0, 0.0], [1.0, 1.0]]))
    np.testing.assert_allclose(output.performance_deficit[:, 0], [-0.5, -2.0])


def test_multifidelity_calls_every_decision_with_sample_and_evaluation() -> None:
    """Every decision is called as ``decision(samples, low_evaluation)``.

    The second row requests the high-fidelity result from its design coordinate.
    Selection therefore depends on the design input, not only the low-fidelity response.
    The built-in threshold decision has the same signature. Its band [-1, 1] contains
    only the first row's low-fidelity score 0. A single-argument decision is not adapted.
    """

    class Fixed:
        def __init__(self, offset: float) -> None:
            self.offset = offset

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            return DesignEvaluation(
                samples[:, :1] + self.offset,
                -samples[:, :1] - self.offset,
            )

    seen: dict[str, np.ndarray] = {}

    def decision(samples: np.ndarray, evaluation: DesignEvaluation) -> np.ndarray:
        seen["samples"] = samples
        return np.asarray(samples[:, 0] > 1.0, dtype=bool)

    design_sample = np.array([[0.0], [2.0]])
    output = MultiFidelityEvaluator(Fixed(0.0), Fixed(10.0), decision).evaluate(design_sample)
    np.testing.assert_allclose(output.performance_deficit, [[0.0], [12.0]])
    np.testing.assert_allclose(output.physical_feasibility_deficit, [[0.0], [-12.0]])
    assert isinstance(output.metadata, MultiFidelityOutput)
    np.testing.assert_array_equal(output.metadata.is_uncertain, [False, True])
    np.testing.assert_allclose(seen["samples"], design_sample)

    threshold = MultiFidelityEvaluator(
        Fixed(0.0),
        Fixed(10.0),
        partial(score_threshold_decision, performance_threshold=1.0),
    ).evaluate(design_sample)
    np.testing.assert_allclose(threshold.performance_deficit, [[10.0], [2.0]])

    with pytest.raises(TypeError):
        MultiFidelityEvaluator(
            Fixed(0.0),
            Fixed(10.0),
            lambda evaluation: np.asarray(evaluation.performance_deficit[:, 0] > 1.0),
        ).evaluate(design_sample)


@pytest.mark.parametrize("decision", [[np.nan, 0], [1, 0], ["yes", "no"]])
def test_multifidelity_rejects_nonboolean_masks_before_high_work(decision: object) -> None:
    """An invalid numeric or string decision cannot trigger expensive evaluation."""

    def low(samples: np.ndarray) -> DesignEvaluation:
        """Return aligned low-fidelity rows."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Fail if malformed decisions reach high fidelity."""
        raise AssertionError(f"unexpected high rows {len(samples)}")

    with pytest.raises(TypeError, match="Boolean"):
        MultiFidelityEvaluator(low, unexpected, lambda samples, evaluation: decision).evaluate(
            np.array([[0.0], [1.0]])
        )


@pytest.mark.parametrize(
    "value, diagnostic", [(np.nan, "finite"), (np.inf, "finite"), (1j, "real")]
)
def test_multifidelity_rejects_invalid_samples_before_any_model_work(
    value: object, diagnostic: str
) -> None:
    """The orchestrator validates finite real designs before entering low fidelity."""

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Reject an unintended evaluator call."""
        raise AssertionError(f"unexpected rows {len(samples)}")

    with pytest.raises(ValueError, match=diagnostic):
        MultiFidelityEvaluator(
            unexpected, unexpected, lambda samples, evaluation: np.array([True])
        ).evaluate(np.array([[value]]))


def test_multifidelity_work_cap_preflights_high_rows_and_reports_actual_low_work() -> None:
    """A two-row cap permits low work and rejects selected high work before calling it."""

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Fail if high-fidelity work crosses the hard operation cap."""
        raise AssertionError("unexpected high model work")

    evaluator = MultiFidelityEvaluator(
        _constant,
        unexpected,
        lambda samples, result: np.ones(2, dtype=bool),
        model_work=ModelWorkPolicy(2),
    )
    with pytest.raises(ModelWorkLimitError) as caught:
        evaluator.evaluate(np.array([[0.0], [1.0]]))
    assert caught.value.summary.total_rows == 2
    assert caught.value.summary.low_rows == 2
    assert caught.value.summary.high_rows == 0
    complete = MultiFidelityEvaluator(
        _constant, _constant, lambda samples, result: np.array([True, False])
    ).evaluate(np.array([[0.0], [1.0]]))
    assert complete.metadata.model_work.total_rows == 3
    assert complete.metadata.model_work.high_rows == 1


def test_multifidelity_sends_rejected_low_fidelity_rows_to_high_fidelity() -> None:
    """A low-fidelity ``+inf`` row goes to high fidelity even when the decision skips it.

    The low-fidelity scores are -2, +inf, and 3; the threshold band [-0.5, 0.5] selects
    none of them. Only the rejected row 1 reaches high fidelity, and its final deficit is the
    high-fidelity value -5. The other rows keep their low-fidelity deficits.
    """
    high_rows: list[np.ndarray] = []

    def low(samples: np.ndarray) -> DesignEvaluation:
        """Return an ordinary, a rejected, and a violating row."""
        return DesignEvaluation(np.array([[-2.0], [np.inf], [3.0]]), np.empty((3, 0)))

    def high(samples: np.ndarray) -> DesignEvaluation:
        """Record the high-fidelity rows and return a satisfied deficit for each."""
        high_rows.append(samples.copy())
        return DesignEvaluation(np.full((len(samples), 1), -5.0), np.empty((len(samples), 0)))

    result = MultiFidelityEvaluator(
        low, high, partial(score_threshold_decision, performance_threshold=0.5)
    ).evaluate(np.array([[0.0], [1.0], [2.0]]))
    np.testing.assert_array_equal(result.metadata.is_uncertain, [False, True, False])
    np.testing.assert_allclose(np.vstack(high_rows), [[1.0]], atol=0)
    np.testing.assert_allclose(result.performance_deficit, [[-2.0], [-5.0], [3.0]], atol=0)
    assert result.metadata.model_work.high_rows == 1


def test_out_of_range_fast_forward_row_reaches_high_fidelity() -> None:
    """A surrogate row outside its trusted range is rejected, so the detailed model decides it.

    The training range is [0, 1]. The query 2 is outside it, so the fast-forward deficit is
    ``+inf``. The decision selects no row, but high fidelity still replaces row 1 with -1.
    """
    low = FastForwardEvaluator(
        performance_model=_Prediction(),
        performance_deficit_options=MeasureDeficitOptions(normalization_factor=1),
        treat_designs_outside_prediction_range_as_bad=True,
    )

    def high(samples: np.ndarray) -> DesignEvaluation:
        """Return the detailed-model deficit -1 for every selected row."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    result = MultiFidelityEvaluator(
        low, high, lambda samples, evaluation: np.zeros(len(samples), dtype=bool)
    ).evaluate(np.array([[0.5], [2.0]]))
    np.testing.assert_array_equal(result.metadata.is_uncertain, [False, True])
    np.testing.assert_allclose(result.performance_deficit, [[-4.0], [-1.0]], atol=1e-12)


def test_multifidelity_rejects_different_requirement_widths() -> None:
    """High-fidelity rows must replace low-fidelity rows column by column."""

    def high(samples: np.ndarray) -> DesignEvaluation:
        """Return two actual requirements, unlike the one-requirement low model."""
        return DesignEvaluation(-np.ones((len(samples), 2)), np.empty((len(samples), 0)))

    with pytest.raises(ValueError, match="widths"):
        MultiFidelityEvaluator(
            _constant, high, lambda samples, evaluation: np.array([True])
        ).evaluate(np.array([[2.0]]))


def test_empty_batch_calls_low_fidelity_but_no_decision() -> None:
    """An empty batch keeps the low-fidelity widths and needs no decision or high work."""
    result = MultiFidelityEvaluator(_constant, _forbidden, _forbidden).evaluate(np.empty((0, 1)))
    assert result.performance_deficit.shape == (0, 1)
    assert result.physical_feasibility_deficit.shape == (0, 0)
    assert result.metadata.high_output is None
    assert result.metadata.model_work.total_rows == 0


def test_explicit_rejected_design_signal_survives_selected_replacement() -> None:
    """A selected row that high fidelity rejects keeps positive infinity in both groups."""

    def high(samples: np.ndarray) -> DesignEvaluation:
        """Return the explicit rejection signal for every selected design."""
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
    """Threshold decisions honor weights and one-sided bound overrides."""

    evaluation = DesignEvaluation(
        np.array([[0.1, 0.1], [-0.3, -0.3], [0.8, 0.8]]),
        np.array([[-2.0], [0.0], [2.0]]),
    )
    samples = np.zeros((3, 1))
    unweighted = score_threshold_decision(samples, evaluation, performance_threshold=0.2)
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
    """Negative, reversed, missing-column, and mis-sized options fail early."""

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
    """The literal worst-case score three belongs to the band while Euclidean does not."""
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
        samples, evaluation, **band, **{f"{channel}_scoring": DeficitScoringPolicy(score_bad="max")}
    )[0]


def test_explicit_infinite_threshold_selects_all_while_omission_disables() -> None:
    """The supplied threshold enables a band even when it is unbounded."""
    samples = np.zeros((2, 1))
    evaluation = DesignEvaluation([[-1], [1]], np.empty((2, 0)))
    np.testing.assert_array_equal(score_threshold_decision(samples, evaluation), [False, False])
    np.testing.assert_array_equal(
        score_threshold_decision(samples, evaluation, performance_threshold=np.inf), [True, True]
    )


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
