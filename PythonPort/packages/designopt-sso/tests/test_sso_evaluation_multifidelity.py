"""Test multifidelity evaluators, evaluation schemas, and refinement decisions.

A multifidelity evaluator sends selected designs to a more accurate model. A decision function
selects those designs. An evaluation schema declares the deficit column layout and the validity
column of each requirement group. A validity column marks designs outside a model's trusted
range.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from designopt.core import DeficitScoringPolicy
from designopt.sso import (
    DesignEvaluation,
    EvaluationSchema,
    FastForwardEvaluator,
    MeasureDeficitOptions,
    ModelWorkLimitError,
    ModelWorkPolicy,
    MultiFidelityEvaluator,
    score_threshold_decision,
)
from designopt.sso.evaluation import MultiFidelityOutput
from designopt.sso.evaluation_schema import combine_schemas, observed_schema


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


def test_multifidelity_replaces_tagged_range_rejection_with_neutral_verified_requirement() -> None:
    """A real evaluator can replace a surrogate's explicit validity requirement."""
    low = FastForwardEvaluator(
        performance_model=_Prediction(),
        performance_deficit_options=MeasureDeficitOptions(normalization_factor=1),
        treat_designs_outside_prediction_range_as_bad=True,
    )

    def high(samples: np.ndarray) -> DesignEvaluation:
        """Return trusted physical-model predictions with the same raw-output column layout."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    result = MultiFidelityEvaluator(
        low, high, lambda samples, evaluation: samples[:, 0] > 1
    ).evaluate(np.array([[0.5], [2.0]]))
    np.testing.assert_allclose(result.performance_deficit[:, 0], [-4, -1], atol=1e-12)
    assert np.all(np.isneginf(result.performance_deficit[:, 1]))
    assert result.metadata.performance_validity_column == 1
    nested = MultiFidelityEvaluator(
        MultiFidelityEvaluator(low, high, lambda samples, evaluation: samples[:, 0] > 1),
        high,
        lambda samples, evaluation: np.ones(len(samples), dtype=bool),
    ).evaluate(np.array([[0.5], [2.0]]))
    np.testing.assert_allclose(nested.performance_deficit[:, 0], [-1, -1], atol=1e-12)
    assert np.all(np.isneginf(nested.performance_deficit[:, 1]))


def test_multifidelity_rejects_genuinely_different_raw_requirement_schemas() -> None:
    """Validity alignment cannot conceal mismatched physical requirement schemas."""
    low = FastForwardEvaluator(
        performance_model=_Prediction(),
        treat_designs_outside_prediction_range_as_bad=True,
    )

    def high(samples: np.ndarray) -> DesignEvaluation:
        """Return two actual requirements, unlike the one-requirement low model."""
        return DesignEvaluation(-np.ones((len(samples), 2)), np.empty((len(samples), 0)))

    with pytest.raises(ValueError, match="schemas"):
        MultiFidelityEvaluator(low, high, lambda samples, evaluation: np.array([True])).evaluate(
            np.array([[2.0]])
        )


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
