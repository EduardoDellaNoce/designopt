"""Test evaluator trust ranges and retained compensation evidence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from designopt.sso import DesignEvaluation, EvaluationSchema
from designopt.sso.batch import BatchCase, run_batch
from designopt.sso.evaluation import (
    CompensationEvaluator,
    CompensationOptimizationStep,
    CompensationScoring,
    FastForwardEvaluator,
    MeasureDeficitOptions,
    MultiFidelityEvaluator,
    coerce_evaluation,
    scipy_compensation_optimizer,
    score_threshold_decision,
)


def _quadratic(samples: np.ndarray) -> DesignEvaluation:
    """Return the literal quadratic deficit with a neutral requirement."""
    performance = np.column_stack((samples[:, 1] ** 2 + 1, np.full(len(samples), -np.inf)))
    return DesignEvaluation(performance, np.empty((len(samples), 0)))


def _compensation(base: Callable = _quadratic, **options: object) -> CompensationEvaluator:
    """Fix the first coordinate in A space and adjust the second coordinate in B space.

    The Boolean mask selects caller-fixed A coordinates. The B search starts at 0.2.
    """
    return CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=np.array([0.2]),
        use_b_space_center=False,
        use_closest_evaluated=False,
        **options,
    )


def test_compensation_verifies_stale_solver_evidence_and_counts_every_row() -> None:
    """A false solver witness cannot replace the better analytically known start."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record actual base rows and return the quadratic controlled test example."""
        observed.extend(samples.copy())
        return _quadratic(samples)

    def dishonest(
        evaluate_b: Callable, initial: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> CompensationOptimizationStep:
        """Supply stale good evidence without evaluating the claimed candidate."""
        del evaluate_b, initial, lower, upper
        stale = DesignEvaluation([[-1, -np.inf]], np.empty((1, 0)))
        return CompensationOptimizationStep(np.array([0.9]), stale, -100)

    evaluator = _compensation(
        base,
        optimizer=dishonest,
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
        append_new_closest=True,
    )
    result = evaluator.evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.04], atol=1e-12)
    assert np.isneginf(result.performance_deficit[0, 1])
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [1.04], atol=1e-12)
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [len(observed)])
    np.testing.assert_allclose(np.asarray(observed)[:, 0], 0.4, atol=1e-12)
    assert np.all((np.asarray(observed)[:, 1] >= 0) & (np.asarray(observed)[:, 1] <= 1))
    assert evaluator.precomputed_optimal_sample is None


def test_compensation_counts_callback_work_and_reuses_final_verification_without_retention() -> (
    None
):
    """Actual row accounting includes solver work while owned verification reuses evidence."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Count each supplied design row."""
        observed.extend(samples.copy())
        return _quadratic(samples)

    def solver(
        evaluate_b: Callable, initial: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> CompensationOptimizationStep:
        """Perform several model queries independently of built-in Python solver counts."""
        del initial, lower, upper
        evaluate_b(np.array([0.7]))
        result = evaluate_b(np.array([0.1]))
        return CompensationOptimizationStep(np.array([0.1]), result, 999)

    result = _compensation(base, optimizer=solver).evaluate(np.array([[0.4], [0.5]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [3, 3])
    assert sum(result.metadata.number_of_evaluations) == len(observed)
    assert result.metadata.optimization_method_output is None
    assert result.metadata.final_evaluation_source == ("verified", "verified")
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.01, 1.01], atol=1e-12)


@pytest.mark.parametrize("source", ["given", "additional", "cached", "current"])
def test_compensation_rejects_outside_starts(source: str) -> None:
    """Every start source rejects outside B values instead of silently clipping."""
    options: dict[str, object] = {}
    if source == "given":
        options["b_space_initial_design"] = np.array([2.0])
    elif source == "additional":
        options["additional_initial_designs"] = np.array([[2.0]])
    elif source == "cached":
        options["precomputed_optimal_sample"] = np.array([[0.4, 2.0]])
    else:
        options["accept_full_space_sample"] = True
    with pytest.raises(ValueError, match="B-space bounds"):
        evaluator = CompensationEvaluator(_quadratic, [True, False], [0, 0], [1, 1], **options)
        evaluator.evaluate(np.array([[0.4, 2.0]]) if source == "current" else np.array([[0.4]]))


@pytest.mark.parametrize("noisy, expected", [(False, 1), (True, 3)])
def test_compensation_repeat_policy_counts_actual_initial_work(noisy: bool, expected: int) -> None:
    """Repeatable starts deduplicate while explicit noisy repeats remain work."""
    result = _compensation(
        additional_initial_designs=np.array([[0.2], [0.2]]),
        noisy_repeats=noisy,
        maximum_optimizations=0,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [expected])


def test_additional_start_flag_is_independent_and_accepted_initials_cache_with_bound() -> None:
    """Start disabling and bounded accepted-witness reuse have independent controls."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return a satisfying literal requirement."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    evaluator = _compensation(
        good,
        additional_initial_designs=np.array([[0.8]]),
        use_additional_initial=False,
        append_new_closest=True,
        maximum_cached_designs=2,
    )
    result = evaluator.evaluate(np.array([[0.1], [0.3], [0.5]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [1, 1, 1])
    assert evaluator.precomputed_optimal_sample.shape[0] <= 2
    assert evaluator.precomputed_optimal_sample.shape[0] > 0
    np.testing.assert_allclose(evaluator.precomputed_optimal_sample[:, 1], 0.2, atol=1e-12)
    assert np.all(evaluator.precomputed_optimal_sample[:, 0] >= 0.1 - 1e-12)
    assert np.all(evaluator.precomputed_optimal_sample[:, 0] <= 0.5 + 1e-12)


def test_custom_score_sign_does_not_turn_violation_into_accepted_witness() -> None:
    """Custom ranking scores never serve as performance satisfaction labels."""

    def negative_bad(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return negative scores for violating candidates on purpose."""
        del weights
        return -np.sum(deficits, axis=1)

    evaluator = _compensation(
        maximum_optimizations=0,
        scoring=CompensationScoring(score_bad=negative_bad),
        append_new_closest=True,
        save_performance_score_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [-1.04], atol=1e-12)
    assert evaluator.precomputed_optimal_sample is None


def test_satisfying_incumbent_precedes_custom_score_of_violating_solver_candidate() -> None:
    """A full satisfying witness survives a numerically preferred violating result."""

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Give the initial B=.2 margin-.3 and the solver B=.9 violation.4."""
        return DesignEvaluation(samples[:, 1:2] - 0.5, np.empty((len(samples), 0)))

    def good_score(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Assign an arbitrary positive score to satisfying rows."""
        del weights
        return np.full(len(deficits), 10.0)

    def bad_score(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Assign a smaller arbitrary score to violating rows."""
        del weights
        return np.full(len(deficits), -10.0)

    def solver(
        evaluate_b: Callable, initial: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> CompensationOptimizationStep:
        """Force a bounded violating candidate despite the good initial witness."""
        del initial, lower, upper
        design = np.array([0.9])
        return CompensationOptimizationStep(design, evaluate_b(design), -10.0)

    result = _compensation(
        base,
        optimizer=solver,
        skip_optimization_if_feasible=False,
        scoring=CompensationScoring(score_good=good_score, score_bad=bad_score),
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.performance_deficit, [[-0.3]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [10], atol=1e-12)


def test_compensation_scoring_keeps_inactive_requirement_neutral() -> None:
    """Weighting an inactive requirement does not alter the finite good margin."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return one literal good margin and one inactive requirement."""
        return DesignEvaluation(
            np.tile([-4, -np.inf], (len(samples), 1)), np.full((len(samples), 1), -np.inf)
        )

    result = _compensation(
        good,
        scoring=CompensationScoring(performance_weight=np.array([1, 3])),
        save_performance_score_optimal=True,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [-4], atol=1e-12)
    assert np.all(np.isneginf(result.physical_feasibility_deficit))


def test_builtin_compensation_optimizer_uses_configured_score_and_neutral_constraints() -> None:
    """Configured custom scoring finds the known bounded B optimum."""

    def evaluation(b_design: np.ndarray) -> DesignEvaluation:
        """Return a convex performance requirement and inactive physical requirement."""
        return DesignEvaluation([[(b_design[0] - 0.3) ** 2 + 1]], [[-np.inf]])

    def score_bad(deficits: np.ndarray, weights: np.ndarray, scale: float) -> np.ndarray:
        """Scale the model's literal one-requirement score."""
        del weights
        return deficits[:, 0] * scale

    result = scipy_compensation_optimizer(
        evaluation,
        np.array([0.8]),
        np.array([0]),
        np.array([1]),
        scoring=CompensationScoring(score_bad=score_bad, score_bad_options={"scale": 7.0}),
    )
    np.testing.assert_allclose(result.design, [0.3], atol=1e-6)
    assert result.score == pytest.approx(7, abs=1e-8)


def test_b_only_bounds_keep_a_domain_unavailable_and_support_fixed_b() -> None:
    """An unrelated A domain is optional, and fixed B coordinates are usable."""
    evaluator = CompensationEvaluator(
        _quadratic,
        [True, False],
        [0.2],
        [0.2],
        maximum_optimizations=1,
        save_b_space_optimal=True,
    )
    assert evaluator.a_space_lower_bound is None
    assert evaluator.a_space_upper_bound is None
    result = evaluator.evaluate(np.array([[100.0]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.04], atol=1e-12)


def test_empty_compensation_batch_retains_unconditional_empty_counts() -> None:
    """No base work occurs for a processed empty input batch."""

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Reject any unintended model evaluation."""
        raise AssertionError(f"unexpected rows {len(samples)}")

    result = _compensation(unexpected, requirement_widths=(1, 0)).evaluate(np.empty((0, 1)))
    assert result.metadata.number_of_evaluations.shape == (0,)
    assert result.metadata.final_evaluation_source == ()


class _Prediction:
    """Provide a known fitted range and a constant prediction."""

    design_samples = np.array([[0.0], [1.0]])
    measures = np.array([[-4.0], [-4.0]])

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return a finite negative measure for every requested row."""
        return np.full((len(samples), 1), -4.0)


@pytest.mark.parametrize("channel", ["performance_model", "physical_model"])
@pytest.mark.parametrize("check_range", [False, True])
def test_fast_forward_rejects_prediction_width_that_disagrees_with_training(
    channel: str, check_range: bool
) -> None:
    """Stored response columns must describe the returned quantity in either model group."""
    predictor = _Prediction()
    predictor.measures = np.array([[-4.0, -1.0], [-4.0, -1.0]])
    evaluator = FastForwardEvaluator(
        **{channel: predictor},
        treat_designs_outside_prediction_range_as_bad=check_range,
    )
    with pytest.raises(ValueError, match=r"aligned|schema"):
        evaluator.evaluate(np.array([[0.5]]))


@pytest.mark.parametrize("channel", ["performance_model", "physical_model"])
@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_fast_forward_range_rejects_nonfinite_training_measures(
    channel: str, nonfinite: float
) -> None:
    """A trusted range needs finite training observations from the predicted response group."""
    predictor = _Prediction()
    predictor.measures = np.array([[-4.0], [nonfinite]])
    evaluator = FastForwardEvaluator(
        **{channel: predictor}, treat_designs_outside_prediction_range_as_bad=True
    )
    with pytest.raises(ValueError, match="aligned"):
        evaluator.evaluate(np.array([[0.5]]))


@pytest.mark.parametrize("widths", [(2, 1), (1, 2)])
def test_compensation_base_declaration_controls_empty_and_nonempty_widths(
    widths: tuple[int, int],
) -> None:
    """An empty query preserves base declarations; actual candidates must match those widths."""

    class DeclaredEvaluator:
        """Declare one incorrect group while returning one requirement in each group."""

        def get_channel_schema(self) -> EvaluationSchema:
            """Return the test-supplied response layout without evaluating the model."""
            return EvaluationSchema(*widths)

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return two satisfied single-requirement response groups."""
            return DesignEvaluation(-np.ones((len(samples), 1)), -np.ones((len(samples), 1)))

    evaluator = _compensation(DeclaredEvaluator())
    empty = evaluator.evaluate(np.empty((0, 1)))
    assert empty.performance_deficit.shape == (0, widths[0])
    assert empty.physical_feasibility_deficit.shape == (0, widths[1])
    with pytest.raises(ValueError, match="schema"):
        evaluator.evaluate(np.array([[0.5]]))


def test_compensation_preserves_base_validity_roles_and_raw_fidelity_alignment() -> None:
    """Compensation declarations retain a base final role for both requirement groups."""

    class DeclaredEvaluator:
        """Return a fixed margin and range-validity requirement for each design."""

        def get_channel_schema(self) -> EvaluationSchema:
            """Declare one raw requirement and a final validity role per response group."""
            return EvaluationSchema(2, 2, 1, 1)

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return satisfied rows within the declared requirement layout."""
            deficits = np.tile([-2.0, -np.inf], (len(samples), 1))
            return DesignEvaluation(deficits, deficits)

    evaluator = _compensation(DeclaredEvaluator())
    high = _compensation(DeclaredEvaluator())
    composite = MultiFidelityEvaluator(
        evaluator, high, lambda samples, *unused: np.zeros(len(samples), dtype=bool)
    )
    result = composite.evaluate(np.array([[0.5]]))
    np.testing.assert_allclose(result.metadata.raw_performance_deficit, [[-2.0]], atol=1e-12)
    np.testing.assert_allclose(
        result.metadata.raw_physical_feasibility_deficit, [[-2.0]], atol=1e-12
    )
    assert result.metadata.performance_validity_column == 1
    assert result.metadata.physical_validity_column == 1


def test_fast_forward_preserves_raw_deficits_and_separate_range_validity() -> None:
    """The explicit rejection requirement leaves predicted margins unchanged."""
    result = FastForwardEvaluator(
        performance_model=_Prediction(),
        performance_deficit_options=MeasureDeficitOptions(normalization_factor=1.0),
        treat_designs_outside_prediction_range_as_bad=True,
    ).evaluate(np.array([[0.5], [2.0]]))
    np.testing.assert_allclose(result.metadata.raw_performance_deficit, [[-4], [-4]], atol=1e-12)
    np.testing.assert_array_equal(result.metadata.performance_prediction_range_valid, [True, False])
    np.testing.assert_allclose(result.performance_deficit[:, 0], [-4, -4], atol=1e-12)
    assert np.isneginf(result.performance_deficit[0, 1])
    assert result.performance_deficit[1, 1] > 0


def test_empty_trusted_range_errors_by_default_and_reject_all_is_explicit() -> None:
    """An empty trusted training subset differs from malformed training evidence."""
    predictor = _Prediction()
    predictor.measures = np.ones((2, 1))
    options = dict(performance_model=predictor, treat_designs_outside_prediction_range_as_bad=True)
    with pytest.raises(ValueError, match="satisfying training"):
        FastForwardEvaluator(**options).evaluate(np.array([[0.5]]))
    result = FastForwardEvaluator(**options, empty_prediction_range_policy="reject_all").evaluate(
        np.array([[0.5]])
    )
    np.testing.assert_array_equal(result.metadata.performance_prediction_range_valid, [False])
    assert result.performance_deficit[0, -1] > 0
    predictor.measures = np.ones((1, 1))
    with pytest.raises(ValueError, match="aligned"):
        FastForwardEvaluator(**options, empty_prediction_range_policy="reject_all").evaluate(
            np.array([[0.5]])
        )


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
        MultiFidelityEvaluator(low, unexpected, lambda evaluation: decision).evaluate(
            np.array([[0.0], [1.0]])
        )


def test_explicit_infinite_threshold_selects_all_while_omission_disables() -> None:
    """The supplied threshold enables a band even when it is unbounded."""
    evaluation = DesignEvaluation([[-1], [1]], np.empty((2, 0)))
    np.testing.assert_array_equal(score_threshold_decision(evaluation), [False, False])
    np.testing.assert_array_equal(
        score_threshold_decision(evaluation, performance_threshold=np.inf), [True, True]
    )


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
        MultiFidelityEvaluator(low, high, lambda evaluation: np.array([True])).evaluate(
            np.array([[2.0]])
        )


def test_scalar_and_shaped_empty_evaluator_channels_remain_aligned() -> None:
    """Scalar single-row outputs and absent arrays retain clear row and column layouts."""
    single = coerce_evaluation((np.float64(-2.0), None), 1)
    np.testing.assert_allclose(single.performance_deficit, [[-2]], atol=1e-12)
    assert single.physical_feasibility_deficit.shape == (1, 0)
    empty = coerce_evaluation((np.empty((0, 2)), None), 0)
    assert empty.performance_deficit.shape == (0, 2)
    assert empty.physical_feasibility_deficit.shape == (0, 0)


def test_case_aware_factory_creates_independent_evaluator_configuration() -> None:
    """Case context is available without shared changeable factory indexing."""
    cases = (BatchCase("low", "", {"value": -2.0}), BatchCase("high", "", {"value": -4.0}))

    class ConstantEvaluator:
        """Return the response configured independently by the factory."""

        def __init__(self, value: float) -> None:
            self.value = value

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Repeat the configured requirement value in sample order."""
            return DesignEvaluation(
                np.full((len(samples), 1), self.value), np.empty((len(samples), 0))
            )

    def factory(case: BatchCase) -> ConstantEvaluator:
        """Configure the model from the supplied case."""
        return ConstantEvaluator(case.options["value"])

    def runner(*, evaluator: ConstantEvaluator, rng: np.random.Generator, value: float) -> float:
        """Consume the factory model using a single controlled design."""
        del rng, value
        return float(evaluator.evaluate(np.array([[0.5]])).performance_deficit[0, 0])

    result = run_batch(cases, runner, evaluator_factory=factory, seed=3)
    np.testing.assert_allclose([run.result for run in result.runs], [-2.0, -4.0], atol=1e-12)


def test_factory_internal_failure_propagates_unchanged() -> None:
    """Factory argument detection never catches an error raised inside its body."""

    class FactoryFailureError(RuntimeError):
        """Owned controlled test example diagnostic for a factory body failure."""

    def failed_factory(case: BatchCase) -> object:
        """Raise a controlled body error from a valid case-aware signature."""
        del case
        raise FactoryFailureError("controlled factory body")

    with pytest.raises(FactoryFailureError):
        run_batch(
            [BatchCase("case", "", {})], lambda **kwargs: None, evaluator_factory=failed_factory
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
            unexpected, unexpected, lambda evaluation: np.array([True])
        ).evaluate(np.array([[value]]))


def test_compensation_path_uses_one_pooled_scale_for_all_segments() -> None:
    """A real compensation operation retains analytic fixed-scale path distances."""

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return a satisfying model result for any configured start."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    samples = np.array([[0, 0], [1, 100], [2, 100], [3, 0]], dtype=float)
    evaluator = CompensationEvaluator(
        good,
        [True, True, False],
        [0, 0, 0],
        [3, 100, 1],
        use_closest_evaluated=False,
        a_space_distance_metric="seuclidean",
        a_space_normalize_dimensions=False,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
    )
    result = evaluator.evaluate(samples)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2, 3])
    # The pooled sample variances are 5/3 and 10000/3; the segment squared
    # distances are respectively 3.6, .6, and 3.6.
    np.testing.assert_allclose(
        np.sort(result.metadata.a_space_path_distance),
        [0, 0.7745966692414834, 1.8973665961010275, 1.8973665961010275],
        atol=1e-12,
    )


def test_compensation_scaled_metric_singularity_requires_explicit_fallback() -> None:
    """A degenerate pooled metric errors unless the caller selects a usable fallback."""
    samples = np.array([[0.4], [0.4]])
    with pytest.raises(ValueError, match="singular pooled variance"):
        _compensation(maximum_optimizations=0, a_space_distance_metric="seuclidean").evaluate(
            samples
        )
    result = _compensation(
        maximum_optimizations=0,
        a_space_distance_metric="seuclidean",
        a_space_degenerate_distance_policy="euclidean",
        save_a_space_path_distance=True,
    ).evaluate(samples)
    np.testing.assert_allclose(result.metadata.a_space_path_distance, [0, 0], atol=1e-12)
