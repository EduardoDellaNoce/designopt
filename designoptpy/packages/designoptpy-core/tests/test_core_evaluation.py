# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check requirement deficits, labels, scores, policies, and evaluator results."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core import (
    CallableMapping,
    DeficitConversionPolicy,
    DeficitScoringPolicy,
    DesignEvaluation,
    DesignEvaluator,
    MappingResult,
    RequirementSpace,
    coerce_evaluation,
    deficit_labels,
    deficit_to_label_score,
    finite_solver_residuals,
    measure_normalization_factor,
    measure_to_deficit,
    requirement_space_labels,
)
from designoptpy.core.arrays import FloatArray


def test_normalization_factor_falls_back_from_limit_to_range_to_mean() -> None:
    """The normalization factor falls back from the upper limit to the range to the mean."""
    measure = np.array([[2.0, 4.0, 2.0], [4.0, 8.0, 2.0]])
    factor = measure_normalization_factor(
        measure,
        [-np.inf, -np.inf, -np.inf],
        [10.0, 0.0, np.inf],
        normalize_with_measure=True,
    )
    # The first upper limit gives 10. The zero second limit falls back to range 8 - 4.
    # The third column has no finite limit or positive range, so its mean gives 2.
    assert_allclose(factor, [10.0, 4.0, 2.0])


def test_observed_scales_ignore_infinite_signals() -> None:
    """Observed normalization scales ignore infinite signals."""
    factors = measure_normalization_factor(
        [[1.0, -np.inf], [5.0, np.inf], [np.inf, -np.inf]],
        upper_limit=np.inf,
        normalize_with_measure=True,
    )
    # The finite values 1 and 5 give the range 4; an all-infinite column gets unit scale.
    assert_allclose(factors, [4.0, 1.0], atol=1e-12)


def test_measure_to_deficit_applies_asymmetric_weights() -> None:
    """Deficit conversion weights lower and upper violations separately and keeps the larger."""
    deficit, factor = measure_to_deficit(
        [[-1.0, 3.0], [2.0, 1.0]],
        [0.0, 0.0],
        [1.0, 2.0],
        [1.0, 2.0],
        weight_lower_limit=[2.0, 3.0],
        weight_upper_limit=[4.0, 5.0],
    )
    assert_allclose(factor, [1.0, 2.0])
    # The second row uses the upper-limit weight because -0.1 is its largest
    # weighted deficit and therefore its less-satisfied limit.
    assert_allclose(deficit, [[2.0, 2.5], [4.0, -0.1]])


def test_normalized_difference_is_returned_and_absent_limit_is_preserved() -> None:
    """Deficit conversion returns the normalized difference and -inf for an absent limit."""
    deficits, _ = measure_to_deficit(
        [[3.0, 2.0]], upper_limit=[1.0, np.inf], normalization_factor=[1.0, 1.0]
    )
    # (3 - 1) / 1 = 2.
    assert_allclose(deficits[:, 0], [2.0], rtol=1e-12)
    assert np.isneginf(deficits[:, 1]).all()


def test_signed_responses_obey_upper_and_lower_limits() -> None:
    """Signed infinite measures give the correct signal against upper and lower limits."""
    deficit, _ = measure_to_deficit([[-np.inf], [np.inf], [0.0]], upper_limit=1.0)
    assert np.isneginf(deficit[0, 0])
    assert np.isposinf(deficit[1, 0])
    assert_allclose(deficit[2], [-1.0], atol=1e-12)
    lower_deficit, _ = measure_to_deficit([[-np.inf]], lower_limit=0.0, upper_limit=np.inf)
    assert np.isposinf(lower_deficit[0, 0])


def test_inactive_bounds_never_subtract_matching_infinities() -> None:
    """An absent bound gives -inf for infinite measures without subtracting infinities."""
    # The invalid-operation trap makes an accidental inf - inf observable.
    with np.errstate(invalid="raise"):
        deficits, factors = measure_to_deficit(
            [[-np.inf, np.inf]], upper_limit=np.inf, normalization_factor=1.0
        )
    assert np.isneginf(deficits).all()
    assert_allclose(factors, [1.0, 1.0], atol=1e-12)


def test_reject_positive_infinity_rejects_infinite_measures_whatever_the_limits() -> None:
    """With ``reject_positive_infinity``, +inf rejects a design under any limits."""
    measure = [[np.inf, 1.0], [1.0, np.inf], [1.0, 1.0]]
    # Column 0 has only a lower limit; column 1 has no active limit.
    lower, upper = [0.0, np.nan], np.nan
    default_deficit, _ = measure_to_deficit(measure, lower, upper)
    assert np.isneginf(default_deficit[0, 0]) and np.isneginf(default_deficit[1, 1])
    deficit, _ = measure_to_deficit(measure, lower, upper, reject_positive_infinity=True)
    policy = DeficitConversionPolicy(lower, upper, reject_positive_infinity=True)
    assert_array_equal(policy.convert(measure)[0], deficit)
    assert np.isposinf(deficit[0, 0]) and np.isposinf(deficit[1, 1])
    assert_allclose(deficit[2], default_deficit[2], atol=1e-12)
    label, score = deficit_to_label_score(deficit)
    assert_array_equal(label, [False, False, True])
    assert np.isposinf(score[:2]).all()
    evaluation = DesignEvaluation(deficit, np.empty((3, 0)))
    assert_array_equal(evaluation.model_rejected, [True, True, False])


def test_empty_measure_batches_preserve_width_and_validate_metadata() -> None:
    """Empty measure batches keep their width and still validate limits and weights."""
    measure = np.empty((0, 3))
    deficit, factor = measure_to_deficit(
        measure,
        [-np.inf, -2.0, 0.0],
        [2.0, np.inf, 0.0],
        normalize_with_measure=True,
    )
    assert deficit.shape == (0, 3)
    # Without observations, the finite nonzero bounds give 2 and 2; the third column gets 1.
    assert_allclose(factor, [2.0, 2.0, 1.0])
    assert_allclose(
        measure_normalization_factor(
            measure,
            [-np.inf, -np.inf, -np.inf],
            [np.inf, np.inf, np.inf],
            normalize_with_measure=True,
        ),
        np.ones(3),
    )
    with pytest.raises(ValueError, match="must not exceed"):
        measure_to_deficit(measure, [0.0, 2.0, 0.0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="weights"):
        measure_to_deficit(measure, weight=[1.0, 0.0, 1.0])


@pytest.mark.parametrize("shape", [(0, 2), (3, 0)])
def test_empty_outputs_preserve_declared_dimensions(shape: tuple[int, int]) -> None:
    """Empty outputs keep their declared shape, and rows without requirements are satisfied."""
    deficits, factors = measure_to_deficit(np.empty(shape))
    assert deficits.shape == shape
    assert factors.shape == (shape[1],)
    assert finite_solver_residuals(deficits).shape == shape
    labels, scores = deficit_to_label_score(deficits)
    assert labels.shape == (shape[0],)
    if shape[1] == 0:
        assert labels.all()
        # Zero requirements give no violation, so each row gets the satisfying sentinel -1.
        assert_allclose(scores, [-1.0, -1.0, -1.0], atol=1e-12)


def test_deficit_scores_and_unbounded_entries() -> None:
    """Deficit scores use the geometric margin and the violation norm and skip inactive markers."""
    label, score = deficit_to_label_score([[-0.5, -0.25], [3.0, -np.inf], [0.0, -1.0]], [1.0, 1.0])
    assert_array_equal(label, [True, False, True])
    # Row 0: -sqrt(0.5 * 0.25). Row 1: the norm of the violation 3. Row 2: zero margin.
    assert_allclose(score, [-np.sqrt(0.125), 3.0, 0.0])


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_violation_norm_keeps_representable_extreme_magnitudes(scale: float) -> None:
    """The violation norm neither underflows nor overflows at extreme representable magnitudes."""
    labels, scores = deficit_to_label_score([[scale, scale, -np.inf]])
    assert not labels[0]
    assert_allclose(scores, [np.sqrt(2.0) * scale], rtol=2e-14, atol=0.0)
    assert scores[0] > 0.0


@pytest.mark.parametrize("weights", [[1.0, 1.0], [1e308, 1e308], [1e-200, 1e-200]])
def test_geometric_score_is_invariant_to_common_weight_scale(weights: list[float]) -> None:
    """The geometric satisfying score does not change under a common weight scale."""
    _, scores = deficit_to_label_score([[-4.0, -4.0]], weights)
    # Normalized exponents sum to one, so equal margins of 4 give -4 for any common weight.
    assert_allclose(scores, [-4.0], rtol=2e-14)


def test_geometric_score_balances_large_and_small_margins() -> None:
    """The geometric score balances the margins 1e200 and 1e-200 to 1 without overflow."""
    _, scores = deficit_to_label_score([[-1e200, -1e-200]])
    assert_allclose(scores, [-1.0], rtol=2e-14)


def test_inactive_requirement_weights_are_neutral() -> None:
    """The weight of an inactive requirement does not change the geometric score."""
    _, scores = deficit_to_label_score([[-4.0, -np.inf]], [1e-308, 1e308])
    assert_allclose(scores, [-4.0], rtol=2e-14)


def test_active_zero_margin_sets_geometric_score_to_zero() -> None:
    """An active zero margin makes the geometric score zero for any weight ratio."""
    labels, scores = deficit_to_label_score([[0.0, -4.0]], [1e-308, 1e308])
    assert labels[0]
    assert_allclose(scores, [0.0], rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("mode", [None, "worst-case"])
@pytest.mark.parametrize("deficits", [np.full((2, 2), -np.inf), np.empty((2, 0))])
def test_all_inactive_built_in_modes_use_satisfying_sentinel(
    mode: str | None, deficits: np.ndarray
) -> None:
    """Built-in good-score modes give rows without active requirements the sentinel -1."""
    labels, scores = deficit_to_label_score(deficits, score_good=mode)
    assert np.all(labels)
    assert_allclose(scores, [-1.0, -1.0], rtol=1e-12, atol=1e-12)


def test_custom_good_score_can_omit_inactive_requirement_markers() -> None:
    """A custom good scorer receives inactive requirements as NaN markers it can ignore."""

    def score_good(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Sum the weighted margins and ignore the NaN inactive markers."""
        return np.nansum(deficits * weights, axis=1)

    labels, scores = deficit_to_label_score([[-2.0, -np.inf]], [3.0, 100.0], score_good=score_good)
    assert labels[0]
    # 3 * -2 = -6.
    assert_allclose(scores, [-6.0], rtol=1e-12, atol=1e-12)


def test_rejected_rows_skip_custom_bad_scorer() -> None:
    """Rejected rows bypass a custom bad scorer and keep the score +inf."""

    def score_bad(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Fail on nonfinite input and return weighted violation sums plus four."""
        # A rejected +inf row that reaches this scorer fails the test.
        assert np.isfinite(deficits).all()
        return np.sum(deficits * weights, axis=1) + 4.0

    labels, scores = deficit_to_label_score([[np.inf, 2.0], [3.0, -np.inf]], score_bad=score_bad)
    assert_array_equal(labels, [False, False])
    assert np.isposinf(scores[0])
    # 3 + 4 = 7.
    assert_allclose(scores[1:], [7.0], atol=1e-12)


def test_deficit_score_callbacks_receive_positional_and_keyword_options() -> None:
    """Custom scorers receive their row subsets and their positional and keyword options."""
    calls: dict[str, tuple[np.ndarray, float]] = {}

    def good(deficits: np.ndarray, weights: np.ndarray, *, offset: float) -> np.ndarray:
        """Record the inputs and return the weighted sums plus ``offset``."""
        calls["good"] = (deficits.copy(), offset)
        return np.sum(deficits * weights, axis=1) + offset

    def bad(deficits: np.ndarray, weights: np.ndarray, multiplier: float) -> np.ndarray:
        """Record the inputs and return ``multiplier`` times the weighted sums."""
        calls["bad"] = (deficits.copy(), multiplier)
        return multiplier * np.sum(deficits * weights, axis=1)

    labels, scores = deficit_to_label_score(
        [[-1.0, -2.0], [3.0, -1.0]],
        [1.0, 2.0],
        score_good=good,
        score_good_options={"offset": 0.5},
        score_bad=bad,
        score_bad_options=(2.0,),
    )
    assert_array_equal(labels, [True, False])
    # Good row: 1 * -1 + 2 * -2 + 0.5 = -4.5. Bad row: 2 * (1 * 3 + 2 * 0) = 6.
    assert_allclose(scores, [-4.5, 6.0])
    assert_allclose(calls["good"][0], [[-1.0, -2.0]])
    # The bad scorer receives only violations, so the satisfied -1 becomes 0.
    assert_allclose(calls["bad"][0], [[3.0, 0.0]])
    assert_allclose(calls["good"][1], 0.5, rtol=1e-12, atol=1e-12)
    assert_allclose(calls["bad"][1], 2.0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("score_good", [None, "geometric-mean", "worst-case"])
def test_options_for_a_built_in_scorer_are_rejected(score_good: str | None) -> None:
    """Options given with a built-in or default scorer raise instead of being ignored."""
    with pytest.raises(ValueError, match="score_good_options"):
        deficit_to_label_score([[-1.0]], score_good=score_good, score_good_options={"typo": 8})


def test_complex_custom_score_is_rejected_before_float_conversion() -> None:
    """A complex custom score fails before float conversion drops the imaginary part."""
    with pytest.raises(ValueError, match="custom score"):
        deficit_to_label_score([[-1.0]], score_good=lambda deficits, weights: np.array([1j]))


@pytest.mark.parametrize("deficits", [np.empty((0, 1)), [[-1.0]], [[1.0]]])
@pytest.mark.parametrize("branch", ["good", "bad"])
def test_scoring_configuration_is_validated_independently_of_data_branch(
    deficits: np.ndarray | list[list[float]], branch: str
) -> None:
    """Invalid scoring names and options fail even when their branch receives no rows."""
    with pytest.raises(ValueError, match=f"score_{branch}"):
        deficit_to_label_score(deficits, **{f"score_{branch}": "invalid"})
    with pytest.raises(TypeError, match=f"score_{branch}_options"):
        deficit_to_label_score(deficits, **{f"score_{branch}_options": "invalid"})


@pytest.mark.parametrize(
    ("space", "expected_acceptable", "expected_useful"),
    [
        (RequirementSpace.OMEGA_0, [True, True, False, False], [True, True, True, True]),
        (RequirementSpace.OMEGA_1, [True, False, False, False], [True, True, True, True]),
        (RequirementSpace.OMEGA_2, [True, True, False, False], [True, False, True, False]),
        (RequirementSpace.OMEGA_3, [True, True, False, True], [True, False, True, False]),
    ],
)
def test_requirement_spaces_follow_their_good_and_feasible_truth_tables(
    space: RequirementSpace, expected_acceptable: list[bool], expected_useful: list[bool]
) -> None:
    """Each requirement space follows its truth table of good and physically feasible designs."""
    # The four columns are (good, feasible) = (T, T), (T, F), (F, T), and (F, F).
    good = np.array([True, True, False, False])
    feasible = np.array([True, False, True, False])
    acceptable, useful = requirement_space_labels(space, good, feasible)
    assert_array_equal(acceptable, expected_acceptable)
    assert_array_equal(useful, expected_useful)


@pytest.mark.parametrize(
    ("lower_limit", "upper_limit"),
    [(np.inf, np.nan), (np.nan, -np.inf)],
    ids=["lower-limit-plus-infinity", "upper-limit-minus-infinity"],
)
def test_restrictive_infinite_limit_is_a_configuration_error(
    lower_limit: float, upper_limit: float
) -> None:
    """A lower limit of +inf or an upper limit of -inf is a configuration error."""
    with pytest.raises(ValueError, match="admits no measure"):
        measure_to_deficit([[1.0], [5.0]], lower_limit=lower_limit, upper_limit=upper_limit)


def test_conversion_policy_keeps_its_settings_after_caller_array_writes() -> None:
    """A conversion policy keeps its weights after the caller writes into the source array."""
    weights = np.array([2.0, 2.0])
    policy = DeficitConversionPolicy(upper_limit=0.0, normalization_factor=1.0, weight=weights)
    weights[0] = -1.0
    # The measure 1 violates the upper limit 0 by 1, and the weight 2 gives the deficit 2.
    deficit, _ = policy.convert([[1.0, 1.0]])
    assert_allclose(deficit, [[2.0, 2.0]], rtol=1e-12)


def test_finite_solver_residuals_preserve_sign_and_weighted_magnitude() -> None:
    """Finite solver residuals keep sign and weighted magnitude and leave the input unchanged."""
    raw = np.array([[-np.inf, np.inf, -0.5]])
    residuals = finite_solver_residuals(raw, [2.0, 0.5, 4.0])
    # Infinities become -1 and +1 before weighting: -1 * 2, 1 * 0.5, and -0.5 * 4.
    assert_allclose(residuals, [[-2.0, 0.5, -2.0]], atol=1e-12)
    assert np.isneginf(raw[0, 0])
    assert np.isposinf(raw[0, 1])


@pytest.mark.parametrize(
    ("operation", "token"),
    [
        (
            # 1e308 - (-1e308) overflows before the division by 1e308 would give 2.
            lambda: measure_to_deficit([[1e308]], upper_limit=-1e308, normalization_factor=1e308),
            "representable",
        ),
        (lambda: deficit_to_label_score([[np.finfo(float).max, np.finfo(float).max]]), "nonfinite"),
        (lambda: finite_solver_residuals([[np.finfo(float).max]], 2.0), "representable"),
    ],
    ids=["deficit-difference", "violation-norm", "weighted-residual"],
)
def test_finite_input_overflow_is_diagnostic(
    operation: Callable[[], np.ndarray | tuple[np.ndarray, np.ndarray]], token: str
) -> None:
    """Arithmetic overflow from finite inputs raises a diagnostic error."""
    with pytest.raises(ValueError, match=token):
        operation()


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
def test_nan_remains_malformed_response_data(
    operation: Callable[
        [], MappingResult | DesignEvaluation | np.ndarray | tuple[np.ndarray, np.ndarray]
    ],
) -> None:
    """Each public conversion boundary rejects NaN as malformed response data."""
    with pytest.raises(ValueError, match="NaN"):
        operation()


def test_model_rejection_combines_both_deficit_groups() -> None:
    """+inf in either deficit group marks model rejection; a finite violation does not."""
    result = DesignEvaluation([[-1.0], [np.inf], [1.0]], [[np.inf], [-np.inf], [-1.0]])
    assert_array_equal(result.model_rejected, [True, True, False])
    assert result.metadata is None


def test_evaluation_snapshot_retains_explicitly_borrowed_metadata() -> None:
    """Evaluation records snapshot deficits and keep borrowed metadata by identity."""
    deficits = np.array([[-2.0, -np.inf]])
    metadata = {"notes": ["initial"]}
    evaluation = DesignEvaluation(deficits, np.empty((1, 0)), metadata)
    deficits[0, 0] = 8.0
    metadata["notes"].append("later")
    assert_allclose(evaluation.performance_deficit, [[-2.0, -np.inf]], atol=1e-12)
    assert evaluation.metadata is metadata
    restored = pickle.loads(pickle.dumps(evaluation))
    with pytest.raises(ValueError):
        restored.performance_deficit[0, 0] = 9.0


def test_scoring_policy_changes_ranking_without_changing_satisfaction() -> None:
    """A scoring policy changes the violation ranking but not the satisfaction labels."""
    deficits = [[4.0, 0.0], [3.0, 3.0], [-1.0, -1.0]]
    default_labels, default_score = DeficitScoringPolicy().score(deficits)
    labels, score = DeficitScoringPolicy(score_bad="worst-case").score(deficits)
    assert_array_equal(labels, [False, False, True])
    assert_array_equal(labels, default_labels)
    # The default norms are 4 and 3 * sqrt(2); the worst-case scores are 4 and 3.
    assert default_score[0] < default_score[1]
    assert score[0] > score[1]
    assert_allclose(score, [4.0, 3.0, -1.0], rtol=1e-12)


def test_weighted_worst_case_satisfying_score_follows_the_deficit_sign_rule() -> None:
    """Worst-case scoring divides margins by their weight and multiplies violations by it."""
    labels, score = deficit_to_label_score(
        [[-0.5, -1.0], [3.0, -1.0]], [2.0, 1.0], score_good="worst-case", score_bad="worst-case"
    )
    assert_array_equal(labels, [True, False])
    # max(-0.5 / 2, -1 / 1) = -0.25 and max(3 * 2, -1 / 1) = 6.
    assert_allclose(score, [-0.25, 6.0], rtol=1e-12)


def test_conversion_policy_reuses_reference_factors_and_snapshots_weights() -> None:
    """Reused reference factors and policy weights survive caller edits."""
    weights = np.array([2.0])
    policy = DeficitConversionPolicy(normalize_with_measure=True, weight=weights)
    _, factors = policy.convert([[2.0], [4.0]])
    weights[0] = 9.0
    fixed = DeficitConversionPolicy(normalization_factor=factors, weight=policy.weight)
    deficit, reused = fixed.convert([[3.0]])
    # The zero default upper limit falls back to the range 4 - 2 = 2: (3 - 0) / 2 * 2 = 3.
    assert_allclose(deficit, [[3.0]], rtol=1e-12)
    assert_allclose(reused, [2.0], rtol=1e-12)


@pytest.mark.parametrize(
    ("operation", "token"),
    [
        (lambda: DeficitConversionPolicy(normalization_factor=-1.0), "normalization_factor"),
        (lambda: DeficitConversionPolicy(lower_limit=2.0, upper_limit=1.0), "lower"),
        (lambda: DeficitConversionPolicy(lower_limit=np.inf), "admits no measure"),
        (lambda: DeficitScoringPolicy(deficit_weight=-1.0), "deficit_weight"),
        (lambda: deficit_to_label_score(np.empty((0, 0)), -1.0), "deficit_weight"),
    ],
)
def test_policy_invalid_domains_are_rejected_before_an_empty_batch(
    operation: Callable[
        [], DeficitConversionPolicy | DeficitScoringPolicy | tuple[np.ndarray, np.ndarray]
    ],
    token: str,
) -> None:
    """Invalid policy settings fail independently of the data, also for an empty batch."""
    with pytest.raises(ValueError, match=token):
        operation()


@pytest.mark.parametrize(
    "value",
    [
        ([[-1.0], [2.0]], [[3.0], [-4.0]], None),
        SimpleNamespace(
            performance_deficit=[[-1.0], [2.0]],
            physical_feasibility_deficit=[[3.0], [-4.0]],
            metadata=None,
        ),
    ],
    ids=["tuple", "object"],
)
def test_evaluation_tuple_and_object_forms_keep_both_deficit_groups(
    value: tuple[list[list[float]], list[list[float]], None] | SimpleNamespace,
) -> None:
    """Tuple and object evaluations keep both deficit groups without swapping them."""
    evaluation = coerce_evaluation(value, 2)
    assert_allclose(evaluation.performance_deficit, [[-1.0], [2.0]], atol=1e-12)
    assert_allclose(evaluation.physical_feasibility_deficit, [[3.0], [-4.0]], atol=1e-12)


def test_scalar_and_shaped_empty_evaluator_outputs_remain_aligned() -> None:
    """Scalar and empty evaluator outputs keep their known row and column shapes."""
    single = coerce_evaluation((np.float64(-2.0), None), 1)
    assert_allclose(single.performance_deficit, [[-2.0]], atol=1e-12)
    assert single.physical_feasibility_deficit.shape == (1, 0)
    empty = coerce_evaluation((np.empty((0, 2)), None), 0)
    assert empty.performance_deficit.shape == (0, 2)
    assert empty.physical_feasibility_deficit.shape == (0, 0)


@pytest.mark.parametrize("n_sample", [0, 1, 3])
def test_empty_evaluation_group_has_no_requirements(n_sample: int) -> None:
    """An empty deficit group has no requirements and keeps the design count."""
    evaluation = coerce_evaluation(([], np.ones((n_sample, 1))), n_sample)
    assert evaluation.performance_deficit.shape == (n_sample, 0)
    assert evaluation.physical_feasibility_deficit.shape == (n_sample, 1)


@pytest.mark.parametrize(
    "value",
    [np.zeros((2, 1)), [[0.0], [0.0]], MappingResult(np.zeros((2, 1)))],
    ids=["array", "list", "measures"],
)
def test_evaluation_rejects_values_that_do_not_name_deficit_groups(
    value: np.ndarray | list[list[float]] | MappingResult,
) -> None:
    """Evaluation coercion rejects arrays, lists, and measures that do not name deficit groups."""
    with pytest.raises(TypeError, match="performance_deficit"):
        coerce_evaluation(value, 2)


@pytest.mark.parametrize(
    "fields",
    [
        {"performance_deficits": [[0.0]], "physical_feasibility_deficit": [[0.0]]},
        {"performance_deficit": [[0.0]], "physical_feasibility_deficits": [[0.0]]},
        {"performance_deficit": [[0.0]], "feasibility_deficit": [[0.0]]},
        {"performance_deficit": [[0.0]], "physical_feasibility_deficit": [[0.0]], "output": 1},
        {
            "performance_deficit": [[0.0]],
            "physical_feasibility_deficit": [[0.0]],
            "evaluation_output": 1,
        },
    ],
    ids=[
        "performance_deficits",
        "physical_feasibility_deficits",
        "feasibility_deficit",
        "output",
        "evaluation_output",
    ],
)
def test_evaluation_object_with_other_attribute_names_is_rejected(
    fields: dict[str, list[list[float]] | int],
) -> None:
    """Evaluation objects with missing or misspelled required attributes are rejected."""
    with pytest.raises(TypeError, match="metadata"):
        coerce_evaluation(SimpleNamespace(**fields), 1)


def test_design_evaluator_protocol_is_checked_at_run_time() -> None:
    """The design evaluator protocol is checked structurally at run time."""

    class Evaluator:
        """Expose the method required by the runtime-checkable evaluator protocol."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return the first sample column as the performance deficit."""
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    assert isinstance(Evaluator(), DesignEvaluator)
    assert not isinstance(object(), DesignEvaluator)


def test_scoring_rule_names_follow_the_choice_name_rule_and_their_group() -> None:
    """Scoring rule names follow the choice-name rule and select only rules of their group."""
    deficits = [[-1.0, -4.0], [3.0, 4.0]]
    _, default = deficit_to_label_score(deficits)
    _, named = deficit_to_label_score(
        deficits, score_good="geometric-mean", score_bad="euclidean-norm"
    )
    assert_array_equal(named, default)
    for scorer in ("score_good", "score_bad"):
        assert_array_equal(
            deficit_to_label_score(deficits, **{scorer: "WORST_CASE"})[1],
            deficit_to_label_score(deficits, **{scorer: "worst-case"})[1],
        )
        for name in ("max", "worst case"):
            with pytest.raises(ValueError, match=scorer):
                deficit_to_label_score(deficits, **{scorer: name})
    with pytest.raises(ValueError, match="score_good"):
        deficit_to_label_score(deficits, score_good="euclidean-norm")
    with pytest.raises(ValueError, match="score_bad"):
        deficit_to_label_score(deficits, score_bad="geometric-mean")


def test_label_only_deficits_match_the_scored_labels_and_reject_nan() -> None:
    """Label-only deficits match the scored labels and reject NaN."""
    deficits = np.array(
        [[-1.0, 0.0], [-np.inf, -2.0], [0.5, -1.0], [np.inf, -1.0], [-np.inf, -np.inf]]
    )
    np.testing.assert_array_equal(deficit_labels(deficits), [True, True, False, False, True])
    np.testing.assert_array_equal(deficit_labels(deficits), deficit_to_label_score(deficits)[0])
    np.testing.assert_array_equal(deficit_labels(np.empty((3, 0))), [True, True, True])
    with pytest.raises(ValueError, match="NaN"):
        deficit_labels([[np.nan, -1.0]])
