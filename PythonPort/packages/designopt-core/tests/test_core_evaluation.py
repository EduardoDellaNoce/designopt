"""Check requirement deficits, labels, scores, policies, and evaluator results.

A deficit is a normalized requirement violation: nonpositive values satisfy a requirement.
Negative infinity marks an inactive requirement, positive infinity marks explicit model
rejection, and NaN is malformed data.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import (
    CallableMapping,
    DeficitConversionPolicy,
    DeficitScoringPolicy,
    DesignEvaluation,
    DesignEvaluator,
    MappingResult,
    RequirementSpace,
    coerce_evaluation,
    deficit_to_label_score,
    finite_solver_residuals,
    measure_normalization_factor,
    measure_to_deficit,
    requirement_space_labels,
)
from designopt.core.arrays import FloatArray


def test_normalization_factor_falls_back_from_limit_to_range_to_mean() -> None:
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
    """The finite observations 1 and 5 have range 4; an all-infinite column uses unit scale."""
    factors = measure_normalization_factor(
        [[1.0, -np.inf], [5.0, np.inf], [np.inf, -np.inf]],
        upper_limit=np.inf,
        normalize_with_measure=True,
    )
    assert_allclose(factors, [4.0, 1.0], atol=1e-12)


def test_measure_to_deficit_applies_asymmetric_weights() -> None:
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
    """The violation (3 - 1) / 1 is two; an absent upper limit leaves negative infinity."""
    deficits, _ = measure_to_deficit(
        [[3.0, 2.0]], upper_limit=[1.0, np.inf], normalization_factor=[1.0, 1.0]
    )
    assert_allclose(deficits[:, 0], [2.0], rtol=1e-12)
    assert np.isneginf(deficits[:, 1]).all()


def test_signed_responses_obey_upper_and_lower_limits() -> None:
    deficit, _ = measure_to_deficit([[-np.inf], [np.inf], [0.0]], upper_limit=1.0)
    assert np.isneginf(deficit[0, 0])
    assert np.isposinf(deficit[1, 0])
    assert_allclose(deficit[2], [-1.0], atol=1e-12)
    lower_deficit, _ = measure_to_deficit([[-np.inf]], lower_limit=0.0, upper_limit=np.inf)
    assert np.isposinf(lower_deficit[0, 0])


def test_inactive_bounds_never_subtract_matching_infinities() -> None:
    with np.errstate(invalid="raise"):
        deficits, factors = measure_to_deficit(
            [[-np.inf, np.inf]], upper_limit=np.inf, normalization_factor=1.0
        )
    assert np.isneginf(deficits).all()
    assert_allclose(factors, [1.0, 1.0], atol=1e-12)


def test_reject_positive_infinity_rejects_infinite_measures_whatever_the_limits() -> None:
    """Column 0 has only a lower limit; column 1 has no active limit.

    By default, +inf satisfies both columns. With the keyword, +inf rejects the design in each
    column, and the scoring path labels the row as rejected by the model.
    """
    measure = [[np.inf, 1.0], [1.0, np.inf], [1.0, 1.0]]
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
    measure = np.empty((0, 3))
    deficit, factor = measure_to_deficit(
        measure,
        [-np.inf, -2.0, 0.0],
        [2.0, np.inf, 0.0],
        normalize_with_measure=True,
    )
    assert deficit.shape == (0, 3)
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
def test_empty_channels_preserve_declared_dimensions(shape: tuple[int, int]) -> None:
    deficits, factors = measure_to_deficit(np.empty(shape))
    assert deficits.shape == shape
    assert factors.shape == (shape[1],)
    assert finite_solver_residuals(deficits).shape == shape
    labels, scores = deficit_to_label_score(deficits)
    assert labels.shape == (shape[0],)
    if shape[1] == 0:
        assert labels.all()
        assert_allclose(scores, [-1.0, -1.0, -1.0], atol=1e-12)


def test_deficit_scores_and_unbounded_entries() -> None:
    """Equal weights give the negative geometric mean of margins, -sqrt(0.5 * 0.25).

    The Euclidean violation norm of the positive deficits is sqrt(3**2) = 3. Negative infinity
    marks an inactive requirement. A zero margin gives a zero good score.
    """
    label, score = deficit_to_label_score([[-0.5, -0.25], [3.0, -np.inf], [0.0, -1.0]], [1.0, 1.0])
    assert_array_equal(label, [True, False, True])
    assert_allclose(score, [-np.sqrt(0.125), 3.0, 0.0])


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_violation_norm_keeps_representable_extreme_magnitudes(scale: float) -> None:
    """The norm of two equal violations is sqrt(2) times their magnitude."""
    labels, scores = deficit_to_label_score([[scale, scale, -np.inf]])
    assert not labels[0]
    assert_allclose(scores, [np.sqrt(2.0) * scale], rtol=2e-14, atol=0.0)
    assert scores[0] > 0.0


@pytest.mark.parametrize("weights", [[1.0, 1.0], [1e308, 1e308], [1e-200, 1e-200]])
def test_geometric_score_is_invariant_to_common_weight_scale(weights: list[float]) -> None:
    _, scores = deficit_to_label_score([[-4.0, -4.0]], weights)
    assert_allclose(scores, [-4.0], rtol=2e-14)


def test_geometric_score_balances_large_and_small_margins() -> None:
    """The geometric mean of the margins 1e200 and 1e-200 is one."""
    _, scores = deficit_to_label_score([[-1e200, -1e-200]])
    assert_allclose(scores, [-1.0], rtol=2e-14)


def test_inactive_requirement_weights_are_neutral() -> None:
    _, scores = deficit_to_label_score([[-4.0, -np.inf]], [1e-308, 1e308])
    assert_allclose(scores, [-4.0], rtol=2e-14)


def test_active_zero_margin_sets_geometric_score_to_zero() -> None:
    labels, scores = deficit_to_label_score([[0.0, -4.0]], [1e-308, 1e308])
    assert labels[0]
    assert_allclose(scores, [0.0], rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("mode", [None, "worst-case", "max"])
@pytest.mark.parametrize("deficits", [np.full((2, 2), -np.inf), np.empty((2, 0))])
def test_all_inactive_built_in_modes_use_satisfying_sentinel(
    mode: str | None, deficits: np.ndarray
) -> None:
    labels, scores = deficit_to_label_score(deficits, score_good=mode)
    assert np.all(labels)
    assert_allclose(scores, [-1.0, -1.0], rtol=1e-12, atol=1e-12)


def test_custom_good_score_can_omit_inactive_requirement_markers() -> None:
    """The active weighted margin is 3 * -2 = -6; the inactive channel arrives as NaN."""

    def score_good(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return np.nansum(deficits * weights, axis=1)

    labels, scores = deficit_to_label_score([[-2.0, -np.inf]], [3.0, 100.0], score_good=score_good)
    assert labels[0]
    assert_allclose(scores, [-6.0], rtol=1e-12, atol=1e-12)


def test_rejected_rows_skip_custom_bad_scorer() -> None:
    """The usable row scores 3 + 4 = 7; the rejected row keeps positive infinity."""

    def score_bad(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        assert np.isfinite(deficits).all()
        return np.sum(deficits * weights, axis=1) + 4.0

    labels, scores = deficit_to_label_score([[np.inf, 2.0], [3.0, -np.inf]], score_bad=score_bad)
    assert_array_equal(labels, [False, False])
    assert np.isposinf(scores[0])
    assert_allclose(scores[1:], [7.0], atol=1e-12)


def test_deficit_score_callbacks_receive_positional_and_keyword_options() -> None:
    """Good row: 1 * -1 + 2 * -2 + 0.5 = -4.5. Bad row: 2 * (1 * 3 + 2 * 0) = 6.

    The bad scorer receives only positive violations, so the satisfied entry -1 becomes 0.
    """
    calls: dict[str, tuple[np.ndarray, object]] = {}

    def good(deficits: np.ndarray, weights: np.ndarray, *, offset: float) -> np.ndarray:
        calls["good"] = (deficits.copy(), offset)
        return np.sum(deficits * weights, axis=1) + offset

    def bad(deficits: np.ndarray, weights: np.ndarray, multiplier: float) -> np.ndarray:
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
    assert_allclose(scores, [-4.5, 6.0])
    assert_allclose(calls["good"][0], [[-1.0, -2.0]])
    assert_allclose(calls["bad"][0], [[3.0, 0.0]])
    assert_allclose(calls["good"][1], 0.5, rtol=1e-12, atol=1e-12)
    assert_allclose(calls["bad"][1], 2.0, rtol=1e-12, atol=1e-12)


def test_complex_custom_score_is_rejected_before_float_conversion() -> None:
    with pytest.raises(ValueError, match="custom score"):
        deficit_to_label_score([[-1.0]], score_good=lambda deficits, weights: np.array([1j]))


@pytest.mark.parametrize("deficits", [np.empty((0, 1)), [[-1.0]], [[1.0]]])
@pytest.mark.parametrize("branch", ["good", "bad"])
def test_scoring_configuration_is_validated_independently_of_data_branch(
    deficits: object, branch: str
) -> None:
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
    """The four columns are (good, feasible) = (T, T), (T, F), (F, T), and (F, F).

    Omega0 accepts good designs and finds every design useful. Omega1 also requires
    feasibility for acceptance. Omega2 accepts good designs and finds feasible designs useful.
    Omega3 accepts good designs and physically infeasible designs, so the performance of an
    infeasible design cannot force a solution-space trim. It finds feasible designs useful.
    """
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
    """No measure lies above +inf or below -inf, so no design could satisfy the requirement.

    Converting the limit would label every design as rejected by the model.
    """
    with pytest.raises(ValueError, match="admits no measure"):
        measure_to_deficit([[1.0], [5.0]], lower_limit=lower_limit, upper_limit=upper_limit)


def test_conversion_policy_keeps_its_settings_after_caller_array_writes() -> None:
    """A policy converts with the settings it received, also when the caller later changes them.

    With upper limit 0 and weight 2, the measure 1 violates by 1 and gets the deficit 2. A later
    write of -1 into the caller's weight array must not change that violation.
    """
    weights = np.array([2.0, 2.0])
    policy = DeficitConversionPolicy(upper_limit=0.0, normalization_factor=1.0, weight=weights)
    weights[0] = -1.0
    deficit, _ = policy.convert([[1.0, 1.0]])
    assert_allclose(deficit, [[2.0, 2.0]], rtol=1e-12)


def test_finite_solver_residuals_preserve_sign_and_weighted_magnitude() -> None:
    """Infinities become -1 and +1 before weighting: -1 * 2, 1 * 0.5, and -0.5 * 4."""
    raw = np.array([[-np.inf, np.inf, -0.5]])
    residuals = finite_solver_residuals(raw, [2.0, 0.5, 4.0])
    assert_allclose(residuals, [[-2.0, 0.5, -2.0]], atol=1e-12)
    assert np.isneginf(raw[0, 0])
    assert np.isposinf(raw[0, 1])


@pytest.mark.parametrize(
    ("operation", "token"),
    [
        (
            lambda: measure_to_deficit([[1e308]], upper_limit=-1e308, normalization_factor=1e308),
            "representable",
        ),
        (lambda: deficit_to_label_score([[np.finfo(float).max, np.finfo(float).max]]), "nonfinite"),
        (lambda: finite_solver_residuals([[np.finfo(float).max]], 2.0), "representable"),
    ],
    ids=["deficit-difference", "violation-norm", "weighted-residual"],
)
def test_finite_input_overflow_is_diagnostic(operation: Callable[[], object], token: str) -> None:
    """Each quantity exceeds the float64 maximum of 1.8e308.

    The difference 1e308 - (-1e308) is 2e308. It overflows before division by 1e308, which
    would give the finite value 2. The violation norm is sqrt(2) times the maximum, and the
    weighted residual is twice the maximum.
    """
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
def test_nan_remains_malformed_response_data(operation: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match="NaN"):
        operation()


def test_model_rejection_combines_both_deficit_groups() -> None:
    result = DesignEvaluation([[-1.0], [np.inf], [1.0]], [[np.inf], [-np.inf], [-1.0]])
    assert_array_equal(result.model_rejected, [True, True, False])
    assert result.metadata is None


def test_evaluation_snapshot_retains_explicitly_borrowed_metadata() -> None:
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
    """Worst-case scores are the largest deficits 4 and 3; the default norms are 4 and 3*sqrt(2)."""
    deficits = [[4.0, 0.0], [3.0, 3.0], [-1.0, -1.0]]
    default_labels, default_score = DeficitScoringPolicy().score(deficits)
    labels, score = DeficitScoringPolicy(score_bad="worst-case").score(deficits)
    assert_array_equal(labels, [False, False, True])
    assert_array_equal(labels, default_labels)
    assert default_score[0] < default_score[1]
    assert score[0] > score[1]
    assert_allclose(score, [4.0, 3.0, -1.0], rtol=1e-12)


def test_weighted_worst_case_satisfying_score_follows_the_deficit_sign_rule() -> None:
    """Margins are divided by their weight: max(-0.5/2, -1/1) = -0.25.

    The violating row multiplies its positive deficit: max(3*2, -1/1) = 6.
    """
    labels, score = deficit_to_label_score(
        [[-0.5, -1.0], [3.0, -1.0]], [2.0, 1.0], score_good="worst-case", score_bad="max"
    )
    assert_array_equal(labels, [True, False])
    assert_allclose(score, [-0.25, 6.0], rtol=1e-12)


def test_conversion_policy_reuses_reference_factors_and_snapshots_weights() -> None:
    """The default upper limit is zero, so the factor falls back to the range 4 - 2 = 2.

    The later measure 3 then gives the deficit (3 - 0) / 2 * 2 = 3.
    """
    weights = np.array([2.0])
    policy = DeficitConversionPolicy(normalize_with_measure=True, weight=weights)
    _, factors = policy.convert([[2.0], [4.0]])
    weights[0] = 9.0
    fixed = DeficitConversionPolicy(normalization_factor=factors, weight=policy.weight)
    deficit, reused = fixed.convert([[3.0]])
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
    operation: Callable[[], object], token: str
) -> None:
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
def test_evaluation_tuple_and_object_forms_keep_both_deficit_groups(value: object) -> None:
    evaluation = coerce_evaluation(value, 2)
    assert_allclose(evaluation.performance_deficit, [[-1.0], [2.0]], atol=1e-12)
    assert_allclose(evaluation.physical_feasibility_deficit, [[3.0], [-4.0]], atol=1e-12)


def test_scalar_and_shaped_empty_evaluator_channels_remain_aligned() -> None:
    single = coerce_evaluation((np.float64(-2.0), None), 1)
    assert_allclose(single.performance_deficit, [[-2.0]], atol=1e-12)
    assert single.physical_feasibility_deficit.shape == (1, 0)
    empty = coerce_evaluation((np.empty((0, 2)), None), 0)
    assert empty.performance_deficit.shape == (0, 2)
    assert empty.physical_feasibility_deficit.shape == (0, 0)


@pytest.mark.parametrize("n_sample", [0, 1, 3])
def test_empty_evaluation_group_has_no_requirements(n_sample: int) -> None:
    evaluation = coerce_evaluation(([], np.ones((n_sample, 1))), n_sample)
    assert evaluation.performance_deficit.shape == (n_sample, 0)
    assert evaluation.physical_feasibility_deficit.shape == (n_sample, 1)


@pytest.mark.parametrize(
    "value",
    [np.zeros((2, 1)), [[0.0], [0.0]], MappingResult(np.zeros((2, 1)))],
    ids=["array", "list", "measures"],
)
def test_evaluation_rejects_values_that_do_not_name_deficit_groups(value: object) -> None:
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
    fields: dict[str, object],
) -> None:
    with pytest.raises(TypeError, match="metadata"):
        coerce_evaluation(SimpleNamespace(**fields), 1)


def test_design_evaluator_protocol_is_checked_at_run_time() -> None:
    class Evaluator:
        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    assert isinstance(Evaluator(), DesignEvaluator)
    assert not isinstance(object(), DesignEvaluator)
