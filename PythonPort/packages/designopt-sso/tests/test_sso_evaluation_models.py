"""Test requirement labels, measure deficits, and the mapping and fast-forward evaluators.

A deficit at or below zero satisfies a requirement; a positive deficit violates it. Positive
infinity marks an explicit model rejection, and negative infinity marks an inactive requirement.
Evaluators convert model results into these deficit matrices.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import (
    CallableMapping,
    DeficitScoringPolicy,
    DesignEvaluation,
    RequirementSpace,
    deficit_to_label_score,
    measure_to_deficit,
)
from designopt.core.arrays import FloatArray
from designopt.sso import (
    CompensationScoring,
    FastForwardEvaluator,
    MappingEvaluationOutput,
    MappingEvaluator,
    MeasureDeficitOptions,
    ModelWorkLimitError,
    ModelWorkPolicy,
    evaluate,
    label_evaluation,
)


def test_requirement_space_labels() -> None:
    """Keep acceptance and usefulness distinct for both requirement spaces.

    Omega2 accepts good performance and marks physical feasibility as useful.
    Omega3 also accepts physically infeasible rows, which remain non-useful evidence.
    Nonpositive deficits satisfy each separate requirement before these labels are combined.
    """

    evaluation = DesignEvaluation(
        np.array([[-1.0], [1.0], [-1.0], [1.0]]),
        np.array([[-1.0], [-1.0], [1.0], [1.0]]),
    )
    omega2 = label_evaluation(evaluation, RequirementSpace.OMEGA_2)
    np.testing.assert_array_equal(omega2.is_acceptable, [True, False, True, False])
    np.testing.assert_array_equal(omega2.is_useful, [True, True, False, False])
    omega3 = label_evaluation(evaluation, RequirementSpace.OMEGA_3)
    np.testing.assert_array_equal(omega3.is_acceptable, [True, False, True, True])
    np.testing.assert_array_equal(omega3.is_useful, [True, True, False, False])
    np.testing.assert_array_equal(omega3.is_physically_feasible, [True, True, False, False])


def test_measure_deficit_and_score() -> None:
    """Normalize deficits to -0.5 and 0.5 and preserve their satisfaction signs.

    Limits [-1, 1] have width two.
    Values zero and two have worst directional distances -1 and 1.
    Division by two gives the normalized deficits; nonpositive values satisfy the requirement.
    """

    deficit, _ = measure_to_deficit([[0.0], [2.0]], -1, 1)
    np.testing.assert_allclose(deficit[:, 0], [-0.5, 0.5])
    labels, scores = deficit_to_label_score(deficit)
    np.testing.assert_array_equal(labels, [True, False])
    assert scores[0] < 0
    assert scores[1] > 0


def test_custom_score_reverses_ranking_without_changing_labels() -> None:
    """Worst-case ranking changes the controlled violation order while deficits own labels."""
    evaluation = DesignEvaluation([[4, 0], [3, 3], [-1, -1]], np.empty((3, 0)))
    ordinary = label_evaluation(evaluation)
    custom = label_evaluation(evaluation, performance_scoring=DeficitScoringPolicy(score_bad="max"))
    assert ordinary.score[0] < ordinary.score[1]
    assert custom.score[0] > custom.score[1]
    np.testing.assert_array_equal(custom.is_good_performance, [False, False, True])
    np.testing.assert_array_equal(custom.is_acceptable, ordinary.is_acceptable)


def test_custom_score_sign_does_not_own_satisfaction_labels() -> None:
    """An arbitrary ranking sign cannot turn satisfied deficits into violations."""

    def signed(deficit: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Give good rows a positive rank and bad rows a negative rank."""
        return np.where(np.all(deficit <= 0, axis=1), 10.0, -10.0)

    labels = label_evaluation(
        DesignEvaluation([[-1], [1]], np.empty((2, 0))),
        performance_scoring=DeficitScoringPolicy(score_good=signed, score_bad=signed),
    )
    np.testing.assert_array_equal(labels.is_good_performance, [True, False])
    np.testing.assert_allclose(labels.score, [10, -10], atol=1e-12, rtol=0)


def test_plain_evaluation_model_work_cap_precedes_leaf_model_call() -> None:
    """An underlying-model batch exceeding its model-row allowance is rejected without work."""

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Fail if an inadmissible underlying-model batch reaches its model."""
        raise AssertionError("unexpected leaf work")

    with pytest.raises(ModelWorkLimitError) as caught:
        evaluate(unexpected, np.array([[0.0], [1.0]]), model_work=ModelWorkPolicy(1))
    assert caught.value.summary.total_rows == 0


def test_mapping_object_preserves_separate_measures_and_metadata() -> None:
    """A BottomUpMapping object keeps performance, physical, and metadata separate."""

    metadata = {"source": "system"}
    mapping = CallableMapping(
        lambda sample: (sample[:, 0], sample[:, 1], metadata),
    )
    evaluation = MappingEvaluator(mapping).evaluate(np.array([[-1.0, 2.0], [1.0, -2.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0], [1.0]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[2.0], [-2.0]])
    output = cast(MappingEvaluationOutput, evaluation.metadata)
    assert_allclose(output.performance_measure, [[-1.0], [1.0]])
    assert_allclose(output.physical_feasibility_measure, [[2.0], [-2.0]])
    assert output.bottom_up_mapping_output is metadata
    assert_allclose(output.performance_normalization_factor, [1.0])
    assert_allclose(output.physical_feasibility_normalization_factor, [1.0])


def test_callable_preserves_response_tuple_and_applies_deficit_options() -> None:
    """Ordinary functions or objects that can be called use tuple outputs plus asymmetric
    normalized weights.

    Performance exceeds its upper limit by one.
    Divide by two, then multiply by three to get 1.5.
    Physical response is one below its lower limit.
    Its lower-side weight gives a deficit of two.
    """

    evaluator = MappingEvaluator(
        lambda sample: (sample[:, :1], sample[:, 1:]),
        performance_upper=1.0,
        physical_lower=0.0,
        physical_upper=np.inf,
        performance_deficit_options=MeasureDeficitOptions(
            normalization_factor=2.0,
            weight_upper_limit=3.0,
        ),
        physical_deficit_options=MeasureDeficitOptions(
            normalization_factor=1.0,
            weight_lower_limit=2.0,
        ),
    )
    evaluation = evaluator.evaluate(np.array([[2.0, -1.0]]))
    assert_allclose(evaluation.performance_deficit, [[1.5]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[2.0]])
    output = cast(MappingEvaluationOutput, evaluation.metadata)
    assert_allclose(output.performance_normalization_factor, [2.0])
    assert_allclose(output.physical_feasibility_normalization_factor, [1.0])


def test_response_method_accepts_the_tuple_form_of_a_mapping_function() -> None:
    """Default limits (-inf, 0] give normalization factor one, so deficits equal measures."""

    class TupleMapping:
        def response(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
            return samples[:, :1], samples[:, 1:]

    evaluation = MappingEvaluator(TupleMapping()).evaluate(np.array([[-1.0, 2.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0]], atol=1e-12)
    assert_allclose(evaluation.physical_feasibility_deficit, [[2.0]], atol=1e-12)


def test_response_method_that_returns_deficits_raises_type_error() -> None:
    class DeficitMapping:
        def response(self, samples: FloatArray) -> DesignEvaluation:
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    with pytest.raises(TypeError, match="MappingResult"):
        MappingEvaluator(DeficitMapping()).evaluate(np.array([[0.0]]))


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


def test_fast_forward_evaluator_supports_default_deficits() -> None:
    """Absent fast-forward models repeat explicitly supplied default deficits."""

    evaluation = FastForwardEvaluator(
        performance_default_deficit=[-1.0, -2.0],
        physical_default_deficit=-3.0,
    ).evaluate(np.array([[0.0], [1.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0, -2.0], [-1.0, -2.0]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[-3.0], [-3.0]])


def test_fast_forward_numeric_config_is_snapshotted_and_pickle_remains_read_only() -> None:
    """Changes to caller arrays cannot alter the read-only evaluator's effective deficits."""
    default = np.array([-2.0])
    lower = np.array([-3.0])
    evaluator = FastForwardEvaluator(performance_lower=lower, performance_default_deficit=default)
    lower[0], default[0] = 100, 4
    result = evaluator.evaluate(np.array([[0.0]]))
    np.testing.assert_allclose(result.performance_deficit, [[-2]], rtol=0, atol=1e-12)
    for record in (evaluator, pickle.loads(pickle.dumps(evaluator))):
        with pytest.raises(ValueError):
            record.performance_default_deficit[0] = 3
        with pytest.raises(ValueError):
            record.performance_lower[0] = 3


def test_array_record_equality_compares_numeric_content_and_shape() -> None:
    """Read-only numeric evaluator options have exact, unambiguous value equality."""
    policy = MeasureDeficitOptions(normalization_factor=1.0)
    config = dict(performance_deficit_options=policy, physical_deficit_options=policy)
    left = FastForwardEvaluator(performance_default_deficit=np.array([-1, -2]), **config)
    equal = FastForwardEvaluator(performance_default_deficit=np.array([-1, -2]), **config)
    different = FastForwardEvaluator(performance_default_deficit=np.array([-1, -3]), **config)
    shaped = FastForwardEvaluator(performance_default_deficit=np.array([[-1, -2]]), **config)
    assert left == equal
    assert left != different
    assert left != shaped


def test_default_numeric_config_equality_treats_matching_unavailable_markers_consistently() -> None:
    """Independent default snapshots compare equal despite matching normalization sentinels."""
    assert FastForwardEvaluator() == FastForwardEvaluator()


class _BoundaryPredictor:
    """Predict a requirement boundary inside and outside a unit training range."""

    design_samples = np.array([[0.0], [1.0]])
    measures = np.zeros((2, 1))

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return one zero measure for each design."""
        return np.zeros((len(samples), 1))


@pytest.mark.parametrize("physical", [False, True])
def test_out_of_range_fast_forward_row_is_rejected_with_positive_infinity(physical: bool) -> None:
    """A prediction outside the trusted range gets ``+inf`` in every column of its group.

    The boundary prediction 0 would satisfy its requirement with deficit 0, but the query 2
    lies outside the training range [0, 1]. The raw deficit keeps the predicted margin, and
    the evaluation reports the row as model rejected.
    """
    evaluator = FastForwardEvaluator(
        physical_model=_BoundaryPredictor() if physical else None,
        performance_model=None if physical else _BoundaryPredictor(),
        treat_designs_outside_prediction_range_as_bad=True,
    )
    result = evaluator.evaluate(np.array([[2.0]]))
    deficit = result.physical_feasibility_deficit if physical else result.performance_deficit
    raw = (
        result.metadata.raw_physical_feasibility_deficit
        if physical
        else result.metadata.raw_performance_deficit
    )
    validity = (
        result.metadata.physical_prediction_range_valid
        if physical
        else result.metadata.performance_prediction_range_valid
    )
    assert deficit.shape == (1, 1)
    assert np.isposinf(deficit[0, 0])
    np.testing.assert_allclose(raw, [[0.0]], atol=1e-12)
    np.testing.assert_array_equal(validity, [False])
    np.testing.assert_array_equal(result.model_rejected, [True])


def test_out_of_range_rejection_also_covers_disabled_requirements() -> None:
    """Range rejection overrides a neutral unbounded requirement; the raw deficit keeps it."""
    evaluator = FastForwardEvaluator(
        performance_model=_BoundaryPredictor(),
        performance_lower=-np.inf,
        performance_upper=np.inf,
        treat_designs_outside_prediction_range_as_bad=True,
    )
    result = evaluator.evaluate(np.array([[2.0]]))
    assert np.isneginf(result.metadata.raw_performance_deficit[0, 0])
    assert np.isposinf(result.performance_deficit[0, 0])


class _Prediction:
    """Provide a known fitted range and a constant prediction."""

    design_samples = np.array([[0.0], [1.0]])
    measures = np.array([[-4.0], [-4.0]])

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return a finite negative measure for every requested row."""
        return np.full((len(samples), 1), -4.0)


@pytest.mark.parametrize("channel", ["performance_model", "physical_model"])
def test_fast_forward_range_check_rejects_prediction_width_that_disagrees_with_training(
    channel: str,
) -> None:
    """The trusted range needs training columns that describe the predicted quantities."""
    predictor = _Prediction()
    predictor.measures = np.array([[-4.0, -1.0], [-4.0, -1.0]])
    evaluator = FastForwardEvaluator(
        **{channel: predictor},
        treat_designs_outside_prediction_range_as_bad=True,
    )
    with pytest.raises(ValueError, match="aligned"):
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


def test_fast_forward_preserves_raw_deficits_and_range_masks() -> None:
    """Only the out-of-range row is rejected; the raw deficits keep both predicted margins."""
    result = FastForwardEvaluator(
        performance_model=_Prediction(),
        performance_deficit_options=MeasureDeficitOptions(normalization_factor=1.0),
        treat_designs_outside_prediction_range_as_bad=True,
    ).evaluate(np.array([[0.5], [2.0]]))
    np.testing.assert_allclose(result.metadata.raw_performance_deficit, [[-4], [-4]], atol=1e-12)
    np.testing.assert_array_equal(result.metadata.performance_prediction_range_valid, [True, False])
    np.testing.assert_allclose(result.performance_deficit, [[-4.0], [np.inf]], atol=1e-12)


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
    assert np.isposinf(result.performance_deficit[0, 0])
    predictor.measures = np.ones((1, 1))
    with pytest.raises(ValueError, match="aligned"):
        FastForwardEvaluator(**options, empty_prediction_range_policy="reject_all").evaluate(
            np.array([[0.5]])
        )
