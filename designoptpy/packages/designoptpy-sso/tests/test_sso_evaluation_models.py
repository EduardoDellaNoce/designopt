# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test requirement labels, measure deficits, and the mapping and fast-forward evaluators."""

from __future__ import annotations

import pickle
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import (
    CallableMapping,
    DeficitScoringPolicy,
    DesignEvaluation,
    RequirementSpace,
    deficit_to_label_score,
    measure_to_deficit,
)
from designoptpy.core.arrays import FloatArray
from designoptpy.sso import (
    CompensationScoring,
    FastForwardEvaluationMetadata,
    FastForwardEvaluator,
    MappingEvaluationMetadata,
    MappingEvaluator,
    MeasureDeficitOptions,
    label_evaluation,
)


def test_requirement_space_labels() -> None:
    """Omega2 and Omega3 labels keep acceptance separate from physical usefulness."""

    evaluation = DesignEvaluation(
        np.array([[-1.0], [1.0], [-1.0], [1.0]]),
        np.array([[-1.0], [-1.0], [1.0], [1.0]]),
    )
    omega2 = label_evaluation(evaluation, RequirementSpace.OMEGA_2)
    np.testing.assert_array_equal(omega2.is_acceptable, [True, False, True, False])
    np.testing.assert_array_equal(omega2.is_useful, [True, True, False, False])
    # Omega3 also accepts physically infeasible rows, which stay non-useful.
    omega3 = label_evaluation(evaluation, RequirementSpace.OMEGA_3)
    np.testing.assert_array_equal(omega3.is_acceptable, [True, False, True, True])
    np.testing.assert_array_equal(omega3.is_useful, [True, True, False, False])
    np.testing.assert_array_equal(omega3.is_physically_feasible, [True, True, False, False])


def test_physical_label_needs_no_physical_score() -> None:
    """Physical deficits whose norm overflows give an infeasible label, not an error."""
    # The norm of two deficits at the largest float overflows.
    # The score ranks performance only, so it matches the feasible reference row.
    largest = np.finfo(float).max
    labels = label_evaluation(DesignEvaluation([[-1.0]], [[largest, largest]]))
    reference = label_evaluation(DesignEvaluation([[-1.0]], [[-1.0, -1.0]]))
    np.testing.assert_array_equal(labels.is_physically_feasible, [False])
    np.testing.assert_array_equal(labels.is_good_performance, [True])
    np.testing.assert_array_equal(labels.score, reference.score)


def test_measure_deficit_and_score() -> None:
    """Deficit normalization keeps satisfaction signs and score order."""

    # Limits [-1, 1] have width 2. The values 0 and 2 have worst distances -1 and 1.
    deficit, _ = measure_to_deficit([[0.0], [2.0]], -1, 1)
    np.testing.assert_allclose(deficit[:, 0], [-0.5, 0.5])
    labels, scores = deficit_to_label_score(deficit)
    np.testing.assert_array_equal(labels, [True, False])
    assert scores[0] < 0
    assert scores[1] > 0


def test_custom_score_reverses_ranking_without_changing_labels() -> None:
    """Worst-case ranking reorders violations but keeps the deficit-sign labels."""
    evaluation = DesignEvaluation([[4, 0], [3, 3], [-1, -1]], np.empty((3, 0)))
    ordinary = label_evaluation(evaluation)
    custom = label_evaluation(
        evaluation, performance_scoring=DeficitScoringPolicy(score_bad="worst-case")
    )
    # Euclidean aggregation ranks (4, 0) below (3, 3); maximum aggregation ranks 4 above 3.
    assert ordinary.score[0] < ordinary.score[1]
    assert custom.score[0] > custom.score[1]
    np.testing.assert_array_equal(custom.is_good_performance, [False, False, True])
    np.testing.assert_array_equal(custom.is_acceptable, ordinary.is_acceptable)


def test_custom_score_sign_does_not_own_satisfaction_labels() -> None:
    """A custom score sign does not define requirement satisfaction labels."""

    def signed(deficit: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Give good rows the rank 10 and bad rows the rank -10."""
        return np.where(np.all(deficit <= 0, axis=1), 10.0, -10.0)

    labels = label_evaluation(
        DesignEvaluation([[-1], [1]], np.empty((2, 0))),
        performance_scoring=DeficitScoringPolicy(score_good=signed, score_bad=signed),
    )
    np.testing.assert_array_equal(labels.is_good_performance, [True, False])
    np.testing.assert_allclose(labels.score, [10, -10], atol=1e-12, rtol=0)


def test_mapping_object_preserves_separate_measures_and_metadata() -> None:
    """A mapping object keeps performance measures, physical measures, and metadata separate."""

    metadata = {"source": "system"}
    mapping = CallableMapping(
        lambda sample: (sample[:, 0], sample[:, 1], metadata),
    )
    evaluation = MappingEvaluator(mapping).evaluate(np.array([[-1.0, 2.0], [1.0, -2.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0], [1.0]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[2.0], [-2.0]])
    output = cast(MappingEvaluationMetadata, evaluation.metadata)
    assert_allclose(output.performance_measure, [[-1.0], [1.0]])
    assert_allclose(output.physical_feasibility_measure, [[2.0], [-2.0]])
    assert output.response_metadata is metadata
    assert_allclose(output.performance_normalization_factor, [1.0])
    assert_allclose(output.physical_feasibility_normalization_factor, [1.0])


def test_callable_preserves_response_tuple_and_applies_deficit_options() -> None:
    """A callable mapping applies asymmetric deficit weights to each response group."""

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
    # Performance 2 is 1 above its limit: 1 / 2 * 3 = 1.5.
    # Physical -1 is 1 below its limit; the lower-side weight gives 2.
    evaluation = evaluator.evaluate(np.array([[2.0, -1.0]]))
    assert_allclose(evaluation.performance_deficit, [[1.5]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[2.0]])
    output = cast(MappingEvaluationMetadata, evaluation.metadata)
    assert_allclose(output.performance_normalization_factor, [2.0])
    assert_allclose(output.physical_feasibility_normalization_factor, [1.0])


def test_mapping_evaluator_deficits_do_not_depend_on_batch_membership() -> None:
    """Batch membership does not change the deficit normalization of a mapping row."""

    evaluator = MappingEvaluator(lambda rows: rows, performance_lower=0.0, performance_upper=0.0)
    alone = evaluator.evaluate(np.array([[3.0]]))
    paired = evaluator.evaluate(np.array([[3.0], [7.0]]))
    assert_allclose(alone.performance_deficit, [[3.0]])
    # Zero limits define no scale. An observed range would divide 3 by 7 - 3 = 4 here.
    assert_allclose(paired.performance_deficit[:1], alone.performance_deficit)
    with pytest.raises(TypeError):
        MeasureDeficitOptions(normalize_with_measure=True)  # type: ignore[call-arg]


def test_response_method_accepts_the_tuple_form_of_a_mapping_function() -> None:
    """A response method that returns a tuple keeps both measure groups."""

    class TupleMapping:
        """Return the first column as performance and the other columns as physical measures."""

        def response(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Split each design row into performance and physical measures."""
            return samples[:, :1], samples[:, 1:]

    # Default limits (-inf, 0] give the factor 1, so deficits equal measures.
    evaluation = MappingEvaluator(TupleMapping()).evaluate(np.array([[-1.0, 2.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0]], atol=1e-12)
    assert_allclose(evaluation.physical_feasibility_deficit, [[2.0]], atol=1e-12)


def test_response_method_that_returns_deficits_raises_type_error() -> None:
    """A response method that returns a deficit record instead of measures raises TypeError."""

    class DeficitMapping:
        """Return a deficit record where mapping measures are required."""

        def response(self, samples: FloatArray) -> DesignEvaluation:
            """Return a deficit record, which is the wrong type for a mapping response."""
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    with pytest.raises(TypeError, match="MappingResult"):
        MappingEvaluator(DeficitMapping()).evaluate(np.array([[0.0]]))


def test_unbounded_mapping_columns_retain_raw_rejection() -> None:
    """An inactive requirement does not hide the model rejection of a mapping row."""
    evaluator = MappingEvaluator(
        lambda rows: np.where(rows == 0.0, -np.inf, np.where(rows == 1.0, np.inf, 2.0)),
        performance_upper=np.inf,
    )
    result = evaluator.evaluate(np.array([[0.0], [1.0], [2.0]]))
    np.testing.assert_array_equal(result.model_rejected, [False, True, False])
    assert np.isneginf(result.performance_deficit[[0, 2]]).all()
    assert np.isposinf(result.performance_deficit[1]).all()
    assert np.isposinf(result.metadata.performance_measure[1]).all()
    assert result.metadata.response_metadata is None
    labels = label_evaluation(result)
    np.testing.assert_array_equal(labels.is_good_performance, [True, False, True])
    assert np.isposinf(labels.score[1])


def test_physical_rejection_keeps_separate_performance_score() -> None:
    """Physical rejection keeps the performance score and gives a +inf compensation score."""
    result = MappingEvaluator(
        lambda rows: (np.full((len(rows), 1), -1.0), np.full((len(rows), 1), np.inf))
    ).evaluate(np.array([[0.0]]))
    labels = label_evaluation(result)
    assert labels.is_good_performance[0]
    assert not labels.is_physically_feasible[0]
    np.testing.assert_allclose(labels.score, [-1.0], atol=1e-12)
    assert np.isposinf(CompensationScoring().score(result))


@pytest.mark.parametrize(
    "settings",
    [
        {"performance_lower": np.inf},
        {"physical_upper": -np.inf},
        {"performance_lower": 2.0, "performance_upper": 1.0},
        {"physical_deficit_options": MeasureDeficitOptions(weight=-1.0)},
        {"performance_deficit_options": MeasureDeficitOptions(normalization_factor=0.0)},
        {"performance_lower": [0.0, 1.0], "performance_upper": [1.0, 2.0, 3.0]},
    ],
)
def test_invalid_conversion_settings_raise_before_any_mapping_work(
    settings: dict[str, float | list[float] | MeasureDeficitOptions],
) -> None:
    """Invalid limits, scales, or weights raise at construction before any mapping call."""
    calls: list[int] = []

    def mapping(rows: FloatArray) -> FloatArray:
        """Record the row count of each mapping call."""
        calls.append(len(rows))
        return rows

    with pytest.raises(ValueError):
        MappingEvaluator(mapping, **settings)
    with pytest.raises(ValueError):
        FastForwardEvaluator(**settings)
    assert calls == []


def test_fast_forward_evaluator_supports_default_deficits() -> None:
    """A fast-forward evaluator without models repeats its default deficits for each row."""

    evaluation = FastForwardEvaluator(
        performance_default_deficit=[-1.0, -2.0],
        physical_default_deficit=-3.0,
    ).evaluate(np.array([[0.0], [1.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0, -2.0], [-1.0, -2.0]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[-3.0], [-3.0]])


def test_fast_forward_numeric_config_is_snapshotted_and_pickle_remains_read_only() -> None:
    """Caller array changes and pickling do not change the read-only evaluator options."""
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
    """Evaluator equality compares numeric option content and array shape."""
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
    """Default evaluators compare equal despite their unavailable normalization markers."""
    assert FastForwardEvaluator() == FastForwardEvaluator()


class _BoundaryPredictor:
    """Predict the requirement boundary 0 for every design."""

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return one zero measure for each design."""
        return np.zeros((len(samples), 1))


_UNIT_RANGE = np.array([[0.0], [1.0]])


@pytest.mark.parametrize("physical", [False, True])
def test_out_of_range_fast_forward_row_is_rejected_with_positive_infinity(physical: bool) -> None:
    """A row outside the trusted range gets +inf in every column of its group."""
    evaluator = FastForwardEvaluator(
        physical_model=_BoundaryPredictor() if physical else None,
        performance_model=None if physical else _BoundaryPredictor(),
        physical_trusted_range=_UNIT_RANGE if physical else None,
        performance_trusted_range=None if physical else _UNIT_RANGE,
    )
    # The prediction 0 would satisfy the requirement, but 2 is outside the trusted range [0, 1].
    result = evaluator.evaluate(np.array([[2.0]]))
    metadata = cast(FastForwardEvaluationMetadata, result.metadata)
    deficit = result.physical_feasibility_deficit if physical else result.performance_deficit
    validity = (
        metadata.physical_prediction_range_valid
        if physical
        else metadata.performance_prediction_range_valid
    )
    assert deficit.shape == (1, 1)
    assert np.isposinf(deficit[0, 0])
    np.testing.assert_array_equal(validity, [False])
    np.testing.assert_array_equal(result.model_rejected, [True])


def test_out_of_range_rejection_also_covers_disabled_requirements() -> None:
    """An out-of-range row gets +inf even when its requirement has no active limit."""
    evaluator = FastForwardEvaluator(
        performance_model=_BoundaryPredictor(),
        performance_lower=-np.inf,
        performance_upper=np.inf,
        performance_trusted_range=_UNIT_RANGE,
    )
    result = evaluator.evaluate(np.array([[0.5], [2.0]]))
    assert np.isneginf(result.performance_deficit[0, 0])
    assert np.isposinf(result.performance_deficit[1, 0])


class _RangeLimitedPredictor:
    """Predict -4 inside the training range [0, 1] and refuse every design outside it."""

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return -4 for each design, or raise for a design outside [0, 1]."""
        if np.any((samples < 0.0) | (samples > 1.0)):
            raise ValueError("the predictor has no estimate outside its training range")
        return np.full((len(samples), 1), -4.0)


def test_fast_forward_range_masks_mark_the_predicted_rows() -> None:
    """Trusted-range masks send only in-range rows to the predictor and reject the others."""
    result = FastForwardEvaluator(
        performance_model=_RangeLimitedPredictor(),
        performance_deficit_options=MeasureDeficitOptions(normalization_factor=1.0),
        performance_trusted_range=_UNIT_RANGE,
    ).evaluate(np.array([[0.5], [2.0]]))
    metadata = cast(FastForwardEvaluationMetadata, result.metadata)
    np.testing.assert_array_equal(metadata.performance_prediction_range_valid, [True, False])
    assert metadata.physical_prediction_range_valid is None
    np.testing.assert_allclose(result.performance_deficit, [[-4.0], [np.inf]], atol=1e-12)
    # Without a trusted range, the predictor raises for the design 2 and stops the batch.
    with pytest.raises(ValueError, match="training range"):
        FastForwardEvaluator(performance_model=_RangeLimitedPredictor()).evaluate(
            np.array([[0.5], [2.0]])
        )


def test_empty_trusted_range_rejects_every_design_and_invalid_ranges_raise() -> None:
    """An empty trusted range rejects every design; a NaN or wrong-width range raises."""
    result = FastForwardEvaluator(
        performance_model=_RangeLimitedPredictor(),
        performance_trusted_range=np.array([[np.inf], [-np.inf]]),
    ).evaluate(np.array([[0.5]]))
    metadata = cast(FastForwardEvaluationMetadata, result.metadata)
    np.testing.assert_array_equal(metadata.performance_prediction_range_valid, [False])
    assert np.isposinf(result.performance_deficit[0, 0])
    with pytest.raises(ValueError, match="without NaN"):
        FastForwardEvaluator(physical_trusted_range=np.array([[np.nan], [1.0]]))
    with pytest.raises(ValueError, match="one column per variable"):
        FastForwardEvaluator(
            performance_model=_RangeLimitedPredictor(),
            performance_trusted_range=np.array([[0.0, 0.0], [1.0, 1.0]]),
        ).evaluate(np.array([[0.5]]))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {
                "performance_trusted_range": np.array([[0.0], [1.0]]),
                "performance_default_deficit": np.array([-1.0]),
            },
            "performance_trusted_range requires a performance model",
        ),
        (
            {
                "physical_trusted_range": np.array([[0.0], [1.0]]),
                "physical_default_deficit": np.array([-1.0]),
            },
            "physical_trusted_range requires a physical model",
        ),
    ],
)
def test_fast_forward_trusted_range_without_its_model_raises(
    settings: dict[str, FloatArray], message: str
) -> None:
    """A trusted range without the model of its response group raises ValueError."""
    # A default deficit has no prediction, so a trusted range would change nothing.
    with pytest.raises(ValueError, match=message):
        FastForwardEvaluator(**settings)  # type: ignore[arg-type]
