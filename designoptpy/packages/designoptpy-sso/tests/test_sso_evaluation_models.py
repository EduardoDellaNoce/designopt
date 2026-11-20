# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test requirement labels, measure deficits, and the mapping and fast-forward evaluators.

A deficit at or below zero satisfies a requirement; a positive deficit violates it. Positive
infinity marks an explicit model rejection, and negative infinity marks an inactive requirement.
Evaluators convert model results into these deficit matrices.
"""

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
    """Keep acceptance and usefulness distinct for both requirement spaces.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents requirement-space rules from confusing acceptance with physical usefulness.

    Omega2 accepts good performance and marks physical feasibility as useful. Omega3 also
    accepts physically infeasible rows, which remain non-useful evidence. Nonpositive
    deficits satisfy each separate requirement before these labels are combined.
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


def test_physical_label_needs_no_physical_score() -> None:
    """Finite physical deficits whose norm overflows give an infeasible label without an error.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ``label_evaluation`` from scoring the physical deficits again. The
    Euclidean norm of two deficits at the largest finite float overflows, and the discarded
    physical score then raised ``ValueError``.

    Both physical deficits are positive, so the row is physically infeasible. The score
    ranks performance only, so it equals the score of the same performance row with
    satisfied physical deficits.
    """
    largest = np.finfo(float).max
    labels = label_evaluation(DesignEvaluation([[-1.0]], [[largest, largest]]))
    reference = label_evaluation(DesignEvaluation([[-1.0]], [[-1.0, -1.0]]))
    np.testing.assert_array_equal(labels.is_physically_feasible, [False])
    np.testing.assert_array_equal(labels.is_good_performance, [True])
    np.testing.assert_array_equal(labels.score, reference.score)


def test_measure_deficit_and_score() -> None:
    """Normalize deficits to -0.5 and 0.5 and preserve their satisfaction signs.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents deficit normalization from changing satisfaction signs or score ordering.

    Limits [-1, 1] have width two. Values zero and two have worst directional distances -1
    and 1. Division by two gives the normalized deficits; nonpositive values satisfy the
    requirement.
    """

    deficit, _ = measure_to_deficit([[0.0], [2.0]], -1, 1)
    np.testing.assert_allclose(deficit[:, 0], [-0.5, 0.5])
    labels, scores = deficit_to_label_score(deficit)
    np.testing.assert_array_equal(labels, [True, False])
    assert scores[0] < 0
    assert scores[1] > 0


def test_custom_score_reverses_ranking_without_changing_labels() -> None:
    """Worst-case ranking changes the controlled violation order while deficits own labels.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom rank aggregation from changing requirement satisfaction labels.

    Euclidean aggregation ranks (4, 0) below (3, 3); maximum aggregation ranks four above
    three. Labels still use deficit signs.
    """
    evaluation = DesignEvaluation([[4, 0], [3, 3], [-1, -1]], np.empty((3, 0)))
    ordinary = label_evaluation(evaluation)
    custom = label_evaluation(
        evaluation, performance_scoring=DeficitScoringPolicy(score_bad="worst-case")
    )
    assert ordinary.score[0] < ordinary.score[1]
    assert custom.score[0] > custom.score[1]
    np.testing.assert_array_equal(custom.is_good_performance, [False, False, True])
    np.testing.assert_array_equal(custom.is_acceptable, ordinary.is_acceptable)


def test_custom_score_sign_does_not_own_satisfaction_labels() -> None:
    """An arbitrary ranking sign cannot turn satisfied deficits into violations.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents arbitrary custom score signs from defining Boolean satisfaction.
    """

    def signed(deficit: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Give good rows a positive rank and bad rows a negative rank.

        Parameters
        ----------
        deficit : numpy.ndarray
            Signed requirement-deficit matrix with one design per row; nonpositive entries
            satisfy requirements.
        weight : numpy.ndarray
            Per-requirement scoring weights accepted by the callback. Unused by this callback.

        Returns
        -------
        numpy.ndarray
            Real vector with one controlled score per deficit or design row, computed by the
            stated formula.
        """
        return np.where(np.all(deficit <= 0, axis=1), 10.0, -10.0)

    labels = label_evaluation(
        DesignEvaluation([[-1], [1]], np.empty((2, 0))),
        performance_scoring=DeficitScoringPolicy(score_good=signed, score_bad=signed),
    )
    np.testing.assert_array_equal(labels.is_good_performance, [True, False])
    np.testing.assert_allclose(labels.score, [10, -10], atol=1e-12, rtol=0)


def test_mapping_object_preserves_separate_measures_and_metadata() -> None:
    """A BottomUpMapping object keeps performance, physical, and metadata separate.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents mapping outputs from merging measures, normalizers, or metadata channels.
    """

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
    """Ordinary functions or objects that can be called use tuple outputs plus asymmetric
    normalized weights.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents asymmetric conversion weights from being ignored or swapped.

    Performance exceeds its upper limit by one. Divide by two, then multiply by three to get
    1.5. Physical response is one below its lower limit. Its lower-side weight gives a
    deficit of two.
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
    output = cast(MappingEvaluationMetadata, evaluation.metadata)
    assert_allclose(output.performance_normalization_factor, [2.0])
    assert_allclose(output.physical_feasibility_normalization_factor, [1.0])


def test_mapping_evaluator_deficits_do_not_depend_on_batch_membership() -> None:
    """Zero limits define no scale, so the factor is one in every batch.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents batch membership from changing a mapping row's deficit normalization.

    The measure 3 has the deficit 3 - 0 = 3 alone and next to the measure 7. An observed
    range would divide it by 7 - 3 = 4 in the pair and by its own magnitude alone. The
    evaluator option record therefore has no observed-normalization switch.
    """

    evaluator = MappingEvaluator(lambda rows: rows, performance_lower=0.0, performance_upper=0.0)
    alone = evaluator.evaluate(np.array([[3.0]]))
    paired = evaluator.evaluate(np.array([[3.0], [7.0]]))
    assert_allclose(alone.performance_deficit, [[3.0]])
    assert_allclose(paired.performance_deficit[:1], alone.performance_deficit)
    with pytest.raises(TypeError):
        MeasureDeficitOptions(normalize_with_measure=True)  # type: ignore[call-arg]


def test_response_method_accepts_the_tuple_form_of_a_mapping_function() -> None:
    """Default limits (-inf, 0] give normalization factor one, so deficits equal measures.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents tuple-returning response methods from losing separate measure groups.
    """

    class TupleMapping:
        """Return a raw tuple of the first measure column and the remaining measure columns."""

        def response(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Return the first coordinate as performance and remaining coordinates as physical
            measures.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            tuple
                First-coordinate performance measures and remaining-coordinate physical measures,
                retaining one output row per design.
            """
            return samples[:, :1], samples[:, 1:]

    evaluation = MappingEvaluator(TupleMapping()).evaluate(np.array([[-1.0, 2.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0]], atol=1e-12)
    assert_allclose(evaluation.physical_feasibility_deficit, [[2.0]], atol=1e-12)


def test_response_method_that_returns_deficits_raises_type_error() -> None:
    """Reject a response method that returns a deficit record instead of mapping measures.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents deficit records from being accepted as mapping response measures.

    Mapping evaluation converts measures to deficits. Accepting an already converted record
    would confuse the two contracts.
    """

    class DeficitMapping:
        """Return a deficit record where raw measures are required to test contract rejection."""

        def response(self, samples: FloatArray) -> DesignEvaluation:
            """Return an intentionally incompatible deficit record from a mapping response method.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                First-coordinate performance deficits and an empty physical matrix. This is
                intentionally the wrong return type for a mapping response method.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    with pytest.raises(TypeError, match="MappingResult"):
        MappingEvaluator(DeficitMapping()).evaluate(np.array([[0.0]]))


def test_unbounded_mapping_columns_retain_raw_rejection() -> None:
    """A fully inactive requirement cannot make a rejected mapping row acceptable.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inactive mapping limits from hiding raw model rejection.
    """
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
    """Group scoring remains separate while compensation rejects either model group.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents physical rejection from replacing the separate performance score.
    """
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
    """Invalid limits, scales, or weights raise at construction, and the mapping never runs.

    Parameters
    ----------
    settings : dict
        Option mapping supplied to the constructor or selected controlled workflow.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid conversion settings from triggering mapping work.

    A configuration error must fail at construction, before any model work. The
    fast-forward evaluator applies the same check to its limits and deficit options.
    """
    calls: list[int] = []

    def mapping(rows: FloatArray) -> FloatArray:
        """Record any mapping call; none is expected.

        Parameters
        ----------
        rows : numpy.ndarray
            Controlled input rows to write or evaluate.

        Returns
        -------
        numpy.ndarray
            The supplied design matrix unchanged, after recording its row count as attempted
            mapping work.
        """
        calls.append(len(rows))
        return rows

    with pytest.raises(ValueError):
        MappingEvaluator(mapping, **settings)
    with pytest.raises(ValueError):
        FastForwardEvaluator(**settings)
    assert calls == []


def test_fast_forward_evaluator_supports_default_deficits() -> None:
    """Absent fast-forward models repeat explicitly supplied default deficits.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents missing fast-forward models from losing configured default deficits.
    """

    evaluation = FastForwardEvaluator(
        performance_default_deficit=[-1.0, -2.0],
        physical_default_deficit=-3.0,
    ).evaluate(np.array([[0.0], [1.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0, -2.0], [-1.0, -2.0]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[-3.0], [-3.0]])


def test_fast_forward_numeric_config_is_snapshotted_and_pickle_remains_read_only() -> None:
    """Changes to caller arrays cannot alter the read-only evaluator's effective deficits.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents caller mutation or pickle restoration from changing evaluator options.
    """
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
    """Read-only numeric evaluator options have exact, unambiguous value equality.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents evaluator equality from ignoring numeric content or array shape.
    """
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
    """Independent default snapshots compare equal despite matching normalization sentinels.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents matching unavailable normalization markers from breaking value equality.
    """
    assert FastForwardEvaluator() == FastForwardEvaluator()


class _BoundaryPredictor:
    """Predict the requirement boundary 0 for every design."""

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return one zero measure for each design.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        numpy.ndarray
            One predicted measure column per design: the constant zero or -4 defined by this
            predictor.
        """
        return np.zeros((len(samples), 1))


_UNIT_RANGE = np.array([[0.0], [1.0]])


@pytest.mark.parametrize("physical", [False, True])
def test_out_of_range_fast_forward_row_is_rejected_with_positive_infinity(physical: bool) -> None:
    """A design outside the trusted range gets ``+inf`` in every column of its group.

    Parameters
    ----------
    physical : bool
        Whether to exercise the physical model group instead of the performance model group.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents out-of-range fast-forward rows from becoming valid boundary predictions.

    The boundary prediction 0 would satisfy its requirement with deficit 0, but the query 2
    lies outside the trusted range [0, 1]. The row is not predicted, and the evaluation
    reports it as model rejected.
    """
    evaluator = FastForwardEvaluator(
        physical_model=_BoundaryPredictor() if physical else None,
        performance_model=None if physical else _BoundaryPredictor(),
        physical_trusted_range=_UNIT_RANGE if physical else None,
        performance_trusted_range=None if physical else _UNIT_RANGE,
    )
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
    """A skipped row gets ``+inf`` even when its requirement has no active limit.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inactive requirements from hiding out-of-range model rejection.
    """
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
        """Return a finite negative measure, or raise for a design outside [0, 1].

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        numpy.ndarray
            One predicted measure column per design: the constant zero or -4 defined by this
            predictor.
        """
        if np.any((samples < 0.0) | (samples > 1.0)):
            raise ValueError("the predictor has no estimate outside its training range")
        return np.full((len(samples), 1), -4.0)


def test_fast_forward_range_masks_mark_the_predicted_rows() -> None:
    """Only the in-range row reaches the refusing predictor; the other row is rejected.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents trusted-range masks from passing outside rows to a refusing predictor.

    Without a trusted range, the predictor would raise for the design 2 and stop the batch.
    """
    result = FastForwardEvaluator(
        performance_model=_RangeLimitedPredictor(),
        performance_deficit_options=MeasureDeficitOptions(normalization_factor=1.0),
        performance_trusted_range=_UNIT_RANGE,
    ).evaluate(np.array([[0.5], [2.0]]))
    metadata = cast(FastForwardEvaluationMetadata, result.metadata)
    np.testing.assert_array_equal(metadata.performance_prediction_range_valid, [True, False])
    assert metadata.physical_prediction_range_valid is None
    np.testing.assert_allclose(result.performance_deficit, [[-4.0], [np.inf]], atol=1e-12)
    with pytest.raises(ValueError, match="training range"):
        FastForwardEvaluator(performance_model=_RangeLimitedPredictor()).evaluate(
            np.array([[0.5], [2.0]])
        )


def test_empty_trusted_range_rejects_every_design_and_invalid_ranges_raise() -> None:
    """The box [inf; -inf] contains no design; NaN or a wrong width is malformed.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents empty or malformed trusted ranges from being interpreted as valid domains.
    """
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
    """A trusted range without the model of its response group is an input error.

    Parameters
    ----------
    settings : dict[str, FloatArray]
        One trusted range and the default deficit of the same group, without its model.
    message : str
        Expected error message, which names the evaluator field.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    A trusted range restricts which designs reach a model. A default deficit has no
    prediction, so the range would change nothing.

    Regression: A trusted range without its model is silently accepted.
    """
    with pytest.raises(ValueError, match=message):
        FastForwardEvaluator(**settings)  # type: ignore[arg-type]
