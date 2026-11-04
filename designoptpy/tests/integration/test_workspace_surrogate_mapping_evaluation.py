# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that fitted surrogate models compose with the core mapping and the SSO evaluators.

A surrogate model from designoptpy.surrogate predicts measures. designoptpy.core wraps it as a
mapping, and designoptpy.sso converts the predictions into normalized deficits. The fitted
response is y = 2x, so its normalized deficits have independent analytic values. The fast-forward
evaluator rejects extrapolated designs outside a trusted range built from the model's training
rows.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core import SurrogateMapping, SurrogateMappingMetadata, measure_to_deficit
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import bounding_boxes
from designoptpy.sso import (
    FastForwardEvaluationMetadata,
    FastForwardEvaluator,
    MappingEvaluationMetadata,
    MappingEvaluator,
)
from designoptpy.surrogate import LinearSurrogate, Prediction


def _doubling_model() -> LinearSurrogate:
    """Fit the exact linear response y = 2x on the training designs 0, 1, and 2.

    No inputs.

    Returns
    -------
    LinearSurrogate
        A fitted LinearSurrogate with training designs 0, 1, and 2 and responses 0, 2, and
        4.

    Notes
    -----
    The affine data determine slope two and intercept zero without model approximation
    error.
    """
    return LinearSurrogate().fit(np.array([[0.0], [1.0], [2.0]]), np.array([[0.0], [2.0], [4.0]]))


def test_surrogate_mapping_retains_prediction_details_through_mapping_evaluator() -> None:
    """Predictions 2 and 4 against the upper limit 3 give deficits (2 - 3)/3 and (4 - 3)/3.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The fitted response y=2x gives predictions 2 and 4 against an upper limit of 3.

    Regression: mapping conversion losing prediction metadata or changing deficits.
    """
    mapping = SurrogateMapping(performance_model=_doubling_model(), default_feasibility=-1.0)
    evaluation = MappingEvaluator(mapping, performance_upper=3.0).evaluate(np.array([[1.0], [2.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0 / 3.0], [1.0 / 3.0]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[-1.0], [-1.0]])
    metadata = cast(MappingEvaluationMetadata, evaluation.metadata)
    response_metadata = cast(SurrogateMappingMetadata, metadata.response_metadata)
    assert isinstance(response_metadata.performance_prediction_metadata, Prediction)
    assert response_metadata.physical_feasibility_prediction_metadata is None


def test_fast_forward_evaluator_rejects_an_extrapolated_good_prediction() -> None:
    """The prediction 2 against the upper limit 4 gives the deficit (2 - 4)/4 = -0.5.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The training measures 0, 2, and 4 all satisfy the limit 4, so the documented
    satisfying-training-box recipe gives the trusted range [0, 2]. The design -1 lies
    outside it. It is not predicted and gets the rejection deficit +inf, so its good
    extrapolated prediction -2 is not trusted.

    Regression: apparently feasible extrapolated predictions bypassing the trusted training range.
    """
    model = _doubling_model()
    deficit, _ = measure_to_deficit(cast(FloatArray, model.measures), -np.inf, 4.0)
    strict_box, _ = bounding_boxes(model.design_samples, np.all(deficit <= 0.0, axis=1))
    trusted_range = np.vstack((strict_box.lower, strict_box.upper))
    assert_allclose(trusted_range, [[0.0], [2.0]], atol=0)
    evaluation = FastForwardEvaluator(
        performance_model=model,
        performance_upper=4.0,
        performance_trusted_range=trusted_range,
    ).evaluate(np.array([[1.0], [-1.0]]))
    metadata = cast(FastForwardEvaluationMetadata, evaluation.metadata)
    assert_array_equal(metadata.performance_prediction_range_valid, [True, False])
    assert_allclose(evaluation.performance_deficit, [[-0.5], [np.inf]], atol=1e-12)
