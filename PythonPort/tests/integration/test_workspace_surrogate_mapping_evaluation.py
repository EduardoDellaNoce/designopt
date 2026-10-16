"""Check that fitted surrogate models compose with the core mapping and the SSO evaluators.

A surrogate model from designopt.surrogate predicts measures. designopt.core wraps it as a
mapping, and designopt.sso converts the predictions into normalized deficits. The fitted
response is y = 2x, so its normalized deficits have independent analytic values. The fast-forward
evaluator reads the fitted training range from the model to reject extrapolated designs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import SurrogateMapping, SurrogateMappingOutput
from designopt.sso import FastForwardEvaluator, MappingEvaluationOutput, MappingEvaluator
from designopt.surrogate import LinearSurrogate, Prediction


def _doubling_model() -> LinearSurrogate:
    """Fit the exact linear response y = 2x on the training designs 0, 1, and 2."""
    return LinearSurrogate().fit(np.array([[0.0], [1.0], [2.0]]), np.array([[0.0], [2.0], [4.0]]))


def test_surrogate_mapping_retains_prediction_details_through_mapping_evaluator() -> None:
    """Predictions 2 and 4 against the upper limit 3 give deficits (2 - 3)/3 and (4 - 3)/3."""
    mapping = SurrogateMapping(performance_model=_doubling_model(), default_feasibility=-1.0)
    evaluation = MappingEvaluator(mapping, performance_upper=3.0).evaluate(np.array([[1.0], [2.0]]))
    assert_allclose(evaluation.performance_deficit, [[-1.0 / 3.0], [1.0 / 3.0]])
    assert_allclose(evaluation.physical_feasibility_deficit, [[-1.0], [-1.0]])
    output = cast(MappingEvaluationOutput, evaluation.metadata)
    surrogate_output = cast(SurrogateMappingOutput, output.bottom_up_mapping_output)
    assert isinstance(surrogate_output.performance_output, Prediction)
    assert surrogate_output.physical_feasibility_output is None


def test_fast_forward_evaluator_marks_an_extrapolated_good_prediction_bad() -> None:
    """Predictions 2 and -2 against the upper limit 4 give raw deficits -0.5 and -1.5.

    The design -1 lies outside the training range [0, 2], so its range requirement is violated.
    """
    evaluation = FastForwardEvaluator(
        performance_model=_doubling_model(),
        performance_upper=4.0,
        treat_designs_outside_prediction_range_as_bad=True,
    ).evaluate(np.array([[1.0], [-1.0]]))
    assert_allclose(evaluation.metadata.raw_performance_deficit, [[-0.5], [-1.5]], atol=1e-12)
    assert_array_equal(evaluation.metadata.performance_prediction_range_valid, [True, False])
    assert_allclose(evaluation.performance_deficit[:, 0], [-0.5, -1.5], atol=1e-12)
    assert np.isneginf(evaluation.performance_deficit[0, 1])
    assert evaluation.performance_deficit[1, 1] > 0.0
