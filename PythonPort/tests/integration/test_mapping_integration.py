"""Check surrogate mapping and evaluator composition across packages.

Use linear predictions to verify deficits, metadata retention, and prediction-range handling.
The fitted response is y=2x, so its normalized deficits have independent analytic values.

unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from typing import cast

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import (
    SurrogateMapping,
    SurrogateMappingOutput,
)
from designopt.sso import (
    FastForwardEvaluator,
    MappingEvaluationOutput,
    MappingEvaluator,
)
from designopt.surrogate import LinearSurrogate, Prediction


class MappingEvaluatorIntegrationTests(unittest.TestCase):
    """Check surrogate predictions, evaluation deficits, metadata, and extrapolation handling."""

    def test_surrogate_mapping_is_an_end_to_end_fast_forward_mapping(self) -> None:
        """Verify that surrogate predictions retain prediction details through MappingEvaluator."""

        performance_model = LinearSurrogate().fit(
            np.array([[0.0], [1.0], [2.0]]),
            np.array([[0.0], [2.0], [4.0]]),
        )
        mapping = SurrogateMapping(
            performance_model=performance_model,
            default_feasibility=-1.0,
        )
        evaluation = MappingEvaluator(mapping, performance_upper=3.0).evaluate(
            np.array([[1.0], [2.0]])
        )
        assert_allclose(evaluation.performance_deficit, [[-1.0 / 3.0], [1.0 / 3.0]])
        assert_allclose(evaluation.physical_feasibility_deficit, [[-1.0], [-1.0]])
        output = cast(MappingEvaluationOutput, evaluation.metadata)
        surrogate_output = cast(SurrogateMappingOutput, output.bottom_up_mapping_output)
        self.assertIsInstance(surrogate_output.performance_output, Prediction)
        self.assertIsNone(surrogate_output.physical_feasibility_output)

    def test_fast_forward_evaluator_marks_extrapolated_good_prediction_bad(self) -> None:
        """Verify that range validity rejects extrapolation while preserving raw predicted
        deficits.
        """

        model = LinearSurrogate().fit(
            np.array([[0.0], [1.0], [2.0]]),
            np.array([[0.0], [2.0], [4.0]]),
        )
        evaluation = FastForwardEvaluator(
            performance_model=model,
            performance_upper=4.0,
            treat_designs_outside_prediction_range_as_bad=True,
        ).evaluate(np.array([[1.0], [-1.0]]))
        assert_allclose(evaluation.metadata.raw_performance_deficit, [[-0.5], [-1.5]], atol=1e-12)
        assert_array_equal(evaluation.metadata.performance_prediction_range_valid, [True, False])
        assert_allclose(evaluation.performance_deficit[:, 0], [-0.5, -1.5], atol=1e-12)
        self.assertTrue(np.isneginf(evaluation.performance_deficit[0, 1]))
        self.assertGreater(evaluation.performance_deficit[1, 1], 0.0)
