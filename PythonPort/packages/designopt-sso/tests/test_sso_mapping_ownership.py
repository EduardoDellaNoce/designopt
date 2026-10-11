"""Test mapping and evaluator composition through performance and physical deficits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from typing import cast

import numpy as np
from numpy.testing import assert_allclose

from designopt.core import (
    CallableMapping,
)
from designopt.sso import (
    FastForwardEvaluator,
    MappingEvaluationOutput,
    MappingEvaluator,
    MeasureDeficitOptions,
)


class MappingEvaluatorBehaviorTests(unittest.TestCase):
    """Preserve separate performance and physical channels, metadata, and deficit policies."""

    def test_mapping_object_preserves_separate_measures_and_metadata(self) -> None:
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
        self.assertIs(output.bottom_up_mapping_output, metadata)
        assert_allclose(output.performance_normalization_factor, [1.0])
        assert_allclose(output.physical_feasibility_normalization_factor, [1.0])

    def test_callable_preserves_response_tuple_and_applies_deficit_options(self) -> None:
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

    def test_fast_forward_evaluator_supports_default_deficits(self) -> None:
        """Absent fast-forward models repeat explicitly supplied default deficits."""

        evaluation = FastForwardEvaluator(
            performance_default_deficit=[-1.0, -2.0],
            physical_default_deficit=-3.0,
        ).evaluate(np.array([[0.0], [1.0]]))
        assert_allclose(evaluation.performance_deficit, [[-1.0, -2.0], [-1.0, -2.0]])
        assert_allclose(evaluation.physical_feasibility_deficit, [[-3.0], [-3.0]])
