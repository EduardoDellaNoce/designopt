"""Regression tests for mapping and evaluator composition.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable
from typing import cast

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import (
    CallableMapping,
    CallableMappingOutput,
    ContinuousVariableMapping,
    FixedVariableMapping,
    SurrogateMapping,
    SurrogateMappingOutput,
)
from designopt.sso import (
    FastForwardEvaluator,
    MappingEvaluationOutput,
    MappingEvaluator,
    MeasureDeficitOptions,
)
from designopt.surrogate import LinearSurrogate, Prediction


class MappingEvaluatorBehaviorTests(unittest.TestCase):
    """Exercise mappings and evaluator options through their end-to-end contracts."""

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
        """Ordinary callables use tuple outputs plus asymmetric normalized weights."""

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

    def test_callable_default_and_separate_feasibility_outputs(self) -> None:
        """Default feasibility repeats by row and a separate function can return details."""

        sample = np.array([[1.0], [2.0]])
        default_mapping = CallableMapping(
            lambda designs: designs,
            default_feasibility=[-2.0, -3.0],
        )
        default_result = default_mapping.response(sample)
        assert default_result.physical_feasibility is not None
        assert_allclose(default_result.physical_feasibility, [[-2.0, -3.0], [-2.0, -3.0]])

        separate_mapping = CallableMapping(
            lambda designs, scale: (designs * scale, None, "performance output"),
            parameters=2.0,
            parameter_mode="single",
            feasibility_function=lambda designs, offset: (
                designs + offset,
                "feasibility output",
            ),
            feasibility_parameters=3.0,
            feasibility_parameter_mode="single",
        )
        separate_result = separate_mapping.response(sample)
        assert separate_result.performance is not None
        assert separate_result.physical_feasibility is not None
        assert_allclose(separate_result.performance, [[2.0], [4.0]])
        assert_allclose(separate_result.physical_feasibility, [[4.0], [5.0]])
        output = cast(CallableMappingOutput, separate_result.metadata)
        self.assertEqual(output.system_output, "performance output")
        self.assertEqual(output.physical_feasibility_output, "feasibility output")

        system_feasibility = CallableMapping(
            lambda designs: (designs, -designs),
            feasibility_function=lambda designs: np.full_like(designs, 99.0),
        ).response(sample)
        assert system_feasibility.physical_feasibility is not None
        assert_allclose(system_feasibility.physical_feasibility, [[-1.0], [-2.0]])

    def test_surrogate_mapping_is_an_end_to_end_fast_forward_mapping(self) -> None:
        """Surrogate predictions retain prediction details through MappingEvaluator."""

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

    def test_fast_forward_evaluator_supports_default_deficits(self) -> None:
        """Absent fast-forward models repeat explicitly supplied default deficits."""

        evaluation = FastForwardEvaluator(
            performance_default_deficit=[-1.0, -2.0],
            physical_default_deficit=-3.0,
        ).evaluate(np.array([[0.0], [1.0]]))
        assert_allclose(evaluation.performance_deficit, [[-1.0, -2.0], [-1.0, -2.0]])
        assert_allclose(evaluation.physical_feasibility_deficit, [[-3.0], [-3.0]])

    def test_fast_forward_evaluator_marks_extrapolated_good_prediction_bad(self) -> None:
        """Range validity rejects extrapolation while preserving raw predicted deficits."""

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

    def test_fixed_mapping_transforms_all_related_design_data(self) -> None:
        """Boolean-mask construction also transforms bounds, starts, and components."""

        mapping = FixedVariableMapping.from_mask(
            CallableMapping(lambda sample: sample),
            np.array([False, True, False, True]),
            [10.0, 20.0],
        )
        transformed = mapping.transform_design_data(
            lower_bound=[0.0, 1.0, 2.0, 3.0],
            upper_bound=[4.0, 5.0, 6.0, 7.0],
            initial_design=[0.5, 1.5, 2.5, 3.5],
            component_indices=([0, 1], [2, 3], [1, 3]),
        )
        assert transformed.lower_bound is not None
        assert transformed.upper_bound is not None
        assert transformed.initial_design is not None
        assert_allclose(transformed.lower_bound, [0.0, 2.0])
        assert_allclose(transformed.upper_bound, [4.0, 6.0])
        assert_allclose(transformed.initial_design, [0.5, 2.5])
        assert_array_equal(transformed.component_indices[0], [0])
        assert_array_equal(transformed.component_indices[1], [1])
        self.assertEqual(transformed.component_indices[2].size, 0)

    def test_continuous_mapping_setup_expands_nodes_and_components(self) -> None:
        """Design-space construction returns transformed data and callable functions."""

        def response(functional_sample: object) -> np.ndarray:
            rows = cast(list[tuple[Callable[[object], np.ndarray], ...]], functional_sample)
            return np.array(
                [[row[0](0.5), row[1](10.0)] for row in rows],
                dtype=float,
            )

        setup = ContinuousVariableMapping.from_design_spaces(
            response,
            [[0.0, 10.0], [1.0, 20.0]],
            [[-1.0, 2.0], [1.0, 4.0]],
            [0.0, 3.0],
            number_of_free_interpolation_nodes=[2, 1],
            component_indices=([0, 1], [1]),
        )
        assert_allclose(setup.functional_bounds, [[-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]])
        assert_allclose(setup.initial_design, [0.0, 0.0, 3.0])
        assert_array_equal(setup.component_indices[0], [0, 1, 2])
        assert_array_equal(setup.component_indices[1], [2])
        result = setup.mapping.response(np.array([[0.0, 2.0, 3.0]]))
        assert result.performance is not None
        assert_allclose(result.performance, [[1.0, 3.0]])

        legacy_setup = ContinuousVariableMapping.from_design_spaces(
            response,
            [[0.0, 10.0], [1.0, 20.0]],
            [[-1.0, 2.0], [1.0, 4.0]],
            [0.0, 3.0],
            number_of_stencils=[2, 1],
        )
        assert_allclose(legacy_setup.mapping.parameter_points[0], [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "specify either"):
            ContinuousVariableMapping.from_design_spaces(
                response,
                [[0.0, 10.0], [1.0, 20.0]],
                [[-1.0, 2.0], [1.0, 4.0]],
                [0.0, 3.0],
                number_of_free_interpolation_nodes=[2, 1],
                number_of_stencils=[2, 1],
            )


if __name__ == "__main__":
    unittest.main()
