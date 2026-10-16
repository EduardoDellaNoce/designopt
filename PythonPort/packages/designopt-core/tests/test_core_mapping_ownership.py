"""Check mapping composition and evaluator output validation.

Controlled supplied functions verify default measures, fixed-variable expansion, and
functional-variable construction.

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
)


class MappingEvaluatorBehaviorTests(unittest.TestCase):
    """Check public behavior implemented by this package."""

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

    def test_mapping_records_have_one_name_per_output_group(self) -> None:
        """``performance`` and ``number_of_free_interpolation_nodes`` replace the removed alias names."""

        result = CallableMapping(lambda sample: sample[:, :1]).response(np.zeros((1, 2)))
        for removed in ("performance_measure", "physical_feasibility_measure"):
            with self.subTest(removed=removed), self.assertRaisesRegex(AttributeError, removed):
                getattr(result, removed)
        with self.assertRaisesRegex(TypeError, "number_of_stencils"):
            ContinuousVariableMapping.from_design_spaces(  # type: ignore[call-arg]
                lambda rows: np.zeros((len(cast(list[object], rows)), 1)),
                [[0.0], [1.0]],
                [[-1.0], [1.0]],
                [0.0],
                number_of_stencils=2,
            )
