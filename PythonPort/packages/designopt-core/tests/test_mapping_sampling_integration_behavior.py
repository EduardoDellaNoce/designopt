"""Check mapping validation, sampling domains, and integration results.

Controlled mapping, sampling, and integration inputs verify output shapes, numeric domains, and
supplied function failures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose

from designopt.core import CallableMapping, FixedVariableMapping
from designopt.core.geometry import Box
from designopt.core.integrate import RungeKuttaMethod, integrate_runge_kutta
from designopt.core.sampling import (
    HitAndRunOptions,
    full_factorial_sample,
    latin_hypercube_sample,
    point_hit_and_run_sample,
    random_sample,
)
from designopt.core.validation import (
    is_binary_label_array,
    is_valid_component_index,
    is_valid_design_box,
)


class MappingBoundaryBehaviorTests(unittest.TestCase):
    """Check mapping construction and supplied function output validation."""

    def test_callable_configuration_fails_at_construction(self) -> None:
        """Invalid supplied functions and call modes are rejected before evaluation."""

        with self.assertRaisesRegex(TypeError, "system_function"):
            CallableMapping(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "feasibility_function"):
            CallableMapping(lambda sample: sample, feasibility_function=object())  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "parameter_mode"):
            CallableMapping(lambda sample: sample, parameter_mode="retry")
        with self.assertRaisesRegex(TypeError, "feasibility_parameter_mode"):
            CallableMapping(
                lambda sample: sample,
                feasibility_parameter_mode=1,  # type: ignore[arg-type]
            )

    def test_callable_errors_are_not_retried_or_reinterpreted(self) -> None:
        """Propagate an error raised inside the user function without retrying the supplied
        function.
        """

        calls = 0
        failure = RuntimeError("controlled mapping failure")

        def fail_once(_sample: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            raise failure

        mapping = CallableMapping(fail_once)
        with self.assertRaises(RuntimeError) as caught:
            mapping.response(np.array([[1.0]]))
        self.assertIs(caught.exception, failure)
        self.assertEqual(calls, 1)

    def test_callable_rejects_complex_and_nan_boundaries(self) -> None:
        """Reject complex values before conversion and reject malformed NaN callback values."""

        with self.assertRaisesRegex(ValueError, "real values"):
            CallableMapping(lambda sample: sample.astype(complex) + 1j).response(np.array([[1.0]]))
        with self.assertRaisesRegex(ValueError, "NaN"):
            CallableMapping(lambda _sample: np.array([[np.nan]])).response(np.array([[1.0]]))
        with self.assertRaisesRegex(ValueError, "real values"):
            CallableMapping(
                lambda sample: sample,
                default_feasibility=np.array([1.0 + 1.0j]),
            ).response(np.array([[1.0]]))

    def test_fixed_mapping_rejects_lossy_integer_coercions(self) -> None:
        """Reject fractional and Boolean values before they can become dimension indices."""

        base = CallableMapping(lambda sample: sample)
        for invalid_indices in ([0.5], [True], [np.inf], [1.0 + 1.0j]):
            with (
                self.subTest(invalid_indices=invalid_indices),
                self.assertRaisesRegex(ValueError, "fixed_indices"),
            ):
                FixedVariableMapping(base, 2, invalid_indices, [1.0])
        for invalid_dimension in (True, 2.5):
            with (
                self.subTest(invalid_dimension=invalid_dimension),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                FixedVariableMapping(base, invalid_dimension, [0], [1.0])  # type: ignore[arg-type]


class ValidationPredicateBehaviorTests(unittest.TestCase):
    """Check that validation predicates return a result for malformed inputs without raising
    conversion errors.
    """

    def test_ragged_and_wrong_type_inputs_return_false(self) -> None:
        """Return validation failure for malformed containers without propagating NumPy conversion
        errors.
        """

        self.assertFalse(is_binary_label_array([[0], [0, 1]]))
        valid, message = is_valid_component_index([[0], [0, 1]], 2)
        self.assertFalse(valid)
        self.assertTrue(message)
        valid, message = is_valid_design_box([[0.0], [1.0, 2.0]])
        self.assertFalse(valid)
        self.assertIn("matrix", message)


class SamplingBehaviorTests(unittest.TestCase):
    """Check sampler validation, empty output shapes, and option-domain relationships."""

    def test_empty_sampling_is_defined_and_does_not_advance_rng(self) -> None:
        """Return the declared empty sample shape without advancing the random generator."""

        box = Box(np.zeros(2), np.ones(2))
        for sampler in (random_sample, latin_hypercube_sample, point_hit_and_run_sample):
            with self.subTest(sampler=sampler.__name__):
                actual_rng = np.random.default_rng(17)
                expected_rng = np.random.default_rng(17)
                sample = sampler(box, 0, rng=actual_rng)
                self.assertEqual(sample.shape, (0, 2))
                assert_allclose(actual_rng.random(5), expected_rng.random(5))

    def test_all_samplers_reject_dimensionless_boxes_and_boolean_counts(self) -> None:
        """Reject a zero-dimensional box as a sampling domain, although generic box construction
        permits it.
        """

        empty_box = Box(np.empty(0), np.empty(0))
        normal_box = Box(np.zeros(1), np.ones(1))
        for sampler in (random_sample, latin_hypercube_sample, point_hit_and_run_sample):
            with self.subTest(sampler=sampler.__name__):
                with self.assertRaisesRegex(ValueError, "design variable"):
                    sampler(empty_box, 1, rng=np.random.default_rng(1))
                with self.assertRaisesRegex(ValueError, "integer"):
                    sampler(normal_box, True, rng=np.random.default_rng(1))
        with self.assertRaisesRegex(ValueError, "design variable"):
            full_factorial_sample(empty_box, 1)
        with self.assertRaisesRegex(ValueError, "integer"):
            full_factorial_sample(normal_box, True)

    def test_hit_and_run_option_ordering_and_types_are_validated(self) -> None:
        """Validate radius and acceptance controls against their documented bounds."""

        invalid_options = (
            (
                {"ball_walk_minimum_radius_factor": 0.2, "ball_walk_initial_radius_factor": 0.1},
                "radius factors",
            ),
            (
                {
                    "ball_walk_minimum_acceptance_ratio": 0.8,
                    "ball_walk_maximum_acceptance_ratio": 0.2,
                },
                "minimum acceptance ratio",
            ),
            ({"ball_walk_target_acceptance_ratio": 0.0}, "acceptance ratios"),
            ({"ball_walk_ensure_in_box": 1}, "ball_walk_ensure_in_box"),
            ({"burn_in_steps": False}, "burn_in_steps"),
        )
        for option, token in invalid_options:
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, token):
                HitAndRunOptions(**option)  # type: ignore[arg-type]

    def test_sampling_callbacks_validate_boolean_cardinality(self) -> None:
        """Require a Boolean feasibility mask with one entry per candidate sample."""

        box = Box(np.zeros(1), np.ones(1))
        callbacks = (
            lambda sample: np.ones(sample.shape[0]),
            lambda _sample: np.array([True, False]),
        )
        for sampler in (random_sample, latin_hypercube_sample, point_hit_and_run_sample):
            for callback in callbacks:
                with (
                    self.subTest(sampler=sampler.__name__, callback=callback),
                    self.assertRaisesRegex(ValueError, "boolean"),
                ):
                    sampler(
                        box,
                        1,
                        rng=np.random.default_rng(2),
                        region_criterion=callback,
                        **(
                            {
                                "options": HitAndRunOptions(
                                    initial_random_draws=1,
                                    initial_line_scans=1,
                                    initial_line_scan_grid_points=1,
                                    burn_in_steps=0,
                                    thinning_steps=1,
                                )
                            }
                            if sampler is point_hit_and_run_sample
                            else {}
                        ),
                    )

    def test_full_factorial_condensed_levels_avoid_boundaries(self) -> None:
        """Condensed levels form the Cartesian product of interior coordinate levels."""

        box = Box(np.array([-1.0, 10.0]), np.array([1.0, 20.0]))
        sample = full_factorial_sample(box, 4, condensed=True)
        assert_allclose(
            sorted(map(tuple, sample)),
            [
                [-1.0 / 3.0, 40.0 / 3.0],
                [-1.0 / 3.0, 50.0 / 3.0],
                [1.0 / 3.0, 40.0 / 3.0],
                [1.0 / 3.0, 50.0 / 3.0],
            ],
            atol=1e-12,
        )


class RungeKuttaBehaviorTests(unittest.TestCase):
    """Check integration against analytic constant-derivative solutions."""

    def test_each_integration_method_recovers_a_constant_derivative_solution(self) -> None:
        """Verify that each public integration method advances every state for a constant
        derivative.
        """

        for method in RungeKuttaMethod:
            with self.subTest(method=method):
                result = integrate_runge_kutta(
                    lambda state, _time: np.ones_like(state),
                    [0.0, 0.2, 1.0],
                    [1.0, -1.0],
                    method=method,
                )
                assert_allclose(
                    result.states,
                    [[1.0, -1.0], [1.2, -0.8], [2.0, 0.0]],
                    atol=1e-14,
                )

    def test_derivative_and_auxiliary_outputs_are_validated_at_every_time(self) -> None:
        """Reject wrong derivative widths and inconsistent auxiliary outputs at stored times."""

        with self.assertRaisesRegex(ValueError, "derivative"):
            integrate_runge_kutta(
                lambda _state, _time: np.ones(2),
                [0.0, 1.0],
                [1.0],
            )

        def inconsistent_output(state: np.ndarray, time: float) -> tuple[np.ndarray, object]:
            output: object = state if time == 0.0 else np.nan
            return np.ones_like(state), output

        with self.assertRaisesRegex(ValueError, "auxiliary"):
            integrate_runge_kutta(inconsistent_output, [0.0, 1.0], [1.0])


if __name__ == "__main__":
    unittest.main()
