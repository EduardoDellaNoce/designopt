"""Protect grouped native derivatives, continuation filters, and separate output work."""

import unittest
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from designopt_rust import (
    OdeEvaluation, StencilDifferentiationPlan, derivative_with_low_pass_filter,
    filter_first_order, gradient_from_function_values,
    integrate_ode_runge_kutta_with_outputs, signal_derivative,
)
from designopt_rust.contracts import FloatArray


class CoreContinuationBehavior(unittest.TestCase):
    """Check native numerical evidence using small deterministic fixtures."""

    def test_stored_stencil_groups_keep_shapes_and_original_errors(self) -> None:
        """A quadratic has exact polynomial derivatives and an empty group keeps its axes."""
        plan = StencilDifferentiationPlan([[2.0]], order="hessian", options={"step_size": 0.1})
        saved = plan.evaluation_points
        saved[:] = 100.0

        def model(samples: FloatArray) -> Sequence[ArrayLike]:
            """Return squared coordinates and one available empty response group."""
            return [samples ** 2, np.empty((len(samples), 0))]

        results = plan.evaluate(model)
        np.testing.assert_allclose(results[0]["jacobian"], [[[4.0]]], atol=1e-12)
        hessian = results[0]["hessian"]
        assert hessian is not None
        np.testing.assert_allclose(hessian, [[[[2.0]]]], atol=1e-12)
        self.assertEqual(results[1]["jacobian"].shape, (1, 0, 1))
        self.assertGreater(results[0]["reciprocal_condition"], 0.0)
        recovered = plan.from_function_values(plan.evaluation_points ** 2)
        np.testing.assert_array_equal(recovered["jacobian"], results[0]["jacobian"])
        first = StencilDifferentiationPlan([[2.0]], options={"step_size": 0.1})
        layout = first.sample_layouts[0]
        coordinate = layout["coordinates"][0]
        assert coordinate is not None
        np.testing.assert_allclose(gradient_from_function_values(first.evaluation_points ** 2,
            layout["base_row"] is not None, coordinate["first_coefficients"], first.step_sizes), [[[4.0]]])
        error = LookupError("grouped callback")

        def failing(samples: FloatArray) -> Sequence[ArrayLike]:
            """Raise the same exception instance from the native callback path."""
            raise error

        with self.assertRaises(LookupError) as caught:
            plan.evaluate(failing)
        self.assertIs(caught.exception, error)

    def test_bounded_layouts_and_tiny_steps_keep_real_probe_work(self) -> None:
        """Bounds change each sample's row layout; tiny squared steps keep finite curvature."""
        plan = StencilDifferentiationPlan([[0.0], [0.5]], options={
            "step_size": 0.125, "lower_bound": 0.0, "upper_bound": 1.0,
        })
        self.assertEqual([layout["size"] for layout in plan.sample_layouts], [3, 2])
        self.assertEqual([layout["offset"] for layout in plan.sample_layouts], [0, 3])
        self.assertEqual([layout["base_row"] for layout in plan.sample_layouts], [0, None])
        np.testing.assert_allclose(plan.from_function_values(plan.evaluation_points ** 2)["jacobian"], [[[0.0]], [[1.0]]], atol=1e-12)
        tiny = StencilDifferentiationPlan([[0.0]], order="hessian", options={"step_size": 1e-160})
        values = 1e-300 * (tiny.evaluation_points / 1e-160) ** 2
        tiny_hessian = tiny.from_function_values(values)["hessian"]
        assert tiny_hessian is not None
        np.testing.assert_allclose(tiny_hessian, [[[[2e20]]]], rtol=1e-12)
        np.testing.assert_allclose(signal_derivative([0.0, 1e-300, 4e-300], 1e-160, order=2)["values"], 2e20, rtol=1e-12)

    def test_filter_chunks_and_signal_derivatives_preserve_native_rules(self) -> None:
        """Saved state reproduces one-pass filtering and an affine slope remains constant."""
        times = np.arange(5, dtype=float)
        signal = 2.0 * times + 3.0
        full = filter_first_order(signal, times, options={"time_constant": 2.0})
        first = filter_first_order(signal[:3], times[:3], options={"time_constant": 2.0})
        last = filter_first_order(signal[3:], times[3:], options={"continuation_state": first["state"]})
        np.testing.assert_array_equal(np.r_[first["values"], last["values"]], full["values"])
        np.testing.assert_allclose(derivative_with_low_pass_filter(signal, times), 2.0)
        np.testing.assert_allclose(
            derivative_with_low_pass_filter(signal, times, startup_polynomial_degree=1), 2.0,
        )
        named = filter_first_order(
            signal, times, kind="derivative", options={"startup_polynomial_degree": 1},
        )
        np.testing.assert_allclose(named["values"], 2.0)
        np.testing.assert_allclose(signal_derivative(signal, times)["values"], 2.0)
        with self.assertRaises(TypeError):
            signal_derivative(signal, True)

    def test_auxiliary_outputs_keep_counts_and_copied_records(self) -> None:
        """Output observations use stored states and count separately from derivative stages."""
        derivative = np.array([1.0])
        record = OdeEvaluation(derivative, [7.0])
        derivative[:] = 99.0
        np.testing.assert_array_equal(record.derivative, [1.0])

        def model(state: FloatArray, inputs: FloatArray, time: float) -> OdeEvaluation:
            """Advance at unit speed and observe the stored state."""
            return OdeEvaluation([1.0], state)

        result = integrate_ode_runge_kutta_with_outputs(model, [0.0, 1.0, 2.0], [0.0],
            options={"method": "forward-euler"}, output_policy="required")
        np.testing.assert_allclose(result["states"], [[0.0], [1.0], [2.0]])
        outputs = result["outputs"]
        assert outputs is not None
        np.testing.assert_allclose(outputs, result["states"])
        self.assertEqual(result["output_evaluations"], 3)
        self.assertEqual(result["evaluations"], 2)


if __name__ == "__main__":
    unittest.main()
