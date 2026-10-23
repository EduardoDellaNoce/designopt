"""Protect real scalar domains before Python protocols can discard imaginary parts or accept Boolean controls."""

from collections.abc import Callable
from typing import cast
import unittest
import warnings

import numpy as np

from designopt_rust import (
    ConstraintResiduals, DesignBox, DesignEvaluation, Ellipsoid, LinearProgram, Prediction,
    Surrogate, XRayDomain, expand_fixed_variables, limited_memory_bfgs, measure_to_deficit,
    optimize_box, optimize_constrained, optimize_gradient, optimize_population, pattern_search,
    sample_box,
)
from designopt_rust.contracts import (
    BoxOptimizationResult, ConstrainedOptimizationResult, FloatArray, GradientOptimizationResult,
    Objective, PatternSearchResult, PointOptimizationResult, PopulationResult,
)


class CheckedScalarBoundaryBehavior(unittest.TestCase):
    """Keep scalar and array contracts distinct across native callback and control boundaries."""

    def test_scalar_callbacks_reject_complex_boolean_and_nonscalar_values_before_conversion(self) -> None:
        """Every exposed scalar solver rejects invalid observations without NumPy complex-cast warnings."""
        bounds = DesignBox([-1.0], [1.0])
        actions: list[tuple[str, Callable[[Objective], PointOptimizationResult | PatternSearchResult | GradientOptimizationResult | PopulationResult | ConstrainedOptimizationResult]]] = [
            ("limited-memory", lambda scalar: limited_memory_bfgs(scalar, [0.5], bounds)),
            ("pattern", lambda scalar: pattern_search(scalar, [0.5], bounds)),
            ("gradient", lambda scalar: optimize_gradient("steepest_descent", scalar, [0.5], bounds)),
            ("population", lambda scalar: optimize_population("particle_swarm", scalar, bounds)),
            ("constrained", lambda scalar: optimize_constrained("penalty", scalar,
                lambda point: ConstraintResiduals([-1.0]), [0.5], bounds, inequality_tolerances=[0.0])),
        ]
        invalid_values = (True, np.bool_(True), np.complex128(1.0 + 2.0j), np.array([1.0]), np.array(1.0 + 0.0j))
        for bad in invalid_values:
            def invalid_scalar(point: FloatArray) -> float:
                """Return an intentionally mistyped runtime value without converting the fixture."""
                return cast(float, bad)

            for name, action in actions:
                with self.subTest(value=repr(bad), method=name), warnings.catch_warnings(record=True) as emitted:
                    with self.assertRaises(TypeError):
                        action(invalid_scalar)
                    self.assertEqual(emitted, [])

            def invalid_measure(box: DesignBox, fraction: float) -> float:
                """Return an invalid measure through a scalar callback with a distinct native signature."""
                return cast(float, bad)

            with self.assertRaises(TypeError):
                optimize_box(lambda samples: DesignEvaluation(-np.ones((samples.shape[0], 1))), bounds,
                    bounds, options={"number_samples": 2}, measure=invalid_measure)

    def test_direct_and_nested_controls_reject_scalar_coercion_and_boolean_integer_counts(self) -> None:
        """Programs, fixed coordinates, optional budgets, seeds, indices, and float options use checked extraction."""
        bounds = DesignBox([-1.0], [1.0])
        bad_float = cast(float, np.complex128(0.1 + 2.0j))
        actions: list[Callable[[], FloatArray | DesignBox | LinearProgram | PointOptimizationResult | BoxOptimizationResult | XRayDomain | tuple[FloatArray, FloatArray]]] = [
            lambda: bounds.grow(bounds, cast(float, True)),
            lambda: LinearProgram([1.0], [-1.0], [1.0], constant=bad_float),
            lambda: expand_fixed_variables(np.empty((1, 0)), [cast(float, True)]),
            lambda: sample_box(bounds, cast(int, True)),
            lambda: sample_box(bounds, 1, seed=cast(int, np.bool_(True))),
            lambda: limited_memory_bfgs(lambda point: float(point[0] ** 2), [0.5], bounds, options={"gradient_step": bad_float}),
            lambda: limited_memory_bfgs(lambda point: float(point[0] ** 2), [0.5], bounds, options={"max_evaluations": cast(int, True)}),
            lambda: optimize_box(lambda samples: DesignEvaluation(-np.ones((samples.shape[0], 1))), bounds,
                bounds, options={"exploration_samples": [cast(int, True)]}),
            lambda: measure_to_deficit([[0.0]], normalization_factor=True),
            lambda: XRayDomain(DesignBox([0.0, 0.0], [1.0, 1.0]), DesignBox([0.2, 0.2], [0.4, 0.4]), ["p"], batch_size=cast(int, True)),
        ]
        for action in actions:
            with self.subTest(action=action), self.assertRaises(TypeError):
                action()
        with self.assertRaises(TypeError):
            Surrogate("gaussian_process", options={"length_scale_bounds": (bad_float, 1.0)})
        with self.assertRaises(TypeError):
            Ellipsoid([0.0], [1.0]).classify([[0.0]], tolerance=cast(float, True))

    def test_real_zero_dimensional_scalars_and_documented_boolean_arrays_remain_supported(self) -> None:
        """Checked scalar inputs preserve normal real values and exact integer controls."""
        bounds = DesignBox([0.0], [1.0])
        samples = sample_box(bounds, cast(int, np.array(2)), seed=cast(int, np.int64(4)))
        self.assertEqual(samples.shape, (2, 1))
        result = limited_memory_bfgs(lambda point: cast(float, np.array(0.125)), [0.5], bounds,
            options={"max_iterations": 0})
        self.assertEqual(result["objective_value"], 0.125)
        boolean_box = DesignBox(np.array([False]), np.array([True]))
        np.testing.assert_array_equal(boolean_box.as_array(), [[0.0], [1.0]])
        deficits, factors = measure_to_deficit([[0.0]], normalization_factor=np.array([True]))
        np.testing.assert_array_equal(deficits, [[0.0]])
        np.testing.assert_array_equal(factors, [1.0])

    def test_prediction_input_errors_remain_distinct_from_generated_numerical_failure(self) -> None:
        """Malformed user prediction records raise ValueError; overflowing native predictions raise RuntimeError."""
        invalid_predictions: list[Callable[[], Prediction]] = [
            lambda: Prediction([[float("nan")]]),
            lambda: Prediction([[0.0]], [[-1.0]], "latent"),
            lambda: Prediction([[0.0]], [[float("inf")]], "latent"),
            lambda: Prediction([[0.0]], [[1.0], [1.0]], "latent"),
        ]
        for constructor in invalid_predictions:
            with self.subTest(constructor=constructor), self.assertRaises(ValueError):
                constructor()
        model = Surrogate("polynomial", options={"degree": 2})
        model.fit([[0.0], [1.0], [2.0]], [[0.0], [1.0], [4.0]])
        with self.assertRaises(RuntimeError):
            model.predict([[1e308]])


if __name__ == "__main__":
    unittest.main()
