"""Check engineering model outputs against analytic physics and scaling invariants.

Verify bead travel time, crash measures, quadrotor costs and feasibility, truss
responses, and
objective constraints.

unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

import designopt.truss.models as truss_examples
import examples.application_examples.engineering_applications as analytical
import examples.application_examples.quadrotor_uav as quadrotor
import examples.simple_examples.point_optimization as point_examples


class AnalyticalApplicationTests(unittest.TestCase):
    """Check bead-slide and car-crash behavior."""

    def test_car_crash_models_return_energy_acceleration_and_force_residuals(self) -> None:
        """Both input parameterizations produce the same three measures."""

        design_2d = np.array([[350e3, 350e3], [300e3, 400e3]])
        result_2d = analytical.car_crash_2d(design_2d, [2000.0, 0.3, 0.3, 15.6])
        np.testing.assert_allclose(
            result_2d,
            np.array([[33_360.0, 175.0, 0.0], [33_360.0, 200.0, -100_000.0]]),
        )

        design_5d = np.array([[350e3, 350e3, 2000.0, 0.3, 0.3], [300e3, 400e3, 1500.0, 0.2, 0.4]])
        result_5d = analytical.car_crash_5d(design_5d, 15.6)
        np.testing.assert_allclose(
            result_5d,
            np.array([[33_360.0, 175.0, 0.0], [-37_480.0, 266.6666666666667, -100_000.0]]),
        )

    def test_brachistochrone_solution_connects_endpoints_and_drives_slide(self) -> None:
        """The solved cycloid has zero endpoint error and finite numerical travel time."""

        solution = analytical.solve_brachistochrone(10.0, 5.0)
        errors = analytical.brachistochrone_endpoint_squared_error(
            [solution.radius, solution.terminal_angle], [10.0, 5.0]
        )
        np.testing.assert_allclose(errors, 0.0, atol=1e-20)
        np.testing.assert_allclose(
            solution.absolute_height(np.array([0.0, 10.0])),
            [5.0, 0.0],
            atol=2e-13,
        )
        numerical = analytical.bead_slide_time(
            [solution.absolute_height], np.array([10.0, 5.0, 1001.0])
        )
        self.assertEqual(numerical.shape, (1,))
        self.assertAlmostEqual(float(numerical[0]), solution.travel_time, delta=2e-4)


class QuadrotorApplicationTests(unittest.TestCase):
    """Check the unmanned aerial vehicle (UAV) physics, catalogues, costs, and fleet scaling."""

    def test_reference_design_has_clearance_geometry_and_feasible_components(self) -> None:
        """The documented 13-variable reference design matches cross-language values."""

        result = quadrotor.run()
        np.testing.assert_allclose(
            result.performance,
            [[5.17616065, 68.97675132, 49.17979463, 0.0, 12.07106781]],
            rtol=2e-9,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            result.physical_feasibility,
            [[-11.67723947, -0.98517833, -9.17720670, -32.92721549, -0.52476500]],
            rtol=2e-8,
            atol=1e-8,
        )

    def test_individual_design_prepends_five_economy_scaled_costs(self) -> None:
        """Fleet output places component costs before system performance measures."""

        result = quadrotor.drone_individual_design_model(
            quadrotor.reference_design(),
            payload_mass=200.0,
            number_units=10,
            economies_of_scale_factor=-0.1,
        )
        self.assertEqual(result.performance.shape, (1, 10))
        self.assertEqual(result.physical_feasibility.shape, (1, 5))
        self.assertTrue(np.all(result.performance[:, :5] > 0.0))
        np.testing.assert_allclose(result.performance[:, 5:], quadrotor.run().performance)
        single = quadrotor.drone_individual_design_model(
            quadrotor.reference_design(),
            payload_mass=200.0,
            number_units=1,
            economies_of_scale_factor=0.0,
        )
        # Catalogue fits at the reference design, including four motors/propellers.
        np.testing.assert_allclose(
            single.performance[0, :5],
            [105.8902119533876, 87.858, 157.433001599407, 82.8971, 10.701479997535305],
            rtol=1e-12,
            atol=1e-10,
        )
        # Economy scaling uses total component count: 40 motors, ten other components.
        np.testing.assert_allclose(
            result.performance[0, :5] / single.performance[0, :5],
            [10 * 40**-0.1, 10**0.9, 10**0.9, 10**0.9, 10 * 40**-0.1],
            rtol=1e-12,
        )


class TrussApplicationTests(unittest.TestCase):
    """Check all three distinct truss-design application model families."""

    def test_constant_continuous_bars_reduce_to_parallel_axial_stiffness(self) -> None:
        """One division has the exact formula-based E*A/L response, with Young's modulus E, area A,
        and
        length L.
        """

        result = truss_examples.two_bar_continuous_area_stiffness(
            np.array([[0.1, 0.2]]),
            lengths=(1.0, 1.0),
            young_moduli=(45e9, 45e9),
            interpolation_points=101,
        )
        np.testing.assert_allclose(result, [13.5e9])
        full_result = truss_examples.two_bar_continuous_stiffness(
            np.array([[45e9, 0.1, 45e9, 0.2]]),
            lengths=(1.0, 1.0),
            interpolation_points=101,
        )
        np.testing.assert_allclose(full_result, result)

    def test_full_fixed_and_dependent_bar_property_models_agree(self) -> None:
        """The wrapper variants expand material properties without changing mechanics."""

        definition = truss_examples.two_bar_definition()
        per_element_full = [0.02, 0.002, 200e9, 7800.0, 250e6]
        full = truss_examples.evaluate_truss_bar_properties(
            np.array([per_element_full * 2]), definition
        )
        reduced = np.array([[0.02, 0.002, 200e9] * 2])
        fixed = truss_examples.evaluate_truss_bar_properties_fixed_material(
            reduced,
            definition,
            density=7800.0,
            yield_strength=250e6,
        )
        dependent = truss_examples.evaluate_truss_bar_properties_dependent_material(
            reduced,
            definition,
            density_estimator=lambda modulus: np.full_like(modulus, 7800.0),
            yield_strength_estimator=lambda modulus: np.full_like(modulus, 250e6),
        )
        np.testing.assert_allclose(fixed.performance, full.performance)
        np.testing.assert_allclose(dependent.performance, full.performance)
        np.testing.assert_allclose(full.physical_feasibility, [[-0.018, -0.018]])

    def test_movable_node_model_reconstructs_geometry_and_optional_outputs(self) -> None:
        """Missing coordinates, represented by not-a-number (NaN), are filled for each sample.
        Unavailable mass and buckling use -inf.
        """

        base = truss_examples.two_bar_definition(load=-1000.0)
        movable = truss_examples.TrussApplicationDefinition(
            np.array([[0.0, 0.0], [0.0, 1.0], [np.nan, np.nan]]),
            base.prescribed_displacements,
            base.node_forces,
            base.connectivity,
        )
        no_optional = truss_examples.evaluate_movable_node_truss(
            np.array([[1.0, 0.5]]),
            movable,
            cross_section_areas=1e-3,
            young_moduli=200e9,
        )
        self.assertEqual(no_optional.shape, (1, 6))
        self.assertTrue(np.isneginf(no_optional[0, 1]))
        self.assertTrue(np.all(np.isneginf(no_optional[0, -2:])))
        # Two symmetric bars have L=sqrt(5)/2 and vertical stiffness 2EA/(5L).
        np.testing.assert_allclose(
            no_optional[0, [0, 2, 3]],
            [5 * np.sqrt(5) / 800_000, 500_000 * np.sqrt(5), 500_000 * np.sqrt(5)],
            rtol=1e-12,
            atol=1e-10,
        )
        complete = truss_examples.evaluate_movable_node_truss(
            np.array([[1.0, 0.5]]),
            movable,
            cross_section_areas=1e-3,
            young_moduli=200e9,
            density=7800.0,
            moments_of_inertia=1e-7,
        )
        self.assertTrue(np.all(np.isfinite(complete)))
        np.testing.assert_allclose(complete[0, [0, 2, 3]], no_optional[0, [0, 2, 3]], rtol=1e-12)
        np.testing.assert_allclose(complete[0, 1], 7.8 * np.sqrt(5), rtol=1e-12)
        np.testing.assert_allclose(
            complete[0, -2:],
            [np.sqrt(5) / (32 * np.pi**2), 0.0],
            rtol=1e-12,
            atol=1e-12,
        )


class PointProblemFamilyTests(unittest.TestCase):
    """Check consolidated objectives and constraint definitions."""

    def test_all_objective_families_have_their_known_minimum(self) -> None:
        """Known minima give zero. A displaced paraboloid design gives a positive response."""

        self.assertAlmostEqual(float(point_examples.himmelblau(np.array([[3.0, 2.0]]))[0]), 0.0)
        np.testing.assert_allclose(
            point_examples.weighted_paraboloid(np.array([[1.5, 2.0], [0.5, 1.5]])),
            [0.0, 2.25],
        )
        self.assertAlmostEqual(
            float(point_examples.weighted_paraboloid(np.array([[1.5, 2.0, 3.0, 4.0]]))[0]),
            0.0,
        )

    def test_constrained_problem_factories_preserve_residual_signs(self) -> None:
        """Nonpositive constraint residuals identify feasible designs."""

        rosenbrock = point_examples.make_problem("rosenbrock_constrained")
        assert rosenbrock.constraints is not None
        np.testing.assert_allclose(
            rosenbrock.constraints.evaluate([[0.25, 1.0]]).inequality,
            [[-0.25]],
        )
        himmelblau = point_examples.make_problem("himmelblau_constrained")
        assert himmelblau.constraints is not None
        np.testing.assert_allclose(
            himmelblau.constraints.evaluate([[-1.0, 1.0]]).inequality,
            [[-1.0, -1.0]],
        )


if __name__ == "__main__":
    unittest.main()
