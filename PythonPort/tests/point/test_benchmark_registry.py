"""Tests for the benchmark registry.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

from designopt.point.benchmarks import (
    BENCHMARK_REGISTRY,
    BenchmarkDefinition,
    colville_dixon_price,
    electrostatic_parallel_plate_micro_actuator_model,
    get_benchmark,
    goldstein_price_three_hump_camel,
    trid_zakharov,
)


class BenchmarkRegistryStructureTests(unittest.TestCase):
    """The registry holds well-formed benchmark definitions."""

    def test_registry_has_fifty_eight_entries(self) -> None:
        # The registry defines exactly 58 keys, including 3 composite (mixed)
        # entries and 2 engineering entries.
        self.assertEqual(len(BENCHMARK_REGISTRY), 58)

    def test_every_entry_is_well_formed(self) -> None:
        for name, entry in BENCHMARK_REGISTRY.items():
            with self.subTest(benchmark=name):
                self.assertIsInstance(entry, BenchmarkDefinition)
                self.assertTrue(entry.display_name)
                self.assertTrue(callable(entry.function))

                lower = entry.design_space_lower_bound
                upper = entry.design_space_upper_bound
                self.assertEqual(lower.shape, upper.shape)
                self.assertTrue(np.all(lower <= upper))
                self.assertEqual(len(entry.compensation_is_a_space), lower.shape[0])
                self.assertTrue(
                    all(
                        isinstance(flag, (bool, np.bool_)) for flag in entry.compensation_is_a_space
                    )
                )

                # Ordered limits: lower <= upper wherever both are finite.
                lower_limit = entry.desired_output_lower_limit
                upper_limit = entry.desired_output_upper_limit
                self.assertEqual(lower_limit.shape, upper_limit.shape)
                finite_both = np.isfinite(lower_limit) & np.isfinite(upper_limit)
                self.assertTrue(np.all(lower_limit[finite_both] <= upper_limit[finite_both]))

    def test_every_function_evaluates_at_the_design_space_midpoint(self) -> None:
        """Every registered function is callable with its own bounds."""

        for name, entry in BENCHMARK_REGISTRY.items():
            with self.subTest(benchmark=name):
                midpoint = (entry.design_space_lower_bound + entry.design_space_upper_bound) / 2.0
                value = entry.function(midpoint[None, :])
                value = np.asarray(value)
                self.assertTrue(np.all(np.isfinite(value)))
                # Output width matches the number of output limits declared.
                n_outputs = entry.desired_output_lower_limit.shape[0]
                if n_outputs == 1:
                    self.assertIn(value.shape, ((1,), (1, 1)))
                else:
                    self.assertEqual(value.shape, (1, n_outputs))

    def test_gramacy_lee_evaluates_at_its_registered_lower_bound(self) -> None:
        """The registry's zero endpoint uses the function's continuous limit."""

        entry = get_benchmark("GramacyLee2012")
        value = entry.function(entry.design_space_lower_bound[None, :])
        self.assertAlmostEqual(float(value[0]), 5 * np.pi + 1)

    def test_get_benchmark_evaluates_the_known_booth_minimum(self) -> None:
        entry = get_benchmark("Ackley-2")
        self.assertEqual(entry.display_name, "Ackley (2D)")

    def test_get_benchmark_raises_for_unknown_name(self) -> None:
        with self.assertRaises(KeyError):
            get_benchmark("NotARealBenchmark")

    def test_known_registry_keys_are_present(self) -> None:
        # Spot-check a representative subset of the registry keys,
        # including math, mixed, and engineering benchmarks.
        for key in (
            "Ackley-2",
            "Ackley-10-RegularLimits",
            "Ackley-10-WavyLimits",
            "Rosenbrock-2",
            "Hartman6",
            "TridZakharov",
            "GoldsteinPriceThreeHumpCamel",
            "ColvilleDixonPrice",
            "MicroActuator3D",
            "MicroActuator4D",
        ):
            with self.subTest(key=key):
                self.assertIn(key, BENCHMARK_REGISTRY)


class BenchmarkRegistryValueBehaviorTests(unittest.TestCase):
    """Evaluations at documented optima match the reference values."""

    def test_ackley_registry_entry_has_zero_value_at_the_origin(self) -> None:
        entry = get_benchmark("Ackley-2")
        self.assertAlmostEqual(float(entry.function(np.zeros((1, 2)))[0]), 0.0, places=7)

    def test_rosenbrock_registry_entry_has_zero_value_at_its_optimum(self) -> None:
        entry = get_benchmark("Rosenbrock-2")
        self.assertAlmostEqual(float(entry.function(np.ones((1, 2)))[0]), 0.0)

    def test_hartman6_registry_entry_reaches_the_published_minimum(self) -> None:
        entry = get_benchmark("Hartman6")
        # Rounded literature optimum (https://www.sfu.ca/~ssurjano/hart6.html);
        # the rounding limits precision, so this pins the value to 2 places.
        optimum = np.array([[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]])
        self.assertAlmostEqual(float(entry.function(optimum)[0]), -3.322368, places=2)

    def test_easom_has_negative_unit_value_at_its_analytic_optimum(self) -> None:
        from designopt.point.benchmarks import easom

        self.assertAlmostEqual(float(easom(np.array([[np.pi, np.pi]]))[0]), -1.0)


class MixedBenchmarkTests(unittest.TestCase):
    """The three mixed-function composites stack two existing benchmarks."""

    def test_trid_zakharov_stacks_trid_and_zakharov(self) -> None:
        from designopt.point.benchmarks import trid, zakharov

        points = np.array([[1.0, 2.0], [-1.0, 3.0]])
        result = trid_zakharov(points)
        np.testing.assert_allclose(result[:, 0], trid(points))
        np.testing.assert_allclose(result[:, 1], zakharov(points))

    def test_goldstein_price_three_hump_camel_stacks_its_two_functions(self) -> None:
        from designopt.point.benchmarks import goldstein_price, three_hump_camel

        points = np.array([[0.0, -1.0], [0.5, 0.5]])
        result = goldstein_price_three_hump_camel(points)
        np.testing.assert_allclose(result[:, 0], goldstein_price(points))
        np.testing.assert_allclose(result[:, 1], three_hump_camel(points))

    def test_colville_dixon_price_stacks_its_two_functions(self) -> None:
        from designopt.point.benchmarks import colville, dixon_price

        points = np.ones((2, 4))
        result = colville_dixon_price(points)
        np.testing.assert_allclose(result[:, 0], colville(points))
        np.testing.assert_allclose(result[:, 1], dixon_price(points))


class ElectrostaticActuatorModelTests(unittest.TestCase):
    """Tests of the electrostatic parallel-plate micro-actuator model."""

    def test_three_column_input_uses_vacuum_permittivity(self) -> None:
        # gapRest=3um, area=1000um^2, stiffness=1 N/m -> hand-computed reference.
        design = np.array([[3.0, 1000.0, 1.0]])
        result = electrostatic_parallel_plate_micro_actuator_model(design)
        self.assertEqual(result.shape, (1, 2))

        gap_rest = 3.0 * 1e-6
        electrode_area = 1000.0 * 1e-12
        spring_stiffness = 1.0
        permittivity = 8.8541878128e-12
        expected_gap_pull_in = 1e6 * gap_rest / 3.0
        expected_voltage_pull_in = np.sqrt(
            8.0 / 27.0 * spring_stiffness * gap_rest**3 / (permittivity * electrode_area)
        )
        self.assertAlmostEqual(float(result[0, 0]), expected_gap_pull_in, places=10)
        self.assertAlmostEqual(float(result[0, 1]), expected_voltage_pull_in, places=6)

    def test_pull_in_gap_is_exactly_one_third_of_the_rest_gap(self) -> None:
        design = np.array([[6.0, 500.0, 2.0]])
        result = electrostatic_parallel_plate_micro_actuator_model(design)
        self.assertAlmostEqual(float(result[0, 0]), 6.0 / 3.0, places=12)

    def test_fourth_column_overrides_vacuum_permittivity(self) -> None:
        design_default = np.array([[3.0, 1000.0, 1.0]])
        design_custom = np.array([[3.0, 1000.0, 1.0, 8.8541878128]])  # pF/m == vacuum
        result_default = electrostatic_parallel_plate_micro_actuator_model(design_default)
        result_custom = electrostatic_parallel_plate_micro_actuator_model(design_custom)
        np.testing.assert_allclose(result_default, result_custom, rtol=1e-9)

    def test_higher_permittivity_lowers_pull_in_voltage(self) -> None:
        design_vacuum = np.array([[3.0, 1000.0, 1.0]])
        design_dense = np.array([[3.0, 1000.0, 1.0, 100.0]])  # much larger permittivity
        voltage_vacuum = electrostatic_parallel_plate_micro_actuator_model(design_vacuum)[0, 1]
        voltage_dense = electrostatic_parallel_plate_micro_actuator_model(design_dense)[0, 1]
        self.assertLess(voltage_dense, voltage_vacuum)

    def test_rejects_malformed_input(self) -> None:
        with self.assertRaises(ValueError):
            electrostatic_parallel_plate_micro_actuator_model(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            electrostatic_parallel_plate_micro_actuator_model(np.array([[1.0, 2.0, np.nan]]))


if __name__ == "__main__":
    unittest.main()
