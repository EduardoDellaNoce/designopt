"""Check registered benchmark domains, output widths, and numerical reference values.

The registry supplies each function with design bounds and requirement limits.
Composite benchmarks place their component responses in separate output columns.
Electrostatic actuator checks use the analytic pull-in gap and voltage relationships.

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
    """Check registered benchmark domains and output layouts."""

    def test_every_entry_is_well_formed(self) -> None:
        self.assertTrue(BENCHMARK_REGISTRY)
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

                # Where both limits are finite, require lower <= upper.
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
                # Each declared output limit corresponds to one response column.
                n_outputs = entry.desired_output_lower_limit.shape[0]
                if n_outputs == 1:
                    self.assertIn(value.shape, ((1,), (1, 1)))
                else:
                    self.assertEqual(value.shape, (1, n_outputs))

    def test_gramacy_lee_evaluates_at_its_registered_lower_bound(self) -> None:
        """The benchmark collection's zero endpoint uses the function's continuous limit."""

        entry = get_benchmark("GramacyLee2012")
        value = entry.function(entry.design_space_lower_bound[None, :])
        self.assertAlmostEqual(float(value[0]), 5 * np.pi + 1)

    def test_get_benchmark_evaluates_the_known_booth_minimum(self) -> None:
        """A named public benchmark lookup yields its analytic zero minimum."""
        entry = get_benchmark("Booth")
        np.testing.assert_allclose(entry.function(np.array([[1.0, 3.0]])), [0.0], atol=1e-12)

    def test_get_benchmark_raises_for_unknown_name(self) -> None:
        with self.assertRaises(KeyError):
            get_benchmark("NotARealBenchmark")

    def test_known_registry_keys_are_present(self) -> None:
        # Check representative public registry keys.
        # Include mathematical, composite, and engineering benchmarks.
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
    """Check benchmark minima against analytic and published mathematical values."""

    def test_ackley_registry_entry_has_zero_value_at_the_origin(self) -> None:
        entry = get_benchmark("Ackley-2")
        self.assertAlmostEqual(float(entry.function(np.zeros((1, 2)))[0]), 0.0, places=7)

    def test_rosenbrock_registry_entry_has_zero_value_at_its_optimum(self) -> None:
        entry = get_benchmark("Rosenbrock-2")
        self.assertAlmostEqual(float(entry.function(np.ones((1, 2)))[0]), 0.0)

    def test_hartman6_registry_entry_reaches_the_published_minimum(self) -> None:
        entry = get_benchmark("Hartman6")
        # Use the rounded published optimum: https://www.sfu.ca/~ssurjano/hart6.html.
        # Input rounding limits precision. Compare the result to two decimal places.
        optimum = np.array([[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]])
        np.testing.assert_allclose(entry.function(optimum), [-3.322368], rtol=0.0, atol=1e-5)

    def test_easom_has_negative_unit_value_at_its_analytic_optimum(self) -> None:
        from designopt.point.benchmarks import easom

        self.assertAlmostEqual(float(easom(np.array([[np.pi, np.pi]]))[0]), -1.0)


class MixedBenchmarkTests(unittest.TestCase):
    """Check that each composite returns its two component benchmark outputs."""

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
    """Check parallel-plate electrostatic actuator responses against analytic pull-in values."""

    def test_three_column_input_uses_vacuum_permittivity(self) -> None:
        # Hand-calculated reference: gapRest=3um, area=1000um^2, stiffness=1 N/m.
        design = np.array([[3.0, 1000.0, 1.0]])
        result = electrostatic_parallel_plate_micro_actuator_model(design)
        self.assertEqual(result.shape, (1, 2))

        np.testing.assert_allclose(result, [[1.0, 30.05873007793934]], rtol=1e-9, atol=1e-9)

    def test_pull_in_gap_is_exactly_one_third_of_the_rest_gap(self) -> None:
        design = np.array([[6.0, 500.0, 2.0]])
        result = electrostatic_parallel_plate_micro_actuator_model(design)
        self.assertAlmostEqual(float(result[0, 0]), 6.0 / 3.0, places=12)

    def test_fourth_column_overrides_vacuum_permittivity(self) -> None:
        design_default = np.array([[3.0, 1000.0, 1.0]])
        # Quadrupling vacuum permittivity halves the analytic pull-in voltage.
        design_custom = np.array([[3.0, 1000.0, 1.0, 35.4167512512]])
        result_default = electrostatic_parallel_plate_micro_actuator_model(design_default)
        result_custom = electrostatic_parallel_plate_micro_actuator_model(design_custom)
        np.testing.assert_allclose(result_default, [[1.0, 30.05873007793934]], rtol=1e-9)
        np.testing.assert_allclose(result_custom, [[1.0, 15.02936503896967]], rtol=1e-9)

    def test_higher_permittivity_lowers_pull_in_voltage(self) -> None:
        design_vacuum = np.array([[3.0, 1000.0, 1.0]])
        design_dense = np.array([[3.0, 1000.0, 1.0, 100.0]])  # Use a permittivity much larger than
        # the vacuum value.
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
