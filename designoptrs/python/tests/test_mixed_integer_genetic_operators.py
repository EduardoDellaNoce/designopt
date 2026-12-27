"""Check mixed-integer genetic controls through the native Python extension."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

import unittest

import numpy as np

from designoptrs import (
    DesignBox,
    laplace_crossover,
    optimize_population_domain,
    power_mutation,
)
from designoptrs.contracts import FloatArray


class MixedIntegerOperators(unittest.TestCase):
    """Protect fractional intermediate values and integer proposals."""

    def test_operator_parameters_reach_the_domain_solver(self) -> None:
        """A narrow Laplace distribution isolates the shared displacement."""
        bounds = DesignBox([0.0], [3.0])
        one, two = laplace_crossover(
            [[0.0]],
            [[2.0]],
            integer_variables=[0],
            location=0.25,
            integer_scale=1e-20,
            truncate=False,
        )
        children = np.vstack((one, two))
        np.testing.assert_array_equal(children, [[0.5], [2.5]])
        proposals = power_mutation(
            children, bounds, integer_variables=[0], integer_exponent=2.0
        )
        np.testing.assert_array_equal(proposals, np.rint(proposals))

        def objective(point: FloatArray) -> float:
            """Reject a fractional design at the objective boundary."""
            self.assertTrue(float(point[0]).is_integer())
            return float(point[0])

        result = optimize_population_domain(
            "genetic-algorithm",
            objective,
            bounds,
            integer_variables=[0],
            initial=[[0.0], [2.0]],
            options={
                "population": {"population_size": 2, "max_iterations": 1},
                "crossover_options": {"integer_scale": 1e-20, "location": 0.25},
                "mutation_options": {"integer_exponent": 2.0},
                "crossover": "laplace",
                "mutation": "power",
            },
        )
        details = result["history"][0]["details"]
        assert details is not None and details["kind"] == "genetic-algorithm"
        np.testing.assert_array_equal(details["offspring"], children)
        np.testing.assert_array_equal(
            details["candidates"], np.rint(details["candidates"])
        )
        with self.assertRaisesRegex(ValueError, "integer_exponent"):
            power_mutation(children, bounds, integer_exponent=0.0)
