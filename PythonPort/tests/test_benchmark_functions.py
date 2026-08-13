"""Known-minimum smoke tests for vectorized benchmark examples.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import benchmark_functions as functions


class BenchmarkFunctionTests(unittest.TestCase):
    def test_zero_minima(self) -> None:
        for benchmark in (
            functions.sphere,
            functions.ackley,
            functions.rastrigin,
            functions.griewank,
            functions.matyas,
            functions.three_hump_camel,
            functions.bohachevsky_1,
            functions.bohachevsky_2,
            functions.bohachevsky_3,
        ):
            with self.subTest(function=benchmark.__name__):
                self.assertAlmostEqual(float(benchmark(np.zeros((1, 2)))[0]), 0.0, places=7)

    def test_shifted_known_minima(self) -> None:
        self.assertAlmostEqual(float(functions.rosenbrock(np.ones((1, 4)))[0]), 0.0)
        self.assertAlmostEqual(float(functions.beale(np.array([[3.0, 0.5]]))[0]), 0.0)
        self.assertAlmostEqual(float(functions.booth(np.array([[1.0, 3.0]]))[0]), 0.0)
        self.assertAlmostEqual(float(functions.easom(np.array([[np.pi, np.pi]]))[0]), -1.0)

    def test_vectorized_shape(self) -> None:
        points = np.zeros((5, 3))
        self.assertEqual(functions.zakharov(points).shape, (5,))


if __name__ == "__main__":
    unittest.main()
