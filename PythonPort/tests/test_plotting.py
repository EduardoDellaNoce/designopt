"""Headless plotting contract tests.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from designopt.plotting import plot_box, plot_surrogate_boundary, save_figure
from designopt.surrogates import PolynomialSurrogate


class PlottingTests(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_box_artist_and_save(self) -> None:
        figure, axes = plt.subplots()
        artists = plot_box(axes, np.array([[0.0, 0.0], [1.0, 2.0]]))
        self.assertEqual(len(artists), 1)
        with tempfile.TemporaryDirectory() as folder:
            created = save_figure(figure, Path(folder) / "box", formats=("png", "svg"))
            self.assertTrue(all(path.is_file() for path in created))

    def test_surrogate_boundary(self) -> None:
        x = np.linspace(-1, 1, 10)[:, None]
        model = PolynomialSurrogate(2).fit(x, x**2)
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.25)
        self.assertGreaterEqual(len(artists), 1)


if __name__ == "__main__":
    unittest.main()
