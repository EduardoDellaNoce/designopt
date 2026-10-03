"""Headless plotting contract tests.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np

from designopt.surrogate import PolynomialSurrogate, plot_surrogate_boundary


class PlottingTests(unittest.TestCase):
    """Behavior owned by this package."""

    def setUp(self) -> None:
        """Retain figures owned by the caller or another fixture."""
        self.original_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close only figures created by this test."""
        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)

    def test_surrogate_boundary(self) -> None:
        """Quadratic interpolation locates both analytic roots of x squared equal to 0.25."""
        x = np.linspace(-1, 1, 10)[:, None]
        model = PolynomialSurrogate(2).fit(x, x**2)
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.25)
        self.assertGreaterEqual(len(artists), 1)
        self.assertTrue(all(artist.axes is axes for artist in artists))
        crossings = np.concatenate([artist.get_xdata() for artist in artists])
        # Linear interpolation on a 100-node grid has O(h^2) root error.
        np.testing.assert_allclose(np.sort(crossings), [-0.5, 0.5], atol=2e-4, rtol=0)
