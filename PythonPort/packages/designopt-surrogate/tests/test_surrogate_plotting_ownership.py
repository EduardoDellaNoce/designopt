"""Test surrogate boundary plotting with figures hidden from display.

Compare interpolated roots with a formula-based quadratic boundary.
Restore figures created by the test without closing caller figures.

unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np

from designopt.surrogate import PolynomialSurrogate, plot_surrogate_boundary


class PlottingTests(unittest.TestCase):
    """Test surrogate plotting behavior through public geometry."""

    def setUp(self) -> None:
        """Record existing figures created by the caller or another test.

        unittest calls setUp before each test to prepare controlled inputs and record
        resources for later cleanup.
        """
        self.original_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close only figures created by this test.

        unittest calls tearDown after each test to clean up resources, including after
        test failures.
        """
        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)

    def test_surrogate_boundary(self) -> None:
        """Quadratic interpolation locates both formula-based roots of x squared equal to 0.25."""
        x = np.linspace(-1, 1, 10)[:, None]
        model = PolynomialSurrogate(2).fit(x, x**2)
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.25)
        self.assertGreaterEqual(len(artists), 1)
        self.assertTrue(all(artist.axes is axes for artist in artists))
        crossings = np.concatenate([artist.get_xdata() for artist in artists])
        # Linear interpolation on a 100-node grid gives O(h^2) root error.
        # Here, h is grid spacing, and O(h^2) means error decreases with its square.
        np.testing.assert_allclose(np.sort(crossings), [-0.5, 0.5], atol=2e-4, rtol=0)
