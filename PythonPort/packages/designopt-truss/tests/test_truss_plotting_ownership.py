"""Behavioral truss plotting contracts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import unittest

import numpy as np
from matplotlib.figure import Figure

from designopt.truss.plotting import plot_truss_deformation, plot_truss_element_response


class TrussPlottingOwnershipTests(unittest.TestCase):
    """Truss-specific owned axes and response coordinates."""

    def test_truss_plotters_return_owned_artists(self) -> None:
        """Displacement and response geometry retain the caller's axes."""
        figure = Figure()
        axes = figure.subplots()
        positions = np.array([[0.0, 0.0], [1.0, 0.0]])
        connectivity = np.array([[0, 1]])
        undeformed, deformed = plot_truss_deformation(
            axes,
            positions,
            connectivity,
            node_displacements=np.array([[0.0, 0.0], [0.1, 0.0]]),
        )
        self.assertIs(undeformed.axes, axes)
        assert deformed is not None
        self.assertIs(deformed.axes, axes)
        np.testing.assert_allclose(undeformed.get_segments(), [[[0, 0], [1, 0]]], atol=1e-12)
        np.testing.assert_allclose(deformed.get_segments(), [[[0, 0], [1.1, 0]]], atol=1e-12)
        response = plot_truss_element_response(axes, positions, connectivity, np.array([3.0]))
        self.assertIs(response.axes, axes)
        np.testing.assert_allclose(response.get_segments(), [[[0, 0], [1, 0]]], atol=1e-12)
        np.testing.assert_allclose(response.get_array(), [3], atol=1e-12)
