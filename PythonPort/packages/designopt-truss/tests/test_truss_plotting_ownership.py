"""Test truss plotting on axes supplied by the caller.

Check returned line collections and response coordinates. Each plotting function adds its
objects to the supplied axes.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import unittest

import numpy as np
from matplotlib.figure import Figure

from designopt.truss.plotting import plot_truss_deformation, plot_truss_element_response


class TrussPlottingOwnershipTests(unittest.TestCase):
    """Test truss objects on caller-supplied axes and check their response coordinates."""

    def test_truss_plotters_return_owned_artists(self) -> None:
        """Verify deformation and response collections remain on the caller's axes."""
        figure = Figure()
        self.addCleanup(figure.clear)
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
