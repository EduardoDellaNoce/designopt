"""Check numerical conditioning diagnostics, solver classifications, and graphics validation.

Controlled stencils, solver results, and graphics inputs distinguish warning, result, and
rejection paths.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np
from matplotlib.figure import Figure

from designopt.core.geometry import is_in_convex_hull_linear_programming
from designopt.core.numdiff import finite_difference_coefficients
from designopt.core.plotting import activate_graphics_object


class FiniteDifferenceConditioningWarningTests(unittest.TestCase):
    """Check conditioning diagnostics for finite-difference coefficient solves."""

    def test_ill_conditioned_stencil_warns(self) -> None:
        """A threshold of one and a wide stencil both report conditioning.

        The offsets form a finite-difference stencil. Sensitivity of its coefficient solve to
        small input changes is conditioning. A large condition number is ill-conditioning and
        can amplify rounding errors in the derivative weights.
        """

        for points, threshold in ((np.array([-1, 0, 1]), 1.0), (np.arange(-7, 8), 1e-12)):
            with self.subTest(points=points.size), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                finite_difference_coefficients(points, 1, threshold)
            self.assertTrue(
                any(issubclass(item.category, RuntimeWarning) for item in caught),
                "an ill-conditioned stencil must raise a RuntimeWarning",
            )
            self.assertTrue(
                any("ill-conditioned" in str(item.message) for item in caught),
            )

    def test_disabled_conditioning_threshold_is_warning_free(self) -> None:
        """A zero threshold silences the conditioning diagnostic."""

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            coefficients = finite_difference_coefficients([-1, 0, 1], 1, 0.0)
        self.assertFalse(
            any(
                issubclass(item.category, RuntimeWarning) and "ill-conditioned" in str(item.message)
                for item in caught
            )
        )
        np.testing.assert_allclose(coefficients, [-0.5, 0.0, 0.5])


class ConvexHullSolverDiagnosticTests(unittest.TestCase):
    """Check how linear-programming solver outcomes become membership classifications."""

    def test_determinate_exits_are_scored(self) -> None:
        """Feasible and infeasible classifications report ``-1``/``1``."""

        hull = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        inside, score = is_in_convex_hull_linear_programming(
            hull,
            np.array([[0.25, 0.25], [2.0, 2.0]]),
        )
        np.testing.assert_array_equal(inside, [True, False])
        np.testing.assert_allclose(score, [-1.0, 1.0])


class GraphicsObjectActivationTests(unittest.TestCase):
    """Check rejection of unsupported graphics objects."""

    def test_unsupported_graphics_object_is_rejected(self) -> None:
        """An unsupported graphics object raises an input error."""

        figure = Figure()
        self.addCleanup(figure.clear)
        axes = figure.add_subplot()
        self.assertIs(activate_graphics_object(axes), axes)
        with self.assertRaisesRegex(TypeError, "graphics_object"):
            activate_graphics_object("not a graphics object")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
