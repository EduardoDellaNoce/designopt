"""Verify configured linear and quadratic program results in generic point plots.

Program coefficients preserve callback arguments during model recovery.
Generic plotting evaluates the recovered problem through the shared result contract.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest

from designopt.point import optimization_linear_programming, optimization_quadratic_programming
from designopt.point.plotting import PlotOptions, plot_point_optimization_results
from designopt.point.plotting.base import _constraint_grids, _objective_grid


@pytest.mark.parametrize(
    "solver,power,expected",
    [
        (optimization_linear_programming, 1, [[0, 1.5, 3], [3, 4.5, 6], [6, 7.5, 9]]),
        (optimization_quadratic_programming, 2, [[0, 0.75, 3], [1.5, 2.25, 4.5], [6, 6.75, 9]]),
    ],
)
def test_program_callback_options_reach_generic_landscape_and_rendering(
    solver: Callable[..., object], power: int, expected: list[list[float]]
) -> None:
    """Recover a configured model, evaluate its literal grid, and render hidden generic plots.

    Callback arguments become model coefficients, so plotting preserves their effects.
    The result uses the same history and problem interface as other scalar optimizers.
    """

    def objective(points: np.ndarray, *, scale: float, degree: int) -> np.ndarray:
        """Return a scaled affine or quadratic value for each supplied design row."""
        return scale * (points[:, 0] ** degree + 2 * points[:, 1] ** degree)

    def constraints(
        points: np.ndarray, *, x_limit: float, y_target: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return configured affine inequality and equality residuals."""
        return points[:, 0] - x_limit, points[:, 1] - y_target

    before = set(plt.get_fignums())
    caller, caller_axes = plt.subplots()
    caller_line = caller_axes.plot([0, 1], [2, 3])[0]
    try:
        result = solver(
            objective,
            [0.8, 0.7],
            [0, 0],
            [1, 1],
            constraints,
            objective_options={"scale": 3, "degree": power},
            constraint_options={"x_limit": 0.4, "y_target": 0.6},
        )
        _, _, values = _objective_grid(result, 0, 1, resolution=3, use_design_space_limits=True)
        np.testing.assert_allclose(values, expected, atol=1e-9)
        inequality, equality = _constraint_grids(result, np.array([[0, 0], [1, 1]]), None)
        np.testing.assert_allclose(inequality, [[-0.4], [0.6]], atol=1e-9)
        np.testing.assert_allclose(equality, [[-0.6], [0.4]], atol=1e-9)
        rendered = plot_point_optimization_results(
            result,
            contour_resolution=3,
            show_constraints=True,
            plot_options=PlotOptions(figure_options={"visible": False}),
        )
        assert any(axes.has_data() for axes in rendered.axes)
        assert not rendered.figure.get_visible()
        assert plt.fignum_exists(caller.number)
        np.testing.assert_allclose(caller_line.get_ydata(), [2, 3], atol=1e-12)
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
