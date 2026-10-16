"""Check the supported numeric domain of point finite-difference derivatives.

Inside the domain, plain three-point formulas keep analytic accuracy at engineering magnitudes.
Outside it, a stencil or a derivative raises ValueError that names the design variable or entry.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pytest

from designopt.core.arrays import FloatArray
from designopt.point import (
    NonlinearConstraints,
    OptimizationProblem,
    sequential_linear_programming,
    sequential_quadratic_programming,
)
from designopt.point.differentiation import finite_difference_gradient, finite_difference_hessian
from designopt.point.problem import Bounds
from designopt.point.results import OptimizationResult

ENGINEERING_MAGNITUDES = [-1e6, -2e2, -1.0, 1e-6, 3e-3, 1.0, 2e2, 1e6]


def _forbidden(point: FloatArray) -> NoReturn:
    """Fail if an input outside the supported domain reaches model evaluation."""
    raise RuntimeError("callback reached")


@pytest.mark.parametrize(
    "solver", [sequential_linear_programming, sequential_quadratic_programming]
)
def test_box_one_float_spacing_wide_raises_value_error_naming_the_variable(
    solver: Callable[[OptimizationProblem], OptimizationResult],
) -> None:
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.2) ** 2 + (points[:, 1] - 1.0) ** 2,
        initial_design=[0.0, 1.0],
        lower=[-1.0, 1.0],
        upper=[1.0, np.nextafter(1.0, 2.0)],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
    )
    with pytest.raises(ValueError, match=r"relative_step.*design variable 1"):
        solver(problem)


@pytest.mark.parametrize(("point", "bounds"), [([1e160], None), ([0.0], Bounds([0.0], [1e-160]))])
def test_step_whose_square_is_not_normal_raises_before_callback(
    point: list[float], bounds: Bounds | None
) -> None:
    """Both steps square outside the normal float64 range [2.2e-308, 1.8e308].

    The Hessian step is cbrt(eps) * 1e160, about 6.1e154, with a square of about 3.7e309.
    The bounded one-sided step is half the box width, 5e-161, with a square of 2.5e-321.
    """
    with pytest.raises(ValueError, match=r"relative_step.*design variable 0"):
        finite_difference_hessian(_forbidden, point, bounds=bounds)


def test_derivative_beyond_float64_range_raises_value_error_naming_its_entry() -> None:
    """The exact derivative 2e308 exceeds the float64 maximum, about 1.8e308.

    The probe values stay finite: 2e308 * h is about 3e300 for the default step h of 1.5e-8.
    """
    with pytest.raises(ValueError, match="design variable 0 is not finite"):
        finite_difference_gradient(lambda point: 1e308 * (2.0 * point[0]), [0.0])


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_gradient_accurate_at_engineering_magnitudes(x: float) -> None:
    """The central difference of x**3 has truncation error h**2 and rounding error 2 * s * x**2.

    The step is h = s * max(1, |x|) with s = sqrt(eps), about 1.5e-8.
    For |x| >= 1, the rounding error dominates: (2 / 3) * s, about 1e-8, relative to 3 * x**2.
    For |x| < 1, h = s and the truncation error is s**2 = eps, about 2.2e-16, below 1e-15.
    """
    gradient = finite_difference_gradient(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(gradient, [3.0 * x**2], rtol=1e-7, atol=1e-15)


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_hessian_accurate_at_engineering_magnitudes(x: float) -> None:
    """The central second difference of x**3 has no truncation error.

    The step is h = c * max(1, |x|) with c = cbrt(eps), about 6.1e-6.
    Each cubed probe value has a relative rounding error of at most 2 * eps.
    The weights (1, -2, 1) / h**2 then bound the error by 8 * eps * |x|**3 / h**2.
    The bound is largest for |x| >= 1: 8 * c * |x|, about 8e-6 relative to 6 * |x|.
    """
    hessian = finite_difference_hessian(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(hessian, [[6.0 * x]], rtol=2e-5, atol=0.0)
