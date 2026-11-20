# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the finite-difference controls of the point solvers.

The solver options select a general stencil of :mod:`designoptpy.core.numdiff`
(``*_relative_points``), absolute steps (``use_relative_step_size=False``), and the largest
number of probe rows in one objective call (``evaluation_batch_size``). The tests use small
quadratic and quartic objectives whose derivatives are known in closed form.
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import DerivativePolicy, LocalOptions, OptimizationProblem
from designoptpy.point.least_squares import LeastSquaresOptions
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.results import OptimizationStatus

_FIVE_POINT = (-2, -1, 0, 1, 2)


def _valley(points: FloatArray) -> FloatArray:
    """Evaluate the anisotropic quadratic ``(x0 - 1)**2 + 10 * (x1 + 2)**2``.

    Parameters
    ----------
    points : FloatArray
        Design rows, shape (n_rows, 2).

    Returns
    -------
    FloatArray
        One objective value per row, shape (n_rows,). The minimum is 0 at (1, -2).
    """
    return (points[:, 0] - 1.0) ** 2 + 10.0 * (points[:, 1] + 2.0) ** 2


def _quartic(points: FloatArray) -> FloatArray:
    """Evaluate ``(x0 - 1)**4 + (x1 + 2)**2``.

    Parameters
    ----------
    points : FloatArray
        Design rows, shape (n_rows, 2).

    Returns
    -------
    FloatArray
        One objective value per row, shape (n_rows,). The gradient at (0, 0) is (-4, 4).
    """
    return (points[:, 0] - 1.0) ** 4 + (points[:, 1] + 2.0) ** 2


def _box_problem(
    objective: Callable[[FloatArray], FloatArray], start: tuple[float, ...]
) -> OptimizationProblem:
    """Build a problem in the box ``[-10, 10]`` per coordinate.

    Parameters
    ----------
    objective : Callable[[FloatArray], FloatArray]
        Objective callback of design rows.
    start : tuple[float, ...]
        Initial design.

    Returns
    -------
    OptimizationProblem
        Bounded problem with one starting design.
    """
    size = len(start)
    return OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=list(start),
        lower=[-10.0] * size,
        upper=[10.0] * size,
    )


def test_general_gradient_stencil_drives_quasi_newton_to_the_minimum() -> None:
    """A five-point absolute-step gradient reaches the minimum and is exact for a quartic.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Part (a): quasi-Newton stops when the projected gradient is at most
    ``1e-6 * max(1, 40)``. With curvatures 2 and 20, the distance to (1, -2) is then at most
    about ``2e-5``, so ``1e-4`` is a safe bound.

    Part (b): the five-point central stencil is exact for polynomials up to degree four, so the
    first steepest-descent gradient of the quartic at (0, 0) is (-4, 4) up to rounding. The
    nominal three-point stencil with ``h = 0.1`` gives ``-4.04`` for the first entry, so this
    part fails when the solver ignores the offsets.

    Regression: general offsets are ignored or break the solver.
    """
    options = LocalOptions(
        gradient_relative_points=_FIVE_POINT, use_relative_step_size=False, gradient_step=1e-3
    )
    result = quasi_newton(_box_problem(_valley, (0.0, 0.0)), options=options)
    assert result.status is OptimizationStatus.CONVERGED
    assert_allclose(result.point, [1.0, -2.0], atol=1e-4)

    quartic = steepest_descent(
        _box_problem(_quartic, (0.0, 0.0)),
        options=LocalOptions(
            max_iterations=1,
            gradient_relative_points=_FIVE_POINT,
            use_relative_step_size=False,
            gradient_step=0.1,
        ),
    )
    assert_allclose(quartic.history[0].gradient, [-4.0, 4.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(
    ("evaluation_batch_size", "expected_rows"),
    [(4, [4, 2]), (None, [6]), (1, [1, 1, 1, 1, 1, 1])],
)
def test_evaluation_batch_size_caps_rows_per_objective_call(
    evaluation_batch_size: int | None, expected_rows: list[int]
) -> None:
    """The row cap cuts the first gradient sweep into objective calls of at most that size.

    Parameters
    ----------
    evaluation_batch_size : int | None
        Row cap of the solver. Cases: ``4``, ``None``, ``1``.
    expected_rows : list[int]
        Rows of the objective calls of the first gradient sweep. Cases: ``[4, 2]``, ``[6]``,
        six one-row calls.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The central gradient of a function of three variables needs two probe rows per coordinate,
    six rows in all. The known objective at the start is the base value, so the sweep evaluates
    no row there. The first call evaluates the start design; the next calls belong to the sweep.

    Regression: the cap is ignored or the default path changes.
    """
    calls: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the rows of each call and evaluate ``sum(x**2)``.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 3).

        Returns
        -------
        FloatArray
            One value per row, shape (n_rows,).
        """
        calls.append(points.shape[0])
        return np.sum(points**2, axis=1)

    steepest_descent(
        _box_problem(objective, (1.0, 2.0, 3.0)),
        options=LocalOptions(max_iterations=1, evaluation_batch_size=evaluation_batch_size),
    )
    assert calls[0] == 1
    assert calls[1 : 1 + len(expected_rows)] == expected_rows
    assert sum(calls[1 : 1 + len(expected_rows)]) == 6


@pytest.mark.parametrize(
    "build",
    [
        lambda: LocalOptions(first_derivative_stencil="two-point", gradient_relative_points=(0, 1)),
        lambda: LocalOptions(hessian_relative_points=(0, 1)),
        lambda: LocalOptions(gradient_relative_points=(0, 0, 1)),
        lambda: LeastSquaresOptions(evaluation_batch_size=0),
        lambda: DerivativePolicy(
            hessian_relative_points=(-1, 0, 1), two_probe_mixed_derivatives=True
        ),
    ],
)
def test_derivative_option_conflicts_raise_before_the_run(build: Callable[[], object]) -> None:
    """Contradictory or malformed derivative settings raise ValueError when the record is built.

    Parameters
    ----------
    build : Callable[[], object]
        Function that builds one options record. Cases: general offsets with the two-point
        stencil, a two-entry Hessian stencil, repeated offsets, a zero row cap, and Hessian
        offsets with the two-probe mixed formula.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A general stencil replaces the nominal stencil, so it cannot also be the two-point stencil
    or the two-probe mixed formula. A second derivative needs three distinct offsets, and a row
    cap must be positive. A Boolean row cap is not a count and raises TypeError.

    Regression: contradictory derivative settings run silently.
    """
    with pytest.raises(ValueError):
        build()
    with pytest.raises(TypeError):
        LocalOptions(evaluation_batch_size=True)
