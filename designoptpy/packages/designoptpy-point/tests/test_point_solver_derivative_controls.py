# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the finite-difference controls of the point solvers.

The solver options select a general stencil of :mod:`designoptpy.core.numdiff`
(``*_relative_points``), absolute steps (``use_relative_step_size=False``), and the largest
number of probe rows in one objective call (``evaluation_batch_size``). With
``retain_derivative_records=True`` the iteration records keep the finite-difference records of
their derivatives. The tests use small quadratic, quartic, and linear models whose derivatives
are known in closed form.
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import DerivativePolicy, LocalOptions, OptimizationProblem
from designoptpy.point.least_squares import LeastSquaresOptions, LeastSquaresProblem
from designoptpy.point.methods.gauss_newton import (
    GaussNewtonIteration,
    GaussNewtonOptions,
    gauss_newton,
)
from designoptpy.point.methods.modified_newton import NewtonIteration, modified_newton
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.methods.sequential_linear_programming import (
    SlpIteration,
    SlpOptions,
    sequential_linear_programming,
)
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.problem import Bounds, NonlinearConstraints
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
    ("use_relative_step_size", "expected_steps"),
    [(False, [1e-4, 1e-4]), (True, [0.1, 1e-4])],
)
def test_absolute_steps_keep_the_step_at_large_coordinates(
    use_relative_step_size: bool, expected_steps: list[float]
) -> None:
    """The step mode decides the requested step of each coordinate.

    Parameters
    ----------
    use_relative_step_size : bool
        Step mode of the solver. Cases: ``False``, ``True``.
    expected_steps : list[float]
        Requested steps of the first gradient record. Cases: ``[1e-4, 1e-4]`` and
        ``[0.1, 1e-4]``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    At the start (1000, 0.5) the relative step of ``x0`` is ``1e-4 * max(1000, 1) = 0.1`` and
    that of ``x1`` is ``1e-4 * max(0.5, 1) = 1e-4``. The absolute mode uses ``1e-4`` for both.

    Regression: the step mode is ignored.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate ``1e-3 * (x0 - 990)**2 + (x1 - 1)**2``.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            One value per row, shape (n_rows,).
        """
        return 1e-3 * (points[:, 0] - 990.0) ** 2 + (points[:, 1] - 1.0) ** 2

    problem = OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=[1000.0, 0.5],
        lower=[900.0, -10.0],
        upper=[1100.0, 10.0],
    )
    result = steepest_descent(
        problem,
        options=LocalOptions(
            max_iterations=1,
            retain_derivative_records=True,
            gradient_step=1e-4,
            use_relative_step_size=use_relative_step_size,
        ),
    )
    record = result.history[0].gradient_record
    assert record is not None
    assert_allclose(record.step_sizes, [expected_steps], rtol=1e-12, atol=0.0)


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


def test_derivative_records_hold_the_probes_of_each_iteration() -> None:
    """Each steepest-descent record keeps the four probes of its central gradient.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The central gradient of a function of two variables evaluates two probes per coordinate.
    The known objective at the start is the base value, so the record holds four rows, and each
    probe moves exactly one coordinate. The record values are the gradient of the same
    iteration, bit for bit. The solver callbacks supply no call metadata, so the records of the
    nominal stencil and of a general five-point stencil both have empty ``batch_metadata``.
    The default switch keeps no record.

    Regression: records are missing, wrong, or kept without the switch, or a general stencil
    record keeps one metadata entry per callback call.
    """
    problem = _box_problem(_valley, (0.0, 0.0))
    result = steepest_descent(
        problem, options=LocalOptions(max_iterations=3, retain_derivative_records=True)
    )
    assert result.history
    for iteration in result.history:
        record = iteration.gradient_record
        assert record is not None
        assert record.evaluations == 4
        assert record.batch_metadata == ()
        np.testing.assert_array_equal(record.values[0, 0], iteration.gradient)
        moved = record.evaluation_points != iteration.starting_point
        assert np.all(np.count_nonzero(moved, axis=1) == 1)
    general = steepest_descent(
        problem,
        options=LocalOptions(
            max_iterations=1, gradient_relative_points=_FIVE_POINT, retain_derivative_records=True
        ),
    )
    general_record = general.history[0].gradient_record
    assert general_record is not None
    assert general_record.evaluations > 0
    assert general_record.batch_metadata == ()
    default = steepest_descent(problem, options=LocalOptions(max_iterations=3))
    assert all(iteration.gradient_record is None for iteration in default.history)


def test_newton_reuse_shares_one_record() -> None:
    """Modified Newton keeps one record when the Hessian sweep supplies the gradient.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Equal gradient and Hessian steps, no callback, and the three-point stencil let the Hessian
    sweep supply the gradient. The gradient field and the Hessian field then describe one sweep,
    so both hold the same record object. Its values equal the Hessian of the iteration, and its
    ``gradient_values`` equal the gradient.

    Regression: the reused gradient loses its evidence or duplicates it.
    """
    result = modified_newton(
        _box_problem(_valley, (0.0, 0.0)),
        options=LocalOptions(
            max_iterations=1,
            gradient_step=1e-4,
            hessian_step=1e-4,
            retain_derivative_records=True,
        ),
    )
    iteration = result.history[0]
    assert isinstance(iteration, NewtonIteration)
    assert iteration.hessian_record is not None
    assert iteration.gradient_record is iteration.hessian_record
    np.testing.assert_array_equal(iteration.hessian_record.values[0, 0], iteration.hessian)
    gradient_values = iteration.hessian_record.gradient_values
    assert gradient_values is not None
    np.testing.assert_array_equal(gradient_values[0, 0], iteration.gradient)


def test_least_squares_and_constrained_records_keep_their_outputs() -> None:
    """Gauss-Newton keeps residual Jacobian probes, and SLP keeps stacked constraint probes.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The residuals ``(x0 - 1, 2 x1 + 1, x0 + x1)`` are linear, so the central Jacobian is
    exact. It evaluates two probes per coordinate, four rows in all. SLP stacks the inequality
    ``x0**2 + x1**2 - 2`` above the equality ``x0 - x1``; at (0.5, 0.5) their Jacobian is
    ``[[1, 1], [1, -1]]``, and each of the four probes keeps one value of each residual. The
    move limit 0.25 keeps the first elastic linear program inside the domain that the dense
    simplex verifies, so the first iteration completes and keeps its record.

    Regression: least-squares or constrained records are missing or mis-stacked.
    """
    residual_problem = LeastSquaresProblem(
        lambda x: np.column_stack((x[:, 0] - 1.0, 2.0 * x[:, 1] + 1.0, x[:, 0] + x[:, 1])),
        np.array([0.0, 0.0]),
    )
    least_squares = gauss_newton(
        residual_problem,
        options=GaussNewtonOptions(max_iterations=1, retain_derivative_records=True),
    )
    linearization = least_squares.history[0]
    assert isinstance(linearization, GaussNewtonIteration)
    assert linearization.jacobian_record is not None
    np.testing.assert_array_equal(linearization.jacobian_record.values[0], linearization.jacobian)
    assert linearization.jacobian_record.evaluations == 4

    constrained = OptimizationProblem(
        lambda x: x[:, 0] + x[:, 1],
        [[0.5, 0.5]],
        Bounds([-3.0, -3.0], [3.0, 3.0]),
        NonlinearConstraints(
            inequality=lambda x: x[:, :1] ** 2 + x[:, 1:] ** 2 - 2.0,
            equality=lambda x: x[:, :1] - x[:, 1:],
        ),
    )
    result = sequential_linear_programming(
        constrained,
        options=SlpOptions(max_iterations=1, move_limit=0.25, retain_derivative_records=True),
    )
    iteration = result.history[0]
    assert isinstance(iteration, SlpIteration)
    record = iteration.constraint_jacobian_record
    assert record is not None
    assert record.function_values.shape == (4, 2)
    assert_allclose(record.values[0], [[1.0, 1.0], [1.0, -1.0]], rtol=0.0, atol=1e-8)
