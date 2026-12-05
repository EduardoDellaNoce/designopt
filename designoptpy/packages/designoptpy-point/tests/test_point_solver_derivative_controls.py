# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check finite-difference stencils, step modes, row caps, and derivative records of solvers."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    DerivativePolicy,
    LocalOptions,
    ModifiedNewtonOptions,
    OptimizationProblem,
    QuasiNewtonOptions,
)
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
    """Evaluate ``(x0 - 1)**2 + 10 * (x1 + 2)**2``; the minimum is 0 at (1, -2)."""
    return (points[:, 0] - 1.0) ** 2 + 10.0 * (points[:, 1] + 2.0) ** 2


def _quartic(points: FloatArray) -> FloatArray:
    """Evaluate ``(x0 - 1)**4 + (x1 + 2)**2``; the gradient at (0, 0) is (-4, 4)."""
    return (points[:, 0] - 1.0) ** 4 + (points[:, 1] + 2.0) ** 2


def _box_problem(
    objective: Callable[[FloatArray], FloatArray], start: tuple[float, ...]
) -> OptimizationProblem:
    """Build a problem in the box ``[-10, 10]`` per coordinate from ``start``."""
    size = len(start)
    return OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=list(start),
        lower=[-10.0] * size,
        upper=[10.0] * size,
    )


def test_general_gradient_stencil_drives_quasi_newton_to_the_minimum() -> None:
    """A five-point gradient stencil reaches the minimum and is exact for a quartic."""
    options = QuasiNewtonOptions(
        gradient_relative_points=_FIVE_POINT, use_relative_step_size=False, gradient_step=1e-3
    )
    result = quasi_newton(_box_problem(_valley, (0.0, 0.0)), options=options)
    assert result.status is OptimizationStatus.CONVERGED
    # The stop test (projected gradient <= 1e-6 * 40) with curvatures 2 and 20 bounds the error
    # by about 2e-5.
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
    # The five-point stencil is exact up to degree four. The nominal three-point stencil with
    # h = 0.1 gives -4.04 for the first entry, so this fails when the offsets are ignored.
    assert_allclose(quartic.history[0].gradient, [-4.0, 4.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(
    ("use_relative_step_size", "expected_steps"),
    [(False, [1e-4, 1e-4]), (True, [0.1, 1e-4])],
)
def test_absolute_steps_keep_the_step_at_large_coordinates(
    use_relative_step_size: bool, expected_steps: list[float]
) -> None:
    """The step mode decides the requested finite-difference step of each coordinate."""

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate ``1e-3 * (x0 - 990)**2 + (x1 - 1)**2``."""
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
    # At (1000, 0.5) the relative steps are 1e-4 * max(|x|, 1) = (0.1, 1e-4).
    assert_allclose(record.step_sizes, [expected_steps], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("evaluation_batch_size", "expected_rows"),
    [(4, [4, 2]), (None, [6]), (1, [1, 1, 1, 1, 1, 1])],
)
def test_evaluation_batch_size_caps_rows_per_objective_call(
    evaluation_batch_size: int | None, expected_rows: list[int]
) -> None:
    """The row cap splits the first gradient sweep into objective calls of at most that size."""
    calls: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the row count of each call and evaluate ``sum(x**2)``."""
        calls.append(points.shape[0])
        return np.sum(points**2, axis=1)

    steepest_descent(
        _box_problem(objective, (1.0, 2.0, 3.0)),
        options=LocalOptions(max_iterations=1, evaluation_batch_size=evaluation_batch_size),
    )
    # The first call evaluates the start. The central sweep then needs two probe rows per
    # coordinate, six in all, because the start value is already known.
    assert calls[0] == 1
    assert calls[1 : 1 + len(expected_rows)] == expected_rows
    assert sum(calls[1 : 1 + len(expected_rows)]) == 6


@pytest.mark.parametrize(
    "build",
    [
        lambda: LocalOptions(first_derivative_stencil="two-point", gradient_relative_points=(0, 1)),
        lambda: ModifiedNewtonOptions(hessian_relative_points=(0, 1)),
        lambda: LocalOptions(gradient_relative_points=(0, 0, 1)),
        lambda: LeastSquaresOptions(evaluation_batch_size=0),
        lambda: DerivativePolicy(
            hessian_relative_points=(-1, 0, 1), two_probe_mixed_derivatives=True
        ),
    ],
)
def test_derivative_option_conflicts_raise_before_the_run(
    build: Callable[[], LocalOptions | LeastSquaresOptions | DerivativePolicy],
) -> None:
    """Contradictory or malformed derivative options raise when the options record is built."""
    with pytest.raises(ValueError):
        build()


def test_method_fields_belong_to_the_options_of_their_method() -> None:
    """A modified-Newton field is a TypeError on LocalOptions and accepted on its own record."""
    with pytest.raises(TypeError, match="hessian_step"):
        LocalOptions(hessian_step=1e-3)  # type: ignore[call-arg]
    assert ModifiedNewtonOptions(hessian_step=1e-3).hessian_step == pytest.approx(1e-3)
    with pytest.raises(TypeError, match="LocalOptions"):
        steepest_descent(_box_problem(_valley, (0.0, 0.0)), options=ModifiedNewtonOptions())


def test_boolean_row_cap_is_rejected() -> None:
    """A Boolean evaluation_batch_size is not a row count and raises TypeError."""
    with pytest.raises(TypeError):
        LocalOptions(evaluation_batch_size=True)


def test_derivative_records_hold_the_probes_of_each_iteration() -> None:
    """Derivative records hold the probes of each iteration and exist only with the switch on."""
    problem = _box_problem(_valley, (0.0, 0.0))
    result = steepest_descent(
        problem, options=LocalOptions(max_iterations=3, retain_derivative_records=True)
    )
    assert result.history
    for iteration in result.history:
        record = iteration.gradient_record
        assert record is not None
        # Two probes per coordinate; the known start value is the base value.
        assert record.evaluations == 4
        # The solver callbacks supply no call metadata.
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
    """Modified Newton keeps one record when the Hessian sweep supplies the gradient."""
    # Equal steps, no callback, and the three-point stencil let the Hessian sweep supply the
    # gradient.
    result = modified_newton(
        _box_problem(_valley, (0.0, 0.0)),
        options=ModifiedNewtonOptions(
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
    """Gauss-Newton and sequential linear programming keep their Jacobian probe records."""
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
    # The residuals are linear, so the central Jacobian is exact; it needs two probes per variable.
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
    # The move limit 0.25 keeps the first elastic linear program inside the domain that the dense
    # simplex verifies, so the first iteration completes and keeps its record.
    result = sequential_linear_programming(
        constrained,
        options=SlpOptions(max_iterations=1, move_limit=0.25, retain_derivative_records=True),
    )
    iteration = result.history[0]
    assert isinstance(iteration, SlpIteration)
    record = iteration.constraint_jacobian_record
    assert record is not None
    assert record.function_values.shape == (4, 2)
    # At (0.5, 0.5) the stacked inequality and equality have the Jacobian [[1, 1], [1, -1]].
    assert_allclose(record.values[0], [[1.0, 1.0], [1.0, -1.0]], rtol=0.0, atol=1e-8)
