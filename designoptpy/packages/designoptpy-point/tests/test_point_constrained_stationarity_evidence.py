# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the public constrained stationarity check and the evidence on constrained results.

The cases have analytic verdicts: a linear objective in a narrow box, a small interior
gradient, a linear objective that touches the unit circle, a barrier-like design a small
distance inside an active inequality, and a design whose coordinates are all fixed. Exact
gradients and Jacobians keep the expected values free of finite-difference error.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    Bounds,
    ConstraintValues,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    SlpOptions,
    StationarityOptions,
    sequential_linear_programming,
    verify_constrained_stationarity,
)


@dataclass(frozen=True)
class _Case:
    """One stationarity case: the model, the design, and the expected evidence.

    Attributes
    ----------
    objective : Callable[[FloatArray], FloatArray]
        Objective of design rows.
    gradient : Callable[[FloatArray], FloatArray]
        Exact objective gradient at one design.
    inequality : Callable[[FloatArray], FloatArray]
        One inequality residual per design row, shape (n_rows,).
    inequality_jacobian : Callable[[FloatArray], FloatArray]
        Exact Jacobian row of the inequality at one design, shape (n_variables,).
    lower, upper, point : list[float]
        Bounds and the checked design.
    tolerance : float | None
        Descent tolerance of the check, or None for the default ``1e-3``.
    multipliers : list[float] | None
        Inequality multiplier estimates, or None.
    stationary : bool
        Expected verdict.
    measure : float
        Expected descent rate.
    threshold : float
        Expected threshold.
    direction : list[float] | None
        Expected LP direction, or None when it is not unique.
    active_inequality, active_lower, active_upper : list[bool]
        Expected activity masks.
    derivative_count : int
        Expected value of both derivative counts.
    """

    objective: Callable[[FloatArray], FloatArray]
    gradient: Callable[[FloatArray], FloatArray]
    inequality: Callable[[FloatArray], FloatArray]
    inequality_jacobian: Callable[[FloatArray], FloatArray]
    lower: list[float]
    upper: list[float]
    point: list[float]
    tolerance: float | None
    multipliers: list[float] | None
    stationary: bool
    measure: float
    threshold: float
    direction: list[float] | None
    active_inequality: list[bool]
    active_lower: list[bool]
    active_upper: list[bool]
    derivative_count: int = 1


def _linear(
    coefficients: list[float],
) -> tuple[Callable[[FloatArray], FloatArray], Callable[[FloatArray], FloatArray]]:
    """Return the objective ``g @ x`` and its constant gradient g.

    Parameters
    ----------
    coefficients : list[float]
        Gradient g.

    Returns
    -------
    tuple[Callable[[FloatArray], FloatArray], Callable[[FloatArray], FloatArray]]
        Objective of design rows and gradient at one design.
    """
    g = np.asarray(coefficients, dtype=np.float64)
    return (lambda rows: rows @ g), (lambda point: g.copy())


def _constant_inequality(
    value: float, dimension: int
) -> tuple[Callable[[FloatArray], FloatArray], Callable[[FloatArray], FloatArray]]:
    """Return the inequality ``c = value`` and its zero Jacobian row.

    Parameters
    ----------
    value : float
        Constant residual.
    dimension : int
        Number of design variables.

    Returns
    -------
    tuple[Callable[[FloatArray], FloatArray], Callable[[FloatArray], FloatArray]]
        Residual of design rows and Jacobian row at one design.
    """
    return (lambda rows: np.full(rows.shape[0], value)), (lambda point: np.zeros(dimension))


_SQUARE_OBJECTIVE = (
    lambda rows: 0.1 * np.sum((rows - 2.0) ** 2, axis=1),
    lambda point: 0.2 * (point - 2.0),
)
_SHIFTED_ROW = (lambda rows: rows[:, 0] - 1.0, lambda point: np.array([1.0]))
_CASES = {
    "narrow-box-at-lower": _Case(
        *_linear([-1.0]),
        *_constant_inequality(-1.0, 1),
        [0.0],
        [1e-8],
        [0.0],
        None,
        None,
        False,
        1.0,
        1e-3,
        [1.0],
        [False],
        [True],
        [False],
    ),
    "narrow-box-inside": _Case(
        *_linear([-1.0]),
        *_constant_inequality(-1.0, 1),
        [0.0],
        [1e-8],
        [2.5e-9],
        None,
        None,
        False,
        1.0,
        1e-3,
        [1.0],
        [False],
        [False],
        [False],
    ),
    "small-interior-gradient": _Case(
        *_linear([6e-7, 6e-7]),
        *_constant_inequality(-1.0, 2),
        [0.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5],
        1e-6,
        None,
        True,
        6e-7,
        1e-6,
        None,
        [False],
        [False, False],
        [False, False],
    ),
    "active-sphere": _Case(
        *_linear([-1.0, -1.0]),
        lambda rows: np.sum(rows**2, axis=1) - 1.0,
        lambda point: 2.0 * point,
        [-2.0, -2.0],
        [2.0, 2.0],
        [0.7071067811865476, 0.7071067811865476],
        None,
        None,
        True,
        0.0,
        1e-3,
        None,
        [True],
        [False, False],
        [False, False],
    ),
    "barrier-without-multiplier": _Case(
        *_SQUARE_OBJECTIVE,
        *_SHIFTED_ROW,
        [0.0],
        [3.0],
        [0.999995],
        None,
        None,
        False,
        0.200001,
        1e-3,
        [1.0],
        [False],
        [False],
        [False],
    ),
    "barrier-with-multiplier": _Case(
        *_SQUARE_OBJECTIVE,
        *_SHIFTED_ROW,
        [0.0],
        [3.0],
        [0.999995],
        None,
        [0.2],
        True,
        0.0,
        1e-3,
        None,
        [True],
        [False],
        [False],
    ),
    "all-fixed": _Case(
        *_linear([1.0, 1.0]),
        *_constant_inequality(-1.0, 2),
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0],
        None,
        None,
        True,
        0.0,
        1e-3,
        [0.0, 0.0],
        [False],
        [True, True],
        [True, True],
        derivative_count=0,
    ),
}


def _problem(case: _Case) -> OptimizationProblem:
    """Build the problem of one case with its single nonlinear inequality.

    Parameters
    ----------
    case : _Case
        Stationarity case.

    Returns
    -------
    OptimizationProblem
        Problem with the case bounds, the checked design as start, and constraint tolerance
        ``1e-6``.
    """
    return OptimizationProblem(
        objective=case.objective,
        initial_design=np.asarray(case.point),
        bounds=Bounds(np.asarray(case.lower), np.asarray(case.upper)),
        constraints=NonlinearConstraints(inequality=case.inequality, tolerance=1e-6),
    )


@pytest.mark.parametrize("name", list(_CASES))
def test_stationarity_check_matches_the_reference_evidence(name: str) -> None:
    """The public check returns the analytic verdict, rate, threshold, and activity of each case.

    Parameters
    ----------
    name : str
        Case name.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The default descent tolerance is ``sqrt(1e-6) = 1e-3``. In the narrow box ``[0, 1e-8]``,
    the slope -1 gives the direction ``d = 1`` and the rate 1, because an inactive bound does not
    shorten d; the lower bound is active only at x = 0. The interior gradient ``6e-7`` has the
    rate ``6e-7``, below the strict tolerance ``1e-6``. At the touching point of the unit circle,
    the active row ``2 x @ d <= 0`` removes every descent direction of ``-x1 - x2``. The barrier
    design lies ``5e-6`` inside ``x <= 1``, beyond the activity tolerance, so the gradient
    ``0.2 * (0.999995 - 2) = -0.200001`` gives that rate. The multiplier 0.2 makes the row
    active, because ``0.2 * 1 > 1e-3``. With all bounds equal, the only direction is zero and no
    derivative is computed.

    Regression: the public check disagrees with the solvers' verdict, or the activity,
    threshold, or multiplier rule changes.
    """
    case = _CASES[name]

    def jacobian(problem: OptimizationProblem, point: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the exact inequality Jacobian and the empty equality Jacobian.

        Parameters
        ----------
        problem : OptimizationProblem
            Checked problem (unused by this exact model).
        point : FloatArray
            Design, shape (n_variables,).

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Jacobians of shapes (1, n_variables) and (0, n_variables).
        """
        return case.inequality_jacobian(point)[None, :], np.empty((0, point.size))

    evidence = verify_constrained_stationarity(
        _problem(case),
        case.point,
        options=StationarityOptions(tolerance=case.tolerance),
        gradient_function=lambda scalar, point: case.gradient(point),
        jacobian_function=jacobian,
        inequality_multipliers=case.multipliers,
    )
    assert evidence.stationary is case.stationary
    np.testing.assert_array_equal(evidence.active_inequalities, case.active_inequality)
    np.testing.assert_array_equal(evidence.active_lower_bounds, case.active_lower)
    np.testing.assert_array_equal(evidence.active_upper_bounds, case.active_upper)
    assert_allclose(evidence.threshold, case.threshold, rtol=1e-15)
    assert evidence.measure is not None
    assert_allclose(evidence.measure, case.measure, rtol=1e-10, atol=1e-12)
    if case.direction is not None:
        assert_allclose(evidence.direction, case.direction, rtol=0.0, atol=1e-12)
    assert evidence.gradient_evaluations == case.derivative_count
    assert evidence.jacobian_evaluations == case.derivative_count
    if case.derivative_count:
        assert evidence.linear_program is not None
        assert evidence.linear_program.status is OptimizationStatus.OPTIMAL
        assert evidence.linear_program.history == ()
    else:
        assert evidence.linear_program is None and evidence.linearization is None


def test_stationarity_check_rejects_invalid_inputs() -> None:
    """Invalid inputs raise ValueError before the objective callback runs.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem has one linear row, so the residual and multiplier counts are known without a
    callback. Each case breaks one input contract: the design lies outside the bounds, the scale
    is zero, the residual row has two inequality columns instead of one, or a multiplier is
    negative.

    Regression: invalid inputs reach the model or return a misleading verdict.
    """
    rows_seen: list[int] = []

    def objective(rows: FloatArray) -> FloatArray:
        """Return ``x1 + x2`` and record the number of evaluated rows.

        Parameters
        ----------
        rows : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            One objective value per row.
        """
        rows_seen.append(rows.shape[0])
        return rows[:, 0] + rows[:, 1]

    problem = OptimizationProblem(
        objective=objective,
        initial_design=np.zeros(2),
        bounds=Bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0])),
        linear_constraints=LinearConstraints(
            dimension=2, inequality_matrix=np.array([[1.0, 1.0]]), inequality_rhs=np.array([1.0])
        ),
    )
    with pytest.raises(ValueError, match="point must be one finite design"):
        verify_constrained_stationarity(problem, [2.0, 0.0])
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        verify_constrained_stationarity(problem, [0.0, 0.0], scale=0.0)
    wide = ConstraintValues(inequality=np.zeros((1, 2)), equality=np.empty((1, 0)))
    with pytest.raises(ValueError, match="constraint_values must hold one row"):
        verify_constrained_stationarity(problem, [0.0, 0.0], constraint_values=wide)
    with pytest.raises(ValueError, match="inequality_multipliers must be finite"):
        verify_constrained_stationarity(problem, [0.0, 0.0], inequality_multipliers=[-1.0])
    assert rows_seen == []


def _slp_problem() -> OptimizationProblem:
    """Return ``min (x1 - 1)^2 + (x2 - 1)^2`` subject to ``x1 + x2 - 1 <= 0`` on [-2, 2]^2.

    This helper takes no arguments.

    Returns
    -------
    OptimizationProblem
        Problem started at the origin. Its minimizer is [0.5, 0.5] on the active row.
    """
    return OptimizationProblem(
        objective=lambda rows: np.sum((rows - 1.0) ** 2, axis=1),
        initial_design=np.zeros(2),
        bounds=Bounds(np.array([-2.0, -2.0]), np.array([2.0, 2.0])),
        constraints=NonlinearConstraints(inequality=lambda rows: rows[:, 0] + rows[:, 1] - 1.0),
    )


def test_constrained_results_keep_the_evidence_of_their_verdict() -> None:
    """The SLP result keeps the evidence of its final check, and the evidence agrees with it.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At [0.5, 0.5] the gradient ``[-1, -1]`` is normal to the active row, so the default check
    passes at the returned design. ``verify=False`` runs no check. A zero tolerance accepts only
    an exact zero rate, so the verdict can go either way; the status must follow it.

    Regression: the result hides the evidence, or the evidence disagrees with the status.
    """
    result = sequential_linear_programming(_slp_problem())
    assert result.status is OptimizationStatus.CONVERGED
    evidence = result.stationarity_evidence
    assert evidence is not None and evidence.stationary
    assert evidence.linearization is not None
    np.testing.assert_array_equal(evidence.linearization.point, result.point)

    unchecked = sequential_linear_programming(
        _slp_problem(), options=SlpOptions(stationarity=StationarityOptions(verify=False))
    )
    assert unchecked.stationarity_evidence is None

    strict = sequential_linear_programming(
        _slp_problem(), options=SlpOptions(stationarity=StationarityOptions(tolerance=0.0))
    )
    assert strict.status in (OptimizationStatus.CONVERGED, OptimizationStatus.STALLED)
    assert strict.stationarity_evidence is not None
    assert strict.stationarity_evidence.stationary == (
        strict.status is OptimizationStatus.CONVERGED
    )
