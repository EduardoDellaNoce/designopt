# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the simplex returns the evidence that decided its status.

Each case is a small linear program whose status has an analytic reason: an optimum with known
multipliers, an infeasible row combination with known multipliers, rows whose Phase I residual is
rounding noise, or a recession direction. The tests read only public result fields.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from dataclasses import dataclass, field

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point import LinearProgrammingResult, OptimizationStatus, simplex


@dataclass(frozen=True)
class _Case:
    """One linear program and the evidence that its status requires.

    Attributes
    ----------
    linear : list[float]
        Objective coefficients; the constant is zero.
    inequality_matrix, inequality_rhs : list[list[float]] | None, list[float] | None
        Inequality rows ``A @ x <= b``, or None.
    equality_matrix, equality_rhs : list[list[float]] | None, list[float] | None
        Equality rows ``E @ x == e``, or None.
    lower : list[float]
        Lower bounds; ``-inf`` makes a coordinate free.
    status : OptimizationStatus
        Expected status.
    verdicts : list[bool]
        Expected ``contradiction is not None`` pattern of the infeasibility candidates.
    point : list[float] | None
        Expected optimum, or None.
    inequality_multipliers, equality_multipliers : list[float] | None
        Expected caller-unit multipliers of an optimum, or None.
    dual_lower_bound : float | None
        Expected dual lower bound of an optimum, or None.
    certificate_equality : list[float] | None
        Expected verified equality multipliers of an infeasible case, or None.
    contradiction : float | None
        Expected verified contradiction, or None.
    ray : list[float] | None
        Expected normalized recession direction, or None.
    """

    linear: list[float]
    inequality_matrix: list[list[float]] | None
    inequality_rhs: list[float] | None
    equality_matrix: list[list[float]] | None
    equality_rhs: list[float] | None
    lower: list[float]
    status: OptimizationStatus
    verdicts: list[bool] = field(default_factory=list)
    point: list[float] | None = None
    inequality_multipliers: list[float] | None = None
    equality_multipliers: list[float] | None = None
    dual_lower_bound: float | None = None
    certificate_equality: list[float] | None = None
    contradiction: float | None = None
    ray: list[float] | None = None


_FREE_ROWS = [[1.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
_CASES = {
    "optimal-two-rows": _Case(
        [-1.0, -1.0],
        [[1.0, 2.0], [3.0, 1.0]],
        [4.0, 6.0],
        None,
        None,
        [0.0, 0.0],
        OptimizationStatus.OPTIMAL,
        point=[1.6, 1.2],
        inequality_multipliers=[0.4, 0.2],
        equality_multipliers=[],
        dual_lower_bound=-2.8,
    ),
    "infeasible-equality": _Case(
        [1.0],
        None,
        None,
        [[-1.0]],
        [1.0],
        [0.0],
        OptimizationStatus.INFEASIBLE,
        verdicts=[True],
        certificate_equality=[-1.0],
        contradiction=1.0,
    ),
    "infeasible-real-rows": _Case(
        [0.0, 0.0],
        None,
        None,
        [[0.1, 0.7], [0.3, 0.9], [0.4, 1.6]],
        [1.0, 2.0, 5.0],
        [0.0, 0.0],
        OptimizationStatus.INFEASIBLE,
        verdicts=[False, True],
        certificate_equality=[0.625, 0.625, -0.625],
        contradiction=1.25,
    ),
    "rounding-noise-free-rows": _Case(
        [0.0, 0.0],
        None,
        None,
        _FREE_ROWS,
        [2.0**21, 3.0 * 2.0**20, 5.0 * 2.0**20],
        [-np.inf, -np.inf],
        OptimizationStatus.NUMERICAL_ERROR,
        verdicts=[False, False],
    ),
    "proven-free-rows": _Case(
        [0.0, 0.0],
        None,
        None,
        _FREE_ROWS,
        [2.0**21, 3.0 * 2.0**20, 5.0 * 2.0**20 + 1.0],
        [-np.inf, -np.inf],
        OptimizationStatus.INFEASIBLE,
        verdicts=[True],
        certificate_equality=[1.0, 1.0, -1.0],
        contradiction=1.0,
    ),
    "unbounded-half-line": _Case(
        [-1.0], None, None, None, None, [0.0], OptimizationStatus.UNBOUNDED, ray=[1.0]
    ),
    "unbounded-free-coordinate": _Case(
        [0.0, -1.0],
        None,
        None,
        [[3.0, 0.0]],
        [1.0],
        [-np.inf, -np.inf],
        OptimizationStatus.UNBOUNDED,
        ray=[0.0, 1.0],
    ),
}


def _solve_case(case: _Case) -> LinearProgrammingResult:
    """Solve one case with the default simplex options.

    Parameters
    ----------
    case : _Case
        Program of the case.

    Returns
    -------
    LinearProgrammingResult
        Simplex result with its evidence fields.
    """
    return simplex(
        case.linear,
        0.0,
        case.inequality_matrix,
        case.inequality_rhs,
        case.equality_matrix,
        case.equality_rhs,
        case.lower,
        None,
    )


@pytest.mark.parametrize("name", list(_CASES))
def test_simplex_returns_the_evidence_of_its_status(name: str) -> None:
    """Each status carries its own evidence, and the evidence of other statuses is unavailable.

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
    ``optimal-two-rows`` has the vertex [1.6, 1.2] where both rows bind. The row duals in the
    scaled tableau are [-0.8, -0.6] with row scales 2 and 3, so the caller multipliers are
    [0.4, 0.2], and ``-1 + 0.4 + 0.6 = 0`` and ``-1 + 0.8 + 0.2 = 0``. ``infeasible-equality``
    has ``-x = 1`` with ``x >= 0``: the multiplier -1 gives ``x >= 0 > -1``, a contradiction of 1.
    In ``infeasible-real-rows`` the plain multipliers [1, 1, -1] fail, because the rounded
    coefficients do not cancel on the second coordinate; the margin candidate
    [0.625, 0.625, -0.625] proves ``0 >= 1.25``. The free rows have the solution [2^20, 2^20],
    so no candidate may pass; adding 1 to the last right-hand side makes [1, 1, -1] a proof of
    ``0 = 1``. The rays are ``x -> +inf`` and ``x2 -> +inf``.

    Regression: the result hides the certificate, the candidates, or the ray that decided the
    status, or reports evidence for another status.
    """
    case = _CASES[name]
    result = _solve_case(case)
    assert result.status is case.status
    assert [c.contradiction is not None for c in result.infeasibility_candidates] == case.verdicts
    if case.status is OptimizationStatus.OPTIMAL:
        assert case.point is not None and case.dual_lower_bound is not None
        assert case.inequality_multipliers is not None and case.equality_multipliers is not None
        assert result.inequality_multipliers is not None
        assert result.equality_multipliers is not None
        assert result.dual_lower_bound is not None and result.duality_gap is not None
        assert result.dual_certificate is not None and result.dual_certificate.certified
        assert_allclose(result.point, case.point, rtol=1e-12, atol=1e-12)
        assert_allclose(
            result.inequality_multipliers, case.inequality_multipliers, rtol=1e-9, atol=1e-12
        )
        assert_allclose(
            result.equality_multipliers, case.equality_multipliers, rtol=1e-9, atol=1e-12
        )
        assert_allclose(result.dual_lower_bound, case.dual_lower_bound, rtol=1e-9)
        assert abs(result.duality_gap) <= 1e-12
    else:
        assert result.inequality_multipliers is None
        assert result.equality_multipliers is None
        assert result.dual_lower_bound is None and result.duality_gap is None
        assert result.dual_certificate is None
    if case.status is OptimizationStatus.INFEASIBLE:
        assert case.certificate_equality is not None and case.contradiction is not None
        certificate = result.infeasibility_certificate
        assert certificate is not None
        assert_allclose(certificate.equality_multipliers, case.certificate_equality, rtol=1e-8)
        assert certificate.inequality_multipliers.shape == (0,)
        assert_allclose(certificate.contradiction, case.contradiction, rtol=1e-8)
        last = result.infeasibility_candidates[-1]
        assert last.contradiction == certificate.contradiction
        np.testing.assert_array_equal(last.equality_multipliers, certificate.equality_multipliers)
    else:
        assert result.infeasibility_certificate is None
    if case.status is OptimizationStatus.UNBOUNDED:
        assert case.ray is not None and result.unbounded_ray is not None
        ray = result.unbounded_ray / np.max(np.abs(result.unbounded_ray))
        assert_allclose(ray, case.ray, rtol=0.0, atol=1e-12)
    else:
        assert result.unbounded_ray is None


def test_simplex_multipliers_satisfy_stationarity_at_the_optimum() -> None:
    """The caller-unit multipliers balance the objective gradient, and the dual bound is tight.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At the vertex [1.6, 1.2] of ``optimal-two-rows`` no bound is active, so the convention
    ``linear + A.T @ lambda = 0`` holds without bound multipliers. A tight dual bound equals the
    optimal objective -2.8.

    Regression: a sign or scale error in the caller-unit conversion.
    """
    case = _CASES["optimal-two-rows"]
    result = _solve_case(case)
    assert result.inequality_multipliers is not None and result.dual_lower_bound is not None
    stationarity = np.asarray(case.linear) + np.asarray(case.inequality_matrix).T @ (
        result.inequality_multipliers
    )
    assert_allclose(stationarity, [0.0, 0.0], rtol=0.0, atol=1e-12)
    assert_allclose(result.dual_lower_bound, result.objective_value, rtol=0.0, atol=1e-12)


def test_simplex_multipliers_at_extreme_scales_are_finite_or_unavailable() -> None:
    """A representable multiplier survives extreme row and objective scales; another is None.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first program minimizes ``-1e308 * x1 + 1e308 * x2`` subject to ``1e308 * x1 = 0`` and
    ``1e308 * (x1 + x2) = 0`` on ``[0, 1]**2``. Its optimum is the origin, and the multipliers
    [2, -1] satisfy stationarity with zero bound multipliers. The caller-unit conversion multiplies
    a tableau dual by the objective scale 1e308 and divides it by the row scale 1e308. Computed in
    that order, the product overflows to infinity. Stationarity is checked after division by 1e308,
    and the remainder must be a nonnegative lower-bound multiplier, because both coordinates sit at
    their lower bounds.

    The second program minimizes ``-x`` subject to ``1e-310 * x <= 1e-310`` on ``[0, 2]``. Its
    optimum is x = 1 with the multiplier 1e310, which float64 cannot represent, so the result
    reports it as unavailable.

    Regression: the conversion overflows in an intermediate product and reports an infinite
    multiplier for a representable value, or reports an unrepresentable multiplier as infinity
    instead of None. Neither case may change the OPTIMAL status.
    """
    linear = np.array([-1e308, 1e308])
    rows = np.array([[1e308, 0.0], [1e308, 1e308]])
    result = simplex(linear, 0.0, None, None, rows, [0.0, 0.0], [0.0, 0.0], [1.0, 1.0])
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, [0.0, 0.0], rtol=0.0, atol=1e-12)
    assert result.equality_multipliers is not None
    assert np.all(np.isfinite(result.equality_multipliers))
    lower_bound_multipliers = linear / 1e308 + (rows / 1e308).T @ result.equality_multipliers
    assert np.all(lower_bound_multipliers >= -1e-12)

    result = simplex([-1.0], 0.0, [[1e-310]], [1e-310], None, None, [0.0], [2.0])
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, [1.0], rtol=1e-12)
    assert result.inequality_multipliers is None
