# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the simplex returns the evidence that decided its status.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from dataclasses import dataclass, field

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point import LinearProgrammingResult, OptimizationStatus, SimplexOptions, simplex


@dataclass(frozen=True)
class _Case:
    """One linear program and the evidence that its status requires.

    Attributes
    ----------
    verdicts : list[bool]
        Expected ``contradiction is not None`` pattern of the infeasibility candidates.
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
    # Both rows bind at [1.6, 1.2]. Scaled row duals [-0.8, -0.6] over row scales 2 and 3
    # give the caller multipliers [0.4, 0.2]: -1 + 0.4 + 0.6 = 0 and -1 + 0.8 + 0.2 = 0.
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
    # -x = 1 with x >= 0: the multiplier -1 gives x >= 0 > -1, a contradiction of 1.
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
    # The rounded coefficients do not cancel for [1, 1, -1]. The margin candidate
    # [0.625, 0.625, -0.625] proves 0 >= 1.25.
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
    # The free rows have the solution [2^20, 2^20], so no candidate may pass.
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
    # Adding 1 to the last right-hand side makes [1, 1, -1] a proof of 0 = 1.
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
    # The rays are x -> +inf here and x2 -> +inf in the next case.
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
    """Solve one case with the default simplex options."""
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
    """Each status carries its own evidence, and the evidence of other statuses is unavailable."""
    case = _CASES[name]
    result = _solve_case(case)
    assert result.status is case.status
    candidates = result.infeasibility_candidates
    verdicts = [c.contradiction is not None for c in candidates]
    if (
        name == "rounding-noise-free-rows"
        and candidates
        and candidates[0].separation <= SimplexOptions().tolerance
    ):
        # The dot product can round to zero. Then Phase I stops before the margin attempt.
        assert verdicts == [False]
        assert candidates[0].stationarity_residual is None
    else:
        assert verdicts == case.verdicts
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
    """At the optimum, caller-unit multipliers are stationary and the dual bound is tight."""
    case = _CASES["optimal-two-rows"]
    result = _solve_case(case)
    assert result.inequality_multipliers is not None and result.dual_lower_bound is not None
    # No bound is active at [1.6, 1.2], so linear + A.T @ lambda = 0 needs no bound terms.
    stationarity = np.asarray(case.linear) + np.asarray(case.inequality_matrix).T @ (
        result.inequality_multipliers
    )
    assert_allclose(stationarity, [0.0, 0.0], rtol=0.0, atol=1e-12)
    assert_allclose(result.dual_lower_bound, result.objective_value, rtol=0.0, atol=1e-12)


def test_simplex_multipliers_at_extreme_scales_are_finite_or_unavailable() -> None:
    """A representable multiplier survives extreme scales; an unrepresentable one is None."""
    # The optimum is the origin with multipliers [2, -1]. A tableau dual times the objective
    # scale 1e308 overflows unless the conversion also divides by the row scale 1e308.
    linear = np.array([-1e308, 1e308])
    rows = np.array([[1e308, 0.0], [1e308, 1e308]])
    result = simplex(linear, 0.0, None, None, rows, [0.0, 0.0], [0.0, 0.0], [1.0, 1.0])
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, [0.0, 0.0], rtol=0.0, atol=1e-12)
    assert result.equality_multipliers is not None
    assert np.all(np.isfinite(result.equality_multipliers))
    # Both coordinates sit at their lower bounds, so the remainder must be a nonnegative
    # lower-bound multiplier.
    lower_bound_multipliers = linear / 1e308 + (rows / 1e308).T @ result.equality_multipliers
    assert np.all(lower_bound_multipliers >= -1e-12)

    # The optimum x = 1 has the multiplier 1e310, which float64 cannot represent.
    result = simplex([-1.0], 0.0, [[1e-310]], [1e-310], None, None, [0.0], [2.0])
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, [1.0], rtol=1e-12)
    assert result.inequality_multipliers is None
