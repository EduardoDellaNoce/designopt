# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Independent checks for certificates of a conic program.

A separating multiplier (y,z) with z in the dual cone and A.T y + G.T z = 0
would give z.s = b.y + h.z for every feasible design. A negative right side
therefore proves infeasibility. A direction d with A d = 0, -G d in the cone
and c.d < 0 contradicts dual feasibility. It proves unboundedness when a
feasible origin is available.

A small sign error can change either conclusion. For example, a small positive
slope of an inequality eventually blocks an infinite ray. These checks use
rational sums on the stored coefficients. For a packed symmetric matrix, two
rational factors enclose the irrational off-diagonal factor. If both endpoint
matrices are positive semidefinite, their convex combination is too. This
sufficient check can decline a certificate on the cone boundary.

An optimality certificate needs two actual feasible points. Pivoted
orthogonal factorization selects independent equations and variables.
An exact solve corrects the selected variables. Every equation and cone
is then checked on these rational coordinates. This step matters even
when a floating-point residual is tiny. A small equality error can open
an infeasible matrix face. A small dual error can hide a descent direction
along an unrestricted variable.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import isqrt

import numpy as np
from scipy.linalg import qr

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.point.methods._conic_scaling import _blocks, _margin
from designoptpy.point.methods._gap import _round_up, checked_gaps
from designoptpy.point.methods._rational_basis import solve_exact
from designoptpy.point.methods.simplex import _short_multipliers
from designoptpy.point.program_models import (
    ConicProgram,
    NonnegativeCone,
    SecondOrderCone,
    _Cone,
)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class ConicInfeasibilityCertificate(ImmutableArrayRecord):
    """Separating multipliers for an infeasible conic program.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    equality_multipliers : FloatArray
        Free multipliers y, shape (m,).
    cone_multipliers : FloatArray
        Multipliers z in the product cone, shape (k,). Together they give
        A.T @ y + G.T @ z = 0.
    contradiction : float
        Positive value of -(b @ y + h @ z). Feasibility would require a
        nonnegative inner product of the slack with z.
    """

    equality_multipliers: FloatArray
    cone_multipliers: FloatArray
    contradiction: float


def _dot(left: FloatArray, right: FloatArray | list[Fraction]) -> Fraction:
    """Sum the products of the stored binary fractions without rounding."""
    total = Fraction()
    for j in np.flatnonzero(left):
        value = right[j]
        weight = value if isinstance(value, Fraction) else Fraction(float(value))
        total += Fraction(float(left[j])) * weight
    return total


def _positive_semidefinite(values: list[Fraction], order: int, factor: Fraction) -> bool:
    """Check scalar pivots and their Schur complements with rational arithmetic."""
    matrix = [[Fraction(0)] * order for _ in range(order)]
    index = 0
    for i in range(order):
        for j in range(i, order):
            value = values[index] if i == j else values[index] * factor
            matrix[i][j] = matrix[j][i] = value
            index += 1
    for i, row in enumerate(matrix):
        if row[i] < 0:
            return False
        if row[i] == 0:
            # A zero diagonal entry requires a zero row in a semidefinite matrix.
            if any(row[i + 1 :]):
                return False
            continue
        for j in range(i + 1, order):
            for k in range(j, order):
                matrix[j][k] -= row[j] * row[k] / row[i]
    return True


def _in_cone(cones: tuple[_Cone, ...], values: list[Fraction]) -> bool:
    """Certify membership for a ray or separating multiplier without a tolerance."""
    for cone, block in _blocks(cones):
        v = values[block]
        if isinstance(cone, NonnegativeCone):
            if min(v) < 0:
                return False
        elif isinstance(cone, SecondOrderCone):
            if v[0] < 0 or v[0] ** 2 < sum(x * x for x in v[1:]):
                return False
        else:
            denominator = 2**64
            lower = isqrt(denominator**2 // 2)
            for numerator in (lower, lower + 1):
                if not _positive_semidefinite(v, cone.order, Fraction(numerator, denominator)):
                    return False
    return True


def _separation(
    program: ConicProgram, y: FloatArray, z: FloatArray
) -> ConicInfeasibilityCertificate | None:
    """Try both the original and noise-reduced multipliers on the supplied coefficients."""
    for signed, weights in ((y, z), _short_multipliers(y, z)):
        contradiction = -(_dot(program.b, signed) + _dot(program.h, weights))
        if contradiction <= 0 or any(
            _dot(a, signed) + _dot(g, weights) != 0
            for a, g in zip(program.A.T, program.G.T, strict=True)
        ):
            continue
        if not _in_cone(program.cones, [Fraction(float(t)) for t in weights]):
            continue
        if contradiction <= float(np.finfo(float).max) and float(contradiction) > 0.0:
            return ConicInfeasibilityCertificate(
                equality_multipliers=signed,
                cone_multipliers=weights,
                contradiction=float(contradiction),
            )
    return None


def _descent_ray(program: ConicProgram, direction: FloatArray) -> FloatArray | None:
    """Check dual infeasibility independently of the origin."""
    short, _ = _short_multipliers(direction, np.empty(0))
    for ray in (direction, short):
        if _dot(program.c, ray) >= 0 or any(_dot(row, ray) for row in program.A):
            continue
        if _in_cone(program.cones, [-_dot(row, ray) for row in program.G]):
            return ray
    return None


def _witness(program: ConicProgram, point: FloatArray) -> list[Fraction] | None:
    """Reconstruct a feasible point from free coordinates on the original equalities."""
    values = [Fraction(float(t)) for t in point]
    matrix, target = program.A, program.b
    if target.size:
        # Numerical rank only selects a candidate basis. A bad selection
        # cannot certify a point because every original row is checked below.
        rank = int(np.linalg.matrix_rank(matrix))
        if rank:
            rows = qr(matrix.T, pivoting=True, mode="r")[1][:rank]
            columns = qr(matrix[rows], pivoting=True, mode="r")[1][:rank]
            for j in columns:
                values[j] = Fraction()
            restored = solve_exact(
                matrix[np.ix_(rows, columns)],
                [Fraction(float(target[i])) - _dot(matrix[i], values) for i in rows],
            )
            if restored is None:
                return None
            for j, value in zip(columns, restored, strict=True):
                values[j] = value
        if any(
            _dot(row, values) != Fraction(float(rhs))
            for row, rhs in zip(matrix, target, strict=True)
        ):
            return None
    slack = [
        Fraction(float(rhs)) - _dot(row, values)
        for row, rhs in zip(program.G, program.h, strict=True)
    ]
    return values if _in_cone(program.cones, slack) else None


def _origin(program: ConicProgram, point: FloatArray) -> bool:
    """Require the reported point to represent a verified feasible origin."""
    try:
        values = _witness(program, point)
        return values is not None and bool(np.array_equal(point, np.asarray(values, dtype=float)))
    except (ArithmeticError, np.linalg.LinAlgError, ValueError):
        return False


def _repair_point(normalized: ConicProgram, point: FloatArray) -> FloatArray:
    """Correct small primal errors using supporting planes of near-active cone faces.

    A supporting plane is a linear inequality valid throughout the cone. The
    least-squares correction targets a small interior margin on each tight
    plane. Curvature can still block the step. The caller checks the resulting
    point independently, including membership in the original cones.
    """
    slack = normalized.h - normalized.G @ point
    rows = list(normalized.A)
    target = list(normalized.b - normalized.A @ point)
    margin = 64.0 * np.finfo(float).eps
    for cone, block in _blocks(normalized.cones):
        s, g = slack[block], normalized.G[block]
        if isinstance(cone, NonnegativeCone):
            active = s < margin
            rows.extend(g[active])
            target.extend(s[active] - margin)
        elif isinstance(cone, SecondOrderCone):
            radius = np.hypot.reduce(s[1:])
            if s[0] - radius < margin:
                normal = np.r_[1.0, -s[1:] / (radius or 1.0)]
                rows.append(normal @ g)
                target.append(s[0] - radius - margin)
        else:
            values, vectors = np.linalg.eigh(cone.unpack(s))
            for value, vector in zip(values, vectors.T, strict=True):
                if value < margin:
                    # Every unit vector v requires v.T @ S @ v >= 0.
                    rows.append(cone.pack(np.outer(vector, vector)) @ g)
                    target.append(value - margin)
    if not rows:
        return point
    change = np.linalg.lstsq(np.asarray(rows), np.asarray(target), rcond=None)[0]
    return np.asarray(point + change)


def _violations(cones: tuple[_Cone, ...], slack: FloatArray) -> FloatArray:
    """Return one signed violation per nonnegative entry or coupled cone."""
    values: list[float] = []
    for cone, block in _blocks(cones):
        if isinstance(cone, NonnegativeCone):
            values.extend(-slack[block])
        else:
            values.append(-_margin(cone, slack[block]))
    return np.asarray(values)


@dataclass(frozen=True, slots=True)
class _Candidate:
    """Recovered coordinates and independent numerical tests in the original problem."""

    point: FloatArray
    objective: float
    y: FloatArray
    z: FloatArray
    slack: FloatArray
    primal: float
    dual: float
    feasible: bool
    lower_bound: float
    gap: float
    near_optimum: bool


def _check(
    program: ConicProgram,
    point: FloatArray,
    y: FloatArray,
    z: FloatArray,
    equality_scale: FloatArray,
    cone_scale: FloatArray,
    tolerance: float,
) -> _Candidate:
    """Test primal membership, dual balance, complementarity and gap in caller units."""
    objective = float(program.c @ point)
    slack = program.h - program.G @ point
    error = np.abs(program.A @ point - program.b)
    primal = max(
        float(np.max(error, initial=0.0)),
        float(np.max(_violations(program.cones, slack), initial=0.0)),
    )
    feasible = bool(
        np.all(error <= tolerance * equality_scale)
        and np.all(_violations(program.cones, slack / cone_scale) <= tolerance)
    )
    balance = np.abs(program.c + program.A.T @ y + program.G.T @ z)
    # A tiny uncancelled coefficient on a free coordinate can hide a descent
    # direction at any distance. Each balance must pass on its own terms.
    terms = np.abs(program.c) + np.abs(program.A).T @ np.abs(y) + np.abs(program.G).T @ np.abs(z)
    dual = float(np.max(balance))
    lower = -float(program.b @ y + program.h @ z)
    gap = objective - lower
    complementarity = float(slack @ z)
    if not np.isfinite(
        np.r_[point, y, z, slack, primal, dual, terms, lower, gap, complementarity]
    ).all():
        raise FloatingPointError("The recovered conic candidate is not finite.")
    cost = np.abs(program.c)
    cost_scale = float(np.max(cost)) or 1.0
    gap_limit = tolerance * max(cost_scale, abs(objective))
    near_optimum = bool(
        feasible
        and np.all(_violations(program.cones, z) <= 0.0)
        and np.all(balance <= tolerance * terms)
        and dual <= tolerance * cost_scale
        and abs(gap) <= gap_limit
        and abs(complementarity) <= gap_limit
    )
    return _Candidate(
        point, objective, y, z, slack, primal, dual, feasible, lower, gap, near_optimum
    )


def _dual_witness(program: ConicProgram, candidate: _Candidate) -> list[Fraction] | None:
    """Write dual feasibility as a conic program on (y, z). The slack is z."""
    m, k = program.b.size, program.h.size
    if not program.c.any():
        return [Fraction()] * (m + k)
    if not m + k:
        return None
    dual = ConicProgram(
        np.r_[program.b, program.h],
        np.column_stack((program.A.T, program.G.T)),
        -program.c,
        np.column_stack((np.zeros((k, m)), -np.eye(k))),
        np.zeros(k),
        program.cones,
    )
    multipliers = np.r_[candidate.y, candidate.z]
    weights = _witness(dual, multipliers)
    if weights is None:
        weights = _witness(dual, _repair_point(dual, multipliers))
    return weights


def _verify_optimality(
    program: ConicProgram,
    normalized: ConicProgram,
    candidate: _Candidate,
    equality_scale: FloatArray,
    cone_scale: FloatArray,
    tolerance: float,
) -> _Candidate | None:
    """Prove both bounds, then test the outward-rounded objective gap."""
    primal = _witness(program, candidate.point)
    if primal is None:
        primal = _witness(program, _repair_point(normalized, candidate.point))
    if primal is None:
        return None
    weights = _dual_witness(program, candidate)
    if weights is None:
        return None
    m = program.b.size
    upper = _round_up(_dot(program.c, primal))
    negative_lower = _round_up(_dot(program.b, weights[:m]) + _dot(program.h, weights[m:]))
    if upper is None or negative_lower is None:
        return None
    gap, _ = checked_gaps(upper, -negative_lower)
    cost_scale = float(np.max(np.abs(program.c))) or 1.0
    if gap is None or gap > tolerance * max(cost_scale, abs(upper)):
        return None
    rounded = _check(
        program,
        np.asarray(primal, dtype=float),
        np.asarray(weights[:m], dtype=float),
        np.asarray(weights[m:], dtype=float),
        equality_scale,
        cone_scale,
        tolerance,
    )
    if not rounded.feasible or rounded.dual > tolerance * cost_scale:
        return None
    return replace(rounded, objective=upper, lower_bound=-negative_lower, gap=gap)
