# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Gomory mixed-integer cuts for a branch-and-bound node.

An exact basis solve gives a row ``x_B + sum(a_j d_j) = beta`` in the
original coordinates. The basic variable x_B must be integer. Each d_j is
a nonnegative distance from a bound or an inequality slack. For integer
distances we can subtract any integer from a_j and preserve the equation
modulo one. We choose the shift that gives the smaller cut coefficient.

Let f be the fractional part of beta, with 0 < f < 1. The shifted sum
must be at least f or at most f - 1. In the first case its positive terms
sum to at least f. In the second case the negative terms have total
magnitude at least 1 - f. Dividing each term's magnitude by its respective
threshold gives a nonnegative sum of at least one in either case.

We substitute the slacks and bound distances exactly. For a cut
``a @ x <= b``, changing a coefficient by delta requires adding at least
``max(delta * x_j)`` over the node interval to b. Directed rounding selects
a finite endpoint for this maximum. Rounding the corrected b upward then
preserves every feasible integer design. This follows the safe rounding
principle of Cook, Dash, Fukasawa and Goycoolea (2009). Descendants retain
the bounds and rows used in this proof. A sibling need not satisfy them.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, IntArray
from designoptpy.point.methods._gap import _round_up
from designoptpy.point.methods._rational_basis import active_basis, solve_exact
from designoptpy.point.problem import Bounds
from designoptpy.point.program_models import LinearProgram
from designoptpy.point.results import SimplexBasis


def _safe_row(
    row: list[Fraction], rhs: Fraction, bounds: Bounds, point: FloatArray
) -> tuple[FloatArray, float] | None:
    """Convert the exact cut to float64 and discard weak or poorly scaled rows."""
    scale = max(map(abs, row))
    if not scale:
        return None
    rhs /= scale
    rounded = np.zeros(len(row))
    activity = Fraction()
    for j, value in enumerate(row):
        if not value:
            continue
        value /= scale
        lower, upper = float(bounds.lower[j]), float(bounds.upper[j])
        # Rounding down needs a lower bound. Rounding up needs an upper bound.
        down = abs(lower) <= abs(upper)
        coefficient = _round_up(-value if down else value)
        if coefficient is None:
            return None
        coefficient = -coefficient if down else coefficient
        change = Fraction(coefficient) - value
        if change:
            endpoint = lower if down else upper
            if not math.isfinite(endpoint):
                return None
            rhs += change * Fraction(endpoint)
        rounded[j] = coefficient
        activity += Fraction(coefficient) * Fraction(float(point[j]))

    # The largest coefficient has magnitude one. These filters affect cut quality only.
    limit = _round_up(rhs)
    if limit is None or activity - Fraction(limit) < Fraction(1, 10**7):
        return None
    if np.min(np.abs(rounded[rounded != 0])) < 1e-8:
        return None
    return rounded, limit


def _mixed_integer_row(
    rows: FloatArray,
    rhs: FloatArray,
    weights: list[Fraction],
    slack_rows: int,
    target: int,
    endpoints: FloatArray,
    at_upper: BoolArray,
    integer: BoolArray,
) -> tuple[list[Fraction], Fraction] | None:
    """Apply the integer shifts and substitute the distances and slacks."""
    coefficients = [Fraction()] * endpoints.size
    beta = Fraction()
    for i, weight in enumerate(weights):
        if weight:
            beta += weight * Fraction(float(rhs[i]))
            for column in np.flatnonzero(rows[i]):
                coefficients[column] += weight * Fraction(float(rows[i, column]))

    # The basis solve gives unit weight on the target and zero on other basic designs.
    coefficients[target] = Fraction()
    for j, value in enumerate(coefficients):
        if value:
            if not math.isfinite(endpoints[j]):
                # The origin of a split variable does not give a one-sided distance.
                return None
            beta -= value * Fraction(float(endpoints[j]))
    f = beta % 1
    if not f:
        return None

    def weight_for(value: Fraction) -> Fraction:
        """Return the contribution per unit of nonnegative distance."""
        return value / f if value >= 0 else -value / (1 - f)

    # Move the distance terms to the left of a <= inequality.
    cut = [Fraction()] * endpoints.size
    limit = Fraction(-1)
    for j, value in enumerate(coefficients):
        if not value:
            continue
        sign = -1 if at_upper[j] else 1
        value *= sign
        endpoint = Fraction(float(endpoints[j]))
        if integer[j] and endpoint.denominator == 1:
            value %= 1
            if value > f:
                value -= 1
        cut[j] = -sign * weight_for(value)
        limit += cut[j] * endpoint

    # An inequality slack is b_i - A_i x. Equality slacks are fixed at zero.
    for i in range(slack_rows):
        if weights[i]:
            multiplier = weight_for(weights[i])
            limit += multiplier * Fraction(float(rhs[i]))
            for column in np.flatnonzero(rows[i]):
                cut[column] += multiplier * Fraction(float(rows[i, column]))
    return cut, limit


def gomory_cut(
    relaxation: LinearProgram, basis: SimplexBasis, point: FloatArray, integers: IntArray
) -> tuple[FloatArray, float] | None:
    """Separate the relaxed design with one safe Gomory mixed-integer cut.

    Parameters
    ----------
    relaxation : LinearProgram
        Continuous node model, including inherited cuts and current bounds.
    basis : SimplexBasis
        Basis of this relaxation.
    point : FloatArray
        Finite relaxed design, shape (n,). It guides row selection only.
    integers : IntArray
        Indices of the original integer variables.

    Returns
    -------
    tuple of FloatArray and float or None
        Coefficients and limit of a violated <= row, or None without a suitable row.
    """
    active, basic = active_basis(relaxation, basis)
    integer = np.zeros(point.size, dtype=bool)
    integer[integers] = True
    targets = basic[integer[basic]]
    distances = np.abs(point[targets] - np.rint(point[targets]))
    if not np.any(distances):
        return None

    rows = np.vstack(
        (np.asarray(relaxation.inequality_matrix), np.asarray(relaxation.equality_matrix))
    )[active]
    rhs = np.concatenate(
        (np.asarray(relaxation.inequality_rhs), np.asarray(relaxation.equality_rhs))
    )[active]
    slack_rows = int(np.count_nonzero(active < basis.inequality_count))
    bounds = relaxation.bounds
    endpoints = np.where(basis.at_upper, bounds.upper, bounds.lower)
    for k in np.argsort(-distances):
        if not distances[k]:
            break
        target = int(targets[k])
        unit = [Fraction(int(j == target)) for j in basic]
        weights = solve_exact(rows[:, basic].T, unit)
        if weights is None:
            return None
        exact = _mixed_integer_row(
            rows, rhs, weights, slack_rows, target, endpoints, basis.at_upper, integer
        )
        if exact is not None and (cut := _safe_row(*exact, bounds, point)) is not None:
            return cut
    return None
