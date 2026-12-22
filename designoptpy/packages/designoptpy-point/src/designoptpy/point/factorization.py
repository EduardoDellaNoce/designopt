# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Symmetric indefinite systems and the trust-region secular equation.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The inertia of a real symmetric matrix counts its positive, negative and zero eigenvalues.
For example, a negative count greater than zero identifies a direction of negative curvature
in a Hessian. Symmetric elimination preserves inertia by Sylvester's law of inertia.
It reduces the matrix to a block diagonal matrix D, where each block is a pivot.

Bunch and Kaufman (1977) compare a diagonal element with the largest off-diagonal entry
in its column. If necessary, they also inspect the row of that entry. A large enough
diagonal element can serve as a scalar pivot. Otherwise the two indices form a pivot
with negative determinant, hence one eigenvalue of each sign. This choice limits growth
in the remaining matrix and works even when every diagonal element is zero.
An all-zero column gives a zero pivot and needs no elimination.

In the trust-region method of Moré and Sorensen (1983), the shift λ changes the step p
through ``(B + λI) p = -g``, with Hessian B and gradient g. When the shifted matrix is
positive definite, its Cholesky factor L gives ``B + λI = L @ L.T``. The secular equation
``1 / norm(p) - 1 / radius = 0`` places the step on the sphere. Differentiating the linear
system gives ``dp/dλ = -(B + λI)⁻¹ p``. A triangular solve then gives the derivative of
the secular equation for a Newton step. The singular endpoint requires separate treatment.

Examples
--------
>>> factors = bunch_kaufman([[0, 2], [2, 0]])
>>> factors.inertia
(1, 1, 0)
>>> factors.solve([4, 6]).tolist()
[3.0, 2.0]
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import sqrt

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_triangular

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_float_array
from designoptpy.point.problem import _as_real_scalar


@dataclass(frozen=True, slots=True, eq=False)
class BunchKaufmanFactorization(ImmutableArrayRecord):
    """Permuted factors of a real symmetric matrix A.

    With permutation p, ``A[np.ix_(p, p)] = lower @ block_diagonal @ lower.T``.
    Near singularity, rounding can change the signs of the computed pivots.

    Attributes
    ----------
    permutation : IntArray, shape (n,)
        Original indices in elimination order.
    lower : FloatArray, shape (n, n)
        Unit lower triangular factor.
    block_diagonal : FloatArray, shape (n, n)
        Symmetric factor D with scalar and two-by-two pivots. A nonzero entry below
        the diagonal joins two adjacent indices into one pivot.
    inertia : tuple[int, int, int]
        Positive, negative and zero eigenvalue counts of the computed D, in that order.
        Only an exactly zero pivot counts as zero. This is not a numerical rank estimate.
    """

    permutation: IntArray
    lower: FloatArray
    block_diagonal: FloatArray
    inertia: tuple[int, int, int]

    def solve(self, rhs: ArrayLike) -> FloatArray:
        """Solve ``A @ x = rhs`` using the stored factors.

        Parameters
        ----------
        rhs : ArrayLike, shape (n,) or (n, m)
            Finite right-hand side or a matrix with one right-hand side per column.

        Returns
        -------
        FloatArray
            Solution in the original order, with the shape of ``rhs``.

        Raises
        ------
        ValueError
            Invalid shape or a nonfinite or complex input.
        numpy.linalg.LinAlgError
            A computed pivot is singular.
        FloatingPointError
            A solve leaves the float64 range.
        """
        values = as_float_array(rhs, name="rhs")
        n = self.permutation.size
        if values.ndim not in (1, 2) or values.shape[0] != n or not np.isfinite(values).all():
            raise ValueError(f"rhs must be finite with shape ({n},) or ({n}, m).")
        if self.inertia[2]:
            raise np.linalg.LinAlgError("Cannot solve with a zero pivot.")
        work: FloatArray = solve_triangular(
            self.lower, values[self.permutation], lower=True, unit_diagonal=True
        )
        if not np.isfinite(work).all():
            raise FloatingPointError("The forward solve exceeds the float64 range.")
        diagonal = self.block_diagonal
        k = 0
        with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
            while k < n:
                if k + 1 < n and diagonal[k + 1, k] != 0:
                    pair = slice(k, k + 2)
                    work[pair] = _solve_pair(diagonal[pair, pair], work[pair])
                    k += 2
                else:
                    work[k : k + 1] = _solve_scalar(diagonal[k, k], work[k : k + 1])
                    k += 1
            solution = np.empty_like(work)
            solution[self.permutation] = solve_triangular(
                self.lower, work, lower=True, trans="T", unit_diagonal=True, check_finite=False
            )
        if not np.isfinite(solution).all():
            raise FloatingPointError("The solution exceeds the float64 range.")
        return solution


def _solve_scalar(pivot: float, rhs: FloatArray) -> FloatArray:
    """Keep subnormal quotients but reject a lost nonzero component."""
    with np.errstate(under="ignore"):
        result = rhs / pivot
    if np.any((result == 0) & (rhs != 0)):
        raise FloatingPointError("A pivot quotient is below the float64 range.")
    return result


def _solve_pair(block: FloatArray, rhs: FloatArray) -> FloatArray:
    """Solve a two-by-two pivot after scaling its off-diagonal entries to one."""
    # The pivot tests guarantee |a * c| < alpha**2 after scaling. This keeps
    # the denominator away from zero without squaring a large or tiny pivot.
    try:
        scale = block[1, 0]
        a = block[0, 0] / scale
        c = block[1, 1] / scale
        first, second = rhs / scale
        solution: FloatArray = np.array([second - c * first, first - a * second])
        with np.errstate(under="ignore"):
            # A product too small to represent cannot affect subtraction from one.
            denominator = 1 - a * c
        solution /= denominator
        return solution
    except FloatingPointError:
        # A single scale can erase the smaller component. Only when an intermediate
        # leaves the float64 range, evaluate the fractions exactly and round once.
        return _solve_pair_exact(block, rhs)


def _solve_pair_exact(block: FloatArray, rhs: FloatArray) -> FloatArray:
    """Solve an extreme two-by-two pivot with unbounded intermediate exponents."""
    a, b, c = (Fraction(float(x)) for x in (block[0, 0], block[1, 0], block[1, 1]))
    denominator = b * b - a * c
    result = np.empty_like(rhs)
    for column, output in zip(rhs.reshape(2, -1).T, result.reshape(2, -1).T, strict=True):
        first, second = (Fraction(float(x)) for x in column)
        for i, numerator in enumerate((b * second - c * first, b * first - a * second)):
            try:
                output[i] = float(numerator / denominator)
            except OverflowError as error:
                raise FloatingPointError("A pivot solution exceeds the float64 range.") from error
            if output[i] == 0 and numerator:
                raise FloatingPointError("A pivot solution is below the float64 range.")
    return result


def _pivot(trailing: FloatArray) -> tuple[int, int]:
    """Choose the pivot size and the index to move to its last position."""
    if len(trailing) == 1:
        return 1, 0
    alpha = (1 + sqrt(17)) / 8
    row = 1 + int(np.argmax(np.abs(trailing[1:, 0])))
    column_max = abs(trailing[row, 0])
    diagonal = abs(trailing[0, 0])
    if diagonal >= column_max or diagonal / column_max >= alpha:
        return 1, 0

    # Only the lower triangle holds the current Schur complement. Ratios keep
    # the second test in range even when the square of column_max would overflow.
    row_max = max(
        np.max(np.abs(trailing[row, :row])),
        np.max(np.abs(trailing[row + 1 :, row]), initial=0.0),
    )
    if diagonal > 0 and diagonal / column_max >= alpha * (column_max / row_max):
        return 1, 0
    other = abs(trailing[row, row])
    if other >= row_max or other / row_max >= alpha:
        return 1, row
    return 2, row


def bunch_kaufman(matrix: ArrayLike) -> BunchKaufmanFactorization:
    """Factor a dense real symmetric matrix and determine its inertia.

    Parameters
    ----------
    matrix : ArrayLike, shape (n, n)
        Finite matrix with identical upper and lower triangles under transposition.
        The order n must be positive. Singular matrices are allowed.

    Returns
    -------
    BunchKaufmanFactorization
        Factors for repeated solves, including the permutation and inertia.

    Raises
    ------
    ValueError
        The input is empty, complex, nonfinite, nonsquare or asymmetric.
    FloatingPointError
        Elimination leaves the float64 range.
    """
    a = as_float_array(matrix, name="matrix", ndim=2)
    if not a.size or not np.isfinite(a).all() or not np.array_equal(a, a.T):
        raise ValueError("matrix must be nonempty, finite, square and symmetric.")
    n = len(a)
    work = a.copy()
    lower = np.eye(n)
    diagonal = np.zeros_like(work)
    permutation = np.arange(n, dtype=np.int64)
    positive = negative = 0
    k = 0
    while k < n:
        size, pivot = _pivot(work[k:, k:])
        source = k + pivot
        target = k + size - 1
        if source != target:
            # Mirror the two affected rows before exchanging their rows and columns.
            for i in (target, source):
                work[k:i, i] = work[i, k:i]
                work[i, i + 1 :] = work[i + 1 :, i]
            indices = [target, source]
            work[indices, k:] = work[indices[::-1], k:]
            work[k:, indices] = work[k:, indices[::-1]]
            lower[indices, :k] = lower[indices[::-1], :k]
            permutation[indices] = permutation[indices[::-1]]

        end = k + size
        block = slice(k, end)
        columns = work[end:, block]
        with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
            if size == 1:
                value = work[k, k]
                diagonal[k, k] = value
                if value == 0:
                    k += 1
                    continue
                positive += int(value > 0)
                negative += int(value < 0)
                lower[end:, block] = _solve_scalar(value, columns)
            else:
                work[k, k + 1] = work[k + 1, k]
                diagonal[block, block] = work[block, block]
                positive += 1
                negative += 1
                lower[end:, block] = _solve_pair(diagonal[block, block], columns.T).T

            # Eliminate the pivot. The remaining matrix is the Schur complement.
            multipliers = lower[end:, block]
            try:
                update = multipliers @ columns.T
            except FloatingPointError:
                # A rounded subnormal update can still carry the sign of a pivot.
                # Reject a zero where nonzero terms might have vanished.
                with np.errstate(under="ignore"):
                    update = multipliers @ columns.T
                if np.any((update == 0) & ((multipliers != 0) @ (columns.T != 0))):
                    raise
            work[end:, end:] -= update
        if not np.isfinite(work[end:, end:]).all():
            raise FloatingPointError("Elimination exceeds the float64 range.")
        k = end

    return BunchKaufmanFactorization(
        permutation=permutation,
        lower=lower,
        block_diagonal=diagonal,
        inertia=(positive, negative, n - positive - negative),
    )


def trust_region_secular_equation(
    step: ArrayLike, lower_cholesky: ArrayLike, radius: float
) -> tuple[float, float]:
    """Evaluate the trust-region secular equation and its derivative with respect to the shift.

    Parameters
    ----------
    step : ArrayLike, shape (n,)
        Finite nonzero solution p of the shifted system.
    lower_cholesky : ArrayLike, shape (n, n)
        Finite lower triangular Cholesky factor L of that system, with positive diagonal.
    radius : float
        Positive finite trust radius.

    Returns
    -------
    tuple[float, float]
        Residual ``1 / norm(p) - 1 / radius`` and derivative ``norm(L⁻¹ p)² / norm(p)³``.

    Raises
    ------
    ValueError
        Invalid step, factor or radius.
    FloatingPointError
        The norm, residual or positive derivative cannot be represented in float64.
    """
    p = as_float_array(step, name="step", ndim=1)
    factor = as_float_array(lower_cholesky, name="lower_cholesky", ndim=2)
    radius = _as_real_scalar(radius, name="radius")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite.")
    if not np.isfinite(p).all() or not np.any(p):
        raise ValueError("step must be finite and nonzero.")
    if (
        factor.shape != (p.size, p.size)
        or not np.isfinite(factor).all()
        or np.any(np.triu(factor, 1))
        or np.any(factor.diagonal() <= 0)
    ):
        raise ValueError(
            "lower_cholesky must match step and have a positive diagonal and zeros above it."
        )
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        length = np.hypot.reduce(p)
        # Subtract before dividing to resolve small differences near the boundary.
        residual = ((radius - length) / max(length, radius)) / min(length, radius)
        if residual == 0 and length != radius:
            raise FloatingPointError("The secular residual is below the float64 range.")
        scaled = solve_triangular(factor, p / length, lower=True)
        norm = np.hypot.reduce(scaled)
        # Divide by the square root before squaring to avoid an unbounded reciprocal.
        ratio = norm / sqrt(length)
        derivative = ratio * ratio
    if not np.isfinite(derivative) or derivative <= 0:
        raise FloatingPointError("The secular derivative is outside the float64 range.")
    return float(residual), float(derivative)
