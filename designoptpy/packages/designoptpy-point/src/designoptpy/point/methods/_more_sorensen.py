# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Moré-Sorensen steps for dense and projected trust-region models.

The multiplier λ shifts the Hessian B so that the shifted model is convex.
A solution of ``(B + λI) p = -g`` minimizes this model. If λ is nonnegative
and vanishes or places p on the sphere, p also minimizes the original
model over the ball. Any other feasible step can lose at most the same
quadratic penalty when the shift is removed.

After the unshifted Newton test, an orthogonal change to eigenvector
coordinates preserves step lengths and makes each Cholesky factor diagonal.
This costs a dense eigendecomposition but identifies the singular endpoint
and its entire null space. Above the endpoint the step length decreases
with λ. Safeguarded Newton iterations find the boundary using the secular
equation in :mod:`designoptpy.point.factorization`.

In the hard case the gradient is orthogonal to the eigenspace of the smallest
eigenvalue. Even at the singular endpoint the shortest solution is too short.
A vector in the null space completes the step without changing the shifted
model (Moré and Sorensen, *Computing a Trust Region Step*, 1983, section 2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve

from designoptpy.core.arrays import FloatArray
from designoptpy.point.factorization import trust_region_secular_equation


@dataclass(frozen=True, slots=True, eq=False)
class _BallSolution:
    """Checked minimizer of a quadratic model on a Euclidean ball."""

    step: FloatArray
    lambda_: float
    hard_case: bool
    secular_iterations: int

    def certifies(
        self, step: FloatArray, hessian: FloatArray, gradient: FloatArray, radius: float
    ) -> bool:
        """Check stationarity, feasibility and complementarity after rounding the step."""
        # The factorization or eigenvalues already verified the shifted curvature.
        with np.errstate(over="ignore", invalid="ignore"):
            length = np.hypot.reduce(step)
            residual = hessian @ step + self.lambda_ * step + gradient
            scale = max(
                np.max(np.abs(gradient)),
                np.linalg.norm(hessian, ord=np.inf) * length,
                self.lambda_ * length,
            )
        tolerance = 128 * step.size * np.finfo(float).eps
        return bool(
            np.isfinite(length)
            and np.isfinite(scale)
            and np.max(np.abs(residual)) <= tolerance * scale
            and length - radius <= tolerance * radius
            and (self.lambda_ == 0 or radius - length <= tolerance * radius)
        )


def _more_sorensen_step(hessian: FloatArray, gradient: FloatArray, radius: float) -> _BallSolution:
    """Solve a symmetric ball model or raise FloatingPointError if a check fails."""
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            solution = _solve_ball(hessian, gradient, radius)
    except np.linalg.LinAlgError as error:
        raise FloatingPointError("The trust-region eigendecomposition failed.") from error
    if not solution.certifies(solution.step, hessian, gradient, radius):
        raise FloatingPointError("The step failed the ball optimality check.")
    return solution


def _solve_ball(hessian: FloatArray, gradient: FloatArray, radius: float) -> _BallSolution:
    """Check the Newton point, the singular endpoint and then the open shift interval."""
    try:
        factor = np.linalg.cholesky(hessian)
    except np.linalg.LinAlgError:
        pass
    else:
        newton: FloatArray = cho_solve((factor, True), -gradient)
        if np.hypot.reduce(newton) <= radius:
            return _BallSolution(newton, 0.0, False, 0)

    values, basis = np.linalg.eigh(hessian)
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(basis)):
        raise FloatingPointError("The trust-region eigendecomposition is nonfinite.")
    # Keep the distance above the endpoint separate. Adding it to a large shift
    # first could erase a small but essential eigenvalue in a nearly hard case.
    endpoint = max(0.0, -float(values[0]))
    diagonal = values + endpoint
    rhs = -(basis.T @ gradient)
    gradient_norm = np.hypot.reduce(gradient)
    roundoff = 8 * gradient.size * np.finfo(float).eps
    null = diagonal <= roundoff * np.max(np.abs(values))
    # A small positive gap can still determine a component of the step.
    # Keep it when the gradient distinguishes the clustered eigenvalues.
    if np.hypot.reduce(rhs[null]) > roundoff * gradient_norm:
        null = diagonal == 0
    if diagonal[0] == 0 and np.hypot.reduce(rhs[null]) <= roundoff * gradient_norm:
        # The minimum-norm solution has no component in the null space.
        rhs[null] = 0.0
        coordinates = np.zeros_like(gradient)
        # An overflowing component rules out this endpoint, not a larger shift.
        with np.errstate(over="ignore"):
            coordinates[~null] = rhs[~null] / diagonal[~null]
            length = np.hypot.reduce(coordinates)
        if length <= radius:
            hard_case = endpoint > 0 and length < radius
            if hard_case:
                coordinates[0] = radius * np.sqrt(
                    (radius - length) / radius * (1 + length / radius)
                )
            return _BallSolution(basis @ coordinates, endpoint, bool(hard_case), 0)

    # At the upper bound every denominator is at least ||g|| / radius.
    # Each component must fit the radius, which gives the lower bound.
    upper = float(gradient_norm / radius)
    lower = max(0.0, float(np.max(np.abs(rhs) / radius - diagonal)))
    distance = lower if diagonal[0] + lower > 0 else upper
    for iteration in range(1, 101):
        # In this basis B + λI = L L.T with L diagonal and positive.
        cholesky = np.sqrt(diagonal + distance)
        coordinates = (rhs / cholesky) / cholesky
        length = np.hypot.reduce(coordinates)
        # Near singularity the original Cholesky test and the eigenvalue
        # decomposition can disagree about a tiny positive eigenvalue.
        if distance == 0 and endpoint == 0 and length <= radius:
            return _BallSolution(basis @ coordinates, 0.0, False, iteration)
        if abs(length - radius) <= roundoff * radius:
            shift = endpoint + distance
            if not np.isfinite(shift) or shift < 0 or values[0] + shift < 0:
                raise FloatingPointError("The trust-region shift failed the curvature check.")
            return _BallSolution(basis @ coordinates, shift, False, iteration)
        if length > radius:
            lower = distance
        else:
            upper = distance
        residual, derivative = trust_region_secular_equation(coordinates, np.diag(cholesky), radius)
        distance -= residual / derivative
        if not lower < distance < upper:
            distance = lower + (upper - lower) / 2
    raise FloatingPointError("The trust-region secular equation did not converge.")
