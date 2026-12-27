# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Generalized Lanczos trust-region (GLTR) steps on the free coordinates.

The Krylov subspace spans g, B g, B² g, ... for a nonzero gradient g and a
symmetric Hessian B. Lanczos builds an orthonormal basis Q of this subspace.
Symmetry makes B q orthogonal to all but the last two basis vectors when q
is the newest vector. Thus Q.T B Q is tridiagonal. The change of variables
p = Q y preserves lengths, so the reduced problem has the same radius.

Each expansion solves this smaller problem with Moré-Sorensen, even after
the first boundary hit. For the reduced shift λ, a small residual
g + B p + λ p indicates little first-order gain from expanding the subspace.
It gives no curvature information outside that subspace. If B maps the
subspace into itself, Lanczos cannot expand it. This breakdown ends the
step without a restart (Gould, Lucidi, Roma and Toint, 1999, section 5).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.point.methods._more_sorensen import _more_sorensen_step


@dataclass(frozen=True, slots=True, eq=False)
class _LanczosSolution:
    """Keep both candidate steps and their products for the box comparison."""

    step: FloatArray
    product: FloatArray
    cauchy_direction: FloatArray
    first_product: FloatArray
    cauchy_length: float
    iterations: int
    stop_reason: str
    subspace_converged: bool


def _normalize(vector: FloatArray) -> tuple[FloatArray, float]:
    """Return a unit vector and its length, keeping zero at breakdown."""
    scale = np.max(np.abs(vector))
    if scale == 0:
        return vector, 0.0
    # A subnormal length can lose most of its digits. Dividing by that
    # rounded length could give a basis vector longer than one.
    scaled = vector / scale
    length = float(np.linalg.norm(scaled))
    return scaled / length, float(scale * length)


def _gltr_step(
    gradient: FloatArray,
    free: BoolArray,
    product: Callable[[FloatArray], FloatArray],
    radius: float,
    tolerance: float,
) -> _LanczosSolution:
    """Expand from the projected gradient until convergence, breakdown or full dimension."""
    dimension = int(np.count_nonzero(free))
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        direction, norm = _normalize(-gradient)

    basis: list[FloatArray] = []
    products: list[FloatArray] = []
    diagonal: list[float] = []
    off_diagonal: list[float] = []
    while True:
        image = product(direction)
        image[~free] = 0.0
        basis.append(direction)
        products.append(image)
        size = len(basis)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            alpha = float(direction @ image)
            diagonal.append(alpha)
            remainder = image - alpha * direction
            if size > 1:
                remainder -= off_diagonal[-1] * basis[-2]
            # Remove components that reappear through rounding before normalization.
            for vector in basis:
                remainder -= (vector @ remainder) * vector
            direction, beta = _normalize(remainder)

            model = np.diag(diagonal) + np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
            reduced_gradient = np.zeros(size)
            reduced_gradient[0] = -norm
            reduced = _more_sorensen_step(model, reduced_gradient, radius)

            # Use the stored products to check the residual. With differenced
            # gradients the three-term recurrence alone can underestimate it.
            step = np.zeros_like(gradient)
            step_product = np.zeros_like(gradient)
            for weight, vector, applied in zip(reduced.step, basis, products, strict=True):
                step += weight * vector
                step_product += weight * applied
            residual = gradient + step_product + reduced.lambda_ * step
            converged = bool(np.hypot.reduce(residual) <= tolerance * norm)
            if size == dimension:
                reason = "dimension_limit"
            elif beta <= 8 * np.finfo(float).eps * np.hypot.reduce(image):
                reason = "breakdown"
            elif converged:
                reason = "residual_tolerance"
            else:
                off_diagonal.append(beta)
                continue

            if np.linalg.norm(step / radius) > 1 + 128 * size * np.finfo(float).eps:
                raise FloatingPointError("The reconstructed Lanczos step exceeds the trust radius.")
            curvature = diagonal[0]
            length = min(radius, norm / curvature) if curvature > 0 else radius
            return _LanczosSolution(
                step, step_product, basis[0], products[0], length, size, reason, converged
            )
