# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Nesterov-Todd scaling for the homogeneous conic solver.

Each scaling W maps the dual multiplier z and primal slack s to the same point
lambda = W z = W^(-T) s. The maps preserve cone membership. The scaled
slack and multiplier steps are p and q. Linearizing the Jordan product at
lambda gives lambda ◦ (p + q). The Jordan product extends multiplication
to a symmetric cone. It is componentwise on nonnegative entries,
(a u + b.v, a v + u b) on pairs (a,b), (u,v) in a second-order cone,
and the symmetric part of the matrix product on symmetric matrices.

The affine predictor uses p + q = -lambda. The corrector adds the solution
of lambda ◦ v = target * e - p_aff ◦ q_aff, where e is the cone identity.
In a matrix block the scaling puts lambda on the diagonal. Each entry of v
then needs only a scalar division. The second-order block uses the scalar
equation to eliminate the first component.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.point.program_models import (
    NonnegativeCone,
    PositiveSemidefiniteCone,
    SecondOrderCone,
    _Cone,
    _symmetric_part,
)


def _blocks(cones: tuple[_Cone, ...]) -> Iterator[tuple[_Cone, slice]]:
    """Pair each cone with its slice in the stacked slack or multiplier."""
    start = 0
    for cone in cones:
        end = start + cone.dimension
        yield cone, slice(start, end)
        start = end


def _identity(cones: tuple[_Cone, ...]) -> FloatArray:
    """Return the product identity e. Its squared norm counts central products."""
    identity = np.ones(sum(cone.dimension for cone in cones))
    for cone, block in _blocks(cones):
        if isinstance(cone, SecondOrderCone):
            identity[block][1:] = 0.0
        elif isinstance(cone, PositiveSemidefiniteCone):
            identity[block] = cone.pack(np.eye(cone.order))
    return identity


def _margin(cone: _Cone, value: FloatArray) -> float:
    """Return the largest t for which value minus t times the identity lies in the cone."""
    if isinstance(cone, NonnegativeCone):
        return float(np.min(value))
    if isinstance(cone, SecondOrderCone):
        return float(value[0] - np.hypot.reduce(value[1:]))
    return float(np.linalg.eigvalsh(cone.unpack(value))[0])


def _lorentz_norm(value: FloatArray) -> float:
    """Return the square root of the Lorentz determinant inside the cone."""
    radius = np.hypot.reduce(value[1:])
    if value[0] <= radius:
        raise FloatingPointError("A second-order cone lost strict interiority.")
    return float(np.sqrt(value[0] - radius) * np.sqrt(value[0] + radius))


def _boost(unit: FloatArray) -> FloatArray:
    """Map the cone identity to a point of unit Lorentz determinant."""
    matrix = np.eye(unit.size)
    matrix[0, :] = matrix[:, 0] = unit
    matrix[1:, 1:] += np.outer(unit[1:], unit[1:]) / (1.0 + unit[0])
    return matrix


def _congruence(cone: PositiveSemidefiniteCone, factor: FloatArray) -> FloatArray:
    """Form the matrix of X -> factor @ X @ factor.T in packed coordinates."""
    basis = np.eye(cone.dimension)
    for index, vector in enumerate(basis):
        product = factor @ cone.unpack(vector) @ factor.T
        basis[index] = cone.pack(_symmetric_part(product))
    return basis.T


@dataclass(frozen=True, slots=True)
class _Scaling:
    """Maps from scaled slack and multiplier steps to unscaled steps, and their common center."""

    slack: FloatArray
    dual: FloatArray
    center: FloatArray


def _scaling(cones: tuple[_Cone, ...], slack: FloatArray, dual: FloatArray) -> _Scaling:
    """Build W.T and inverse(W) for the current interior pair."""
    primal_map = np.zeros((slack.size, slack.size))
    dual_map = np.zeros_like(primal_map)
    center = np.empty_like(slack)
    for cone, block in _blocks(cones):
        s, z = slack[block], dual[block]
        if isinstance(cone, NonnegativeCone):
            ratio = np.sqrt(s) / np.sqrt(z)
            primal_map[block, block] = np.diag(ratio)
            dual_map[block, block] = np.diag(1.0 / ratio)
            center[block] = np.sqrt(s) * np.sqrt(z)
        elif isinstance(cone, SecondOrderCone):
            # The normalized sum of s and reflected z gives the Lorentz boost.
            a, b = _lorentz_norm(s), _lorentz_norm(z)
            reflection = np.r_[1.0, -np.ones(s.size - 1)]
            midpoint = s / a + reflection * (z / b)
            unit = midpoint / _lorentz_norm(midpoint)
            scale = np.sqrt(a / b)
            primal_map[block, block] = scale * _boost(unit)
            dual_map[block, block] = _boost(reflection * unit) / scale
            center[block] = primal_map[block, block] @ z
        else:
            # L L.T = S, R R.T = Z. The singular values of L.T R form lambda.
            left = np.linalg.cholesky(cone.unpack(s))
            right = np.linalg.cholesky(cone.unpack(z))
            u, values, vt = np.linalg.svd(left.T @ right)
            primal_map[block, block] = _congruence(cone, (left @ u) / np.sqrt(values))
            dual_map[block, block] = _congruence(cone, (right @ vt.T) / np.sqrt(values))
            center[block] = cone.pack(np.diag(values))
    return _Scaling(primal_map, dual_map, center)


def _corrected_sum(
    cones: tuple[_Cone, ...],
    center: FloatArray,
    target: float,
    affine_slack: FloatArray,
    affine_dual: FloatArray,
) -> FloatArray:
    """Solve the corrected Jordan equation for the sum of the scaled directions."""
    change = -center
    for cone, block in _blocks(cones):
        w, p, q = center[block], affine_slack[block], affine_dual[block]
        if isinstance(cone, NonnegativeCone):
            change[block] += (target - p * q) / w
        elif isinstance(cone, SecondOrderCone):
            scalar = target - p @ q
            vector = -(p[0] * q[1:] + q[0] * p[1:])
            first = (w[0] * scalar - w[1:] @ vector) / _lorentz_norm(w) ** 2
            change[block] += np.r_[first, (vector - first * w[1:]) / w[0]]
        else:
            diagonal = np.diag(cone.unpack(w))
            product = _symmetric_part(cone.unpack(p) @ cone.unpack(q))
            rhs = target * np.eye(cone.order) - product
            change[block] += cone.pack(2.0 * rhs / np.add.outer(diagonal, diagonal))
    return change


def _limiting_slope(cones: tuple[_Cone, ...], center: FloatArray, step: FloatArray) -> float:
    """Map the center to the identity. Its most negative slope sets the step limit."""
    minimum = 0.0
    for cone, block in _blocks(cones):
        w, delta = center[block], step[block]
        if isinstance(cone, NonnegativeCone):
            slope = float(np.min(delta / w))
        elif isinstance(cone, SecondOrderCone):
            norm = _lorentz_norm(w)
            inverse = _boost(np.r_[w[0], -w[1:]] / norm)
            slope = _margin(cone, (inverse @ delta) / norm)
        else:
            root = np.sqrt(np.diag(cone.unpack(w)))
            slope = np.linalg.eigvalsh(cone.unpack(delta) / np.outer(root, root))[0]
        if not np.isfinite(slope):
            raise FloatingPointError("The step limit is not finite.")
        minimum = min(minimum, float(slope))
    return minimum
