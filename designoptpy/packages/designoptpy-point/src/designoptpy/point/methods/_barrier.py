# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared log barrier, derivative and first-order evidence for constrained solvers.

Each inequality g <= 0 becomes g + s = 0 with slack s > 0. Free variables
and slacks form the primal vector. A row of D gives the derivative of one
positive distance to a finite bound. The barrier subtracts mu times the sum
of log distances. Its first-order conditions replace each zero complementarity
product by mu. As mu decreases, stationary barrier points can approach
first-order stationary points of a smooth, regular constrained problem.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.factorization import BunchKaufmanFactorization, bunch_kaufman
from designoptpy.point.methods._gradient import GradientFunction, _gradient, _objective_hessian
from designoptpy.point.methods.constrained import JacobianFunction, _jacobians
from designoptpy.point.problem import Bounds, ConstraintValues, OptimizationProblem
from designoptpy.point.results import ConstraintLinearization

LagrangianHessian = Callable[[FloatArray, FloatArray, FloatArray], FloatArray]


@dataclass(frozen=True, slots=True, eq=False)
class BarrierKkt(ImmutableArrayRecord):
    """First-order Karush-Kuhn-Tucker (KKT) residuals of the slack formulation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The error uses the largest of the primal, scaled dual and scaled complementarity
    residuals. Following Wächter and Biegler (2006), the latter two divisors are
    at least one. They grow with the mean absolute multiplier divided by 100.
    The dual divisor uses all multipliers. Complementarity uses only bound multipliers.

    Attributes
    ----------
    primal : float
        Maximum absolute equality residual, including g + s.
    dual : float
        Maximum absolute Lagrangian gradient over free coordinates and slacks.
    complementarity : float
        Largest absolute product of a bound multiplier and its bound distance.
    scaled_error : float
        Scaled error for zero target complementarity.
    barrier_error : float
        Scaled error with the current barrier parameter as target.
    """

    primal: float
    dual: float
    complementarity: float
    scaled_error: float
    barrier_error: float


def max_abs(values: FloatArray) -> float:
    """Return the infinity norm, including zero for an empty vector."""
    return float(np.max(np.abs(values), initial=0.0))


def barrier_kkt(
    residual: FloatArray,
    dual: FloatArray,
    distances: FloatArray,
    multipliers: FloatArray,
    bound_multipliers: FloatArray,
    mu: float,
) -> BarrierKkt:
    """Measure KKT errors for equality multipliers and nonnegative bound multipliers."""
    with np.errstate(over="ignore", invalid="ignore"):
        products = distances * bound_multipliers
    if (
        not all(np.isfinite(v).all() for v in (residual, dual, products, multipliers))
        or np.any(distances < 0)
        or np.any(bound_multipliers < 0)
    ):
        raise FloatingPointError("The KKT residual is unavailable.")
    primal = max_abs(residual)
    stationarity = max_abs(dual)
    complementarity = max_abs(products)
    all_duals = np.r_[multipliers, bound_multipliers]
    scale_d = max(1.0, float(np.sum(np.abs(all_duals) / (100 * max(1, all_duals.size)))))
    scale_c = max(1.0, float(np.sum(np.abs(bound_multipliers) / (100 * max(1, products.size)))))
    error = max(primal, stationarity / scale_d)
    return BarrierKkt(
        primal,
        stationarity,
        complementarity,
        max(error, complementarity / scale_c),
        max(error, max_abs(products - mu) / scale_c),
    )


def meets_tolerances(
    kkt: BarrierKkt,
    constraints: ConstraintValues,
    tolerance: float,
    constraint_tolerance: float,
    complementarity_tolerance: float,
) -> bool:
    """Require the scaled test, unscaled limits and each original constraint tolerance."""
    return (
        kkt.scaled_error <= tolerance
        and kkt.primal <= constraint_tolerance
        and kkt.complementarity <= complementarity_tolerance
        and bool(constraints.feasible()[0])
    )


def push_inside(point: FloatArray, bounds: Bounds, bound_push: float) -> FloatArray:
    """Move free coordinates inside finite bounds without crossing a narrow interval."""
    lower, upper = bounds.lower, bounds.upper
    free = lower < upper
    with np.errstate(over="ignore"):
        margin = bound_push * (upper - lower)
        lo = lower + np.minimum(
            margin, bound_push * np.maximum(1, np.abs(np.where(np.isfinite(lower), lower, 0)))
        )
        hi = upper - np.minimum(
            margin, bound_push * np.maximum(1, np.abs(np.where(np.isfinite(upper), upper, 0)))
        )
    lo = np.where(np.isfinite(lower), np.maximum(lo, np.nextafter(lower, upper)), lower)
    hi = np.where(np.isfinite(upper), np.minimum(hi, np.nextafter(upper, lower)), upper)
    interior = np.where(free, np.clip(point, lo, hi), point)
    if np.any(lo > hi) or not np.isfinite(interior).all():
        raise FloatingPointError("A free coordinate has no representable interior start.")
    return interior


def bound_rows(lower: FloatArray, upper: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return D and b for positive distances D @ primal - b in lower then upper order."""
    eye = np.eye(lower.size)
    lo, hi = np.isfinite(lower), np.isfinite(upper)
    return np.vstack((eye[lo], -eye[hi])), np.r_[lower[lo], -upper[hi]]


def barrier_fraction(mu: float) -> float:
    """Keep primal distances and dual multipliers positive even when 1 - mu rounds to one."""
    return min(max(0.99, 1 - mu), float(np.nextafter(1.0, 0.0)))


def fraction_to_boundary(values: FloatArray, change: FloatArray, tau: float) -> float:
    """Limit a unit step to consume at most fraction tau of each positive value."""
    if not np.isfinite(change).all():
        raise FloatingPointError("The fraction-to-boundary direction is not finite.")
    falling = change < 0
    with np.errstate(over="ignore"):
        step = float(np.min(-tau * values[falling] / change[falling], initial=1.0))
    # A rounded product can still consume the last positive distance.
    # Only the affine predictor (tau = 1) may reach the boundary.
    if tau < 1 and np.any(values + step * change <= 0):
        step = float(np.nextafter(step, 0.0))
        if np.any(values + step * change <= 0):
            step *= 0.5
    return step


def factor_kkt(
    curvature: FloatArray, jacobian: FloatArray, mu: float
) -> tuple[BunchKaufmanFactorization, list[tuple[float, float]]]:
    """Recover the inertia of a positive reduced Hessian and independent constraints."""
    m, n = jacobian.shape
    # Inertia alone only detects exactly zero pivots in the computed factors.
    deficient = m > 0 and np.linalg.matrix_rank(jacobian) < m
    delta_c = 1e-8 * max(mu, 1e-8) ** 0.25 if deficient else 0.0
    delta_w = 0.0
    corrections: list[tuple[float, float]] = []
    for _ in range(32):
        matrix = np.block(
            [
                [curvature + delta_w * np.eye(n), jacobian.T],
                [jacobian, -delta_c * np.eye(m)],
            ]
        )
        if not np.isfinite(matrix).all():
            raise FloatingPointError("The Newton matrix is not finite.")
        if delta_w or delta_c:
            corrections.append((delta_w, delta_c))
        factors = bunch_kaufman(matrix)
        if factors.inertia == (n, m, 0):
            return factors, corrections
        if not delta_c and m and factors.inertia[2]:
            delta_c = 1e-8 * max(mu, 1e-8) ** 0.25
        delta_w = 10 * delta_w if delta_w else 1e-4
    raise FloatingPointError("Could not obtain the required Newton matrix inertia.")


def reduce_mu(mu: float, floor: float, probe: float | None = None) -> float:
    """Use a monotone Fiacco-McCormick reduction or a safeguarded probing target."""
    # Avoid forming mu**1.5 when even the linear decrease gives a smaller target.
    target = (0.2 * mu if mu >= 0.04 else mu**1.5) if probe is None else min(0.8 * mu, probe)
    return min(mu, max(floor, target))


def mehrotra_probe(
    distances: FloatArray, z: FloatArray, distance_step: FloatArray, z_step: FloatArray
) -> float:
    """Estimate a centering target from an affine step to the boundary."""
    alpha = fraction_to_boundary(distances, distance_step, 1)
    beta = fraction_to_boundary(z, z_step, 1)
    gap = float(distances @ z) / z.size
    affine_gap = float((distances + alpha * distance_step) @ (z + beta * z_step)) / z.size
    if not np.isfinite([gap, affine_gap]).all():
        raise FloatingPointError("The affine complementarity estimate is unavailable.")
    ratio = min(1.0, max(0.0, affine_gap / gap)) if gap > 0 else 0.0
    return ratio**3 * gap


def linearize(
    problem: OptimizationProblem,
    evaluator: ObjectiveEvaluator,
    point: FloatArray,
    value: float,
    constraints: ConstraintValues,
    policy: DerivativePolicy,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> ConstraintLinearization:
    """Differentiate the scalar objective and constraint rows in original coordinates."""
    gradient, _ = _gradient(
        evaluator.scalar,
        point,
        policy.gradient_step,
        gradient_function,
        problem.bounds,
        value_at_point=value,
        typical_x=policy.typical_x,
        objective_rows=evaluator.values,
        stencil=policy.first_derivative_stencil,
        relative_points=policy.gradient_relative_points,
        use_relative_step_size=policy.use_relative_step_size,
        evaluation_batch_size=policy.evaluation_batch_size,
        retain_record=False,
    )
    evaluator.gradient_evaluations += 1
    inequality = equality = np.empty((0, point.size))
    if problem.has_constraints:
        inequality, equality, _ = _jacobians(
            problem,
            point,
            constraints,
            jacobian_function,
            policy,
            policy.first_derivative_stencil,
            relative_points=policy.jacobian_relative_points,
        )
    return ConstraintLinearization(
        point=point,
        objective_gradient=gradient,
        inequality_jacobian=inequality,
        equality_jacobian=equality,
    )


def lagrangian_hessian(
    problem: OptimizationProblem,
    evaluator: ObjectiveEvaluator,
    point: FloatArray,
    value: float,
    constraints: ConstraintValues,
    multipliers: FloatArray,
    policy: DerivativePolicy,
    hessian_function: LagrangianHessian | None,
    *,
    include_objective: bool = True,
) -> FloatArray:
    """Differentiate the Lagrangian with inequality multipliers before equality multipliers."""
    count = constraints.inequality.shape[1]
    inequality, equality = multipliers[:count], multipliers[count:]
    if hessian_function is not None:
        matrix = as_float_array(
            hessian_function(point.copy(), inequality.copy(), equality.copy()),
            name="hessian_function",
        ).copy()
        if not include_objective:
            objective = as_float_array(
                hessian_function(point.copy(), np.zeros_like(inequality), np.zeros_like(equality)),
                name="hessian_function",
            )
            if objective.shape != matrix.shape:
                raise ValueError("hessian_function returned inconsistent shapes.")
            evaluator.hessian_evaluations += 1
            matrix = matrix - objective
        if matrix.shape != (point.size, point.size) or not np.isfinite(matrix).all():
            raise ValueError("hessian_function must return a finite square matrix in design space.")
        if max_abs(matrix - matrix.T) > 1e-8 * max_abs(matrix):
            raise ValueError("hessian_function must return a symmetric matrix.")
        matrix = 0.5 * matrix + 0.5 * matrix.T
    else:

        def differences(rows: FloatArray) -> FloatArray:
            # Subtract at the source before applying potentially large multipliers.
            values = evaluator.values(rows) - value if include_objective else np.zeros(len(rows))
            if np.any(multipliers):
                samples = problem.evaluate_constraints(rows)
                values += (samples.inequality - constraints.inequality) @ inequality
                values += (samples.equality - constraints.equality) @ equality
            return values

        _, matrix, _ = _objective_hessian(
            lambda x: float(differences(x[None, :])[0]),
            differences,
            point,
            policy.hessian_step,
            problem.bounds,
            value_at_point=0.0,
            typical_x=policy.typical_x,
            relative_points=policy.hessian_relative_points,
            use_relative_step_size=policy.use_relative_step_size,
            evaluation_batch_size=policy.evaluation_batch_size,
            two_probe_mixed=policy.two_probe_mixed_derivatives,
            with_gradient=False,
            retain_record=False,
        )
    evaluator.hessian_evaluations += 1
    return matrix
