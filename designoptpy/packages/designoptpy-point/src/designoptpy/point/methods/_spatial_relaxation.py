# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Build alphaBB relaxations and enclose their tangent planes.

The continuous solver works in floating point. Its returned design selects the
tangent point. The proof starts again from the original function values and
first derivatives. It applies the alphaBB correction in exact arithmetic.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.intervals import (
    Interval,
    estimate_hessian_bounds,
    hessian_eigenvalue_bounds,
)
from designoptpy.point.methods._gradient import GradientFunction
from designoptpy.point.methods._nonlinear_relaxation import linear_jacobians, tangent_bound
from designoptpy.point.methods.constrained import JacobianFunction
from designoptpy.point.methods.interior_point import InteriorPointOptions
from designoptpy.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    _initial_multipliers,
)
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import ConstraintLinearization

type _IntervalHessians = Callable[[tuple[Interval, ...]], Sequence[Sequence[Sequence[Interval]]]]


def _signed_options(
    options: SqpOptions | InteriorPointOptions | None,
    rows: ConstraintValues,
    linear_equalities: int,
) -> SqpOptions | InteriorPointOptions | None:
    """Split only the nonlinear equality seeds between the two signs of each row."""
    if (
        not isinstance(options, SqpOptions)
        or rows.equality.size == linear_equalities
        or (
            options.initial_inequality_multipliers is None
            and options.initial_equality_multipliers is None
        )
    ):
        return options
    inequality = _initial_multipliers(
        options.initial_inequality_multipliers,
        rows.inequality.size,
        "initial_inequality_multipliers",
    )
    equality = _initial_multipliers(
        options.initial_equality_multipliers, rows.equality.size, "initial_equality_multipliers"
    )
    # A signed multiplier m weights h as max(m, 0) h + max(-m, 0) (-h).
    m = equality[linear_equalities:]
    return replace(
        options,
        initial_inequality_multipliers=np.concatenate(
            (inequality, np.maximum(m, 0), np.maximum(-m, 0))
        ),
        initial_equality_multipliers=equality[:linear_equalities] if linear_equalities else None,
    )


def _alpha(lower: float) -> float:
    """Round half the negative curvature up, even for an odd subnormal."""
    if lower >= 0 or not math.isfinite(lower):
        return 0.0
    shift = -lower / 2
    return math.nextafter(shift, math.inf) if 2 * shift < -lower else shift


def _shifts(
    problem: OptimizationProblem,
    evaluator: ObjectiveEvaluator,
    interval_hessians: _IntervalHessians | None,
    inequalities: int,
    equalities: int,
) -> tuple[FloatArray, bool]:
    """Get one shift per signed function. Unavailable curvature gives an unverified zero."""
    lo, hi = problem.bounds.lower, problem.bounds.upper
    if interval_hessians is not None:
        box = tuple(Interval(a, b) for a, b in zip(lo, hi, strict=True))
        matrices = interval_hessians(box)
        limits = tuple(hessian_eigenvalue_bounds(row, dimension=len(box)) for row in matrices)
    else:

        def values(points: FloatArray) -> FloatArray:
            objective = evaluator.values(points)
            if problem.constraints is None:
                return objective
            rows = problem.constraints.evaluate(points)
            return np.column_stack((objective, rows.inequality, rows.equality))

        limits = estimate_hessian_bounds(values, lo, hi)
    if len(limits) != 1 + inequalities + equalities:
        raise ValueError(
            "interval_hessians must return one matrix per objective and nonlinear row."
        )
    evaluator.hessian_evaluations += 1
    # The least eigenvalue of -H is the negative of the largest eigenvalue of H.
    alpha = [_alpha(row.lower) for row in limits]
    alpha.extend(_alpha(-row.upper) for row in limits[1 + inequalities :])
    shifts = np.array(alpha)
    # The largest quadratic correction occurs at the center. Each component
    # of its gradient is bounded in magnitude by alpha times the box width.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        width = hi - lo
        scale = max(float(np.sum((width / 2) ** 2)), float(np.max(width)))
        unavailable = (shifts > 0) & ~np.isfinite(shifts * scale)
    if np.any(unavailable):
        shifts[unavailable] = 0.0
        return shifts, False
    return shifts, all(row.bound_rigorous for row in limits)


@dataclass(frozen=True, slots=True, eq=False)
class _AlphaBB(ImmutableArrayRecord):
    """Keep the original callbacks and the shifts of one node together."""

    evaluator: ObjectiveEvaluator
    source: NonlinearConstraints | None
    alpha: FloatArray

    def _product(self, points: FloatArray) -> FloatArray:
        bounds = self.evaluator.problem.bounds
        return np.sum((points - bounds.lower) * (points - bounds.upper), axis=1)

    def __call__(self, points: FloatArray) -> FloatArray:
        values = self.evaluator.values(points)
        if self.alpha[0]:
            values = values + self.alpha[0] * self._product(points)
        return values

    def inequalities(self, points: FloatArray) -> FloatArray:
        """Relax both signs of each nonlinear equality independently."""
        assert self.source is not None
        rows = self.source.evaluate(points)
        values = np.column_stack((rows.inequality, rows.equality, -rows.equality))
        if values.shape[1] != len(self.alpha) - 1:
            raise ValueError("The number of nonlinear residuals changed during the search.")
        shifts = self.alpha[1:]
        active = shifts > 0
        if np.any(active):
            values[:, active] += self._product(points)[:, None] * shifts[active]
        return values


def _relax(
    problem: OptimizationProblem, evaluation: EvaluationOptions, alpha: FloatArray
) -> OptimizationProblem:
    """Scalarize the objective before applying the shift. Preserve the linear source."""
    objective = ObjectiveEvaluator(
        replace(problem, constraints=None, linear_constraints=None), evaluation
    )
    model = _AlphaBB(objective, problem.constraints, alpha)
    source = problem.constraints
    if source is not None:
        source = NonlinearConstraints(inequality=model.inequalities, tolerance=source.tolerance)
    return replace(problem, objective=model, constraints=source)


def _relaxed_derivatives(
    original: OptimizationProblem,
    relaxed: OptimizationProblem,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> tuple[GradientFunction | None, JacobianFunction | None]:
    """Apply the quadratic corrections to available analytic derivatives."""
    model = relaxed.objective
    assert isinstance(model, _AlphaBB)
    ni, ne = (len(group) for group in linear_jacobians(original, original.initial_design[0]))
    lo, hi = original.bounds.lower, original.bounds.upper

    def gradient(_scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        assert gradient_function is not None
        raw = gradient_function(model.evaluator.scalar, x)
        if not model.alpha[0]:
            return raw
        return np.asarray(raw + model.alpha[0] * ((x - lo) + (x - hi)), dtype=np.float64)

    def jacobian(_problem: OptimizationProblem, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        assert jacobian_function is not None
        g, h = jacobian_function(original, x)
        nonlinear = np.vstack((g[ni:], h[ne:], -np.asarray(h[ne:])), dtype=np.float64)
        shifts = model.alpha[1:]
        active = shifts > 0
        if np.any(active):
            nonlinear[active] += shifts[active, None] * ((x - lo) + (x - hi))
        return np.vstack((g[:ni], nonlinear)), np.asarray(h[:ne])

    return (
        gradient if gradient_function is not None else None,
        jacobian if jacobian_function is not None else None,
    )


def _support(
    bounds: Bounds, point: FloatArray, value: float, gradient: FloatArray, alpha: float
) -> tuple[float, FloatArray]:
    """Lower the tangent intercept enough to cover every slope rounding error on the box."""
    if not alpha:
        return value, gradient
    shift = Fraction(float(alpha))
    constant = Fraction(float(value))
    slopes = np.empty_like(point)
    for i, x in enumerate(point):
        left = Fraction(float(bounds.lower[i])) - Fraction(float(x))
        right = Fraction(float(bounds.upper[i])) - Fraction(float(x))
        constant += shift * left * right
        slope = Fraction(float(gradient[i])) - shift * (left + right)
        slopes[i] = float(slope)
        error = slope - Fraction(float(slopes[i]))
        constant += min(error * left, error * right)
    rounded = float(constant)
    if rounded > constant:
        rounded = math.nextafter(rounded, -math.inf)
    if not math.isfinite(rounded):
        raise OverflowError("The tangent intercept exceeds the finite range.")
    return rounded, slopes


def _checked_bound(
    problem: OptimizationProblem,
    value: float,
    constraints: ConstraintValues,
    derivatives: ConstraintLinearization,
    alpha: FloatArray,
) -> tuple[float | None, bool]:
    """Supply conservative planes for all nonlinear rows to the common bound check."""
    x = derivatives.point
    gi, he = linear_jacobians(problem, x)
    ni, ne = len(gi), len(he)
    g, h = constraints.inequality[0], constraints.equality[0]
    dg, dh = derivatives.inequality_jacobian, derivatives.equality_jacobian
    values = np.r_[g, h[ne:], -h[ne:]]
    rows = np.vstack((gi, dg[ni:], dh[ne:], -dh[ne:]))
    try:
        objective, gradient = _support(
            problem.bounds, x, value, derivatives.objective_gradient, alpha[0]
        )
        for i, shift in enumerate(alpha[1:], start=ni):
            values[i], rows[i] = _support(problem.bounds, x, values[i], rows[i], shift)
    except OverflowError:
        return None, False
    residuals = constraints
    if problem.constraints is not None:
        tolerance = np.asarray(constraints.equality_tolerance)
        residuals = ConstraintValues(
            values[None, :],
            h[None, :ne],
            np.r_[constraints.inequality_tolerance, tolerance[ne:], tolerance[ne:]],
            tolerance[:ne],
        )
    planes = ConstraintLinearization(
        point=x, objective_gradient=gradient, inequality_jacobian=rows, equality_jacobian=he
    )
    return tangent_bound(
        problem.bounds, objective, residuals, planes, linear_constraints=problem.linear_constraints
    )
