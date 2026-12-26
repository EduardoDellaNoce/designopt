# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Continuous node solves and supporting planes for nonlinear search.

The continuous optimizer proposes a point. A separate linear program on
the tangent planes proposes multipliers. Neither optimizer needs to
converge for the Lagrangian bound to hold. The final calculation uses
the supplied values and derivatives directly, so roundoff in the linear
program can weaken the bound but cannot strengthen it incorrectly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._gap import _round_up
from designoptpy.point.methods._gradient import GradientFunction
from designoptpy.point.methods.constrained import JacobianFunction
from designoptpy.point.methods.interior_point import (
    InteriorPointOptions,
    InteriorPointResult,
    interior_point,
)
from designoptpy.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    SqpResult,
    sequential_quadratic_programming,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    LinearConstraints,
    OptimizationProblem,
    _normalize_real_fields,
)
from designoptpy.point.results import ConstraintLinearization, StopCallback


@dataclass(frozen=True, slots=True, eq=False)
class _SearchOptions(ImmutableArrayRecord):
    """Controls shared by the nonlinear and spatial branch-and-bound searches."""

    local_solver: Literal["sqp", "interior-point"] = "sqp"
    local_options: SqpOptions | InteriorPointOptions | None = None
    absolute_gap: float = 1e-5
    relative_gap: float = 1e-6
    max_iterations: int = 1000
    max_evaluations: int = 100_000
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate all controls before calling the model."""
        _normalize_real_fields(self)
        name = parse_choice(self.local_solver, ("sqp", "interior-point"), name="local_solver")
        object.__setattr__(self, "local_solver", name)
        expected = SqpOptions if name == "sqp" else InteriorPointOptions
        if self.local_options is not None and not isinstance(self.local_options, expected):
            raise TypeError(f"local_options must be {expected.__name__} for {name!r}.")
        if isinstance(self.local_options, InteriorPointOptions) and (
            self.local_options.max_evaluations is not None
            or self.local_options.evaluation != EvaluationOptions()
        ):
            raise ValueError("Set max_evaluations and evaluation on the outer options.")
        for key in ("absolute_gap", "relative_gap"):
            value = getattr(self, key)
            if value is None or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.evaluation != EvaluationOptions(scalarizer=self.evaluation.scalarizer):
            raise ValueError("Only evaluation.scalarizer can change.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


def linear_jacobians(
    problem: OptimizationProblem, point: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return exact coefficient rows for a linear source. The point sets the column count."""
    linear = problem.linear_constraints
    if linear is None:
        return np.empty((0, point.size)), np.empty((0, point.size))
    return np.asarray(linear.inequality_matrix), np.asarray(linear.equality_matrix)


def _linear_residuals(
    source: LinearConstraints, point: FloatArray
) -> tuple[list[Fraction], list[Fraction]]:
    """Recompute linear rows from coefficients before cancellation can hide a violation."""
    coordinates = [Fraction(float(x)) for x in point]

    def evaluate(matrix: FloatArray, rhs: FloatArray) -> list[Fraction]:
        residuals: list[Fraction] = []
        for row, limit in zip(matrix, rhs, strict=True):
            residual = -Fraction(float(limit))
            for j in np.flatnonzero(row):
                residual += Fraction(float(row[j])) * coordinates[j]
            residuals.append(residual)
        return residuals

    return (
        evaluate(np.asarray(source.inequality_matrix), np.asarray(source.inequality_rhs)),
        evaluate(np.asarray(source.equality_matrix), np.asarray(source.equality_rhs)),
    )


def linear_feasible(linear_constraints: LinearConstraints | None, point: FloatArray) -> bool:
    """Check all supplied linear rows against their tolerance in exact arithmetic."""
    if linear_constraints is None:
        return True
    inequality, equality = _linear_residuals(linear_constraints, point)
    tolerance = linear_constraints.tolerance
    return all(r <= tolerance for r in inequality) and all(abs(r) <= tolerance for r in equality)


class LinearWitnessError(ArithmeticError):
    """The exact linear violation has no finite float64 upper bound."""


def checked_linear_witness(
    linear_constraints: LinearConstraints | None, point: FloatArray, witness: ConstraintValues
) -> ConstraintValues:
    """Keep the original verdict unless exact linear arithmetic reveals a violation.

    The fallback observation can be infeasible. A cancelled dot product
    must not turn it into a feasible result during final qualification.

    Raises
    ------
    LinearWitnessError
        A violated linear row needs a magnitude above the float64 range.
    """
    if linear_constraints is None or not witness.feasible()[0]:
        return witness
    inequality, equality = _linear_residuals(linear_constraints, point)
    tolerance = linear_constraints.tolerance
    if all(r <= tolerance for r in inequality) and all(abs(r) <= tolerance for r in equality):
        return witness

    def outward(residual: Fraction) -> float:
        magnitude = _round_up(abs(residual))
        if magnitude is None:
            raise LinearWitnessError("The exact linear violation exceeds the float64 range.")
        return magnitude if residual >= 0 else -magnitude

    checked_i, checked_e = witness.inequality.copy(), witness.equality.copy()
    for i, residual in enumerate(inequality):
        if residual > tolerance:
            checked_i[0, i] = outward(residual)
    for i, residual in enumerate(equality):
        if abs(residual) > tolerance:
            checked_e[0, i] = outward(residual)
    return replace(witness, inequality=checked_i, equality=checked_e)


def solve_relaxation(
    problem: OptimizationProblem,
    *,
    solver: str,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    caller_problem: OptimizationProblem | None = None,
    evaluation: EvaluationOptions | None = None,
    local_options: SqpOptions | InteriorPointOptions | None = None,
) -> SqpResult | InteriorPointResult:
    """Run one continuous solve with the outer counters and restore the caller's callbacks.

    The node supplies its bounds and a continuous start. A scalarizer acts on
    the objective alone. The node constraints stay explicit in both methods.
    """
    caller = caller_problem if caller_problem is not None else problem
    saved_problem = replace(problem, objective=caller.objective, constraints=caller.constraints)
    if problem.constraints is None and jacobian_function is None:
        jacobian_function = linear_jacobians
    if solver == "interior-point":
        if local_options is not None and not isinstance(local_options, InteriorPointOptions):
            raise TypeError("local_options must be InteriorPointOptions for 'interior-point'.")
        controls = local_options or InteriorPointOptions()
        if evaluation is not None:
            controls = replace(controls, evaluation=evaluation)
        solved = interior_point(
            problem,
            options=controls,
            gradient_function=gradient_function,
            jacobian_function=jacobian_function,
        )
        return replace(solved, problem=saved_problem)
    if solver != "sqp":
        raise ValueError("solver must be 'sqp' or 'interior-point'.")
    if local_options is not None and not isinstance(local_options, SqpOptions):
        raise TypeError("local_options must be SqpOptions for 'sqp'.")
    # SQP requires a constraint source. An empty matrix adds no residual or callback.
    if not problem.has_constraints:
        problem = replace(problem, linear_constraints=LinearConstraints(problem.bounds.dimension))
    if evaluation is not None and evaluation.scalarizer is not None:
        objective = ObjectiveEvaluator(
            replace(problem, constraints=None, linear_constraints=None), evaluation
        )
        problem = replace(problem, objective=objective.values)
    result = sequential_quadratic_programming(
        problem,
        options=local_options,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
    )
    return replace(
        result, problem=saved_problem, evaluation_options=evaluation or EvaluationOptions()
    )


def _plane_minimum(
    bounds: Bounds,
    point: FloatArray,
    value: float,
    gradient: FloatArray,
    rows: FloatArray,
    residuals: list[Fraction],
    tolerances: FloatArray,
    multipliers: FloatArray | None,
) -> float | None:
    """Minimize a weighted tangent plane exactly on the supplied binary inputs."""
    constant = Fraction(float(value))
    slope = [Fraction(float(x)) for x in gradient]
    if multipliers is not None:
        for i in np.flatnonzero(multipliers > 0):
            weight = Fraction(float(multipliers[i]))
            constant += weight * (residuals[i] - Fraction(float(tolerances[i])))
            for column in np.flatnonzero(rows[i]):
                slope[column] += weight * Fraction(float(rows[i, column]))
    for j, coefficient in enumerate(slope):
        if not coefficient:
            continue
        end = float(bounds.lower[j] if coefficient > 0 else bounds.upper[j])
        if not math.isfinite(end):
            return None
        constant += coefficient * (Fraction(end) - Fraction(float(point[j])))
    try:
        rounded = float(constant)
    except OverflowError:
        return None
    if rounded > constant:
        rounded = math.nextafter(rounded, -math.inf)
    return rounded if math.isfinite(rounded) else None


def tangent_bound(
    bounds: Bounds,
    value: float,
    constraints: ConstraintValues,
    derivatives: ConstraintLinearization,
    *,
    linear_constraints: LinearConstraints | None = None,
) -> tuple[float | None, bool]:
    """Return a box lower bound and whether a combination of rows excludes the box.

    The caller supplies supporting planes of the objective and inequalities
    and affine equalities. Each equality gives two rows with the same tolerance.
    None means that a finite lower bound is unavailable.
    """
    point = derivatives.point
    gradient = derivatives.objective_gradient
    equality = derivatives.equality_jacobian
    rows = np.vstack((derivatives.inequality_jacobian, equality, -equality))
    residuals = np.r_[constraints.inequality[0], constraints.equality[0], -constraints.equality[0]]
    tolerances = np.r_[
        constraints.inequality_tolerance,
        constraints.equality_tolerance,
        constraints.equality_tolerance,
    ]
    exact = [Fraction(float(x)) for x in residuals]
    if linear_constraints is not None:
        linear_i, linear_e = _linear_residuals(linear_constraints, point)
        i = len(derivatives.inequality_jacobian)
        j = i + len(equality)
        exact[: len(linear_i)] = linear_i
        exact[i : i + len(linear_e)] = linear_e
        exact[j : j + len(linear_e)] = [-r for r in linear_e]
        rows[: len(linear_i)] = np.asarray(linear_constraints.inequality_matrix)
        rows[i : i + len(linear_e)] = np.asarray(linear_constraints.equality_matrix)
        rows[j : j + len(linear_e)] = -np.asarray(linear_constraints.equality_matrix)
    plain = _plane_minimum(bounds, point, value, gradient, rows, exact, tolerances, None)
    if not len(rows):
        return plain, False
    # Solve in displacements from the tangent point. Even a failed solve
    # leaves the objective plane available with every multiplier zero.
    try:
        with np.errstate(over="raise", invalid="raise"):
            if linear_constraints is not None:
                residuals = np.asarray(exact, dtype=np.float64)
            proposal = simplex(
                gradient,
                0.0,
                rows,
                tolerances - residuals,
                None,
                None,
                bounds.lower - point,
                bounds.upper - point,
                options=SimplexOptions(history_limit=0),
            )
    except (ValueError, FloatingPointError, OverflowError):
        return plain, False
    proof = proposal.infeasibility_certificate
    if proof is not None:
        minimum = _plane_minimum(
            bounds,
            point,
            0.0,
            np.zeros_like(gradient),
            rows,
            exact,
            tolerances,
            proof.inequality_multipliers,
        )
        if minimum is not None and minimum > 0.0:
            return None, True
    if proposal.inequality_multipliers is None:
        return plain, False
    dual = _plane_minimum(
        bounds,
        point,
        value,
        gradient,
        rows,
        exact,
        tolerances,
        proposal.inequality_multipliers,
    )
    if dual is None or (plain is not None and plain > dual):
        return plain, False
    return dual, False
