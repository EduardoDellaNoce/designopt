# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Certificate checks for convex quadratic programs (QP).

For a convex objective ``q(x) = 0.5 * x @ H @ x + c @ x + constant``,
the constraints are ``A @ x <= b``, ``E @ x == e`` and a box.

Optimality certificate. A stationary point with valid multiplier signs is only a candidate. The
solver checks its primal feasibility and then a convex duality gap. With multipliers
``lambda >= 0`` and mu, the Lagrangian ``L(z) = q(z) + lambda @ (A @ z - b) + mu @ (E @ z - e)``
satisfies ``L(z) <= q(z)`` at every feasible z. With ``z = x + d``, the residuals
``r = A @ x - b`` and ``s = E @ x - e``, and the Lagrangian gradient
``rho = H @ x + c + A.T @ lambda + E.T @ mu``::

    L(z) = q(x) + lambda @ r + mu @ s + rho @ d + 0.5 * d @ H @ d.

A lower bound ``m <= 0`` of the last two terms over the box gives a lower bound of every feasible
objective. The duality gap is ``q(x)`` minus that bound, ``-lambda @ r - mu @ s - m``. At a
feasible x, ``-lambda @ r`` and ``-m`` are both at least zero, so they cannot cancel: a multiplier
on an inactive row always enlarges the gap. The gap uses the full gradient.
Large curvature terms can cancel along a flat descent direction.

Dropping the nonnegative quadratic gives the box support, the minimum of ``rho @ d`` over the box.
Positive definite curvature also gives an unrestricted minimum ``-0.5 * sum(c_k**2 / h_k)``.
Here ``c_k`` are the gradient components along the eigenvectors with eigenvalues ``h_k``.
Scaling each coordinate to unit diagonal curvature keeps this check independent of its units.
The larger bound gives the tighter gap. An unresolved eigenvalue can hide a flat direction,
so only the box bound applies when positive definiteness is uncertain.
If the box bound is infinite, equality rows can supply missing curvature.
Every feasible displacement has ``E @ d = -s``, so adding ``E.T @ E`` to H costs ``0.5 * s @ s``.
Normalizing each equality and its residual before this addition removes the effect of row units.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.point.methods.simplex import (
    _CallerModel,
    _exact_dot_sign,
    _short_multipliers,
    _unbounded_claim_failure,
    _verified_contradiction,
)
from designoptpy.point.problem import Bounds
from designoptpy.point.program_models import QuadraticProgram, _constraints
from designoptpy.point.results import (
    InfeasibilityCertificate,
    LinearProgrammingResult,
    OptimizationResult,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class QuadraticOptimalityCertificate(ImmutableArrayRecord):
    """Evidence of the final convex optimality certificate of a QP candidate.

    The module docstring derives the duality gap and the bound m.

    Attributes
    ----------
    primal_feasible : bool
        Whether the candidate passed the primal feasibility check.
    minimum_change_bound : float | None
        The bound m, capped at zero. ``-inf`` when no finite bound is available.
        None when feasibility or the gradient check failed.
    duality_gap : float | None
        Gap in caller objective units. None when the primal check failed or the gap is not finite.
    dual_lower_bound : float | None
        ``objective_value - duality_gap``, a lower bound of every feasible objective, constant
        included. None when ``duality_gap`` is None.
    certified : bool
        True when the candidate passed the primal check and the gap test.
    """

    primal_feasible: bool
    minimum_change_bound: float | None
    duality_gap: float | None
    dual_lower_bound: float | None
    certified: bool


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class QuadraticProgrammingResult(OptimizationResult):
    """Result of :func:`~designoptpy.point.solve_quadratic_program`, with its evidence.

    The multipliers are in the caller's coefficient units. The inequality fields hold the caller's
    rows first, then the upper-bound rows, then the lower-bound rows.

    Attributes
    ----------
    inequality_multipliers : FloatArray
        Inequality multipliers, shape (n_inequalities + 2 * n_variables,).
    equality_multipliers : FloatArray
        Equality multipliers, shape (n_equalities,).
    active_inequalities : BoolArray
        Mask of the final working set for the active-set method. Other methods mark
        tight rows at the returned design. Shape as for ``inequality_multipliers``.
    preparation_iterations : int
        Phase I pivots of the active-set start repair. Zero without a repair. A failed repair
        keeps its pivot count here, with ``n_iterations=0``.
    preparation_result : LinearProgrammingResult | None
        Simplex result of the start repair, with its status and pivot history, also for a failed
        repair. Its problem is the zero-objective displacement problem in scaled units. None when
        no repair ran.
    optimality_certificate : QuadraticOptimalityCertificate | None
        Certificate for the returned design when the final gap check ran.
        Only a certified candidate gives OPTIMAL.
    primal_residual : float | None
        Infinity norm of the primal residual in caller units. None when unavailable.
    dual_residual : float | None
        Infinity norm of the stationarity residual in caller units. None when unavailable.
    infeasibility_certificate : InfeasibilityCertificate | None
        Verified separating multipliers for INFEASIBLE. A failed active-set start
        repair stores its evidence in ``preparation_result`` instead.
    dual_infeasibility_ray : FloatArray | None
        Verified direction of decreasing cost and zero curvature, shape (n_variables,).
        Without a verified feasible origin, this gives DUAL_INFEASIBLE.
    unbounded_ray : FloatArray | None
        Direction of the verified ray from ``point``, shape (n_variables,), for
        UNBOUNDED when available. The active-set method does not retain its direction.
    """

    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    active_inequalities: BoolArray
    preparation_iterations: int = 0
    preparation_result: LinearProgrammingResult | None = None
    optimality_certificate: QuadraticOptimalityCertificate | None = None
    primal_residual: float | None = None
    dual_residual: float | None = None
    infeasibility_certificate: InfeasibilityCertificate | None = None
    dual_infeasibility_ray: FloatArray | None = None
    unbounded_ray: FloatArray | None = None


def _quadratic_feasibility_message(
    current: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    inequalities: FloatArray,
    inequality_rhs: FloatArray,
    equalities: FloatArray,
    equality_rhs: FloatArray,
    tolerance: float,
) -> str | None:
    """Return the failure message of the primal check of the final certificate, or None.

    The candidate must be finite. A bound passes within ``tolerance * (1 + |bound| + |x|)``. An
    inequality residual ``a @ x - b`` passes when it is at most
    ``tolerance * (1 + |b| + |a| @ |x|)``, and an equality residual when its magnitude is at most
    that allowance: rounding error grows with the magnitude of the summed terms. Only this check can
    make an apparent optimum report ``feasible=False``; a failed gap alone keeps ``feasible=True``.

    Parameters
    ----------
    current : FloatArray
        Candidate in scaled coordinates, shape (n_variables,).
    lower, upper : FloatArray
        Scaled bounds, shape (n_variables,); infinite entries are allowed.
    inequalities, inequality_rhs : FloatArray
        Scaled inequality rows, shape (n_inequalities, n_variables), and right-hand sides.
    equalities, equality_rhs : FloatArray
        Scaled equality rows, shape (n_equalities, n_variables), and right-hand sides.
    tolerance : float
        Relative tolerance, at least 0.

    Returns
    -------
    str | None
        Message for a nonfinite candidate or a violated bound or row, or None when all pass.
    """
    if not np.all(np.isfinite(current)):
        return "The quadratic candidate contains nonfinite values."
    if np.any(current < lower - tolerance * (1.0 + np.abs(lower) + np.abs(current))) or np.any(
        current > upper + tolerance * (1.0 + np.abs(upper) + np.abs(current))
    ):
        return "The quadratic candidate violates a bound."
    # A row with an infinite right-hand side has an infinite allowance and residual -inf.
    if np.any(
        inequalities @ current - inequality_rhs
        > tolerance * (1.0 + np.abs(inequality_rhs) + np.abs(inequalities) @ np.abs(current))
    ):
        return "The quadratic candidate violates an inequality constraint."
    if np.any(
        np.abs(equalities @ current - equality_rhs)
        > tolerance * (1.0 + np.abs(equality_rhs) + np.abs(equalities) @ np.abs(current))
    ):
        return "The quadratic candidate violates an equality constraint."
    return None


def _quadratic_optimality_message(
    hessian: FloatArray,
    linear: FloatArray,
    current: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    inequalities: FloatArray,
    inequality_rhs: FloatArray,
    equalities: FloatArray,
    equality_rhs: FloatArray,
    inequality_multipliers: FloatArray,
    equality_multipliers: FloatArray,
    tolerance: float,
) -> tuple[str | None, QuadraticOptimalityCertificate]:
    """Return the gap failure message (None when the gap passes) and the certificate evidence.

    The module docstring derives the gap. The caller runs :func:`_quadratic_feasibility_message`
    first, so ``current`` is primal feasible. The caller objective without its constant is
    ``q(x) = 0.5 * x @ hessian @ x + linear @ x``. The gap passes when it is finite and
    ``|gap| <= tolerance * max(1, |q(x)|)``.

    Parameters
    ----------
    hessian : FloatArray
        Symmetric positive semidefinite Hessian, shape (n_variables, n_variables).
    linear : FloatArray
        Linear coefficients, shape (n_variables,).
    current : FloatArray
        Candidate design, shape (n_variables,).
    lower, upper : FloatArray
        Bounds, shape (n_variables,); infinite entries are allowed.
    inequalities, inequality_rhs, equalities, equality_rhs : FloatArray
        Constraint rows and right-hand sides.
    inequality_multipliers, equality_multipliers : FloatArray
        Multiplier estimates. Negative inequality multipliers count as zero.
    tolerance : float
        Relative tolerance, at least 0.

    Returns
    -------
    message : str | None
        Message for an excessive or nonfinite gap, or None when the gap passes.
    certificate : QuadraticOptimalityCertificate
        Evidence with ``primal_feasible=True``. ``dual_lower_bound`` is None here; the solver
        fills it in caller units.
    """
    # 1. Residuals at the primal-feasible candidate.
    inequality_residual = inequalities @ current - inequality_rhs
    equality_residual = equalities @ current - equality_rhs
    # 2. Lagrangian gradient with nonnegative inequality multipliers.
    positive_multipliers = np.maximum(inequality_multipliers, 0.0)
    gradient = hessian @ current + linear
    residual = (
        gradient + inequalities.T @ positive_multipliers + equalities.T @ equality_multipliers
    )
    if not np.all(np.isfinite(residual)):
        return "The quadratic Lagrangian gradient is not finite.", QuadraticOptimalityCertificate(
            primal_feasible=True,
            minimum_change_bound=None,
            duality_gap=None,
            dual_lower_bound=None,
            certified=False,
        )
    # A point just outside the box can pass the primal tolerance. Claim no positive improvement.
    minimum_change_bound = min(_quadratic_box_support(residual, current, lower, upper), 0.0)
    if minimum_change_bound < 0.0 and np.any(hessian):
        penalty = 0.0
        curvature = hessian
        if minimum_change_bound == -np.inf and equalities.size:
            row_scale = np.maximum(np.max(np.abs(equalities), axis=1), np.abs(equality_rhs))
            row_scale[row_scale == 0.0] = 1.0
            normals = equalities / row_scale[:, None]
            offsets = normals @ current - equality_rhs / row_scale
            curvature = hessian + normals.T @ normals
            penalty = 0.5 * float(offsets @ offsets)
        scale = np.sqrt(np.diag(curvature))
        scale[scale == 0.0] = 1.0
        balanced = curvature / scale[:, None] / scale[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(balanced)
        # A rounded positive eigenvalue in the null space cannot bound a linear descent.
        if eigenvalues[0] > 128 * current.size * np.finfo(float).eps:
            with np.errstate(over="ignore", divide="ignore", under="ignore"):
                components = eigenvectors.T @ (residual / scale)
                unrestricted = -0.5 * np.sum((components / np.sqrt(eigenvalues)) ** 2)
            minimum_change_bound = max(minimum_change_bound, float(unrestricted) - penalty)
    # Rows with an infinite right-hand side carry zero multipliers and no complementarity term.
    finite_inequalities = np.isfinite(inequality_rhs)
    gap = float(
        -(positive_multipliers[finite_inequalities] @ inequality_residual[finite_inequalities])
        - equality_multipliers @ equality_residual
        - minimum_change_bound
    )
    value = float(0.5 * current @ hessian @ current + linear @ current)
    certified = bool(
        np.isfinite(gap) and np.isfinite(value) and abs(gap) <= tolerance * max(1.0, abs(value))
    )
    certificate = QuadraticOptimalityCertificate(
        primal_feasible=True,
        minimum_change_bound=float(minimum_change_bound),
        duality_gap=gap if np.isfinite(gap) else None,
        dual_lower_bound=None,
        certified=certified,
    )
    if not certified:
        return "The quadratic primal/dual objective gap exceeds tolerance.", certificate
    return None, certificate


def _quadratic_box_support(
    residual: FloatArray, current: FloatArray, lower: FloatArray, upper: FloatArray
) -> float:
    """Return ``min(residual @ (x - current))`` over the box, or ``-inf`` when it is unbounded.

    A positive coefficient moves to its lower bound and a negative coefficient to its upper bound.
    The value is at most 0 when ``current`` lies inside the box.
    """
    positive = residual > 0.0
    negative = residual < 0.0
    if np.any(positive & ~np.isfinite(lower)) or np.any(negative & ~np.isfinite(upper)):
        return -np.inf
    return float(
        residual[positive] @ (lower[positive] - current[positive])
        + residual[negative] @ (upper[negative] - current[negative])
    )


def _quadratic_feasible(program: QuadraticProgram, point: FloatArray, tolerance: float) -> bool:
    """Normalize each row before applying the absolute part of the feasibility allowance."""
    matrix, rhs, equality, target = _constraints(program)
    bounds = program.bounds
    scale = np.maximum(np.max(np.abs(matrix), axis=1), np.abs(rhs))
    scale[scale == 0.0] = 1.0
    equality_scale = np.maximum(np.max(np.abs(equality), axis=1), np.abs(target))
    equality_scale[equality_scale == 0.0] = 1.0
    try:
        with np.errstate(over="raise", invalid="raise"):
            return (
                _quadratic_feasibility_message(
                    point,
                    bounds.lower,
                    bounds.upper,
                    matrix / scale[:, None],
                    rhs / scale,
                    equality / equality_scale[:, None],
                    target / equality_scale,
                    tolerance,
                )
                is None
            )
    except FloatingPointError:
        return False


def _quadratic_certificate(
    program: QuadraticProgram,
    point: FloatArray,
    inequality: FloatArray,
    equality: FloatArray,
    tolerance: float,
) -> QuadraticOptimalityCertificate:
    """Check feasibility and the convex duality gap with caller-unit multipliers."""
    feasible = _quadratic_feasible(program, point, tolerance)
    unavailable = QuadraticOptimalityCertificate(
        primal_feasible=feasible,
        minimum_change_bound=None,
        duality_gap=None,
        dual_lower_bound=None,
        certified=False,
    )
    if not feasible or not np.isfinite(inequality).all() or not np.isfinite(equality).all():
        return unavailable
    matrix, rhs, equalities, target = _constraints(program)
    bounds = program.bounds
    identity = np.eye(point.size)
    try:
        with np.errstate(over="raise", invalid="raise"):
            objective = float(
                point @ program.quadratic @ point + program.linear @ point + program.constant
            )
            _, certificate = _quadratic_optimality_message(
                2.0 * program.quadratic,
                program.linear,
                point,
                bounds.lower,
                bounds.upper,
                np.vstack((matrix, identity, -identity)),
                np.r_[rhs, bounds.upper, -bounds.lower],
                equalities,
                target,
                inequality,
                equality,
                tolerance,
            )
    except (FloatingPointError, np.linalg.LinAlgError):
        return unavailable
    if certificate.duality_gap is None:
        return certificate
    lower_bound = objective - certificate.duality_gap
    if not np.isfinite(lower_bound):
        return unavailable
    return replace(certificate, dual_lower_bound=lower_bound)


def _caller_model(program: QuadraticProgram, *, homogeneous: bool = False) -> _CallerModel:
    """Build the simplex verifier's model for an origin or for a direction."""
    matrix, rhs, equality, target = _constraints(program)
    bounds = program.bounds
    if homogeneous:
        # A direction starts at zero in the recession cone. Only finite bounds restrict it.
        bounds = Bounds(
            np.where(np.isfinite(bounds.lower), 0.0, -np.inf),
            np.where(np.isfinite(bounds.upper), 0.0, np.inf),
        )
        rhs = np.zeros_like(rhs)
        target = np.zeros_like(target)
    return _CallerModel(
        program.linear, matrix, rhs, equality, target, bounds, np.eye(program.bounds.dimension)
    )


def _primal_infeasibility(
    program: QuadraticProgram, inequality: FloatArray, equality: FloatArray
) -> InfeasibilityCertificate | None:
    """Verify a Farkas contradiction over the original box, including free coordinates."""
    caller = _caller_model(program)
    weights = np.maximum(inequality[: caller.inequality_rhs.size], 0.0)
    if not np.isfinite(weights).all() or not np.isfinite(equality).all():
        return None
    for positive, signed in ((weights, equality), _short_multipliers(weights, equality)):
        contradiction, _ = _verified_contradiction(positive, signed, caller)
        if contradiction is not None and np.isfinite(contradiction):
            return InfeasibilityCertificate(
                inequality_multipliers=positive,
                equality_multipliers=signed,
                contradiction=contradiction,
            )
    return None


def _dual_infeasibility(program: QuadraticProgram, direction: FloatArray) -> FloatArray | None:
    """Check recession signs, zero curvature and descent independently of primal feasibility."""
    if not np.isfinite(direction).all() or not direction.any():
        return None
    cone = _caller_model(program, homogeneous=True)
    zero = np.zeros_like(direction)
    # A tiny component can block a ray at a distant point. Try removing numerical
    # noise, but require every candidate to pass the same exact sign checks.
    short, _ = _short_multipliers(direction, np.empty(0))
    for ray in (direction, short):
        if _unbounded_claim_failure(zero, ray, cone) is not None:
            continue
        if all(_exact_dot_sign(row, ray) == 0 for row in program.quadratic):
            return ray
    return None


def _verified_origin(program: QuadraticProgram, point: FloatArray, direction: FloatArray) -> bool:
    """Verify a feasible origin for a previously checked dual infeasibility direction."""
    return _unbounded_claim_failure(point, direction, _caller_model(program)) is None
