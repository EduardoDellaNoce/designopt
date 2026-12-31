# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bilevel integrated system synthesis (BLISS) with local linear programs.

BLISS linearizes the objective and constraints at a coupled equilibrium. Each
discipline first chooses a bounded local step at fixed shared variables. The
system then optimizes the shared step, allowing the local optima to move with
it. This follows algorithm 5 and equations 14 and 15 of Martins and Lambe,
"Multidisciplinary Design Optimization: A Survey of Architectures".

At a nondegenerate local vertex, the binding equations have the form
A u + B z = b for local step u and shared step z. Their derivative gives
du*/dz = -A⁻¹ B. Substitution in the system problem accounts for the change
in local optima. All local step bounds and constraints still apply. The
linear model must remain inside this region of validity. Reaching its edge
requires a new linearization. A singular or ambiguous basis supplies no
derivative.

The optional Karush-Kuhn-Tucker (KKT) check tests a verified design before
the next local solves. At a switch of active constraints the local optimum
can have no derivative, even at a stationary system design. Fit multipliers
for the original linearization and design bounds. The stationarity residual
is the Lagrangian gradient. Complementarity requires each inequality multiplier
times its slack to vanish. Artificial move limits have no role in this test.

Finite differences of coupled analyses include the effect of feedback. The
analysis tolerance must resolve the changes between probes. A fixed move
limit controls extrapolation. Strong curvature can cause cycling. A small
feasible step or approximate first-order stationarity cannot prove optimality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, lsq_linear

from designoptpy.core.arrays import BoolArray, FloatArray

from .coordination import Session


@dataclass(frozen=True, slots=True)
class BLISS:
    """Choose the step limits and numerical resolution for BLISS.

    Every objective term must belong to the system. At least one design
    component must be shared and one local. Local optima must be isolated
    vertices with independent active constraints and strict complementarity.
    Each active inequality must have a positive multiplier.

    Attributes
    ----------
    move_limit : float
        Finite limit on each step divided by its design scale, above the step tolerance.
    difference_step : float
        Positive finite relative step for coupled finite differences.
    active_tolerance : float
        Positive finite threshold for binding residuals and nonzero multipliers.
        Use comparable scales for constraints and objective gradients.
    stationarity_tolerance : float or None
        Optional positive finite bound on the maximum absolute KKT stationarity
        and complementarity residuals in scaled design coordinates. When enabled,
        BLISS also verifies and records the initial equilibrium. A verified
        design can pass this test before computing a local sensitivity.
        The final multiplier fit is in the pending decisions when retained.
        None requires a small feasible coordinated step.

    Raises
    ------
    ValueError
        A parameter is invalid.
    """

    move_limit: float = 1.0
    difference_step: float = 1e-5
    active_tolerance: float = 1e-7
    stationarity_tolerance: float | None = None

    def __post_init__(self) -> None:
        for name in ("move_limit", "difference_step", "active_tolerance", "stationarity_tolerance"):
            value = getattr(self, name)
            if name == "stationarity_tolerance" and value is None:
                continue
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive.")


def _values(session: Session, x: FloatArray, y: FloatArray) -> FloatArray:
    terms = session.all_terms(x, y)
    return np.concatenate(([terms.cost], terms.inequalities, terms.equalities))


def _linearize(
    session: Session, x: FloatArray, y: FloatArray, step: float
) -> tuple[FloatArray, FloatArray]:
    """Differentiate with respect to scaled designs, using one-sided probes at bounds."""
    base = _values(session, x, y)
    scales = session.problem.design_scales
    jacobian = np.zeros((len(base), len(x)))
    for j in range(len(x)):
        h = step * max(scales[j], abs(x[j]))
        left, right = x.copy(), x.copy()
        left[j] = max(session.lower[j], x[j] - h)
        right[j] = min(session.upper[j], x[j] + h)
        if left[j] == right[j]:
            session.stop("unresolved_derivative")
        low = base if left[j] == x[j] else _values(session, left, session.analyze(left, y))
        high = base if right[j] == x[j] else _values(session, right, session.analyze(right, y))
        jacobian[:, j] = (high - low) / ((right[j] - left[j]) / scales[j])
    if not np.all(np.isfinite(jacobian)):
        session.stop("unresolved_derivative")
    return base, jacobian


def _solve(
    session: Session,
    label: str,
    cost: FloatArray,
    matrix: FloatArray,
    rhs: FloatArray,
    equality: BoolArray,
    scales: FloatArray,
) -> FloatArray:
    """Solve a step problem with all bounds included as explicit inequalities."""
    result = linprog(
        cost,
        A_ub=matrix[~equality],
        b_ub=rhs[~equality],
        A_eq=matrix[equality],
        b_eq=rhs[equality],
        bounds=(None, None),
        method="highs",
    )
    if not result.success:
        session.note(label, solver_status=float(result.status))
        session.stop("linear_program_failed")
    step = np.asarray(result.x, dtype=float)
    residual = matrix @ step - rhs
    session.note(
        label, step=step * scales, gradient=cost / scales, residual=residual, solver_status=0.0
    )
    if (
        not np.isfinite(step).all()
        or not np.isfinite(residual).all()
        or np.any(np.where(equality, np.abs(residual), residual) > session.tolerance)
    ):
        session.stop("linear_program_failed")
    return step


def _stationary(
    session: Session,
    gradient: FloatArray,
    matrix: FloatArray,
    slack: FloatArray,
    equality: BoolArray,
    active_tolerance: float,
    tolerance: float,
) -> bool:
    """Fit signed equality multipliers and nonnegative inequality multipliers."""
    if np.any(np.where(equality, np.abs(slack), -slack) > session.tolerance):
        return False
    active = equality | (np.abs(slack) <= active_tolerance)
    rows = matrix[active]
    signs = equality[active]
    multipliers = np.empty(0)
    if rows.size:
        try:
            fit = lsq_linear(
                rows.T, -gradient, bounds=(np.where(signs, -np.inf, 0.0), np.inf), method="bvls"
            )
        except np.linalg.LinAlgError:
            return False
        if not fit.success or not np.isfinite(fit.x).all() or np.any(fit.x[~signs] < 0):
            return False
        multipliers = fit.x
    with np.errstate(over="ignore", invalid="ignore"):
        stationarity = gradient + rows.T @ multipliers
        complementarity = multipliers[~signs] * slack[active][~signs]
    if not np.isfinite(stationarity).all() or not np.isfinite(complementarity).all():
        return False
    session.note(
        "stationarity",
        active_rows=np.flatnonzero(active).astype(float),
        multipliers=multipliers,
        stationarity=stationarity,
        complementarity=complementarity,
    )
    return bool(
        np.all(np.abs(stationarity) <= tolerance) and np.all(np.abs(complementarity) <= tolerance)
    )


def _sensitivity(
    session: Session,
    cost: FloatArray,
    local: FloatArray,
    shared: FloatArray,
    active: BoolArray,
    equality: BoolArray,
    tolerance: float,
) -> FloatArray:
    """Differentiate the binding rows only when the vertex is locally unique."""
    basis = local[active]
    n = len(cost)
    if len(basis) != n or np.linalg.matrix_rank(basis) != n:
        session.stop("sensitivity_unavailable")
    try:
        multipliers = np.linalg.solve(basis.T, -cost)
        derivative = np.linalg.solve(basis, -shared[active])
    except np.linalg.LinAlgError:
        session.stop("sensitivity_unavailable")
    if (
        not np.isfinite(multipliers).all()
        or not np.isfinite(derivative).all()
        or np.any(multipliers[~equality[active]] <= tolerance)
    ):
        session.stop("sensitivity_unavailable")
    return derivative


def run(session: Session, method: BLISS) -> None:
    """Coordinate local linear programs and the shared linear program.

    Parameters
    ----------
    session : Session
        Run state and work budget.
    method : BLISS
        Step and sensitivity controls.

    Returns
    -------
    None
        The session holds the steps and the termination status.

    Raises
    ------
    ValueError
        The problem does not have the required ownership structure.
    CoordinationStop
        The analysis, sensitivity, work budget or a linear program stopped the run.
    """
    s = session
    p = s.problem
    if not s.shared.size or s.shared.size == p.design_width:
        raise ValueError("BLISS requires both shared and local design variables.")
    if any(term.owner is not None for term in p.objectives):
        raise ValueError("BLISS requires a system objective.")
    if np.any(s.lower == s.upper):
        raise ValueError("Remove fixed design components before applying BLISS.")
    if method.move_limit <= s.options.step_tolerance:
        raise ValueError("The BLISS move limit must exceed the step tolerance.")

    # Original constraints, then upper and lower move bounds in the same row order.
    owners = [t.owner for t in (*p.inequalities, *p.equalities) for _ in range(t.width)]
    variables = [d.owner for d in p.designs for _ in range(d.width)]
    owners.extend(variables * 2)
    equality = np.zeros(len(owners), dtype=bool)
    begin = sum(t.width for t in p.inequalities)
    equality[begin : begin + sum(t.width for t in p.equalities)] = True
    identity = np.eye(p.design_width)
    scales = p.design_scales
    x = s.x.copy()
    y = s.analyze(x, s.y)
    if method.stationarity_tolerance is not None:
        s.record(x, y, step_norm=0.0)

    for _ in range(s.options.max_iterations):
        values, jacobian = _linearize(s, x, y, method.difference_step)
        gradient = jacobian[0]
        matrix = np.vstack((jacobian[1:], identity, -identity))
        slack = np.concatenate((-values[1:], (s.upper - x) / scales, (x - s.lower) / scales))
        if (
            method.stationarity_tolerance is not None
            and s.final is not None
            and s.final.feasible
            and _stationary(
                s,
                gradient,
                matrix,
                slack,
                equality,
                method.active_tolerance,
                method.stationarity_tolerance,
            )
        ):
            s.finish()
            return
        rhs = slack.copy()
        rhs[len(values) - 1 :] = np.minimum(slack[len(values) - 1 :], method.move_limit)

        # Assemble the affine step map dx = offset + response @ shared_step.
        offset = np.zeros_like(x)
        response = identity[:, s.shared].copy()
        validity: list[FloatArray] = []
        room: list[FloatArray] = []
        for discipline in p.disciplines:
            local = s.local(discipline)
            if not local.size:
                continue
            # A row independent of the local step belongs only in the system LP.
            rows = np.array([owner in (None, discipline.name) for owner in owners])
            rows &= np.any(matrix[:, local] != 0, axis=1)
            a = matrix[rows][:, local]
            b = matrix[rows][:, s.shared]
            shift = _solve(
                s, discipline.name, gradient[local], a, rhs[rows], equality[rows], scales[local]
            )
            active = equality[rows] | (np.abs(a @ shift - rhs[rows]) <= method.active_tolerance)
            offset[local] = shift
            response[local] = _sensitivity(
                s, gradient[local], a, b, active, equality[rows], method.active_tolerance
            )
            # Each independent local model held the other local steps at zero.
            # Another discipline's move could hide a violation in the combined model.
            validity.append(a[~active] @ response[local] + b[~active])
            room.append(rhs[rows][~active] - a[~active] @ shift)
            s.note(
                f"basis:{discipline.name}",
                active_rows=np.flatnonzero(rows)[active].astype(float),
                sensitivity=response[local] * scales[local, None] / scales[s.shared],
            )

        optimized = gradient @ response
        local_matrix = np.vstack(validity)
        local_slack = np.concatenate(room)
        shared_step = _solve(
            s,
            "system",
            optimized,
            np.vstack((matrix @ response, local_matrix)),
            np.concatenate((rhs - matrix @ offset, local_slack)),
            np.concatenate((equality, np.zeros(len(local_slack), dtype=bool))),
            scales[s.shared],
        )
        step = offset + response @ shared_step
        # A newly binding local inequality marks the edge of this sensitivity model.
        boundary = np.any(local_slack - local_matrix @ shared_step <= method.active_tolerance)
        candidate = np.clip(x + step * scales, s.lower, s.upper)
        y = s.analyze(candidate, y)
        step_norm = float(np.max(np.abs(candidate - x) / scales))
        feasible = s.record(
            candidate,
            y,
            predicted_change=float(gradient @ step),
            actual_change=float(s.all_terms(candidate, y).cost - values[0]),
            step_norm=step_norm,
            move_limit=method.move_limit,
            shared_gradient=gradient[s.shared] / scales[s.shared],
            optimized_gradient=optimized / scales[s.shared],
            sensitivity=response * scales[:, None] / scales[s.shared],
            active_set_boundary=float(boundary),
        )
        if step_norm <= s.options.step_tolerance and feasible:
            s.finish()
            return
        x = candidate
    s.finish("max_iterations")
