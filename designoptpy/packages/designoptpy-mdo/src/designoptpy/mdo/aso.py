# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Asymmetric subspace optimization (ASO) with one embedded discipline.

The system optimizer controls every design except the variables of the
embedded discipline. Each coupled sweep optimizes that discipline for the
current incoming responses. It minimizes the full cost under its own
requirements. The system optimizer sees the remaining requirements.
This can save costly peer analyses when local optimization is cheap.

Coupled post-optimality sensitivity differentiates the local optimality
conditions and the feedback equations together. Let v be the outer design,
y the responses, and u*(v,y) the local optimum. First differentiate u*.
Substitution in the response map gives F(v,y) with the local optimum moving.
Solve (I - F_y) dy/dv = F_v and pass the resulting total derivatives to
sequential least squares programming (SLSQP). See Martins and Lambe,
"A Survey of Architectures", algorithm 11 and equations 25 and 26.

The analysis requires a stable branch of isolated local minima, regular
active constraints and a nonsingular feedback linearization. The callbacks
must be smooth on the finite difference stencils, including near bounds.
Convergence of this nested problem alone does not certify stationarity of
the original problem when the embedded optimum restricts the design space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, minimize

from designoptpy.core.arrays import FloatArray

from .analysis import _discrepancies, _relax
from .coordination import Session, Values
from .formulation import _terms
from .sensitivities import _condition, optimal_sensitivity


@dataclass(frozen=True, slots=True)
class ASO:
    """Choose one local optimization to repeat inside the coupled analysis.

    The outer solver uses the coordination step tolerance as its stopping
    accuracy. Each recorded step contains a system linearization. The
    gradient and derivative columns follow the nonembedded design order
    in physical units. Bound multipliers refer to scaled bounds.
    Embedded solves need serial Gauss-Seidel or Jacobi with fixed relaxation.

    Attributes
    ----------
    embedded : str
        Discipline name. It must own at least one design variable.
        At least one free design variable must remain at system level.
    step : float
        Positive finite relative perturbation for numerical partial derivatives.
    kkt_tolerance : float
        Positive finite tolerance for local Karush-Kuhn-Tucker checks.

    Raises
    ------
    ValueError
        A name is empty or a numerical control is invalid.
    """

    embedded: str
    step: float = 1e-4
    kkt_tolerance: float = 1e-5

    def __post_init__(self) -> None:
        if not isinstance(self.embedded, str) or not self.embedded.strip():
            raise ValueError("Supply the name of the embedded discipline.")
        for name in ("step", "kkt_tolerance"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.timedelta64))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(float(value))
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive.")
            object.__setattr__(self, name, float(value))


@dataclass
class _Trial:
    """One converged coupled evaluation and its optional linearization."""

    x: FloatArray
    y: FloatArray
    values: Values
    sweeps: int
    jacobian: FloatArray | None = None
    feasible: bool = False


def run(session: Session, method: ASO) -> None:
    """Solve the nested system problem and record each linearized outer point."""
    problem = session.problem
    disciplines = problem.disciplines
    embedded = next((d for d in disciplines if d.name == method.embedded), None)
    if embedded is None:
        raise ValueError(f"Unknown embedded discipline {method.embedded!r}.")
    inner = session.local(embedded)
    outer = np.delete(np.arange(problem.design_width), inner)
    if not inner.size or not np.any(session.lower[outer] < session.upper[outer]):
        raise ValueError("ASO needs both embedded and free outer design variables.")
    if np.any(session.lower[inner] == session.upper[inner]):
        raise ValueError("Embedded design bounds must have positive width.")
    own = session.outputs(embedded)
    peers = tuple(d for d in disciplines if d is not embedded)
    inequalities = tuple(t for t in problem.inequalities if t.owner != embedded.name)
    equalities = tuple(t for t in problem.equalities if t.owner != embedded.name)
    local_inequalities = tuple(t for t in problem.inequalities if t.owner == embedded.name)
    local_equalities = tuple(t for t in problem.equalities if t.owner == embedded.name)
    initial_x, initial_y = session.x.copy(), session.y.copy()
    inner_scale, outer_scale = problem.design_scales[inner], problem.design_scales[outer]
    parameter_scale = np.r_[outer_scale, session.scales]
    options = session.options.analysis
    if options.method not in ("gauss-seidel", "jacobi") or options.adaptive_relaxation:
        raise ValueError("ASO supports only fixed-relaxation Gauss-Seidel or Jacobi feedback.")
    if options.workers != 1:
        raise ValueError("ASO uses serial feedback with embedded optimization.")
    width = outer.size
    last: _Trial | None = None
    system_evaluations = 0

    def evaluate_outer(x: FloatArray, y: FloatArray) -> Values:
        row = np.r_[x, y][None, :]
        return Values(
            float(_terms(problem, problem.objectives, row).sum()),
            _terms(problem, inequalities, row)[0],
            _terms(problem, equalities, row)[0],
        )

    def evaluate_inner(u: FloatArray, parameters: FloatArray) -> Values:
        x = np.empty_like(initial_x)
        x[outer], x[inner] = parameters[:width], u
        y = parameters[width:].copy()
        y[own] = session.response(embedded, x, y)
        row = np.r_[x, y][None, :]
        return Values(
            float(_terms(problem, problem.objectives, row).sum()),
            _terms(problem, local_inequalities, row)[0],
            _terms(problem, local_equalities, row)[0],
        )

    def responses(x: FloatArray, y: FloatArray) -> FloatArray:
        return np.concatenate([session.response(d, x, y) for d in disciplines])

    def optimize_local(params: FloatArray) -> FloatArray:
        return session.minimize(
            f"embedded:{embedded.name}",
            initial_x[inner],
            session.lower[inner],
            session.upper[inner],
            lambda u: evaluate_inner(u, params),
            discipline=embedded,
            scales=inner_scale,
            ftol=1e-12,
        )

    def analyze(v: FloatArray, *, final: bool = False) -> _Trial:
        nonlocal last, system_evaluations
        v = np.clip(v * outer_scale, session.lower[outer], session.upper[outer])
        if last is not None and np.array_equal(last.x[outer], v):
            return last
        if not final:
            if system_evaluations >= session.options.max_system_evaluations:
                session.stop("max_system_evaluations")
            system_evaluations += 1
        x, y = initial_x.copy(), initial_y.copy()
        x[outer] = v
        for sweep in range(1, options.max_sweeps + 1):
            # Each peer consumes either the previous sweep or the latest update.
            candidate = y.copy()
            source = candidate if options.method == "gauss-seidel" else y
            for peer in peers:
                candidate[session.outputs(peer)] = session.response(peer, x, source)
            params = np.r_[v, source]
            x[inner] = optimize_local(params)
            candidate[own] = session.response(embedded, x, source)
            y = _relax(y, candidate, options.relaxation) if options.relaxation < 1 else candidate
            # The physical equations can hold while the optimizer still sees stale inputs.
            _, errors = _discrepancies(
                np.stack((y, y)), np.stack((responses(x, y), params[width:])), session.scales
            )
            error, change = np.max(np.abs(errors), axis=1)
            session.note(
                "feedback",
                design=x,
                outputs=y,
                scaled_error=float(error),
                input_change=float(change),
            )
            if max(error, change) <= options.tolerance:
                last = _Trial(x, y, evaluate_outer(x, y), sweep)
                return last
        session.stop("analysis_failed")

    def local_terms(u: FloatArray, p: FloatArray) -> tuple[float, FloatArray, FloatArray]:
        values = evaluate_inner(u * inner_scale, p * parameter_scale)
        return values.cost, values.inequalities, values.equalities

    def jacobian(v: FloatArray, *, final: bool = False) -> FloatArray:
        """Eliminate the local optimality equations before the response equations."""
        trial = analyze(v, final=final)
        if trial.jacobian is not None:
            return trial.jacobian
        x, y = trial.x, trial.y
        # Form both sensitivity systems in scaled coordinates.
        p = np.r_[x[outer], y] / parameter_scale
        try:
            local = optimal_sensitivity(
                local_terms,
                x[inner] / inner_scale,
                p,
                bounds=(session.lower[inner] / inner_scale, session.upper[inner] / inner_scale),
                tolerance=method.kkt_tolerance,
                step=method.step,
            )
        except (ValueError, np.linalg.LinAlgError):
            session.note("local_sensitivity_failed", design=x, outputs=y)
            session.stop("sensitivity_unavailable")

        def shifted(delta: FloatArray) -> FloatArray:
            design = x.copy()
            design[outer] += outer_scale * delta[:width]
            design[inner] += inner_scale * (local.dx_dp @ delta)
            state = y + session.scales * delta[width:]
            values = evaluate_outer(design, state)
            return np.concatenate(
                (
                    responses(design, state) / session.scales,
                    [values.cost],
                    values.inequalities,
                    values.equalities,
                )
            )

        columns = []
        for j in range(p.size):
            increment = np.zeros_like(p)
            h = method.step * max(1.0, abs(p[j]))
            increment[j] = h
            columns.append((shifted(increment) - shifted(-increment)) / (2 * h))
        partials = np.column_stack(columns)
        feedback = np.eye(y.size) - partials[: y.size, width:]
        try:
            condition = _condition(feedback)
            dy = np.linalg.solve(feedback, partials[: y.size, :width])
        except (ValueError, np.linalg.LinAlgError):
            session.note("feedback_sensitivity_failed", matrix=feedback)
            session.stop("sensitivity_unavailable")
        chain = np.vstack([np.eye(width), dy])
        total: FloatArray = partials[y.size :] @ chain
        if not np.all(np.isfinite(total)):
            session.stop("sensitivity_unavailable")
        trial.jacobian = total
        trial.feasible = session.record(
            x,
            y,
            gradient=total[0] / outer_scale,
            local_derivative=(local.dx_dp @ chain) * inner_scale[:, None] / outer_scale,
            response_derivative=dy * session.scales[:, None] / outer_scale,
            sensitivity_condition=condition,
            local_condition=local.condition_number,
            local_multipliers=local.multipliers,
            embedded_design=x[inner],
            sweeps=float(trial.sweeps),
        )
        return total

    # SLSQP uses nonnegative inequality margins. Keep the two signs paired.
    constraints = []
    split = 1 + sum(term.width for term in inequalities)
    if inequalities:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda v: -analyze(v).values.inequalities,
                "jac": lambda v: -jacobian(v)[1:split],
            }
        )
    if equalities:
        constraints.append(
            {
                "type": "eq",
                "fun": lambda v: analyze(v).values.equalities,
                "jac": lambda v: jacobian(v)[split:],
            }
        )
    result = minimize(
        lambda v: analyze(v).values.cost,
        initial_x[outer] / outer_scale,
        jac=lambda v: jacobian(v)[0],
        bounds=Bounds(session.lower[outer] / outer_scale, session.upper[outer] / outer_scale),
        constraints=constraints,
        method="SLSQP",
        options={"maxiter": session.options.max_iterations, "ftol": session.options.step_tolerance},
    )
    session.note("outer", status_code=float(result.status), iterations=float(result.nit))
    jacobian(result.x, final=True)
    if not result.success:
        session.stop("max_iterations" if result.status == 9 else "system_failed")
    if not analyze(result.x).feasible:
        session.stop("verification_failed")
    session.finish()
