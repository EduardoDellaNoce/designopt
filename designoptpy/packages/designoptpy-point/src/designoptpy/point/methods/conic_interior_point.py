# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Homogeneous primal-dual interior-point method for conic programs.

Minimize c @ x under A @ x = b and G @ x + s = h. The slack s belongs to a
product of self-dual cones. Thus its multiplier z belongs to the same cone.
The equality multiplier y is free. Bounds can use nonnegative slack entries.
The homogeneous self-dual embedding adds two positive scalars tau and kappa::

    A.T @ y + G.T @ z + c * tau = 0
    A @ x - b * tau = 0
    G @ x + s - h * tau = 0
    c @ x + b @ y + h @ z + kappa = 0

Substitution gives s @ z + tau * kappa = 0 at a solution. Positive limiting
tau permits division by tau to recover a primal-dual solution. Vanishing tau
can expose a separating multiplier or a direction of decreasing cost.

Nesterov-Todd scaling maps each slack and multiplier pair to a common point.
The scaled complementarity equation fixes the sum of their Newton steps.
Eliminating the slack step leaves a symmetric system for the design and
multipliers at fixed tau. A second right-hand side gives their response to
a change of tau. The last equation then determines that change. Mehrotra's
affine predictor estimates the remaining mean complementarity. The cube of
its predicted ratio sets the centering weight. The corrector also cancels
the predictor's second-order product. A common step keeps every block interior.

Strict feasibility of both programs suffices for an attained zero gap.
Weak infeasibility means the constraints have no solution but admit arbitrarily
small violations. It need not supply a separating multiplier. A positive
duality gap or loss of interiority can also prevent certification. The dense
solver screens candidates in double precision. It recovers primal and dual
witnesses on the original equalities by rational elimination. It can try a
least-squares correction on tight cone faces before repeating this check.
Only witnesses that pass every equation and cone give objective bounds.
The numerical screening requires finite products and sums. A nearly singular
system can leave a claim unverified.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.program_models import ConicProgram, SecondOrderCone
>>> program = ConicProgram(
...     np.ones(1), np.empty((0, 1)), np.empty(0),
...     np.array([[-1.], [0.], [0.]]), np.array([0., 3., 4.]), (SecondOrderCone(3),),
... )
>>> result = solve_conic_program(program)
>>> result.success and np.allclose(result.point, [5.0])
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point.factorization import bunch_kaufman
from designoptpy.point.methods._conic_evidence import (
    ConicInfeasibilityCertificate,
    _Candidate,
    _check,
    _descent_ray,
    _origin,
    _separation,
    _verify_optimality,
    _violations,
)
from designoptpy.point.methods._conic_scaling import (
    _blocks,
    _corrected_sum,
    _identity,
    _limiting_slope,
    _scaling,
)
from designoptpy.point.problem import (
    Bounds,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    _normalize_real_fields,
    as_points,
)
from designoptpy.point.program_models import ConicProgram, NonnegativeCone
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class ConicInteriorPointOptions(ImmutableArrayRecord):
    """Control the homogeneous conic predictor-corrector method.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=100
        Maximum predictor-corrector pairs, at least zero.
    tolerance : float, default=1e-9
        Finite relative tolerance in (0, 1) for screening and the certified gap.
        Each equality and nonnegative entry uses its largest absolute coefficient
        including the right side. Coupled cones use one such scale per block.
        Each dual balance uses the smaller of the sum of absolute terms and
        the largest absolute cost. The gap and complementarity use
        the larger of that largest cost and the absolute objective. Zero scales
        become one. The final witness checks use no feasibility tolerance.
    step_fraction : float, default=0.99
        Fraction in (0, 1) of the distance to the cone boundary, capped at a full step.
    history_stride : int, default=1
        Positive spacing of retained iterations. The first and newest also stay.
    history_limit : int | None, default=None
        Maximum retained records after thinning, at least zero. None keeps all selected records.
    retain_history : bool, default=True
        False discards the records after each callback.
    print_progress : bool, default=False
        True prints the residuals and embedding scalars after each step.
    stop_callback : StopCallback | None, default=None
        Receives each completed iteration before termination checks, even without history.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or lies outside its domain.
    """

    max_iterations: int = 100
    tolerance: float = 1e-9
    step_fraction: float = 0.99
    history_stride: int = 1
    history_limit: int | None = None
    retain_history: bool = True
    print_progress: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check numerical fields, retention settings and the optional callback."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("tolerance", "step_fraction"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be finite and in (0, 1).")
        if not isinstance(self.retain_history, bool) or not isinstance(self.print_progress, bool):
            raise TypeError("retain_history and print_progress must be booleans.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConicInteriorPointIteration(IterationRecord):
    """One completed predictor-corrector pair in the conic embedding.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    primal_residual, dual_residual : float
        Largest constraint violation and absolute stationarity residual in caller units.
    tau, kappa : float
        Positive solution scale and its complementary scalar after the step.
    complementarity : float
        Mean slack-multiplier product, including tau times kappa, in embedding units.
    centering : float
        Weight in [0, 1] determined by the affine predictor.
    step_length : float
        Fraction of the combined direction taken, in (0, 1].
    """

    primal_residual: float
    dual_residual: float
    tau: float
    kappa: float
    complementarity: float
    centering: float
    step_length: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConicProgrammingResult(OptimizationResult):
    """Solution candidate and evidence from :func:`solve_conic_program`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Only OPTIMAL is a success. It requires verified primal and dual witnesses
    and a closed objective gap within tolerance. The residuals use the rounded
    arrays and original coefficients. A numerical failure gives NUMERICAL_ERROR
    without a certificate. The counts record one subproblem per attempted pair.

    Attributes
    ----------
    point : FloatArray
        Rounded primal witness when feasible, shape (n,). Otherwise the last candidate.
    objective_value : float
        For OPTIMAL, the primal witness cost rounded upward. Otherwise the
        cost of the reported point.
    feasible : bool
        The solver verified a point on the original equalities and in the cones.
        The check can reject a boundary point when the packed matrix cannot
        certify its eigenvalue signs.
    slack_values : FloatArray
        Values h - G @ point in cone order, shape (k,).
    cone_multipliers, equality_multipliers : FloatArray
        Rounded dual witnesses z and y for OPTIMAL, shapes (k,) and (m,).
        Otherwise multiplier estimates.
    primal_residual : float
        Largest equality error or cone violation in caller units. A matrix
        violation is the magnitude of the most negative eigenvalue. Positive
        infinity means the initial residual was outside the supported range.
    dual_residual : float
        Largest absolute entry of c + A.T @ y + G.T @ z.
    dual_lower_bound, duality_gap : float | None
        Dual witness cost -(b @ y + h @ z) rounded downward and the difference
        between the objective bounds rounded upward. None without a verified gap.
    infeasibility_certificate : ConicInfeasibilityCertificate | None
        Separating multipliers for INFEASIBLE.
    unbounded_ray : FloatArray | None
        Verified descent direction from the returned feasible point, shape (n,),
        for UNBOUNDED.
    dual_infeasibility_ray : FloatArray | None
        Verified descent direction, shape (n,), for DUAL_INFEASIBLE. No feasible
        origin was verified, so the direction alone cannot prove unboundedness.
    """

    slack_values: FloatArray
    cone_multipliers: FloatArray
    equality_multipliers: FloatArray
    primal_residual: float
    dual_residual: float
    dual_lower_bound: float | None = None
    duality_gap: float | None = None
    infeasibility_certificate: ConicInfeasibilityCertificate | None = None
    unbounded_ray: FloatArray | None = None
    dual_infeasibility_ray: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class _Variables:
    """Embedding variables. A Newton direction stores slack and dual steps in scaled units."""

    x: FloatArray
    y: FloatArray
    z: FloatArray
    slack: FloatArray
    tau: float
    kappa: float

    def mean_product(self, degree: float) -> float:
        """Average the complementary products including the scalar pair."""
        return float((self.slack @ self.z + self.tau * self.kappa) / degree)


def _predict_correct(
    program: ConicProgram, state: _Variables, degree: float, fraction: float
) -> tuple[_Variables, float, float]:
    """Reuse the scaled symmetric system for the predictor and corrector."""
    x, y, z, s, tau, kappa = state.x, state.y, state.z, state.slack, state.tau, state.kappa
    n, m, k = x.size, y.size, z.size
    mu = state.mean_product(degree)
    scaling = _scaling(program.cones, s, z)
    w = scaling.center
    rows = np.vstack((program.A, scaling.dual.T @ program.G))
    rhs = np.r_[program.b, scaling.dual.T @ program.h]
    dual = program.c * tau + program.A.T @ y + program.G.T @ z
    primal = np.r_[
        program.A @ x - program.b * tau, scaling.dual.T @ (program.G @ x + s - program.h * tau)
    ]
    gap = program.c @ x + program.b @ y + program.h @ z + kappa

    # Only the cone rows have a complementary slack. In scaled units the
    # elimination of that slack gives a negative identity on their diagonal.
    diagonal = np.r_[np.zeros(m), -np.ones(k)]
    system = np.block([[np.zeros((n, n)), rows.T], [rows, np.diag(diagonal)]])
    factors = bunch_kaufman(system)
    shift = 0.0
    if factors.inertia != (n, m + k, 0):
        # Dependent equalities or unconstrained directions can make the system singular.
        shift = np.sqrt(np.finfo(float).eps)
        system[np.diag_indices_from(system)] += np.r_[np.full(n, shift), np.full(m + k, -shift)]
        factors = bunch_kaufman(system)
    response = factors.solve(np.r_[-program.c, rhs])
    gap_gradient = np.r_[program.c, rhs]
    # Substitution of the response equations cancels the cross terms.
    # Summing squares avoids losing the small negative denominator to roundoff.
    cone_response = response[n + m :]
    denominator = -(cone_response @ cone_response + shift * (response @ response) + kappa / tau)
    if not np.isfinite(denominator) or denominator >= 0.0:
        raise FloatingPointError("The embedding scalar step is singular.")

    def direction(sigma: float, predictor: _Variables | None) -> _Variables:
        """Recover the change in tau from the last equation of the embedding."""
        product = sigma * mu - tau * kappa
        total = -w
        if predictor is not None:
            product -= predictor.tau * predictor.kappa
            total = _corrected_sum(program.cones, w, sigma * mu, predictor.slack, predictor.z)
        residual = sigma - 1.0
        right = residual * np.r_[dual, primal]
        right[n + m :] -= total
        base = factors.solve(right)
        dtau = (residual * gap - product / tau - gap_gradient @ base) / denominator
        step = base + response * dtau
        dz = step[n + m :]
        dkappa = (product - kappa * dtau) / tau
        return _Variables(step[:n], step[n : n + m], dz, total - dz, float(dtau), float(dkappa))

    def length(step: _Variables, safety: float) -> float:
        """Use the first boundary reached in either cone or scalar pair."""
        slope = min(
            step.tau / tau,
            step.kappa / kappa,
            _limiting_slope(program.cones, w, step.slack),
            _limiting_slope(program.cones, w, step.z),
        )
        return -safety / slope if slope < -safety else 1.0

    affine = direction(0.0, None)
    alpha = length(affine, 1.0)
    predicted = (w + alpha * affine.slack) @ (w + alpha * affine.z)
    predicted += (tau + alpha * affine.tau) * (kappa + alpha * affine.kappa)
    sigma = float(np.clip(predicted / (degree * mu), 0.0, 1.0) ** 3)
    combined = direction(sigma, affine)
    alpha = length(combined, fraction)
    updated = _Variables(
        x + alpha * combined.x,
        y + alpha * combined.y,
        z + alpha * (scaling.dual @ combined.z),
        s + alpha * (scaling.slack @ combined.slack),
        tau + alpha * combined.tau,
        kappa + alpha * combined.kappa,
    )
    if (
        min(updated.tau, updated.kappa, alpha) <= 0.0
        or not np.all(_violations(program.cones, updated.slack) < 0.0)
        or not np.all(_violations(program.cones, updated.z) < 0.0)
        or not np.isfinite(updated.mean_product(degree))
    ):
        raise FloatingPointError("The conic step lost strict interiority.")
    return updated, sigma, alpha


def _problem(
    program: ConicProgram, normalized: ConicProgram, tolerance: float
) -> OptimizationProblem:
    """Expose the objective and normalized constraints to result plots."""
    n = program.c.size

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate the supplied linear cost at each design."""
        return np.asarray(as_points(points, dimension=n) @ program.c)

    def inequality(points: FloatArray) -> FloatArray:
        """Use one cone margin per coupled block or nonnegative entry."""
        slack = normalized.h - as_points(points, dimension=n) @ normalized.G.T
        return np.asarray([_violations(program.cones, row) for row in slack])

    return OptimizationProblem(
        name="conic_program",
        objective=objective,
        initial_design=np.zeros(n),
        bounds=Bounds(np.full(n, -np.inf), np.full(n, np.inf)),
        linear_constraints=LinearConstraints(
            n, equality_matrix=normalized.A, equality_rhs=normalized.b, tolerance=tolerance
        )
        if program.b.size
        else None,
        constraints=NonlinearConstraints(inequality=inequality, tolerance=tolerance)
        if program.h.size
        else None,
    )


def solve_conic_program(
    program: ConicProgram, *, options: ConicInteriorPointOptions | None = None
) -> ConicProgrammingResult:
    """Minimize a linear cost over equalities and a product of symmetric cones.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The solver starts at zero with identity slacks and cone multipliers.
    Strict primal and dual feasibility suffice for strong duality. Weak
    infeasibility or a nonzero gap can leave the run without a certificate.

    Parameters
    ----------
    program : ConicProgram
        Dense coefficients and cone blocks in slack order.
    options : ConicInteriorPointOptions | None
        None uses the defaults of :class:`ConicInteriorPointOptions`.

    Returns
    -------
    ConicProgrammingResult
        Last recovered candidate or verified ray origin, with termination evidence.

    Raises
    ------
    TypeError
        The program or options have the wrong type.
    """
    started = perf_counter()
    if not isinstance(program, ConicProgram):
        raise TypeError("program must be a ConicProgram.")
    options = ConicInteriorPointOptions() if options is None else options
    if not isinstance(options, ConicInteriorPointOptions):
        raise TypeError("options must be ConicInteriorPointOptions.")
    tolerance = options.tolerance

    # A coupled cone permits a common positive scale. Scaling its rows
    # independently would change the cone and hence the feasible designs.
    equality_scale = np.maximum(np.max(np.abs(program.A), axis=1), np.abs(program.b))
    cone_scale = np.maximum(np.max(np.abs(program.G), axis=1), np.abs(program.h))
    for cone, block in _blocks(program.cones):
        if not isinstance(cone, NonnegativeCone):
            cone_scale[block] = np.max(cone_scale[block])
    cone_scale[cone_scale == 0.0] = 1.0
    equality_scale[equality_scale == 0.0] = 1.0
    cost_scale = float(np.max(np.abs(program.c))) or 1.0
    normalized = ConicProgram(
        program.c / cost_scale,
        program.A / equality_scale[:, None],
        program.b / equality_scale,
        program.G / cone_scale[:, None],
        program.h / cone_scale,
        program.cones,
    )
    start = np.zeros_like(program.c)
    identity = _identity(program.cones)
    degree = float(identity @ identity + 1.0)
    state = _Variables(start, np.zeros_like(program.b), identity, identity, 1.0, 1.0)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            initial = _check(
                program,
                start,
                state.y,
                np.zeros_like(identity),
                equality_scale,
                cone_scale,
                tolerance,
            )
    except (ArithmeticError, np.linalg.LinAlgError, ValueError):
        # A finite h can have a norm or eigenvalue outside the float64 range.
        initial = _Candidate(
            start,
            0.0,
            state.y,
            np.zeros_like(identity),
            program.h,
            np.inf,
            float(np.max(np.abs(program.c))),
            False,
            0.0,
            0.0,
            False,
        )
    candidate = initial
    history: list[IterationRecord] = []
    separation: ConicInfeasibilityCertificate | None = None
    ray: FloatArray | None = None
    status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum iterations reached."
    completed = attempts = 0

    for iteration in range(1, options.max_iterations + 1):
        attempts += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                state, sigma, length = _predict_correct(
                    normalized, state, degree, options.step_fraction
                )
                candidate = _check(
                    program,
                    state.x / state.tau,
                    state.y / state.tau * cost_scale / equality_scale,
                    state.z / state.tau * cost_scale / cone_scale,
                    equality_scale,
                    cone_scale,
                    tolerance,
                )
                solution_scale = state.kappa <= tolerance * state.tau
                if solution_scale and not candidate.near_optimum:
                    # Inactive constraints retain positive multipliers along
                    # the interior path. Test a second candidate without them.
                    cutoff = tolerance * state.tau
                    if not program.c.any():
                        cutoff = np.inf
                    trimmed = _check(
                        program,
                        candidate.point,
                        np.where(np.abs(state.y) <= cutoff, 0.0, candidate.y),
                        np.where(np.abs(state.z) <= cutoff, 0.0, candidate.z),
                        equality_scale,
                        cone_scale,
                        tolerance,
                    )
                    if trimmed.near_optimum:
                        candidate = trimmed
                optimal = False
                if solution_scale and candidate.near_optimum:
                    verified = _verify_optimality(
                        program,
                        normalized,
                        candidate,
                        equality_scale,
                        cone_scale,
                        tolerance,
                    )
                    if verified is not None:
                        candidate = verified
                        optimal = True
        except (ArithmeticError, np.linalg.LinAlgError, ValueError) as failure:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = f"The homogeneous conic step failed. {failure}"
            break

        completed = iteration
        if options.print_progress:
            print(
                f"conic iteration {iteration}: primal={candidate.primal:.6g}, "
                f"dual={candidate.dual:.6g}, tau={state.tau:.6g}, kappa={state.kappa:.6g}"
            )
        if options.retain_history or options.stop_callback is not None:
            record = ConicInteriorPointIteration(
                iteration=iteration,
                point=candidate.point,
                objective_value=candidate.objective,
                primal_residual=candidate.primal,
                dual_residual=candidate.dual,
                tau=state.tau,
                kappa=state.kappa,
                complementarity=state.mean_product(degree),
                centering=sigma,
                step_length=length,
            )
            if options.retain_history:
                history.append(record)
                _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status, message = OptimizationStatus.STOPPED, "The stop callback requested a stop."
                break

        # The embedding supplies candidates only. Qualify every claim on the
        # original coefficients, even after a regularized Newton solve.
        ray_candidate = state.tau <= tolerance * state.kappa
        if optimal or ray_candidate:
            separation = _separation(program, candidate.y, candidate.z)
            if separation is not None:
                status = OptimizationStatus.INFEASIBLE
                message = "Verified separating multipliers contradict primal feasibility."
                break
        if optimal:
            status = OptimizationStatus.OPTIMAL
            message = "Verified primal and dual witnesses close the objective gap."
            break
        if ray_candidate:
            ray = _descent_ray(program, state.x)
            if ray is not None:
                if _origin(program, start):
                    candidate = initial
                    status = OptimizationStatus.UNBOUNDED
                elif _origin(program, candidate.point):
                    status = OptimizationStatus.UNBOUNDED
                else:
                    status = OptimizationStatus.DUAL_INFEASIBLE
                message = (
                    "A verified ray from the returned feasible point decreases cost without bound."
                    if status is OptimizationStatus.UNBOUNDED
                    else "A ray proves dual infeasibility. No feasible origin was verified."
                )
                break

    success = status is OptimizationStatus.OPTIMAL
    feasible = (
        success
        or status is OptimizationStatus.UNBOUNDED
        or (separation is None and candidate.feasible and _origin(program, candidate.point))
    )
    return ConicProgrammingResult(
        problem=_problem(program, normalized, tolerance),
        point=candidate.point,
        objective_value=candidate.objective,
        status=status,
        success=success,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(subproblems=attempts),
        history=tuple(history),
        initial_point=start,
        initial_objective_value=0.0,
        elapsed_seconds=perf_counter() - started,
        feasible=feasible,
        slack_values=candidate.slack,
        cone_multipliers=candidate.z,
        equality_multipliers=candidate.y,
        primal_residual=candidate.primal,
        dual_residual=candidate.dual,
        dual_lower_bound=candidate.lower_bound if success else None,
        duality_gap=candidate.gap if success else None,
        infeasibility_certificate=separation,
        unbounded_ray=ray if status is OptimizationStatus.UNBOUNDED else None,
        dual_infeasibility_ray=ray if status is OptimizationStatus.DUAL_INFEASIBLE else None,
    )
