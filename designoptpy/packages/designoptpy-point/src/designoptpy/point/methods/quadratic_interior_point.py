# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Homogeneous primal-dual interior-point method for convex quadratic programs.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Write the objective as ``0.5 * x @ P @ x + q @ x``, omitting its constant.
Thus ``P = 2 * program.quadratic``. Stack the inequalities, finite bounds and
equalities as ``A @ x + s = b``. Each inequality has a nonnegative slack s
and multiplier z. An equality has zero slack and a free multiplier.

The homogeneous embedding of Goulart and Chen (2024) introduces two positive
scalars, tau and kappa. Its equations are::

    P @ x + A.T @ z + q * tau = 0
    A @ x + s - b * tau = 0
    q @ x + b @ z + x @ P @ x / tau + kappa = 0

Multiplying the last equation by tau and substituting the first two gives
``s @ z + tau * kappa = 0``. For positive limiting tau, division by tau
recovers a primal-dual candidate. With vanishing tau, the homogeneous vectors
can instead give a separating multiplier or a direction of decreasing cost.
The perspective term ``x @ P @ x / tau`` gives the correct quadratic gap.
It vanishes for a linear program.

Mehrotra's affine Newton predictor estimates the reduction in the mean
complementarity product. The cube of the predicted ratio sets the centering
weight. The corrector targets equal products and cancels the predictor's
second-order terms. A fraction of the limiting step keeps all products positive.
Both steps reuse the same dense symmetric factorization. Regularization can
perturb directions for dependent constraints or flat objectives. Every final
claim uses the original coefficients and the checks in
:mod:`designoptpy.point.methods._quadratic_evidence`.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, QuadraticProgram, solve_quadratic_program
>>> model = QuadraticProgram(np.eye(1), np.array([-4.0]), 0.0, Bounds([0.0], [1.0]))
>>> run = solve_quadratic_program(model, [0.0], method="interior-point")
>>> run.success and np.allclose(run.point, [1.0])
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point.factorization import bunch_kaufman
from designoptpy.point.methods._quadratic_evidence import (
    QuadraticOptimalityCertificate,
    QuadraticProgrammingResult,
    _dual_infeasibility,
    _primal_infeasibility,
    _quadratic_certificate,
    _quadratic_feasible,
    _verified_origin,
)
from designoptpy.point.problem import _normalize_real_fields
from designoptpy.point.program_models import (
    QuadraticProgram,
    _constraints,
    typed_program_to_problem,
)
from designoptpy.point.results import (
    EvaluationCounts,
    InfeasibilityCertificate,
    IterationRecord,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class QuadraticInteriorPointOptions(ImmutableArrayRecord):
    """Control the homogeneous predictor-corrector method.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=100
        Maximum number of predictor-corrector pairs, at least zero.
    tolerance : float, default=1e-9
        Finite relative tolerance in (0, 1) for the residuals and the final certificate.
    step_fraction : float, default=0.995
        Fraction of the limiting step, from 0.99 to 0.995 inclusive.
    history_stride : int, default=1
        Positive spacing of retained iterations. The first and newest also stay.
    history_limit : int | None, default=None
        Maximum records after thinning, at least zero. None keeps all selected records.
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
    step_fraction: float = 0.995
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
        if not 0.0 < self.tolerance < 1.0:
            raise ValueError("tolerance must be finite and in (0, 1).")
        if not 0.99 <= self.step_fraction <= 0.995:
            raise ValueError("step_fraction must be between 0.99 and 0.995.")
        if not isinstance(self.retain_history, bool) or not isinstance(self.print_progress, bool):
            raise TypeError("retain_history and print_progress must be booleans.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class QuadraticInteriorPointIteration(IterationRecord):
    """One completed predictor-corrector pair in the homogeneous embedding.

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


@dataclass(frozen=True, slots=True)
class _Variables:
    """Primal variable, row multipliers, inequality slacks and embedding scalars."""

    x: FloatArray
    z: FloatArray
    slack: FloatArray
    tau: float
    kappa: float

    def mean_product(self) -> float:
        """Return the average over the positive pairs only."""
        m = self.slack.size
        return float((self.slack @ self.z[:m] + self.tau * self.kappa) / (m + 1))

    def advance(self, step: _Variables, fraction: float) -> tuple[_Variables, float]:
        """Limit the common step by every decreasing positive component."""
        m = self.slack.size
        positive = np.r_[self.slack, self.z[:m], self.tau, self.kappa]
        change = np.r_[step.slack, step.z[:m], step.tau, step.kappa]
        decreasing = change < 0
        with np.errstate(over="ignore"):
            limit = np.min(-positive[decreasing] / change[decreasing], initial=np.inf)
        length = min(1.0, float(fraction * limit))
        return _Variables(
            self.x + length * step.x,
            self.z + length * step.z,
            self.slack + length * step.slack,
            self.tau + length * step.tau,
            self.kappa + length * step.kappa,
        ), length


def _predict_correct(
    hessian: FloatArray,
    linear: FloatArray,
    rows: FloatArray,
    rhs: FloatArray,
    state: _Variables,
    fraction: float,
) -> tuple[_Variables, float, float]:
    """Factor the reduced system once and recover the scalar step by elimination."""
    x, z, slack, tau, kappa = state.x, state.z, state.slack, state.tau, state.kappa
    n, m = x.size, slack.size
    scaled = x / tau
    gradient = hessian @ scaled
    dual = hessian @ x + rows.T @ z + tau * linear
    primal = rows @ x - tau * rhs
    primal[:m] += slack
    gap = linear @ x + rhs @ z + gradient @ x + kappa
    mu = state.mean_product()

    # Eliminate the slack step. Equality rows have no complementarity equation.
    diagonal = np.zeros_like(z)
    diagonal[:m] = slack / z[:m]
    system = np.block([[hessian, rows.T], [rows, -np.diag(diagonal)]])
    if not np.isfinite(system).all():
        raise FloatingPointError("The reduced Newton system is not finite.")
    factors = bunch_kaufman(system)
    if factors.inertia != (n, z.size, 0):
        # Flat directions and dependent equalities can make the Newton matrix singular.
        shift = np.sqrt(np.finfo(float).eps)
        system[np.diag_indices_from(system)] += np.r_[np.full(n, shift), np.full(z.size, -shift)]
        factors = bunch_kaufman(system)
    response = factors.solve(np.r_[-linear, rhs])
    gap_gradient = np.r_[linear + 2.0 * gradient, rhs]
    denominator = gap_gradient @ response - scaled @ gradient - kappa / tau
    if not np.isfinite(denominator) or denominator >= 0.0:
        raise FloatingPointError("The embedding scalar step is singular.")

    def direction(sigma: float, predictor: _Variables | None) -> _Variables:
        """Solve the Newton equations with optional second-order corrections."""
        product = sigma * mu - slack * z[:m]
        scalar_product = sigma * mu - tau * kappa
        residual = -(1.0 - sigma)
        gap_rhs = residual * gap
        if predictor is not None:
            product -= predictor.slack * predictor.z[:m]
            scalar_product -= predictor.tau * predictor.kappa
            # Second-order term of the perspective x.T P x / tau.
            change = predictor.x - scaled * predictor.tau
            gap_rhs -= change @ hessian @ change / tau
        right = residual * np.r_[dual, primal]
        right[n : n + m] -= product / z[:m]
        if not np.isfinite(right).all():
            raise FloatingPointError("The Newton right-hand side is not finite.")
        base = factors.solve(right)
        dtau = (gap_rhs - scalar_product / tau - gap_gradient @ base) / denominator
        step = base + response * dtau
        ds = (product - slack * step[n : n + m]) / z[:m]
        dkappa = (scalar_product - kappa * dtau) / tau
        return _Variables(step[:n], step[n:], ds, float(dtau), float(dkappa))

    affine = direction(0.0, None)
    predicted, _ = state.advance(affine, 1.0)
    sigma = float(np.clip(predicted.mean_product() / mu, 0.0, 1.0) ** 3)
    combined = direction(sigma, affine)
    updated, length = state.advance(combined, fraction)
    positive = np.r_[updated.z[:m], updated.slack, updated.tau, updated.kappa]
    if not np.isfinite(positive).all() or np.any(positive <= 0.0) or length <= 0.0:
        raise FloatingPointError("The interior-point step lost positivity.")
    return updated, sigma, length


def _solve_interior_point(
    program: QuadraticProgram, initial_design: FloatArray, options: QuadraticInteriorPointOptions
) -> QuadraticProgrammingResult:
    """Solve the embedding and qualify every claim on the supplied program."""
    started = perf_counter()
    matrix, target, equality, equality_rhs = _constraints(program)
    bounds = program.bounds
    n = bounds.dimension
    start = np.clip(initial_design, bounds.lower, bounds.upper)
    identity = np.eye(n)
    inequalities = np.vstack((matrix, identity, -identity))
    limits = np.r_[target, bounds.upper, -bounds.lower]
    finite = np.isfinite(limits)
    m = int(finite.sum())
    rows = np.vstack((inequalities[finite], equality))
    rhs = np.r_[limits[finite], equality_rhs]

    # Normalize each row and the objective independently. A recovered multiplier
    # must undo both scalings before the original gradient balance is checked.
    row_scale = np.maximum(np.max(np.abs(rows), axis=1), np.abs(rhs))
    row_scale[row_scale == 0.0] = 1.0
    rows = rows / row_scale[:, None]
    rhs = rhs / row_scale
    cost_scale = (
        max(float(np.max(np.abs(program.quadratic))), float(np.max(np.abs(program.linear)))) or 1.0
    )
    hessian = 2.0 * (program.quadratic / cost_scale)
    linear = program.linear / cost_scale
    with np.errstate(over="ignore", invalid="ignore"):
        initial_cost = float(
            start @ program.quadratic @ start + program.linear @ start + program.constant
        )
        initial_slack = np.maximum(1.0, rhs[:m] - rows[:m] @ start)
    state = _Variables(
        start, np.r_[np.ones(m), np.zeros(equality_rhs.size)], initial_slack, 1.0, 1.0
    )
    history: list[IterationRecord] = []
    point, objective = start, initial_cost
    inequality = np.zeros_like(limits)
    signed = np.zeros_like(equality_rhs)
    primal: float | None = None
    dual: float | None = None
    certificate: QuadraticOptimalityCertificate | None = None
    contradiction: InfeasibilityCertificate | None = None
    ray: FloatArray | None = None
    status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum iterations reached."
    completed = attempts = 0

    for iteration in range(1, options.max_iterations + 1):
        attempts += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                updated, sigma, length = _predict_correct(
                    hessian, linear, rows, rhs, state, options.step_fraction
                )
                candidate = updated.x / updated.tau
                weights = updated.z / updated.tau * cost_scale / row_scale
                positive = np.zeros_like(limits)
                positive[finite] = weights[:m]
                residual = inequalities @ candidate - limits
                error = equality @ candidate - equality_rhs
                gradient = 2.0 * (program.quadratic @ candidate) + program.linear
                balance = gradient + inequalities.T @ positive + equality.T @ weights[m:]
                cost = float(
                    candidate @ program.quadratic @ candidate
                    + program.linear @ candidate
                    + program.constant
                )
                dual_size = (
                    np.abs(gradient)
                    + np.abs(inequalities).T @ positive
                    + np.abs(equality).T @ np.abs(weights[m:])
                )
                if not np.isfinite(
                    np.r_[candidate, weights, residual[finite], error, balance, dual_size, cost]
                ).all():
                    raise FloatingPointError("The recovered solution is not finite.")
        except (FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError) as failure:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = f"The homogeneous predictor-corrector step failed. {failure}"
            break

        state, point, objective = updated, candidate, cost
        inequality, signed = positive, weights[m:]
        primal = float(max(np.max(residual, initial=0.0), np.max(np.abs(error), initial=0.0)))
        dual = float(np.max(np.abs(balance)))
        completed = iteration
        if options.print_progress:
            print(
                f"interior-point iteration {iteration}: primal={primal:.6g}, dual={dual:.6g}, "
                f"tau={state.tau:.6g}, kappa={state.kappa:.6g}"
            )
        if options.retain_history or options.stop_callback is not None:
            record = QuadraticInteriorPointIteration(
                iteration=iteration,
                point=point,
                objective_value=objective,
                primal_residual=primal,
                dual_residual=dual,
                tau=state.tau,
                kappa=state.kappa,
                complementarity=state.mean_product(),
                centering=sigma,
                step_length=length,
            )
            if options.retain_history:
                history.append(record)
                _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status, message = OptimizationStatus.STOPPED, "The stop callback requested a stop."
                break

        # A small embedding residual only identifies a candidate. The original
        # program must supply the certificate, independently of the step equations.
        optimal_candidate = state.kappa <= state.tau and dual <= options.tolerance * max(
            cost_scale, float(np.max(dual_size))
        )
        ray_candidate = state.tau <= options.tolerance * state.kappa
        # A verified contradiction rules out even a point within the feasibility tolerance.
        if optimal_candidate or ray_candidate:
            contradiction = _primal_infeasibility(
                program,
                state.z[: matrix.shape[0]] / row_scale[: matrix.shape[0]],
                state.z[m:] / row_scale[m:],
            )
            if contradiction is not None:
                status = OptimizationStatus.INFEASIBLE
                message = "A verified combination of the constraints contradicts the bounds."
                break
        if optimal_candidate:
            check = _quadratic_certificate(program, point, inequality, signed, options.tolerance)
            if check.certified:
                certificate = check
                status = OptimizationStatus.OPTIMAL
                message = "Primal feasibility and the quadratic duality gap passed."
                break
        if ray_candidate:
            ray = _dual_infeasibility(program, state.x)
            if ray is not None:
                if _verified_origin(program, point, ray):
                    status = OptimizationStatus.UNBOUNDED
                elif _verified_origin(program, start, ray):
                    point, objective = start, initial_cost
                    inequality, signed = np.zeros_like(limits), np.zeros_like(equality_rhs)
                    with np.errstate(over="ignore", invalid="ignore"):
                        primal = float(
                            max(
                                np.max(inequalities @ start - limits, initial=0.0),
                                np.max(np.abs(equality @ start - equality_rhs), initial=0.0),
                            )
                        )
                        norm = float(
                            np.max(np.abs(2.0 * (program.quadratic @ start) + program.linear))
                        )
                        dual = norm if np.isfinite(norm) else None
                    status = OptimizationStatus.UNBOUNDED
                else:
                    status = OptimizationStatus.DUAL_INFEASIBLE
                message = (
                    "A verified ray from the returned feasible point decreases cost without bound."
                    if status is OptimizationStatus.UNBOUNDED
                    else "A ray proves dual infeasibility. No feasible origin was verified."
                )
                break

    with np.errstate(over="ignore", invalid="ignore"):
        active = np.isfinite(limits) & (
            np.abs(inequalities @ point - limits)
            <= options.tolerance * (1.0 + np.abs(limits) + np.abs(inequalities) @ np.abs(point))
        )
    return QuadraticProgrammingResult(
        problem=typed_program_to_problem(
            program, name="quadratic_program", initial_design=start, tolerance=options.tolerance
        ),
        point=point,
        objective_value=objective,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(subproblems=attempts),
        history=tuple(history),
        initial_point=start,
        initial_objective_value=initial_cost,
        elapsed_seconds=perf_counter() - started,
        feasible=contradiction is None and _quadratic_feasible(program, point, options.tolerance),
        inequality_multipliers=inequality,
        equality_multipliers=signed,
        active_inequalities=active,
        optimality_certificate=certificate,
        primal_residual=primal,
        dual_residual=dual,
        infeasibility_certificate=contradiction,
        unbounded_ray=ray if status is OptimizationStatus.UNBOUNDED else None,
        dual_infeasibility_ray=ray if status is OptimizationStatus.DUAL_INFEASIBLE else None,
    )
