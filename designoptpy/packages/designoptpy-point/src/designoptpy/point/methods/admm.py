# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Alternating direction method of multipliers (ADMM) for convex quadratic programs.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Write the objective as ``0.5 * x @ P @ x + q @ x + constant``, with positive semidefinite
``P = 2 * program.quadratic``. Stack the equalities, inequalities and bounded coordinates
as ``lower <= A @ x <= upper``. An equality has coincident limits. ADMM splits the problem
at ``A @ x = z``. The design x carries the objective. The auxiliary vector z carries the
interval restrictions. Only z stays inside its intervals during iteration.

The splitting of Stellato et al. (2020) gives a symmetric Karush-Kuhn-Tucker (KKT) system.
The proximal term with weight sigma keeps the design block positive definite even for
a linear objective. The negative dual block makes the system invertible even with dependent
rows. Each step uses the same dense factors until the penalty rho changes::

    [P + sigma I     A.T   ] [x_tilde] = [sigma x - q]
    [A             -I / rho] [nu     ]   [z - y / rho]

Relax the step toward ``x_tilde`` and ``A @ x_tilde``. Project the relaxed row values plus
``y / rho`` onto the intervals. The projection error times rho gives the new multiplier y.
The primal residual measures disagreement between the two blocks. The dual residual measures
stationarity. Small residuals do not bound solution error on an ill-conditioned problem.

Polishing treats the projected endpoints as equalities and solves that equality-constrained
quadratic program. An incorrect active set or a singular system can defeat polishing.
Only the separate feasibility and duality-gap checks qualify the polished design.
On an inconsistent problem, successive differences of y or x can approach a separating
multiplier or a descent direction (Banjac et al., 2019). Each must pass an independent
check in the original problem. Rounding can prevent a proof.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, QuadraticProgram, solve_quadratic_program
>>> program = QuadraticProgram(np.eye(2), np.array([-4., 0.]), 0., Bounds([0., 0.], [1., 1.]))
>>> result = solve_quadratic_program(program, [0., 0.], method="admm")
>>> result.optimality_certificate.certified
True
>>> np.allclose(result.point, [1., 0.])
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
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
    IterationRecord,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class AdmmOptions(ImmutableArrayRecord):
    """Controls for the alternating direction method of multipliers.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=4000
        Maximum number of splitting steps, at least one.
    rho : float, default=0.1
        Initial penalty for disagreement between the blocks. Finite and positive.
    adaptive_rho : bool, default=True
        Every 25 steps, balance the residuals relative to their limits. Change rho only
        by a factor of five or more to limit the cost of new factorizations.
    sigma : float, default=1e-6
        Proximal weight on the squared design step. Finite and positive.
    relaxation : float, default=1.6
        Step fraction strictly between zero and two. Values above one extrapolate.
    absolute_tolerance : float, default=1e-6
        Absolute part of each residual limit. Finite and positive.
    relative_tolerance : float, default=1e-6
        Relative part of each residual limit. Finite and nonnegative.
    polish : bool, default=True
        Try one equality-constrained solve after both residual tests pass.
        Tradeoff: False saves that solve but checks only the ADMM residual tolerances
        for convergence and gives no optimality certificate.
    tolerance : float, default=1e-10
        Finite positive tolerance for the independent feasibility and polished gap checks.
        The gap limit is this value times the larger of one and the absolute objective
        without its constant.
    retain_history : bool, default=True
        Keep the splitting steps in the result. Polishing is a separate final check.
    history_stride : int, default=1
        Keep the first, the latest and every kth record. At least one.
    history_limit : int | None, default=None
        Maximum recent records to keep, at least one. None sets no limit.
    print_progress : bool, default=False
        Print the residuals and penalty after each completed iteration.
    stop_callback : StopCallback | None, default=None
        Receive every completed iteration before termination checks. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        An option has an unsupported type or lies outside its domain.
    """

    max_iterations: int = 4000
    rho: float = 0.1
    adaptive_rho: bool = True
    sigma: float = 1e-6
    relaxation: float = 1.6
    absolute_tolerance: float = 1e-6
    relative_tolerance: float = 1e-6
    polish: bool = True
    tolerance: float = 1e-10
    retain_history: bool = True
    history_stride: int = 1
    history_limit: int | None = None
    print_progress: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate all controls before a factorization."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        for name in ("rho", "sigma", "absolute_tolerance", "tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(self.relative_tolerance) or self.relative_tolerance < 0:
            raise ValueError("relative_tolerance must be finite and nonnegative.")
        if not 0 < self.relaxation < 2:
            raise ValueError("relaxation must lie strictly between zero and two.")
        for name in ("adaptive_rho", "polish", "retain_history", "print_progress"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AdmmIteration(IterationRecord):
    """One completed splitting step before any polishing.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    rho : float
        Penalty used in this step.
    primal_residual, dual_residual : float
        Infinity norms of ``A @ x - z`` and ``P @ x + q + A.T @ y`` in caller units.
    primal_limit, dual_limit : float
        Absolute tolerance plus relative tolerance times the largest infinity norm
        of the terms in the corresponding residual.
    """

    rho: float
    primal_residual: float
    dual_residual: float
    primal_limit: float
    dual_limit: float


def _norm(vector: FloatArray) -> float:
    """Return the infinity norm, including zero for an absent constraint family."""
    return float(np.max(np.abs(vector), initial=0.0))


def _multipliers(
    y: FloatArray, equalities: int, inequalities: int, bounded: BoolArray
) -> tuple[FloatArray, FloatArray]:
    """Split each signed bound multiplier into upper and lower parts in result order."""
    end = equalities + inequalities
    bounds = np.zeros(bounded.size)
    bounds[bounded] = y[end:]
    inequality = np.r_[y[equalities:end], np.maximum(bounds, 0), np.maximum(-bounds, 0)]
    return inequality, y[:equalities]


def _polish(
    program: QuadraticProgram,
    matrix: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    bounded: BoolArray,
    z: FloatArray,
    tolerance: float,
) -> tuple[FloatArray, FloatArray, QuadraticOptimalityCertificate] | None:
    """Solve the guessed equality problem and accept it only with an independent certificate."""
    active = (z == lower) | (z == upper)
    rows = matrix[active]
    hessian = 2.0 * program.quadratic
    kkt = np.block([[hessian, rows.T], [rows, np.zeros((len(rows), len(rows)))]])
    solution = np.linalg.solve(kkt, np.r_[-program.linear, z[active]])
    if not np.isfinite(solution).all():
        return None
    n = len(program.linear)
    x = solution[:n]
    y = np.zeros_like(z)
    y[active] = solution[n:]
    # A multiplier pointing into the interval contradicts the guessed active set.
    if np.any((y > 0) & (z != upper)) or np.any((y < 0) & (z != lower)):
        return None
    _, rhs, _, target = _constraints(program)
    inequality, equality = _multipliers(y, target.size, rhs.size, bounded)
    certificate = _quadratic_certificate(program, x, inequality, equality, tolerance)
    return (x, y, certificate) if certificate.certified else None


def _solve_admm(
    program: QuadraticProgram, initial_design: FloatArray, options: AdmmOptions
) -> QuadraticProgrammingResult:
    """Run ADMM from a validated start, with one optional polishing subproblem."""
    start_time = perf_counter()
    bounds = program.bounds
    initial = np.clip(initial_design, bounds.lower, bounds.upper)
    inequality, rhs, equality, target = _constraints(program)
    n = initial.size
    # A free coordinate has no projection and must not inflate the primal residual limit.
    bounded = np.isfinite(bounds.lower) | np.isfinite(bounds.upper)
    can_descend_forever = program.linear.any() and (
        np.isneginf(bounds.lower).any() or np.isposinf(bounds.upper).any()
    )
    matrix = np.vstack((equality, inequality, np.eye(n)[bounded]))
    lower = np.r_[target, np.full(rhs.size, -np.inf), bounds.lower[bounded]]
    upper = np.r_[target, rhs, bounds.upper[bounded]]
    with np.errstate(over="ignore", invalid="ignore"):
        hessian = 2.0 * program.quadratic
        initial_value = float(
            initial @ program.quadratic @ initial + program.linear @ initial + program.constant
        )
        initial_rows = matrix @ initial

    x, value = initial, initial_value
    z = np.clip(initial_rows, lower, upper)
    y = np.zeros_like(z)
    rho, sigma, alpha = options.rho, options.sigma, options.relaxation
    factors = None
    history: list[AdmmIteration] = []
    completed = subproblems = 0
    primal = dual = None
    certificate = infeasibility = direction = None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum ADMM iterations reached."

    for iteration in range(1, options.max_iterations + 1):
        subproblems += 1
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if factors is None:
                    kkt = np.block(
                        [
                            [hessian + sigma * np.eye(n), matrix.T],
                            [matrix, -np.eye(len(matrix)) / rho],
                        ]
                    )
                    if not (
                        np.isfinite(kkt).all()
                        and np.isfinite(initial_value)
                        and np.isfinite(initial_rows).all()
                    ):
                        raise FloatingPointError("Nonfinite initial objective, rows or KKT matrix.")
                    factors = bunch_kaufman(kkt)

                # Solve the coupled quadratic step with the current penalty.
                solution = factors.solve(np.r_[sigma * x - program.linear, z - y / rho])
                x_tilde = solution[:n]
                z_tilde = matrix @ x_tilde

                # Relax, project, then keep the signed projection error as the multiplier.
                next_x = (1 - alpha) * x + alpha * x_tilde
                projection_input = (1 - alpha) * z + alpha * z_tilde + y / rho
                next_z = np.clip(projection_input, lower, upper)
                next_y = rho * (projection_input - next_z)
                dx, dy = next_x - x, next_y - y

                # Evaluate both stopping tests on this same candidate in caller units.
                rows = matrix @ next_x
                curvature = hessian @ next_x
                reaction = matrix.T @ next_y
                next_value = float(
                    next_x @ program.quadratic @ next_x + program.linear @ next_x + program.constant
                )
                next_primal = _norm(rows - next_z)
                next_dual = _norm(curvature + program.linear + reaction)
                primal_scale = max(_norm(rows), _norm(next_z))
                dual_scale = max(_norm(curvature), _norm(program.linear), _norm(reaction))
                primal_limit = (
                    options.absolute_tolerance + options.relative_tolerance * primal_scale
                )
                dual_limit = options.absolute_tolerance + options.relative_tolerance * dual_scale
                if not np.isfinite(
                    [next_value, next_primal, next_dual, primal_limit, dual_limit]
                ).all():
                    raise FloatingPointError("Nonfinite ADMM objective, residual or limit.")
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            status, message = OptimizationStatus.NUMERICAL_ERROR, str(error)
            break

        x, y, z, value = next_x, next_y, next_z, next_value
        primal, dual = next_primal, next_dual
        completed = iteration
        if options.print_progress:
            print(f"ADMM {iteration}: primal={primal:g}, dual={dual:g}, rho={rho:g}")
        if options.retain_history or options.stop_callback is not None:
            record = AdmmIteration(
                iteration=iteration,
                point=x,
                objective_value=value,
                rho=rho,
                primal_residual=primal,
                dual_residual=dual,
                primal_limit=primal_limit,
                dual_limit=dual_limit,
            )
            if options.retain_history:
                history.append(record)
                _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status, message = OptimizationStatus.STOPPED, "The stop callback requested a stop."
                break

        # A separating combination must also exclude the clipped starting point.
        de = dy[: target.size]
        di = np.maximum(dy[target.size : target.size + rhs.size], 0)
        with np.errstate(over="ignore", invalid="ignore"):
            separation = de @ (initial_rows[: target.size] - target) + di @ (
                initial_rows[target.size : target.size + rhs.size] - rhs
            )
        if separation > 0:
            infeasibility = _primal_infeasibility(program, di, de)
            if infeasibility is not None:
                status = OptimizationStatus.INFEASIBLE
                message = "The dual difference proves a contradiction in the primal constraints."
                break
        if can_descend_forever:
            direction = _dual_infeasibility(program, dx)
            if direction is not None:
                if _verified_origin(program, x, direction):
                    status = OptimizationStatus.UNBOUNDED
                elif _verified_origin(program, initial, direction):
                    status = OptimizationStatus.UNBOUNDED
                    x, value = initial, initial_value
                    y = np.zeros_like(y)
                    with np.errstate(over="ignore", invalid="ignore"):
                        primal = _norm(initial_rows - np.clip(initial_rows, lower, upper))
                        initial_dual = _norm(hessian @ initial + program.linear)
                        dual = initial_dual if np.isfinite(initial_dual) else None
                else:
                    status = OptimizationStatus.DUAL_INFEASIBLE
                message = (
                    "Verified descent ray from a feasible point."
                    if status is OptimizationStatus.UNBOUNDED
                    else "Verified a descent direction without a verified feasible origin."
                )
                break
        if primal <= primal_limit and dual <= dual_limit:
            status = OptimizationStatus.CONVERGED
            message = "Both ADMM residual tests passed."
            break

        if options.adaptive_rho and iteration % 25 == 0:
            # Balance relative errors. The multipliers are unscaled and survive a rho change.
            with np.errstate(over="ignore", invalid="ignore"):
                ratio = max(primal / primal_limit, 1e-12) / max(dual / dual_limit, 1e-12)
                proposed = float(np.clip(rho * np.sqrt(ratio), 1e-6, 1e6))
            if proposed >= 5 * rho or proposed <= rho / 5:
                rho, factors = proposed, None

    if status is OptimizationStatus.CONVERGED and options.polish:
        subproblems += 1
        message += " Polishing did not certify an optimum."
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                polished = _polish(program, matrix, lower, upper, bounded, z, options.tolerance)
                if polished is not None:
                    next_x, next_y, proof = polished
                    rows = matrix @ next_x
                    next_primal = _norm(rows - np.clip(rows, lower, upper))
                    next_dual = _norm(hessian @ next_x + program.linear + matrix.T @ next_y)
                    next_value = float(
                        next_x @ program.quadratic @ next_x
                        + program.linear @ next_x
                        + program.constant
                    )
                    if np.isfinite([next_primal, next_dual, next_value]).all():
                        x, y, value = next_x, next_y, next_value
                        primal, dual = next_primal, next_dual
                        certificate = proof
                        status = OptimizationStatus.OPTIMAL
                        message = "The polished design passed the feasibility and gap checks."
        except (np.linalg.LinAlgError, FloatingPointError):
            pass

    multipliers, signed = _multipliers(y, target.size, rhs.size, bounded)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = np.r_[inequality @ x - rhs, x - bounds.upper, bounds.lower - x]
        active = np.abs(residual) <= options.tolerance
    return QuadraticProgrammingResult(
        problem=typed_program_to_problem(
            program, initial_design=initial, name="quadratic_program", tolerance=options.tolerance
        ),
        point=x,
        objective_value=value,
        initial_point=initial,
        initial_objective_value=initial_value,
        status=status,
        success=status in (OptimizationStatus.CONVERGED, OptimizationStatus.OPTIMAL),
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(subproblems=subproblems),
        elapsed_seconds=perf_counter() - start_time,
        history=tuple(history),
        feasible=infeasibility is None and _quadratic_feasible(program, x, options.tolerance),
        inequality_multipliers=multipliers,
        equality_multipliers=signed,
        active_inequalities=active,
        primal_residual=primal,
        dual_residual=dual,
        optimality_certificate=certificate,
        infeasibility_certificate=infeasibility,
        dual_infeasibility_ray=direction if status is OptimizationStatus.DUAL_INFEASIBLE else None,
        unbounded_ray=direction if status is OptimizationStatus.UNBOUNDED else None,
    )
