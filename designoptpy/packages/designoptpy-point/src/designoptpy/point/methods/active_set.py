# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve convex quadratic programs and retain optional active-set iteration records.

The solver accepts quadratic coefficients, affine (linear terms plus a constant) constraints,
bounds, and one initial design. It clips the start to the bounds. It repairs a start that still
violates a constraint with Phase I of the Python dense simplex, within its own
``feasibility_max_iterations`` budget.

The solver returns the candidate, objective, termination evidence, constraint multipliers, and
active inequality mask. A failed repair also returns a result, with the repair status, pivot
count, and simplex result, and ``feasible=False``. Every other result reports ``feasible=True``,
because each accepted step passes a step feasibility guard, unless the final certificate finds a
primal violation. The solver appends upper-bound and lower-bound inequalities after the caller's
inequality rows. If ``save_tableau`` is true, it retains endpoint records rather than simplex
tableaus.

For f(x) = x.T*Q*x + c.T*x + constant, the Hessian is Q + Q.T. The working set contains equalities
and currently active inequalities. Each iteration has these steps:

1. The solver solves the quadratic model in its tangent space. The tangent space contains
   directions that preserve the active constraints.
2. It retains every positive tangent eigenvalue.
3. It checks flat components for a linear descent ray.
4. When the working-set point is stationary, it applies the Karush-Kuhn-Tucker (KKT)
   multiplier-sign test.
5. Otherwise, it moves toward the model minimum until an inactive inequality blocks the step.

KKT conditions combine feasibility, stationarity, complementary slackness, and nonnegative
inequality multipliers. Stationarity balances the objective gradient with constraint gradients
weighted by multipliers. Complementary slackness requires each inequality multiplier times its
unused allowance to vanish.

The solver scales each coordinate by its finite positive bound width, without translation. It
scales each constraint row and its right-hand side by max(|row|, |rhs|). These scalings keep
activity and feasibility unchanged when a caller rescales a row or a coordinate unit.

Stationarity holds when the gradient-balance residual and the Newton correction are small
relative to their own arithmetic terms, plus a rounding floor of ``8 * n * eps`` of the largest
such term. The stationary point then takes its final small Newton correction. An inactive row
blocks the step when its ratio is finite and at most the step, even at the full step. The
multiplier-sign test compares each negative multiplier's contribution with
lagrange_tolerance times the gradient-balance terms. It releases the row with the largest scaled
violation.

Every new point must be finite, and its scaled residuals must stay within
``10 * tolerance * max(1, |b| + |A| @ |x|)``. Otherwise the run stops with NUMERICAL_ERROR at the
last checked point. The solver verifies a claimed optimum with an independent convex primal/dual
gap and returns that evidence as ``optimality_certificate`` (see
:class:`QuadraticOptimalityCertificate`). ``n_iterations`` counts completed steps: an unbounded
ray or a failed direction does not
count. Dense matrix calculations limit this implementation to small or moderate problems.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, QuadraticProgram, solve_quadratic_program
>>> program = QuadraticProgram(quadratic=np.array([[1.0]]), linear=np.array([-2.0]),
...                            constant=0.0, bounds=Bounds([0.0], [2.0]))
>>> result = solve_quadratic_program(program, [0.0])
>>> np.allclose(result.point, [1.0], atol=1e-10)
True
>>> accepted_step = result.history[0]

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import lapack, svd

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import _normalize_real_fields
from designoptpy.point.program_models import (
    QuadraticProgram,
    _constraints,
    _symmetric_part,
    typed_program_to_problem,
)
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationResult,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True, eq=False)
class ActiveSetOptions(ImmutableArrayRecord):
    """Configure a convex quadratic programming (QP) active-set solve.

    Defaults allow 100 iterations and 100 start-repair pivots, with tolerance=1e-10 and
    lagrange_tolerance=1e-10. save_tableau=True retains endpoint records, while
    print_tableau=False disables console diagnostics. The solver requires at least one
    iteration. Scaled feasibility and primal/dual gap checks qualify reported optimality. At a
    stationary point, it releases the active inequality whose negative multiplier makes the
    largest scaled contribution above lagrange_tolerance.

    The primal value is the candidate objective.
    The dual value is a lower bound obtained from multipliers.
    The gap measures their difference.
    Complementary slackness requires each inequality multiplier times its residual to vanish.
    A negative inequality multiplier indicates that releasing the active constraint
    can allow objective improvement.

    Attributes
    ----------
    max_iterations : int
        Maximum number of active-set iterations. A positive integer.
    feasibility_max_iterations : int
        Maximum pivots of the simplex Phase I repair of an infeasible start. A nonnegative
        integer, default 100. The result reports the pivots as ``preparation_iterations``,
        separately from ``n_iterations``.
    tolerance : float
        Positive finite relative tolerance in scaled coordinates. It sets three accuracies. A
        row with scaled residual at least ``-tolerance`` starts active. The stationarity
        residual and Newton correction must be small relative to their arithmetic terms, plus
        a rounding floor that does not depend on this tolerance. The
        final primal/dual gap must be at most ``tolerance * max(1, |objective|)``.
    lagrange_tolerance : float
        Positive finite multiplier-sign tolerance. An active inequality violates the sign test
        when its negative multiplier contribution ``-multiplier * |row_j|`` exceeds
        ``lagrange_tolerance`` times the gradient-balance terms of coordinate j. The test
        compares contributions rather than raw multipliers, so it keeps its meaning when the
        objective or a row is rescaled. Returned multipliers are converted to the caller's
        coefficient units.
    save_tableau : bool
        Whether accepted active-set iterates are retained in the result.
    print_tableau : bool
        Whether active-set diagnostics are printed at each iteration.
    reuse_working_set_svd : bool
        Default False. Each iteration computes one singular value decomposition (SVD) of the
        working-set rows for the tangent basis. False solves for the working-set multipliers with
        a second, least-squares factorization (``numpy.linalg.lstsq``) of the same rows. True
        computes the multipliers from the factors of the first SVD, with the same rank cutoff.
        Both give the minimum-norm least-squares multipliers in exact arithmetic. True saves one
        factorization per iteration, 8 to 18 percent of the solve time in measured random QPs
        with 10 to 60 variables. Tradeoff: the multipliers and steps differ in the last digits,
        so iteration counts and a borderline stationarity, multiplier-sign, or OPTIMAL versus
        NUMERICAL_ERROR decision can change.
    cholesky_tangent_step : bool
        Default False, which always uses the symmetric eigendecomposition of the reduced Hessian.
        True first tries a Cholesky factorization of the reduced Hessian and accepts it only when
        the matrix is clearly positive definite (see :func:`_quadratic_tangent_step`). Both paths
        solve the same reduced Newton system; the eigendecomposition remains the fallback, so flat
        and negative-curvature directions keep their present treatment. For a tangent dimension
        of 40 or more, the Cholesky path costs a small fraction of the eigendecomposition.
        Tradeoff: the step has other rounding, so iteration counts and a borderline OPTIMAL versus
        NUMERICAL_ERROR result can change.
    """

    max_iterations: int = 100
    feasibility_max_iterations: int = 100
    tolerance: float = 1e-10
    lagrange_tolerance: float = 1e-10
    save_tableau: bool = True
    print_tableau: bool = False
    reuse_working_set_svd: bool = False
    cholesky_tangent_step: bool = False

    def __post_init__(self) -> None:
        """Validate iteration limits, scaled tolerances, and diagnostic switches.

        The method requires at least one iteration, a nonnegative repair budget, and positive
        finite tolerances. Separate tolerances distinguish infeasibility and stationarity from a
        constraint that must leave the working set.

        No explicit inputs. The initialized fields are documented on :class:`ActiveSetOptions`.

        Returns
        -------
        None
            The method validates and initializes this ActiveSetOptions instance in place. It returns
            no value.

        Raises
        ------
        TypeError
            If an iteration limit is not an integer, or a diagnostic or factorization switch is
            not Boolean.
        ValueError
            If an iteration limit or either tolerance is invalid.
        """
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=1)
        validate_integer(self.feasibility_max_iterations, "feasibility_max_iterations", minimum=0)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if self.lagrange_tolerance <= 0.0 or not np.isfinite(self.lagrange_tolerance):
            raise ValueError("lagrange_tolerance must be finite and positive.")
        if not isinstance(self.save_tableau, bool) or not isinstance(self.print_tableau, bool):
            raise TypeError("save_tableau and print_tableau must be booleans.")
        if not isinstance(self.reuse_working_set_svd, bool) or not isinstance(
            self.cholesky_tangent_step, bool
        ):
            raise TypeError("reuse_working_set_svd and cholesky_tangent_step must be booleans.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class QuadraticOptimalityCertificate(ImmutableArrayRecord):
    """Final convex optimality evidence of an active-set quadratic programming candidate.

    The solver builds this record when the working-set iteration reaches a stationary point
    whose multipliers pass the sign test. It first checks primal feasibility. It then bounds the
    objective decrease that any feasible design can still reach and compares the candidate
    objective with the resulting lower bound. The difference is the duality gap. The candidate
    is certified when the gap is finite and at most ``tolerance * max(1, |q(x)|)``.

    Theory: the Lagrangian with nonnegative inequality multipliers lies below the objective on
    the feasible set. Its value at the candidate plus the smallest change of
    ``rho @ d + 0.5 * d @ H @ d`` over the box is a lower bound on every feasible objective. Here
    ``rho`` is the Lagrangian gradient. The bound ``m`` of that change is the larger of the box
    support of ``rho`` and the sum of the positive-curvature minimum
    ``-0.5 * sum(c_k**2 / h_k)`` and the box support of the zero-curvature part of ``rho``. The
    gap ``-lambda @ (A @ x - b) - mu @ (E @ x - e) - m`` is a sum of nonnegative terms at a feasible
    design. The solver works in scaled coordinates, but it does not normalize the objective, so
    the gap and the bound are in caller objective units.

    Attributes
    ----------
    primal_feasible : bool
        Whether the candidate passed the primal feasibility check of the certificate.
    minimum_change_bound : float | None
        The bound m, nonpositive; ``-inf`` when the box gives no finite bound. None when the
        primal check failed.
    duality_gap : float | None
        Gap in caller objective units. None when the primal check failed or the gap is not
        finite.
    dual_lower_bound : float | None
        ``objective_value - duality_gap``, a lower bound on every feasible objective in caller
        units with the constant. None with ``duality_gap``.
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
    """Quadratic programming (QP) candidate and its active-set evidence.

    The result stores constraint multipliers in the caller's coefficient units. Inequality fields
    append upper and lower bound rows after the supplied inequalities. These multipliers describe
    first-order stationarity and active constraints at the returned design. Stationarity balances
    the objective gradient with constraint gradients weighted by these multipliers.

    Attributes
    ----------
    inequality_multipliers : FloatArray
        Inequality multipliers for supplied rows, upper bounds, and lower bounds.
    equality_multipliers : FloatArray
        Multipliers for supplied equality rows.
    active_inequalities : BoolArray
        Boolean mask of the supplied and bound inequality rows in the final working set.
    preparation_iterations : int
        Pivots of the simplex Phase I repair of the start; zero when the clipped start was
        already feasible. A failed repair keeps its pivot count here, with ``n_iterations=0``.
    preparation_result : LinearProgrammingResult | None
        The simplex result of the start repair, with its status and pivot history. None only
        when the clipped start was feasible. Its problem is the zero-objective displacement
        problem in scaled units. A failed repair keeps it too, even for a violated constant
        constraint.
    optimality_certificate : QuadraticOptimalityCertificate | None
        Final convex certificate. Present whenever the working-set iteration reached a
        stationary point with valid multiplier signs and the final check ran, whether it
        certified the candidate (OPTIMAL) or rejected it (NUMERICAL_ERROR). None for a failed
        start repair, MAX_ITERATIONS, UNBOUNDED, and a failed step guard or tangent solve.
    """

    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    active_inequalities: BoolArray
    preparation_iterations: int = 0
    preparation_result: LinearProgrammingResult | None = None
    optimality_certificate: QuadraticOptimalityCertificate | None = None


class _FeasibilityError(Exception):
    """Carry quadratic-program repair status, its diagnostic message, and its pivot count.

    The exception distinguishes infeasibility, an exhausted repair budget, and numerical repair
    failure so the caller can return qualified failure evidence. Invalid input shapes remain
    separate validation errors. ``result`` is the repair simplex result.
    """

    def __init__(
        self,
        status: OptimizationStatus,
        message: str,
        iterations: int,
        result: LinearProgrammingResult,
    ) -> None:
        """Capture the termination evidence of a failed feasibility repair.

        Parameters
        ----------
        status : OptimizationStatus
            Repair termination status, which does not certify a solved quadratic program.
        message : str
            Explanation passed to the base exception.
        iterations : int
            Nonnegative number of completed repair pivots.
        result : LinearProgrammingResult
            Linear feasibility-repair result containing the available solver evidence.

        Returns
        -------
        None
            The constructor stores the repair evidence on this exception without performing
            additional solver work.
        """
        self.status = status
        self.iterations = iterations
        self.result = result
        super().__init__(message)


def solve_quadratic_program(
    program: QuadraticProgram,
    initial_design: ArrayLike,
    *,
    options: ActiveSetOptions | None = None,
) -> QuadraticProgrammingResult:
    """Solve a convex quadratic programming (QP) model from one initial design.

    The solver clips the initial point to the bounds and, if it still violates a constraint,
    repairs it with Phase I of the Python dense simplex. It uses the supplied ActiveSetOptions or
    its defaults. It returns a candidate and explicit status even when repair fails. Working-set
    tangent solves preserve active affine (linear terms plus a constant) constraints and stop motion
    at the next inactive blocker. After apparent optimality, verify scaled feasibility and a convex
    primal/dual objective gap.

    The working set contains constraints held at equality during a step. Its tangent directions
    preserve those equalities. The primal value is the candidate objective; the dual value is an
    independently calculated lower bound. A small gap between them supports convex optimality.

    The solver works in scaled coordinates ``y = x / s``, where ``s`` is the finite positive bound
    width of a coordinate and 1 otherwise. There is no translation, so the relative correction
    test is meaningful at every iterate, including the start. Each constraint row and its
    right-hand side are divided by ``max(|row|, |rhs|)`` (finite right-hand sides only). The
    objective is not normalized, so the final gap tolerance uses caller objective units.

    Every new point passes a step guard before the solver accepts it. The point must be finite.
    Each scaled inequality residual ``r`` must satisfy
    ``r <= 10 * tolerance * max(1, |b| + |A| @ |x|)``, and each scaled equality residual must
    satisfy ``|r|`` at most that allowance. The factor 10 leaves room for the rounding of a
    tangent step, which preserves active rows only up to rounding. A failed guard is a numerical
    failure, not an error: the run returns the last checked point with NUMERICAL_ERROR. The guard
    makes ``feasible=True`` a checked fact for every returned iterate.

    Parameters
    ----------
    program : QuadraticProgram
        Convex quadratic coefficients, affine constraints, and variable bounds.
    initial_design : array_like
        One initial design vector or one-row design matrix.
    options : ActiveSetOptions | None
        Iteration and repair budgets, feasibility and multiplier tolerances, and record controls.
        If omitted, the solver uses :class:`ActiveSetOptions` defaults.

    Returns
    -------
    QuadraticProgrammingResult
        Returned design, objective, multipliers, active inequalities, and termination
        evidence. The result includes retained endpoint records when requested. A failed start
        repair returns the clipped start with status INFEASIBLE, MAX_ITERATIONS (repair budget),
        or NUMERICAL_ERROR. It also has ``n_iterations=0``, ``feasible=False``, the repair
        pivots in ``preparation_iterations``, and the repair simplex result in
        ``preparation_result``. Every other result has ``feasible=True`` (OPTIMAL,
        MAX_ITERATIONS, UNBOUNDED, and NUMERICAL_ERROR from a failed step guard or tangent
        solve). The exception is a failed final certificate, which reports its own primal check.
        That check can be False. ``optimality_certificate`` holds the final convex certificate
        whenever it ran: for OPTIMAL, and for the NUMERICAL_ERROR of a rejected certificate.
        It is None for a failed start repair, MAX_ITERATIONS, UNBOUNDED, and a failed step
        guard or tangent solve.

    Raises
    ------
    ValueError
        The initial design has another dimension or is not finite, or coordinate scaling leaves
        the float64 range.
    """

    options = ActiveSetOptions() if options is None else options
    dimension = program.bounds.dimension
    program_inequality, program_inequality_rhs, program_equality, program_equality_rhs = (
        _constraints(program)
    )
    initial = as_float_array(initial_design, name="initial_design").reshape(-1)
    if initial.size != dimension or not np.all(np.isfinite(initial)):
        raise ValueError("initial_design has incompatible dimension.")
    try:
        start, preparation_iterations, preparation_result = _repair_feasible_start(
            program, initial, options
        )
    except _FeasibilityError as error:
        # The clipped start violates a constraint, so the returned design is infeasible.
        candidate = np.clip(initial, program.bounds.lower, program.bounds.upper)
        objective = float(
            candidate @ program.quadratic @ candidate
            + program.linear @ candidate
            + program.constant
        )
        return QuadraticProgrammingResult(
            problem=typed_program_to_problem(
                program,
                name="quadratic_program",
                initial_design=candidate,
                tolerance=options.tolerance,
            ),
            point=candidate,
            objective_value=objective,
            initial_point=candidate,
            initial_objective_value=objective,
            status=error.status,
            success=False,
            message=str(error),
            n_iterations=0,
            counts=EvaluationCounts(),
            history=(),
            feasible=False,
            inequality_multipliers=np.zeros(program_inequality.shape[0] + 2 * dimension),
            equality_multipliers=np.zeros(program_equality.shape[0]),
            active_inequalities=np.zeros(program_inequality.shape[0] + 2 * dimension, dtype=bool),
            preparation_iterations=error.iterations,
            preparation_result=error.result,
        )
    inequality_matrix = np.vstack(
        (
            program_inequality,
            np.eye(dimension),
            -np.eye(dimension),
        )
    )
    inequality_rhs = np.concatenate(
        (program_inequality_rhs, program.bounds.upper, -program.bounds.lower)
    )
    # Scale coordinates without translation: y = x / coordinate_scale.
    widths = program.bounds.width
    coordinate_scale = np.where(np.isfinite(widths) & (widths > 0.0), widths, 1.0)
    inequality_matrix = inequality_matrix * coordinate_scale
    equality_matrix = program_equality * coordinate_scale
    hessian = coordinate_scale[:, None] * (program.quadratic + program.quadratic.T)
    hessian = hessian * coordinate_scale[None, :]
    linear = coordinate_scale * program.linear
    if not (
        np.all(np.isfinite(inequality_matrix))
        and np.all(np.isfinite(equality_matrix))
        and np.all(np.isfinite(hessian))
        and np.all(np.isfinite(linear))
    ):
        raise ValueError("quadratic program coordinate scaling exceeds finite precision.")
    # Scale each row and its right-hand side by max(|row|, |rhs|). An infinite bound row
    # keeps its row scale; its residual stays -inf, so it never becomes active.
    finite_rhs = np.where(np.isfinite(inequality_rhs), np.abs(inequality_rhs), 0.0)
    inequality_scale = np.maximum(np.max(np.abs(inequality_matrix), axis=1), finite_rhs)
    inequality_scale[inequality_scale == 0.0] = 1.0
    equality_scale = (
        np.maximum(np.max(np.abs(equality_matrix), axis=1), np.abs(program_equality_rhs))
        if equality_matrix.shape[0]
        else np.empty(0)
    )
    equality_scale[equality_scale == 0.0] = 1.0
    inequality_matrix = inequality_matrix / inequality_scale[:, None]
    inequality_rhs = inequality_rhs / inequality_scale
    equality_matrix = equality_matrix / equality_scale[:, None]
    equality_rhs = program_equality_rhs / equality_scale
    lower = program.bounds.lower / coordinate_scale
    upper = program.bounds.upper / coordinate_scale
    current = start / coordinate_scale
    with np.errstate(invalid="ignore"):
        active = inequality_matrix @ current - inequality_rhs >= -options.tolerance
    history: list[IterationRecord] = []
    equality_multipliers = np.zeros(equality_matrix.shape[0])
    inequality_multipliers = np.zeros(inequality_matrix.shape[0])
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    # An iteration counts when it completes its step; an unbounded or failed direction does not.
    completed_iterations = 0
    # Magnitudes of the fixed program data, for the relative KKT tests and the step guard.
    absolute_hessian = np.abs(hessian)
    absolute_linear = np.abs(linear)
    hessian_diagonal = np.diag(hessian)
    absolute_inequality_matrix = np.abs(inequality_matrix)
    absolute_inequality_rhs = np.abs(inequality_rhs)
    absolute_equality_matrix = np.abs(equality_matrix)
    absolute_equality_rhs = np.abs(equality_rhs)
    for iteration in range(1, options.max_iterations + 1):
        # The working set of the current point; a rejected step restores it.
        current_active = active.copy()
        active_matrix = inequality_matrix[active]
        constraints = np.vstack((equality_matrix, active_matrix))
        gradient = hessian @ current + linear
        try:
            direction, multipliers, null_descent = _quadratic_tangent_step(
                hessian,
                gradient,
                constraints,
                reuse_working_set_svd=options.reuse_working_set_svd,
                cholesky_tangent_step=options.cholesky_tangent_step,
            )
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = str(error)
            break
        equality_count = equality_matrix.shape[0]
        equality_multipliers = multipliers[:equality_count]
        inequality_multipliers[:] = 0.0
        inequality_multipliers[active] = multipliers[equality_count:]
        step_size = np.inf if null_descent else 1.0
        # A flat descent ray is never stationary. Otherwise both KKT tests compare with the
        # arithmetic terms of the stationarity residual.
        stationary = False
        if not null_descent:
            residual_scale = (
                absolute_hessian @ np.abs(current)
                + absolute_linear
                + np.abs(constraints.T) @ np.abs(multipliers)
            )
            stationary = _satisfies_stationarity(
                gradient,
                direction,
                constraints,
                multipliers,
                np.abs(current),
                residual_scale,
                hessian_diagonal,
                options.tolerance,
            )
        if stationary:
            # Release the active inequality with the largest scaled negative-multiplier
            # contribution. Scaled contributions compare effects on stationarity, not raw sizes.
            release = _multiplier_sign_violation(
                constraints,
                multipliers,
                residual_scale,
                equality_count,
                options.lagrange_tolerance,
            )
            if release is not None:
                active[int(np.flatnonzero(active)[release])] = False
                step_size = 0.0
                next_point = current.copy()
            else:
                # Accept the stationary point with its final small Newton correction.
                status = OptimizationStatus.OPTIMAL
                message = "Karush--Kuhn--Tucker conditions are satisfied."
                next_point = current + direction
        else:
            inactive = ~active
            denominator = inequality_matrix[inactive] @ direction
            residual = inequality_rhs[inactive] - inequality_matrix[inactive] @ current
            ratios = np.full(denominator.shape, np.inf)
            blocking = denominator > 0.0
            ratios[blocking] = residual[blocking] / denominator[blocking]
            # The earliest finite blocker enters, also when it blocks exactly at the full step.
            local_index = int(np.argmin(ratios)) if ratios.size else -1
            if (
                local_index >= 0
                and np.isfinite(ratios[local_index])
                and (ratios[local_index] <= step_size)
            ):
                step_size = max(0.0, float(ratios[local_index]))
                inactive_indices = np.flatnonzero(inactive)
                active[int(inactive_indices[local_index])] = True
            if not np.isfinite(step_size):
                status = OptimizationStatus.UNBOUNDED
                message = "A feasible Hessian-null-space descent ray is unbounded."
                break
            next_point = current + step_size * direction
        # Step guard: the new point must be finite, and its scaled
        # residuals must stay within 10 * tolerance * max(1, |b| + |A| @ |x|). A failed guard
        # keeps the last checked point and stops with a numerical failure.
        step_failed = not np.all(np.isfinite(next_point))
        if not step_failed:
            inequality_residual = inequality_matrix @ next_point - inequality_rhs
            inequality_allowance = (
                10.0
                * options.tolerance
                * np.maximum(
                    1.0, absolute_inequality_rhs + absolute_inequality_matrix @ np.abs(next_point)
                )
            )
            equality_residual = equality_matrix @ next_point - equality_rhs
            equality_allowance = (
                10.0
                * options.tolerance
                * np.maximum(
                    1.0, absolute_equality_rhs + absolute_equality_matrix @ np.abs(next_point)
                )
            )
            step_failed = bool(
                np.any(inequality_residual > inequality_allowance)
                or np.any(np.abs(equality_residual) > equality_allowance)
            )
        if step_failed:
            active = current_active
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The computed step violates finite-state or primal-feasibility requirements."
            break
        next_design = coordinate_scale * next_point
        # Only the retained record and the printed line read the iterate objective.
        if options.save_tableau or options.print_tableau:
            objective = float(
                next_design @ program.quadratic @ next_design
                + program.linear @ next_design
                + program.constant
            )
        if options.save_tableau:
            history.append(
                IterationRecord(
                    iteration=iteration,
                    point=next_design.copy(),
                    objective_value=objective,
                )
            )
        if options.print_tableau:
            active_indices = np.flatnonzero(active).tolist()
            print(
                f"active-set iteration {iteration}: objective={objective:.12g}, "
                f"active={active_indices}"
            )
        current = next_point
        completed_iterations = iteration
        if status is OptimizationStatus.OPTIMAL:
            break
    # Every iterate kept here passed the start check or the step guard, so it is feasible. A
    # failed final certificate reports its own primal check instead.
    feasible = True
    certificate: QuadraticOptimalityCertificate | None = None
    if status is OptimizationStatus.OPTIMAL:
        failure = _quadratic_feasibility_message(
            current,
            lower,
            upper,
            inequality_matrix,
            inequality_rhs,
            equality_matrix,
            equality_rhs,
            options.tolerance,
        )
        feasible = failure is None
        if failure is not None:
            certificate = QuadraticOptimalityCertificate(
                primal_feasible=False,
                minimum_change_bound=None,
                duality_gap=None,
                dual_lower_bound=None,
                certified=False,
            )
        else:
            failure, certificate = _quadratic_optimality_message(
                hessian,
                linear,
                current,
                lower,
                upper,
                inequality_matrix,
                inequality_rhs,
                equality_matrix,
                equality_rhs,
                inequality_multipliers,
                equality_multipliers,
                options.tolerance,
            )
        if failure is not None:
            status, message = OptimizationStatus.NUMERICAL_ERROR, failure
    current_design = coordinate_scale * current
    final_objective_value = float(
        current_design @ program.quadratic @ current_design
        + program.linear @ current_design
        + program.constant
    )
    if certificate is not None and certificate.duality_gap is not None:
        # The objective is not normalized, so the gap is in caller units; the bound adds back
        # the constant through the caller objective value.
        certificate = replace(
            certificate, dual_lower_bound=final_objective_value - certificate.duality_gap
        )

    problem = typed_program_to_problem(
        program, name="quadratic_program", initial_design=start, tolerance=options.tolerance
    )
    # A scaled multiplier weights the scaled row a / r; the caller row a needs weight 1 / r.
    return QuadraticProgrammingResult(
        problem=problem,
        point=current_design.copy(),
        objective_value=final_objective_value,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=completed_iterations,
        counts=EvaluationCounts(),
        initial_point=start.copy(),
        initial_objective_value=float(
            start @ program.quadratic @ start + program.linear @ start + program.constant
        ),
        history=tuple(history),
        feasible=feasible,
        inequality_multipliers=inequality_multipliers / inequality_scale,
        equality_multipliers=equality_multipliers / equality_scale,
        active_inequalities=active.copy(),
        preparation_iterations=preparation_iterations,
        preparation_result=preparation_result,
        optimality_certificate=certificate,
    )


def _quadratic_tangent_step(
    hessian: FloatArray,
    gradient: FloatArray,
    constraints: FloatArray,
    *,
    reuse_working_set_svd: bool = False,
    cholesky_tangent_step: bool = False,
) -> tuple[FloatArray, FloatArray, bool]:
    """Return a tangent-space quadratic step, active multipliers, and a flat-descent flag.

    The function uses the null space of constraints to preserve working-set rows. It solves
    every positive reduced-Hessian eigencomponent without a relative eigenvalue cutoff. If a flat
    component has resolved slope, it returns a normalized linear descent ray instead. It
    discounts only dot-product roundoff in that flat projection. It rejects a direction with NaN
    or infinite arithmetic, and recovers multipliers by least squares.

    The constraint null space contains directions that leave active residuals unchanged.
    The reduced Hessian describes curvature along those directions.
    Zero curvature with nonzero slope permits linear descent rather than a finite quadratic minimum.

    A flat slope ``v.T @ T.T @ g`` counts as resolved when its magnitude exceeds the roundoff bound
    ``|v|.T @ (|T|.T @ (8 * n * eps * |g|))``. Here ``T`` is the tangent basis, ``v`` is a flat
    eigenvector, ``g`` is the full gradient, and eps is the float64 machine epsilon. The bound
    uses the full gradient: a rotated tangent can cancel large gradient components normal to the
    active rows. The rounding left by that cancellation is not descent. The user tolerance does not
    enter: a resolved flat slope gives an unbounded or blocked ray, which cannot be optimal within
    any tolerance.

    Working-set factorization. One singular value decomposition (SVD) ``C = U @ S @ W.T`` of the
    working-set rows C gives the tangent basis T: the columns of W beyond the numerical rank r.
    A singular value counts as zero when it is at most ``eps * max(C.shape)`` times the largest
    one, the rule of :func:`scipy.linalg.null_space`. The multipliers are the minimum-norm
    least-squares solution of ``C.T @ multipliers = -(g + H @ direction)``. By default,
    ``numpy.linalg.lstsq`` factors ``C.T`` a second time, with the same cutoff. With
    ``reuse_working_set_svd``, the multipliers come from the factors of the first SVD:
    ``C.T = W @ S.T @ U.T``, so the solution is ``U_r @ ((W_r.T @ balance) / s_r)`` with the
    first r singular triplets. The two forms agree in exact arithmetic; their rounding differs.

    Cholesky fast path. With ``cholesky_tangent_step``, the function first factors the reduced
    Hessian ``R = T.T @ H @ T`` (see :func:`_clearly_positive_definite_solve`). It uses the factor
    only when R is clearly positive definite: then the eigendecomposition would also treat every
    component as positive curvature. The step is ``-T @ z`` with ``R @ z = T.T @ g``, the same
    reduced Newton system as the eigenvalue form. In every other case, the eigendecomposition
    runs, so flat directions and descent rays keep their exact ``eigenvalue > 0`` test.

    Parameters
    ----------
    hessian : FloatArray
        Scaled objective Hessian, shape (n_variables, n_variables).
    gradient : FloatArray
        Objective gradient at the current design, shape (n_variables,).
    constraints : FloatArray
        Working-set constraint rows, shape (n_active, n_variables); zero rows for an empty set.
    reuse_working_set_svd : bool
        True computes the multipliers from the SVD of the tangent basis instead of a second
        least-squares factorization. Default False.
    cholesky_tangent_step : bool
        True tries the certified Cholesky solve before the eigendecomposition. Default False.

    Returns
    -------
    direction : FloatArray
        Finite tangent direction, shape (n_variables,). It minimizes the quadratic model over
        the positive-curvature components, or it is a unit descent ray along flat components.
    multipliers : FloatArray
        Least-squares working-set multipliers, shape (n_active,), that balance
        ``gradient + hessian @ direction``.
    null_descent : bool
        True when ``direction`` is the unit linear descent ray.

    Raises
    ------
    FloatingPointError
        The direction holds NaN or infinity.
    """
    dimension = gradient.size
    if constraints.size:
        left, singular, right_transposed = svd(constraints, full_matrices=True)
        cutoff = np.amax(singular, initial=0.0) * (
            np.finfo(np.float64).eps * max(constraints.shape)
        )
        rank = int(np.sum(singular > cutoff))
        tangent = right_transposed[rank:].T
    else:
        tangent = np.eye(dimension)
    reduced_hessian = tangent.T @ hessian @ tangent
    reduced_hessian = _symmetric_part(reduced_hessian)
    tangent_gradient = tangent.T @ gradient
    reduced_step = (
        _clearly_positive_definite_solve(reduced_hessian, tangent_gradient)
        if cholesky_tangent_step
        else None
    )
    null_descent = False
    if reduced_step is not None:
        # Every reduced eigenvalue is clearly positive, so no component is flat.
        direction = -(tangent @ reduced_step)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(reduced_hessian)
        components = eigenvectors.T @ tangent_gradient
        positive = eigenvalues > 0.0
        flat = ~positive
        # Remove only dot-product rounding error from the flat projection. Scale the full
        # gradient before summing, so the bound cannot overflow. Any remaining slope indicates
        # descent.
        reduced_roundoff = np.abs(tangent).T @ (
            8.0 * dimension * np.finfo(np.float64).eps * np.abs(gradient)
        )
        uncertainty = np.abs(eigenvectors[:, flat]).T @ reduced_roundoff
        null_components = components[flat].copy()
        null_components[np.abs(null_components) <= uncertainty] = 0.0
        null_descent = bool(np.any(null_components != 0.0))
        if null_descent:
            direction = -(tangent @ (eigenvectors[:, flat] @ null_components))
            direction /= np.linalg.norm(direction)
        else:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                direction = -(
                    tangent
                    @ (eigenvectors[:, positive] @ (components[positive] / eigenvalues[positive]))
                )
    if not np.all(np.isfinite(direction)):
        raise FloatingPointError("The quadratic tangent direction exceeds finite precision.")
    if not constraints.size:
        return direction, np.empty(0), null_descent
    balance = -(gradient + hessian @ direction)
    if reuse_working_set_svd:
        multipliers = left[:, :rank] @ ((right_transposed[:rank] @ balance) / singular[:rank])
    else:
        multipliers = np.linalg.lstsq(constraints.T, balance, rcond=None)[0]
    return direction, multipliers, null_descent


def _clearly_positive_definite_solve(
    matrix: FloatArray, right_side: FloatArray
) -> FloatArray | None:
    """Solve ``matrix @ z = right_side`` by Cholesky when the matrix is clearly positive definite.

    The function factors the symmetric matrix as ``U.T @ U`` (LAPACK xPOTRF). It estimates the
    reciprocal condition number in the 1-norm from the factor (LAPACK xPOCON). It returns the
    solution (LAPACK xPOTRS) only when the factorization succeeds and the estimate exceeds
    ``1024 * d * eps`` for dimension d and the float64 machine epsilon eps. Otherwise it returns
    None, and the caller uses the eigendecomposition. Nonfinite input and an empty matrix also
    give None.

    Theory. For a symmetric positive definite matrix, the 1-norm reciprocal condition number is at
    most ``lambda_min / lambda_max``, because ``||A||_1 >= lambda_max`` and
    ``||A^-1||_1 >= 1 / lambda_min``. An accepted matrix therefore has a smallest eigenvalue far
    above the absolute rounding error of a symmetric eigendecomposition, about ``d * eps *
    lambda_max``, so that decomposition would also report every eigenvalue as positive. A
    successful factorization alone is not enough, because large Cholesky pivots do not bound the
    smallest eigenvalue. The condition estimate can exceed the true value, usually by less than a
    factor of three; the factor 1024 leaves room for it.

    Parameters
    ----------
    matrix : FloatArray
        Symmetric matrix, shape (d, d).
    right_side : FloatArray
        Right-hand side, shape (d,).

    Returns
    -------
    FloatArray | None
        Solution z, shape (d,), or None when the matrix is not certified as clearly positive
        definite.
    """
    size = right_side.size
    if size == 0 or not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(right_side))):
        return None
    factor, info = lapack.dpotrf(matrix, lower=False, clean=True)
    if info != 0:
        return None
    one_norm = float(np.max(np.sum(np.abs(matrix), axis=0)))
    reciprocal_condition, info = lapack.dpocon(factor, one_norm)
    if info != 0 or not reciprocal_condition > 1024.0 * size * np.finfo(np.float64).eps:
        return None
    solution, info = lapack.dpotrs(factor, right_side, lower=False)
    if info != 0:
        return None
    result: FloatArray = np.asarray(solution, dtype=np.float64).reshape(-1)
    return result


def _satisfies_stationarity(
    gradient: FloatArray,
    direction: FloatArray,
    constraints: FloatArray,
    multipliers: FloatArray,
    point_magnitude: FloatArray,
    residual_scale: FloatArray,
    hessian_diagonal: FloatArray,
    tolerance: float,
) -> bool:
    """Return True when the working-set point is stationary within relative tolerances.

    The function requires a small gradient-balance residual and a small Newton correction. The
    caller treats a flat descent ray as not stationary without this test. The function checks
    inequality multiplier signs separately.

    The Karush-Kuhn-Tucker (KKT) stationarity residual is ``hessian @ point + linear +
    constraints.T @ multipliers``. Each entry must be at most ``tolerance`` times its arithmetic
    terms ``|hessian| @ |point| + |linear| + |constraints.T| @ |multipliers|``. Each correction
    entry must be at most ``tolerance`` times ``|point_i|``, or times the curvature-scaled terms
    ``residual_scale_i / hessian_ii`` when that diagonal entry is positive.

    Each check also allows a rounding floor of ``8 * n * eps`` times the largest entry of its
    scale vector, for n variables and the float64 machine epsilon eps. The multiplier and tangent
    solves are orthogonal, so their errors are relative to the whole vector. A coordinate with a
    tiny local scale therefore cannot resolve its own terms below that level. Without the floor,
    rounding alone can hold such a coordinate outside the test. Neither check adds a unit floor,
    so both keep their meaning under positive rescaling of the objective and the coordinates.

    Parameters
    ----------
    gradient : FloatArray
        Scaled objective gradient ``hessian @ point + linear`` at the current point, shape
        (n_variables,).
    direction : FloatArray
        Working-set Newton correction, shape (n_variables,).
    constraints : FloatArray
        Equality and active inequality rows, shape (n_active, n_variables).
    multipliers : FloatArray
        Working-set multipliers, shape (n_active,).
    point_magnitude : FloatArray
        ``|point|`` of the current scaled design, shape (n_variables,). The function writes into
        it, so the caller passes a fresh array.
    residual_scale : FloatArray
        Arithmetic terms ``|hessian| @ |point| + |linear| + |constraints.T| @ |multipliers|``,
        shape (n_variables,).
    hessian_diagonal : FloatArray
        Diagonal of the scaled Hessian, shape (n_variables,).
    tolerance : float
        Positive relative tolerance.

    Returns
    -------
    bool
        True when every residual and correction entry is finite and within its tolerance.
    """
    residual = gradient + constraints.T @ multipliers
    coordinate_scale = point_magnitude
    positive = hessian_diagonal > 0.0
    with np.errstate(over="ignore", under="ignore"):
        coordinate_scale[positive] = np.maximum(
            coordinate_scale[positive], residual_scale[positive] / hessian_diagonal[positive]
        )
    if not (
        np.all(np.isfinite(residual))
        and np.all(np.isfinite(residual_scale))
        and np.all(np.isfinite(coordinate_scale))
    ):
        return False
    # The orthogonal solves have errors relative to the whole vector, so a tiny local scale cannot
    # resolve its own terms below this rounding floor.
    roundoff = 8.0 * gradient.size * np.finfo(np.float64).eps
    return bool(
        np.all(np.abs(residual) <= tolerance * residual_scale + roundoff * np.max(residual_scale))
        and np.all(
            np.abs(direction) <= tolerance * coordinate_scale + roundoff * np.max(coordinate_scale)
        )
    )


def _multiplier_sign_violation(
    constraints: FloatArray,
    multipliers: FloatArray,
    scale: FloatArray,
    equality_count: int,
    tolerance: float,
) -> int | None:
    """Return the active inequality with the largest scaled multiplier-sign violation, or None.

    Dual feasibility requires a nonnegative multiplier for each active ``a @ x <= b`` row;
    equality multipliers can have either sign and are excluded. Consider active
    inequality k and coordinate j. The negative-multiplier contribution
    ``max(0, -multiplier_k) * |row_kj|`` is a violation when it exceeds ``tolerance`` times the
    gradient-balance terms ``|hessian| @ |point| + |linear| + |constraints.T| @ |multipliers|`` of
    coordinate j. The severity of a row is its largest contribution divided by those terms.
    Comparing contributions rather than raw multipliers keeps the test unchanged under positive
    rescaling of the objective and of individual rows.

    Parameters
    ----------
    constraints : FloatArray
        Equality rows followed by active inequality rows, shape (n_active, n_variables).
    multipliers : FloatArray
        Working-set multipliers in the same order, shape (n_active,).
    scale : FloatArray
        Gradient-balance terms ``|hessian| @ |point| + |linear| + |constraints.T| @
        |multipliers|`` of each coordinate, shape (n_variables,); the stationarity test uses
        the same vector.
    equality_count : int
        Number of leading equality rows.
    tolerance : float
        Positive multiplier-sign tolerance (``lagrange_tolerance``).

    Returns
    -------
    int | None
        Position of the row to release among the active inequality rows, or None when every
        active inequality multiplier passes.
    """
    rows = constraints[equality_count:]
    contribution = np.maximum(0.0, -multipliers[equality_count:])[:, None] * np.abs(rows)
    if not np.any(contribution > tolerance * scale[None, :]):
        return None
    denominator = np.where(scale == 0.0, np.finfo(np.float64).tiny, scale)
    with np.errstate(over="ignore"):
        severity = np.max(contribution / denominator[None, :], axis=1)
    return int(np.argmax(severity))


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
    """Return a primal feasibility failure message of the final certificate, or None.

    This is the primal part of the final convex certificate. The solver reports its result as
    ``feasible`` after an apparent optimum, so a failed gap alone keeps ``feasible=True``.

    The candidate must be finite. A bound passes within ``tolerance * (1 + abs(bound) + abs(x))``.
    An inequality residual ``a @ x - b`` passes when it is at most ``tolerance * (1 + abs(b) +
    abs(a) @ abs(x))``. An equality residual passes when its absolute value is at most that
    allowance. This is the scaled residual rule of the coefficient solvers: rounding error grows
    with the magnitude of the summed terms.

    Parameters
    ----------
    current : FloatArray
        Candidate design in scaled coordinates, shape (n_variables,).
    lower, upper : FloatArray
        Variable bounds, shape (n_variables,); infinite entries are allowed.
    inequalities, inequality_rhs : FloatArray
        Inequality rows, shape (n_inequalities, n_variables), and right-hand sides.
    equalities, equality_rhs : FloatArray
        Equality rows, shape (n_equalities, n_variables), and right-hand sides.
    tolerance : float
        Nonnegative relative tolerance.

    Returns
    -------
    str | None
        Failure message for a nonfinite candidate or a violated bound or constraint, or None
        when the candidate passes every check.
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
    """Return a final convex gap failure message (None when the gap passes) and its evidence.

    The caller runs :func:`_quadratic_feasibility_message` first, so current is primal feasible
    within the scaled residual rule. The function uses nonnegative inequality multipliers to form a
    convex dual lower bound. It combines box support with positive-curvature and null-space
    bounds for the objective gap. A finite gap within tolerance supports the reported convex
    optimum.

    A dual lower bound lies below every feasible objective.
    The gap compares that bound with the current candidate value.
    Null-space bounds control linear objective changes in directions with zero curvature.

    The objective is ``q(x) = 0.5 * x @ hessian @ x + linear @ x`` with ``inequalities @ x <=
    inequality_rhs``, ``equalities @ x == equality_rhs``, and ``lower <= x <= upper``. The gap
    passes when it is finite and ``abs(gap)`` is at most ``tolerance * max(1, abs(q(x)))``.

    Derivation of the gap. Let ``r = A @ x - b`` and ``e = E @ x - e_rhs`` be the residuals at
    the candidate x. Let ``lambda >= 0`` be the inequality multipliers and ``mu`` the equality
    multipliers. The Lagrangian ``L(z) = q(z) + lambda @ (A @ z - b) + mu @ (E @ z - e_rhs)``
    satisfies ``L(z) <= q(z)`` for every feasible z. This holds because
    ``lambda @ (A @ z - b) <= 0`` and ``E @ z = e_rhs``. Define ``d = z - x``. Then ``A @ z - b = r
    + A @ d``. Define ``g = hessian @ x + linear + A.T @ lambda + E.T @ mu``, the stationarity
    residual. Then

        ``L(z) = q(x) + lambda @ r + mu @ e + g @ d + 0.5 * d @ hessian @ d``.

    Let ``m`` be a lower bound of ``min(g @ d + 0.5 * d @ hessian @ d)`` over the box. Then
    ``m <= 0`` because ``d = 0`` is allowed. Also ``q(x) + lambda @ r + mu @ e + m`` is a lower
    bound of every feasible objective, and the duality gap is

        ``gap = q(x) - lower bound = -lambda @ r - mu @ e - m``.

    For a feasible x, ``-lambda @ r >= 0`` (complementarity) and ``-m >= 0``, so the two main
    terms cannot cancel. A multiplier on an inactive row therefore always enlarges the gap.
    An example is ``min -x`` on [0, 1] at x = 0 with a redundant row ``x <= 1`` and multiplier
    0.5. The gap is ``0.5 + 0.5 = 1``. The bound m is the larger of two values. The first is the
    box support of g. The second is the sum of the positive-curvature minimum
    ``-0.5 * sum(c_k**2 / eigenvalue_k)`` and the box support of the zero-curvature part of g.

    Each entry of g within the Karush-Kuhn-Tucker (KKT) residual tolerance ``tolerance *
    (|hessian| @ |x| + |linear| + |A.T| @ lambda + |E.T| @ |mu|)`` is stationary and counts as
    zero. This is the accuracy that :func:`_satisfies_stationarity` accepts. Without it, the
    rounding of large cancelling gradient terms would become a false gap. On an unbounded
    coordinate it would make the box support minus infinity.

    Parameters
    ----------
    hessian : FloatArray
        Symmetric positive semidefinite Hessian, shape (n_variables, n_variables).
    linear : FloatArray
        Linear objective coefficients, shape (n_variables,).
    current : FloatArray
        Candidate design, shape (n_variables,).
    lower, upper : FloatArray
        Variable bounds, shape (n_variables,); infinite entries are allowed.
    inequalities, inequality_rhs : FloatArray
        Inequality rows, shape (n_inequalities, n_variables), and right-hand sides.
    equalities, equality_rhs : FloatArray
        Equality rows, shape (n_equalities, n_variables), and right-hand sides.
    inequality_multipliers, equality_multipliers : FloatArray
        Multiplier estimates. Negative inequality multipliers are replaced by zero.
    tolerance : float
        Nonnegative relative tolerance.

    Returns
    -------
    message : str | None
        Failure message for an excessive or nonfinite gap, or None when the gap passes.
    certificate : QuadraticOptimalityCertificate
        ``primal_feasible=True``, the bound m (``-inf`` without a finite box bound), the gap
        (None when not finite), and the verdict. ``dual_lower_bound`` is None here; the solver
        fills it in caller units from the caller objective value.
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
    residual_scale = (
        np.abs(hessian) @ np.abs(current)
        + np.abs(linear)
        + np.abs(inequalities.T) @ positive_multipliers
        + np.abs(equalities.T) @ np.abs(equality_multipliers)
    )
    # Entries within the KKT residual tolerance are stationary.
    residual = np.where(np.abs(residual) <= tolerance * residual_scale, 0.0, residual)
    linear_bound = _quadratic_box_support(residual, current, lower, upper)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    positive_curvature = eigenvalues > 0.0
    components = eigenvectors.T @ residual
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        range_bound = -0.5 * np.sum(
            (components[positive_curvature] / np.sqrt(eigenvalues[positive_curvature])) ** 2
        )
    null_residual = eigenvectors[:, ~positive_curvature] @ components[~positive_curvature]
    quadratic_bound = float(range_bound) + _quadratic_box_support(
        null_residual, current, lower, upper
    )
    minimum_change_bound = max(linear_bound, quadratic_bound)
    # Rows with an infinite right-hand side carry zero multipliers and no complementarity term.
    finite_inequalities = np.isfinite(inequality_rhs)
    gap = float(
        -(positive_multipliers[finite_inequalities] @ inequality_residual[finite_inequalities])
        - equality_multipliers @ equality_residual
        - minimum_change_bound
    )
    value = float(0.5 * current @ hessian @ current + linear @ current)
    certified = bool(np.isfinite(gap) and abs(gap) <= tolerance * max(1.0, abs(value)))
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
    """Minimize a linear residual over movements from current within lower and upper.

    For a positive coefficient, the function uses its lower-bound movement. For a negative
    coefficient, it uses its upper-bound movement.
    If a required bound is infinite, it returns negative infinity.
    This support calculation bounds the attainable linear objective change over the
    box.

    Parameters
    ----------
    residual : FloatArray
        Linear coefficients of the objective change, shape (n_variables,).
    current : FloatArray
        Current design inside the bounds, shape (n_variables,).
    lower, upper : FloatArray
        Variable bounds, shape (n_variables,); infinite entries are allowed.

    Returns
    -------
    float
        ``min(residual @ (x - current))`` over the box, or negative infinity when the minimum
        is unbounded. It is zero or negative when ``current`` lies inside the bounds.
    """
    positive = residual > 0.0
    negative = residual < 0.0
    if np.any(positive & ~np.isfinite(lower)) or np.any(negative & ~np.isfinite(upper)):
        return -np.inf
    return float(
        residual[positive] @ (lower[positive] - current[positive])
        + residual[negative] @ (upper[negative] - current[negative])
    )


def _repair_feasible_start(
    program: QuadraticProgram, initial: FloatArray, options: ActiveSetOptions
) -> tuple[FloatArray, int, LinearProgrammingResult | None]:
    """Return a clipped feasible start or solve for a feasible bounded displacement.

    The function scales decision widths and constraint rows before it checks the clipped point.
    If the point remains infeasible, the function solves a zero-objective linear program (LP) for
    the displacement with Phase I of the Python dense simplex. It uses
    ``SimplexOptions(max_iterations=options.feasibility_max_iterations,
    tolerance=options.tolerance)``. It returns a repaired design, its pivot count, and the repair
    simplex result, or raises _FeasibilityError with mathematical, budget, or numerical failure
    evidence.

    The function scales each coordinate by its finite positive bound width (else 1). It scales
    each constraint row and its right-hand side by ``max(|scaled row|, |rhs|)``, the row scale of
    the active-set iteration. The clipped start passes when every scaled inequality residual is
    at most ``tolerance`` and every scaled equality residual is at most ``tolerance`` in
    magnitude. Clipping first keeps the start unchanged when only bounds are violated.

    The repair LP uses the displacement ``d = (x - c) / s`` from the clipped start c. It uses
    the supplied rows only (rhs ``b - A @ c``), and the bounds ``(lower - c) / s`` and
    ``(upper - c) / s``. The box needs no extra rows. The zero objective finds a feasible vertex
    of the displacement problem without minimizing its distance from the input.

    A displacement coordinate without a finite lower bound is free. The simplex splits it into
    two nonnegative parts, whose origin is the start value. A free coordinate therefore keeps its
    start value when the repair does not need it. A coordinate with a finite lower bound starts
    Phase I at that bound (the simplex shifts by it), so the repaired vertex can move it there.
    The mapped design is clipped to the bounds once more. This removes only rounding, because the
    simplex verifies primal feasibility before it reports success. A violated constant row (zero
    coefficients) needs no separate test: its artificial variable stays positive, so Phase I
    reports INFEASIBLE and the repair result keeps that evidence.

    Parameters
    ----------
    program : QuadraticProgram
        Coefficient program with bounds and affine constraints.
    initial : FloatArray
        Initial design, shape (n_variables,).
    options : ActiveSetOptions
        Feasibility tolerance in scaled row units and the repair pivot budget.

    Returns
    -------
    start : FloatArray
        Design inside the bounds, shape (n_variables,): the clipped start, or the repaired
        design from the simplex Phase I.
    iterations : int
        Simplex pivots of the repair; zero when the clipped start was feasible.
    repair : LinearProgrammingResult | None
        The repair simplex result, or None when the clipped start was feasible.

    Raises
    ------
    _FeasibilityError
        The simplex reports infeasibility (status INFEASIBLE), even for a violated constant
        constraint. Or the repair reached feasibility_max_iterations (status MAX_ITERATIONS).
        Or the simplex fails for another reason (status NUMERICAL_ERROR).
    """
    inequality_matrix, inequality_rhs, equality_matrix, equality_rhs = _constraints(program)
    clipped = np.clip(initial, program.bounds.lower, program.bounds.upper)
    widths = program.bounds.width
    coordinate_scale = np.where(np.isfinite(widths) & (widths > 0.0), widths, 1.0)
    scaled_inequality = inequality_matrix * coordinate_scale
    scaled_equality = equality_matrix * coordinate_scale
    # Scale each row and its right-hand side by max(|row|, |rhs|), as the active-set iteration
    # does, so the feasibility test of the clipped start uses the residual units of the solver.
    inequality_scale = (
        np.maximum(np.max(np.abs(scaled_inequality), axis=1), np.abs(inequality_rhs))
        if scaled_inequality.shape[0]
        else np.empty(0)
    )
    equality_scale = (
        np.maximum(np.max(np.abs(scaled_equality), axis=1), np.abs(equality_rhs))
        if scaled_equality.shape[0]
        else np.empty(0)
    )
    inequality_scale[inequality_scale == 0.0] = 1.0
    equality_scale[equality_scale == 0.0] = 1.0
    normalized_inequality = scaled_inequality / inequality_scale[:, None]
    normalized_equality = scaled_equality / equality_scale[:, None]
    normalized_inequality_rhs = (inequality_rhs - inequality_matrix @ clipped) / inequality_scale
    normalized_equality_rhs = (equality_rhs - equality_matrix @ clipped) / equality_scale
    tolerance = options.tolerance
    if np.all(normalized_inequality_rhs >= -tolerance) and np.all(
        np.abs(normalized_equality_rhs) <= tolerance
    ):
        return clipped, 0, None
    repair = simplex(
        np.zeros(program.bounds.dimension),
        0.0,
        normalized_inequality,
        normalized_inequality_rhs,
        normalized_equality,
        normalized_equality_rhs,
        (program.bounds.lower - clipped) / coordinate_scale,
        (program.bounds.upper - clipped) / coordinate_scale,
        options=SimplexOptions(
            max_iterations=options.feasibility_max_iterations, tolerance=options.tolerance
        ),
    )
    if repair.status is OptimizationStatus.MAX_ITERATIONS:
        raise _FeasibilityError(
            OptimizationStatus.MAX_ITERATIONS,
            "feasibility repair reached feasibility_max_iterations",
            repair.n_iterations,
            repair,
        )
    if repair.status is OptimizationStatus.INFEASIBLE:
        raise _FeasibilityError(
            OptimizationStatus.INFEASIBLE,
            "quadratic program feasibility repair found no feasible start: " + repair.message,
            repair.n_iterations,
            repair,
        )
    if not repair.success:
        raise _FeasibilityError(
            OptimizationStatus.NUMERICAL_ERROR,
            "quadratic program feasibility repair failed: " + repair.message,
            repair.n_iterations,
            repair,
        )
    repaired = clipped + coordinate_scale * repair.point
    return (
        np.clip(repaired, program.bounds.lower, program.bounds.upper),
        repair.n_iterations,
        repair,
    )
