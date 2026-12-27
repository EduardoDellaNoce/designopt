# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Active-set solver for convex quadratic programs (QP).

The solver minimizes ``q(x) = x.T @ Q @ x + c.T @ x + constant`` subject to affine constraints
``A @ x <= b`` and ``E @ x == e`` and the bounds ``lower <= x <= upper``. The Hessian is
``H = Q + Q.T``. The method assumes a convex problem: H is positive semidefinite. Dense matrix
calculations limit it to small or moderate problems.

Terms. The working set holds the equality rows and the inequality rows that the current step
keeps at equality. The tangent space of the working set holds the directions that keep those rows
unchanged, and the reduced Hessian is the curvature along them. The Karush-Kuhn-Tucker (KKT)
conditions combine feasibility, stationarity, complementary slackness, and nonnegative inequality
multipliers. Stationarity balances the objective gradient with the constraint gradients weighted
by the multipliers. Complementary slackness requires each inequality multiplier times its unused
allowance to vanish. A negative multiplier on an active inequality shows that releasing that row
can lower the objective.

Start. The solver clips the initial design to the bounds. If the clipped design still violates a
constraint, Phase I of the dense :func:`simplex` finds a feasible start (the start repair). The
bounds then become inequality rows after the caller's rows: the upper bounds, then the lower
bounds.

Iteration. Each iteration has these steps:

1. Solve the quadratic model in the tangent space of the working set. Every positive
   reduced-Hessian eigencomponent is solved.
2. If a flat (zero-curvature) component has a resolved slope, take a linear descent ray instead.
   A ray that no inactive row blocks ends the run with UNBOUNDED.
3. When the working-set point is stationary, apply the multiplier-sign test. Release the active
   inequality whose negative multiplier makes the largest scaled contribution. If no row fails,
   take the final small Newton correction and stop with a candidate optimum.
4. Otherwise move toward the model minimum until an inactive inequality blocks the step. The
   earliest blocker joins the working set, also when it blocks exactly at the full step.

Scaling. The solver divides each coordinate by its finite positive bound width (1 otherwise),
without translation, so relative tests keep their meaning at every iterate. It divides each
constraint row and its right-hand side by ``max(|row|, |rhs|)``. Activity and feasibility then do
not change when a caller rescales a row or a coordinate unit. The objective is not normalized.

Relative tests. The stationarity test compares the gradient-balance residual and the Newton
correction with their own arithmetic terms. Each test also allows a rounding floor of
``8 * n * eps`` times the largest term, for n variables and the float64 machine epsilon eps. The
orthogonal factorizations have errors relative to the whole vector, so a coordinate with a tiny
scale cannot resolve its own terms below that floor. Neither test adds a unit floor, so both keep
their meaning when the objective or the coordinates are rescaled.

Step guard. Every new point must be finite, and each scaled residual must stay within
``10 * tolerance * max(1, |b| + |A| @ |x|)``. The factor 10 leaves room for the rounding of a
tangent step. A failed guard stops the run with NUMERICAL_ERROR at the last checked point. The
guard makes ``feasible=True`` a checked fact for every returned iterate.

The final primal and duality-gap checks are described in
:mod:`designoptpy.point.methods._quadratic_evidence`.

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
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import lapack, svd

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.methods._quadratic_evidence import (
    QuadraticOptimalityCertificate,
    QuadraticProgrammingResult,
    _quadratic_feasibility_message,
    _quadratic_optimality_message,
)
from designoptpy.point.methods.admm import AdmmOptions, _solve_admm
from designoptpy.point.methods.quadratic_interior_point import (
    QuadraticInteriorPointOptions,
    _solve_interior_point,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import _normalize_real_fields
from designoptpy.point.program_models import (
    QuadraticProgram,
    _constraints,
    _require_continuous_program,
    _symmetric_part,
    typed_program_to_problem,
)
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationStatus,
)

__all__ = [
    "ActiveSetOptions",
    "QuadraticOptimalityCertificate",
    "QuadraticProgrammingResult",
    "solve_quadratic_program",
]


@dataclass(frozen=True, slots=True, eq=False)
class ActiveSetOptions(ImmutableArrayRecord):
    """Options of :func:`solve_quadratic_program`.

    Attributes
    ----------
    max_iterations : int, default=100
        Largest number of active-set iterations, at least 1. A release of a working-set row
        counts; an unbounded ray or a failed direction does not.
    feasibility_max_iterations : int, default=100
        Largest number of Phase I pivots of the start repair, at least 0. The result reports them
        in ``preparation_iterations``, separately from ``n_iterations``.
    tolerance : float, default=1e-10
        Relative tolerance in scaled units, finite and positive. A row with scaled residual at least
        ``-tolerance`` starts active. The tolerance also sets the stationarity test, the step guard
        allowance ``10 * tolerance``, the feasibility test and the simplex tolerance of the start
        repair, the final primal check, and the final gap limit
        ``tolerance * max(1, |q(x) - constant|)``.
    lagrange_tolerance : float, default=1e-10
        Multiplier-sign tolerance, finite and positive. An active inequality fails the sign test
        when its negative-multiplier contribution ``-multiplier * |row_j|`` exceeds
        ``lagrange_tolerance`` times the gradient-balance terms of coordinate j. Contributions,
        unlike raw multipliers, keep their meaning when the objective or a row is rescaled.
    retain_history : bool, default=True
        True keeps one :class:`IterationRecord` (design and objective) per accepted iterate in
        ``history``.
    print_progress : bool, default=False
        True prints the objective and the working set after each iteration.
    reuse_working_set_svd : bool, default=False
        True computes the working-set multipliers from the singular value decomposition (SVD) that
        already gives the tangent basis. False solves for them with a second least-squares
        factorization (``numpy.linalg.lstsq``) of the same rows. Both give the minimum-norm
        least-squares multipliers in exact arithmetic. True saves one factorization per iteration,
        8 to 18 percent of the solve time in measured random QPs with 10 to 60 variables.
        Tradeoff: the multipliers and steps differ in the last digits, so iteration counts and a
        borderline stationarity, multiplier-sign, or OPTIMAL versus NUMERICAL_ERROR decision can
        change.
    cholesky_tangent_step : bool, default=False
        True first tries a Cholesky factorization of the reduced Hessian and uses it only when the
        matrix is clearly positive definite (see :func:`_clearly_positive_definite_solve`). False
        always uses the symmetric eigendecomposition. Both solve the same reduced Newton system,
        and the eigendecomposition stays the fallback for flat and negative curvature. For a
        tangent dimension of 40 or more, the Cholesky path costs a small fraction of the
        eigendecomposition. Tradeoff: the step has other rounding, so iteration counts and a
        borderline OPTIMAL versus NUMERICAL_ERROR result can change.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    max_iterations: int = 100
    feasibility_max_iterations: int = 100
    tolerance: float = 1e-10
    lagrange_tolerance: float = 1e-10
    retain_history: bool = True
    print_progress: bool = False
    reuse_working_set_svd: bool = False
    cholesky_tangent_step: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=1)
        validate_integer(self.feasibility_max_iterations, "feasibility_max_iterations", minimum=0)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if self.lagrange_tolerance <= 0.0 or not np.isfinite(self.lagrange_tolerance):
            raise ValueError("lagrange_tolerance must be finite and positive.")
        if not isinstance(self.retain_history, bool) or not isinstance(self.print_progress, bool):
            raise TypeError("retain_history and print_progress must be booleans.")
        if not isinstance(self.reuse_working_set_svd, bool) or not isinstance(
            self.cholesky_tangent_step, bool
        ):
            raise TypeError("reuse_working_set_svd and cholesky_tangent_step must be booleans.")
        ImmutableArrayRecord.__post_init__(self)


class _FeasibilityError(Exception):
    """Failed start repair, with its status, pivot count, and simplex result."""

    def __init__(
        self,
        status: OptimizationStatus,
        message: str,
        iterations: int,
        result: LinearProgrammingResult,
    ) -> None:
        """Store the repair status, the completed pivot count, and the repair simplex result."""
        self.status = status
        self.iterations = iterations
        self.result = result
        super().__init__(message)


def solve_quadratic_program(
    program: QuadraticProgram,
    initial_design: ArrayLike,
    *,
    method: Literal["active-set", "interior-point", "admm"] = "active-set",
    options: ActiveSetOptions | QuadraticInteriorPointOptions | AdmmOptions | None = None,
) -> QuadraticProgrammingResult:
    """Minimize a convex quadratic program from one initial design.

    A linear program is a quadratic program with zero Hessian. For both, the
    active-set method repairs an infeasible start. The homogeneous interior-point
    method can start outside the affine constraints.

    Parameters
    ----------
    program : QuadraticProgram
        Convex quadratic coefficients, affine constraints, and bounds.
    initial_design : array_like
        One finite initial design, shape (n_variables,) or (1, n_variables).
    method : {"active-set", "interior-point", "admm"}, default="active-set"
        Choose the working-set iteration, the homogeneous predictor-corrector method,
        or the alternating direction method of multipliers (ADMM).
    options : ActiveSetOptions | QuadraticInteriorPointOptions | AdmmOptions | None
        Options for the selected method. None uses that method's defaults.

    Returns
    -------
    QuadraticProgrammingResult
        Returned design, objective, multipliers, working set, and termination evidence.
        OPTIMAL requires a verified certificate. ADMM also reports success for CONVERGED
        when both residuals pass at the returned design. The tolerances do not bound solution
        error and can allow ``feasible=False`` under the stricter certificate check.
        A failed active-set start repair returns the clipped start with the repair status
        (INFEASIBLE, MAX_ITERATIONS, or NUMERICAL_ERROR), ``n_iterations=0``, and
        ``feasible=False``. The interior-point method checks feasibility at the returned
        point. Its ``counts.subproblems`` counts attempted predictor-corrector pairs.
        ADMM counts attempted splitting steps and the optional polishing solve as subproblems.

    Raises
    ------
    TypeError
        ``method`` is not text or ``options`` has the wrong type for the method.
    ValueError
        The program declares integer variables or the method is unknown.
        The initial design has another dimension, is nonfinite, or scaling exceeds float64 range.
    """

    _require_continuous_program(
        getattr(program, "integer_variables", None), "solve_quadratic_program"
    )
    method = parse_choice(method, ("active-set", "interior-point", "admm"), name="method")
    dimension = program.bounds.dimension
    initial = as_float_array(initial_design, name="initial_design").reshape(-1)
    if initial.size != dimension or not np.all(np.isfinite(initial)):
        raise ValueError("initial_design has incompatible dimension.")
    if method == "interior-point":
        if options is not None and not isinstance(options, QuadraticInteriorPointOptions):
            raise TypeError("options must be QuadraticInteriorPointOptions or None.")
        return _solve_interior_point(program, initial, options or QuadraticInteriorPointOptions())
    if method == "admm":
        if options is not None and not isinstance(options, AdmmOptions):
            raise TypeError("options must be AdmmOptions or None.")
        return _solve_admm(program, initial, options or AdmmOptions())
    if options is not None and not isinstance(options, ActiveSetOptions):
        raise TypeError("options must be ActiveSetOptions or None.")
    options = ActiveSetOptions() if options is None else options
    program_inequality, program_inequality_rhs, program_equality, program_equality_rhs = (
        _constraints(program)
    )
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
    caller_inequalities = np.vstack(
        (
            program_inequality,
            np.eye(dimension),
            -np.eye(dimension),
        )
    )
    caller_rhs = np.concatenate(
        (program_inequality_rhs, program.bounds.upper, -program.bounds.lower)
    )
    # Scale coordinates without translation: y = x / coordinate_scale.
    widths = program.bounds.width
    coordinate_scale = np.where(np.isfinite(widths) & (widths > 0.0), widths, 1.0)
    inequality_matrix = caller_inequalities * coordinate_scale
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
    finite_rhs = np.where(np.isfinite(caller_rhs), np.abs(caller_rhs), 0.0)
    inequality_scale = np.maximum(np.max(np.abs(inequality_matrix), axis=1), finite_rhs)
    inequality_scale[inequality_scale == 0.0] = 1.0
    equality_scale = (
        np.maximum(np.max(np.abs(equality_matrix), axis=1), np.abs(program_equality_rhs))
        if equality_matrix.shape[0]
        else np.empty(0)
    )
    equality_scale[equality_scale == 0.0] = 1.0
    inequality_matrix = inequality_matrix / inequality_scale[:, None]
    inequality_rhs = caller_rhs / inequality_scale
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
        if options.retain_history or options.print_progress:
            objective = float(
                next_design @ program.quadratic @ next_design
                + program.linear @ next_design
                + program.constant
            )
        if options.retain_history:
            history.append(
                IterationRecord(
                    iteration=iteration,
                    point=next_design.copy(),
                    objective_value=objective,
                )
            )
        if options.print_progress:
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
    current_design = coordinate_scale * current
    # A scaled multiplier weights the scaled row a / r. The caller row a needs weight 1 / r.
    inequality_multipliers = inequality_multipliers / inequality_scale
    equality_multipliers = equality_multipliers / equality_scale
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
            # Coordinate scaling can perturb cancellation in a nearly flat direction.
            # Check the gap at the returned design with the caller coefficients.
            failure, certificate = _quadratic_optimality_message(
                2.0 * program.quadratic,
                program.linear,
                current_design,
                program.bounds.lower,
                program.bounds.upper,
                caller_inequalities,
                caller_rhs,
                program_equality,
                program_equality_rhs,
                inequality_multipliers,
                equality_multipliers,
                options.tolerance,
            )
        if failure is not None:
            status, message = OptimizationStatus.NUMERICAL_ERROR, failure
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
        inequality_multipliers=inequality_multipliers,
        equality_multipliers=equality_multipliers,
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
    """Return a tangent-space step, the working-set multipliers, and a flat-descent flag.

    Parameters
    ----------
    hessian : FloatArray
        Scaled objective Hessian H, shape (n_variables, n_variables).
    gradient : FloatArray
        Objective gradient g at the current design, shape (n_variables,).
    constraints : FloatArray
        Working-set rows C, shape (n_active, n_variables); zero rows for an empty working set.
    reuse_working_set_svd, cholesky_tangent_step : bool
        See :class:`ActiveSetOptions`.

    Returns
    -------
    direction : FloatArray
        Finite direction, shape (n_variables,): the minimizer of the model over the
        positive-curvature components, or a unit descent ray along flat components.
    multipliers : FloatArray
        Minimum-norm least-squares solution of ``C.T @ multipliers = -(g + H @ direction)``, shape
        (n_active,).
    null_descent : bool
        True when ``direction`` is the unit descent ray.

    Raises
    ------
    FloatingPointError
        The direction holds NaN or infinity.

    Notes
    -----
    The tangent basis T is the columns of W beyond the numerical rank r of one SVD
    ``C = U @ S @ W.T``. A singular value counts as zero when it is at most ``eps * max(C.shape)``
    times the largest one, the rule of :func:`scipy.linalg.null_space`. With
    ``reuse_working_set_svd`` the multipliers are ``U_r @ ((W_r.T @ balance) / s_r)`` from the
    first r singular triplets.

    A flat slope ``v.T @ T.T @ g`` counts as resolved when it exceeds the roundoff bound
    ``|v|.T @ (|T|.T @ (8 * n * eps * |g|))`` for a flat eigenvector v. The bound uses the full
    gradient, because a rotated tangent can cancel large gradient components normal to the active
    rows, and the rounding left by that cancellation is not descent. The user tolerance does not
    enter: a resolved flat slope gives a ray, which cannot be optimal within any tolerance.

    The Cholesky path is used only when every reduced eigenvalue is clearly positive, so the
    eigendecomposition would also treat every component as positive curvature.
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

    The function factors the matrix (LAPACK xPOTRF), estimates its 1-norm reciprocal condition
    number from the factor (xPOCON), and solves (xPOTRS) only when the estimate exceeds
    ``1024 * d * eps``. Otherwise, and for nonfinite input or an empty matrix, it returns None.

    Parameters
    ----------
    matrix : FloatArray
        Symmetric matrix, shape (d, d).
    right_side : FloatArray
        Right-hand side, shape (d,).

    Returns
    -------
    FloatArray | None
        Solution z, shape (d,), or None when the matrix is not certified.

    Notes
    -----
    For a symmetric positive definite matrix, the 1-norm reciprocal condition number is at most
    ``lambda_min / lambda_max``. An accepted matrix therefore has a smallest eigenvalue far above
    the absolute rounding error of a symmetric eigendecomposition, about ``d * eps * lambda_max``.
    A successful factorization alone is not enough, because large Cholesky pivots do not bound the
    smallest eigenvalue. The estimate can exceed the true value, usually by less than a factor of
    three; the factor 1024 leaves room for it.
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
    """Return True when the working-set point passes the relative stationarity test.

    Each entry of the KKT residual ``gradient + constraints.T @ multipliers`` must be at most
    ``tolerance * residual_scale`` plus the rounding floor. Each entry of the Newton correction must
    be at most ``tolerance`` times the larger of ``|point_i|`` and, for a positive diagonal entry,
    ``residual_scale_i / hessian_ii``, plus the rounding floor. The module docstring explains the
    floor.

    Parameters
    ----------
    gradient : FloatArray
        Scaled objective gradient at the current point, shape (n_variables,).
    direction : FloatArray
        Working-set Newton correction, shape (n_variables,).
    constraints : FloatArray
        Working-set rows, shape (n_active, n_variables).
    multipliers : FloatArray
        Working-set multipliers, shape (n_active,).
    point_magnitude : FloatArray
        ``|point|``, shape (n_variables,). The function writes into it, so pass a new array.
    residual_scale : FloatArray
        Arithmetic terms ``|hessian| @ |point| + |linear| + |constraints.T| @ |multipliers|``,
        shape (n_variables,).
    hessian_diagonal : FloatArray
        Diagonal of the scaled Hessian, shape (n_variables,).
    tolerance : float
        Relative tolerance, positive.

    Returns
    -------
    bool
        True when every entry is finite and passes its test.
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

    Equality multipliers can have either sign and are not tested. For active inequality k and
    coordinate j, the contribution ``max(0, -multiplier_k) * |row_kj|`` fails when it exceeds
    ``tolerance * scale_j``. The severity of a row is its largest contribution divided by the scale.

    Parameters
    ----------
    constraints : FloatArray
        Equality rows followed by the active inequality rows, shape (n_active, n_variables).
    multipliers : FloatArray
        Working-set multipliers in the same order, shape (n_active,).
    scale : FloatArray
        Gradient-balance terms of each coordinate, the ``residual_scale`` of
        :func:`_satisfies_stationarity`, shape (n_variables,).
    equality_count : int
        Number of leading equality rows.
    tolerance : float
        ``lagrange_tolerance``, positive.

    Returns
    -------
    int | None
        Position of the row to release among the active inequality rows, or None.
    """
    rows = constraints[equality_count:]
    contribution = np.maximum(0.0, -multipliers[equality_count:])[:, None] * np.abs(rows)
    if not np.any(contribution > tolerance * scale[None, :]):
        return None
    denominator = np.where(scale == 0.0, np.finfo(np.float64).tiny, scale)
    with np.errstate(over="ignore"):
        severity = np.max(contribution / denominator[None, :], axis=1)
    return int(np.argmax(severity))


def _repair_feasible_start(
    program: QuadraticProgram, initial: FloatArray, options: ActiveSetOptions
) -> tuple[FloatArray, int, LinearProgrammingResult | None]:
    """Return the clipped start when it is feasible, or repair it with simplex Phase I.

    The clipped start passes when every scaled inequality residual is at most ``tolerance`` and
    every scaled equality residual is at most ``tolerance`` in magnitude, with the scaling of the
    active-set iteration. Otherwise the function solves a zero-objective linear program (LP) in the
    scaled displacement ``d = (x - c) / s`` from the clipped start c: the caller's rows with the
    right-hand side ``b - A @ c``, and the bounds ``(lower - c) / s`` and ``(upper - c) / s``. The
    zero objective finds a feasible vertex; it does not minimize the distance to the start.

    Parameters
    ----------
    program : QuadraticProgram
        Program with bounds and affine constraints.
    initial : FloatArray
        Initial design, shape (n_variables,).
    options : ActiveSetOptions
        ``tolerance`` and ``feasibility_max_iterations``.

    Returns
    -------
    start : FloatArray
        Design inside the bounds, shape (n_variables,).
    iterations : int
        Phase I pivots; 0 when the clipped start was feasible.
    repair : LinearProgrammingResult | None
        Repair simplex result, or None when the clipped start was feasible.

    Raises
    ------
    _FeasibilityError
        Phase I reports INFEASIBLE (also for a violated constant row), reaches
        ``feasibility_max_iterations`` (MAX_ITERATIONS), or fails otherwise (NUMERICAL_ERROR).

    Notes
    -----
    A displacement coordinate without a finite lower bound is free: the simplex splits it into two
    nonnegative parts whose origin is the start value, so it keeps that value when the repair does
    not need it. A coordinate with a finite lower bound starts Phase I at that bound. The final
    clip to the bounds removes only rounding, because the simplex verifies primal feasibility.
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
