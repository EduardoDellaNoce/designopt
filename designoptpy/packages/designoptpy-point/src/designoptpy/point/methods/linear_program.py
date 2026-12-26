# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve linear programs with SciPy's HiGHS or a native interior-point method.

A linear program (LP) minimizes ``c @ x + constant`` subject to ``A @ x <= b``, ``E @ x == d``,
and variable bounds. This adapter passes the coefficients of a :class:`LinearProgram` to
``scipy.optimize.linprog`` with a HiGHS method and converts the answer to a
:class:`LinearProgrammingResult`. HiGHS is a compiled LP engine, so it suits large programs. It
does not expose its pivots or a separate result per simplex phase. The native
:mod:`~designoptpy.point.methods.quadratic_interior_point` method uses a zero Hessian.

HiGHS accepts a constraint as satisfied within its primal feasibility tolerance: the largest
violation that it treats as zero. A returned coordinate can therefore lie slightly outside its
bound. The adapter moves such a coordinate onto the bound, so that the reported design, objective,
and slack describe a point inside the box. A larger violation is not roundoff, and the adapter
keeps it.

Limit: HiGHS uses absolute tolerances. At a small objective scale it can report a suboptimal
vertex as optimal: for ``min -1e-8 * x`` on [0, 1] it returns x = 0. :func:`simplex` certifies
its status with relative checks and a dual certificate, at the cost of dense tableaus. Use it for
small or badly scaled programs, and this adapter for large ones.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, LinearProgram, solve_linear_program
>>> program = LinearProgram(linear=np.array([-1.0]), constant=0.0, bounds=Bounds([0.0], [2.0]))
>>> result = solve_linear_program(program)
>>> np.allclose(result.point, [2.0], atol=1e-10)
True
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, SupportsFloat, cast

import numpy as np
from scipy.optimize import linprog

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.methods.quadratic_interior_point import (
    QuadraticInteriorPointOptions,
    _solve_interior_point,
)
from designoptpy.point.program_models import (
    LinearProgram,
    QuadraticProgram,
    _constraints,
    typed_program_to_problem,
)
from designoptpy.point.results import (
    EvaluationCounts,
    LinearProgrammingResult,
    OptimizationStatus,
)

_HIGHS_PRIMAL_FEASIBILITY_TOLERANCE = 1e-7


def _snap_bound_roundoff(
    point: np.ndarray, lower: np.ndarray, upper: np.ndarray, tolerance: float
) -> np.ndarray:
    """Move each coordinate that violates a bound by solver roundoff onto that bound.

    The allowance is ``tolerance * (1 + |bound|)``. The relative term keeps it meaningful for a
    bound far from zero.

    Parameters
    ----------
    point : ndarray
        Design returned by the solver, shape (n_variables,).
    lower, upper : ndarray
        Variable bounds, shape (n_variables,); infinite entries are allowed.
    tolerance : float
        Nonnegative primal feasibility tolerance of the solver.

    Returns
    -------
    ndarray
        New design of the same shape. A coordinate within the allowance lies inside its bounds;
        a coordinate with a larger violation is unchanged.
    """
    below = lower - point
    above = point - upper
    roundoff = (below <= tolerance * (1.0 + np.abs(lower))) & (
        above <= tolerance * (1.0 + np.abs(upper))
    )
    return np.where(roundoff, np.clip(point, lower, upper), point)


@dataclass(frozen=True, slots=True, eq=False)
class LPBackendOptions(ImmutableArrayRecord):
    """Options of :func:`solve_linear_program`.

    Unsupported settings fail before the solve.

    Attributes
    ----------
    max_iterations : int | None, default=100
        Iteration limit, at least 0. None uses the selected solver's default.
    method : {'highs', 'highs-ds', 'highs-ipm', 'interior-point'}, default="highs"
        ``'highs'`` lets HiGHS choose. ``'highs-ds'`` is the dual simplex method, which changes
        the basis while it keeps dual feasibility. ``'highs-ipm'`` selects the HiGHS
        interior-point method. ``'interior-point'`` selects the native homogeneous method.
    backend_options : Mapping[str, object], default={}
        The native method accepts ``tolerance`` and ``step_fraction`` as in
        :class:`QuadraticInteriorPointOptions`. Supported HiGHS settings are
        ``presolve`` and ``disp`` (bool); ``time_limit``, ``dual_feasibility_tolerance``,
        ``primal_feasibility_tolerance``, and ``ipm_optimality_tolerance`` (finite and
        positive); and ``simplex_dual_edge_weight_strategy`` (None, ``'dantzig'``,
        ``'devex'``, ``'steepest'``, or ``'steepest-devex'``). Set the iteration limit with
        ``max_iterations``; the key ``maxiter`` is rejected.

    Raises
    ------
    TypeError
        ``max_iterations`` is not an integer, ``backend_options`` is not a mapping, or a bool
        setting has another type.
    ValueError
        A field or a setting value is outside its domain, or a key is not supported.
    """

    max_iterations: int | None = 100
    method: Literal["highs", "highs-ds", "highs-ipm", "interior-point"] = "highs"
    backend_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        if self.max_iterations is not None:
            object.__setattr__(
                self,
                "max_iterations",
                validate_integer(self.max_iterations, "max_iterations", minimum=0),
            )
        object.__setattr__(
            self,
            "method",
            parse_choice(
                self.method, ("highs", "highs-ds", "highs-ipm", "interior-point"), name="method"
            ),
        )
        if not isinstance(self.backend_options, Mapping):
            raise TypeError("backend_options must be a mapping")
        if self.method == "interior-point":
            for name in self.backend_options:
                if name not in ("tolerance", "step_fraction"):
                    raise ValueError(f"unsupported backend_options key {name!r} for interior-point")
            self._interior_point_options()
            ImmutableArrayRecord.__post_init__(self)
            return
        booleans = {"presolve", "disp"}
        positive = {
            "time_limit",
            "dual_feasibility_tolerance",
            "primal_feasibility_tolerance",
            "ipm_optimality_tolerance",
        }
        for name, value in self.backend_options.items():
            if name in booleans:
                if not isinstance(value, bool):
                    raise TypeError(f"{name} must be boolean")
            elif name in positive:
                if (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"{name} must be finite and positive")
            elif name == "simplex_dual_edge_weight_strategy":
                if value not in {None, "dantzig", "devex", "steepest", "steepest-devex"}:
                    raise ValueError("simplex_dual_edge_weight_strategy is unsupported")
            else:
                raise ValueError(f"unsupported backend_options key {name!r}")
        ImmutableArrayRecord.__post_init__(self)

    def _interior_point_options(self) -> QuadraticInteriorPointOptions:
        """Validate native settings with the quadratic solver's field checks."""
        defaults = QuadraticInteriorPointOptions()
        return QuadraticInteriorPointOptions(
            max_iterations=defaults.max_iterations
            if self.max_iterations is None
            else self.max_iterations,
            tolerance=cast(float, self.backend_options.get("tolerance", defaults.tolerance)),
            step_fraction=cast(
                float, self.backend_options.get("step_fraction", defaults.step_fraction)
            ),
        )

    def as_scipy_options(self) -> dict[str, object]:
        """Return the ``options`` argument of ``scipy.optimize.linprog``.

        Returns
        -------
        dict[str, object]
            A new dictionary: ``backend_options``, plus ``maxiter`` when ``max_iterations`` is
            not None.

        Raises
        ------
        ValueError
            The native method has no SciPy options.
        """
        if self.method == "interior-point":
            raise ValueError("The native interior-point method has no SciPy options.")
        result = dict(self.backend_options)
        if self.max_iterations is not None:
            result["maxiter"] = self.max_iterations
        return result


def solve_linear_program(
    program: LinearProgram, *, options: LPBackendOptions | None = None
) -> LinearProgrammingResult:
    """Solve a continuous linear program with HiGHS or the native homogeneous method.

    HiGHS uses the bound correction in the module docstring. The native method starts
    at zero clipped to the bounds and solves a quadratic program with zero Hessian.

    Parameters
    ----------
    program : LinearProgram
        Objective, constraint rows, and bounds.
    options : LPBackendOptions | None
        None uses ``LPBackendOptions()``.

    Returns
    -------
    LinearProgrammingResult
        Only status OPTIMAL is a success. The native method retains the predictor-corrector
        history, residuals and checked evidence. HiGHS codes map to OPTIMAL, MAX_ITERATIONS
        (also at ``time_limit``), INFEASIBLE, UNBOUNDED, and NUMERICAL_ERROR. Unknown codes
        give NUMERICAL_ERROR. If HiGHS returns no design, ``point`` is a placeholder: the zero
        design clipped into the bounds. For HiGHS, ``history`` is empty, ``counts`` are zero,
        and ``initial_point`` equals ``point``. Its phase, multiplier, and certificate fields
        keep their unavailable defaults.

    Raises
    ------
    TypeError
        ``options`` is not an :class:`LPBackendOptions`.
    ValueError
        The program declares integer variables.
    """

    program.require_continuous("solve_linear_program")
    options = LPBackendOptions() if options is None else options
    if not isinstance(options, LPBackendOptions):
        raise TypeError("options must be LPBackendOptions")
    inequality_matrix, inequality_rhs, equality_matrix, equality_rhs = _constraints(program)
    if options.method == "interior-point":
        native = options._interior_point_options()
        n = program.bounds.dimension
        model = QuadraticProgram(
            np.zeros((n, n)),
            program.linear,
            program.constant,
            program.bounds,
            inequality_matrix,
            inequality_rhs,
            equality_matrix,
            equality_rhs,
        )
        result = _solve_interior_point(model, np.zeros(n), native)
        certificate = result.optimality_certificate
        point = result.point
        return LinearProgrammingResult(
            problem=typed_program_to_problem(
                program,
                name="linear_program",
                initial_design=result.initial_point,
                tolerance=native.tolerance,
            ),
            point=point,
            objective_value=result.objective_value,
            initial_point=result.initial_point,
            initial_objective_value=result.initial_objective_value,
            status=result.status,
            success=result.success,
            feasible=result.feasible,
            message=result.message,
            n_iterations=result.n_iterations,
            history=result.history,
            counts=result.counts,
            elapsed_seconds=result.elapsed_seconds,
            slack_values=np.r_[
                inequality_rhs - inequality_matrix @ point,
                point - program.bounds.lower,
                program.bounds.upper - point,
            ],
            inequality_multipliers=result.inequality_multipliers[: inequality_rhs.size]
            if certificate is not None
            else None,
            equality_multipliers=result.equality_multipliers if certificate is not None else None,
            dual_lower_bound=certificate.dual_lower_bound if certificate is not None else None,
            duality_gap=certificate.duality_gap if certificate is not None else None,
            infeasibility_certificate=result.infeasibility_certificate,
            dual_infeasibility_ray=result.dual_infeasibility_ray,
            unbounded_ray=result.unbounded_ray,
            primal_residual=result.primal_residual,
            dual_residual=result.dual_residual,
        )
    bounds = list(zip(program.bounds.lower, program.bounds.upper, strict=True))
    scipy_result = linprog(
        program.linear,
        A_ub=inequality_matrix if inequality_matrix.size else None,
        b_ub=inequality_rhs if inequality_rhs.size else None,
        A_eq=equality_matrix if equality_matrix.size else None,
        b_eq=equality_rhs if equality_rhs.size else None,
        bounds=bounds,
        method=options.method,
        options=options.as_scipy_options(),
    )
    status_map = {
        0: OptimizationStatus.OPTIMAL,
        1: OptimizationStatus.MAX_ITERATIONS,
        2: OptimizationStatus.INFEASIBLE,
        3: OptimizationStatus.UNBOUNDED,
        4: OptimizationStatus.NUMERICAL_ERROR,
    }
    status = status_map.get(int(scipy_result.status), OptimizationStatus.NUMERICAL_ERROR)
    if scipy_result.x is not None:
        # LPBackendOptions has already validated this value as finite and positive.
        tolerance = float(
            cast(
                SupportsFloat,
                options.backend_options.get(
                    "primal_feasibility_tolerance", _HIGHS_PRIMAL_FEASIBILITY_TOLERANCE
                ),
            )
        )
        candidate = _snap_bound_roundoff(
            np.asarray(scipy_result.x, dtype=np.float64),
            program.bounds.lower,
            program.bounds.upper,
            tolerance,
        )
    else:
        candidate = np.clip(
            np.zeros(program.bounds.dimension), program.bounds.lower, program.bounds.upper
        )
    objective = float(program.linear @ candidate + program.constant)
    inequality_slack = (
        inequality_rhs - inequality_matrix @ candidate
        if inequality_matrix.size
        else np.empty(0, dtype=np.float64)
    )
    lower_slack = candidate - program.bounds.lower
    upper_slack = program.bounds.upper - candidate
    slack = np.concatenate((inequality_slack, lower_slack, upper_slack))
    problem = typed_program_to_problem(program, name="linear_program", initial_design=candidate)
    return LinearProgrammingResult(
        problem=problem,
        point=candidate,
        objective_value=objective,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=str(scipy_result.message),
        n_iterations=int(getattr(scipy_result, "nit", 0)),
        counts=EvaluationCounts(),
        initial_point=candidate.copy(),
        initial_objective_value=objective,
        history=(),
        slack_values=slack,
        # HiGHS reports one status for the whole solve, not one per simplex phase.
        # None states that phase evidence is unavailable instead of inventing it.
        phase_one_status=None,
        phase_two_status=None,
    )
