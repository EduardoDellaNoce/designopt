"""Coefficient-form linear programming through SciPy HiGHS.

Minimize c.T*x + constant subject to A*x <= b, E*x = d, and variable bounds.
Pass the coefficients and iteration budget to HiGHS, then normalize its status,
solution, and slack values into LinearProgrammingResult. The constant affects
the reported objective but not the optimizer's decisions.

This module is an adapter: it cannot explain or record HiGHS's internal
iterations. Open methods/simplex.py for the native educational tableau method.
This adapter returns an empty pivot history, and its slack vector concatenates
inequality, lower-bound, and upper-bound slack.

Examples
--------
>>> import numpy as np
>>> from designopt.point import Bounds, LinearProgram, solve_linear_program
>>> program = LinearProgram(linear=np.array([-1.0]), constant=0.0, bounds=Bounds([0.0], [2.0]))
>>> result = solve_linear_program(program)
>>> np.allclose(result.point, [2.0], atol=1e-10)
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import linprog

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.options import _validate_integer
from designopt.point.program_models import LinearProgram, _constraints, typed_program_to_problem
from designopt.point.results import (
    EvaluationCounts,
    LinearProgrammingResult,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True, eq=False)
class LPBackendOptions(ImmutableArrayRecord):
    """SciPy HiGHS method and validated native backend options.

    Parameters
    ----------
    max_iterations : int | None
        Nonnegative backend iteration limit, default 100. None retains the
        backend native iteration limit.
    method : {'highs', 'highs-ds', 'highs-ipm'}
        Automatic HiGHS selection, dual simplex or interior point.
    backend_options : Mapping[str, object]
        Native presolve/display booleans, positive time/feasibility/optimality
        tolerances, or a documented simplex dual-edge strategy. ``maxiter`` is
        owned by max_iterations and cannot be duplicated here.
    """

    max_iterations: int | None = 100
    method: Literal["highs", "highs-ds", "highs-ipm"] = "highs"
    backend_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject unsupported backend configuration before solving."""
        if self.max_iterations is not None:
            _validate_integer(self.max_iterations, "max_iterations", 0)
        if self.method not in {"highs", "highs-ds", "highs-ipm"}:
            raise ValueError("method must select a HiGHS backend")
        if not isinstance(self.backend_options, Mapping):
            raise TypeError("backend_options must be a mapping")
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

    def as_scipy_options(self) -> dict[str, object]:
        """Build the owned native settings for a HiGHS invocation.

        Returns
        -------
        dict[str, object]
            Backend settings and the explicit iteration cap when supplied.
        """
        result = dict(self.backend_options)
        if self.max_iterations is not None:
            result["maxiter"] = self.max_iterations
        return result


def solve_linear_program(
    program: LinearProgram, *, options: LPBackendOptions | None = None
) -> LinearProgrammingResult:
    """Solve a coefficient-form LP and return normalized explicit termination.

    Parameters
    ----------
    program : LinearProgram
        Validated coefficient-form objective, affine constraints, and bounds.
    options : LPBackendOptions | None
        Scoped backend selection, iteration budget and native HiGHS options.

    Returns
    -------
    LinearProgrammingResult
        Optimal design/objective, slack values, phase summaries, termination
        data, and empty pivot history. Use simplex for native pivot diagnostics.

    """

    options = LPBackendOptions() if options is None else options
    if not isinstance(options, LPBackendOptions):
        raise TypeError("options must be LPBackendOptions")
    inequality_matrix, inequality_rhs, equality_matrix, equality_rhs = _constraints(program)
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
    candidate = (
        np.asarray(scipy_result.x, dtype=np.float64)
        if scipy_result.x is not None
        else np.clip(np.zeros(program.bounds.dimension), program.bounds.lower, program.bounds.upper)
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
        phase_one_status=(
            OptimizationStatus.OPTIMAL if status is OptimizationStatus.OPTIMAL else status
        ),
        phase_two_status=status if status is not OptimizationStatus.INFEASIBLE else None,
    )
