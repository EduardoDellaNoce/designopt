"""Continuous optimizer protocol and adapters for family searches.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from scipy.optimize import minimize

from designopt.core.arrays import FloatArray, as_vector
from designopt.sso.family.search_state import OptimizationResult

type ScalarObjective = Callable[[FloatArray], float]
type InequalityConstraint = Callable[[FloatArray], FloatArray]


class BoundedOptimizer(Protocol):
    """Injected continuous optimizer used by exhaustive and nested searches."""

    def __call__(
        self,
        objective: ScalarObjective,
        initial_design: FloatArray,
        lower_bounds: FloatArray,
        upper_bounds: FloatArray,
        constraint: InequalityConstraint | None,
    ) -> OptimizationResult:
        """Minimize an objective subject to bounds and ``constraint(x) <= 0``."""


def scipy_bounded_optimizer(
    objective: ScalarObjective,
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: InequalityConstraint | None,
) -> OptimizationResult:
    """Use SciPy SLSQP as the default bounded continuous optimizer.

    Parameters
    ----------
    objective : ScalarObjective
        Callable evaluating the scalar objective or its row-aligned values.
    initial_design : FloatArray
        Design-variable values in the package's sample-major convention for initial design.
    lower_bounds : FloatArray
        Lower limit, scalar or broadcast-compatible array.
    upper_bounds : FloatArray
        Upper limit, scalar or broadcast-compatible array.
    constraint : InequalityConstraint | None
        Callable evaluating the scalar constraint or its row-aligned values.

    Returns
    -------
    OptimizationResult
        Optimization result including the best design and retained diagnostics.
    """

    lower = as_vector(lower_bounds, name="lower_bounds")
    upper = as_vector(upper_bounds, name="upper_bounds", size=lower.size)
    initial = as_vector(initial_design, name="initial_design", size=lower.size)
    if np.any(lower > upper):
        raise ValueError("lower bounds must not exceed upper bounds")
    scipy_constraints: tuple[dict[str, object], ...] = ()
    if constraint is not None:

        def scipy_constraint(design: FloatArray) -> FloatArray:
            """Convert nonpositive toolbox constraints to SciPy's convention.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            FloatArray
                Negated constraint vector for SciPy's nonnegative-feasibility convention.
            """
            return np.asarray(-constraint(design), dtype=np.float64)

        scipy_constraints = ({"type": "ineq", "fun": scipy_constraint},)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=list(zip(lower, upper, strict=True)),
        constraints=scipy_constraints,
    )
    design = np.asarray(result.x, dtype=np.float64)
    cost = float(objective(design))
    return OptimizationResult(design, cost, result)


def _validate_optimizer_candidate(
    result: OptimizationResult,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
) -> OptimizationResult:
    """Accept a finite, in-bounds family optimizer candidate satisfying its constraints.

    Parameters
    ----------
    result : OptimizationResult
        Backend proposal; an unavailable design is retained unchanged.
    lower_bounds, upper_bounds : FloatArray
        Subproblem bounds. Designs may exceed a bound by at most ``1e-10``.
    constraint : callable or None
        Optional nonpositive residuals, accepted through ``1e-8``.

    Returns
    -------
    OptimizationResult
        The accepted proposal, or an unavailable design with infinite cost and
        the original opaque backend output. Wrong design width raises ValueError.
    """
    if result.design is None:
        return result
    design = result.design
    if design.size != lower_bounds.size:
        raise ValueError("optimizer design width does not match the subproblem")
    feasible = bool(
        np.isfinite(result.cost)
        and np.all(np.isfinite(design))
        and np.all(design >= lower_bounds - 1e-10)
        and np.all(design <= upper_bounds + 1e-10)
        and (constraint is None or np.all(constraint(design) <= 1e-8))
    )
    return result if feasible else OptimizationResult(None, np.inf, result.output)
