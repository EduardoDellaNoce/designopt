# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve smooth constrained problems with the Method of Moving Asymptotes (MMA).

The method accepts one continuous initial design, finite bounds, configured residuals, and
optional derivative and subproblem callbacks. It returns accepted endpoints, evaluator objectives,
actual residuals, counts, and iteration records. Each iteration solves Svanberg's convex
subproblem with artificial variables, by default with the native primal-dual interior-point method
of this module. The public mma_subproblem solves one subproblem from its approximation
coefficients with the same solver path. Final feasibility and default stationarity verification
qualify convergence after objective stagnation.

Algorithm
---------
1. The method estimates the objective gradient and the constraint Jacobians inside the bounds.
2. The method places the asymptotes L and U. An asymptote is a coordinate value where a reciprocal
   term becomes singular. The first two iterations place them ``initial_asymptote_fraction``
   design widths from the design. Later iterations contract them by ``asymptote_update`` for
   alternating coordinate motion and relax them by
   ``(1 / asymptote_update)**asymptote_relaxation_exponent`` for motion with unchanged sign.
   Then the method clips each distance to ``asymptote_distance_bounds`` design widths.
3. The method approximates the objective and each inequality by
   ``r + sum(p / (U - x) + q / (x - L))`` with the coefficients of Svanberg (2007), for each
   coordinate j::

       p_j = (U_j - x_j)**2 * (1.001 * df_plus + 0.001 * df_minus + raa0 / w_j)
       q_j = (x_j - L_j)**2 * (0.001 * df_plus + 1.001 * df_minus + raa0 / w_j)
       r   = f - sum(p / (U - x) + q / (x - L))

   Here df is the derivative at the current design x, ``df_plus = max(df, 0)``,
   ``df_minus = max(-df, 0)``, and w_j is the design width. Each approximation matches the value
   and gradient at the current design. It is separable (each term uses one coordinate) and
   strictly convex between the asymptotes for ``raa0 > 0``.
4. The method linearizes each equality h at the current design and writes ``h_lin(x) = 0`` as the
   two inequalities ``h_lin(x) <= 0`` and ``-h_lin(x) <= 0``.
5. The method solves the subproblem with artificial variables ``y >= 0`` (Svanberg's form with
   ``a0 = 1``, ``a_i = 0``, ``c_i = artificial_linear_cost``,
   ``d_i = artificial_quadratic_cost``)::

       minimize    f0_approx(x) + sum(c * y + d * y**2 / 2)
       subject to  fi_approx(x) - y_i <= 0,  alpha <= x <= beta,  y >= 0.

   The move bounds alpha and beta lie ``move_limit_fraction`` of the way from each asymptote to
   the design, inside the design bounds. A large y_i makes every approximated constraint
   satisfiable, so the subproblem is always feasible, also from an infeasible design.
   Rounding can make a pole or a move bound collide: an asymptote can reach the design, or a move
   bound can reach an asymptote or the other move bound. The reciprocal subproblem then has no
   representable form. The method checks this before any division and stops with
   NO_REPRESENTABLE_PROGRESS at the last accepted design. This is a limit of the number format at
   that design, not evidence about the optimum.
6. If the subproblem solver reports failure, the run stops with NUMERICAL_ERROR at the last
   accepted design.
7. The method evaluates the original model at the subproblem design and applies the stopping rule.
   Convergence also requires feasibility.

A fixed coordinate (equal bounds) keeps its value. It does not enter the asymptote placement or the
subproblem: its reciprocal terms cancel against the row constants, and its linearized equality
terms are zero. Asymptotes need a positive design width, so this reduction keeps every reciprocal
denominator defined. When every coordinate is fixed, no step exists. One iteration applies the
stopping rule at the unchanged design without derivatives or a subproblem. The run then stops
with CONVERGED at a feasible design. It stops with INFEASIBLE when the rule passed at an
infeasible design, and with NO_FEASIBLE_STEP when the rule does not pass.

When the evaluation budget denies a callback batch, the run stops with MAX_EVALUATIONS at the last
accepted design. A denied initial objective batch returns the initial design with a NaN objective
and no residuals. A denied initial constraint batch keeps the observed start objective with no
residuals and ``feasible=None`` (the budget-stop contract in
:mod:`designoptpy.point.methods.constrained`).

Interior-point subproblem solver
--------------------------------
The default solver applies Newton's method to the perturbed Karush-Kuhn-Tucker (KKT) conditions of
the subproblem. These conditions are stationarity of the Lagrangian, primal feasibility, and
complementarity. In complementarity, each multiplier times its slack equals the barrier parameter
epsilon instead of zero. The solver starts at ``epsilon = 1`` from an interior point. For each
epsilon, it takes Newton steps until the largest residual is at most ``0.9 * epsilon`` or
``subproblem_max_iterations`` steps are done, then divides epsilon by ten. It stops after the first
epsilon at most ``subproblem_tolerance``.

Each Newton step keeps every positive variable positive:
it moves at most 99 percent of the distance to zero. The solver halves the step, at most 50 times,
until the residual norm decreases. The reduced Newton system has one row per design variable and
one per constraint. ``newton_system='schur'`` solves the smaller positive definite Schur complement
of that system instead (see :func:`_interior_point_subproblem`). This is Svanberg's primal-dual
subsolver ``subsolv``, extended by the linear terms of the linearized equalities. The intermediate
barrier parameters only guide the path, so convergence tests the last one.

Theory and limitations
----------------------
The reciprocal approximations are conservative: the asymptotes control their curvature, and move
limits keep trials away from singular denominators. They do not guarantee that the original
nonlinear constraints remain feasible. Repeated contraction can bring an asymptote very close to the
design. This gives extreme curvature and a badly conditioned subproblem. Repeated relaxation can
move it far away, which makes the approximation nearly linear. ``asymptote_distance_bounds`` limits
both effects; the tradeoff is less adaptation of the curvature.

The artificial variables make the
subproblem an exact penalty problem. When c is larger than the subproblem multipliers, ``y = 0`` at
the solution and the subproblem equals the approximated problem. A smaller c gives positive y. The
subproblem then trades constraint violation against objective decrease. The run can end at an
infeasible design, which the final feasibility signal reports. The default ``c = 1000`` assumes
objective and constraint values of order 1 to 100; scale the problem, or raise c, when multipliers
are larger. The interior-point solver uses absolute residual tolerances with the same scaling
assumption. The interior-point subproblem keeps its design a small distance inside a move bound,
about ``subproblem_tolerance`` divided by the bound multiplier. The check therefore counts a bound
as active within ``active_set_tolerance`` times the design width (see
:class:`StationarityOptions`). The approximations describe local behavior and do not certify
global optimality (Svanberg, 1987 and 2007).

Coefficients of step 3 (Svanberg, 2007). The derivative of ``p / (U - x) + q / (x - L)`` at the
current design is ``p / (U - x)**2 - q / (x - L)**2``. With ``rho = raa0 / w``, the coefficients of
step 3 make it ``(1.001 df_plus + 0.001 df_minus + rho) - (0.001 df_plus + 1.001 df_minus + rho)``.
This equals ``df_plus - df_minus = df``. So the gradient matches for every raa0, and r matches the
value. The common part ``0.001 * abs(df) + rho`` is in both p and q. It cancels in the gradient and
only adds curvature. The second derivative ``2 p / (U - x)**3 + 2 q / (x - L)**3`` is positive for
``raa0 > 0``, also where ``df = 0``. The approximation of each coordinate thus has its minimizer
strictly between the asymptotes, and a step can stop inside its move bounds. The 1987 form
(Svanberg, 1987) has ``p = 0`` or ``q = 0``, so it is monotone in each coordinate. A coordinate
that no active constraint holds always steps to a move bound. The added terms change every iterate
slightly compared with the 1987 form.

Interior optima. Near a design where ``df = 0``, the approximation curvature of a coordinate tends
to ``2 * rho * (1 / (U - x) + 1 / (x - L))``, about ``4 * rho / d`` for asymptotes at distance d.
The step is then about df divided by this curvature.

With objective (or Lagrangian) curvature H, the distance to the optimum shrinks only when
``4 * rho / d > H / 2``, that is, when ``d < 8 * raa0 / (H * w)``. The asymptote distance can
contract to ``asymptote_distance_bounds[0] * w``. Convergence to an interior optimum therefore
needs approximately ``raa0 > asymptote_distance_bounds[0] * H * w**2 / 8``. Otherwise the
coordinate keeps oscillating around the interior optimum with a step of about the smallest
asymptote distance. The final stationarity check then reports STALLED, or the run reaches
MAX_ITERATIONS.

With the default bound 0.01, the default ``raa0 = 1e-2`` meets this condition for ``H * w**2`` up
to about 8. That range covers normally scaled problems. Example: ``(x - 0.3)**2`` on ``[0, 1]`` has
``H * w**2 = 2`` and converges with the default. Svanberg's value ``raa0 = 1e-5`` meets the
condition only for ``H * w**2 < 8e-3``, and this example then does not converge. This default is a
deliberate departure from Svanberg's value. Its tradeoff: steps are slightly more conservative. A
larger raa0 adds curvature only where ``abs(df)`` is comparable to rho. Steps far from a
stationary point stay almost unchanged; near one they become shorter.

For a problem with larger ``H * w**2``, raise raa0. Alternatively, multiply the objective values
by a positive factor ``c < 1``. This turns ``H * w**2`` into ``c * H * w**2``. Tolerances in
objective units then act on the scaled values. When constraint curvature dominates the
Lagrangian, scale those constraint values too. A scaled constraint is then compared with its
tolerance in its new units.

A linear change of design units does not help. Under ``x = a * z + b``, the curvature becomes
``a**2 * H``, and the bound width becomes ``w / abs(a)``. So ``H * w**2`` does not change.
``rho = raa0 / w`` and the asymptote distances also scale with w, so the condition above does not
change.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
...     constraints=NonlinearConstraints(inequality=lambda points: points[:, :1]-0.5),
... )
>>> from designoptpy.point import method_of_moving_asymptotes, MmaOptions
>>> result = method_of_moving_asymptotes(problem, options=MmaOptions(max_iterations=20))
>>> bool(result.objective_value < 1.0)
True
>>> bool(result.final_constraints.feasible(1e-4)[0])
True
>>> first_step_residuals = result.history[0].constraints

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _gradient,
    _require_finite_bounds,
    _single_initial_point,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_has_converged,
    _constrained_result,
    _jacobians,
    _objective_evaluator,
    _objective_observation,
    _required_constraints,
)
from designoptpy.point.problem import (
    Bounds,
    OptimizationProblem,
    _as_real_scalar,
    _normalize_real_fields,
)
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    ConvergenceFunction,
    EvaluationBudgetExceededError,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class MmaOptions(ImmutableArrayRecord):
    """Configure Method of Moving Asymptotes (MMA) local approximations and subproblem solves.

    The defaults are 1000 iterations, tolerance=1e-6, and initial_asymptote_fraction=1. The value
    asymptote_update=0.7 shrinks the asymptote distances for changing-sign motion. Its inverse
    power relaxes them for unchanged-sign motion, and asymptote_relaxation_exponent=0.5 sets
    that power. move_limit_fraction=0.1 keeps move bounds strictly inside asymptotes, and
    asymptote_distance_bounds=(0.01, 10) keeps each asymptote between these multiples of the
    design width from the design. raa0=1e-2 adds the curvature of Svanberg (2007) to every
    reciprocal approximation. The artificial variables cost artificial_linear_cost=1000 and
    artificial_quadratic_cost=1. The native interior-point subproblem solver stops at the barrier
    parameter subproblem_tolerance=1e-7 with at most subproblem_max_iterations=200 Newton steps
    per barrier parameter. StationarityOptions verifies feasible local descent before accepting
    a stagnation-based convergence claim.

    An asymptote is a coordinate where a reciprocal model term would diverge.
    Bounds inside these limits keep denominators nonzero.
    Moving the limits changes local curvature in response to the preceding design motion.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Finite-difference steps, step mode, stencils, and row cap of the numerical gradients,
        Jacobians, and Hessians inside bounds; see :class:`~designoptpy.point.DerivativePolicy`.
        The final verification keeps the nominal three-point stencil. Supplied analytic
        providers also serve final verification.
    stationarity : StationarityOptions
        Controls for final verification, active inequalities, and feasible-descent
        linear programs. Verification is enabled by default.
    retain_derivative_records : bool
        False (default) keeps no finite-difference record. True stores in each iteration record
        the :class:`~designoptpy.core.numdiff.DerivativeResult` of the objective gradient
        (``gradient_record``) and of the stacked constraint Jacobian
        (``constraint_jacobian_record``) that the iteration computed by finite differences.
        A record holds the evaluated probe designs, their values, the stencil offsets, the
        requested steps, and the row count. It is None for an analytic callback. The switch is
        independent of history thinning and of the final stationarity check, which keeps no
        record. Tradeoff: a gradient or Jacobian record holds about ``2 n`` rows of ``n``
        coordinates per iteration; iterates, counts, and statuses do not change.
    history_stride : int
        The history retains the first and latest completed iterations, and every history_stride
        iterations. A positive integer.
    history_limit : int | None
        None or a nonnegative cap on retained records; ``0`` keeps no record. The history keeps
        the latest selected records. Retention does not change counts or completed iterations,
        and ``stop_callback`` still sees every completed record.
    retain_evaluations : bool
        True (default) stores in each record's ``evaluation`` the :class:`ObjectiveEvaluation`
        of its point. It comes from the objective call that produced ``objective_value``, so it
        costs no extra row. False stores None.
    retain_derivatives : bool
        True (default) stores in each record's ``linearization`` the objective gradient and the
        constraint Jacobians of the iteration, taken at the design before the iteration, and the
        reciprocal coefficients ``positive_coefficients`` and ``negative_coefficients``. One
        record then keeps about ``n + n * (m + p) + 2 * n * (1 + m)`` more numbers for n
        variables, m inequality residuals, and p equality residuals. False stores None in these
        fields; ``constant`` stays. The finite-difference records follow the separate switch
        ``retain_derivative_records``.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    tolerance : float
        Absolute objective-change convergence tolerance.
    objective_relative_tolerance : float
        Finite nonnegative relative partner of ``tolerance``, default 0. The default rule stops
        when the objective change is at most
        ``tolerance + objective_relative_tolerance * max(|f_previous|, |f_current|)``
        (:func:`~designoptpy.point.objective_change_within_tolerance`). Zero keeps the
        absolute rule bit for bit. A custom ``convergence_function`` receives only ``tolerance``.
    initial_asymptote_fraction : float
        Initial distance of the moving asymptotes from the current design
        point, as a fraction of the variable's bounded range.
    asymptote_update : float
        Shrink factor for changing motion signs. Otherwise, relax distances
        by (1/asymptote_update)**asymptote_relaxation_exponent. In the interval (0, 1], default
        0.7. The value 1 keeps the asymptote distances fixed: this is the classical
        fixed-asymptote configuration without adaptation. It removes the oscillation damping, so
        a run can cycle between two designs until max_iterations; the result then reports that
        iteration limit.
    asymptote_relaxation_exponent : float
        Exponent controlling how aggressively the asymptote distance is
        relaxed based on the sign-change history of the design variables. Finite and
        nonnegative, default 0.5. The value 0 disables relaxation: the distances only contract
        after oscillation and never grow again.
    move_limit_fraction : float
        Fraction blending each asymptote toward the current point to form a move bound;
        larger fractions give smaller allowable moves. In the open interval (0, 1).
    asymptote_distance_bounds : tuple[float, float]
        Smallest and largest asymptote distance from the design, in design widths, default
        ``(0.01, 10.0)``. Two positive finite values in ascending order. The clamp prevents
        extreme reciprocal curvature and nearly linear models.
    raa0 : float
        Regularization of the reciprocal approximations, default 1e-2. Finite and nonnegative.
        Each coordinate adds ``raa0 / w`` (w is the design width) to the derivative weights of
        both its upper and its lower term (module Algorithm step 3). A larger value adds
        curvature where the derivative is small; it lets an interior optimum converge (see the
        module theory). The default is larger than Svanberg's 1e-5, so interior optima of
        normally scaled problems converge, at the cost of slightly more conservative steps. The
        value 0 keeps only the 0.001 terms.
    artificial_linear_cost : float
        Positive finite linear cost c of each artificial variable, default 1000 (Svanberg's
        ``c_i``). It must exceed the subproblem multipliers for the subproblem to keep ``y = 0``.
    artificial_quadratic_cost : float
        Positive finite quadratic cost d of each artificial variable, default 1 (Svanberg's
        ``d_i``).
    subproblem_tolerance : float
        Positive finite final barrier parameter of the interior-point subproblem solver, default
        1e-7.
    subproblem_max_iterations : int
        Maximum number of Newton steps per barrier parameter of the interior-point subproblem
        solver, default 200. A positive integer.
    newton_system : {'full', 'schur'}
        Linear system of each interior-point Newton step, default ``'full'``. ``'full'`` solves
        the (n + m)-square reduced system with an LU factorization, ``O((n + m)**3)`` work per
        step for n free variables and m subproblem rows. ``'schur'`` eliminates the larger
        diagonal block and solves the positive definite ``min(n, m)``-square Schur complement
        with a Cholesky factorization, ``O(min(n, m)**2 * max(n, m))`` work per step (Svanberg's
        ``subsolv`` form). Tradeoff: both give the same Newton direction in exact arithmetic, but
        the rounding differs. Subproblem iterates, Newton step counts, ``residual_norm``, and
        the outer designs can change in the last digits, and a subproblem ``success`` can change
        in a borderline case. The gain grows with ``max(n, m)``; few variables and rows gain
        little.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. A true return value requests termination.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    retain_derivative_records: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    max_iterations: int = 1000
    tolerance: float = 1e-6
    objective_relative_tolerance: float = 0.0
    initial_asymptote_fraction: float = 1.0
    asymptote_update: float = 0.7
    asymptote_relaxation_exponent: float = 0.5
    move_limit_fraction: float = 0.1
    asymptote_distance_bounds: tuple[float, float] = (0.01, 10.0)
    raa0: float = 1e-2
    artificial_linear_cost: float = 1000.0
    artificial_quadratic_cost: float = 1.0
    subproblem_tolerance: float = 1e-7
    subproblem_max_iterations: int = 200
    newton_system: Literal["full", "schur"] = "full"
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate asymptote motion, subproblem controls, and final-verification policies.

        The method requires a positive initial span, a nonnegative finite relaxation exponent,
        a shrink factor in (0, 1], and a move fraction in (0, 1). It also requires ascending
        positive asymptote distance bounds, a nonnegative finite raa0, and positive artificial
        costs and subproblem controls. These limits control reciprocal curvature, keep every
        reciprocal coefficient nonnegative, keep steps away from the model's poles, and keep the
        subproblem an exact penalty problem. The update is defined at both ends of its domains.
        A shrink factor of 1 keeps the asymptote distances fixed, and an exponent of 0 disables
        relaxation.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`MmaOptions`.

        Returns
        -------
        None
            The method validates and initializes this MmaOptions instance in place. It returns no
            value.

        Raises
        ------
        TypeError
            If integer controls, policy objects, newton_system, or stop_callback have
            incompatible types.
        ValueError
            If counts, tolerances, asymptote controls, or newton_system violate their declared
            limits.
        """
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
        if not isinstance(self.retain_derivative_records, bool):
            raise TypeError("retain_derivative_records must be a boolean.")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("retain_evaluations", "retain_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.subproblem_max_iterations, "subproblem_max_iterations", minimum=1)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.objective_relative_tolerance < 0.0 or not np.isfinite(
            self.objective_relative_tolerance
        ):
            raise ValueError("objective_relative_tolerance must be finite and nonnegative.")
        if self.initial_asymptote_fraction <= 0.0 or not np.isfinite(
            self.initial_asymptote_fraction
        ):
            raise ValueError("initial_asymptote_fraction must be finite and positive.")
        if not 0.0 < self.asymptote_update <= 1.0:
            raise ValueError("asymptote_update must lie in (0, 1].")
        if self.asymptote_relaxation_exponent < 0.0 or not np.isfinite(
            self.asymptote_relaxation_exponent
        ):
            raise ValueError("asymptote_relaxation_exponent must be finite and nonnegative.")
        if not 0.0 < self.move_limit_fraction < 1.0:
            raise ValueError("move_limit_fraction must lie in (0, 1).")
        if not isinstance(self.asymptote_distance_bounds, (tuple, list)) or (
            len(self.asymptote_distance_bounds) != 2
        ):
            raise TypeError("asymptote_distance_bounds must hold two values.")
        smallest, largest = (
            _as_real_scalar(value, name="asymptote_distance_bounds")
            for value in self.asymptote_distance_bounds
        )
        if not (np.isfinite(smallest) and np.isfinite(largest) and 0.0 < smallest <= largest):
            raise ValueError(
                "asymptote_distance_bounds must be two positive finite ascending values."
            )
        object.__setattr__(self, "asymptote_distance_bounds", (float(smallest), float(largest)))
        if self.raa0 < 0.0 or not np.isfinite(self.raa0):
            raise ValueError("raa0 must be finite and nonnegative.")
        for name in ("artificial_linear_cost", "artificial_quadratic_cost", "subproblem_tolerance"):
            value = getattr(self, name)
            if value <= 0.0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and positive.")
        if not isinstance(self.newton_system, str):
            raise TypeError("newton_system must be 'full' or 'schur'.")
        object.__setattr__(
            self,
            "newton_system",
            parse_choice(self.newton_system, ("full", "schur"), name="newton_system"),
        )
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


MmaSubproblemSolver = Callable[
    [
        Callable[[FloatArray], FloatArray],
        FloatArray,
        Bounds,
        Callable[[FloatArray], FloatArray],
    ],
    tuple[FloatArray, bool | None],
]
"""Subproblem solver ``(objective, start, bounds, constraint) -> (w, success)``.

The variables are ``w = [x, y]``: the n free design variables and the m artificial variables.
``objective(rows)`` returns ``f0_approx(x) + sum(c * y + d * y**2 / 2)`` for each row of w, shape
``(k,)``. ``constraint(rows)`` returns ``fi_approx(x) - y`` for each row, shape ``(k, m)``; a
feasible w has every entry at most zero. ``start`` is feasible: y holds the positive part of each
approximated constraint at the design. ``bounds`` is ``Bounds([alpha, 0], [beta, inf])``. Return one
finite w inside the bounds, and True, False, or None (no evidence) for success. False stops the
run with NUMERICAL_ERROR; None does not reject a valid w.
"""


@dataclass(frozen=True, slots=True, eq=False)
class MmaSubproblemResult(ImmutableArrayRecord):
    """Hold the solution and solver evidence of one MMA subproblem with artificial variables.

    Attributes
    ----------
    point : FloatArray
        Subproblem design x with shape ``(n_variables,)``, in absolute design coordinates, inside
        the move bounds.
    artificial_variables : FloatArray
        Artificial variables y, one per constraint row (inequalities, then two rows per
        equality). A positive entry means that the subproblem relaxed that approximated
        constraint.
    objective_value : float
        Subproblem objective ``f0_approx(x) + sum(c * y + d * y**2 / 2)`` at the solution.
    success : bool | None
        True when the solver converged. The native solver converges when the largest KKT
        residual is at most ``0.9`` times the final barrier parameter. A custom solver can
        report None (no evidence).
    message : str
        Short termination description.
    iterations : int | None
        Newton steps of the native solver; None for a custom solver.
    residual_norm : float | None
        Largest absolute KKT residual at the final barrier parameter; None for a custom solver.
    barrier_parameter : float | None
        Final barrier parameter epsilon; None for a custom solver.
    multipliers : FloatArray | None
        Constraint multipliers lambda of the native solver; None for a custom solver.
    """

    point: FloatArray
    artificial_variables: FloatArray
    objective_value: float
    success: bool | None
    message: str
    iterations: int | None = None
    residual_norm: float | None = None
    barrier_parameter: float | None = None
    multipliers: FloatArray | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MmaIteration(ConstrainedIteration):
    """Record one Method of Moving Asymptotes (MMA) iteration.

    ``point``, ``objective_value``, and ``constraints`` describe the subproblem design after its
    evaluation with the original model. The record also keeps the asymptotes, move bounds,
    artificial variables, and subproblem output.

    Attributes
    ----------
    lower_asymptote, upper_asymptote : FloatArray
        Asymptotes L and U after the update and the distance clamp, shape (n_variables,). A
        fixed coordinate has no asymptotes, so its entries are NaN.
    lower_bound, upper_bound : FloatArray
        Move bounds alpha and beta of the subproblem, shape (n_variables,); the value of a
        fixed coordinate.
    subproblem : MmaSubproblemResult | None
        Subproblem solution with its artificial variables; None when every coordinate is fixed.
    gradient_record : DerivativeResult | None
        Finite-difference record of the objective gradient at the start of the iteration, kept
        with ``retain_derivative_records=True``; None (default) otherwise, for
        ``gradient_function``, and when every coordinate is fixed. Its ``values[0, 0]`` is the
        gradient.
    constraint_jacobian_record : DerivativeResult | None
        Finite-difference record of the stacked constraint Jacobian at the start of the
        iteration, kept with ``retain_derivative_records=True``; None (default) otherwise, for
        ``jacobian_function``, without constraint residuals, and when every coordinate is
        fixed. Its ``values[0]`` holds the inequality rows followed by the equality rows, and
        ``function_values`` holds the inequality residuals followed by the equality residuals
        of each evaluated design.
    linearization : ConstraintLinearization | None
        Objective gradient and constraint Jacobians of this iteration, taken at the design
        before the iteration (``linearization.point``). None when every coordinate is fixed or
        ``MmaOptions.retain_derivatives`` is False.
    positive_coefficients : FloatArray | None
        Reciprocal coefficients ``p``, shape (1 + n_inequalities, n_variables): the objective
        row, then one row per inequality residual. Fixed coordinates have zero columns. None
        when every coordinate is fixed or ``MmaOptions.retain_derivatives`` is False.
    negative_coefficients : FloatArray | None
        Reciprocal coefficients ``q`` with the layout of ``positive_coefficients``.
    constant : FloatArray | None
        Row constants ``r``, shape (1 + n_inequalities,). None when every coordinate is fixed.

    The coefficients describe the approximation that produced this step. At the design x before
    the iteration, with derivative rows df (objective gradient, then the inequality Jacobian),
    the asymptotes L and U, and the design widths w:

    - ``p_ij = (U_j - x_j)**2 * (max(df_ij, 0) + 0.001 * |df_ij| + raa0 / w_j)``,
    - ``q_ij = (x_j - L_j)**2 * (max(-df_ij, 0) + 0.001 * |df_ij| + raa0 / w_j)``,
    - ``r_i = f_i(x) - sum_j (p_ij / (U_j - x_j) + q_ij / (x_j - L_j))`` over the free
      coordinates.

    Each approximation matches the value and the gradient at x:
    ``r_i + sum_j (p_ij / (U_j - x_j) + q_ij / (x_j - L_j)) = f_i(x)`` and
    ``p_ij / (U_j - x_j)**2 - q_ij / (x_j - L_j)**2 = df_ij``. Equality rows are linearized
    separately and are not part of these arrays.
    """

    lower_asymptote: FloatArray
    upper_asymptote: FloatArray
    lower_bound: FloatArray
    upper_bound: FloatArray
    subproblem: MmaSubproblemResult | None
    gradient_record: DerivativeResult | None = None
    constraint_jacobian_record: DerivativeResult | None = None
    linearization: ConstraintLinearization | None = None
    positive_coefficients: FloatArray | None = None
    negative_coefficients: FloatArray | None = None
    constant: FloatArray | None = None


@account_evaluations
def method_of_moving_asymptotes(
    problem: OptimizationProblem,
    *,
    options: MmaOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    subproblem_solver: MmaSubproblemSolver | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> ConstrainedOptimizationResult:
    """Solve a smooth constrained objective with Method of Moving Asymptotes (MMA) approximations.

    The method needs one continuous initial point, finite bounds, and analytic or bounded
    numerical gradients and Jacobians. It constructs reciprocal objective and inequality rows with
    linearized equalities. It solves Svanberg's subproblem with artificial variables, by default
    with the native interior-point method, unless subproblem_solver replaces it. The subproblem is
    always feasible, so an inconsistent linearization does not end the run; the final feasibility
    signal reports an infeasible result. The method returns accepted endpoints, actual residuals,
    counts, and retained :class:`MmaIteration` records. Adaptive, clamped asymptotes control
    reciprocal curvature and the region of each local approximation. Fixed coordinates keep their
    value and do not enter the subproblem.

    An asymptote is a coordinate where a reciprocal model term would diverge.
    Moving these limits changes local curvature while keeping each trial safely away from a zero
    denominator.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : MmaOptions | None
        Asymptote initialization and updates, move bounds, subproblem budgets,
        convergence, and outer iteration controls. If omitted, the method uses
        :class:`MmaOptions` defaults.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback for the
        supplied scalar objective. The callback returns one finite real component per variable;
        the method flattens the result to shape ``(n_variables,)``.
        If omitted, the method uses bound-aware finite differences under derivative_policy.
    jacobian_function : JacobianFunction | None
        Optional ``(problem, copied_point) -> (inequality, equality)`` callback.
        The callback returns finite real Jacobian matrices with one residual per row and
        one variable per column. An absent family has shape ``(0, n_variables)``.
        If omitted, the method uses bound-aware finite differences under derivative_policy.
    subproblem_solver : MmaSubproblemSolver | None
        Optional ``(objective, start, bounds, constraint) -> (w, success)`` callback in the
        variables ``w = [x, y]`` of the free design coordinates and the artificial variables
        (see :data:`MmaSubproblemSolver`). The callback returns one finite w inside the bounds;
        otherwise the method raises ValueError. A reported failure (``success`` False) stops the
        run with NUMERICAL_ERROR. If omitted, the method uses the native primal-dual
        interior-point method.
    convergence_function : ConvergenceFunction | None
        Optional ``(state) -> bool`` stop rule that replaces the objective-change rule.
        ``state`` is a :class:`~designoptpy.point.ConvergenceState` with the iteration (from
        one), the accepted design ``point`` and the design ``starting_point`` before the
        iteration (equal after a zero step), their evaluator scalars, ``tolerance`` of the
        options, and the one-row residuals at ``point`` in ``constraints``. A true decision at a
        feasible design triggers final verification.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design, objective, constraint residuals, status, evaluation counts, and the
        retained :class:`MmaIteration` records. The status is CONVERGED when the stopping rule
        and feasibility hold and the final stationarity check passes. It is STALLED when that
        check fails, NUMERICAL_ERROR after a failed subproblem, and NO_REPRESENTABLE_PROGRESS
        after a rounded asymptote or move-bound collision. It is INFEASIBLE or
        NO_FEASIBLE_STEP when every coordinate is fixed (see the module docstring). The other
        statuses are STOPPED and MAX_ITERATIONS. MAX_EVALUATIONS means that the evaluation budget
        denied a batch, also one of the stationarity check. The subproblem is always feasible,
        so an inconsistent linearization does not stop the run. A budget stop keeps the last
        accepted design. A denied initial objective batch gives the initial
        design, a NaN objective, and ``final_constraints=None``; a denied initial constraint
        batch keeps the observed start objective with ``final_constraints=None`` and
        ``feasible=None``.

    Raises
    ------
    ValueError
        The bounds are infinite, or a subproblem solver returns an invalid design.
    """

    options = MmaOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = _objective_evaluator(problem)
    # The asymptotes lie a multiple of the design width from the design, so MMA needs finite
    # bounds.
    _require_finite_bounds(problem)
    current = _single_initial_point(problem)
    # Evaluate the start: the objective batch, then the constraint batch.
    initial_objective_value = float("nan")
    try:
        initial_objective_value, current_evaluation = _objective_observation(
            evaluator, current, options.retain_evaluations
        )
        current_constraints = constraints(current)
    except EvaluationBudgetExceededError as error:
        # The start has no complete evaluation, so no step is taken. A denied objective batch
        # leaves the objective NaN. A denied constraint batch keeps the observed objective,
        # because the budget already charged that row; the residuals stay unavailable.
        return _constrained_result(
            problem,
            current,
            initial_objective_value,
            initial_objective_value,
            None,
            [],
            OptimizationStatus.MAX_EVALUATIONS,
            _budget_message(error),
            evaluator,
            n_iterations=0,
        )
    current_objective_value = initial_objective_value
    width = problem.bounds.width
    free = width > 0.0
    smallest_distance, largest_distance = options.asymptote_distance_bounds
    previous_one = current.copy()
    previous_two = current.copy()
    lower_asymptote = current - options.initial_asymptote_fraction * width
    upper_asymptote = current + options.initial_asymptote_fraction * width
    initial_gradient: FloatArray | None = None
    history: list[ConstrainedIteration] = []
    completed_iterations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    try:
        for iteration in range(1, options.max_iterations + 1):
            if not np.any(free):
                # Without a free coordinate no step exists. Apply the stopping rule once at the
                # unchanged design, without derivatives or a subproblem.
                criterion_passed = _constrained_has_converged(
                    current,
                    current,
                    current_objective_value,
                    current_objective_value,
                    current_constraints,
                    iteration,
                    options.tolerance,
                    convergence_function,
                    require_feasible=False,
                    relative_tolerance=options.objective_relative_tolerance,
                )
                fixed_record = MmaIteration(
                    iteration=iteration,
                    point=current.copy(),
                    objective_value=current_objective_value,
                    evaluation=current_evaluation,
                    constraints=current_constraints,
                    lower_asymptote=np.full(current.size, np.nan),
                    upper_asymptote=np.full(current.size, np.nan),
                    lower_bound=current.copy(),
                    upper_bound=current.copy(),
                    subproblem=None,
                )
                history.append(fixed_record)
                completed_iterations = iteration
                _retain_history(history, options.history_stride, options.history_limit)
                if options.stop_callback is not None and options.stop_callback(fixed_record):
                    status = OptimizationStatus.STOPPED
                    message = "Stopped by callback."
                elif criterion_passed and bool(current_constraints.feasible()[0]):
                    status = OptimizationStatus.CONVERGED
                    message = "Every coordinate is fixed, and the stopping rule passes."
                elif criterion_passed:
                    # The rule passed, but the fixed design is infeasible.
                    status = OptimizationStatus.INFEASIBLE
                    message = "Every coordinate is fixed, and the fixed design is infeasible."
                else:
                    # The rule did not pass, and no step exists.
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "Every coordinate is fixed, and the stopping rule does not pass."
                break

            # 1. Estimate the objective gradient and the constraint Jacobians.
            policy = options.derivative_policy
            objective_gradient, gradient_record = _gradient(
                evaluator.scalar,
                current,
                policy.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=current_objective_value,
                typical_x=policy.typical_x,
                objective_rows=evaluator.values,
                stencil=policy.first_derivative_stencil,
                relative_points=policy.gradient_relative_points,
                use_relative_step_size=policy.use_relative_step_size,
                evaluation_batch_size=policy.evaluation_batch_size,
                retain_record=options.retain_derivative_records,
            )
            evaluator.gradient_evaluations += 1
            if initial_gradient is None:
                initial_gradient = objective_gradient.copy()
            # The residuals of the current design are the base value of the Jacobian stencil.
            inequality_jacobian, equality_jacobian, constraint_jacobian_record = _jacobians(
                problem,
                current,
                current_constraints,
                jacobian_function,
                policy,
                policy.first_derivative_stencil,
                relative_points=policy.jacobian_relative_points,
                retain_record=options.retain_derivative_records,
            )

            # 2. Adjust the asymptotes from the signs of successive design changes, then clamp
            # each distance to asymptote_distance_bounds design widths. A fixed coordinate has
            # zero width, so its internal asymptotes stay at its value; the subproblem and the
            # records omit them.
            if iteration > 2:
                oscillating = np.sign(current - previous_one) != np.sign(
                    previous_one - previous_two
                )
                relax = (1.0 / options.asymptote_update) ** options.asymptote_relaxation_exponent
                factor = np.where(oscillating, options.asymptote_update, relax)
                lower_asymptote = current - factor * (previous_one - lower_asymptote)
                upper_asymptote = current + factor * (upper_asymptote - previous_one)
            else:
                lower_asymptote = current - options.initial_asymptote_fraction * width
                upper_asymptote = current + options.initial_asymptote_fraction * width
            lower_asymptote = np.minimum(
                np.maximum(lower_asymptote, current - largest_distance * width),
                current - smallest_distance * width,
            )
            upper_asymptote = np.maximum(
                np.minimum(upper_asymptote, current + largest_distance * width),
                current + smallest_distance * width,
            )

            # Intersect the design bounds with the allowed asymptote move region.
            lower = np.maximum(
                (1.0 - options.move_limit_fraction) * lower_asymptote
                + options.move_limit_fraction * current,
                problem.bounds.lower,
            )
            upper = np.minimum(
                (1.0 - options.move_limit_fraction) * upper_asymptote
                + options.move_limit_fraction * current,
                problem.bounds.upper,
            )

            # A rounded pole or move-bound collision leaves no representable reciprocal
            # subproblem. Check before the divisions, which would otherwise give infinite terms.
            if not (
                np.all(np.isfinite(lower_asymptote[free]))
                and np.all(np.isfinite(upper_asymptote[free]))
                and np.all(lower_asymptote[free] < current[free])
                and np.all(upper_asymptote[free] > current[free])
                and np.all(lower[free] > lower_asymptote[free])
                and np.all(upper[free] < upper_asymptote[free])
                and np.all(lower[free] < upper[free])
            ):
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "A rounded asymptote or move bound leaves no reciprocal subproblem."
                break

            # 3-4. Build the separable approximations and the linearized equality rows in the free
            # coordinates.
            model = _mma_model(
                current[free],
                np.concatenate(
                    ([current_objective_value], current_constraints.inequality.reshape(-1))
                ),
                np.vstack((objective_gradient, inequality_jacobian))[:, free],
                current_constraints.equality.reshape(-1),
                equality_jacobian[:, free],
                lower_asymptote[free],
                upper_asymptote[free],
                width[free],
                options,
            )
            # 5-6. Solve the subproblem with artificial variables.
            evaluator.subproblem_evaluations += 1
            subproblem = _solve_mma_subproblem(
                model, current[free], lower[free], upper[free], options, subproblem_solver
            )
            if subproblem.success is False:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The MMA subproblem solver did not report success: " + subproblem.message
                break
            # 7. Evaluate the original model at the subproblem design.
            candidate = current.copy()
            candidate[free] = subproblem.point
            candidate = problem.bounds.clip(candidate)[0]
            next_objective_value, next_evaluation = _objective_observation(
                evaluator, candidate, options.retain_evaluations
            )
            next_constraints = constraints(candidate)
            # The reciprocal rows of the objective and the inequalities, scattered to full width;
            # fixed coordinates get zero columns. The constants always stay in the record.
            inequality_count = current_constraints.inequality.shape[1]
            positive_coefficients: FloatArray | None = None
            negative_coefficients: FloatArray | None = None
            linearization: ConstraintLinearization | None = None
            if options.retain_derivatives:
                positive_coefficients = np.zeros((1 + inequality_count, current.size))
                negative_coefficients = np.zeros((1 + inequality_count, current.size))
                positive_coefficients[:, free] = np.vstack(
                    (model.objective_positive, model.positive[:inequality_count])
                )
                negative_coefficients[:, free] = np.vstack(
                    (model.objective_negative, model.negative[:inequality_count])
                )
                linearization = ConstraintLinearization(
                    point=current,
                    objective_gradient=objective_gradient,
                    inequality_jacobian=inequality_jacobian,
                    equality_jacobian=equality_jacobian,
                )
            record = MmaIteration(
                iteration=iteration,
                point=candidate.copy(),
                objective_value=next_objective_value,
                evaluation=next_evaluation,
                constraints=next_constraints,
                # A fixed coordinate has no asymptotes; NaN marks it in the record.
                lower_asymptote=np.where(free, lower_asymptote, np.nan),
                upper_asymptote=np.where(free, upper_asymptote, np.nan),
                lower_bound=lower.copy(),
                upper_bound=upper.copy(),
                subproblem=subproblem,
                gradient_record=gradient_record,
                constraint_jacobian_record=constraint_jacobian_record,
                linearization=linearization,
                positive_coefficients=positive_coefficients,
                negative_coefficients=negative_coefficients,
                constant=np.concatenate(
                    ([model.objective_constant], model.constant[:inequality_count])
                ),
            )
            history.append(record)
            completed_iterations = iteration
            converged = _constrained_has_converged(
                current,
                candidate,
                current_objective_value,
                next_objective_value,
                next_constraints,
                iteration,
                options.tolerance,
                convergence_function,
                require_feasible=True,
                relative_tolerance=options.objective_relative_tolerance,
            )
            previous_two, previous_one = previous_one, current
            current, current_objective_value, current_constraints = (
                candidate,
                next_objective_value,
                next_constraints,
            )
            current_evaluation = next_evaluation
            _retain_history(history, options.history_stride, options.history_limit)
            # The callback sees every completed record, also when the history keeps none.
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if converged:
                status = OptimizationStatus.CONVERGED
                message = "MMA objective and feasibility tolerances are satisfied."
                break
    except EvaluationBudgetExceededError as error:
        # A budget stop keeps the last accepted design, its residuals, and its history.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
    return _constrained_result(
        problem,
        current,
        current_objective_value,
        initial_objective_value,
        current_constraints,
        history,
        status,
        message,
        evaluator,
        n_iterations=completed_iterations,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        stationarity=options.stationarity,
        initial_gradient=initial_gradient,
    )


@dataclass(frozen=True, slots=True)
class _MmaModel:
    """Hold one separable MMA subproblem in its free coordinates.

    Every approximation has the form ``r + sum(p / (U - x) + q / (x - L)) + a @ x``. The
    objective row has no linear term. The constraint rows are the reciprocal inequality rows,
    then two linear rows ``h_lin(x) <= 0`` and ``-h_lin(x) <= 0`` per linearized equality.

    Attributes
    ----------
    objective_positive, objective_negative : FloatArray
        Nonnegative objective coefficients p0 and q0, shape (n,).
    objective_constant : float
        Objective constant r0.
    positive, negative, linear : FloatArray
        Constraint coefficients P, Q (nonnegative), and A, shape (m, n).
    constant : FloatArray
        Constraint constants R, shape (m,).
    lower_asymptote, upper_asymptote : FloatArray
        Asymptotes L and U, shape (n,).
    linear_cost, quadratic_cost : FloatArray
        Artificial-variable costs c and d, shape (m,).
    """

    objective_positive: FloatArray
    objective_negative: FloatArray
    objective_constant: float
    positive: FloatArray
    negative: FloatArray
    linear: FloatArray
    constant: FloatArray
    lower_asymptote: FloatArray
    upper_asymptote: FloatArray
    linear_cost: FloatArray
    quadratic_cost: FloatArray


def _assemble_model(
    positive: FloatArray,
    negative: FloatArray,
    constant: FloatArray,
    equality_values: FloatArray,
    equality_gradients: FloatArray,
    center: FloatArray,
    lower_asymptote: FloatArray,
    upper_asymptote: FloatArray,
    options: MmaOptions,
) -> _MmaModel:
    """Combine reciprocal rows and linearized equalities into one subproblem model.

    Row zero of ``positive``, ``negative``, and ``constant`` is the objective; later rows are
    inequalities. The linearized equality ``h + J @ (x - center)`` becomes two linear rows. They
    are ``(h - J @ center) + J @ x <= 0`` and ``-(h - J @ center) - J @ x <= 0``.

    Parameters
    ----------
    positive, negative : FloatArray
        Nonnegative reciprocal coefficients, shape (1 + n_inequalities, n).
    constant : FloatArray
        Row constants, shape (1 + n_inequalities,).
    equality_values : FloatArray
        Equality residuals at ``center``, shape (n_equalities,).
    equality_gradients : FloatArray
        Equality gradients at ``center``, shape (n_equalities, n).
    center : FloatArray
        Linearization point, shape (n,).
    lower_asymptote, upper_asymptote : FloatArray
        Asymptotes, shape (n,).
    options : MmaOptions
        Source of the artificial-variable costs.

    Returns
    -------
    _MmaModel
        Subproblem model with ``n_inequalities + 2 * n_equalities`` constraint rows.
    """
    dimension = center.size
    inequality_count = constant.size - 1
    equality_count = equality_values.size
    equality_constant = equality_values - equality_gradients @ center
    zeros = np.zeros((2 * equality_count, dimension))
    rows = inequality_count + 2 * equality_count
    return _MmaModel(
        objective_positive=positive[0].copy(),
        objective_negative=negative[0].copy(),
        objective_constant=float(constant[0]),
        positive=np.vstack((positive[1:], zeros)),
        negative=np.vstack((negative[1:], zeros)),
        linear=np.vstack(
            (np.zeros((inequality_count, dimension)), equality_gradients, -equality_gradients)
        ),
        constant=np.concatenate((constant[1:], equality_constant, -equality_constant)),
        lower_asymptote=lower_asymptote.copy(),
        upper_asymptote=upper_asymptote.copy(),
        linear_cost=np.full(rows, options.artificial_linear_cost),
        quadratic_cost=np.full(rows, options.artificial_quadratic_cost),
    )


def _mma_model(
    point: FloatArray,
    values: FloatArray,
    derivatives: FloatArray,
    equality_values: FloatArray,
    equality_gradients: FloatArray,
    lower_asymptote: FloatArray,
    upper_asymptote: FloatArray,
    width: FloatArray,
    options: MmaOptions,
) -> _MmaModel:
    """Build the MMA approximations at the current design in the free coordinates.

    Each objective and inequality row gets the coefficients of Svanberg (2007) from its
    derivative df. The coefficients are ``p = (U - x)**2 * (max(df, 0) + common)`` and
    ``q = (x - L)**2 * (max(-df, 0) + common)``. The common weight is
    ``common = 0.001 * abs(df) + raa0 / width``, and the constant is
    ``r = f - sum(p / (U - x) + q / (x - L))``. The common weight cancels in the gradient, so the
    approximation matches the value and the gradient at x. It adds curvature, so the
    approximation is strictly convex between the asymptotes for ``raa0 > 0`` (see the module
    theory).

    Parameters
    ----------
    point : FloatArray
        Free coordinates of the current design, shape (n,).
    values : FloatArray
        Objective value followed by the inequality residuals, shape (1 + n_inequalities,).
    derivatives : FloatArray
        Objective gradient followed by the inequality Jacobian rows, free columns only.
    equality_values : FloatArray
        Equality residuals, shape (n_equalities,).
    equality_gradients : FloatArray
        Equality Jacobian, free columns only, shape (n_equalities, n).
    lower_asymptote, upper_asymptote : FloatArray
        Asymptotes of the free coordinates, shape (n,).
    width : FloatArray
        Positive design widths of the free coordinates, shape (n,).
    options : MmaOptions
        Source of raa0 and of the artificial-variable costs.

    Returns
    -------
    _MmaModel
        Subproblem model in the free coordinates.
    """
    upper_distance = upper_asymptote - point
    lower_distance = point - lower_asymptote
    derivative_plus = np.maximum(derivatives, 0.0)
    derivative_minus = np.maximum(-derivatives, 0.0)
    common = 0.001 * (derivative_plus + derivative_minus) + options.raa0 / width
    positive = (derivative_plus + common) * upper_distance**2
    negative = (derivative_minus + common) * lower_distance**2
    constant = values - np.sum(positive / upper_distance + negative / lower_distance, axis=1)
    return _assemble_model(
        positive,
        negative,
        constant,
        equality_values,
        equality_gradients,
        point,
        lower_asymptote,
        upper_asymptote,
        options,
    )


def _approximation(model: _MmaModel, point: FloatArray) -> FloatArray:
    """Return ``R + P @ (1 / (U - x)) + Q @ (1 / (x - L)) + A @ x`` for every constraint row.

    Parameters
    ----------
    model : _MmaModel
        Method of moving asymptotes model with one coefficient row per constraint.
    point : FloatArray
        Finite vector with shape (n_variables,), strictly between the model's lower and upper
        asymptotes.

    Returns
    -------
    FloatArray
        Constraint approximation vector with shape (n_constraints,). Reciprocal terms are singular
        at either asymptote.
    """
    return (
        model.constant
        + model.positive @ (1.0 / (model.upper_asymptote - point))
        + model.negative @ (1.0 / (point - model.lower_asymptote))
        + model.linear @ point
    )


def _objective_approximation(model: _MmaModel, point: FloatArray) -> float:
    """Return the objective approximation ``r0 + p0 @ (1 / (U - x)) + q0 @ (1 / (x - L))``.

    Parameters
    ----------
    model : _MmaModel
        Method of moving asymptotes model containing objective reciprocal coefficients.
    point : FloatArray
        Finite vector with shape (n_variables,), strictly between the model's lower and upper
        asymptotes.

    Returns
    -------
    float
        Scalar objective approximation. Reciprocal terms are singular at either asymptote.
    """
    return float(
        model.objective_constant
        + model.objective_positive @ (1.0 / (model.upper_asymptote - point))
        + model.objective_negative @ (1.0 / (point - model.lower_asymptote))
    )


@dataclass(frozen=True, slots=True)
class _KktTerms:
    """Hold the intermediate terms of the KKT residual at one interior-point state.

    The Newton step at the same state needs these terms again. It reads them from this record
    instead of computing the matrix-vector products a second time.

    Attributes
    ----------
    upper_distance, lower_distance : FloatArray
        Asymptote distances ``U - x`` and ``x - L``, shape (n,).
    weighted_positive, weighted_negative : FloatArray
        Weighted coefficients ``p0 + P.T @ lam`` and ``q0 + Q.T @ lam``, shape (n,).
    linear_multipliers : FloatArray
        Linear multiplier term ``A.T @ lam``, shape (n,).
    approximation : FloatArray
        Constraint approximation ``g(x)``, shape (m,).
    """

    upper_distance: FloatArray
    lower_distance: FloatArray
    weighted_positive: FloatArray
    weighted_negative: FloatArray
    linear_multipliers: FloatArray
    approximation: FloatArray


def _kkt_residual(
    model: _MmaModel,
    alpha: FloatArray,
    beta: FloatArray,
    state: tuple[FloatArray, ...],
    epsilon: float,
) -> tuple[FloatArray, _KktTerms]:
    """Return the perturbed Karush-Kuhn-Tucker (KKT) residual of the MMA subproblem.

    The function stacks the stationarity residuals in x and y, the constraint residual
    ``g(x) - y + s``, and the four complementarity residuals minus epsilon into one vector (see
    :func:`_interior_point_subproblem`). It also returns the intermediate terms, which do not
    depend on epsilon, so the Newton step at this state can reuse them.

    Parameters
    ----------
    model : _MmaModel
        Subproblem model.
    alpha, beta : FloatArray
        Move bounds, shape (n,).
    state : tuple[FloatArray, ...]
        The variables ``(x, y, lam, s, xi, eta, mu)``.
    epsilon : float
        Barrier parameter.

    Returns
    -------
    residual : FloatArray
        Residual vector of length ``3 * n + 4 * m``, in the order listed above.
    terms : _KktTerms
        Asymptote distances, weighted coefficients, the linear multiplier term, and the
        constraint approximation at this state.
    """
    x, y, lam, s, xi, eta, mu = state
    terms = _KktTerms(
        upper_distance=model.upper_asymptote - x,
        lower_distance=x - model.lower_asymptote,
        weighted_positive=model.objective_positive + model.positive.T @ lam,
        weighted_negative=model.objective_negative + model.negative.T @ lam,
        linear_multipliers=model.linear.T @ lam,
        approximation=_approximation(model, x),
    )
    residual = np.concatenate(
        (
            terms.weighted_positive / terms.upper_distance**2
            - terms.weighted_negative / terms.lower_distance**2
            + terms.linear_multipliers
            - xi
            + eta,
            model.linear_cost + model.quadratic_cost * y - lam - mu,
            terms.approximation - y + s,
            xi * (x - alpha) - epsilon,
            eta * (beta - x) - epsilon,
            mu * y - epsilon,
            lam * s - epsilon,
        )
    )
    return residual, terms


def _interior_point_subproblem(
    model: _MmaModel,
    alpha: FloatArray,
    beta: FloatArray,
    tolerance: float,
    max_iterations: int,
    newton_system: Literal["full", "schur"] = "full",
) -> MmaSubproblemResult:
    """Solve the MMA subproblem with a primal-dual interior-point method.

    The function minimizes ``f0_approx(x) + sum(c * y + d * y**2 / 2)`` subject to
    ``fi_approx(x) - y <= 0``, ``alpha <= x <= beta``, and ``y >= 0``. It follows the barrier
    parameters 1, 0.1, ... down to the first one at most ``tolerance``. At each parameter, it takes
    Newton steps on the perturbed KKT conditions until the largest residual is at most
    ``0.9 * epsilon`` or ``max_iterations`` steps are done. The method follows Svanberg's
    ``subsolv``.

    Parameters
    ----------
    model : _MmaModel
        Separable convex subproblem with nonnegative P and Q.
    alpha, beta : FloatArray
        Move bounds strictly between the asymptotes, with ``alpha < beta``, shape (n,).
    tolerance : float
        Positive final barrier parameter.
    max_iterations : int
        Positive number of Newton steps per barrier parameter.
    newton_system : {'full', 'schur'}
        How each Newton step solves the reduced system (see Notes). ``'full'`` (default) solves
        the (n + m)-square system with an LU factorization. ``'schur'`` solves the smaller
        positive definite Schur-complement system with a Cholesky factorization.

    Returns
    -------
    MmaSubproblemResult
        Design x, artificial variables y, subproblem objective, and solver evidence.
        ``success`` is True when the largest residual at the final barrier parameter is at
        most ``0.9`` times that parameter.

    Notes
    -----
    Variables: design x, artificial y, constraint multipliers lam, constraint slacks s, and bound
    multipliers xi (lower), eta (upper), and mu (``y >= 0``). The perturbed KKT conditions are::

        dL/dx = psi'(x) + A.T @ lam - xi + eta = 0,
            psi'(x) = (p0 + P.T @ lam) / (U - x)**2 - (q0 + Q.T @ lam) / (x - L)**2
        dL/dy = c + d * y - lam - mu = 0
        g(x) - y + s = 0
        xi * (x - alpha) = eta * (beta - x) = mu * y = lam * s = epsilon.

    Eliminating xi, eta, mu, s, and y from the Newton equations leaves
    ``[[diag(Dx), J.T], [J, -diag(Dlam)]] @ [dx; dlam] = right side``. Here J is the Jacobian of g.
    The diagonal terms are ``Dx = 2 (p0 + P.T lam) / (U - x)**3 + 2 (q0 + Q.T lam) / (x - L)**3 +
    xi / (x - alpha) + eta / (beta - x)``, ``Dy = d + mu / y``, and ``Dlam = s / lam + 1 / Dy``.
    All diagonal entries are positive, so the matrix is symmetric quasi-definite and the system
    has a unique solution. The subproblem is convex, so its KKT point is its global minimizer.

    Both diagonal blocks are diagonal, so either block can be eliminated. Write the right side as
    ``[b_x; b_lam]``. For ``m <= n``, the first row gives ``dx = (b_x - J.T @ dlam) / Dx``, and the
    second row then gives ``(diag(Dlam) + J @ diag(1 / Dx) @ J.T) @ dlam = J @ (b_x / Dx) - b_lam``.
    For ``m > n``, the second row gives ``dlam = (J @ dx - b_lam) / Dlam``, and the first row then
    gives ``(diag(Dx) + J.T @ diag(1 / Dlam) @ J) @ dx = b_x + J.T @ (b_lam / Dlam)``. Each
    reduced matrix is a Schur complement, and it is symmetric positive definite, because its
    diagonal part is positive and the added product is positive semidefinite. Svanberg's
    ``subsolv`` uses the same elimination. With ``newton_system='schur'``, the function solves
    the Schur system by a Cholesky factorization. This lowers the work per Newton step from
    ``O((n + m)**3)`` to ``O(min(n, m)**2 * max(n, m))``, and the memory from ``O((n + m)**2)``
    to ``O(n * m + min(n, m)**2)``. Tradeoff: the direction is the same in exact arithmetic, but
    the rounding differs. Iterates, iteration counts, and ``residual_norm`` can change in the last
    digits, and ``success`` can change in a borderline case. A Cholesky factorization that fails
    reports the system as singular.
    """
    dimension = alpha.size
    rows = model.constant.size
    linear_cost = model.linear_cost
    quadratic_cost = model.quadratic_cost

    # Start strictly inside every bound with positive multipliers and slacks.
    x = 0.5 * (alpha + beta)
    y = np.ones(rows)
    lam = np.ones(rows)
    s = np.ones(rows)
    xi = np.maximum(1.0, 1.0 / (x - alpha))
    eta = np.maximum(1.0, 1.0 / (beta - x))
    mu = np.maximum(1.0, linear_cost / 2.0)
    state: tuple[FloatArray, ...] = (x, y, lam, s, xi, eta, mu)

    # Follow the barrier parameters 1, 0.1, ..., down to the first one at most tolerance.
    level = 0
    epsilon = 1.0
    iterations = 0
    message = "interior-point barrier path completed"
    while True:
        residual, terms = _kkt_residual(model, alpha, beta, state, epsilon)
        level_iterations = 0
        while float(np.max(np.abs(residual))) > 0.9 * epsilon and level_iterations < max_iterations:
            level_iterations += 1
            iterations += 1
            x, y, lam, s, xi, eta, mu = state

            # Solve the reduced Newton system for dx and dlam. The residual of this state already
            # holds the distances and the matrix-vector products.
            upper_distance = terms.upper_distance
            lower_distance = terms.lower_distance
            weighted_positive = terms.weighted_positive
            weighted_negative = terms.weighted_negative
            design_diagonal = (
                2.0 * weighted_positive / upper_distance**3
                + 2.0 * weighted_negative / lower_distance**3
                + xi / (x - alpha)
                + eta / (beta - x)
            )
            design_residual = (
                weighted_positive / upper_distance**2
                - weighted_negative / lower_distance**2
                + terms.linear_multipliers
                - epsilon / (x - alpha)
                + epsilon / (beta - x)
            )
            artificial_diagonal = quadratic_cost + mu / y
            artificial_residual = linear_cost + quadratic_cost * y - lam - epsilon / y
            jacobian = (
                model.positive / upper_distance**2
                - model.negative / lower_distance**2
                + model.linear
            )
            multiplier_residual = terms.approximation - y + epsilon / lam
            multiplier_diagonal = s / lam + 1.0 / artificial_diagonal
            design_right_side = -design_residual
            multiplier_right_side = -multiplier_residual - artificial_residual / artificial_diagonal
            try:
                if newton_system == "schur" and rows <= dimension:
                    # Eliminate dx (Schur complement of the design block): the system
                    # (diag(Dlam) + J diag(1/Dx) J.T) dlam = J (b_x / Dx) - b_lam has m rows.
                    schur = (jacobian / design_diagonal) @ jacobian.T
                    schur[np.diag_indices(rows)] += multiplier_diagonal
                    reduced_right_side = (
                        jacobian @ (design_right_side / design_diagonal) - multiplier_right_side
                    )
                    factor = cho_factor(schur, check_finite=False)
                    dlam = cho_solve(factor, reduced_right_side, check_finite=False)
                    dx = (design_right_side - jacobian.T @ dlam) / design_diagonal
                elif newton_system == "schur":
                    # Eliminate dlam (Schur complement of the multiplier block): the system
                    # (diag(Dx) + J.T diag(1/Dlam) J) dx = b_x + J.T (b_lam / Dlam) has n rows.
                    schur = (jacobian.T / multiplier_diagonal) @ jacobian
                    schur[np.diag_indices(dimension)] += design_diagonal
                    reduced_right_side = design_right_side + jacobian.T @ (
                        multiplier_right_side / multiplier_diagonal
                    )
                    factor = cho_factor(schur, check_finite=False)
                    dx = cho_solve(factor, reduced_right_side, check_finite=False)
                    dlam = (jacobian @ dx - multiplier_right_side) / multiplier_diagonal
                else:
                    matrix = np.zeros((dimension + rows, dimension + rows))
                    # Write both diagonal blocks by index; the other block entries stay zero.
                    matrix[np.diag_indices(dimension + rows)] = np.concatenate(
                        (design_diagonal, -multiplier_diagonal)
                    )
                    matrix[:dimension, dimension:] = jacobian.T
                    matrix[dimension:, :dimension] = jacobian
                    newton = np.linalg.solve(
                        matrix, np.concatenate((design_right_side, multiplier_right_side))
                    )
                    dx = newton[:dimension]
                    dlam = newton[dimension:]
            except np.linalg.LinAlgError:
                message = "the reduced Newton system is singular"
                residual = np.full_like(residual, np.inf)
                break
            dy = (dlam - artificial_residual) / artificial_diagonal
            dxi = -xi + epsilon / (x - alpha) - xi * dx / (x - alpha)
            deta = -eta + epsilon / (beta - x) + eta * dx / (beta - x)
            dmu = -mu + epsilon / y - mu * dy / y
            ds = -s + epsilon / lam - s * dlam / lam

            # Keep positive variables positive and x strictly inside the move bounds: at most 99
            # percent of the distance to zero (the fraction-to-the-boundary rule).
            positive = np.concatenate((y, lam, s, xi, eta, mu))
            change = np.concatenate((dy, dlam, ds, dxi, deta, dmu))
            ratio = np.concatenate(
                (-1.01 * change / positive, -1.01 * dx / (x - alpha), 1.01 * dx / (beta - x))
            )
            step_length = 1.0 / max(1.0, float(np.max(ratio)))

            # Halve the step until the residual norm decreases.
            residual_norm = float(np.linalg.norm(residual))
            directions = (dx, dy, dlam, ds, dxi, deta, dmu)
            for _ in range(50):
                trial = tuple(
                    value + step_length * direction
                    for value, direction in zip(state, directions, strict=True)
                )
                trial_residual, trial_terms = _kkt_residual(model, alpha, beta, trial, epsilon)
                if float(np.linalg.norm(trial_residual)) < residual_norm:
                    break
                step_length /= 2.0
            state = trial
            residual, terms = trial_residual, trial_terms
        if not np.all(np.isfinite(residual)) or epsilon <= tolerance:
            break
        level += 1
        epsilon = 10.0 ** (-level)

    # Only the last barrier level describes the returned point.
    largest_residual = float(np.max(np.abs(residual)))
    converged = bool(largest_residual <= 0.9 * epsilon)
    if not converged and message == "interior-point barrier path completed":
        message = (
            f"the largest KKT residual {largest_residual:.3g} exceeds 0.9 times the final "
            f"barrier parameter {epsilon:.3g}"
        )
    x, y, lam = state[0], state[1], state[2]
    value = (
        _objective_approximation(model, x)
        + float(linear_cost @ y)
        + float(quadratic_cost @ (y**2)) / 2.0
    )
    return MmaSubproblemResult(
        point=x.copy(),
        artificial_variables=y.copy(),
        objective_value=value,
        success=converged,
        message=message,
        iterations=iterations,
        residual_norm=largest_residual,
        barrier_parameter=epsilon,
        multipliers=lam.copy(),
    )


def _callback_subproblem(
    model: _MmaModel,
    design: FloatArray,
    alpha: FloatArray,
    beta: FloatArray,
    solver: MmaSubproblemSolver,
) -> MmaSubproblemResult:
    """Solve the MMA subproblem with a caller-supplied bounded solver in ``w = [x, y]``.

    The function passes the subproblem objective and constraint callbacks, a feasible start, and
    the bounds to ``solver`` (see :data:`MmaSubproblemSolver`). It checks that the solver returns
    one finite w inside the bounds.

    Parameters
    ----------
    model : _MmaModel
        Subproblem model.
    design : FloatArray
        Current design in the subproblem coordinates, shape (n,).
    alpha, beta : FloatArray
        Move bounds, shape (n,).
    solver : MmaSubproblemSolver
        Caller-supplied solver.

    Returns
    -------
    MmaSubproblemResult
        Design x, artificial variables y, subproblem objective, and the reported success.

    Raises
    ------
    TypeError
        The success flag is not a boolean or None.
    ValueError
        The returned w does not hold ``n + m`` finite values inside the bounds.
    """
    dimension = alpha.size
    rows = model.constant.size
    start_design = np.clip(design, alpha, beta)
    start_artificial = np.maximum(0.0, _approximation(model, start_design))

    def objective(points: FloatArray) -> FloatArray:
        """Return ``f0_approx(x) + sum(c * y + d * y**2 / 2)`` for each row of w.

        Parameters
        ----------
        points : FloatArray
            Rows w = [x, y], shape (n_samples, n_variables + n_constraints), or one vector. Design x
            lies strictly between asymptotes; artificial slack y is nonnegative in the subproblem.

        Returns
        -------
        FloatArray
            Subproblem objective per row, shape (n_samples,). Linear and quadratic slack costs
            discourage constraint relaxation.
        """
        variables = np.atleast_2d(as_float_array(points, name="w"))
        x = variables[:, :dimension]
        y = variables[:, dimension:]
        return (
            model.objective_constant
            + (1.0 / (model.upper_asymptote - x)) @ model.objective_positive
            + (1.0 / (x - model.lower_asymptote)) @ model.objective_negative
            + y @ model.linear_cost
            + (y**2) @ model.quadratic_cost / 2.0
        )

    def constraint(points: FloatArray) -> FloatArray:
        """Return ``fi_approx(x) - y`` for each row of w, one column per constraint.

        Parameters
        ----------
        points : FloatArray
            Rows w = [x, y], shape (n_samples, n_variables + n_constraints), or one vector. Design x
            lies strictly between asymptotes; slack y relaxes each matching constraint.

        Returns
        -------
        FloatArray
            Residual matrix with shape (n_samples, n_constraints). Nonpositive entries satisfy the
            relaxed approximation.
        """
        variables = np.atleast_2d(as_float_array(points, name="w"))
        x = variables[:, :dimension]
        y = variables[:, dimension:]
        return (
            model.constant
            + (1.0 / (model.upper_asymptote - x)) @ model.positive.T
            + (1.0 / (x - model.lower_asymptote)) @ model.negative.T
            + x @ model.linear.T
            - y
        )

    bounds = Bounds(
        np.concatenate((alpha, np.zeros(rows))), np.concatenate((beta, np.full(rows, np.inf)))
    )
    variable, success = solver(
        objective, np.concatenate((start_design, start_artificial)), bounds, constraint
    )
    if success is not None and not isinstance(success, (bool, np.bool_)):
        raise TypeError("subproblem_solver must report success as a boolean or None.")
    w = as_float_array(variable, name="subproblem design").reshape(-1)
    if w.size != dimension + rows or not np.all(np.isfinite(w)) or not np.all(bounds.contains(w)):
        raise ValueError("subproblem_solver must return one finite design inside its bounds.")
    return MmaSubproblemResult(
        point=w[:dimension].copy(),
        artificial_variables=w[dimension:].copy(),
        objective_value=float(objective(w)[0]),
        success=None if success is None else bool(success),
        message="custom subproblem solver",
    )


def _solve_mma_subproblem(
    model: _MmaModel,
    design: FloatArray,
    alpha: FloatArray,
    beta: FloatArray,
    options: MmaOptions,
    solver: MmaSubproblemSolver | None,
) -> MmaSubproblemResult:
    """Solve one MMA subproblem with the native interior-point method or a custom solver.

    Parameters
    ----------
    model : _MmaModel
        Subproblem model.
    design : FloatArray
        Current design in the subproblem coordinates, shape (n,); the start of a custom solver.
    alpha, beta : FloatArray
        Move bounds with ``alpha < beta``, shape (n,).
    options : MmaOptions
        Source of ``subproblem_tolerance``, ``subproblem_max_iterations``, and
        ``newton_system``.
    solver : MmaSubproblemSolver | None
        Custom solver, or None for the native interior-point method.

    Returns
    -------
    MmaSubproblemResult
        Solution and solver evidence.
    """
    if solver is None:
        return _interior_point_subproblem(
            model,
            alpha,
            beta,
            options.subproblem_tolerance,
            options.subproblem_max_iterations,
            options.newton_system,
        )
    return _callback_subproblem(model, design, alpha, beta, solver)


def mma_subproblem(
    initial_design: ArrayLike,
    positive_coefficients: ArrayLike,
    negative_coefficients: ArrayLike,
    constants: ArrayLike,
    lower_asymptote: ArrayLike,
    upper_asymptote: ArrayLike,
    lower_bound: ArrayLike,
    upper_bound: ArrayLike,
    equality_initial_values: ArrayLike | None = None,
    equality_gradients: ArrayLike | None = None,
    *,
    options: MmaOptions | None = None,
    subproblem_solver: MmaSubproblemSolver | None = None,
) -> MmaSubproblemResult:
    """Solve one coefficient-based Method of Moving Asymptotes (MMA) subproblem.

    The function minimizes the reciprocal objective ``sum(p/(U-x) + q/(x-L)) + r`` of row zero
    plus the artificial-variable cost ``sum(c * y + d * y**2 / 2)``. The constraints are the
    reciprocal inequality rows that follow, each relaxed to ``fi_approx(x) - y_i <= 0``, and
    ``y >= 0``. The function linearizes equalities about ``initial_design`` from
    ``equality_initial_values`` and ``equality_gradients`` and writes each as two relaxed linear
    rows. It requires each bound strictly inside its asymptotes and ``lower_bound < upper_bound``.
    :func:`method_of_moving_asymptotes` solves every outer iteration with this same solver
    path: the native primal-dual interior-point method with ``options.subproblem_tolerance`` and
    ``options.subproblem_max_iterations``, unless ``subproblem_solver`` replaces it.

    Separable means that each reciprocal row sums independent coordinate terms.
    An asymptote marks where a term would diverge. Bounds strictly inside the asymptotes keep
    every denominator positive. Nonnegative coefficients then make each term convex, so the
    subproblem is convex. The artificial variables make it always feasible: for a cost c larger
    than the multipliers of the approximated problem, ``y = 0`` at the solution.

    Parameters
    ----------
    initial_design : array_like
        One design vector, flattened to the subproblem dimension: the linearization center of the
        equalities and the start of a custom solver.
    positive_coefficients : array_like
        Nonnegative matrix of terms divided by ``upper_asymptote - x``; row zero is the
        objective and later rows are inequalities. One vector means the objective only.
    negative_coefficients : array_like
        Matching nonnegative terms divided by ``x - lower_asymptote``.
    constants : array_like
        One additive constant for every objective/inequality row.
    lower_asymptote, upper_asymptote : array_like
        Per-variable asymptotes strictly below and above the subproblem bounds.
    lower_bound, upper_bound : array_like
        Per-variable subproblem bounds with ``lower_bound < upper_bound``. Remove fixed
        coordinates before the call.
    equality_initial_values : array_like or None
        Equality residuals at ``initial_design``; omitted means no equalities.
    equality_gradients : array_like or None
        Matrix with one first-order equality gradient per residual.
    options : MmaOptions | None
        Source of ``artificial_linear_cost``, ``artificial_quadratic_cost``,
        ``subproblem_tolerance``, ``subproblem_max_iterations``, and ``newton_system``. ``None``
        uses the :class:`MmaOptions` defaults, 1000, 1, 1e-7, 200, and ``'full'``. ``raa0`` is
        not used, because the caller supplies the coefficients.
    subproblem_solver : MmaSubproblemSolver | None
        Optional replacement solver with the call of the ``subproblem_solver`` argument of
        :func:`method_of_moving_asymptotes`, in the variables ``w = [x, y]``.

    Returns
    -------
    MmaSubproblemResult
        Design, artificial variables, subproblem objective, and solver success evidence.
        Inspect ``success`` before using the design.

    Raises
    ------
    TypeError
        If ``options`` is not ``MmaOptions`` or ``None``, or a custom solver reports a success
        flag that is not a boolean or None.
    ValueError
        If shapes are incompatible, coefficients are not finite, or a positive or negative
        coefficient is below zero. Also if a bound interval is empty, the bounds do not lie
        strictly inside the asymptotes, or a ``subproblem_solver`` returns a design that is not
        finite, has another length, or lies outside its bounds.

    Examples
    --------
    >>> import numpy as np
    >>> result = mma_subproblem(
    ...     [0.9], [[1.0], [0.0]], [[1.0], [1.0]], [0.0, -0.4], [-2.0], [2.0], [-1.0], [1.0]
    ... )
    >>> bool(result.success), bool(abs(result.point[0] - 0.5) < 1e-5)
    (True, True)
    """

    options = MmaOptions() if options is None else options
    if not isinstance(options, MmaOptions):
        raise TypeError("options must be MmaOptions or None.")
    initial = as_float_array(initial_design, name="initial_design").reshape(-1)
    bounds = Bounds(
        as_float_array(lower_bound, name="lower_bound"),
        as_float_array(upper_bound, name="upper_bound"),
    )
    if initial.size != bounds.dimension:
        raise ValueError("initial_design and subproblem bounds have incompatible dimensions.")
    if np.any(bounds.lower >= bounds.upper):
        raise ValueError("subproblem bounds must satisfy lower_bound < upper_bound.")
    lower = as_float_array(lower_asymptote, name="lower_asymptote").reshape(-1)
    upper = as_float_array(upper_asymptote, name="upper_asymptote").reshape(-1)
    if lower.size != initial.size or upper.size != initial.size:
        raise ValueError("asymptotes must contain one value per design variable.")
    if np.any(lower >= bounds.lower) or np.any(upper <= bounds.upper):
        raise ValueError("subproblem bounds must lie strictly inside the asymptotes.")
    positive = as_float_array(positive_coefficients, name="positive_coefficients")
    negative = as_float_array(negative_coefficients, name="negative_coefficients")
    if positive.ndim == 1:
        positive = positive.reshape(1, -1)
    if negative.ndim == 1:
        negative = negative.reshape(1, -1)
    constant = as_float_array(constants, name="constants").reshape(-1)
    expected = (constant.size, initial.size)
    if positive.shape != expected or negative.shape != expected or constant.size < 1:
        raise ValueError("MMA coefficient arrays have incompatible shapes.")
    if not all(np.all(np.isfinite(value)) for value in (positive, negative, constant)):
        raise ValueError("MMA coefficients must contain only finite values.")
    # A negative reciprocal coefficient makes its term concave, so the subproblem loses the
    # convexity that MMA relies on. The constants only shift each row and can have any sign.
    if np.any(positive < 0.0) or np.any(negative < 0.0):
        raise ValueError("MMA positive and negative coefficients must be nonnegative.")
    equality_values = (
        np.empty(0, dtype=np.float64)
        if equality_initial_values is None
        else as_float_array(equality_initial_values, name="equality_initial_values").reshape(-1)
    )
    equality_matrix = (
        np.empty((0, initial.size), dtype=np.float64)
        if equality_gradients is None
        else as_float_array(equality_gradients, name="equality_gradients")
    )
    if equality_matrix.ndim == 1 and equality_matrix.size:
        equality_matrix = equality_matrix.reshape(1, -1)
    if equality_matrix.shape != (equality_values.size, initial.size):
        raise ValueError("equality values and gradients have incompatible shapes.")
    if not np.all(np.isfinite(equality_values)) or not np.all(np.isfinite(equality_matrix)):
        raise ValueError("equality values and gradients must contain only finite values.")

    model = _assemble_model(
        positive,
        negative,
        constant,
        equality_values,
        equality_matrix,
        initial,
        lower,
        upper,
        options,
    )
    return _solve_mma_subproblem(
        model, initial, bounds.lower, bounds.upper, options, subproblem_solver
    )
