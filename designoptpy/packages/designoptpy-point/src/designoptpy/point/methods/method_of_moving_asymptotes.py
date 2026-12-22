# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Method of Moving Asymptotes (MMA) for smooth constrained problems.

MMA (Svanberg, 1987 and 2007) is a local gradient method. Each iteration replaces the objective
and each inequality constraint by a separable convex approximation and solves the resulting
subproblem. Separable means that each term uses one coordinate. The default approximation uses
the reciprocal terms ``1 / (U - x)`` and ``1 / (x - L)``. The asymptotes L and U are coordinate
values where such a term becomes singular. They move between iterations: closer to the design
when a coordinate oscillates, which adds curvature and damps the motion, and farther away when
the coordinate moves steadily, which allows longer steps.

Algorithm
---------
1. The method estimates the objective gradient and the constraint Jacobians inside the bounds.
2. The method places the asymptotes. The first two iterations place them
   ``initial_asymptote_fraction`` design widths from the design. Later iterations contract each
   distance by ``asymptote_update`` when the motion of the coordinate changed sign, and relax it
   by ``(1 / asymptote_update)**asymptote_relaxation_exponent`` otherwise. Then the method clips
   each distance to ``asymptote_distance_bounds`` design widths.
3. The reciprocal model approximates the objective and each inequality by
   ``r + sum(p / (U - x) + q / (x - L))`` with the coefficients of Svanberg (2007), for each
   coordinate j::

       p_j = (U_j - x_j)**2 * (1.001 * df_plus + 0.001 * df_minus + raa0 / w_j)
       q_j = (x_j - L_j)**2 * (0.001 * df_plus + 1.001 * df_minus + raa0 / w_j)
       r   = f - sum(p / (U - x) + q / (x - L))

   Here df is the derivative at the current design x, ``df_plus = max(df, 0)``,
   ``df_minus = max(-df, 0)``, and w_j is the design width. Each approximation matches the value
   and the gradient at the current design. It is strictly convex between the asymptotes for
   ``raa0 > 0``.
4. The method linearizes each equality h at the current design and writes ``h_lin(x) = 0`` as the
   two inequalities ``h_lin(x) <= 0`` and ``-h_lin(x) <= 0``.
5. The method solves the subproblem with artificial variables ``y >= 0`` (the form of Svanberg
   with ``a0 = 1``, ``a_i = 0``, ``c_i = artificial_linear_cost``, and
   ``d_i = artificial_quadratic_cost``)::

       minimize    f0_approx(x) + sum(c * y + d * y**2 / 2)
       subject to  fi_approx(x) - y_i <= 0,  alpha <= x <= beta,  y >= 0.

   The move bounds alpha and beta lie ``move_limit_fraction`` of the way from each asymptote to
   the design, inside the design bounds. A large y_i makes every approximated constraint
   satisfiable, so the subproblem is always feasible, also from an infeasible design.
6. The method evaluates the original functions at the subproblem design. Conservative
   globalization can repeat steps 3 to 6 before accepting the design. Only accepted designs
   enter the stopping rule. Convergence also requires a feasible design.

Rounding can make a pole or a move bound collide: an asymptote can reach the design, or a move
bound can reach an asymptote or the other move bound. The reciprocal subproblem then has no
representable form. The method checks this before any division and stops at the last accepted
design. Such a stop is a limit of the number format at that design, not evidence about the
optimum.

A fixed coordinate (equal bounds) keeps its value. It does not enter the asymptote placement or
the subproblem: its reciprocal terms cancel against the row constants, and its linearized
equality terms are zero. Asymptotes need a positive design width, so this reduction keeps every
reciprocal denominator defined. When every coordinate is fixed, no step exists. One iteration
then applies the stopping rule at the unchanged design, without derivatives or a subproblem.

Interior-point subproblem solver
--------------------------------
The reciprocal solver applies Newton's method to the perturbed Karush-Kuhn-Tucker (KKT) conditions
of the subproblem. These conditions are stationarity of the Lagrangian, primal feasibility, and
complementarity. In perturbed complementarity, each multiplier times its slack equals the barrier
parameter epsilon instead of zero. The solver starts at ``epsilon = 1`` from an interior point.
For each epsilon, it takes Newton steps until the largest residual is at most ``0.9 * epsilon``
or ``subproblem_max_iterations`` steps are done, and then divides epsilon by ten. It stops after
the first epsilon at most ``subproblem_tolerance``. The intermediate barrier parameters only
guide the path, so convergence is tested at the last one.

Each Newton step keeps every positive variable positive: it moves at most 99 percent of the
distance to zero. The solver halves the step, at most 50 times, until the residual norm
decreases. The reduced Newton system has one row per design variable and one per constraint.
``newton_system='schur'`` solves the smaller positive definite Schur complement of that system
instead (see :func:`_interior_point_subproblem`). This is the primal-dual subsolver ``subsolv``
of Svanberg, extended by the linear terms of the linearized equalities.

Theory and limitations
----------------------
The asymptotes control curvature. The move bounds keep trials away from singular denominators.
Convexity alone does not ensure that an approximation bounds its original function from above.
Repeated contraction can bring an asymptote very close to the
design. This gives extreme curvature and a badly conditioned subproblem. Repeated relaxation can
move it far away, which makes the approximation nearly linear. ``asymptote_distance_bounds``
limits both effects; the tradeoff is less adaptation of the curvature.

The artificial variables make the subproblem an exact penalty problem. When c is larger than the
subproblem multipliers, ``y = 0`` at the solution, and the subproblem equals the approximated
problem. A smaller c gives positive y. The subproblem then trades constraint violation against
objective decrease, and the run can end at an infeasible design, which the final feasibility
signal reports.

The interior-point subproblem keeps its design a small distance inside an active move bound,
about ``subproblem_tolerance`` divided by the bound multiplier. The final stationarity check
therefore counts a bound as active within a tolerance relative to the design width (see
:class:`StationarityOptions`). The approximations describe local behavior; they do not certify
global optimality.

Coefficients of step 3. The derivative of ``p / (U - x) + q / (x - L)`` at the current design is
``p / (U - x)**2 - q / (x - L)**2``. With ``rho = raa0 / w``, the coefficients of step 3 make it
``(1.001 df_plus + 0.001 df_minus + rho) - (0.001 df_plus + 1.001 df_minus + rho)``. This equals
``df_plus - df_minus = df``. So the gradient matches for every raa0, and r matches the value. The
common part ``0.001 * abs(df) + rho`` is in both p and q. It cancels in the gradient and only adds
curvature. The second derivative ``2 p / (U - x)**3 + 2 q / (x - L)**3`` is positive for
``raa0 > 0``, also where ``df = 0``. The approximation of each coordinate thus has its minimizer
strictly between the asymptotes, and a step can stop inside its move bounds. The 1987 form has
``p = 0`` or ``q = 0``, so it is monotone in each coordinate. A coordinate that no active
constraint holds then always steps to a move bound.

Interior optima without globalization. Near ``df = 0``, the approximation curvature tends to
``2 * rho * (1 / (U - x) + 1 / (x - L))``, about ``4 * rho / d`` for asymptotes at distance d.
The step is then about df divided by this curvature. With objective (or Lagrangian) curvature H,
the distance to the optimum shrinks only when ``4 * rho / d > H / 2``, that is, when
``d < 8 * raa0 / (H * w)``. The asymptote distance can contract to
``asymptote_distance_bounds[0] * w``. Convergence to an interior optimum therefore needs
approximately ``raa0 > asymptote_distance_bounds[0] * H * w**2 / 8``. Otherwise the coordinate
keeps oscillating around the interior optimum with a step of about the smallest asymptote
distance, and the run does not converge.

For a problem with a larger ``H * w**2``, raise raa0. Alternatively, multiply the objective values
by a positive factor ``c < 1``. This turns ``H * w**2`` into ``c * H * w**2``. Tolerances in
objective units then act on the scaled values. When constraint curvature dominates the
Lagrangian, scale those constraint values too. A scaled constraint is then compared with its
tolerance in its new units. A linear change of design units does not help. Under
``x = a * z + b``, the curvature becomes ``a**2 * H``, and the bound width becomes ``w / abs(a)``,
so ``H * w**2`` does not change. ``rho = raa0 / w`` and the asymptote distances also scale with w,
so the condition above does not change.

Conservative globalization
--------------------------
Globally convergent MMA (GCMMA) checks each approximation at the trial design z before acceptance.
The model must bound the corresponding function from above there, including the objective.
The test uses the unrelaxed rows, before subtracting y. Each row has its own curvature
parameter rho_i in place of raa0. Each signed equality starts as a linearization and can also
acquire curvature. Increasing rho_i raises the model by the increase times D(z).
For the reciprocal model,

``D(z) = sum((U - L) * (z - x)**2 / ((U - z) * (z - L) * w))``.

D and its gradient vanish at x. Thus the method can correct an underestimate at z without
recomputing derivatives or changing first-order agreement at x. For an underestimate of size
e, the new parameter is ``min(1.1 * (rho_i + e / D(z)), 10 * rho_i)``
(Svanberg, *MMA and GCMMA*, equations 4.7 to 4.9). A new outer iteration reduces curvature
to allow longer steps.

For inequalities alone, consider a feasible start and a subproblem solution with y exactly zero.
If the model constraints hold and the model objective does not increase, the upper bounds imply
feasibility and a nonincreasing objective (Svanberg, 2002, doi:10.1137/S1052623499362822).
The native barrier solver normally returns strictly positive y, even at an inactive constraint.
The measured changes and the evidence for this implication are separate in :class:`MmaIteration`.
The method seeks a stationary point. It gives no global optimality certificate.

Conservative convex separable quadratic approximations (CCSAQ)
--------------------------------------------------------------
The quadratic option replaces step 3 and the reciprocal terms in the conservative correction.
For step s from x to z, let sigma be half the distance between the two asymptotes.
The model for each row, including signed equalities, is

``f_i(x) + grad_i @ s + rho_i * D(z)``, with ``D(z) = sum((s / sigma)**2) / 2``.

The quadratic term matches zero value and slope at the center. Smaller sigma penalizes
movement more strongly. The same move bounds and upper-bound tests apply.

The dual problem maximizes the minimum Lagrangian over nonnegative constraint multipliers.
For fixed multipliers lambda, the scaled curvature is ``R = rho_0 + lambda @ rho_constraints``.
It is positive because the objective has positive curvature. With combined gradient
``g = grad_0 + lambda @ constraint_gradients``, the unique minimizers are
``clip(x - sigma**2 * g / R, alpha, beta)`` and ``y = max(0, (lambda - c) / d)``.

Each relaxed constraint value gives one dual derivative. All multipliers share the same
design, so the derivatives are coupled. Projected Newton steps use the curvature of this
dual function where the minimizing coordinates can move. Clipping can leave flat directions.
Diagonal regularization and backtracking keep the search usable across changes of active bounds.
The native solver checks the original subproblem KKT conditions at the returned design.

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
>>> options = MmaOptions(globalization="conservative", max_iterations=1)
>>> step = method_of_moving_asymptotes(problem, options=options).history[0]
>>> step.feasible and step.objective_change < 0
True
>>> options = MmaOptions(globalization="conservative", approximation="quadratic")
>>> result = method_of_moving_asymptotes(problem, options=options)
>>> bool(abs(result.point[0] - 0.5) < 1e-4)
True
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
    """Options of :func:`method_of_moving_asymptotes` and :func:`mma_subproblem`.

    The module docstring explains the asymptotes, the coefficients, and the subproblem.

    Attributes
    ----------
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Finite-difference steps, step mode, stencils, and row cap of the numerical gradients,
        Jacobians, and Hessians inside the bounds; see :class:`~designoptpy.point.DerivativePolicy`.
        The final stationarity check keeps the nominal three-point stencil. Supplied analytic
        derivatives also serve that check.
    stationarity : StationarityOptions | None, default=StationarityOptions()
        Final first-order check of a convergence claim; see :class:`StationarityOptions`. None
        skips the check.
    retain_derivative_records : bool, default=False
        True keeps in each iteration record the finite-difference records of the objective
        gradient (``gradient_record``) and of the constraint Jacobian
        (``constraint_jacobian_record``). The final stationarity check keeps no record.
        Tradeoff: a record holds about ``2 n`` rows of ``n`` coordinates per iteration. Designs,
        counts, and statuses do not change.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th iteration record, at least 1.
        ``stop_callback`` still receives every iteration.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 0. Zero keeps no record. None
        keeps all. ``n_iterations`` and the counts include every iteration either way.
    retain_evaluations : bool, default=True
        True keeps in each record's ``evaluation`` the :class:`ObjectiveEvaluation` of its point.
        It comes from the objective call that gave ``objective_value``, so it costs no extra row.
        False keeps None.
    retain_derivatives : bool, default=True
        True keeps in each record the derivatives of the iteration (``linearization``) and the
        coefficients ``positive_coefficients`` and ``negative_coefficients``. False keeps None in
        these fields; ``constant`` stays. Tradeoff: one record holds about
        ``n + n * (m + p) + 2 * n * (1 + m)`` more numbers for n variables, m inequality
        residuals, and p equality residuals.
    max_iterations : int, default=1000
        Largest number of iterations, at least 0.
    tolerance : float, default=1e-6
        Absolute objective-change convergence tolerance, finite and at least 0.
    objective_relative_tolerance : float, default=0.0
        Relative partner of ``tolerance``, finite and at least 0. The stopping rule passes when
        the objective change is at most
        ``tolerance + objective_relative_tolerance * max(|f_previous|, |f_current|)``
        (:func:`~designoptpy.point.objective_change_within_tolerance`). Zero gives the absolute
        rule exactly. A ``convergence_function`` receives only ``tolerance``.
    initial_asymptote_fraction : float, default=1.0
        Distance of the asymptotes from the design in the first two iterations, in design
        widths, before the clip to ``asymptote_distance_bounds``. Finite and positive.
    asymptote_update : float, default=0.7
        Contraction factor of an asymptote distance after a sign change of the motion, in
        (0, 1]. 1 keeps the distances fixed, the classical configuration without adaptation.
        Tradeoff: without this damping, a run can cycle between two designs until
        ``max_iterations``.
    asymptote_relaxation_exponent : float, default=0.5
        Exponent of the relaxation factor ``(1 / asymptote_update)**exponent`` for motion
        without a sign change, finite and at least 0. 0 disables relaxation: the distances then
        only contract.
    move_limit_fraction : float, default=0.1
        Position of each move bound between its asymptote and the design, in (0, 1). A larger
        fraction gives smaller steps.
    asymptote_distance_bounds : tuple[float, float], default=(0.01, 10.0)
        Smallest and largest distance of an asymptote from the design, in design widths. Two
        positive finite values in ascending order.
    raa0 : float, default=1e-2
        Added curvature of the approximations, finite and at least 0 (module, step 3). A larger
        value lets an interior optimum converge (module, Interior optima), at the cost of
        slightly shorter steps near a stationary point. The default 1e-2 is larger than the
        value 1e-5 of Svanberg. With the default distance bounds it converges for
        ``H * w**2`` up to about 8: for example ``(x - 0.3)**2`` on [0, 1] has
        ``H * w**2 = 2``, and it does not converge with 1e-5. With a value too small for the
        problem scale, the run ends with STALLED or MAX_ITERATIONS. 0 keeps only the 0.001
        terms and is available without conservative globalization.
    artificial_linear_cost : float, default=1000.0
        Linear cost c of each artificial variable, finite and positive. It must exceed the
        subproblem multipliers to keep ``y = 0``. The default 1000 assumes objective and
        constraint values of order 1 to 100; raise it, or scale the problem, for larger
        multipliers.
    artificial_quadratic_cost : float, default=1.0
        Quadratic cost d of each artificial variable, finite and positive.
    subproblem_tolerance : float, default=1e-7
        Final barrier parameter for the reciprocal model or largest allowed absolute KKT
        residual for the quadratic model. Finite and positive.
        Its residual tests are absolute, so they assume values of order 1 to 100 as well.
    subproblem_max_iterations : int, default=200
        Largest number of Newton steps per barrier parameter or per quadratic solve, at least 1.
    newton_system : {'full', 'schur'}, default="full"
        Linear system of each interior-point Newton step. ``'full'`` solves the
        (n + m)-square reduced system with an LU factorization, ``O((n + m)**3)`` work per step
        for n free variables and m subproblem rows. ``'schur'`` solves the positive definite
        ``min(n, m)``-square Schur complement with a Cholesky factorization,
        ``O(min(n, m)**2 * max(n, m))`` work per step. The gain grows with ``max(n, m)``.
        Tradeoff: both give the same Newton direction in exact arithmetic, but the rounding
        differs. Subproblem iterates, Newton step counts, ``residual_norm``, and the outer
        designs can change in the last digits, and a subproblem ``success`` can change in a
        borderline case.
    stop_callback : StopCallback | None, default=None
        Called after each iteration. A True return stops the run with STOPPED.
    globalization : {'none', 'conservative'}, default="none"
        "none" solves one subproblem per outer iteration. "conservative" checks every trial
        against the original functions and repeats the solve when a row underestimates.
        It requires positive ``raa0`` and a stationarity check. Objective and inequality
        parameters start at ``raa0``. Signed equality parameters start at zero.
        Their first correction lies between ``raa0`` and ``10 * raa0``.
        Between outer iterations each positive parameter falls to a tenth of its value,
        with floor ``raa0``.
    max_inner_iterations : int, default=30
        Maximum number of repeated solves per conservative outer iteration, at least zero.
        Zero checks the first trial and stops if any row underestimates.
    approximation : {'mma', 'quadratic'}, default="mma"
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        "mma" uses reciprocal terms. "quadratic" requires ``globalization="conservative"``.
        Its native solver uses a coupled dual Newton step. The ``newton_system`` choice
        applies only to the reciprocal interior-point solver.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions | None = field(default_factory=StationarityOptions)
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
    globalization: Literal["none", "conservative"] = "none"
    max_inner_iterations: int = 30
    approximation: Literal["mma", "quadratic"] = "mma"

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if self.stationarity is not None and not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions or None")
        if not isinstance(self.retain_derivative_records, bool):
            raise TypeError("retain_derivative_records must be a boolean.")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("retain_evaluations", "retain_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_inner_iterations, "max_inner_iterations", minimum=0)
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
        if not isinstance(self.globalization, str):
            raise TypeError("globalization must be 'none' or 'conservative'.")
        object.__setattr__(
            self,
            "globalization",
            parse_choice(self.globalization, ("none", "conservative"), name="globalization"),
        )
        if not isinstance(self.approximation, str):
            raise TypeError("approximation must be 'mma' or 'quadratic'.")
        object.__setattr__(
            self,
            "approximation",
            parse_choice(self.approximation, ("mma", "quadratic"), name="approximation"),
        )
        if self.approximation == "quadratic" and self.globalization != "conservative":
            raise ValueError("approximation='quadratic' requires globalization='conservative'.")
        if self.globalization == "conservative":
            if self.raa0 == 0.0:
                raise ValueError("Conservative globalization requires positive raa0.")
            if self.stationarity is None:
                raise ValueError("Conservative globalization requires a stationarity check.")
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
feasible w has every entry at most zero. ``start`` is feasible: x is the current design clipped
to the move bounds, and y holds the positive part of each approximated constraint there.
``bounds`` is ``Bounds([alpha, 0], [beta, inf])``. The solver returns one finite w inside the
bounds, and True, False, or None (no evidence) for success. False stops the run with
NUMERICAL_ERROR; None does not reject a valid w.
"""


@dataclass(frozen=True, slots=True, eq=False)
class MmaSubproblemResult(ImmutableArrayRecord):
    """Solution and solver evidence of one MMA subproblem.

    Attributes
    ----------
    point : FloatArray
        Subproblem design x, shape (n_variables,), in design coordinates, inside the move
        bounds.
    artificial_variables : FloatArray
        Artificial variables y, one per constraint row (the inequalities, then two rows per
        equality). A positive entry means that the subproblem relaxed that approximated
        constraint.
    objective_value : float
        Subproblem objective ``f0_approx(x) + sum(c * y + d * y**2 / 2)`` at the solution.
    success : bool | None
        True when the solver converged. The largest KKT residual must be at most
        0.9 times the final barrier parameter for the native reciprocal solver.
        The native quadratic solver uses ``subproblem_tolerance`` directly.
        None means a custom solver supplied no evidence.
    message : str
        Short description of the termination.
    iterations : int | None
        Newton steps of the native solver; None for a custom solver.
    residual_norm : float | None
        Largest absolute KKT residual, with the final barrier perturbation for the reciprocal
        solver. None for a custom solver.
    barrier_parameter : float | None
        Final barrier parameter epsilon. None for a quadratic model or custom solver.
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
    """One completed MMA iteration.

    ``point``, ``objective_value``, and ``constraints`` describe the subproblem design, evaluated
    with the original model. The coefficient fields describe the approximation of the module
    docstring (step 3) that gave this step.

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
        Finite-difference record of the objective gradient at the design before the iteration,
        with ``MmaOptions.retain_derivative_records``. None otherwise, for a
        ``gradient_function``, and when every coordinate is fixed. Its ``values[0, 0]`` is the
        gradient.
    constraint_jacobian_record : DerivativeResult | None
        Finite-difference record of the constraint Jacobian at the same design, with
        ``MmaOptions.retain_derivative_records``. None otherwise, for a ``jacobian_function``,
        without constraint residuals, and when every coordinate is fixed. Its ``values[0]``
        holds the inequality rows, then the equality rows; ``function_values`` holds the
        residuals of each evaluated design in the same order.
    linearization : ConstraintLinearization | None
        Objective gradient and constraint Jacobians at the design before the iteration
        (``linearization.point``). None when every coordinate is fixed or
        ``MmaOptions.retain_derivatives`` is False.
    positive_coefficients : FloatArray | None
        Coefficients p, shape (1 + n_inequalities, n_variables): the objective row, then one
        row per inequality residual. Equality corrections are recorded in ``rho`` instead. Fixed
        coordinates have zero columns. None for a quadratic model, when every coordinate is fixed or
        ``MmaOptions.retain_derivatives`` is False.
    negative_coefficients : FloatArray | None
        Coefficients q, with the layout of ``positive_coefficients``.
    constant : FloatArray | None
        Row constants r, shape (1 + n_inequalities,). The quadratic model uses values at
        the center. None when every coordinate is fixed.
    objective_change : float
        Original objective after the step minus its value before the step.
    feasible : bool
        Whether the measured original residuals meet their column tolerances.
    inner_iterations : int
        Repeated solves after the first subproblem of this outer iteration.
    rho : FloatArray | None
        One row of curvature parameters per solve, including the first. Columns hold the
        objective, inequalities, positive equalities, then negative equalities.
        None without conservative globalization or when every coordinate is fixed.
    monotonicity_verified : bool | None
        True only for an inequality problem with an exactly feasible start. Every accepted
        step through this one must have zero artificial variables, satisfied model
        constraints and a nonincreasing model objective. False means this evidence is
        incomplete, even if measured objectives decreased. None without a conservative solve.
    """

    lower_asymptote: FloatArray
    upper_asymptote: FloatArray
    lower_bound: FloatArray
    upper_bound: FloatArray
    subproblem: MmaSubproblemResult | None
    objective_change: float
    feasible: bool
    inner_iterations: int = 0
    rho: FloatArray | None = None
    monotonicity_verified: bool | None = None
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
    """Minimize a smooth objective under constraints with the Method of Moving Asymptotes.

    The module docstring explains the method and its limits.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting design in a box with finite bounds, and at least one constraint
        source (linear or nonlinear).
    options : MmaOptions | None
        None uses ``MmaOptions()``.
    gradient_function : GradientFunction | None
        ``(scalar, copied_point) -> gradient`` of the scalar objective: one finite value per
        variable. None uses finite differences inside the bounds (``options.derivative_policy``).
    jacobian_function : JacobianFunction | None
        ``(problem, copied_point) -> (inequality, equality)``: finite Jacobians with one residual
        per row and one variable per column. An absent family has shape (0, n_variables). None
        uses finite differences inside the bounds.
    subproblem_solver : MmaSubproblemSolver | None
        Replacement of the native subproblem solver. See :data:`MmaSubproblemSolver`.
        None uses the native solver.
    convergence_function : ConvergenceFunction | None
        ``(state) -> bool`` stopping rule that replaces the objective-change rule. ``state`` is a
        :class:`~designoptpy.point.ConvergenceState`: the iteration (from 1), the design
        ``point`` after and ``starting_point`` before the iteration, their objective values,
        ``options.tolerance``, and the one-row residuals at ``point``. True at a feasible design
        starts the final stationarity check.

    Returns
    -------
    ConstrainedOptimizationResult
        The last accepted design, its residuals, the counts, and the :class:`MmaIteration`
        records. :class:`~designoptpy.point.OptimizationStatus` defines each status. Specific to
        this solver:

        - NUMERICAL_ERROR: the subproblem solver reported failure or the conservative
          correction was unavailable.
        - MAX_ITERATIONS also covers exhaustion of ``max_inner_iterations``. The rejected
          trials count as work and leave the last accepted design unchanged.
        - NO_REPRESENTABLE_PROGRESS: a rounded asymptote or move bound collided.
        - Every coordinate fixed: CONVERGED when the stopping rule passes at a feasible design,
          INFEASIBLE when it passes at an infeasible design, NO_FEASIBLE_STEP when it fails.

        An inconsistent linearization does not stop the run, because the subproblem is always
        feasible. Budget stops follow the contract of
        :mod:`designoptpy.point.methods.constrained`.

    Raises
    ------
    ValueError
        The problem has integer variables, more than one initial design, an infinite bound, or
        no constraint source, or a custom subproblem solver returns an invalid design.
    TypeError
        A custom subproblem solver reports a success flag that is not a bool or None.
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
    inequality_count = current_constraints.inequality.shape[1]
    equality_count = current_constraints.equality.shape[1]
    rho: FloatArray | None = None
    monotonicity_verified: bool | None = None
    if options.globalization == "conservative":
        rho = np.concatenate(
            (np.full(1 + inequality_count, options.raa0), np.zeros(2 * equality_count))
        )
        monotonicity_verified = equality_count == 0 and bool(current_constraints.feasible(0.0)[0])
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
                    objective_change=0.0,
                    feasible=bool(current_constraints.feasible()[0]),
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
                message = (
                    "A rounded asymptote or move bound leaves no reciprocal subproblem."
                    if options.approximation == "mma"
                    else "A rounded asymptote or move bound leaves no quadratic subproblem."
                )
                break

            # 3-4. All inner solves share the same center, derivatives and asymptotes.
            center = current[free]
            values = np.concatenate(([current_objective_value], current_constraints.inequality[0]))
            derivatives = np.vstack((objective_gradient, inequality_jacobian))[:, free]
            rho_history: list[FloatArray] = []
            if rho is not None and iteration > 1:
                rho = np.where(rho > 0, np.maximum(options.raa0, 0.1 * rho), 0.0)
            accepted = False
            while True:
                if rho is not None:
                    rho_history.append(rho.copy())
                model = _mma_model(
                    center,
                    values,
                    derivatives,
                    current_constraints.equality[0],
                    equality_jacobian[:, free],
                    lower_asymptote[free],
                    upper_asymptote[free],
                    width[free],
                    options,
                    rho,
                )
                # 5. Solve the subproblem with artificial variables.
                evaluator.subproblem_evaluations += 1
                subproblem = _solve_mma_subproblem(
                    model, center, lower[free], upper[free], options, subproblem_solver
                )
                if subproblem.success is False:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = (
                        "The MMA subproblem solver did not report success: " + subproblem.message
                    )
                    break
                if isinstance(model, _QuadraticModel) and not np.isfinite(
                    subproblem.objective_value
                ):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The quadratic subproblem objective is nonfinite."
                    break

                # 6. Evaluate the original functions before accepting the trial.
                candidate = current.copy()
                candidate[free] = subproblem.point
                candidate = problem.bounds.clip(candidate)[0]
                next_objective_value, next_evaluation = _objective_observation(
                    evaluator, candidate, options.retain_evaluations
                )
                next_constraints = constraints(candidate)
                if rho is None:
                    accepted = True
                    break

                trial = candidate[free]
                actual = np.concatenate(
                    (
                        [next_objective_value],
                        next_constraints.inequality[0],
                        next_constraints.equality[0],
                        -next_constraints.equality[0],
                    )
                )
                if isinstance(model, _QuadraticModel):
                    predicted = model.predictions(trial)
                else:
                    predicted = _centered_predictions(
                        model, center, trial, values, derivatives, current_constraints.equality[0]
                    )
                if not (np.all(np.isfinite(predicted)) and np.all(np.isfinite(actual))):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The conservative test requires finite model and trial values."
                    break
                if np.all(predicted >= actual):
                    monotonicity_verified = bool(
                        monotonicity_verified
                        and np.all(subproblem.artificial_variables == 0.0)
                        and np.all(predicted[1:] <= 0.0)
                        and predicted[0] <= current_objective_value
                    )
                    accepted = True
                    break
                if len(rho_history) > options.max_inner_iterations:
                    status = OptimizationStatus.MAX_ITERATIONS
                    message = "The MMA inner iteration limit left a nonconservative approximation."
                    break
                if not _increase_curvature(
                    rho, actual, predicted, trial, center, model, width[free], options.raa0
                ):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "No finite curvature correction is available for this MMA trial."
                    break
            if not accepted:
                break
            # The reciprocal rows of the objective and the inequalities, scattered to full width;
            # fixed coordinates get zero columns. The constants always stay in the record.
            positive_coefficients: FloatArray | None = None
            negative_coefficients: FloatArray | None = None
            linearization: ConstraintLinearization | None = None
            if options.retain_derivatives and isinstance(model, _MmaModel):
                positive_coefficients = np.zeros((1 + inequality_count, current.size))
                negative_coefficients = np.zeros((1 + inequality_count, current.size))
                positive_coefficients[:, free] = np.vstack(
                    (model.objective_positive, model.positive[:inequality_count])
                )
                negative_coefficients[:, free] = np.vstack(
                    (model.objective_negative, model.negative[:inequality_count])
                )
            if options.retain_derivatives:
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
                objective_change=next_objective_value - current_objective_value,
                feasible=bool(next_constraints.feasible()[0]),
                inner_iterations=max(0, len(rho_history) - 1),
                rho=np.stack(rho_history) if rho_history else None,
                monotonicity_verified=monotonicity_verified,
                gradient_record=gradient_record,
                constraint_jacobian_record=constraint_jacobian_record,
                linearization=linearization,
                positive_coefficients=positive_coefficients,
                negative_coefficients=negative_coefficients,
                constant=values
                if isinstance(model, _QuadraticModel)
                else np.concatenate(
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
    """One separable MMA subproblem in its free coordinates.

    Every approximation has the form ``r + sum(p / (U - x) + q / (x - L)) + a @ x``. The
    objective row has no linear term. The constraint rows are the reciprocal inequality rows,
    then both signs of each linearized equality with any conservative curvature correction.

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

    The linearized equality ``h + J @ (x - center)`` becomes the two linear rows
    ``(h - J @ center) + J @ x <= 0`` and ``-(h - J @ center) - J @ x <= 0``.

    Parameters
    ----------
    positive, negative : FloatArray
        Nonnegative reciprocal coefficients, shape (1 + n_inequalities, n). Row zero is the
        objective; the later rows are the inequalities.
    constant : FloatArray
        Row constants, shape (1 + n_inequalities,), in the same row order.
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


@dataclass(frozen=True, slots=True)
class _QuadraticModel:
    """Centered quadratic rows in objective, inequality and signed equality order."""

    center: FloatArray
    sigma: FloatArray
    values: FloatArray
    derivatives: FloatArray
    rho: FloatArray
    linear_cost: FloatArray
    quadratic_cost: FloatArray

    def predictions(self, points: FloatArray) -> FloatArray:
        """Evaluate every row at one free design or a batch of free designs."""
        step = points - self.center
        distance = 0.5 * np.sum((step / self.sigma) ** 2, axis=-1, keepdims=True)
        return self.values + (step @ self.derivatives.T + distance * self.rho)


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
    rho: FloatArray | None,
) -> _MmaModel | _QuadraticModel:
    """Build the MMA approximations of step 3 (module docstring) in the free coordinates.

    The code writes the coefficients as ``p = (U - x)**2 * (max(df, 0) + common)`` and
    ``q = (x - L)**2 * (max(-df, 0) + common)`` with ``common = 0.001 * abs(df) + rho_i / width``,
    which equals the form of step 3.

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
    rho : FloatArray | None
        Curvature parameters in objective, inequality and signed equality order.
        None uses raa0 for the reciprocal rows and keeps the equality rows linear.

    Returns
    -------
    _MmaModel | _QuadraticModel
        Subproblem model in the free coordinates.
    """
    upper_distance = upper_asymptote - point
    lower_distance = point - lower_asymptote
    if options.approximation == "quadratic" and rho is not None:
        constraint_count = rho.size - 1
        return _QuadraticModel(
            center=point,
            sigma=0.5 * upper_distance + 0.5 * lower_distance,
            values=np.concatenate((values, equality_values, -equality_values)),
            derivatives=np.vstack((derivatives, equality_gradients, -equality_gradients)),
            rho=rho.copy(),
            linear_cost=np.full(constraint_count, options.artificial_linear_cost),
            quadratic_cost=np.full(constraint_count, options.artificial_quadratic_cost),
        )
    derivative_plus = np.maximum(derivatives, 0.0)
    derivative_minus = np.maximum(-derivatives, 0.0)
    curvature = options.raa0 if rho is None else rho[: values.size, None]
    common = 0.001 * (derivative_plus + derivative_minus) + curvature / width
    positive = (derivative_plus + common) * upper_distance**2
    negative = (derivative_minus + common) * lower_distance**2
    constant = values - np.sum(positive / upper_distance + negative / lower_distance, axis=1)
    model = _assemble_model(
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
    if rho is not None and equality_values.size:
        # Add rho_i * D(z) to each signed linearization. The constant removes the value
        # at the center, where the two reciprocal derivatives already cancel.
        rows = slice(values.size - 1, None)
        weight = rho[values.size :, None] / width
        model.positive[rows] = weight * upper_distance**2
        model.negative[rows] = weight * lower_distance**2
        model.constant[rows] -= np.sum(
            model.positive[rows] / upper_distance + model.negative[rows] / lower_distance, axis=1
        )
    return model


def _centered_predictions(
    model: _MmaModel,
    center: FloatArray,
    trial: FloatArray,
    values: FloatArray,
    derivatives: FloatArray,
    equalities: FloatArray,
) -> FloatArray:
    """Evaluate the model from its exact value and gradient at the center.

    The reciprocal remainder after the linear term is proportional to the squared step.
    This form avoids cancellation with the model constant when the step is small.

    Parameters
    ----------
    model : _MmaModel
        Reciprocal coefficients and asymptotes in the free coordinates.
    center, trial : FloatArray
        Designs strictly between the asymptotes.
    values, derivatives : FloatArray
        Objective and inequality values and derivative rows at the center.
    equalities : FloatArray
        Equality values at the center.

    Returns
    -------
    FloatArray
        Objective, inequalities and both signs of the equalities at the trial.
    """
    step = trial - center
    upper, lower = model.upper_asymptote, model.lower_asymptote
    linear = np.concatenate((derivatives @ step, model.linear[values.size - 1 :] @ step))
    positive = np.vstack((model.objective_positive, model.positive))
    negative = np.vstack((model.objective_negative, model.negative))
    remainder = np.sum(
        positive / (upper - trial) * (step / (upper - center)) ** 2
        + negative / (trial - lower) * (step / (center - lower)) ** 2,
        axis=1,
    )
    return np.concatenate((values, equalities, -equalities)) + (linear + remainder)


def _increase_curvature(
    rho: FloatArray,
    actual: FloatArray,
    predicted: FloatArray,
    trial: FloatArray,
    center: FloatArray,
    model: _MmaModel | _QuadraticModel,
    width: FloatArray,
    floor: float,
) -> bool:
    """Increase rho in place only for rows that underestimated the original function.

    Parameters
    ----------
    rho, actual, predicted : FloatArray
        Curvature parameters and finite values in objective, inequality and signed equality order.
    trial, center : FloatArray
        Free coordinates at the trial design and the linearization point.
    model : _MmaModel | _QuadraticModel
        Source of the distance metric for this approximation.
    width : FloatArray
        Positive design widths of the free coordinates.
    floor : float
        Smallest positive curvature parameter.

    Returns
    -------
    bool
        False if the trial admits no representable correction.
    """
    failed = actual > predicted
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if isinstance(model, _QuadraticModel):
            distance = 0.5 * np.sum(((trial - center) / model.sigma) ** 2)
        else:
            lower, upper = model.lower_asymptote, model.upper_asymptote
            distance = np.sum(
                ((upper - lower) / width)
                * ((trial - center) / (upper - trial))
                * ((trial - center) / (trial - lower))
            )
        if not np.isfinite(distance) or distance <= 0.0:
            return False
        delta = (actual[failed] - predicted[failed]) / distance
        old = rho[failed]
        updated = np.minimum(1.1 * (old + delta), 10.0 * np.maximum(floor, old))
        updated = np.maximum(floor, updated)
        if not np.all(np.isfinite(updated)) or np.any(updated <= old):
            return False
        rho[failed] = updated
    return True


def _approximation(model: _MmaModel, point: FloatArray) -> FloatArray:
    """Return ``R + P @ (1 / (U - x)) + Q @ (1 / (x - L)) + A @ x`` for every constraint row.

    Parameters
    ----------
    model : _MmaModel
        Subproblem model.
    point : FloatArray
        Finite design strictly between the asymptotes, shape (n_variables,).

    Returns
    -------
    FloatArray
        Approximated constraint values, shape (n_constraints,).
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
        Subproblem model.
    point : FloatArray
        Finite design strictly between the asymptotes, shape (n_variables,).

    Returns
    -------
    float
        Approximated objective value.
    """
    return float(
        model.objective_constant
        + model.objective_positive @ (1.0 / (model.upper_asymptote - point))
        + model.objective_negative @ (1.0 / (point - model.lower_asymptote))
    )


@dataclass(frozen=True, slots=True)
class _KktTerms:
    """Intermediate terms of the KKT residual at one interior-point state.

    The Newton step at the same state reads them here instead of computing the matrix-vector
    products again.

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
    """Return the perturbed KKT residual of the MMA subproblem and its intermediate terms.

    The residual stacks the stationarity residuals in x and y, the constraint residual
    ``g(x) - y + s``, and the four complementarity residuals minus epsilon (see
    :func:`_interior_point_subproblem`). The intermediate terms do not depend on epsilon.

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
    """Solve the MMA subproblem with the interior-point method of the module docstring.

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
        Reduced system of each Newton step (see Notes and ``MmaOptions.newton_system``).

    Returns
    -------
    MmaSubproblemResult
        Design x, artificial variables y, subproblem objective, and solver evidence. A singular
        Newton system ends the solve with ``success`` False.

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
    diagonal part is positive and the added product is positive semidefinite. ``subsolv`` uses
    the same elimination. With ``newton_system='schur'``, the function solves the Schur system by
    a Cholesky factorization. This also lowers the memory from ``O((n + m)**2)`` to
    ``O(n * m + min(n, m)**2)``. A Cholesky factorization that fails reports the system as
    singular.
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


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def _quadratic_subproblem(
    model: _QuadraticModel, alpha: FloatArray, beta: FloatArray, options: MmaOptions
) -> MmaSubproblemResult:
    """Maximize the quadratic subproblem dual by projected Newton steps.

    Parameters
    ----------
    model : _QuadraticModel
        Objective and relaxed constraint rows in the free coordinates.
    alpha, beta : FloatArray
        Lower and upper move bounds, one per free coordinate.
    options : MmaOptions
        Residual tolerance and iteration limit.

    Returns
    -------
    MmaSubproblemResult
        The last primal and dual variables and their checked residual.
    """
    sigma = model.sigma
    rho = model.rho
    c, d = model.linear_cost, model.quadratic_cost

    def minimize_lagrangian(
        lam: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, float, float]:
        """Return the minimizing design and relaxation, dual gradient, cost and dual value."""
        curvature = rho[0] + lam @ rho[1:]
        gradient = model.derivatives[0] + lam @ model.derivatives[1:]
        scaled_step = -(sigma * gradient) / curvature
        x = np.clip(model.center + sigma * scaled_step, alpha, beta)
        y = np.maximum(0.0, (lam - c) / d)
        rows = model.predictions(x)
        residual = rows[1:] - y
        cost = float(rows[0] + (c + 0.5 * d * y) @ y)
        dual = float(cost + lam @ residual)
        if not (np.isfinite(curvature) and np.all(np.isfinite(scaled_step))):
            dual = np.nan
        return x, y, residual, cost, dual

    lam = np.zeros_like(c)
    x, y, residual, cost, dual = minimize_lagrangian(lam)
    converged = False
    message = "quadratic dual iteration limit reached"
    for iteration in range(options.subproblem_max_iterations + 1):
        # Check stationarity at the rounded primal variables, including active bounds.
        curvature = rho[0] + lam @ rho[1:]
        scaled = (x - model.center) / sigma
        grad_x = model.derivatives[0] + lam @ model.derivatives[1:] + curvature * scaled / sigma
        error_x = grad_x.copy()
        error_x[x == alpha] = np.minimum(0.0, grad_x[x == alpha])
        error_x[x == beta] = np.maximum(0.0, grad_x[x == beta])
        grad_y = c + d * y - lam
        error_y = np.where(y == 0, np.minimum(0.0, grad_y), grad_y)
        errors = np.concatenate((error_x, error_y, np.maximum(residual, 0.0), lam * residual))
        norm = float(np.max(np.abs(errors)))
        if not (np.isfinite(dual) and np.isfinite(norm) and np.all(np.isfinite(grad_x))):
            message = "nonfinite quadratic dual value or KKT residual"
            break
        if norm <= options.subproblem_tolerance:
            converged = True
            message = "quadratic subproblem KKT tolerance satisfied"
            break
        if iteration == options.subproblem_max_iterations:
            break

        # A multiplier at zero can grow only when its constraint is violated.
        active = (lam > 0) | (residual > 0)
        free = (x > alpha) & (x < beta)
        # Negative dual Hessian from the model Jacobian in scaled coordinates.
        # A clipped design coordinate has zero derivative with respect to lambda.
        jacobian = model.derivatives[1:][active] * sigma + rho[1:][active, None] * scaled
        moving = jacobian[:, free]
        system = (moving @ moving.T) / curvature
        diagonal = np.diag_indices_from(system)
        system[diagonal] += (lam[active] >= c[active]) / d[active]
        if not np.all(np.isfinite(system)) or not np.any(active):
            message = "no finite quadratic dual Newton system"
            break
        # Regularize flat directions, including duplicate constraint rows.
        system[diagonal] += np.sqrt(np.finfo(float).eps) * max(1.0, float(system.max()))
        try:
            direction = np.zeros_like(lam)
            direction[active] = np.linalg.solve(system, residual[active])
        except np.linalg.LinAlgError:
            message = "quadratic dual Newton system could not be solved"
            break

        # Project onto the nonnegative orthant and require sufficient dual ascent.
        direction[lam == 0] = np.maximum(0.0, direction[lam == 0])
        if residual @ direction <= 0.0:
            direction = np.where(active, residual, 0.0)
        # Stop at the first new bound. Clipping each component independently would
        # discard the cancellation between nearly dependent constraint rows.
        decreasing = direction < 0
        hits = np.full_like(lam, np.inf)
        hits[decreasing] = -lam[decreasing] / direction[decreasing]
        length = float(np.min(hits, initial=1.0))
        accepted = False
        for _ in range(60):
            trial = np.maximum(0.0, lam + length * direction)
            trial[hits == length] = 0.0
            gain = float(residual @ (trial - lam))
            if gain <= 0.0:
                break
            candidate = minimize_lagrangian(trial)
            trial_x, trial_y, trial_residual, _, trial_dual = candidate
            # Expand the quadratic Lagrangian about (x, y). This gives the dual
            # change without subtracting two nearly equal objective values.
            dx, dy = trial_x - x, trial_y - y
            change = (
                trial_residual @ (trial - lam)
                + grad_x @ dx
                + 0.5 * curvature * np.sum((dx / sigma) ** 2)
                + (grad_y + 0.5 * d * dy) @ dy
            )
            if np.isfinite(trial_dual) and np.isfinite(change) and change >= 1e-4 * gain:
                lam = trial
                x, y, residual, cost, dual = candidate
                accepted = True
                break
            length *= 0.5
        if not accepted:
            message = "quadratic dual line search failed"
            break

    return MmaSubproblemResult(
        point=x,
        artificial_variables=y,
        objective_value=cost,
        success=converged,
        message=message,
        iterations=iteration,
        residual_norm=norm,
        multipliers=lam,
    )


def _callback_subproblem(
    model: _MmaModel | _QuadraticModel,
    design: FloatArray,
    alpha: FloatArray,
    beta: FloatArray,
    solver: MmaSubproblemSolver,
) -> MmaSubproblemResult:
    """Solve the MMA subproblem with a caller-supplied solver (:data:`MmaSubproblemSolver`).

    Parameters
    ----------
    model : _MmaModel | _QuadraticModel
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
    rows = model.linear_cost.size
    start_design = np.clip(design, alpha, beta)
    start_residuals = (
        model.predictions(start_design)[1:]
        if isinstance(model, _QuadraticModel)
        else _approximation(model, start_design)
    )
    start_artificial = np.maximum(0.0, start_residuals)

    def objective(points: FloatArray) -> FloatArray:
        """Return ``f0_approx(x) + sum(c * y + d * y**2 / 2)`` for each row ``w = [x, y]``.

        Parameters
        ----------
        points : FloatArray
            Rows w, shape (n_samples, n_variables + n_constraints), or one vector. x lies
            strictly between the asymptotes.

        Returns
        -------
        FloatArray
            Subproblem objective per row, shape (n_samples,).
        """
        variables = np.atleast_2d(as_float_array(points, name="w"))
        x = variables[:, :dimension]
        y = variables[:, dimension:]
        if isinstance(model, _QuadraticModel):
            with np.errstate(over="ignore", invalid="ignore"):
                return (
                    model.predictions(x)[:, 0]
                    + y @ model.linear_cost
                    + (y**2) @ model.quadratic_cost / 2.0
                )
        return (
            model.objective_constant
            + (1.0 / (model.upper_asymptote - x)) @ model.objective_positive
            + (1.0 / (x - model.lower_asymptote)) @ model.objective_negative
            + y @ model.linear_cost
            + (y**2) @ model.quadratic_cost / 2.0
        )

    def constraint(points: FloatArray) -> FloatArray:
        """Return ``fi_approx(x) - y`` for each row ``w = [x, y]``.

        Parameters
        ----------
        points : FloatArray
            Rows w, shape (n_samples, n_variables + n_constraints), or one vector. x lies
            strictly between the asymptotes.

        Returns
        -------
        FloatArray
            Residuals, shape (n_samples, n_constraints). An entry at most zero satisfies its
            relaxed constraint.
        """
        variables = np.atleast_2d(as_float_array(points, name="w"))
        x = variables[:, :dimension]
        y = variables[:, dimension:]
        if isinstance(model, _QuadraticModel):
            return model.predictions(x)[:, 1:] - y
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
    model: _MmaModel | _QuadraticModel,
    design: FloatArray,
    alpha: FloatArray,
    beta: FloatArray,
    options: MmaOptions,
    solver: MmaSubproblemSolver | None,
) -> MmaSubproblemResult:
    """Solve one MMA subproblem with the native method or a custom solver.

    Parameters
    ----------
    model : _MmaModel | _QuadraticModel
        Subproblem model.
    design : FloatArray
        Current design in the subproblem coordinates, shape (n,); the start of a custom solver.
    alpha, beta : FloatArray
        Move bounds with ``alpha < beta``, shape (n,).
    options : MmaOptions
        Source of ``subproblem_tolerance``, ``subproblem_max_iterations``, and
        ``newton_system``.
    solver : MmaSubproblemSolver | None
        Custom solver, or None for the native method.

    Returns
    -------
    MmaSubproblemResult
        Solution and solver evidence.
    """
    if solver is None:
        if isinstance(model, _QuadraticModel):
            return _quadratic_subproblem(model, alpha, beta, options)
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
    """Solve one reciprocal MMA subproblem from its coefficients.

    The subproblem is step 5 of the module docstring: row zero of the coefficients is the
    objective, and the later rows are inequalities. Equalities are linearized about
    ``initial_design`` and written as two rows each. :func:`method_of_moving_asymptotes` solves
    every iteration with the same solver. Nonnegative coefficients and bounds strictly inside the
    asymptotes make the subproblem convex.

    Parameters
    ----------
    initial_design : array_like
        One design, flattened to n values: the linearization point of the equalities and the
        start of a custom solver.
    positive_coefficients : array_like
        Coefficients p of ``1 / (upper_asymptote - x)``, at least 0, shape (1 + n_inequalities,
        n). One vector means the objective only.
    negative_coefficients : array_like
        Coefficients q of ``1 / (x - lower_asymptote)``, at least 0, with the same shape.
    constants : array_like
        Row constants r, shape (1 + n_inequalities,).
    lower_asymptote, upper_asymptote : array_like
        Finite asymptotes, shape (n,), strictly below and above the subproblem bounds.
    lower_bound, upper_bound : array_like
        Move bounds, shape (n,), with ``lower_bound < upper_bound``. Remove fixed coordinates
        before the call.
    equality_initial_values : array_like or None
        Equality residuals at ``initial_design``, shape (n_equalities,). None means no
        equalities.
    equality_gradients : array_like or None
        Equality gradients at ``initial_design``, shape (n_equalities, n).
    options : MmaOptions | None
        Source of the artificial costs and the subproblem solver settings. None uses
        ``MmaOptions()``. The supplied coefficients require ``approximation="mma"``.
    subproblem_solver : MmaSubproblemSolver | None
        Replacement of the interior-point solver, as in :func:`method_of_moving_asymptotes`.

    Returns
    -------
    MmaSubproblemResult
        Design, artificial variables, subproblem objective, and solver evidence. Check
        ``success`` before you use the design.

    Raises
    ------
    TypeError
        ``options`` is not an :class:`MmaOptions` or None, or a custom solver reports a success
        flag that is not a bool or None.
    ValueError
        The approximation is quadratic, the shapes do not agree, an asymptote, a coefficient,
        an equality value or gradient is not finite, a coefficient p or q is negative,
        a bound interval is empty, the bounds do not lie strictly inside the asymptotes,
        or a custom solver returns an invalid design.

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
    if options.approximation != "mma":
        raise ValueError("mma_subproblem requires approximation='mma' for reciprocal coefficients.")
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
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("asymptotes must contain only finite values.")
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
