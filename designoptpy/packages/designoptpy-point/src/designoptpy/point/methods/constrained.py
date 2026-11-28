# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate derivatives and qualify results for constrained local solvers.

The helpers take one bounded design point, its objective, and its inequality and equality
residuals. They return validated derivatives, stopping decisions, and final result records.
Configured analytic callbacks replace the corresponding numerical derivatives. The numerical
gradient and Jacobians reuse the objective and residuals that the solver already holds at the
design as their stencil base values. A derivative step therefore evaluates only its probe
designs. With an analytic callback, a derivative step evaluates no row.

The constraint residuals come from every source of the problem: linear rows and nonlinear
callbacks, through ``OptimizationProblem.evaluate_constraints``. The objective gradient uses the
shared ``(scalar, point)`` callback contract and the line search uses the shared ``LineSearch``
contract of the unconstrained methods.

Final verification solves a linear program (LP) over locally feasible directions with the Python
dense simplex. The feasible cone contains directions that satisfy the active linearized
inequalities and the linearized equalities and that do not leave the box at an active bound. The LP
minimizes the directional derivative over the section ``norm(d, 1) <= radius`` of that cone. A
descent rate ``-(g @ d) / radius`` above ``tolerance * max(1, ||pg_0||_inf)`` reveals first-order
descent and replaces a stagnation-based CONVERGED claim with STALLED. Here ``pg_0`` is the
projected gradient at the initial design, the scale of the gradient-method stationarity test. With
no active nonlinear constraint the LP minimum is ``-radius * ||pg||_inf``, so the descent rate is
``||pg||_inf`` and the check has the form of that test. This first-order check depends on
derivative accuracy and local constraint linearization; it does not prove a local minimum.

``StationarityOptions`` is the public record that configures this final check.
:func:`verify_constrained_stationarity` runs the same check on one caller-supplied design and
returns its ``StationarityEvidence``: the verdict, the descent rate and threshold, the LP
direction, the derivatives, the activity masks, and the LP result. The constrained results keep
the evidence of their final check in ``stationarity_evidence``. The sequential linear programming
(SLP), sequential quadratic programming (SQP), method of moving asymptotes (MMA), and penalty
methods also share the underscore-named helpers of this module.

Budget stops follow one contract. When the evaluation budget denies a callback batch of a
constrained method, the run returns ``MAX_EVALUATIONS`` with ``success=False`` instead of raising
``EvaluationBudgetExceededError``. The initial evaluation has two batches, the objective and then
the constraints.

- A denied objective batch leaves no evaluated design. The result holds the initial design with
  a NaN objective and ``final_constraints=None``.
- When only the constraint batch is denied, SLP, SQP, and MMA keep the observed objective of the
  start as ``objective_value`` and ``initial_objective_value``, with ``final_constraints=None``.
  The objective was observed and charged to the budget, so NaN would discard true evidence. No
  residual was observed, so the final feasibility check needs a constraint row. The budget
  denies it, and the result reports ``feasible=None``.
- The penalty and augmented-Lagrangian methods return a NaN objective for a denial in either
  batch.
- A later denial, including one in the final stationarity check, keeps the last accepted design
  with its objective, residuals, history, and counts. A denied stationarity check is not
  convergence evidence, so the claimed CONVERGED status becomes ``MAX_EVALUATIONS``.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point.differentiation import (
    DerivativePolicy,
    FirstDerivativeStencil,
    _general_stencil_derivative,
    _jacobian_sweep,
    _sweep_callback,
)
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _gradient,
    _projected_gradient,
    _single_initial_point,
    objective_change_within_tolerance,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    ObjectiveFunction,
    OptimizationProblem,
    PenalizedObjectiveValues,
    _as_real_scalar,
)
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    ConvergenceFunction,
    ConvergenceState,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    ObjectiveEvaluation,
    OptimizationStatus,
    StationarityEvidence,
)

JacobianFunction = Callable[[OptimizationProblem, FloatArray], tuple[FloatArray, FloatArray]]


ConstraintEvaluator = Callable[[ArrayLike], ConstraintValues]
"""Function ``(points) -> ConstraintValues`` that evaluates every constraint source of a problem.
"""


@dataclass(frozen=True, slots=True, eq=False)
class StationarityOptions(ImmutableArrayRecord):
    """Configure final first-order verification for constrained local methods.

    By default, verify=True checks a claimed converged result at a feasible design for remaining
    first-order descent. The verification linear program (LP) minimizes the directional
    derivative ``g @ d`` over the directions d with ``norm(d, 1) <= radius`` that keep the active
    linearized constraints and the active bounds. The claim passes when the LP reports an optimum
    and its descent rate ``-(g @ d) / radius`` is at most ``tolerance * max(1, ||pg_0||_inf)``.
    Here ``pg_0`` is the projected gradient at the initial design (the stationarity scale of
    steepest descent and the other line-search methods). Otherwise the result reports STALLED.
    The Python dense :func:`simplex` solves the LP.

    The 1-norm ball is the dual of the infinity norm. Without an active nonlinear constraint the
    LP minimum is ``-radius * ||pg||_inf``, where pg is the projected gradient at the final
    design. The descent rate is then ``||pg||_inf``, and the check has the form of the
    gradient-method test ``||pg||_inf <= gradient_tolerance * max(1, ||pg_0||_inf)``.
    The default tolerance follows from the stopping rule. Near a minimizer, an objective change
    of about tau corresponds to a first-order descent rate of about ``sqrt(tau)``. The default is
    therefore ``max(sqrt(constraint_tolerance), 1e-6)``, 1e-3 for the default constraint
    tolerance 1e-6. Set ``tolerance=1e-6`` for the strictness of the gradient-method default.
    Slowly converging methods, such as SLP on a curved constraint, then often report STALLED.

    Activity: an inequality is active when its residual is at least ``-active_set_tolerance``. A
    bound is active within ``active_set_tolerance`` times the finite design width of its
    coordinate (one for an infinite width). The relative distance keeps a narrow box free. It
    also accepts designs that an interior-point subproblem (MMA) keeps a small distance inside a
    bound.

    The test uses linearized constraints, so its reliability depends on derivative accuracy and
    constraint regularity. Here, regularity requires the local constraint derivatives to
    represent feasible directions accurately. The check is tolerance-limited first-order
    evidence; it does not prove a local minimum.

    Parameters
    ----------
    verify : bool
        True verifies convergence against the linearized feasible cone. The default is True.
    tolerance : float | None
        Finite nonnegative largest accepted descent rate, relative to ``max(1, ||pg_0||_inf)``.
        None (default) uses ``max(sqrt(constraint_tolerance), 1e-6)``.
    active_set_tolerance : float | None
        Finite nonnegative activity threshold: an inequality with residual at least
        ``-active_set_tolerance`` is active, and a bound is active within
        ``active_set_tolerance`` times its finite design width. None (default) uses
        ``max(constraint_tolerance, 1e-8)``.
    radius : float
        Positive finite radius of the 1-norm ball of trial directions, default 1. The LP value
        grows in proportion to it, and the test divides it by the radius, so the decision does
        not depend on the radius except through rounding.
    simplex_max_iterations : int
        Nonnegative pivot budget of the verification LP, default 100 (the :class:`SimplexOptions`
        default). A budget that ends the LP before an optimum gives STALLED.
    simplex_tolerance : float
        Positive finite certificate and materiality tolerance of the verification LP, default
        ``1e-10``; see :class:`SimplexOptions`.
    simplex_pivot_rule : {'dantzig', 'bland'}
        Pivot rule of the verification LP, default ``'dantzig'``; see :class:`SimplexOptions`.

    Notes
    -----
    The check returns its evidence (:class:`~designoptpy.point.StationarityEvidence`), including
    the LP result without pivot history. It solves the LP with
    ``SimplexOptions(retain_tableau=False, history_limit=0)`` and still offers only these three
    simplex controls.
    """

    verify: bool = True
    tolerance: float | None = None
    active_set_tolerance: float | None = None
    radius: float = 1.0
    simplex_max_iterations: int = 100
    simplex_tolerance: float = 1e-10
    simplex_pivot_rule: Literal["dantzig", "bland"] = "dantzig"

    def __post_init__(self) -> None:
        """Validate final first-order descent controls before a verification solve.

        The method requires a boolean verify flag, finite nonnegative tolerances or None, a
        positive finite radius, a nonnegative integer pivot budget, a positive finite simplex
        tolerance, and a listed pivot rule. It normalizes numeric fields and freezes array-record
        state after validation.

        No explicit inputs. The initialized fields are documented on :class:`StationarityOptions`.

        Returns
        -------
        None
            The method validates and initializes this StationarityOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError
            verify is not a boolean, simplex_max_iterations is not an integer, or
            simplex_pivot_rule is not a string.
        ValueError
            A tolerance is negative or not finite, radius or simplex_tolerance is not positive
            and finite, simplex_max_iterations is negative, or simplex_pivot_rule is not
            'dantzig' or 'bland'.
        """
        if not isinstance(self.verify, bool):
            raise TypeError("verify must be boolean")
        for name in ("tolerance", "active_set_tolerance", "radius"):
            value = getattr(self, name)
            if value is None and name != "radius":
                continue
            value = _as_real_scalar(value, name=name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if self.radius <= 0.0:
            raise ValueError("radius must be positive")
        object.__setattr__(
            self,
            "simplex_max_iterations",
            validate_integer(self.simplex_max_iterations, "simplex_max_iterations", minimum=0),
        )
        simplex_tolerance = _as_real_scalar(self.simplex_tolerance, name="simplex_tolerance")
        if not np.isfinite(simplex_tolerance) or simplex_tolerance <= 0.0:
            raise ValueError("simplex_tolerance must be finite and positive")
        object.__setattr__(self, "simplex_tolerance", simplex_tolerance)
        if not isinstance(self.simplex_pivot_rule, str):
            raise TypeError("simplex_pivot_rule must be 'dantzig' or 'bland'")
        object.__setattr__(
            self,
            "simplex_pivot_rule",
            parse_choice(self.simplex_pivot_rule, ("dantzig", "bland"), name="simplex_pivot_rule"),
        )
        ImmutableArrayRecord.__post_init__(self)


def _constraint_jacobians(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    policy: DerivativePolicy | None = None,
    stencil: FirstDerivativeStencil = "three-point",
    *,
    relative_points: tuple[int, ...] | None = None,
    retain_record: bool = False,
) -> tuple[FloatArray, FloatArray, DerivativeResult | None]:
    """Estimate inequality and equality Jacobians at one bounded point in one stencil sweep.

    ``values`` holds the residuals at ``point``. The sweep reuses them as its base value.
    Each probe design evaluates the constraints once and stacks the inequality residuals above
    the equality residuals. The rows of the stacked Jacobian then split into the two families.
    The function returns matrices with one row per residual and one column per design variable.
    An absent family gives a zero-row matrix. Without residuals, no probe is evaluated.
    Bound-aware finite differences estimate first derivatives without querying
    outside the design box. The derivative policy sets the step, its mode
    (``use_relative_step_size``), ``typical_x``, and the probe rows of one call
    (``evaluation_batch_size``). Without ``relative_points`` the sweep uses the nominal
    ``stencil``; with them, the general stencil of :func:`designoptpy.core.numdiff.gradient`.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with at least one constraint source.
    point : FloatArray
        Design vector inside the bounds, shape (n_variables,).
    values : ConstraintValues
        One-row residuals at ``point``.
    policy : DerivativePolicy | None
        Step and row-cap policy, or None for the defaults.
    stencil : {"three-point", "two-point"}
        Nominal finite-difference stencil; default ``"three-point"``.
    relative_points : tuple[int, ...] | None
        Offsets of a general stencil, or None (default) for the nominal stencil. SLP, SQP, and
        MMA pass ``policy.jacobian_relative_points`` in their iterations; the final
        stationarity check passes None.
    retain_record : bool
        True also returns the finite-difference record of the stacked sweep.

    Returns
    -------
    inequality : FloatArray
        Inequality Jacobian, shape (n_inequalities, n_variables).
    equality : FloatArray
        Equality Jacobian, shape (n_equalities, n_variables).
    record : DerivativeResult | None
        Record of the stacked sweep with ``retain_record``: ``values[0]`` is the stacked
        Jacobian, and ``function_values`` holds the inequality residuals followed by the
        equality residuals of each evaluated design. None without ``retain_record`` or without
        residuals.
    """
    constraints = _required_constraints(problem)
    inequality_count = values.inequality.shape[1]
    if inequality_count + values.equality.shape[1] == 0:
        return np.empty((0, point.size)), np.empty((0, point.size)), None

    def stacked(residuals: ConstraintValues) -> FloatArray:
        """Return the inequality residuals followed by the equality residuals of each design.

        Parameters
        ----------
        residuals : ConstraintValues
            Real inequality and equality residual rows, one row per design. The function
            preserves their column order.

        Returns
        -------
        FloatArray
            Residual rows, shape ``(n_designs, n_inequalities + n_equalities)``: inequality
            entries followed by equality entries. Empty families add no entries.
        """
        return np.hstack((residuals.inequality, residuals.equality))

    policy = policy or DerivativePolicy()
    known = stacked(values)[0]
    record: DerivativeResult | None = None
    if relative_points is not None:
        result = _general_stencil_derivative(
            lambda rows: stacked(constraints(rows)),
            point,
            order=1,
            relative_points=relative_points,
            base_step=policy.jacobian_step,
            typical_x=policy.typical_x,
            use_relative_step_size=policy.use_relative_step_size,
            bounds=problem.bounds,
            value_at_point=known,
            output_width=known.size,
            evaluation_batch_size=policy.evaluation_batch_size,
            retain_record=retain_record,
        )
        jacobian = np.array(result.values[0], dtype=np.float64)
        record = result if retain_record else None
    else:
        callback, batched = _sweep_callback(
            lambda candidate_point: stacked(constraints(candidate_point))[0],
            lambda rows: stacked(constraints(rows)),
            policy.evaluation_batch_size,
        )
        jacobian, record = _jacobian_sweep(
            callback,
            point,
            base_step=policy.jacobian_step,
            typical_x=policy.typical_x,
            bounds=problem.bounds,
            value_at_point=known,
            batched=batched,
            stencil=stencil,
            use_relative_step_size=policy.use_relative_step_size,
            retain_record=retain_record,
        )
    return jacobian[:inequality_count], jacobian[inequality_count:], record


def _jacobians(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    jacobian_function: JacobianFunction | None,
    policy: DerivativePolicy | None = None,
    stencil: FirstDerivativeStencil = "three-point",
    *,
    relative_points: tuple[int, ...] | None = None,
    retain_record: bool = False,
) -> tuple[FloatArray, FloatArray, DerivativeResult | None]:
    """Return validated inequality and equality Jacobians for one design.

    ``values`` holds the residuals at point, which the calling solver already evaluated. They set
    the expected row counts, and the numerical route reuses them as its stencil base value, so
    this function evaluates no constraint row at point itself. It uses a caller-supplied
    jacobian_function or bound-aware numerical constraint derivatives. It checks matrix shapes
    against the residual counts and requires finite entries. Each row describes one residual's local
    change with the design coordinates.

    Reuse of a known evaluation at exactly the same design saves callback rows under the total
    evaluation budget and keeps deterministic values unchanged. A stateful
    or noisy constraint callback would give another value at a fresh query; the derivative then
    uses the value that the solver already holds for that design.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with at least one constraint source.
    point : FloatArray
        Design vector inside the bounds, shape (n_variables,).
    values : ConstraintValues
        One-row residuals at ``point`` from every constraint source of ``problem``.
    jacobian_function : JacobianFunction | None
        Analytic callback ``(problem, point) -> (inequality, equality)``, or None for finite
        differences.
    policy : DerivativePolicy | None
        Step and row-cap policy of the numerical route, or None for the defaults.
    stencil : {"three-point", "two-point"}
        Nominal finite-difference stencil of the numerical route; default ``"three-point"``.
        SLP, SQP, and MMA pass ``policy.first_derivative_stencil`` in their iterations; the
        final stationarity check keeps the default.
    relative_points : tuple[int, ...] | None
        Offsets of a general stencil of the numerical route, or None (default) for the nominal
        stencil. SLP, SQP, and MMA pass ``policy.jacobian_relative_points`` in their iterations;
        the final stationarity check keeps None.
    retain_record : bool
        True also returns the finite-difference record of the numerical route.

    Returns
    -------
    inequality : FloatArray
        Finite inequality Jacobian, shape (n_inequalities, n_variables).
    equality : FloatArray
        Finite equality Jacobian, shape (n_equalities, n_variables).
    record : DerivativeResult | None
        Record of the stacked numerical sweep with ``retain_record`` (see
        :func:`_constraint_jacobians`); None without it, for ``jacobian_function``, or without
        residuals.

    Raises
    ------
    ValueError
        A matrix has another shape or holds NaN or infinity, or the problem has no constraints.
    """
    _required_constraints(problem)
    record: DerivativeResult | None = None
    if jacobian_function is None:
        *matrices, record = _constraint_jacobians(
            problem,
            point,
            values,
            policy,
            stencil,
            relative_points=relative_points,
            retain_record=retain_record,
        )
    else:
        matrices = list(jacobian_function(problem, point.copy()))
    expected_inequality = (values.inequality.shape[1], point.size)
    expected_equality = (values.equality.shape[1], point.size)
    inequality = as_float_array(matrices[0], name="jacobian_function")
    equality = as_float_array(matrices[1], name="jacobian_function")
    if inequality.shape != expected_inequality or equality.shape != expected_equality:
        raise ValueError("jacobian_function returned matrices with incompatible shapes.")
    if not np.all(np.isfinite(inequality)) or not np.all(np.isfinite(equality)):
        raise ValueError("jacobian_function returned non-finite values.")
    return inequality, equality, record


def _check_gradient(
    objective: Callable[[FloatArray], float],
    objective_rows: Callable[[FloatArray], FloatArray] | None,
    point: FloatArray,
    policy: DerivativePolicy,
    gradient_function: GradientFunction | None,
    bounds: Bounds,
    *,
    value_at_point: float | None,
) -> FloatArray:
    """Return the objective gradient of the final stationarity check.

    The check keeps the accurate nominal three-point stencil. It ignores
    ``first_derivative_stencil`` and ``gradient_relative_points`` of the policy, but it uses the
    policy step ``gradient_step``, its mode ``use_relative_step_size``, ``typical_x``, and the row
    cap ``evaluation_batch_size``. A ``gradient_function`` replaces the finite differences.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar objective of one design vector.
    objective_rows : Callable[[FloatArray], FloatArray] | None
        Batch form of ``objective``: design rows to one value per row. It may be None only
        with ``policy.evaluation_batch_size=1``.
    point : FloatArray
        Design vector inside ``bounds``, shape (n_variables,).
    policy : DerivativePolicy
        Steps, step mode, ``typical_x``, and row cap of the check.
    gradient_function : GradientFunction | None
        Analytic objective gradient, or None for finite differences.
    bounds : Bounds
        Design box; every probe stays inside it.
    value_at_point : float | None
        Known objective at ``point``, the stencil base value, or None to evaluate it.

    Returns
    -------
    FloatArray
        Finite gradient, shape (n_variables,).

    Raises
    ------
    ValueError
        The callback or the stencil returns a value that is not one finite real number per
        variable, or ``objective_rows`` is None with another row cap than ``1``.
    """
    gradient, _ = _gradient(
        objective,
        point,
        policy.gradient_step,
        gradient_function,
        bounds,
        value_at_point=value_at_point,
        typical_x=policy.typical_x,
        objective_rows=objective_rows,
        use_relative_step_size=policy.use_relative_step_size,
        evaluation_batch_size=policy.evaluation_batch_size,
    )
    return gradient


def _constrained_has_converged(
    previous_point: FloatArray,
    next_point: FloatArray,
    previous_fun: float,
    next_objective_value: float,
    constraints: ConstraintValues,
    iteration: int,
    tolerance: float,
    convergence_function: ConvergenceFunction | None,
    *,
    require_feasible: bool,
    relative_tolerance: float,
) -> bool:
    """Compare successive objective values and optionally require constraint feasibility.

    If convergence_function is supplied, the function returns its boolean decision for one
    :class:`ConvergenceState` with both designs, both objective values, the iteration, the
    absolute tolerance, and the residuals at the new design, without applying the default
    checks; the state does not carry ``relative_tolerance``. Otherwise, it applies
    :func:`~designoptpy.point.objective_change_within_tolerance` with the absolute ``tolerance``
    and the ``relative_tolerance``. If require_feasible is true, it also uses the constraint
    values' own feasibility tolerances. Objective stagnation alone does not rule out feasible
    first-order descent. Final result verification supplies that separate stationarity check.

    Parameters
    ----------
    previous_point, next_point : FloatArray
        Designs before and after the iteration, shape (n_variables,); equal after a zero step.
    previous_fun, next_objective_value : float
        Evaluator scalars before and after the iteration.
    constraints : ConstraintValues
        One-row residuals at the new design.
    iteration : int
        Completed iteration number, passed to a custom criterion.
    tolerance : float
        Nonnegative absolute objective-change tolerance.
    convergence_function : ConvergenceFunction | None
        Custom criterion ``(state) -> bool``, or None for the default rule.
    require_feasible : bool
        True also requires feasible residuals in the default rule.
    relative_tolerance : float
        Finite nonnegative objective-change tolerance relative to
        ``max(|previous_fun|, |next_objective_value|)`` in the default rule; zero keeps the
        absolute rule.

    Returns
    -------
    bool
        True when the stopping rule fires. This is a stop signal, not a stationarity
        certificate.
    """
    if convergence_function is not None:
        state = ConvergenceState(
            iteration=iteration,
            point=next_point,
            starting_point=previous_point,
            objective_value=next_objective_value,
            starting_objective_value=previous_fun,
            tolerance=tolerance,
            constraints=constraints,
        )
        return bool(convergence_function(state))
    objective_converged = objective_change_within_tolerance(
        previous_fun,
        next_objective_value,
        absolute_tolerance=tolerance,
        relative_tolerance=relative_tolerance,
    )
    return objective_converged and (not require_feasible or bool(constraints.feasible()[0]))


def _required_constraints(problem: OptimizationProblem) -> ConstraintEvaluator:
    """Return the evaluator of every constraint source, or reject a problem without one.

    The constrained local methods need residuals from the linear rows and from the nonlinear
    callbacks together. ``OptimizationProblem.evaluate_constraints`` gives both, linear columns
    first, with the tolerance of each source.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with a linear or a nonlinear constraint source. A source can have zero columns.

    Returns
    -------
    ConstraintEvaluator
        ``problem.evaluate_constraints``.

    Raises
    ------
    ValueError
        The problem has neither a linear nor a nonlinear constraint source.
    """
    if not problem.has_constraints:
        raise ValueError("this optimizer requires constraints.")
    return problem.evaluate_constraints


def _objective_evaluator(problem: OptimizationProblem) -> ObjectiveEvaluator:
    """Return an evaluator that scores only the scalarized objective of problem.

    The function removes the nonlinear and linear constraint sources before construction.
    Objective probes for gradients, Hessians, and line searches then call no constraint callback.
    The constrained local methods evaluate residuals explicitly where they use them.

    The default EvaluationOptions give every constraint term zero weight.
    Thus the evaluator scalar equals the scalarized objective with or without constraint sources.
    Removing the sources keeps every value and saves only the discarded constraint rows.

    Parameters
    ----------
    problem : OptimizationProblem
        Constrained problem.

    Returns
    -------
    ObjectiveEvaluator
        Evaluator with default options over a copy of ``problem`` without constraint sources.
    """
    return ObjectiveEvaluator(replace(problem, constraints=None, linear_constraints=None))


def _objective_observation(
    evaluator: ObjectiveEvaluator, point: FloatArray, retain_evaluation: bool
) -> tuple[float, ObjectiveEvaluation | None]:
    """Evaluate the objective of one design and keep its decomposition when requested.

    Both branches make the same single objective call, so retention never changes the counts.
    The decomposition record holds the raw objective columns and the scalarized objective of
    the design.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the scalarized objective; it counts the callback row.
    point : FloatArray
        Design vector, shape (n_variables,).
    retain_evaluation : bool
        True builds the :class:`ObjectiveEvaluation` of the design; False returns None.

    Returns
    -------
    value : float
        Evaluator scalar at ``point``.
    evaluation : ObjectiveEvaluation | None
        Decomposition of the same evaluation, or None when not retained.
    """
    if not retain_evaluation:
        return evaluator.scalar(point), None
    values, record = evaluator.evaluate_deferred(point)
    return float(values[0]), record(0)


@dataclass(slots=True, eq=False)
class _BudgetDenialRecorder:
    """Pass design rows to a subproblem objective and keep an evaluation-budget denial.

    The penalty and augmented-Lagrangian subproblems call the counted callbacks of the outer
    run. An inner solver, such as :func:`quasi_newton` or :func:`differential_evolution`, can
    catch a budget denial and return an early ``MAX_EVALUATIONS`` result. The recorder keeps the
    denial, so the outer loop can tell an outer budget stop from the own work limit of the inner
    solver. The outer loop then stops at its last accepted design: an interrupted inner solve is
    not evidence for outer progress or convergence.

    Attributes
    ----------
    objective : ObjectiveFunction
        Subproblem objective that receives design rows, shape (n_samples, n_variables).
    denial : EvaluationBudgetExceededError | None
        Last budget denial raised through this objective, or None when none occurred.
    """

    objective: ObjectiveFunction
    denial: EvaluationBudgetExceededError | None = None

    def __call__(self, points: FloatArray) -> FloatArray | float | PenalizedObjectiveValues:
        """Return the objective values of the rows, and record a budget denial before raising it.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        FloatArray | float | PenalizedObjectiveValues
            Output of ``objective``, unchanged.

        Raises
        ------
        EvaluationBudgetExceededError
            The evaluation budget denied a callback batch; the error is also kept in
            ``denial``.
        """
        try:
            return self.objective(points)
        except EvaluationBudgetExceededError as error:
            self.denial = error
            raise


def _constrained_result(
    problem: OptimizationProblem,
    current: FloatArray,
    current_objective_value: float,
    initial_objective_value: float,
    current_constraints: ConstraintValues | None,
    history: list[ConstrainedIteration],
    status: OptimizationStatus,
    message: str,
    evaluator: ObjectiveEvaluator,
    *,
    n_iterations: int,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    derivative_policy: DerivativePolicy | None = None,
    stationarity: StationarityOptions | None = None,
    initial_gradient: FloatArray | None = None,
    inequality_multipliers: FloatArray | None = None,
    known_derivatives: tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None = None,
) -> ConstrainedOptimizationResult:
    """Build the final constrained result and qualify a claimed convergence status.

    If stationarity verification is enabled and the final residuals are feasible, the function
    tests a claimed CONVERGED status with one more objective gradient and constraint Jacobian, or
    with ``known_derivatives`` of the unchanged final design. When
    a significant linearized feasible descent direction remains, or the verification LP ends without
    an optimum, the function replaces CONVERGED with STALLED. The stop rule fired, but first-order
    stationarity was not established. The message reports the descent rate and the acceptance
    threshold. Without a free coordinate (every bound pair equal), the only direction is zero, so
    the claim stands without a derivative or an LP, with the trivial evidence of
    :func:`verify_constrained_stationarity` and the threshold ``tolerance`` (scale one). This
    function does not change the status of an
    infeasible final design. It sets ``success`` False for that design, and the
    ``account_evaluations`` decorator later replaces a CONVERGED status with INFEASIBLE when its own
    final feasibility check fails. The finalizer separates a small objective change from feasibility
    and first-order optimality evidence.

    When the evaluation budget denies a batch of the stationarity check, the claim is not
    verified. The result then keeps the design, its objective, and its residuals, with status
    MAX_EVALUATIONS and ``success`` False; ``solver_status`` is also MAX_EVALUATIONS. The derivative
    counters include only the gradients that completed.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose bounds, constraints, and initial design the result reports.
    current : FloatArray
        Final design, shape ``(n_variables,)``.
    current_objective_value, initial_objective_value : float
        Evaluator scalars at the final and the initial design. NaN means that the budget denied
        the initial objective batch.
    current_constraints : ConstraintValues | None
        One-row residuals at ``current``, with their source tolerances. None means that the
        budget denied the initial evaluation or its constraint batch, so no residuals exist; the
        caller then passes MAX_EVALUATIONS and the result reports ``final_constraints=None``.
        The objective values can then be finite: the observed start objective.
    history : list[ConstrainedIteration]
        Retained iteration records. ``history_limit=0`` leaves it empty.
    status : OptimizationStatus
        Status claimed by the calling solver.
    message : str
        Message for the claimed status.
    evaluator : ObjectiveEvaluator
        Evaluator whose derivative and subproblem counters the result reports. The
        stationarity check adds one gradient evaluation to it.
    n_iterations : int
        Completed iterations of the run. The solver passes its own count, because the retained
        history can hold fewer records or none.
    gradient_function, jacobian_function : GradientFunction | None, JacobianFunction | None
        Optional analytic derivative callbacks for the stationarity check.
    derivative_policy : DerivativePolicy | None
        Finite-difference steps, step mode, ``typical_x``, and row cap of the check, used when a
        callback is omitted. The check keeps the nominal three-point stencil.
    stationarity : StationarityOptions | None
        Verification switch and tolerances; None uses the :class:`StationarityOptions`
        defaults, which verify.
    initial_gradient : FloatArray | None
        Objective gradient at the initial design, shape ``(n_variables,)``. Its projected
        infinity norm sets the acceptance scale ``max(1, ||pg_0||_inf)``. SLP, SQP, and MMA pass
        the gradient of their first iteration. None estimates it at the initial design when
        the check runs; that adds one gradient evaluation.
    inequality_multipliers : FloatArray | None
        Nonnegative multiplier estimates of the inequality residuals, shape
        ``(n_inequalities,)``, or None. Barrier mode of :func:`penalty_barrier` passes
        ``factor * B'(c)``, so an inequality that the barrier holds a small distance inside its
        boundary still counts as active (see :func:`verify_constrained_stationarity`).
    known_derivatives : tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None
        The design of the last linearization and its objective gradient, inequality Jacobian,
        and equality Jacobian, or None. SLP and SQP pass them. When ``current`` equals that
        design exactly and the policy uses the nominal three-point stencils of the check
        (``first_derivative_stencil="three-point"`` and no ``gradient_relative_points`` or
        ``jacobian_relative_points``), the check uses these derivatives instead of new
        estimates and adds no gradient evaluation. The reuse is exact for a deterministic model.

    Returns
    -------
    ConstrainedOptimizationResult
        Copied final and initial designs, retained history, final residuals, counters, the
        qualified status, ``success`` True only for CONVERGED at feasible residuals, and the
        evidence of a completed check in ``stationarity_evidence`` (None when the check did not
        run or the budget denied it).
    """
    stationarity = stationarity or StationarityOptions()
    derivative_policy = derivative_policy or DerivativePolicy()
    feasible = current_constraints is not None and bool(current_constraints.feasible()[0])
    has_free_coordinate = bool(np.any(problem.bounds.lower < problem.bounds.upper))
    evidence: StationarityEvidence | None = None
    claim_to_verify = (
        current_constraints is not None
        and status is OptimizationStatus.CONVERGED
        and feasible
        and stationarity.verify
    )
    if claim_to_verify and not has_free_coordinate and current_constraints is not None:
        # Every coordinate is fixed, so the projected start gradient is zero and the scale
        # max(1, ||pg_0||_inf) is exactly one; the evidence needs no evaluation.
        evidence = _fixed_design_evidence(
            current_constraints.inequality.shape[1],
            current.size,
            _descent_tolerance(stationarity, problem.constraint_tolerance),
        )
    if claim_to_verify and has_free_coordinate and current_constraints is not None:
        initial_point = _single_initial_point(problem)
        try:
            if initial_gradient is None:
                initial_gradient = _check_gradient(
                    evaluator.scalar,
                    evaluator.values,
                    initial_point,
                    derivative_policy,
                    gradient_function,
                    problem.bounds,
                    value_at_point=initial_objective_value,
                )
                evaluator.gradient_evaluations += 1
            initial_projected, _ = _projected_gradient(
                initial_gradient, initial_point, problem.bounds
            )
            scale = max(1.0, float(np.max(np.abs(initial_projected), initial=0.0)))
            # The last linearization belongs to the final design when the run ended without
            # moving; the check would compute the same derivatives again. It does so only with
            # the nominal three-point stencils of the check.
            reused = (
                known_derivatives
                if known_derivatives is not None
                and derivative_policy.first_derivative_stencil == "three-point"
                and derivative_policy.gradient_relative_points is None
                and derivative_policy.jacobian_relative_points is None
                and np.array_equal(known_derivatives[0], current)
                else None
            )
            checked = _stationarity_evidence(
                problem,
                current,
                current_constraints,
                problem.constraint_tolerance,
                evaluator.scalar,
                scale,
                objective_value=current_objective_value,
                gradient_function=gradient_function,
                jacobian_function=jacobian_function,
                policy=derivative_policy,
                options=stationarity,
                inequality_multipliers=inequality_multipliers,
                objective_rows=evaluator.values,
                known_gradient=None if reused is None else reused[1],
                known_jacobians=None if reused is None else (reused[2], reused[3]),
            )
            # Zero when the check reused the last linearization of the unchanged design.
            evaluator.gradient_evaluations += checked.gradient_evaluations
        except EvaluationBudgetExceededError as error:
            # An unverified claim is not convergence evidence: report the budget stop.
            status = OptimizationStatus.MAX_EVALUATIONS
            message = (
                "The stopping rule passed, but the evaluation budget denied a "
                f"{error.callback_kind} "
                f"batch of {error.requested_rows} rows of the stationarity check; the result "
                "keeps the last accepted design."
            )
        else:
            evidence = checked
            # A failed check always solved its LP: a blocked direction set is stationary.
            if not checked.stationary and checked.linear_program is not None:
                lp_status = checked.linear_program.status
                measure = float("nan") if checked.measure is None else checked.measure
                status = OptimizationStatus.STALLED
                message = (
                    "Stop rule fired before first-order stationarity was established: the "
                    f"verification LP ended with status {lp_status.value} and descent rate "
                    f"{measure:.3g}, above the threshold {checked.threshold:.3g}."
                    if lp_status is OptimizationStatus.OPTIMAL
                    else "Stop rule fired, but the stationarity verification LP ended with "
                    f"status {lp_status.value} instead of an optimum."
                )
    return ConstrainedOptimizationResult(
        problem=problem,
        point=current.copy(),
        objective_value=current_objective_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED and feasible,
        message=message,
        n_iterations=n_iterations,
        counts=EvaluationCounts(
            gradient=evaluator.gradient_evaluations,
            hessian=evaluator.hessian_evaluations,
            subproblems=evaluator.subproblem_evaluations,
        ),
        initial_point=_single_initial_point(problem),
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        final_constraints=current_constraints,
        stationarity_evidence=evidence,
    )


def _descent_tolerance(options: StationarityOptions, tolerance: float) -> float:
    """Return the resolved descent tolerance of the stationarity check.

    Parameters
    ----------
    options : StationarityOptions
        Check settings; ``options.tolerance`` overrides the default when it is not None.
    tolerance : float
        Nonnegative constraint tolerance of the problem.

    Returns
    -------
    float
        ``options.tolerance``, or ``max(sqrt(tolerance), 1e-6)`` when it is None.
    """
    return max(float(np.sqrt(tolerance)), 1e-6) if options.tolerance is None else options.tolerance


def _fixed_design_evidence(
    inequality_count: int, dimension: int, threshold: float
) -> StationarityEvidence:
    """Return the evidence of a design whose coordinates are all fixed.

    With every bound pair equal, the only direction is zero, so the design is stationary
    without a derivative or a linear program. No inequality is examined.

    Parameters
    ----------
    inequality_count : int
        Number of inequality residuals.
    dimension : int
        Number of design variables.
    threshold : float
        Acceptance threshold to report.

    Returns
    -------
    StationarityEvidence
        Stationary evidence with measure 0, a zero direction, no linearization, no LP, both
        bound masks all True, the inequality mask all False, and zero derivative counts.
    """
    return StationarityEvidence(
        stationary=True,
        measure=0.0,
        threshold=threshold,
        direction=np.zeros(dimension),
        directional_derivative=0.0,
        linearization=None,
        active_inequalities=np.zeros(inequality_count, dtype=bool),
        active_lower_bounds=np.ones(dimension, dtype=bool),
        active_upper_bounds=np.ones(dimension, dtype=bool),
        linear_program=None,
        gradient_evaluations=0,
        jacobian_evaluations=0,
    )


def verify_constrained_stationarity(
    problem: OptimizationProblem,
    point: ArrayLike,
    *,
    options: StationarityOptions | None = None,
    scale: float = 1.0,
    objective_value: float | None = None,
    constraint_values: ConstraintValues | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    derivative_policy: DerivativePolicy | None = None,
    inequality_multipliers: ArrayLike | None = None,
) -> StationarityEvidence:
    """Test first-order stationarity of one constrained design and return the evidence.

    The function checks one design of ``min f(x)`` subject to ``c(x) <= 0``, ``h(x) = 0``, and
    ``lower <= x <= upper``. It computes the objective gradient and the constraint Jacobians at
    the design, finds the active inequalities and bounds, and solves a linear program (LP) for
    the steepest first-order descent direction in the linearized feasible cone. It returns the
    verdict with the derivatives, the activity masks, the direction, and the LP result. SLP,
    SQP, MMA, and the penalty and barrier methods run the same check when their stopping rule
    passes at a feasible design. A failed check there changes CONVERGED to STALLED.

    Steps:

    1. The threshold is ``T = tolerance * scale``. A coordinate is fixed when its bounds are
       equal. It is active at its lower bound when it is fixed or
       ``x_i - lower_i <= active_set_tolerance * w_i``, with ``w_i`` the finite positive width
       (else 1), and in the same way at its upper bound.
    2. If every coordinate is fixed, the only direction is zero. The function returns the
       stationary evidence without a derivative or an LP.
    3. It computes the gradient ``g`` and the Jacobians ``J_c`` and ``J_h``, with the analytic
       callbacks or with bound-aware central finite differences. The known objective value and
       residuals are the stencil base values.
    4. Inequality i is active when ``c_i >= -active_set_tolerance``, or, with multiplier
       estimates, when ``lambda_i * max_j |J_c[i, j]| > T``.
    5. It solves ``min g @ d`` over ``d = p - q`` with ``p, q >= 0``, ``J_c[active] @ d <= 0``,
       ``J_h @ d == 0``, ``sum(p) + sum(q) <= radius``, ``p_i = 0`` at an active upper bound,
       and ``q_i = 0`` at an active lower bound. The LP retains no pivot record.
    6. The measure is ``max(0, -(g @ d)) / radius``. The design is stationary when the LP ends
       OPTIMAL and the measure is at most T.

    Parameters
    ----------
    problem : OptimizationProblem
        Supplies the objective (scalarized as by the constrained solvers, without constraint
        terms), every constraint source, the bounds, and ``constraint_tolerance``, which sets
        the default tolerances. A problem without a constraint source is valid: the cone then
        holds only the bound restrictions, and the check is the projected-gradient test.
    point : array_like
        One finite design inside the bounds, shape (n_variables,) or (1, n_variables).
    options : StationarityOptions | None
        Tolerances, radius, and LP controls; None uses the defaults. ``options.verify`` is
        ignored by this function.
    scale : float
        Finite positive scale of the threshold, default 1. The solvers pass
        ``max(1, ||pg_0||_inf)`` with the projected gradient at their initial design.
    objective_value : float | None
        Known finite objective at ``point``, the stencil base value. None lets the stencil
        evaluate the base row when it needs one.
    constraint_values : ConstraintValues | None
        One-row residuals at ``point``, also the Jacobian stencil base value. None evaluates
        ``problem.evaluate_constraints(point)`` once (one constraint batch).
    gradient_function : GradientFunction | None
        Analytic ``(scalar, point) -> gradient`` callback, or None for finite differences.
    jacobian_function : JacobianFunction | None
        Analytic ``(problem, point) -> (inequality, equality)`` callback, or None for finite
        differences.
    derivative_policy : DerivativePolicy | None
        Finite-difference controls, or None for the defaults: the steps ``gradient_step`` and
        ``jacobian_step``, the step mode ``use_relative_step_size``, ``typical_x``, and the row
        cap ``evaluation_batch_size``. The check always uses the nominal three-point stencil, so
        it does not use the stencil offsets or ``first_derivative_stencil`` of the policy.
    inequality_multipliers : array_like | None
        Finite nonnegative multiplier estimates, one per inequality residual, or None.

    Returns
    -------
    StationarityEvidence
        Verdict, measure, threshold, direction, directional derivative, derivatives, activity
        masks, LP result, and derivative counts. The function changes no counter of the
        problem; the evidence reports the derivative counts.

    Raises
    ------
    TypeError
        ``options`` is not StationarityOptions, or ``derivative_policy`` is not
        DerivativePolicy.
    ValueError
        Before any callback: the point is not one finite design inside the bounds, ``scale`` is
        not finite and positive, ``objective_value`` is not finite, ``constraint_values`` does
        not hold one row with the residual columns of the problem, or the multiplier estimates
        are not finite, nonnegative, and one per inequality residual. A derivative callback of
        the wrong form raises its own ValueError.
    EvaluationBudgetExceededError
        Only inside an accounted solver call, when the budget denies a callback batch. Outside a
        solver call no evaluation budget applies.

    Notes
    -----
    Theory: by Farkas' lemma, ``g @ d >= 0`` on the linearized feasible cone is the
    Karush-Kuhn-Tucker (KKT) stationarity condition with nonnegative inequality multipliers. The
    split ``d = p - q`` is the LP form of ``norm(d, 1) <= radius``. The 1-norm ball is the dual of
    the infinity norm, so without an active nonlinear constraint the LP value is
    ``-radius * ||pg||_inf``, and the test equals the projected-gradient test of the gradient
    methods. Inactive bounds do not limit d, so a short distance to an inactive bound cannot hide
    a large gradient: minimizing ``-x`` on ``[0, 1e-8]`` fails at every design below the upper
    bound. The default tolerance ``max(sqrt(t), 1e-6)`` follows from the stopping rule: an
    objective change of about t corresponds to a first-order rate of about ``sqrt(t)``.

    A barrier subproblem keeps its design a distance ``mu / lambda`` inside an active
    inequality, which can exceed the activity tolerance. The multiplier rule of step 4 keeps that
    row; removing it would let the LP report about that rate as descent.

    Limits: the check is tolerance-limited first-order evidence at one design. It depends on the
    derivative accuracy and on the constraint regularity, and it does not prove a local minimum.
    An LP that does not end OPTIMAL fails the check. With a nonlinear constraint source, the
    residual counts of that source are known only from its outputs, so a supplied
    ``constraint_values`` is checked against the linear rows before any callback, and against
    the Jacobian rows when the derivatives are computed.

    Examples
    --------
    On the unit circle, ``-x1 - x2`` has no feasible descent at the touching point:

    >>> import numpy as np
    >>> from designoptpy.point import (
    ...     Bounds, NonlinearConstraints, OptimizationProblem, verify_constrained_stationarity
    ... )
    >>> problem = OptimizationProblem(
    ...     objective=lambda x: -x[:, 0] - x[:, 1],
    ...     initial_design=np.zeros(2),
    ...     bounds=Bounds([-2.0, -2.0], [2.0, 2.0]),
    ...     constraints=NonlinearConstraints(inequality=lambda x: np.sum(x**2, axis=1) - 1.0),
    ... )
    >>> evidence = verify_constrained_stationarity(problem, np.full(2, np.sqrt(0.5)))
    >>> bool(evidence.stationary), bool(evidence.active_inequalities[0])
    (True, True)
    """
    options = StationarityOptions() if options is None else options
    if not isinstance(options, StationarityOptions):
        raise TypeError("options must be StationarityOptions.")
    policy = DerivativePolicy() if derivative_policy is None else derivative_policy
    if not isinstance(policy, DerivativePolicy):
        raise TypeError("derivative_policy must be DerivativePolicy.")
    dimension = problem.bounds.dimension
    design = as_float_array(point, name="point")
    if (
        design.ndim not in (1, 2)
        or design.shape[-1] != dimension
        or design.size != dimension
        or not np.all(np.isfinite(design))
        or not bool(problem.bounds.contains(design.reshape(1, -1))[0])
    ):
        raise ValueError("point must be one finite design inside the bounds.")
    design = design.reshape(-1)
    scale = _as_real_scalar(scale, name="scale")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be finite and positive.")
    if objective_value is not None:
        objective_value = _as_real_scalar(objective_value, name="objective_value")
        if not np.isfinite(objective_value):
            raise ValueError("objective_value must be finite.")
    linear = problem.linear_constraints
    linear_counts = (
        (0, 0)
        if linear is None
        else (
            0 if linear.inequality_matrix is None else linear.inequality_matrix.shape[0],
            0 if linear.equality_matrix is None else linear.equality_matrix.shape[0],
        )
    )
    if constraint_values is not None:
        counts = (constraint_values.inequality.shape[1], constraint_values.equality.shape[1])
        # A nonlinear source adds columns after the linear rows; only its outputs show how many.
        known_width = problem.constraints is None
        if constraint_values.sample_count != 1 or (
            counts != linear_counts
            if known_width
            else counts[0] < linear_counts[0] or counts[1] < linear_counts[1]
        ):
            raise ValueError(
                "constraint_values must hold one row with the residual columns of the problem."
            )
    multipliers: FloatArray | None = None
    if inequality_multipliers is not None:
        multipliers = as_float_array(inequality_multipliers, name="inequality_multipliers")
        multipliers = multipliers.reshape(-1)
        expected = (
            constraint_values.inequality.shape[1]
            if constraint_values is not None
            else linear_counts[0]
            if problem.constraints is None
            else None
        )
        if (
            not np.all(np.isfinite(multipliers))
            or np.any(multipliers < 0.0)
            or (expected is not None and multipliers.size != expected)
        ):
            raise ValueError(
                "inequality_multipliers must be finite, nonnegative, and one per inequality "
                "residual."
            )
    values = (
        problem.evaluate_constraints(design.reshape(1, -1))
        if constraint_values is None
        else constraint_values
    )
    if multipliers is not None and multipliers.size != values.inequality.shape[1]:
        raise ValueError(
            "inequality_multipliers must be finite, nonnegative, and one per inequality residual."
        )
    tolerance = problem.constraint_tolerance
    if not np.any(problem.bounds.lower < problem.bounds.upper):
        return _fixed_design_evidence(
            values.inequality.shape[1], dimension, _descent_tolerance(options, tolerance) * scale
        )
    evaluator = _objective_evaluator(problem)
    return _stationarity_evidence(
        problem,
        design,
        values,
        tolerance,
        evaluator.scalar,
        scale,
        objective_value=objective_value,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        policy=policy,
        options=options,
        inequality_multipliers=multipliers,
        objective_rows=evaluator.values,
    )


def _stationarity_evidence(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    tolerance: float,
    objective: Callable[[FloatArray], float],
    scale: float,
    *,
    objective_value: float | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    policy: DerivativePolicy | None = None,
    options: StationarityOptions | None = None,
    inequality_multipliers: FloatArray | None = None,
    objective_rows: Callable[[FloatArray], FloatArray] | None = None,
    known_gradient: FloatArray | None = None,
    known_jacobians: tuple[FloatArray, FloatArray] | None = None,
) -> StationarityEvidence:
    """Check whether the linearized feasible cone permits significant first-order descent.

    This is the private core of :func:`verify_constrained_stationarity` and of the final check
    of the constrained solvers. It also takes the solver-only inputs ``objective_rows``,
    ``known_gradient``, and ``known_jacobians``, and it does not validate its inputs.

    The function evaluates the objective gradient and constraint Jacobians with the configured
    providers or numerical policy. The numerical derivatives keep the nominal three-point
    stencil; they use the policy steps, step mode, ``typical_x``, and row cap. The known
    objective value and residuals at ``point`` are the
    stencil base values, so the check evaluates only probe designs. The function includes the
    active inequalities and all equality rows. It minimizes the directional derivative over the
    1-norm ball of radius ``radius`` in that cone with the Python dense simplex. It reports
    stationary only when the simplex reports an optimum and the descent rate ``-(g @ d) /
    radius`` is at most ``tolerance * scale``. First-order stationarity means no significant
    feasible descent in this local linear model. It does not establish a local or global minimum.

    The linear program is::

        minimize    g @ d
        subject to  J_active @ d <= 0,  J_equality @ d == 0,  norm(d, 1) <= radius,
                    d_i >= 0 at an active lower bound, d_i <= 0 at an active upper bound,
                    d_i == 0 for a fixed coordinate.

    Activity: an inequality is active when its residual is at least ``-active_set_tolerance``. A
    bound is active within ``active_set_tolerance`` times the finite design width of its
    coordinate (one for an infinite width). The relative distance keeps a narrow box free. It
    also accepts designs that an interior-point subproblem (MMA) keeps a small distance inside a
    bound.

    A barrier subproblem keeps its design a distance ``mu / lambda`` inside an active
    inequality, with factor mu and multiplier lambda. This distance can exceed
    ``active_set_tolerance``. ``inequality_multipliers`` supplies the estimates lambda_i. An
    inequality is then also active when ``lambda_i * ||J_i||_inf`` exceeds the threshold.
    Removing its row would let the LP move toward it and report about that rate as descent. An
    inequality with a smaller term cannot change the decision by more than the threshold.

    Inactive bounds do not truncate d: the check measures the direction of descent, not the
    distance to a bound.

    The 1-norm ball enters the LP through the split ``d = p - q`` with ``p, q >= 0`` and
    ``sum(p) + sum(q) <= radius``. Every feasible pair gives ``u = p + q`` with
    ``-u <= d <= u`` and ``sum(u) <= radius``. Every d in the ball has such a pair
    (``p = max(d, 0)``, ``q = max(-d, 0)``). So this is the LP form of ``norm(d, 1) <= radius``.
    The split has a feasible start at ``p = q = 0``.

    A sign restriction removes the blocked part (p_i at an active upper bound, q_i at an active
    lower bound) from the LP. When every part is blocked, ``d = 0`` is the only direction and
    the check passes without an LP.

    The 1-norm ball is the dual of the infinity norm, so without an active nonlinear constraint
    the minimum is ``-radius * ||pg||_inf``, where pg is the projected gradient. The defaults
    are ``tolerance = max(sqrt(constraint_tolerance), 1e-6)`` and
    ``active_set_tolerance = max(constraint_tolerance, 1e-8)``.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose bounds and constraint sources define the cone. Without residual columns
        (for example, without a constraint source), the cone holds only the bound restrictions
        and no Jacobian is evaluated.
    point : FloatArray
        Design vector inside the bounds, shape (n_variables,).
    values : ConstraintValues
        One-row residuals at ``point``; also the base value of the numerical Jacobian stencil.
    tolerance : float
        Nonnegative constraint tolerance that sets the default descent and activity tolerances.
    objective : Callable[[FloatArray], float]
        Scalar objective of one design vector.
    scale : float
        Acceptance scale ``max(1, ||pg_0||_inf)``, at least one.
    objective_value : float | None
        Known objective at ``point``, the stencil base value; None evaluates it when needed.
    gradient_function : GradientFunction | None
        Analytic objective gradient, or None for bound-aware finite differences.
    jacobian_function : JacobianFunction | None
        Analytic constraint Jacobians, or None for finite differences.
    policy : DerivativePolicy | None
        Steps, step mode, ``typical_x``, and row cap of the numerical derivatives, or None for
        the defaults.
    options : StationarityOptions | None
        Radius, thresholds, and simplex settings, or None for the defaults.
    inequality_multipliers : FloatArray | None
        Nonnegative multiplier estimates, one per inequality residual, or None.
    objective_rows : Callable[[FloatArray], FloatArray] | None
        Batch form of ``objective`` (design rows to one value per row). The numerical gradient
        uses it when ``policy.evaluation_batch_size`` is not ``1``; it may be None only with
        ``evaluation_batch_size=1``.
    known_gradient : FloatArray | None
        Objective gradient at ``point`` that the caller already holds, or None to estimate it.
    known_jacobians : tuple[FloatArray, FloatArray] | None
        Inequality and equality Jacobians at ``point`` that the caller already holds, or None
        to estimate them.

    Returns
    -------
    StationarityEvidence
        ``stationary`` is True when the simplex reports OPTIMAL and the descent rate is at most
        the threshold: no significant first-order feasible descent remains. It is False when
        descent remains or the LP ends without an optimum. ``measure`` is the descent rate
        ``max(0, -(g @ d)) / radius`` in objective units per design unit, None when the LP value
        is not finite. ``linear_program`` is None when every direction is blocked. Each
        derivative count is 1 when this call computed the derivative and 0 when it reused a
        known one or the problem has no residual column.
    """
    options = options or StationarityOptions()
    threshold = _descent_tolerance(options, tolerance) * scale
    active_tolerance = (
        max(tolerance, 1e-8)
        if options.active_set_tolerance is None
        else options.active_set_tolerance
    )
    # A bound is active within active_tolerance times its finite width (one for an infinite or
    # zero width). A fixed coordinate (equal bounds) is active at both bounds.
    lower_bound, upper_bound = problem.bounds.lower, problem.bounds.upper
    width = upper_bound - lower_bound
    bound_scale = np.where(np.isfinite(width) & (width > 0.0), width, 1.0)
    fixed = lower_bound == upper_bound
    active_lower = fixed | (point - lower_bound <= active_tolerance * bound_scale)
    active_upper = fixed | (upper_bound - point <= active_tolerance * bound_scale)

    policy = policy or DerivativePolicy()
    gradient = (
        _check_gradient(
            objective,
            objective_rows,
            point,
            policy,
            gradient_function,
            problem.bounds,
            value_at_point=objective_value,
        )
        if known_gradient is None
        else known_gradient
    )
    jacobian_evaluations = 0
    if values.inequality.shape[1] + values.equality.shape[1] == 0:
        inequality = equality = np.empty((0, point.size))
    elif known_jacobians is not None:
        inequality, equality = known_jacobians
    else:
        inequality, equality, _ = _jacobians(problem, point, values, jacobian_function, policy)
        jacobian_evaluations = 1
    # Copies: an analytic callback can reuse its output buffers.
    linearization = ConstraintLinearization(
        point=point,
        objective_gradient=gradient,
        inequality_jacobian=inequality,
        equality_jacobian=equality,
    )
    active = values.inequality.reshape(-1) >= -active_tolerance
    if inequality_multipliers is not None and inequality.shape[0] > 0:
        multiplier_term = as_float_array(
            inequality_multipliers, name="inequality_multipliers"
        ).reshape(-1) * np.max(np.abs(inequality), axis=1)
        active = active | (multiplier_term > threshold)
    # Sign restrictions only at active bounds: no p_i (d_i > 0) at the upper bound and no q_i
    # (d_i < 0) at the lower bound. A fixed coordinate has neither, so d_i = 0. The LP keeps only
    # the allowed parts; a blocked part is zero.
    positive = ~active_upper
    negative = ~active_lower
    gradient_evaluations = int(known_gradient is None)
    if not np.any(positive) and not np.any(negative):
        # Every coordinate is blocked in both directions: d = 0 is the only direction.
        return StationarityEvidence(
            stationary=True,
            measure=0.0,
            threshold=threshold,
            direction=np.zeros(point.size),
            directional_derivative=0.0,
            linearization=linearization,
            active_inequalities=active,
            active_lower_bounds=active_lower,
            active_upper_bounds=active_upper,
            linear_program=None,
            gradient_evaluations=gradient_evaluations,
            jacobian_evaluations=jacobian_evaluations,
        )
    active_rows = inequality[active]
    signed_columns = np.hstack((active_rows[:, positive], -active_rows[:, negative]))
    column_count = signed_columns.shape[1]
    result = simplex(
        np.concatenate((gradient[positive], -gradient[negative])),
        0.0,
        np.vstack((signed_columns, np.ones((1, column_count)))),
        np.concatenate((np.zeros(active_rows.shape[0]), [options.radius])),
        np.hstack((equality[:, positive], -equality[:, negative])),
        np.zeros(equality.shape[0]),
        np.zeros(column_count),
        np.full(column_count, options.radius),
        # Only the status and the value are read, so no pivot record is retained.
        options=SimplexOptions(
            max_iterations=options.simplex_max_iterations,
            tolerance=options.simplex_tolerance,
            pivot_rule=options.simplex_pivot_rule,
            retain_tableau=False,
            history_limit=0,
        ),
    )
    slope = float(result.objective_value)
    measure = max(0.0, -slope) / options.radius if np.isfinite(slope) else None
    stationary = (
        result.status is OptimizationStatus.OPTIMAL and measure is not None and measure <= threshold
    )
    # d = p - q: the LP point holds the allowed p parts, then the allowed q parts.
    direction = np.zeros(point.size)
    split = int(np.count_nonzero(positive))
    direction[positive] += result.point[:split]
    direction[negative] -= result.point[split:]
    return StationarityEvidence(
        stationary=bool(stationary),
        measure=measure,
        threshold=threshold,
        direction=direction,
        directional_derivative=slope if np.isfinite(slope) else None,
        linearization=linearization,
        active_inequalities=active,
        active_lower_bounds=active_lower,
        active_upper_bounds=active_upper,
        linear_program=result,
        gradient_evaluations=gradient_evaluations,
        jacobian_evaluations=jacobian_evaluations,
    )
