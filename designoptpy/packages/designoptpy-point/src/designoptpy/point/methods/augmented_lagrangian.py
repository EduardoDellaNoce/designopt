# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Augmented-Lagrangian method for bounded problems with inequality and equality constraints.

The method minimizes ``f(x)`` subject to ``c(x) <= 0``, ``h(x) = 0``, and the bounds. The
Lagrangian ``L = f + lambda @ c + mu @ h`` adds the residuals weighted by the multipliers lambda
(inequalities, at least 0) and mu (equalities). The augmented Lagrangian adds a quadratic penalty
with the penalty parameter ``p > 0``. Each outer iteration minimizes it over the box with the
multipliers fixed::

    f + mu @ h + p/2 * ||h||**2 + (||max(0, lambda + p*c)||**2 - ||lambda||**2) / (2*p)

An inner bounded solver solves this subproblem. The method
then updates ``lambda = max(0, lambda + p*c)`` and ``mu = mu + p*h``. The multiplier updates
enforce the constraints, so p does not need to grow at every iteration, as in a pure penalty
method (:func:`penalty_barrier`). The method increases p only when the progress measure
decreases too slowly. That measure is the largest magnitude of the equality residuals and of the
shifted inequality residuals ``max(c, -lambda / p)``, so it also sees a positive multiplier on an
inactive inequality.

Convergence uses three Karush-Kuhn-Tucker (KKT) checks at the inner result, with the updated
multipliers:

- feasibility: the largest positive inequality or absolute equality residual;
- complementarity: ``max(abs(lambda * c))``, which vanishes when each inequality multiplier is
  zero where its constraint is inactive;
- projected stationarity: the infinity norm of the projected gradient of L. The projected
  gradient sets a component to zero where the coordinate lies at a bound and the negative
  gradient points out of the box. Its norm is zero exactly when no bound-feasible first-order
  descent of L remains. The multiplier terms already carry the constraint gradients, so the box
  is the only remaining constraint of this test. The test is relative to
  ``max(1, ||pg_0||_inf)``, with the projected objective gradient pg_0 at the initial design
  (the Lagrangian with zero multipliers there), as in the line-search methods.

Bound-aware finite differences estimate the stationarity gradients. The checks are first-order
evidence: the method does not prove a local minimum, does not certify global optimality, and
does not prove that a problem is infeasible. This method does not run the final stationarity
check of :mod:`designoptpy.point.methods.constrained`.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.problem import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 2.0)**2,
...     initial_design=[0.0], lower=[-3.0], upper=[3.0],
...     constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
... )
>>> result = augmented_lagrangian(problem)
>>> np.allclose(result.point, [1.0], atol=1e-5)
True
>>> result.history[-1].constraint_violation < 1e-6
True

References
----------
NEOS Guide, Augmented Lagrangian Methods:
https://neos-guide.org/guide/algorithms/augmented-lagrangian/
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import finite_difference_gradient
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    _budget_message,
    _projected_gradient,
    _single_initial_point,
)
from designoptpy.point.methods.constrained import _BudgetDenialRecorder
from designoptpy.point.methods.quasi_newton import quasi_newton
from designoptpy.point.options import QuasiNewtonOptions
from designoptpy.point.problem import (
    ConstraintValues,
    OptimizationProblem,
    _normalize_real_fields,
    as_points,
)
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class AugmentedLagrangianOptions(ImmutableArrayRecord):
    """Options of :func:`augmented_lagrangian`.

    Attributes
    ----------
    max_iterations : int, default=50
        Largest number of outer iterations, at least 0. Zero returns the evaluated initial design.
    initial_penalty : float, default=10.0
        Starting penalty parameter p, finite and positive, at most ``maximum_penalty``.
    maximum_penalty : float, default=1e12
        Cap of the growth of p, finite and positive.
    penalty_growth : float, default=10.0
        Factor that multiplies p after insufficient progress, finite and greater than 1.
    required_progress : float, default=0.25
        Factor in (0, 1). Progress is insufficient when the progress measure exceeds
        ``required_progress`` times its previous value.
    constraint_tolerance : float, default=1e-6
        Tolerance of the KKT feasibility check ``max(0, max(c), max(abs(h)))``, finite and at
        least 0, in residual units. The final ``feasible`` verdict uses the tolerance of each
        constraint source instead; with the default source tolerance 1e-6 both limits agree.
    stationarity_tolerance : float, default=1e-5
        Tolerance of the projected Lagrangian gradient, finite and at least 0. The check passes
        when ``||pg||_inf <= stationarity_tolerance * max(1, ||pg_0||_inf)``. Below an initial
        projected gradient norm of one it is absolute, in Lagrangian units per design unit.
    complementarity_tolerance : float, default=1e-6
        Tolerance of ``max(abs(lambda * c))``, finite and at least 0, in objective units.
    gradient_step : float, default=1e-6
        Relative finite-difference step of the stationarity gradients and of the initial scale
        gradient, finite and positive.
    inner_options : QuasiNewtonOptions
        Options of the default inner :func:`quasi_newton`; default
        ``QuasiNewtonOptions(max_iterations=300, objective_tolerance=1e-12)``. A supplied
        ``inner_optimizer`` owns its configuration, for example through ``functools.partial``.
    reuse_observations : bool, default=True
        True answers a design that the current inner solve already observed from the stored
        objective value and residuals, without a callback. The store starts with the accepted
        design, so the inner start and the inner endpoint usually cost no rows: up to one objective
        row and one row per nonlinear constraint callback fewer at each end of every outer
        iteration. A batched request sends only its unknown rows, and a request without unknown
        rows makes no callback. Under an evaluation budget a run can then stop later. The reuse
        assumes a deterministic model whose callbacks treat their rows independently. Set False
        for a model that can change between calls; every request then reaches the callbacks.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th outer record, at least 1.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 0; 0 keeps none. None keeps all.
        ``n_iterations`` and the counts include every iteration, and ``stop_callback`` receives
        every record.
    retain_inner_results : bool, default=True
        True keeps the inner result of each outer iteration in
        ``AugmentedLagrangianIteration.inner_result``. False stores None; the decisions do not
        change. One inner result can hold a full inner history, so False saves memory in long runs.
    stop_callback : StopCallback | None, default=None
        Called after each outer iteration, before the convergence test. A True return stops the
        run with STOPPED.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    max_iterations: int = 50
    initial_penalty: float = 10.0
    maximum_penalty: float = 1e12
    penalty_growth: float = 10.0
    required_progress: float = 0.25
    constraint_tolerance: float = 1e-6
    stationarity_tolerance: float = 1e-5
    complementarity_tolerance: float = 1e-6
    gradient_step: float = 1e-6
    inner_options: QuasiNewtonOptions = field(
        default_factory=lambda: QuasiNewtonOptions(max_iterations=300, objective_tolerance=1e-12)
    )
    reuse_observations: bool = True
    history_stride: int = 1
    history_limit: int | None = None
    retain_inner_results: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        if not isinstance(self.retain_inner_results, bool):
            raise TypeError("retain_inner_results must be a boolean.")
        for name in ("initial_penalty", "maximum_penalty", "gradient_step"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.maximum_penalty < self.initial_penalty:
            raise ValueError("maximum_penalty must be at least initial_penalty.")
        if not np.isfinite(self.penalty_growth) or self.penalty_growth <= 1:
            raise ValueError("penalty_growth must be finite and greater than one.")
        if not 0 < self.required_progress < 1:
            raise ValueError("required_progress must lie strictly between zero and one.")
        for name in (
            "constraint_tolerance",
            "stationarity_tolerance",
            "complementarity_tolerance",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if type(self.inner_options) is not QuasiNewtonOptions:
            raise TypeError("inner_options must be QuasiNewtonOptions.")
        if not isinstance(self.reuse_observations, bool):
            raise TypeError("reuse_observations must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AugmentedLagrangianIteration(ConstrainedIteration):
    """One outer iteration: the inner solve, its endpoint, and the updated KKT evidence.

    ``point``, ``objective_value``, and ``constraints`` describe the inner endpoint.

    Attributes
    ----------
    starting_point : FloatArray
        Design before the iteration, the start of the inner solve, shape (n_variables,).
    penalty : float
        Penalty parameter p of the subproblem.
    starting_inequality_multipliers, starting_equality_multipliers : FloatArray
        Multipliers of the subproblem.
    inequality_multipliers, equality_multipliers : FloatArray
        Multipliers after the update at ``point``.
    constraint_violation : float
        Largest positive inequality or absolute equality residual at ``point``.
    stationarity : float
        Infinity norm of the projected gradient of the updated Lagrangian at ``point``.
    stationarity_threshold : float
        ``stationarity_tolerance * max(1, ||pg_0||_inf)``, the limit of the stationarity check.
    complementarity : float
        ``max(abs(lambda * c))`` with the updated multipliers.
    progress_measure : float
        Largest magnitude of the equality residuals and of the shifted inequality residuals
        ``max(c, -lambda / p)``, with the multipliers of the subproblem.
    inner_result : OptimizationResult | None
        Result of the inner solve; None when ``retain_inner_results`` is False.
    reused_rows : int
        Design rows of this iteration that the observation store answered without a callback.
    """

    starting_point: FloatArray
    penalty: float
    starting_inequality_multipliers: FloatArray
    starting_equality_multipliers: FloatArray
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    constraint_violation: float
    stationarity: float
    stationarity_threshold: float
    complementarity: float
    progress_measure: float
    inner_result: OptimizationResult | None
    reused_rows: int = 0


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AugmentedLagrangianResult(ConstrainedOptimizationResult):
    """Result of :func:`augmented_lagrangian`, with the final multipliers and KKT residuals.

    The fields hold the evidence of the last completed outer iteration, independent of the
    history retention, so it is available also when no record is kept.

    Attributes
    ----------
    inequality_multipliers : FloatArray | None
        Inequality multipliers, at least 0, shape (n_inequalities,). Zeros before the first
        completed iteration. None only when the budget denied the initial evaluation.
    equality_multipliers : FloatArray | None
        Equality multipliers, shape (n_equalities,), with the same rules.
    stationarity : float | None
        Projected Lagrangian gradient norm of the last completed iteration. None before the first.
    stationarity_threshold : float | None
        Limit of that check. None before the first completed iteration.
    complementarity : float | None
        ``max(abs(lambda * c))`` of the last completed iteration. None before the first.
    """

    inequality_multipliers: FloatArray | None = None
    equality_multipliers: FloatArray | None = None
    stationarity: float | None = None
    stationarity_threshold: float | None = None
    complementarity: float | None = None


@account_evaluations
def augmented_lagrangian(
    problem: OptimizationProblem,
    *,
    options: AugmentedLagrangianOptions | None = None,
    inner_optimizer: Callable[[OptimizationProblem], OptimizationResult] | None = None,
) -> AugmentedLagrangianResult:
    """Minimize a constrained objective with the augmented-Lagrangian method.

    The module docstring explains the method. Before the first subproblem, one objective gradient at
    the initial design sets the stationarity scale. Each outer iteration then evaluates the
    objective and the residuals at the inner endpoint, unless the observation store holds them, and
    one stationarity gradient there with these values as the stencil base. A probe design costs one
    objective row and one row per nonlinear constraint callback.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design, finite or outward infinite bounds, and at least one linear
        or nonlinear constraint source.
    options : AugmentedLagrangianOptions | None
        None uses ``AugmentedLagrangianOptions()``.
    inner_optimizer : Callable[[OptimizationProblem], OptimizationResult] | None
        Solver of each box-constrained subproblem; None uses :func:`quasi_newton` with
        ``options.inner_options``. It must accept the bounds it receives and return one finite
        design inside them. An inner result that did not converge can still advance the outer
        method. An inner STOPPED or NUMERICAL_ERROR ends the run with that status.

    Returns
    -------
    AugmentedLagrangianResult
        Final design with its original objective (not the augmented value) and residuals, the
        outer history, the counts, and the KKT
        evidence of the last completed iteration. The status is CONVERGED when the three KKT
        checks pass, else STOPPED, NUMERICAL_ERROR, MAX_ITERATIONS, or MAX_EVALUATIONS.
        Budget stops follow :mod:`designoptpy.point.methods.constrained`, also for a denial inside
        an inner solve that the inner solver caught. The interrupted iteration has no record, and
        ``counts.subproblems`` counts its inner solve when that solve returned. A denied initial
        scale gradient returns the initial design with its objective and residuals.
        ``counts.gradient`` adds the inner gradients, the scale gradient, and the stationarity
        gradients.

    Raises
    ------
    ValueError
        The problem has no constraint source, or the inner result is not one finite design of the
        problem dimension inside the bounds.
    TypeError
        ``inner_optimizer`` is not callable or does not return an OptimizationResult.
    """
    controls = AugmentedLagrangianOptions() if options is None else options
    starting_point = _single_initial_point(problem)
    if not problem.has_constraints:
        raise ValueError("augmented_lagrangian requires constraints.")
    if inner_optimizer is not None and not callable(inner_optimizer):
        raise TypeError("inner_optimizer must be callable.")
    # Residuals of every constraint source: linear rows first, then nonlinear callbacks.
    constraints = problem.evaluate_constraints
    # Remove both constraint sources so the inner evaluator applies the penalty once.
    base_problem = replace(problem, constraints=None, linear_constraints=None)
    evaluator = ObjectiveEvaluator(base_problem)
    try:
        initial_value = evaluator.scalar(starting_point)
        residuals = constraints(starting_point)
    except EvaluationBudgetExceededError as error:
        # The start has no complete evaluation, so no design is accepted. No residual was
        # observed, so the multiplier fields stay unavailable.
        return AugmentedLagrangianResult(
            problem=problem,
            point=starting_point,
            objective_value=float("nan"),
            initial_point=starting_point,
            initial_objective_value=float("nan"),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message=_budget_message(error),
            n_iterations=0,
            final_constraints=None,
            counts=EvaluationCounts(),
        )
    current_point, current_value = starting_point.copy(), initial_value
    inequality_multipliers = np.zeros(residuals.inequality.shape[1])
    equality_multipliers = np.zeros(residuals.equality.shape[1])
    penalty = controls.initial_penalty
    previous_progress = float("inf")
    history: list[AugmentedLagrangianIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum outer iterations reached."
    gradient_evaluations: int | None = 0
    hessian_evaluations: int | None = 0
    hessian_vector_products = 0
    completed_iterations = 0
    inner_solves = 0
    stationarity_threshold = controls.stationarity_tolerance
    # KKT residuals of the last completed outer iteration; None before the first one.
    final_stationarity: float | None = None
    final_complementarity: float | None = None

    try:
        if controls.max_iterations > 0:
            # Scale the stationarity tolerance by the projected objective gradient at the start,
            # the scale of the line-search methods: threshold = tolerance * max(1, ||pg_0||_inf).
            # The zero starting multipliers make the Lagrangian there the objective itself.
            initial_gradient = finite_difference_gradient(
                evaluator.scalar,
                starting_point,
                relative_step=controls.gradient_step,
                bounds=problem.bounds,
                value_at_point=initial_value,
            )
            gradient_evaluations = 1
            initial_projected, _ = _projected_gradient(
                initial_gradient, starting_point, problem.bounds
            )
            stationarity_threshold *= max(1.0, _maximum_absolute(initial_projected))
        for iteration in range(1, controls.max_iterations + 1):
            # Copy the current parameters before the inner solve. Update multipliers afterward.
            # The recorder keeps a budget denial that the inner solver catches.
            # The memo starts with the accepted design, the start of the inner solve.
            memo: _ObservationMemo | None = None
            if controls.reuse_observations:
                memo = _ObservationMemo(
                    (residuals.inequality_tolerance, residuals.equality_tolerance)
                )
                memo.store(current_point, current_value, residuals)
            augmented_objective = _BudgetDenialRecorder(
                _AugmentedObjective(
                    evaluator,
                    constraints,
                    penalty,
                    inequality_multipliers,
                    equality_multipliers,
                    memo,
                )
            )
            subproblem = OptimizationProblem(
                objective=augmented_objective,
                initial_design=current_point,
                bounds=problem.bounds,
                name="augmented_lagrangian_subproblem",
            )
            inner_result = (
                quasi_newton(subproblem, options=controls.inner_options)
                if inner_optimizer is None
                else inner_optimizer(subproblem)
            )
            if not isinstance(inner_result, OptimizationResult):
                raise TypeError("inner_optimizer must return OptimizationResult.")
            # Count the inner work at once, so an interrupted outer iteration reports it too.
            inner_solves += 1
            hessian_vector_products += inner_result.counts.hessian_vector_products
            gradient_evaluations = (
                None
                if gradient_evaluations is None or inner_result.counts.gradient is None
                else gradient_evaluations + inner_result.counts.gradient
            )
            hessian_evaluations = (
                None
                if hessian_evaluations is None or inner_result.counts.hessian is None
                else hessian_evaluations + inner_result.counts.hessian
            )
            if augmented_objective.denial is not None:
                # The inner solve stopped on the outer budget, so its design is not judged.
                raise augmented_objective.denial
            candidate = as_float_array(inner_result.point, name="inner_solver")
            if candidate.shape != current_point.shape or not np.all(np.isfinite(candidate)):
                raise ValueError(
                    "inner_optimizer must return one finite point of the problem dimension."
                )
            if not problem.bounds.contains(candidate)[0]:
                raise ValueError("inner_optimizer returned a point outside bounds.")
            # The inner solver evaluated its returned design; a miss evaluates it now.
            known = None if memo is None else memo.lookup(candidate)
            if known is None:
                candidate_value = evaluator.scalar(candidate)
                candidate_residuals = constraints(candidate)
            else:
                candidate_value, candidate_residuals = known
            inequality = candidate_residuals.inequality[0]
            equality = candidate_residuals.equality[0]
            next_inequality_multipliers = np.maximum(
                0.0, inequality_multipliers + penalty * inequality
            )
            next_equality_multipliers = equality_multipliers + penalty * equality
            # Measure constraint violations and nonzero multipliers on inactive inequalities.
            progress = max(
                _maximum_absolute(equality),
                _maximum_absolute(np.maximum(inequality, -inequality_multipliers / penalty)),
            )
            violation = max(_maximum_absolute(equality), float(np.max(inequality, initial=0.0)))
            complementarity = _maximum_absolute(next_inequality_multipliers * inequality)
            # Differentiate the Lagrangian with the updated multipliers. Its value at the
            # candidate comes from the evaluation above, so the stencil evaluates only its probes.
            lagrangian = _AugmentedObjective(
                evaluator, constraints, 0.0, next_inequality_multipliers, next_equality_multipliers
            )
            lagrangian_value = (
                candidate_value + float(equality @ next_equality_multipliers)
            ) + float(inequality @ next_inequality_multipliers)
            gradient = finite_difference_gradient(
                lagrangian.scalar,
                candidate,
                relative_step=controls.gradient_step,
                bounds=problem.bounds,
                value_at_point=lagrangian_value,
            )
            if gradient_evaluations is not None:
                gradient_evaluations += 1
            # Projected gradient: zero the components that an active bound blocks.
            projected, _ = _projected_gradient(gradient, candidate, problem.bounds)
            stationarity = _maximum_absolute(projected)
            record = AugmentedLagrangianIteration(
                iteration=iteration,
                point=candidate,
                objective_value=candidate_value,
                constraints=candidate_residuals,
                starting_point=current_point,
                penalty=penalty,
                starting_inequality_multipliers=inequality_multipliers,
                starting_equality_multipliers=equality_multipliers,
                inequality_multipliers=next_inequality_multipliers,
                equality_multipliers=next_equality_multipliers,
                constraint_violation=violation,
                stationarity=stationarity,
                stationarity_threshold=stationarity_threshold,
                complementarity=complementarity,
                progress_measure=progress,
                # The loop reads the inner status from its local result, not from the record.
                inner_result=inner_result if controls.retain_inner_results else None,
                reused_rows=0 if memo is None else memo.reused_rows,
            )
            history.append(record)
            _retain_history(history, controls.history_stride, controls.history_limit)
            # Accept the outer iterate only after every evaluation of the iteration completed.
            completed_iterations = iteration
            final_stationarity, final_complementarity = stationarity, complementarity
            current_point, current_value = candidate.copy(), candidate_value
            residuals = candidate_residuals
            inequality_multipliers, equality_multipliers = (
                next_inequality_multipliers,
                next_equality_multipliers,
            )
            if (
                controls.stop_callback is not None and controls.stop_callback(record)
            ) or inner_result.status is OptimizationStatus.STOPPED:
                status, message = OptimizationStatus.STOPPED, "Stopped by outer or inner callback."
                break
            if inner_result.status is OptimizationStatus.NUMERICAL_ERROR:
                status, message = (
                    OptimizationStatus.NUMERICAL_ERROR,
                    "Inner optimizer reported a numerical failure.",
                )
                break
            if (
                violation <= controls.constraint_tolerance
                and stationarity <= stationarity_threshold
                and complementarity <= controls.complementarity_tolerance
            ):
                status, message = (
                    OptimizationStatus.CONVERGED,
                    "Feasibility, stationarity and complementarity tolerances satisfied.",
                )
                break
            if progress > controls.required_progress * previous_progress:
                penalty = min(controls.maximum_penalty, penalty * controls.penalty_growth)
            previous_progress = progress
    except EvaluationBudgetExceededError as error:
        # A budget stop keeps the last completed outer iterate, its residuals, and its history.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return AugmentedLagrangianResult(
        problem=problem,
        point=current_point,
        objective_value=current_value,
        initial_point=starting_point,
        initial_objective_value=initial_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed_iterations,
        history=tuple(history),
        final_constraints=residuals,
        counts=EvaluationCounts(
            gradient=gradient_evaluations,
            hessian=hessian_evaluations,
            hessian_vector_products=hessian_vector_products,
            subproblems=inner_solves,
        ),
        inequality_multipliers=inequality_multipliers,
        equality_multipliers=equality_multipliers,
        stationarity=final_stationarity,
        stationarity_threshold=None if final_stationarity is None else stationarity_threshold,
        complementarity=final_complementarity,
    )


@dataclass(slots=True, eq=False)
class _ObservationMemo:
    """Store of the objective value and residuals of each design that one inner solve observed.

    The key is the exact float64 bytes of a design row (``x + 0.0``, so -0.0 and 0.0 give one
    key). The outer loop seeds the store with the accepted design. A served row is not a new
    observation, so the counted callbacks never see it; ``reused_rows`` counts it instead.
    ``AugmentedLagrangianOptions.reuse_observations`` states the assumptions.

    Attributes
    ----------
    tolerances : tuple[FloatArray | float | None, FloatArray | float | None]
        Tolerances of the inequality and equality residuals. They belong to the constraint
        sources, so every observation shares them.
    entries : dict[bytes, tuple[float, FloatArray, FloatArray]]
        Objective value, inequality row, and equality row of each observed design.
    reused_rows : int
        Design rows answered without a callback.
    """

    tolerances: tuple[FloatArray | float | None, FloatArray | float | None]
    entries: dict[bytes, tuple[float, FloatArray, FloatArray]] = field(default_factory=dict)
    reused_rows: int = 0

    @staticmethod
    def key(point: FloatArray) -> bytes:
        """Return the exact float64 bytes of ``point + 0.0``, the store key of one design."""
        return np.ascontiguousarray(point + 0.0, dtype=np.float64).tobytes()

    def store(self, point: FloatArray, value: float, residuals: ConstraintValues) -> None:
        """Add or replace the objective value and one-row residuals of ``point``."""
        self.entries[self.key(point)] = (value, residuals.inequality[0], residuals.equality[0])

    def lookup(self, point: FloatArray) -> tuple[float, ConstraintValues] | None:
        """Return the stored observation of exactly ``point`` and count it as reused, or None.

        Returns
        -------
        tuple[float, ConstraintValues] | None
            Objective value and one-row residuals with the source tolerances, or None for an unknown
            design.
        """
        entry = self.entries.get(self.key(point))
        if entry is None:
            return None
        self.reused_rows += 1
        value, inequality, equality = entry
        return value, ConstraintValues(
            inequality.reshape(1, -1), equality.reshape(1, -1), *self.tolerances
        )

    def evaluate(
        self,
        points: FloatArray,
        evaluator: ObjectiveEvaluator,
        constraints: Callable[[ArrayLike], ConstraintValues],
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return the objective values and residual rows of ``points``; evaluate only unknown rows.

        The unknown rows go to the objective in one call and to the constraints in one call, and the
        store keeps their observations.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).
        evaluator : ObjectiveEvaluator
            Counted evaluator of the base objective.
        constraints : Callable[[ArrayLike], ConstraintValues]
            Counted evaluator of every constraint source.

        Returns
        -------
        values, inequality, equality : FloatArray
            Shapes (n_samples,), (n_samples, n_inequalities), and (n_samples, n_equalities), in the
            order of the rows. Zero rows give these empty shapes without a callback.
        """
        rows = as_points(points, dimension=evaluator.problem.bounds.dimension)
        if rows.shape[0] == 0:
            # No row is unknown, so no callback runs. The residual widths come from the seeded
            # observation of the accepted design, which every memo holds before its first use.
            _, inequality_row, equality_row = next(iter(self.entries.values()))
            return (
                np.empty(0),
                np.empty((0, inequality_row.size)),
                np.empty((0, equality_row.size)),
            )
        keys = [self.key(row) for row in rows]
        unknown = [index for index, key in enumerate(keys) if key not in self.entries]
        self.reused_rows += len(keys) - len(unknown)
        if not unknown:
            fresh_values = np.empty(0)
            fresh_residuals = None
        else:
            fresh_values = evaluator.values(rows[unknown])
            fresh_residuals = constraints(rows[unknown])
            for position, index in enumerate(unknown):
                self.entries[keys[index]] = (
                    float(fresh_values[position]),
                    fresh_residuals.inequality[position].copy(),
                    fresh_residuals.equality[position].copy(),
                )
        if fresh_residuals is not None and len(unknown) == len(keys):
            # No known row: the fresh batch is the answer, in the request order.
            return fresh_values, fresh_residuals.inequality, fresh_residuals.equality
        observations = [self.entries[key] for key in keys]
        values = np.array([value for value, _, _ in observations], dtype=np.float64)
        inequality = np.array([row for _, row, _ in observations], dtype=np.float64).reshape(
            len(keys), -1
        )
        equality = np.array([row for _, _, row in observations], dtype=np.float64).reshape(
            len(keys), -1
        )
        return values, inequality, equality


@dataclass(frozen=True, slots=True)
class _AugmentedObjective:
    """Augmented-Lagrangian objective of design rows, with fixed multipliers and penalty.

    The fixed state gives the inner solver one unchanged subproblem. A zero penalty gives the
    Lagrangian ``f + lambda @ c + mu @ h`` itself, which the stationarity gradient
    differentiates. With a ``memo``, known designs take their values from it.
    """

    evaluator: ObjectiveEvaluator
    constraints: Callable[[ArrayLike], ConstraintValues]
    penalty: float
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    memo: _ObservationMemo | None = None

    def scalar(self, point: FloatArray) -> float:
        """Return the objective at one design, shape (n_variables,), for finite differences."""
        return float(self(point.reshape(1, -1))[0])

    def __call__(self, points: FloatArray) -> FloatArray:
        """Return the augmented-Lagrangian value of each design row, shape (n_samples,).

        The module docstring gives the formula. With a zero penalty the values are the Lagrangian.
        """
        if self.memo is None:
            base_values = self.evaluator.values(points)
            residuals = self.constraints(points)
            inequality, equality = residuals.inequality, residuals.equality
        else:
            base_values, inequality, equality = self.memo.evaluate(
                points, self.evaluator, self.constraints
            )
        equality_terms = equality @ self.equality_multipliers
        if self.penalty == 0.0:
            return base_values + equality_terms + inequality @ self.inequality_multipliers
        shifted = np.maximum(0.0, self.inequality_multipliers + self.penalty * inequality)
        inequality_terms = np.sum(shifted**2 - self.inequality_multipliers**2, axis=1) / (
            2.0 * self.penalty
        )
        equality_terms += 0.5 * self.penalty * np.sum(equality**2, axis=1)
        return base_values + equality_terms + inequality_terms


def _maximum_absolute(values: FloatArray) -> float:
    """Return ``max(abs(values))``, or 0 for an empty array."""
    return float(np.max(np.abs(values), initial=0.0))
