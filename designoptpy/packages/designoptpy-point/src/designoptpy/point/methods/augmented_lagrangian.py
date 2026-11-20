# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a constrained objective through bounded augmented-Lagrangian subproblems.

The method accepts one continuous initial point, finite or outward infinite bounds, and configured
constraint residuals. It uses Python inverse Broyden-Fletcher-Goldfarb-Shanno (BFGS) optimization
for each inner solve unless a callback replaces it; the default inner :func:`quasi_newton`
accepts outward infinite bounds. It returns original objective values, residuals, counts, and
outer records containing inner results and multiplier updates. For vector objectives, the original
scalar is the sum of its columns. Success requires feasibility, complementarity, and projected
Lagrangian stationarity. Complementarity measures whether each inequality multiplier vanishes
when its constraint is inactive. Bound-aware finite differences estimate the stationarity
gradient. This first-order check does not prove a local minimum.

Stationarity uses the projected gradient of the Lagrangian ``L = f + lambda @ c + mu @ h`` with the
updated multipliers: the gradient with each component set to zero where the coordinate lies at a
bound and the negative gradient points out of the box. Its infinity norm is zero exactly when no
bound-feasible first-order descent of L remains, and it keeps gradient units, so a box narrower
than the tolerance cannot certify a nonstationary design. The test is
``||pg||_inf <= stationarity_tolerance * max(1, ||pg_0||_inf)``, where ``pg_0`` is the projected
objective gradient at the initial design (the Lagrangian with the zero starting multipliers). This
is the stationarity test of the line-search methods and of the default inner solver. The
multiplier terms already carry the constraint gradients, so the box is the only remaining
constraint of this test.

For c <= 0, h = 0, p > 0, lambda >= 0 and mu, minimize:

    f + mu @ h + p/2 * ||h||**2
      + (||max(0, lambda + p*c)||**2 - ||lambda||**2)/(2*p).

After each inner solve, the method updates lambda = max(0, lambda + p*c) and mu = mu + p*h. The
Lagrangian combines objective and constraint terms through these multipliers. Multiplier updates
can enforce constraints without increasing p at every iteration. The method increases p only when
the feasibility and inactive-multiplier progress measure decreases too slowly. Each outer record
contains the inner penalty, starting multipliers, updated multipliers, and endpoint optimality
residuals. These residuals support the Karush-Kuhn-Tucker (KKT) checks. The local method does not
certify global optimality or prove that the problem is infeasible.

Row counts. Before the first subproblem, one objective gradient at the initial design sets the
stationarity scale; it costs objective rows only. Each outer iteration needs the objective and
the residuals at the returned design. It reuses them as the base value of the stationarity
stencil, so the stencil evaluates only its probe designs. Each probe design costs one objective
row and one row per nonlinear constraint callback.

Observation reuse (``reuse_observations``, default on). The subproblem objective keeps the
objective value and the residuals of every design that one inner solve observed, seeded with the
accepted design. The inner start, which is the accepted design, and the returned design, which
the inner solver evaluated, then need no new callback rows: up to one objective row and one row
per nonlinear constraint callback fewer at each end of every outer iteration. A batched inner
request with some known rows sends only the unknown rows; a request without rows makes no
callback. The reuse assumes a deterministic model
whose callbacks treat their rows independently. Each record states the served rows in
``reused_rows``.

The inner solves call the counted callbacks of the run, so the problem ``evaluation_budget`` also
limits them. When the budget denies a batch, the run stops with MAX_EVALUATIONS at the last
completed outer iterate, also when the inner solver caught the denial and returned early. An
interrupted inner solve is not evidence for convergence. A denied initial evaluation returns the
initial design with a NaN objective and no residuals. A denial in the initial scale gradient
returns the initial design with its objective and residuals. This is the budget-stop contract of
:mod:`designoptpy.point.methods.constrained`.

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

Here, feasible means that the configured optimization constraints are satisfied.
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
from designoptpy.point.options import LocalOptions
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
    """Configure bounded augmented-Lagrangian inner solves and outer multiplier updates.

    The defaults are 50 outer solves, initial_penalty=10, maximum_penalty=1e12, and
    penalty_growth=10. required_progress=0.25 sets the residual reduction needed to avoid
    increasing the penalty. By default the options require feasibility
    (constraint_tolerance=1e-6), projected stationarity=1e-5, and complementarity=1e-6.
    These are Karush-Kuhn-Tucker (KKT) residual checks. gradient_step=1e-6 sets the bound-aware
    final derivatives. The default inner solver uses Broyden-Fletcher-Goldfarb-Shanno (BFGS)
    updates with its own LocalOptions. A caller-supplied inner solver owns its configuration.
    Callbacks and outer-history thinning do not change completed solve counts.

    The Lagrangian adds constraint residuals weighted by multipliers to the objective.
    Complementarity requires each inequality multiplier times its residual to vanish.
    Projected stationarity is the infinity norm of the projected gradient of the updated
    Lagrangian: blocked components at active bounds are zero. The test scales its tolerance by
    ``max(1, ||pg_0||_inf)`` with the projected objective gradient ``pg_0`` at the initial design,
    as the line-search methods do. This first-order check does not prove a local minimum.
    functools.partial can fix a supplied solver's option arguments before the outer method calls
    it.

    Attributes
    ----------
    max_iterations : int
        Maximum outer solves; zero returns the evaluated initial point.
    initial_penalty, maximum_penalty : float
        Positive starting penalty and finite cap on its growth.
    penalty_growth : float
        Factor greater than one used when progress is insufficient. The factor must be finite.
    required_progress : float
        Required residual reduction factor, strictly between zero and one.
    constraint_tolerance : float
        Absolute nonnegative tolerance of the KKT feasibility check
        ``max(0, max(c), max(abs(h))) <= constraint_tolerance``, in residual units. It has the
        name of the constraint tolerance of the other methods. The final ``feasible`` verdict
        uses the tolerance of each constraint source, as in the other constrained methods; with
        the default source tolerance 1e-6 both limits agree.
    stationarity_tolerance : float
        Finite nonnegative tolerance of the projected Lagrangian gradient, relative to
        ``max(1, ||pg_0||_inf)``; the check passes when
        ``||pg||_inf <= stationarity_tolerance * max(1, ||pg_0||_inf)``. Below an initial
        projected gradient norm of one it is absolute, in Lagrangian units per design unit.
    complementarity_tolerance : float
        Absolute nonnegative tolerance of ``max(abs(multiplier * inequality))``, in objective
        units.
    gradient_step : float
        Positive relative finite-difference step of the stationarity gradients and of the initial
        scale gradient.
    inner_options : LocalOptions
        Controls for the default BFGS inner solver. A caller-supplied inner solver
        instead owns its configuration, for example through functools.partial.
    reuse_observations : bool
        True (default) answers a design that the current inner solve or the outer loop already
        evaluated from the stored objective value and residuals, without a callback: the inner
        start and the inner endpoint above all. The counted rows fall, and under an evaluation
        budget a run can stop later. The reuse assumes a deterministic model whose callbacks
        treat their rows independently, because a batched request then sends only its unknown
        rows. Set False for a model that can change between calls; every request then reaches
        the callbacks.
    history_stride : int
        The history retains the first, the latest, and stride-aligned outer records. A positive
        integer.
    history_limit : int | None
        Maximum retained outer records after stride thinning. None keeps every selected
        record; a nonnegative cap keeps the most recent records, and ``0`` keeps no record.
        Counts and ``n_iterations`` still include every iteration, and ``stop_callback`` still
        sees every completed record.
    retain_inner_results : bool
        True (default) keeps the inner optimization result of each outer iteration in
        ``AugmentedLagrangianIteration.inner_result``. False stores None; the outer endpoints,
        multipliers, penalties, and every decision stay. One inner result can hold a full inner
        history, so False saves memory for long runs.
    stop_callback : StopCallback | None
        Called after each outer solve, before checking convergence.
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
    inner_options: LocalOptions = field(
        default_factory=lambda: LocalOptions(max_iterations=300, objective_tolerance=1e-12)
    )
    reuse_observations: bool = True
    history_stride: int = 1
    history_limit: int | None = None
    retain_inner_results: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate penalty growth, optimality tolerances, and inner-solver controls.

        The method requires ordered positive penalty limits and growth above one.
        It requires progress strictly between zero and one.
        These ranges permit stronger penalties when residual reduction is insufficient.
        The optimality checks still apply their separate tolerances.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`AugmentedLagrangianOptions`.

        Returns
        -------
        None
            The method validates and initializes this AugmentedLagrangianOptions instance in
            place. It returns no value.

        Raises
        ------
        TypeError
            If counts are not integers, inner_options has the wrong type, reuse_observations or
            retain_inner_results is not a boolean, or stop_callback is not callable.
        ValueError
            If counts, penalties, progress, or tolerances violate their declared limits.
        """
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
        if not isinstance(self.inner_options, LocalOptions):
            raise TypeError("inner_options must be LocalOptions.")
        if not isinstance(self.reuse_observations, bool):
            raise TypeError("reuse_observations must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AugmentedLagrangianIteration(ConstrainedIteration):
    """Record one inner solve and its updated constrained optimality evidence.

    penalty and starting_*_multipliers define the inner augmented objective. inequality_multipliers
    and equality_multipliers store endpoint updates. stationarity is the infinity norm of the
    projected gradient of the updated Lagrangian at point: the gradient with each component zero
    where point lies at a bound and the negative gradient points out of the box.
    stationarity_threshold is
    ``stationarity_tolerance * max(1, ||pg_0||_inf)``, the limit that the stationarity check
    applies. constraint_violation is the largest positive inequality or absolute equality residual.
    complementarity is max(abs(multiplier * inequality)). progress_measure also checks multipliers
    on inactive inequalities. inner_result retains the bounded subproblem's termination evidence
    and history; it is None when ``AugmentedLagrangianOptions.retain_inner_results`` is False.
    reused_rows counts the design rows of this outer iteration that the observation
    memo answered without a callback (``reuse_observations``); each would otherwise cost one
    objective row and one row per nonlinear constraint callback.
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
    """Constrained result with the final multipliers and KKT residuals of the augmented Lagrangian.

    The fields hold the evidence of the last completed outer iteration, independent of the
    history retention (``history_limit``, ``history_stride``, ``retain_inner_results``). They let a
    caller read the final optimality evidence also when no record is retained.

    Attributes
    ----------
    inequality_multipliers : FloatArray | None
        Nonnegative inequality multiplier estimates at the returned design, shape
        (n_inequalities,): the multipliers after the last completed outer update. Zeros before
        the first completed iteration, also after a denied initial scale gradient. None only
        when the evaluation budget denied the initial evaluation, so no residual was observed.
    equality_multipliers : FloatArray | None
        Signed equality multiplier estimates, shape (n_equalities,), with the same rules.
    stationarity : float | None
        Infinity norm of the projected gradient of the updated Lagrangian at the returned
        design, from the last completed iteration. None before the first completed iteration.
    stationarity_threshold : float | None
        Threshold ``stationarity_tolerance * max(1, ||pg_0||_inf)`` of that check. None before the
        first completed iteration.
    complementarity : float | None
        ``max(abs(multiplier * inequality))`` of the last completed iteration, in objective units.
        None before the first completed iteration.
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
    """Minimize a bounded or outward unbounded continuous objective with augmented Lagrangians.

    The method uses one initial design and configured inequality and equality constraints.
    The default inner method uses inverse Broyden-Fletcher-Goldfarb-Shanno (BFGS)
    updates; inner_optimizer can replace it.
    The method estimates the objective gradient at the initial design once; its projected norm
    scales the stationarity tolerance.
    It validates the inner candidate, updates multipliers, and checks feasibility,
    complementarity, and projected stationarity.
    It returns original objective values, actual residuals, exact callback accounting,
    and outer records with inner results.
    Multiplier updates reduce the need for continually increasing the quadratic
    penalty in this local method.

    The Lagrangian adds constraint residuals weighted by multipliers to the objective.
    Complementarity requires each inequality multiplier times its residual to vanish.
    Projected stationarity is the infinity norm of the updated Lagrangian gradient with the
    components that the box blocks set to zero.
    This first-order check does not prove a local minimum.
    Together with feasibility, these form the Karush-Kuhn-Tucker (KKT) optimality checks.

    Parameters
    ----------
    problem : OptimizationProblem
        One initial point, finite or outward infinite bounds, and linear and/or nonlinear
        constraints. Inequalities follow c <= 0 and equalities h = 0. The default inner
        :func:`quasi_newton` accepts infinite bounds; a supplied inner_optimizer must accept the
        bounds that it receives.
    options : AugmentedLagrangianOptions | None
        Outer controls and the default inner solver's configuration.
    inner_optimizer : Callable | None
        Optional solver accepting a box-only OptimizationProblem and returning
        OptimizationResult. Its point must be finite and inside the box. A
        nonconverged inner solve may still advance the outer method, but cannot
        bypass its KKT checks. STOPPED and NUMERICAL_ERROR propagate outward.
        A denial by the problem ``evaluation_budget`` inside the inner solve stops the
        outer method, also when the inner solver catches it and returns a result.

    Returns
    -------
    AugmentedLagrangianResult
        Original objective, constraint residuals, complete callback accounting
        including inner solves and probes, read-only outer history, and the final multipliers,
        stationarity, its threshold, and complementarity of the last completed outer iteration
        (independent of history retention). The status is CONVERGED
        when the three KKT checks pass. The other statuses are STOPPED, NUMERICAL_ERROR,
        MAX_ITERATIONS, and MAX_EVALUATIONS (the evaluation budget denied a batch). A budget
        stop keeps the last
        completed outer iterate; the interrupted iteration has no record, and
        ``counts.subproblems`` also counts its inner solve when that solve returned. A denied
        initial evaluation gives the initial design, a NaN objective, and
        ``final_constraints=None``. A denied initial scale gradient gives the initial design
        with its objective and residuals. ``counts.gradient`` adds the gradients of the inner
        solves, the initial scale gradient, and each stationarity gradient.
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
    """Keep the objective value and the residuals of each design that one inner solve observed.

    The memo is keyed by the exact float64 bytes of a design row (``x + 0.0``, so -0.0 and 0.0
    give one key). The outer loop seeds it with the accepted design, whose values it already
    holds, and then lets it answer every repeated design of the inner solve and the inner
    endpoint without a callback. A request with some known rows evaluates only the unknown
    rows, in one objective call and one constraint call. This removal of rows from a batch
    assumes row-independent callbacks, and the reuse assumes a deterministic model: a model that
    changes between calls needs ``reuse_observations=False``. A served row is not a new
    observation, so the counted callbacks never see it; ``reused_rows`` counts it instead.

    Attributes
    ----------
    tolerances : tuple[FloatArray | float | None, FloatArray | float | None]
        Tolerances of the inequality and equality residuals, as ``ConstraintValues`` keeps them;
        they belong to the
        constraint sources, so every observation shares them.
    entries : dict[bytes, tuple[float, FloatArray, FloatArray]]
        Objective value, inequality row, and equality row of each observed design.
    reused_rows : int
        Design rows that the memo answered without a callback.
    """

    tolerances: tuple[FloatArray | float | None, FloatArray | float | None]
    entries: dict[bytes, tuple[float, FloatArray, FloatArray]] = field(default_factory=dict)
    reused_rows: int = 0

    @staticmethod
    def key(point: FloatArray) -> bytes:
        """Return the memo key of one design row.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        bytes
            Exact float64 bytes of ``point + 0.0``.
        """
        return np.ascontiguousarray(point + 0.0, dtype=np.float64).tobytes()

    def store(self, point: FloatArray, value: float, residuals: ConstraintValues) -> None:
        """Keep the observed objective value and one-row residuals of ``point``.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).
        value : float
            Objective value of the evaluator at ``point``.
        residuals : ConstraintValues
            One-row residuals at ``point``.

        Returns
        -------
        None
            The entry is added or replaced in place.
        """
        self.entries[self.key(point)] = (value, residuals.inequality[0], residuals.equality[0])

    def lookup(self, point: FloatArray) -> tuple[float, ConstraintValues] | None:
        """Return the kept observation of exactly ``point``, counting it as reused, or None.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        tuple[float, ConstraintValues] | None
            Objective value and one-row residuals with the source tolerances, or None for an
            unknown design.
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
        """Return objective values and residual rows, evaluating only the unknown rows.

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
            Objective values, shape (n_samples,), and residual rows, shapes
            (n_samples, n_inequalities) and (n_samples, n_equalities), in the order of the rows.
            A request without rows gives these empty shapes without a callback.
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
    """Evaluate a fixed-state augmented objective over design rows.

    The class combines the base scalar with equality and nonnegative shifted-inequality
    multiplier terms. If penalty is zero, it uses the ordinary Lagrangian without squared
    penalties. Fixed multiplier state ensures each inner solve sees one unchanged subproblem.
    With a ``memo``, known designs take their objective value and residuals from it and only the
    unknown rows reach the callbacks.
    """

    evaluator: ObjectiveEvaluator
    constraints: Callable[[ArrayLike], ConstraintValues]
    penalty: float
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    memo: _ObservationMemo | None = None

    def scalar(self, point: FloatArray) -> float:
        """Evaluate the fixed-state objective at one design vector.

        The method converts point to one sample row and returns its scalar value.
        This adapter gives numerical differentiation the same objective as the inner
        batch callback.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        float
            Augmented objective at ``point``.
        """
        return float(self(point.reshape(1, -1))[0])

    def __call__(self, points: FloatArray) -> FloatArray:
        """Return one fixed-state augmented objective per design row.

        The method adds equality multiplier and quadratic terms to the base scalar.
        For inequalities, it uses nonnegative shifted multipliers.
        It subtracts the starting multipliers' squared norm from their shifted squared norm.
        If penalty is zero, it returns the ordinary Lagrangian without quadratic terms.

        Parameters
        ----------
        points : FloatArray
            Design matrix with shape (n_samples, n_variables).

        Returns
        -------
        FloatArray
            Transformed objective vector with shape (n_samples,).

        Notes
        -----
        Positive penalty uses max(0, lambda + penalty*c).
        This truncation keeps inequality multipliers nonnegative.
        Holding these multipliers fixed gives the inner solver one unchanged scalar model.
        The zero-penalty branch supplies the updated Lagrangian for stationarity differentiation.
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
    """Return the largest absolute residual, or zero for an empty family.

    The infinity norm makes feasibility, stationarity, and complementarity checks
    comparable to scalar tolerances.

    Parameters
    ----------
    values : FloatArray
        Residual or multiplier values of any shape; an empty array is allowed.

    Returns
    -------
    float
        Infinity norm ``max(abs(values))``, nonnegative; zero for an empty array.
    """
    return float(np.max(np.abs(values), initial=0.0))
