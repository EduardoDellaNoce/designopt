# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Results, statuses, work counts, and iteration records of the point solvers.

Every point solver returns a read-only result. Its arrays are independent copies, so a later
change to an input array does not change a stored result. Nested containers of supported types
are copied recursively; other objects can stay shared.

:class:`OptimizationStatus` defines every status. Each result type defines its own fields and
flags. A solver docstring states only what differs.

A result keeps three signals apart. The status states why the run stopped. ``success`` states
whether the method met its success criterion. ``feasible`` states whether the returned design
is feasible, as :mod:`designoptpy.point.problem` defines the term. A convergence test can pass
at an infeasible design, and a budget stop can return a useful design.

Terms
-----
callback row
    One design row sent to the objective callback or to one nonlinear constraint callback.
    Counts and budgets measure work in rows. Linear constraints use coefficient arithmetic and
    cost no row.
batch
    One call of a callback, with one or more rows.
evaluation budget
    A hard cap on the total callback rows of one solver call; see
    :class:`~designoptpy.point.problem.EvaluationBudget`.
accounting boundary
    The wrapper around every point solver call. It replaces the problem callbacks with counted
    callbacks, which count rows and batches and enforce the evaluation budget. After the solver
    returns, it makes the final feasibility check of the returned design; see "Final check"
    below.
merit
    The scalar that a solver minimizes, as :mod:`designoptpy.point.evaluation` defines it: the
    scalarized objective plus the configured constraint terms.
incumbent
    The best feasible design found so far.
constraint witness
    The constraint values that a solver keeps for its returned design, normally observed in the
    same batch as the accepted objective value. "Final check" below states when the check reads
    them.
retained history
    The iteration records that a result keeps. ``history_stride`` and ``history_limit`` thin
    them. ``n_iterations`` and the counts include every completed iteration, so thinning never
    hides work.
nondominated, archive
    A design is nondominated when no other design dominates it. The module docstring of
    :mod:`designoptpy.point.methods.multiobjective` defines dominance, with its
    ``front_tolerance`` margin. An archive is the stored set of feasible nondominated designs of
    a multiobjective run.

Final check
-----------
After the solver returns a scalar result, the accounting boundary decides ``feasible`` for the
returned design. It reads one observation of the constraints of that design, its constraint
witness, so that the verdict and the reported objective describe the same observation. A
feasible design must also lie inside the bounds and the integer domain. The boundary takes the
first available source in this order:

1. A Bayesian or sampling result names its returned observation with
   ``selected_observation_index``; that constraint row decides, with or without a budget. A
   sampling verdict also requires a finite objective. A Bayesian fresh final observation that
   the budget denied leaves the verdict unavailable.
2. Under a finite budget (a numeric ``total``), when a two-phase workflow returns a refinement
   phase that solved a tightened problem, the verdict of that phase. Its own boundary judged the
   design with one counted query of the original constraints, so a second query would only
   spend budget.
3. Under a finite budget, the record of the result: a one-row ``final_constraints``.
4. Under a finite budget, the verified observations of the design from all batches, when they
   all agree on one verdict. A verified observation is an objective batch with one output row
   per design whose constraint rows were also observed, finite or not: a non-finite objective
   value says nothing about the constraint rows. This rule matches the design by coordinates
   only, so it cannot tell which observation the solver accepted. Conflicting verdicts come
   only from a noisy or stateful callback; the rule then certifies nothing. Agreeing verdicts
   are correct, but the reported objective can come from another observation of the design.
5. Otherwise, a fresh counted constraint query at the design, when the problem has constraints
   and the design lies inside the domain. For a noisy or stateful callback the query can
   disagree with earlier observations. It costs one row per nonlinear callback, and each
   callback reserves its own row, so the budget can deny the equality callback after the
   inequality callback spent its row.

Without a finite budget (no budget, or ``total=None``), only rules 1 and 5 apply, so an
unlimited budget counts the same rows as no budget. Under a finite budget, rule 4 depends on the
observations that exist, so a non-finite objective batch can add or remove the final query;
the objective rows do not change. A workflow that solved a tightened problem (option
``constraint_backoff``) skips rules 1, 3, and 4, because those records describe the tightened
problem.

The verdict sets ``feasible`` and ``success`` together. A converged result at an infeasible
design gets INFEASIBLE in ``status`` and ``solver_status``, because the verdict describes the
solver run; budget and stop statuses stay. A NaN objective marks a run without an evaluated
design, for example after a denied initial batch: no query runs and ``feasible`` is None. When
the budget denies the final query, the result keeps its design with ``feasible=None``,
``success=False``, and status MAX_EVALUATIONS, and ``solver_status`` keeps the nominal
termination.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import ConstraintValues, OptimizationProblem
from designoptpy.point.workflow_logging import ConstraintLog, ObjectiveLog

if TYPE_CHECKING:
    # These modules import this module, so their types are imported for checkers only.
    # The SciPy result type is imported for checkers only to keep this module free of a SciPy
    # import at run time.
    from scipy.optimize import OptimizeResult

    from designoptpy.point.evaluation import EvaluationOptions
    from designoptpy.point.line_search import ApproximateWolfeOptions, StrongWolfeOptions
    from designoptpy.point.options import FeasibleStartOptions


class _NumberedIteration(Protocol):
    """Any record with an ``iteration`` number, as :func:`_retain_history` requires."""

    @property
    def iteration(self) -> int:
        """Completed iteration number, independent of history thinning."""
        ...


def _retain_history[T: _NumberedIteration](
    history: list[T], stride: int, limit: int | None = None
) -> None:
    """Thin ``history`` in place after a new record was appended.

    The previous record stays only when it is iteration 1 or a multiple of ``stride``; the
    newest record always stays. Then the oldest records go until at most ``limit`` remain.
    Call it after each append, so that every record except the newest has been tested.

    Parameters
    ----------
    history : list
        Retained records, newest last. Changed in place.
    stride : int
        Positive iteration spacing.
    limit : int | None
        Largest number of records to keep, at least 0; 0 clears the history. None keeps all.
    """
    if len(history) > 1 and history[-2].iteration != 1 and history[-2].iteration % stride:
        del history[-2]
    if limit is not None and len(history) > limit:
        del history[: len(history) - limit]


class OptimizationStatus(StrEnum):
    """Why a point solver stopped, or which design it returned.

    A stop rule can hold without a certificate of optimality. Each certificate depends on
    the assumptions of its method. A status marked "not a success" always has ``success=False``.

    Termination of the solver run:

    - CONVERGED: the convergence test of the method holds at the returned design. A stall-type
      test does not prove stationarity.
    - OPTIMAL: the method verified an optimality certificate. This includes linear and quadratic
      programs, bounded linear least squares and global gap certificates. A global gap test
      requires a feasible design and a valid lower bound within tolerance of its objective.
    - OBJECTIVE_THRESHOLD: a feasible design reached the requested objective threshold, or a
      Pareto archive reached its hypervolume target.
    - MAX_ITERATIONS, MAX_EVALUATIONS: an iteration limit or the evaluation budget ended the run.
      ``budget_exhausted`` is True. Not a success.
    - MAX_MODEL_FITS, MAX_ACQUISITION_ROWS: the model-fit budget
      (``BayesianOptions.max_model_fits``) or the acquisition-row budget
      (``BayesianOptions.max_acquisition_rows``) of a surrogate-based solver denied a request.
      These budgets are independent of the evaluation budget. Not a success.
    - EVALUATIONS_COMPLETED: a sampling sweep or fixed schedule finished before a budget limit
      or objective threshold stopped the run. Both ``success`` and ``budget_exhausted`` are False.
    - INFEASIBLE: the run returned no feasible design. Only a checked infeasibility
      certificate proves that no feasible design exists. A quadratic program can also
      carry this certificate in its linear ``preparation_result``.
    - DUAL_INFEASIBLE: a checked direction proves that the dual program is infeasible.
      The solver has no verified feasible point for the original program. This result
      does not establish unboundedness. ``success`` is False.
    - UNBOUNDED: the objective decreases without bound. A native certificate requires
      both a verified feasible point and an improving direction.
    - NO_FEASIBLE_STEP: the method found no acceptable step before its stationarity test passed,
      or its subproblem returned a zero step while its stopping rule failed (SLP and MMA).
      Bayesian optimization also reports it when no unevaluated design was left to acquire. It
      does not prove that a nonlinear problem is infeasible.
    - NO_REPRESENTABLE_PROGRESS: an accepted step could not change the design in float64
      arithmetic.
    - NUMERICAL_ERROR: a numerical operation failed, for example the step subproblem of SQP
      (sequential quadratic programming) or MMA (method of moving asymptotes).
    - STALLED: a progress stop rule fired, for example a small objective change, but the
      stationarity check at the returned design failed. The design is not certified. Not a
      success.
    - POOL_SIZE_STABLE: the number of candidate minima stayed constant across refinements.
      Their locations can change. Both ``success`` and ``budget_exhausted`` are False.
    - RESIDUAL_STATIONARY: the equation residual exceeds the root tolerance. A fresh Jacobian
      confirms that the projected gradient of half the squared residual norm is small.
      This is not a success.
    - NO_FINITE_CANDIDATE: no population member had a finite objective, for example because a
      barrier rejected every member, so selection could not continue. The incumbent can still
      hold a finite value from an earlier generation. Not a success.
    - STOPPED: ``stop_callback`` returned True after a completed iteration. The request has
      priority over the stop tests of that iteration, so STOPPED is not a success, even when a
      convergence test or an objective threshold passed there. The SciPy adapters also report
      STOPPED for a backend termination code without another name.

    Status of the returned design after a selection or a final check. These statuses never
    appear in ``solver_status``, which keeps the termination of the solver loop:

    - BEST_FEASIBLE_SELECTED: best-feasible selection returned an earlier design instead of the
      final solver design. That design carries no convergence certificate. Not a success.
    - FINAL_OBJECTIVE_THRESHOLD_FAILED: a final check withdrew an earlier threshold success: a
      fresh final observation missed the threshold, or the final archive check removed rows and
      left a hypervolume below the target. Not a success.
    - REJECTED_DESIGN: the model rejected the observation that qualifies the returned design:
      a raw ``+inf`` response. Not a success.
    - FINAL_FEASIBILITY_FAILED: that observation violates a requirement: a positive raw physical
      deficit, a mapped residual above the final tolerance, or a residual of a Bayesian fresh
      final observation. Not a success.

    INFEASIBLE is a verdict of the solver run. The last three statuses keep a solver failure
    apart from a qualification failure, and a model rejection apart from a requirement
    violation.
    """

    CONVERGED = "converged"
    OPTIMAL = "optimal"
    OBJECTIVE_THRESHOLD = "objective_threshold"
    MAX_ITERATIONS = "max_iterations"
    MAX_EVALUATIONS = "max_evaluations"
    EVALUATIONS_COMPLETED = "evaluations_completed"
    NO_FINITE_CANDIDATE = "no_finite_candidate"
    FINAL_OBJECTIVE_THRESHOLD_FAILED = "final_objective_threshold_failed"
    REJECTED_DESIGN = "rejected_design"
    FINAL_FEASIBILITY_FAILED = "final_feasibility_failed"
    INFEASIBLE = "infeasible"
    DUAL_INFEASIBLE = "dual_infeasible"
    UNBOUNDED = "unbounded"
    NUMERICAL_ERROR = "numerical_error"
    NO_FEASIBLE_STEP = "no_feasible_step"
    NO_REPRESENTABLE_PROGRESS = "no_representable_progress"
    STALLED = "stalled"
    POOL_SIZE_STABLE = "pool_size_stable"
    RESIDUAL_STATIONARY = "residual_stationary"
    STOPPED = "stopped"
    BEST_FEASIBLE_SELECTED = "best_feasible_selected"
    MAX_MODEL_FITS = "max_model_fits"
    MAX_ACQUISITION_ROWS = "max_acquisition_rows"


class EvaluationBudgetExceededError(RuntimeError):
    """The evaluation budget denied a callback batch.

    The accounting boundary reserves a whole batch before it calls the callback, so a denied
    batch spends no row. Most point solvers catch this error and return a MAX_EVALUATIONS
    result; a denied final feasibility check also gives such a result instead of the error. The
    error is a budget stop, not invalid callback data.

    Attributes
    ----------
    callback_kind : str
        Counter of the denied batch. The values are ``"objective"``, ``"constraints"`` and,
        for stochastic gradients, ``"gradient"``.
    requested_rows : int
        Rows of the denied batch, at least 0. None of them was evaluated.
    rows, batches : dict[str, int]
        Rows and batches already evaluated in this solver call, by counter. Copies.
    status : OptimizationStatus
        Always MAX_EVALUATIONS.
    success : bool
        Always False.
    incumbent_point : FloatArray | None
        Copy of the incumbent, shape (n_variables,). The boundary captures it only for an
        objective with one raw scalar per row. None when no incumbent was captured.
    incumbent_objective : float | None
        Raw objective value at the incumbent, without merit terms; None without an incumbent.
    """

    def __init__(
        self,
        callback_kind: str,
        requested_rows: int,
        rows: dict[str, int],
        batches: dict[str, int],
        incumbent: tuple[FloatArray, float] | None = None,
    ) -> None:
        """Store copies of the counts and the incumbent; the class docstring names the fields.

        Parameters
        ----------
        callback_kind : str
            ``"objective"`` or ``"constraints"``.
        requested_rows : int
            Rows of the denied batch, at least 0.
        rows, batches : dict[str, int]
            Rows and batches evaluated so far, by counter.
        incumbent : tuple[FloatArray, float] | None
            Incumbent design, shape (n_variables,), and its raw objective value; None without
            one.
        """
        self.callback_kind = callback_kind
        self.requested_rows = requested_rows
        self.rows = rows.copy()
        self.batches = batches.copy()
        self.status = OptimizationStatus.MAX_EVALUATIONS
        self.success = False
        self.incumbent_point = None if incumbent is None else incumbent[0].copy()
        self.incumbent_objective = None if incumbent is None else incumbent[1]
        super().__init__(f"evaluation_budget exceeded for {callback_kind}.")


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationCounts(ImmutableArrayRecord):
    """Work done by one solver call.

    The accounting boundary sets the four row and batch fields from the rows that reached the
    user callbacks; it replaces any value that the solver reported. The solver reports the
    derivative and subproblem counts.

    Attributes
    ----------
    objective : int
        Rows passed to the objective callback, every probe included. Stochastic objectives
        count one row per sample. Composite objectives count the two terms together.
    constraints : int
        Rows passed to the nonlinear constraint callbacks. Separate inequality and equality
        callbacks count separately. Linear constraints cost no row.
    gradient, hessian : int | None
        Gradient or Hessian evaluations: analytic callback calls or solver-reported estimates,
        finite differences included. Stochastic gradients count one row per sample.
        Zero means no work. None means unavailable.
    subproblems : int
        Subproblems that the method reports.
    objective_batches, constraint_batches : int | None
        Callback calls of each counter; None when the route does not report them.
    hessian_vector_products : int
        Completed matrix-free products. A zero direction costs no evaluation. Products with
        a stored Hessian do not count. Gradient probes also contribute to ``gradient``.
    constraint_jacobians : int
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Calls to the analytic Jacobians of ``NonlinearConstraints``. A combined call counts
        once. These calls cost no residual rows. Finite-difference probes count in ``constraints``.
    """

    objective: int = 0
    constraints: int = 0
    gradient: int | None = 0
    hessian: int | None = 0
    subproblems: int = 0
    objective_batches: int | None = None
    constraint_batches: int | None = None
    hessian_vector_products: int = 0
    constraint_jacobians: int = 0


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ObjectiveEvaluation(ImmutableArrayRecord):
    """Merit decomposition of one design: why the merit differs from the raw objective.

    The per-constraint terms show which constraint drives a penalty or barrier total. Each term
    is the raw output of its policy function at one residual; only the totals enter the merit,
    the penalties divided by ``penalty_constant`` and the barrier multiplied by it. A term or a
    total can be positive infinity, the saturated value of a barrier or a penalty. The three
    term vectors are empty when the record keeps no decomposition (the default).

    Attributes
    ----------
    point : FloatArray
        The design, shape (n_variables,).
    base_objectives : FloatArray
        Raw objective callback values, shape (n_objectives,).
    unconstrained_objective : float
        Scalarized objective, without constraint terms.
    objective : float
        Merit: the scalarized objective plus the configured constraint terms.
    constraints : ConstraintValues | None
        Residuals of this design; None when not retained.
    inequality_penalty, equality_penalty, barrier : float
        Sums of ``inequality_penalty_terms``, ``equality_penalty_terms``, and ``barrier_terms``,
        before scaling by ``penalty_constant``.
    inequality_penalty_terms : FloatArray
        Penalty of each inequality residual, shape (n_inequalities,). All zero when a barrier
        replaces the inequality penalty.
    equality_penalty_terms : FloatArray
        Penalty of each equality residual, shape (n_equalities,).
    barrier_terms : FloatArray
        Barrier of each inequality residual, shape (n_inequalities,). All zero unless a barrier
        replaces the inequality penalty.
    """

    point: FloatArray
    base_objectives: FloatArray
    unconstrained_objective: float
    objective: float
    constraints: ConstraintValues | None = None
    inequality_penalty: float = 0.0
    equality_penalty: float = 0.0
    barrier: float = 0.0
    inequality_penalty_terms: FloatArray = field(default_factory=lambda: np.empty(0))
    equality_penalty_terms: FloatArray = field(default_factory=lambda: np.empty(0))
    barrier_terms: FloatArray = field(default_factory=lambda: np.empty(0))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ObjectiveEvaluationBatch(ImmutableArrayRecord):
    """Merit decomposition of a batch of designs, one row per design.

    The fields are those of :class:`ObjectiveEvaluation`, stacked: row ``i`` of every array
    describes design ``i``. This layout suits batch analysis and plots; :meth:`record` gives the
    record of one row. :meth:`ObjectiveEvaluator.evaluate_batch` returns it.

    Attributes
    ----------
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    base_objectives : FloatArray
        Raw objective callback values, shape (n_samples, n_objectives).
    unconstrained_objective : FloatArray
        Scalarized objective of each row, without constraint terms, shape (n_samples,).
    objective : FloatArray
        Merit of each row, shape (n_samples,): finite, or positive infinity.
    constraints : ConstraintValues
        Linear and nonlinear residuals, one row per design, with the tolerances of their
        sources. A group without a source has zero columns.
    inequality_penalty, equality_penalty, barrier : FloatArray
        Row sums of the term matrices below, shape (n_samples,).
    inequality_penalty_terms, equality_penalty_terms, barrier_terms : FloatArray
        Per-residual terms, shapes (n_samples, n_inequalities), (n_samples, n_equalities), and
        (n_samples, n_inequalities), with the rules of :class:`ObjectiveEvaluation`.
    """

    points: FloatArray
    base_objectives: FloatArray
    unconstrained_objective: FloatArray
    objective: FloatArray
    constraints: ConstraintValues
    inequality_penalty: FloatArray
    equality_penalty: FloatArray
    barrier: FloatArray
    inequality_penalty_terms: FloatArray
    equality_penalty_terms: FloatArray
    barrier_terms: FloatArray

    def record(self, index: int) -> ObjectiveEvaluation:
        """Return the record of one row.

        Parameters
        ----------
        index : int
            Row index, ``0 <= index < n_samples``.

        Returns
        -------
        ObjectiveEvaluation
            New record, equal field by field to the record that
            :meth:`ObjectiveEvaluator.evaluate` returns for the same design in the same batch.

        Raises
        ------
        IndexError
            ``index`` lies outside ``[0, n_samples)``.
        """
        if not 0 <= index < self.points.shape[0]:
            raise IndexError("objective evaluation index is out of range.")
        return ObjectiveEvaluation(
            point=self.points[index],
            base_objectives=self.base_objectives[index],
            unconstrained_objective=float(self.unconstrained_objective[index]),
            objective=float(self.objective[index]),
            constraints=self.constraints.row(index),
            inequality_penalty=float(self.inequality_penalty[index]),
            equality_penalty=float(self.equality_penalty[index]),
            barrier=float(self.barrier[index]),
            inequality_penalty_terms=self.inequality_penalty_terms[index],
            equality_penalty_terms=self.equality_penalty_terms[index],
            barrier_terms=self.barrier_terms[index],
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LineSearchIteration(ImmutableArrayRecord):
    """One trial of a line search.

    A trial can be rejected, so its step is not always the accepted step.

    Attributes
    ----------
    iteration : int
        Number of the evaluation within the line search.
    search_type : str
        Search phase that produced the trial, for example ``"quadratic_interpolation"``.
    step_size : float
        Trial multiplier of the search direction.
    point : FloatArray
        Trial design, shape (n_variables,).
    objective : float | None
        Scalar at the trial design; None when unavailable.
    working_interval : tuple[float, float]
        Step interval of the search at this trial.
    directional_derivative : float | None
        Slope along the search direction. None when the trial has no measured slope.
    """

    iteration: int
    search_type: str
    step_size: float
    point: FloatArray
    objective: float | None
    working_interval: tuple[float, float]
    directional_derivative: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LineSearchResult(ImmutableArrayRecord):
    """Step of a line search, its acceptance evidence, and its trace.

    Golden-section and Brent searches accept a strict decrease. Brent can accept a step
    before its interval converges. Backtracking requires the Armijo condition. A rejection
    gives ``step_size=0.0`` and leaves the design unchanged. The built-in searches report
    the accepted or last rejected trial and evaluation count even without a retained trace.

    Attributes
    ----------
    step_size : float
        Multiplier for the design update: the accepted step, or 0.0 after a rejection.
    iterations : tuple[LineSearchIteration, ...]
        Trials in evaluation order, bracketing and refinement included. The last one is the
        selected trial, accepted or rejected. Empty with ``retain_history=False``, and for a
        custom search that keeps no trace.
    converged : bool
        Whether the search accepted ``step_size``. When False, the local gradient methods keep
        their current design and stop with NO_FEASIBLE_STEP.
    accepted_trial : LineSearchIteration | None
        Last trial of a successful built-in search. None after a rejection or when omitted by
        a custom search.
    last_rejected_trial : LineSearchIteration | None
        Last trial of a rejected search: the ``"quadratic_interpolation"`` record of
        golden-section search; the start record of a zero-length golden-section line (one
        ``"zero_length"`` record at step zero, the only admissible point); or the last
        Brent, backtracking or Wolfe trial. None after acceptance or without a trial (for example
        backtracking along a non-descent direction). A rejected trial at ``step_size == 0``
        shows that no evaluated step lowered the objective. A nonzero one only shows that this
        search failed. When a rejected search leaves it None with a nonempty trace, construction
        fills it from ``iterations`` with this rule.
    accepted_evaluation : ObjectiveEvaluation | None
        Merit decomposition of the accepted design, when the search received an
        ``ObjectiveEvaluator``; otherwise None, also after a rejection.
    n_evaluations : int | None
        Objective calls of the search: the start when ``starting_value`` was not supplied, every
        trial, and the finite-difference probes of backtracking without a
        ``directional_derivative``. None for a custom search that does not set it.
        Excludes calls inside a supplied gradient callback.
    n_gradient_evaluations : int | None
        Gradient calls by a Wolfe search, including the start when its slope was unknown.
        None for searches that do not report this count.
    wolfe_options : StrongWolfeOptions | ApproximateWolfeOptions | None
        Controls for reconstructing the Wolfe tests. None for other searches.
    acceptance_condition : str | None
        The first passing test of a Wolfe search. ``"strong-wolfe"`` requires sufficient
        decrease and a small absolute slope. ``"wolfe"`` requires sufficient decrease and
        a lower bound on the slope. ``"approximate-wolfe"`` uses the relaxed value limit
        and both slope limits. ``"bound-endpoint"`` requires sufficient decrease at the
        first box boundary. None for rejection or a search outside the Wolfe family.
    """

    step_size: float
    iterations: tuple[LineSearchIteration, ...]
    converged: bool
    accepted_trial: LineSearchIteration | None = None
    last_rejected_trial: LineSearchIteration | None = None
    accepted_evaluation: ObjectiveEvaluation | None = None
    n_evaluations: int | None = None
    n_gradient_evaluations: int | None = None
    wolfe_options: StrongWolfeOptions | ApproximateWolfeOptions | None = None
    acceptance_condition: (
        Literal["strong-wolfe", "wolfe", "approximate-wolfe", "bound-endpoint"] | None
    ) = None

    def __post_init__(self) -> None:
        """Fill ``last_rejected_trial`` from the trace, then freeze the fields."""
        if self.last_rejected_trial is None and not self.converged and self.iterations:
            trial: LineSearchIteration | None = None
            if len(self.iterations) > 1:
                trial = self.iterations[-1]
            elif self.iterations[0].search_type == "zero_length":
                trial = self.iterations[0]
            object.__setattr__(self, "last_rejected_trial", trial)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class IterationRecord(ImmutableArrayRecord):
    """Base iteration record: the design and value after one completed iteration.

    Each method subclasses it with the state of its own transition; read ``point`` together with
    that state.

    Attributes
    ----------
    iteration : int
        Completed iteration number.
    point : FloatArray
        Recorded design, shape (n_variables,). Gradient methods store the accepted endpoint;
        population methods store their best member.
    objective_value : float
        Merit of ``point`` under the evaluation policy of the method.
    evaluation : ObjectiveEvaluation | None
        Merit decomposition of ``point``, when the method supplies it.
    """

    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConvergenceState(ImmutableArrayRecord):
    """State of one completed iteration, passed to a custom stop rule.

    Steepest descent, conjugate gradient, quasi-Newton, modified Newton, SLP (sequential linear
    programming), SQP, and MMA call their ``convergence_function`` with one state after each
    completed iteration. The state holds both designs and both values, so a rule can test the
    objective change, the displacement, or single coordinates. A True return requests a stop. A
    constrained method stops only at a feasible design and then runs its final stationarity
    check; a gradient method runs its projected-gradient test. A small change detects stagnation;
    it does not prove stationarity. The arrays are read-only copies, so a rule cannot change the
    solver state.

    Attributes
    ----------
    iteration : int
        One-based completed iteration.
    point : FloatArray
        Accepted design after the iteration, shape (n_variables,).
    starting_point : FloatArray
        Design before the iteration, shape (n_variables,); equal to ``point`` after a zero step.
    objective_value : float
        Merit at ``point``.
    starting_objective_value : float
        Merit at ``starting_point``.
    tolerance : float
        Absolute objective-change tolerance of the method: ``LocalOptions.objective_tolerance``
        for the gradient methods; ``tolerance`` of ``SlpOptions``, ``SqpOptions``, and
        ``MmaOptions``.
    constraints : ConstraintValues | None
        One-row residuals at ``point``; None for the unconstrained gradient methods.

    Examples
    --------
    A displacement rule stops when no coordinate moved by more than ``1e-6``:

    >>> import numpy as np
    >>> def small_displacement(state: ConvergenceState) -> bool:
    ...     return bool(np.max(np.abs(state.point - state.starting_point)) <= 1e-6)
    >>> state = ConvergenceState(
    ...     iteration=3,
    ...     point=np.array([1.0, 2.0]),
    ...     starting_point=np.array([1.0, 2.0 - 1e-7]),
    ...     objective_value=0.5,
    ...     starting_objective_value=0.5,
    ...     tolerance=1e-6,
    ...     constraints=None,
    ... )
    >>> small_displacement(state)
    True
    """

    iteration: int
    point: FloatArray
    starting_point: FloatArray
    objective_value: float
    starting_objective_value: float
    tolerance: float
    constraints: ConstraintValues | None


ConvergenceFunction = Callable[[ConvergenceState], bool]
"""Custom stop rule ``(state) -> bool`` of the local gradient and constrained methods.

The rule receives one :class:`ConvergenceState` after each completed iteration; True requests a
stop.
"""


class StopCallback(Protocol):
    """Caller's early-stop rule, called once after each completed iteration.

    Every iterative point method calls it after the iteration record is complete and the iterate
    is accepted, and before the stop tests of the method for that iteration. A True return ends
    the run with STOPPED and ``success=False``, also when a convergence test, an objective
    threshold, or a rejected step of the same iteration would end it. The callback receives
    every iteration, also those that history thinning drops. An iteration that the evaluation
    budget interrupted is not complete and gets no call.
    """

    def __call__(self, iteration: IterationRecord, /) -> bool:
        """Return True to stop after this iteration.

        Parameters
        ----------
        iteration : IterationRecord
            The completed iteration, as the method-specific record subclass.

        Returns
        -------
        bool
            True stops the run with STOPPED; False continues.
        """

        ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientIteration(IterationRecord):
    """One gradient-method step from ``starting_point`` to the accepted ``point``.

    The gradient, the direction, and any curvature data belong to ``starting_point``;
    ``point``, ``objective_value``, and ``evaluation`` describe the accepted endpoint. Each
    record is thus a complete transition, also in a thinned history. After a rejected line
    search, the last record has ``point`` equal to ``starting_point``, ``step_size`` zero, and
    the value of the current design; the solver then stops with NO_FEASIBLE_STEP.

    Attributes
    ----------
    starting_point : FloatArray
        Design before the step, shape (n_variables,).
    gradient : FloatArray
        Gradient of the merit at ``starting_point``, shape (n_variables,).
    search_direction : FloatArray
        Direction after bound projection and optional normalization, shape (n_variables,).
    step_size : float
        Accepted multiplier of ``search_direction``.
    line_search : LineSearchResult | None
        The line search along the direction from ``starting_point``.
    descent_fallback : bool
        True when the step used the descent fallback of
        :mod:`designoptpy.point.methods`: the projected negative gradient in place of
        the method direction. Trust region and Levenberg-Marquardt keep False.
    gradient_record : DerivativeResult | None
        Finite-difference record of ``gradient`` with ``retain_derivative_records=True``;
        otherwise None. It holds the probe designs in call order, their objective values, the
        offsets, the requested steps, and the row count ``evaluations``; its ``values[0, 0]``
        equals ``gradient`` when it keeps that matrix. None also for an analytic
        ``gradient_function``, for a gradient reused at an unchanged design (a rejected
        trust-region trial), and for least-squares iterations, whose gradient is ``J.T @ r``.
        When modified Newton takes the gradient from the Hessian sweep, it is the same object as
        ``hessian_record``.
    """

    starting_point: FloatArray
    gradient: FloatArray
    search_direction: FloatArray
    step_size: float
    line_search: LineSearchResult | None = None
    descent_fallback: bool = False
    gradient_record: DerivativeResult | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationIteration(IterationRecord):
    """One generation of a population method.

    The population before the update explains the operators that produced the new one.

    Attributes
    ----------
    starting_population : FloatArray | None
        Population before this update, also in a thinned history.
    population : FloatArray
        Population after selection or movement, shape (n_population, n_variables).
    population_objectives : FloatArray
        Merit of each row of ``population``.
    population_constraint_excess : FloatArray | None
        Largest tolerance-adjusted constraint excess that selection used for each row, shape
        (n_population,). It explains a survivor with a worse objective. All zeros under
        ``constraint_selection="scalar-merit"``, which ignores the excess.
    population_evaluations : tuple[ObjectiveEvaluation | None, ...] | None
        With ``retain_evaluations=True``: per row of ``population``, the decomposition of the
        observation that supplied its value, so
        ``population_evaluations[i].objective == population_objectives[i]``. A value from an
        earlier observation (a kept member, a repeated design, or the exact-design store) keeps
        the record of that observation. A None entry marks an objective that
        ``skip_infeasible_objectives`` skipped. None when not retained (the default); the
        inherited ``evaluation`` then holds the record of ``point``.
    """

    starting_population: FloatArray | None = None
    population: FloatArray
    population_objectives: FloatArray
    population_constraint_excess: FloatArray | None = None
    population_evaluations: tuple[ObjectiveEvaluation | None, ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstrainedIteration(IterationRecord):
    """Iteration record of a constrained method, with the residuals of the accepted design.

    Attributes
    ----------
    constraints : ConstraintValues
        Residuals at ``point``, in the column order of
        :meth:`OptimizationProblem.evaluate_constraints`.
    """

    constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OptimizationResult(ImmutableArrayRecord):
    """Result of a scalar point solver: the returned design, its status, and the work done.

    Subclasses add method-specific fields. Read ``status``, ``success``, and ``feasible``
    together; the module docstring explains why they are separate.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem of the solve. A result of a point solver or of ``solve`` holds the caller's
        callbacks, which no budget counts.
    point : FloatArray
        Returned design, shape (n_variables,).
    objective_value : float
        Merit of ``point`` under the evaluation policy of the method. NaN when no design was
        evaluated (the budget denied the initial batch).
    status : OptimizationStatus
        Status of the returned design: the termination of the solver, or a status that a
        selection or a final check set.
    solver_status : OptimizationStatus | None
        Termination of the solver loop, after the final feasibility check. A selection or a
        final check of the returned design does not change it, so BEST_FEASIBLE_SELECTED,
        REJECTED_DESIGN, FINAL_FEASIBILITY_FAILED, and FINAL_OBJECTIVE_THRESHOLD_FAILED appear
        only in ``status``. It equals ``status`` except in these cases:

        - Best-feasible selection returned an earlier design.
        - The evaluation budget denied the final feasibility check. Then ``status`` is
          MAX_EVALUATIONS and ``feasible`` is None.
        - A final check of the returned design failed: a mapped workflow qualification, or a
          fresh final observation of Bayesian optimization. Then ``status`` is
          REJECTED_DESIGN, FINAL_FEASIBILITY_FAILED, or FINAL_OBJECTIVE_THRESHOLD_FAILED.
        - A fresh final Bayesian observation reached the objective threshold after a loop
          stop such as MAX_ITERATIONS. Then ``status`` is OBJECTIVE_THRESHOLD.

        Construction fills an omitted value with ``status``, so it is never None.
    success : bool
        Whether the method met its success criterion. The accounting boundary also requires
        ``feasible``. False for a selected earlier design.
    message : str
        Termination explanation for a person.
    n_iterations : int
        Completed iterations, also those that history thinning dropped.
    counts : EvaluationCounts
        Work done by the solver call.
    initial_point : FloatArray
        Starting design or selected initial population member, shape (n_variables,).
    initial_objective_value : float
        Merit of ``initial_point``.
    history : tuple[IterationRecord, ...]
        Retained iteration records, in order.
    objective_log, constraint_log : ObjectiveLog | ConstraintLog | None
        Exact callback call history that a workflow wrapper kept; None without logging.
    feasibility_result : OptimizationResult | None
        Result of the feasible-start recovery, when it ran. Its objective is the constraint
        violation, so its ``feasible`` flag does not qualify the original residuals.
    feasibility_options : FeasibleStartOptions | None
        Recovery options in effect, when recovery ran.
    feasible : bool | None
        Whether ``point`` is feasible, as the final check of the accounting boundary found.
        None means
        unavailable: the budget denied the final check, or denied the initial batch so that no
        design was evaluated.
    constraint_violation : float | None
        Largest raw excess (tolerance zero) of ``point`` over every requirement of the final
        check: positive inequality and absolute equality residuals of all constraint sources,
        the bound excess ``max(lower - x, x - upper, 0)``, and ``|x - rint(x)|`` of each integer
        coordinate. In residual units; 0.0 when every requirement holds exactly. It comes from
        the same evidence as ``feasible`` (the largest value over several matching observations)
        and is None when ``feasible`` is None. With one shared tolerance ``t``, a feasible design
        has ``constraint_violation <= t``. Outside the bounds or integer domain, no nonlinear
        query runs, so the value is a lower bound of the full violation. Routes outside the
        accounting boundary (the coefficient-program and least-squares solvers) keep None.
    evaluation_options : EvaluationOptions | None
        Scalarization and constraint-merit policy of the method that produced ``point``; None
        when the route recorded none. :meth:`merit_function` reads it.
    backend_result : OptimizeResult | None
        SciPy output kept by the SciPy adapters, for example multipliers, derivatives, or
        populations. Its fields depend on the SciPy method.
    elapsed_seconds : float | None
        Wall-clock time of the solver call in seconds, at least 0, measured with
        ``time.perf_counter``. The accounting boundary measures the whole call, final check
        included; the least-squares solvers measure their own loop. A nested result keeps its
        own time. The time includes the user callbacks, so it depends on the model cost and the
        machine load. None when the route did not measure it.
    initial_rng_state : Mapping[str, Any] | None
        State of the random number generator (RNG) of a stochastic method, copied from
        ``bit_generator.state`` before its first random draw. The state is a mapping with the
        bit-generator name, such as ``"PCG64"``, and its counters. None when the method drew no
        random values itself, or a custom solver recorded no state. Nested results record their
        own states. See the Notes for replay.

    Notes
    -----
    To replay a stochastic run, create a bit generator of the recorded type, assign
    ``dict(initial_rng_state)`` to its ``state``, and pass
    ``numpy.random.Generator(bit_generator)`` as ``rng`` with the same problem and options. The
    replay is exact only when every draw comes from that bit state. A step that spawns a child
    generator draws from the seed sequence, which the bit state does not record. SciPy
    quasi-Monte Carlo samplers do this, for example Latin-hypercube sampling and the
    ``"sobol"`` and ``"halton"`` initial populations of SciPy differential evolution. Replay such
    a run with ``designoptpy.core.sampling.copy_generator(rng)`` made before the solve, or with
    the same integer seed.

    In a ``solve`` workflow whose ``FeasibleStartOptions`` has no ``rng``, integer recovery
    draws first from the generator that it shares with the solver. The ``initial_rng_state`` of
    ``feasibility_result`` is then the start state of the whole run, and the solver result
    records the later state at which the solver started.
    """

    problem: OptimizationProblem
    point: FloatArray
    objective_value: float
    status: OptimizationStatus
    solver_status: OptimizationStatus | None = None
    success: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    initial_point: FloatArray
    initial_objective_value: float
    history: tuple[IterationRecord, ...] = field(default_factory=tuple)
    objective_log: ObjectiveLog | None = None
    constraint_log: ConstraintLog | None = None
    feasibility_result: OptimizationResult | None = None
    feasibility_options: FeasibleStartOptions | None = None
    feasible: bool | None = None
    constraint_violation: float | None = None
    evaluation_options: EvaluationOptions | None = None
    backend_result: OptimizeResult | None = field(default=None, metadata={"immutable": "opaque"})
    elapsed_seconds: float | None = None
    initial_rng_state: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        """Fill an omitted ``solver_status`` with ``status``, then freeze the fields."""
        if self.solver_status is None:
            object.__setattr__(self, "solver_status", self.status)
        ImmutableArrayRecord.__post_init__(self)

    def merit_function(self, points: ArrayLike) -> FloatArray:
        """Evaluate the merit of this result's method at design rows.

        The method rebuilds an :class:`~designoptpy.point.evaluation.ObjectiveEvaluator` from
        ``problem`` and ``evaluation_options``, so the merit cannot disagree with the saved
        policy. Landscape plots use it for their backgrounds. For a method that reports its merit,
        ``merit_function(point)`` equals ``objective_value``.

        Each call runs the callbacks of ``problem`` again. For a result of a point solver or of
        ``solve``, and for the ``search_result``, ``refinement_result``, and ``feasibility_result``
        that ``solve`` keeps, these are the caller's callbacks: the calls are outside the counts
        and the evaluation budget. The ``inner_result`` records of the augmented Lagrangian and
        penalty methods hold the counted callbacks of the run, so their merit can raise
        ``EvaluationBudgetExceededError`` after the run used its whole budget.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, n_variables), or one design vector.

        Returns
        -------
        ndarray of shape (n_samples,)
            Merit of each row: finite, or positive infinity where a barrier rejects the design.

        Raises
        ------
        ValueError
            ``evaluation_options`` is None, or a callback output violates the evaluation rules.
        """
        if self.evaluation_options is None:
            raise ValueError(
                "this result records no evaluation_options, so its merit policy is unknown."
            )
        # The evaluation module imports this module, so import it when the merit is requested.
        from designoptpy.point.evaluation import ObjectiveEvaluator

        return ObjectiveEvaluator(self.problem, self.evaluation_options).values(points)

    @property
    def converged(self) -> bool:
        """True when ``status`` is CONVERGED or OPTIMAL."""
        return self.status in (OptimizationStatus.CONVERGED, OptimizationStatus.OPTIMAL)

    @property
    def budget_exhausted(self) -> bool:
        """True when ``status`` is MAX_ITERATIONS or MAX_EVALUATIONS.

        The surrogate work budgets (MAX_MODEL_FITS, MAX_ACQUISITION_ROWS) do not count.
        """
        return self.status in (
            OptimizationStatus.MAX_ITERATIONS,
            OptimizationStatus.MAX_EVALUATIONS,
        )

    @property
    def point_history(self) -> FloatArray:
        """``initial_point`` followed by the ``point`` of each retained record.

        Returns
        -------
        ndarray of shape (len(history) + 1, n_variables)
            New array. A thinned history leaves out the dropped iterations.
        """

        values = [np.asarray(self.initial_point, dtype=np.float64).reshape(-1)]
        values.extend(np.asarray(item.point, dtype=np.float64).reshape(-1) for item in self.history)
        return np.vstack(values)

    @property
    def objective_history(self) -> FloatArray:
        """``initial_objective_value`` followed by the ``objective_value`` of each record.

        Returns
        -------
        ndarray of shape (len(history) + 1,)
            New array, aligned with :attr:`point_history`.
        """

        return np.asarray(
            [self.initial_objective_value, *(item.objective_value for item in self.history)]
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientOptimizationResult(OptimizationResult):
    """Result of a first- or second-order local method.

    ``history`` holds :class:`GradientIteration` records.

    Attributes
    ----------
    projected_gradient_norm : float | None
        Infinity norm of the projected gradient at ``point``: the merit gradient with each
        blocked component set to zero, the quantity of the stationarity test. None when the
        solver computed no gradient at exactly that design. The solver sets it after each
        gradient evaluation at its current design and clears it when a step moves the design.
        Therefore CONVERGED and STALLED always have a value; NO_FEASIBLE_STEP and
        NO_REPRESENTABLE_PROGRESS keep the value of the unchanged design; MAX_ITERATIONS after a
        moving last step has none; STOPPED and a budget stop keep it only when the design did not
        move after the last gradient; a denied initial evaluation and ``max_iterations=0`` have
        none. Limited-memory BFGS evaluates the gradient right after each accepted step, so it
        also reports the norm after MAX_ITERATIONS and STOPPED. Trust region, truncated Newton
        and spectral projected gradient report it after the last permitted step. They evaluate
        the gradient after the stop callback, except for quasi-Newton trust-region models,
        which evaluate it before the callback.
        History thinning does not change it. ``solve(...,
        return_best_feasible=True)`` sets it to None when it returns another design.
    """

    projected_gradient_norm: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SequentialOptimizationResult(OptimizationResult):
    """Result of a search phase followed by a local refinement phase.

    The design, objective, and termination fields come from the phase that ``returned_phase``
    names: the refinement only when its design passed its final check and costs no more than a
    qualified search design. Iterations, counts, histories, and logs cover both phases.

    Attributes
    ----------
    search_result : OptimizationResult
        Complete result of the search phase.
    refinement_result : OptimizationResult
        Complete result of the refinement phase.
    returned_phase : {"search", "refinement"}
        Phase whose design, objective, and termination this result holds.
    """

    search_result: OptimizationResult
    refinement_result: OptimizationResult
    returned_phase: Literal["search", "refinement"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationOptimizationResult(OptimizationResult):
    """Result of a population method; ``point`` is the incumbent.

    Differential evolution, the genetic algorithm, and particle swarm optimization differ from
    :class:`OptimizationStatus` as follows; :func:`~designoptpy.point.covariance_matrix_adaptation`
    states its own differences.

    - CONVERGED also stops a fixed domain, where no generation can change the only design. The
      run then has zero generations. The final check replaces CONVERGED with INFEASIBLE for an
      infeasible design. Under ``"feasible-first"`` this needs a fixed domain or a constraint
      callback that gives another value on a new query.
    - OBJECTIVE_THRESHOLD gives ``success`` only when the final check confirms feasibility. A
      failed check keeps the status, with ``feasible`` and ``success`` False.
    - MAX_EVALUATIONS returns the best evaluated design. A denied initial population returns the
      first planned row with a NaN objective and ``feasible=None``.
    - NO_FINITE_CANDIDATE occurs in the genetic algorithm, and for a fixed domain whose only
      design has no finite objective.

    Attributes
    ----------
    initial_population, final_population : FloatArray
        Population rows before the first update and after the last one, shape
        (n_members, n_variables). The initial population of covariance matrix adaptation is
        its one initial mean.
    initial_population_objectives, final_population_objectives : FloatArray
        Merit of each row of the matching population.
    final_constraints : ConstraintValues | None
        Constraint witness of ``point``, one row. Covariance matrix adaptation keeps it with its
        incumbent, so the final check qualifies exactly the accepted observation. None when the
        method keeps no witness (differential evolution, the genetic algorithm, and particle
        swarm optimization), or when no design was evaluated.
    reused_design_rows : int | None
        Requested rows that the exact-design store of ``reuse_evaluated_designs=True`` served
        from an earlier observation instead of a new evaluation. None without the store (the
        default).
    initial_population_evaluations : tuple[ObjectiveEvaluation | None, ...] | None
        With ``retain_evaluations=True``: one merit decomposition per row of
        ``initial_population`` (covariance matrix adaptation: the one evaluated initial mean),
        aligned with ``initial_population_objectives``. A None entry marks an objective that
        ``skip_infeasible_objectives`` skipped. None when not retained, or when the budget
        denied the initial population.
    final_evaluation : ObjectiveEvaluation | None
        With ``retain_evaluations=True``: the merit decomposition of the solver observation of
        ``point``, so ``final_evaluation.objective`` equals the solver's ``objective_value``.
        None when not retained, when no design was evaluated, or when
        ``skip_infeasible_objectives`` skipped the objective of ``point``. A mapped workflow that
        replaces ``objective_value`` after its final qualification keeps this solver
        observation here.
    """

    initial_population: FloatArray
    initial_population_objectives: FloatArray
    final_population: FloatArray
    final_population_objectives: FloatArray
    final_constraints: ConstraintValues | None = None
    reused_design_rows: int | None = None
    initial_population_evaluations: tuple[ObjectiveEvaluation | None, ...] | None = None
    final_evaluation: ObjectiveEvaluation | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstraintLinearization(ImmutableArrayRecord):
    """First derivatives that a constrained method or the stationarity check used at one design.

    The Jacobian rows follow the column order of
    :meth:`OptimizationProblem.evaluate_constraints`: linear rows first, then the nonlinear
    callbacks. The values come from analytic callbacks or from finite differences.

    Attributes
    ----------
    point : FloatArray
        Design of the derivatives, shape (n_variables,).
    objective_gradient : FloatArray
        Gradient of the scalarized objective, without constraint terms, shape (n_variables,).
    inequality_jacobian : FloatArray
        Jacobian of the inequality residuals, shape (n_inequalities, n_variables).
    equality_jacobian : FloatArray
        Jacobian of the equality residuals, shape (n_equalities, n_variables).
    """

    point: FloatArray
    objective_gradient: FloatArray
    inequality_jacobian: FloatArray
    equality_jacobian: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StationarityEvidence(ImmutableArrayRecord):
    """Verdict and evidence of one constrained first-order stationarity check.

    The module docstring of :mod:`designoptpy.point.methods.constrained` explains the check, its
    linear program (LP), and its limits.

    A derivative count is 1 when the check computed that derivative, analytically or with
    finite differences. It is 0 when no derivative was needed (every coordinate fixed), when the
    problem has no residual column (``jacobian_evaluations`` only), or when a solver passed
    derivatives that it already held for the same design; ``linearization`` then holds them.

    Attributes
    ----------
    stationary : bool
        Verdict of the check.
    measure : float | None
        Descent rate ``max(0, -(g @ d)) / radius`` in objective units per design unit; 0 without
        an LP. None when the LP value is not finite.
    threshold : float
        Acceptance threshold ``tolerance * scale``. An infinite threshold cannot certify the result.
    direction : FloatArray
        LP direction d, shape (n_variables,), with ``norm(d, 1) <= radius``; zeros without an LP.
    directional_derivative : float | None
        ``g @ d``, the LP value; 0.0 without an LP. None when not finite.
    linearization : ConstraintLinearization | None
        Derivatives at the design. None when no derivative was needed (every coordinate fixed).
    active_inequalities : BoolArray
        Inequality rows in the cone, shape (n_inequalities,). A row is active when its residual
        is at least ``-active_set_tolerance``, or when a supplied multiplier estimate times the
        largest magnitude of its Jacobian row exceeds the threshold. All False when every
        coordinate is fixed, because no inequality is examined.
    active_lower_bounds : BoolArray
        Coordinates at their lower bound, shape (n_variables,): within ``active_set_tolerance``
        times the finite design width (one for an infinite width), or fixed.
    active_upper_bounds : BoolArray
        Coordinates at their upper bound, shape (n_variables,), with the same rule.
    linear_program : LinearProgrammingResult | None
        Result of the LP without pivot records. None when no LP was solved: every coordinate is
        fixed, or every direction is blocked by active bounds (then ``d = 0`` is the only
        direction and the design is stationary).
    gradient_evaluations : int
        Objective gradients that the check computed, 0 or 1.
    jacobian_evaluations : int
        Constraint Jacobians that the check computed, 0 or 1.
    """

    stationary: bool
    measure: float | None
    threshold: float
    direction: FloatArray
    directional_derivative: float | None
    linearization: ConstraintLinearization | None
    active_inequalities: BoolArray
    active_lower_bounds: BoolArray
    active_upper_bounds: BoolArray
    linear_program: LinearProgrammingResult | None
    gradient_evaluations: int
    jacobian_evaluations: int


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstrainedOptimizationResult(OptimizationResult):
    """Result of a constrained method, with the residuals of the returned design.

    When the evaluation budget denies a callback batch, a constrained method returns
    MAX_EVALUATIONS instead of raising ``EvaluationBudgetExceededError``. A denied initial
    objective batch leaves no evaluated design: the result holds the initial design with a NaN
    objective. A later denial keeps the last accepted design with its objective, residuals,
    history, and counts. A denial inside the final stationarity check changes a CONVERGED claim
    to MAX_EVALUATIONS, because an unverified claim is not convergence evidence.
    :mod:`designoptpy.point.methods.constrained` gives the order of the initial batches.

    Attributes
    ----------
    final_constraints : ConstraintValues | None
        Residuals of ``point``, one row: the constraint witness that the final check reads.
        None when the evaluation budget denied the residual batch of ``point``. A NaN
        ``objective_value`` then means that no design was evaluated. A finite
        ``objective_value`` means that the objective of ``point`` was observed but its residual
        batch was denied: at the initial evaluation of SLP, SQP, and MMA, or at the deferred
        witness query of Nelder-Mead (``NelderMeadOptions.defer_constraint_witness``).
    stationarity_evidence : StationarityEvidence | None
        Evidence at the returned design for SLP, SQP, MMA, feasible directions, gradient
        projection and the penalty and barrier methods. None after best-feasible selection.
        Also None when the check did not run (no CONVERGED claim, an infeasible
        design, ``stationarity=None`` in the solver options, or a method without the check,
        such as the augmented Lagrangian) or did not complete (a budget denial). With every
        coordinate fixed, a CONVERGED claim carries trivial evidence without any evaluation:
        stationary, zero direction, and the threshold ``tolerance``.
    """

    final_constraints: ConstraintValues | None
    stationarity_evidence: StationarityEvidence | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InfeasibilityCandidate(ImmutableArrayRecord):
    """One multiplier candidate of the simplex infeasibility proof, with its verdict.

    When Phase I ends at an optimum with a positive sum of artificial variables, the simplex
    builds up to two candidates from the Phase I dual. The verifier combines the supplied rows,
    weighted by the multipliers, into one row ``g @ x <= R``. It proves infeasibility when the
    smallest value of ``g @ x`` over the box exceeds R; the excess is the contradiction. The
    record holds the tested multipliers, so ``contradiction`` and ``stationarity_residual`` can
    be recomputed from them alone. The plain candidate holds its multipliers divided by the
    smallest significant magnitude and rounded to a short binary grid, so its contradiction is in
    those rescaled units. The margin candidate holds unrounded multipliers in supplied row
    units.

    Attributes
    ----------
    separation : float
        ``r @ w`` of the scaled Phase I rows r and the unrounded Phase I dual w, in internal
        tableau units. The verifier runs only when it exceeds the simplex tolerance.
    inequality_multipliers : FloatArray
        Nonnegative multipliers of the supplied inequality rows, shape (n_inequalities,). The
        rows of finite upper bounds get no multiplier, because bound rows cannot strengthen the
        proof.
    equality_multipliers : FloatArray
        Signed multipliers of the supplied equality rows, shape (n_equalities,).
    contradiction : float | None
        Positive verified contradiction ``min(g @ x) - R`` of these multipliers. None when the
        proof failed or did not run (separation at or below the tolerance).
    stationarity_residual : float | None
        Largest ``|g_j| / sum_i |A_ij| |y_i|`` over the coordinates without a finite bound in the
        descending direction of the rounded coefficient ``g_j`` (``g_j > 0`` with
        ``lower_j = -inf``, or ``g_j < 0`` with ``upper_j = +inf``); zero when no such coordinate
        exists. A verified proof has zero, unless rounding leaves a coefficient of exact sign
        zero slightly nonzero. A positive value shows how far a free coordinate was from
        cancelling. None when it was not computed: the separation test, an unsafe product,
        or a nonfinite combined row stopped the verifier first.
    """

    separation: float
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    contradiction: float | None
    stationarity_residual: float | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InfeasibilityCertificate(ImmutableArrayRecord):
    """Verified multipliers that prove a linear program infeasible.

    The weighted sum of the supplied rows gives ``g @ x <= R`` for every point that meets the
    rows. The smallest value of ``g @ x`` over the box exceeds R by ``contradiction``, so no
    point of the box meets every row. Exact coefficient signs and compensated sums make the
    proof hold despite rounding.

    Attributes
    ----------
    inequality_multipliers : FloatArray
        Verified nonnegative multipliers of the supplied inequality rows, shape (n_inequalities,).
    equality_multipliers : FloatArray
        Verified signed multipliers of the supplied equality rows, shape (n_equalities,).
    contradiction : float
        Positive excess ``min(g @ x) - R`` in the units of these multipliers.
    """

    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    contradiction: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimplexDualCertificate(ImmutableArrayRecord):
    """Dual-certificate evidence of an optimal-looking simplex tableau.

    The simplex runs this check at the end of Phase II, after its primal-feasibility and
    reduced-cost checks pass. It solves for one multiplier w per tableau row from the final
    basis, corrects the inequality signs, and forms the residual costs ``d = c - w @ M`` of the
    design columns. The dual objective ``r @ w + sum(d_j * limit_j)`` over the negative residual
    costs is a lower bound on every feasible objective. The candidate is certified when
    ``|gap| <= tolerance * max(1, |primal|, |dual|)``.

    All values are in internal tableau units: the cost is divided by its largest magnitude, the
    coordinates are scaled by their bound widths and shifted by their lower bounds, and the
    objective constant is left out. ``LinearProgrammingResult.dual_lower_bound`` holds the same
    bound in caller units.

    Attributes
    ----------
    primal_objective : float | None
        Normalized cost of the candidate in shifted coordinates. None when the check stopped
        before the gap (nonfinite evidence or an unbounded descent term).
    dual_objective : float | None
        Dual lower bound in the same units; None as for ``primal_objective``.
    gap : float | None
        ``primal_objective - dual_objective``; None as for ``primal_objective``.
    multipliers : FloatArray
        Sign-corrected multiplier per tableau row before the artificial-basis cleanup: the
        inequality rows (supplied rows, then rows of finite upper bounds and of free-coordinate
        upper bounds), then the equality rows.
    residual_costs : FloatArray
        Residual cost per tableau design column, shape (n_tableau_design_columns,). With free
        coordinates, the split parts follow the design columns.
    coordinate_limits : FloatArray
        Row-implied movement limit per tableau design column, shape
        (n_tableau_design_columns,); +inf without a limit.
    certified : bool
        True when the gap passed.
    """

    primal_objective: float | None
    dual_objective: float | None
    gap: float | None
    multipliers: FloatArray
    residual_costs: FloatArray
    coordinate_limits: FloatArray
    certified: bool


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimplexBasis(ImmutableArrayRecord):
    """Basic columns and nonbasic bound choices for a simplex warm start.

    The columns use the supplied design coordinates. Each row has a slack column.
    Inequality slacks are nonnegative. Equality slacks are fixed at zero so that
    a redundant equality can keep its own basic column.

    Attributes
    ----------
    columns : IntArray
        One distinct basic column per tableau row, shape (m,). Indices start at zero.
        The n design columns come first, then the inequality and equality slacks.
    at_upper : BoolArray
        Shape (n,). True selects the upper bound of a nonbasic design variable.
        False selects the lower bound, or zero when that bound is infinite.
        Basic variables have False entries.
    inequality_count : int
        Number of inequality rows, from zero to m.

    Raises
    ------
    TypeError, ValueError
        A column, bound choice or row count is invalid.
    """

    columns: IntArray
    at_upper: BoolArray
    inequality_count: int

    def __post_init__(self) -> None:
        """Check column indices and distinguish basic variables from bound choices."""
        columns = np.asarray(self.columns)
        upper = np.asarray(self.at_upper)
        validate_integer(self.inequality_count, "inequality_count", minimum=0)
        if self.inequality_count > columns.size:
            raise ValueError("inequality_count exceeds the number of basic columns.")
        if upper.ndim != 1 or upper.dtype.kind != "b" or not upper.size:
            raise ValueError("at_upper must be a nonempty vector of booleans.")
        if (
            columns.ndim != 1
            or columns.dtype.kind not in "iu"
            or np.any(columns < 0)
            or np.any(columns >= columns.size + upper.size)
            or np.unique(columns).size != columns.size
        ):
            raise ValueError("columns must contain distinct integer indices in range.")
        if np.any(upper[columns[columns < upper.size]]):
            raise ValueError("at_upper must be False for basic columns.")
        object.__setattr__(self, "columns", columns.astype(np.int64, copy=False))
        object.__setattr__(self, "at_upper", upper)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LinearProgrammingResult(OptimizationResult):
    """Result of a linear program, with slacks, phase statuses, and verification evidence.

    All linear program solvers use the same slack layout. HiGHS returns no pivot trace or
    certificate. Phase I of simplex seeks a feasible basis. Phase II minimizes the objective.

    The multipliers satisfy ``linear + A.T @ inequality_multipliers + E.T @
    equality_multipliers - mu_lower + mu_upper = 0`` with nonnegative inequality multipliers,
    where ``mu_lower`` and ``mu_upper`` are the multipliers of the active bounds, which the
    result does not report. They cover the supplied rows only, unlike
    ``QuadraticProgrammingResult.inequality_multipliers``, which appends the bound rows.

    Attributes
    ----------
    slack_values : FloatArray
        Remaining allowance of each row and bound at ``point``, shape
        ``(n_inequalities + 2 * n_variables,)``: ``b - A @ x`` per inequality row, then
        ``x - lower`` and ``upper - x`` per variable. A nonnegative entry means that the row or
        bound holds. An infinite bound gives an infinite entry.
    phase_one_status, phase_two_status : OptimizationStatus | None
        Termination of Phase I and of Phase II. None when the solver skipped that phase (Phase
        I when no artificial variable is needed), did not reach it (Phase II after a Phase I or
        cleanup that did not end at a feasible basis), or reports no separate phase result
        (HiGHS and the interior-point method).
    inequality_multipliers : FloatArray | None
        Caller-unit multipliers of the supplied inequality rows, shape (n_inequalities,), from
        the dual certificate. None when the dual certificate did not run, a multiplier of the
        certificate is not finite, or one of these caller-unit multipliers is outside the
        float64 range.
    equality_multipliers : FloatArray | None
        Caller-unit multipliers of the supplied equality rows, shape (n_equalities,); None as
        for ``inequality_multipliers``, with the test applied to these rows.
    dual_lower_bound : float | None
        Lower bound on every feasible objective in caller units, constant included. None when
        the dual certificate did not run or its dual objective is not finite.
    duality_gap : float | None
        ``objective_value - dual_lower_bound``; None with ``dual_lower_bound``.
    dual_certificate : SimplexDualCertificate | None
        Simplex evidence in internal units, including failed checks. Only simplex runs this
        check, after a Phase II tableau passes the primal and reduced-cost checks.
    unbounded_ray : FloatArray | None
        Recession direction in supplied coordinates, shape (n_variables,), that passed the check
        on the supplied model. Present only for status UNBOUNDED.
    infeasibility_certificate : InfeasibilityCertificate | None
        Separating multipliers verified by simplex or the interior-point method.
        Only available for INFEASIBLE. Two routes report INFEASIBLE without a certificate:
        :func:`~designoptpy.point.solve_linear_highs` maps the HiGHS status, and
        :func:`~designoptpy.point.optimization_linear_programming` rejects the returned design
        by its callback check.
    dual_infeasibility_ray : FloatArray | None
        Verified improving direction in supplied coordinates, shape (n_variables,),
        when the solver has no verified feasible point.
    primal_residual : float | None
        Infinity norm of the primal residual in caller units, when available.
    dual_residual : float | None
        Infinity norm of the dual residual in caller units, when available.
    infeasibility_candidates : tuple[InfeasibilityCandidate, ...]
        Phase I multiplier candidates in the order the solver built them, zero to two entries.
        Empty unless Phase I ended at an optimum with a positive sum of artificial variables.
        The simplex certificate uses the multipliers and contradiction of the last candidate.
    basis : SimplexBasis | None
        Reusable basis of a simplex optimum, when available. Independent of history retention.
    tableau : FloatArray | None
        Final constraint rows in supplied units, shape (m, n + m + 1).
        For the column order in :class:`SimplexBasis`, let M be the supplied rows
        with an identity matrix appended. The tableau is the solution of
        ``M[:, basis.columns] @ tableau = [M, rhs]``. The last column still includes
        contributions from nonbasic variables at nonzero bounds. None when the basis
        or the numerical solve is unavailable, or tableau retention is off.
    """

    slack_values: FloatArray
    phase_one_status: OptimizationStatus | None = None
    phase_two_status: OptimizationStatus | None = None
    inequality_multipliers: FloatArray | None = None
    equality_multipliers: FloatArray | None = None
    dual_lower_bound: float | None = None
    duality_gap: float | None = None
    dual_certificate: SimplexDualCertificate | None = None
    unbounded_ray: FloatArray | None = None
    infeasibility_certificate: InfeasibilityCertificate | None = None
    dual_infeasibility_ray: FloatArray | None = None
    primal_residual: float | None = None
    dual_residual: float | None = None
    infeasibility_candidates: tuple[InfeasibilityCandidate, ...] = ()
    basis: SimplexBasis | None = None
    tableau: FloatArray | None = None


# The Bayesian and sampling results live here, not in their method modules, so the accounting
# boundary can check results against them without an import cycle.
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BayesianOptimizationResult(OptimizationResult):
    """Result of Bayesian optimization: the observations, the returned one, and the surrogates.

    A surrogate is a model fitted to the observations; here it is a Gaussian process. ``success``
    and :attr:`converged` require a feasible OBJECTIVE_THRESHOLD result. The observation arrays
    and ``initial_points`` do not depend on history thinning. ``selected_observation_index``
    identifies the returned observation; equal coordinates do not, because repeated observations
    of a noisy model differ.

    Attributes
    ----------
    evaluated_points : FloatArray
        Every evaluated design in evaluation order, shape (n_evaluated, n_variables): the
        initial designs in the order of ``initial_points``, then the acquired designs, and a
        fresh final observation last.
    evaluated_objectives : FloatArray
        Objective value of each row of ``evaluated_points``. A mapped workflow keeps the finite
        placeholder objective of a rejected observation here as raw solver evidence.
    evaluated_constraints : ConstraintValues
        Residuals of each row of ``evaluated_points``.
    selected_observation_index : int | None
        Row of the returned design, objective, and residuals. With status REJECTED_DESIGN,
        ``objective_value`` is positive infinity instead of the finite placeholder of this row,
        because a rejected design has no objective value; the index and ``point`` still identify
        the observation. None when no observation exists because the budget denied the initial
        batch; the result then holds the first planned design, a NaN objective, and empty
        observation arrays.
    surrogate : object | None
        Objective surrogate fitted to the newest ``max_training_samples`` observations, without
        a fresh final observation. The solver stores a ``GaussianProcess``; plots need only its
        ``predict`` method. None when the run kept no model (``retain_surrogates=False``),
        fitted none, or ended after a denied refit: the model-fit budget had no fit left after
        the last batch, so no model describes all observations. The loop then stops with
        MAX_MODEL_FITS, or with STOPPED when ``stop_callback`` requests a stop at that last
        record. A fresh final observation (``reevaluate_final_candidate``) can still change the
        status, so the status does not identify a denied refit. The earlier models stay in
        ``initial_surrogate`` and in the earlier history records.
    initial_surrogate : object | None
        Objective surrogate fitted to the initial design of experiments, before the first
        acquisition; None when the run kept no model.
    initial_points : FloatArray | None
        Initial design-of-experiments points, shape (n_initial, n_variables), in evaluation
        order. With ``allow_repeated_evaluations=False`` the solver removes exact repeats with
        ``numpy.unique``, which also sorts the rows lexicographically. None when the budget
        denied the initial batch.
    useful_completion : bool
        True when the run returned a finite feasible incumbent at OBJECTIVE_THRESHOLD,
        MAX_ITERATIONS, NO_FEASIBLE_STEP (no new design), or FINAL_OBJECTIVE_THRESHOLD_FAILED.
        It can be True when ``success`` is False.
    objective_threshold : float
        Objective target that certifies success. A mapped workflow withdraws the success when
        its final qualification of the selected observation fails.
    constraint_tolerance : float | None
        Tolerance that replaces every source tolerance; None keeps the source tolerances.
    training_sample_count : int | None
        Observations used by the last objective fit; None when the run fitted no model. After a
        denied refit, this count belongs to the model before the last batch, which
        ``surrogate`` does not hold.
    final_reevaluated : bool | None
        None when no fresh final observation was requested. True when the returned observation
        is the fresh final observation, the last row. False when the budget denied it; the
        accounting boundary then reports ``feasible=None``.
    model_fits : int
        Model fits of the run: one call of the built-in fit or of ``model_trainer`` for one
        response column (the objective or one constraint column).
    acquisition_rows : int
        Granted acquisition rows: the designs at which the solver evaluated its search score
        (the negative acquisition passed to the optimizer, the analytic value-and-gradient call,
        and the candidate scoring). With modeled feasibility, the probability of feasibility at
        the same design belongs to the same row.
    """

    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    evaluated_constraints: ConstraintValues
    selected_observation_index: int | None
    surrogate: object | None
    initial_surrogate: object | None = None
    initial_points: FloatArray | None = None
    useful_completion: bool = False
    objective_threshold: float = -np.inf
    constraint_tolerance: float | None = None
    training_sample_count: int | None = None
    final_reevaluated: bool | None = None
    model_fits: int = 0
    acquisition_rows: int = 0

    def __post_init__(self) -> None:
        """Check that ``selected_observation_index`` identifies the returned observation.

        The match is exact, not approximate, so repeated noisy observations stay distinct. With
        REJECTED_DESIGN the objective must be positive infinity instead of the row value.

        Raises
        ------
        TypeError
            ``selected_observation_index`` is not an integer or None.
        ValueError
            The index names no row whose design and objective match ``point`` and
            ``objective_value``, or it is None with observations or a non-NaN objective.
        """
        # slots=True replaces the class object, so zero-argument super() is unreliable.
        OptimizationResult.__post_init__(self)
        if self.selected_observation_index is None:
            if len(self.evaluated_points) or not np.isnan(self.objective_value):
                raise ValueError(
                    "a result without a selected observation must have no observation and a NaN "
                    "objective."
                )
            return
        index = validate_integer(
            self.selected_observation_index, "selected_observation_index", minimum=0
        )
        if (
            index >= len(self.evaluated_points)
            or index >= len(self.evaluated_objectives)
            or index >= self.evaluated_constraints.sample_count
        ):
            raise ValueError("selected_observation_index must identify an existing observation.")
        objective_matches = (
            self.objective_value == np.inf
            if self.status is OptimizationStatus.REJECTED_DESIGN
            else self.objective_value == self.evaluated_objectives[index]
        )
        if not np.array_equal(self.point, self.evaluated_points[index]) or not objective_matches:
            raise ValueError("selected_observation_index must match the returned observation.")

    @property
    def selected_constraints(self) -> ConstraintValues:
        """Residuals of the selected observation, one row, with their source tolerances.

        Zero rows when no observation exists. Reading it calls no callback, so it describes the
        same observation as ``objective_value``.
        """
        return _observation_constraints(self.evaluated_constraints, self.selected_observation_index)

    @property
    def converged(self) -> bool:
        """True only when ``success`` is True and ``status`` is OBJECTIVE_THRESHOLD."""
        return self.success and self.status is OptimizationStatus.OBJECTIVE_THRESHOLD


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SamplingResult(OptimizationResult):
    """Result of direct sampling: the selected observation and, optionally, every sample.

    The returned design is one evaluated row, so ``selected_observation_index`` identifies its
    complete observation: design, objective, and residuals. The accounting boundary qualifies
    the design from ``selected_constraints`` and spends no extra row. With
    ``SamplingOptions.retain_populations=False`` the three evaluated arrays are None; the result
    still keeps the selected observation, ``initial_point`` (the first observation), the counts,
    the status, and the history of the best design after each batch. Zero rows mean that no row
    was evaluated: ``max_evaluations`` is 0, or the budget denied the first batch.

    Attributes
    ----------
    evaluated_points : FloatArray | None
        Processed designs in processing order, shape (n_evaluated, n_variables), including the
        last completed batch before a threshold, callback, or budget stop. None when not kept.
    evaluated_objectives : FloatArray | None
        Merit of each processed design, shape (n_evaluated,). None when not kept.
    evaluated_constraints : ConstraintValues | None
        Residuals of each processed design. None when not kept.
    selected_constraints : ConstraintValues
        Residuals of the selected observation, one row, with the source tolerances; zero rows
        when no observation exists. Always set; reading it calls no callback.
    selected_observation_index : int | None
        Position of the selected observation in processing order; it indexes the evaluated
        arrays when they are kept. None when no observation exists; the result then holds a
        placeholder design with a NaN objective (see :func:`sampling_optimization`). A mapped
        workflow can replace ``objective_value`` after its final qualification, for example
        with positive infinity for a rejected design; the index still identifies the sampling
        observation.
    """

    evaluated_points: FloatArray | None
    evaluated_objectives: FloatArray | None
    evaluated_constraints: ConstraintValues | None
    selected_constraints: ConstraintValues
    selected_observation_index: int | None

    def __post_init__(self) -> None:
        """Check that the evaluated arrays and the selected observation agree.

        Raises
        ------
        TypeError
            ``selected_observation_index`` is not an integer or None.
        ValueError
            Only some evaluated arrays are None; the index names no evaluated row; the index is
            None with evaluated rows; or ``selected_constraints`` does not hold one row with an
            index and zero rows without one.
        """
        # slots=True replaces the class object, so zero-argument super() is unreliable.
        OptimizationResult.__post_init__(self)
        arrays = (self.evaluated_points, self.evaluated_objectives, self.evaluated_constraints)
        retained = [value is not None for value in arrays]
        if any(retained) and not all(retained):
            raise ValueError(
                "evaluated_points, evaluated_objectives, and evaluated_constraints must all be "
                "retained or all be None."
            )
        expected_rows = 0 if self.selected_observation_index is None else 1
        if self.selected_constraints.sample_count != expected_rows:
            raise ValueError(
                "selected_constraints must hold one row with a selected index and zero rows "
                "without one."
            )
        if self.selected_observation_index is None:
            if self.evaluated_points is not None and len(self.evaluated_points):
                raise ValueError("a sampling result with evaluated rows needs a selected index.")
            return
        index = validate_integer(
            self.selected_observation_index, "selected_observation_index", minimum=0
        )
        if (
            self.evaluated_points is not None
            and self.evaluated_objectives is not None
            and self.evaluated_constraints is not None
            and (
                index >= len(self.evaluated_points)
                or index >= len(self.evaluated_objectives)
                or index >= self.evaluated_constraints.sample_count
            )
        ):
            raise ValueError("selected_observation_index must identify an evaluated row.")


def _observation_constraints(constraints: ConstraintValues, index: int | None) -> ConstraintValues:
    """Return row ``index`` of ``constraints`` with its tolerances, or ``constraints`` for None."""
    if index is None:
        return constraints
    return ConstraintValues(
        constraints.inequality[index : index + 1],
        constraints.equality[index : index + 1],
        inequality_tolerance=constraints.inequality_tolerance,
        equality_tolerance=constraints.equality_tolerance,
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ParetoIteration(ImmutableArrayRecord):
    """One generation of Pareto search: offspring, survivors, and the archive.

    Each retained record also keeps the offspring arrays; ``history_stride`` and
    ``history_limit`` thin them with the other fields.

    Attributes
    ----------
    iteration : int
        Completed generation number.
    offspring : FloatArray
        Children evaluated in this generation after variation and projection, in generation
        order, shape (n_offspring, n_variables).
    offspring_objectives : FloatArray
        Raw objective rows of ``offspring``, shape (n_offspring, n_objectives). Under
        ``skip_infeasible_objectives`` a skipped row is NaN, and the width is zero while the run
        has evaluated no feasible design.
    front_change : float
        How far the archive objective set moved in this generation, in raw objective units: the
        Hausdorff distance between the archive objective rows before and after (the larger of
        the two largest nearest-neighbor Euclidean distances), independent of row order. 0.0 for
        an unchanged archive. Positive infinity after a change of archive size or from an empty
        archive, because a new or removed tradeoff is not a small movement.
    stall_iterations : int
        Successive generations up to this one with ``front_change <= front_tolerance``; 0 when
        this generation moved the archive more. The stall test of :func:`pareto_search` reads
        this value and ``front_change``.
    population : FloatArray
        Survivors of environmental selection (the choice among the combined parents and
        offspring), shape (n_population, n_variables).
    population_objectives : FloatArray
        Raw objective rows of ``population``.
    population_violations : FloatArray
        Summed constraint violation of each survivor (``ConstraintValues.total_violation``),
        the measure that ranks infeasible members.
    nondominated : BoolArray
        Mask of the feasible nondominated survivors (see nondominated in the module docstring).
    pareto_designs : FloatArray
        Archive after this generation, shape (n_archive, n_variables).
    pareto_objectives : FloatArray
        Objective rows of ``pareto_designs``, shape (n_archive, n_objectives).
    hypervolume : float | None
        Hypervolume of the archive up to the reference point of the hypervolume target. None
        without a target, or when the value exceeds the float64 range.
    niche_indices : IntArray | None
        Zero-based reference direction index per survivor, in population order.
        None without reference directions, when complete fronts fill the population exactly,
        or the split front is infeasible. Infeasible rows never enter a niche.
    niche_distances : FloatArray | None
        Perpendicular distance to each survivor's line in the normalized objective
        space used for selection. None when ``niche_indices`` is None.
    niche_selection_count : int
        Number of rows added by niching, zero without a niche selection. These rows
        come last in selection order. Count each index in the preceding rows for
        the initial occupancy, or in all rows for the final occupancy.
    preference_ranks : IntArray | None
        Best one-based distance rank over the aspiration points before clearing,
        in survivor order. Each rank compares members of one feasible front in
        the combined population. Zero for infeasible members. None without aspiration points.
    cleared : BoolArray | None
        True for a survivor given lower priority by epsilon clearing in its front.
        False for infeasible members. None without aspiration points.
    geometry_exponent : float | None
        Positive exponent fitted to the first feasible front of parents and offspring.
        None without adaptive geometry or when the fit is unavailable and selection uses 1.
    survival_scores : FloatArray | None
        Adaptive geometry score per survivor, in population order. Higher scores have
        priority within a front. The first front uses diversity divided by proximity.
        Protected extremes and ideal points receive the largest finite float as a priority
        marker. Later feasible fronts use inverse proximity. Infeasible designs use the
        negative total violation. None without adaptive geometry.
    """

    iteration: int
    offspring: FloatArray
    offspring_objectives: FloatArray
    front_change: float
    stall_iterations: int
    population: FloatArray
    population_objectives: FloatArray
    population_violations: FloatArray
    nondominated: BoolArray
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    hypervolume: float | None = None
    niche_indices: IntArray | None = None
    niche_distances: FloatArray | None = None
    niche_selection_count: int = 0
    preference_ranks: IntArray | None = None
    cleared: BoolArray | None = None
    geometry_exponent: float | None = None
    survival_scores: FloatArray | None = None


class ParetoStopCallback(Protocol):
    """Caller's early-stop rule for Pareto search, with the timing of :class:`StopCallback`.

    It is called once per completed generation, before the stall test. The record holds
    ``front_change`` and ``stall_iterations``, so a custom rule can use or extend that test.
    """

    def __call__(self, iteration: ParetoIteration, /) -> bool:
        """Return True to stop after this generation.

        Parameters
        ----------
        iteration : ParetoIteration
            The completed generation.

        Returns
        -------
        bool
            True stops the run with STOPPED; False continues.
        """

        ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultiobjectiveOptimizationResult(ImmutableArrayRecord):
    """Result of a multiobjective solver: the archive of feasible nondominated designs.

    Several objectives define no single best design, so the result returns the whole archive.
    The module docstring defines nondominated and archive.
    The fields shared with :class:`OptimizationResult` have the same meaning there, except as
    stated below.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem of the solve.
    pareto_designs : FloatArray
        Archive designs, shape (n_archive, n_variables).
    pareto_objectives : FloatArray
        Objective rows of ``pareto_designs``, shape (n_archive, n_objectives).
    status : OptimizationStatus
        Status after the final archive check.
    solver_status : OptimizationStatus | None
        Termination of the search loop. The final archive check does not change it. It equals
        ``status`` except in these cases:

        - The evaluation budget denied the final archive check. Then ``status`` is
          MAX_EVALUATIONS and ``qualification_available`` is False.
        - The final archive check removed every row (``status`` INFEASIBLE), or left a
          hypervolume below the reached target (``status`` FINAL_OBJECTIVE_THRESHOLD_FAILED).
        - The mapped Pareto workflow failed the final qualification of an archive row, or the
          hypervolume of its fresh observation missed the target. Then ``status`` is
          REJECTED_DESIGN, FINAL_FEASIBILITY_FAILED, or FINAL_OBJECTIVE_THRESHOLD_FAILED. Only
          the first two make ``feasible`` False.

        Construction fills an omitted value with ``status``.
    success : bool
        Whether the method met its success criterion.
    message : str
        Termination explanation for a person.
    n_iterations : int
        Completed generations, also those that history thinning dropped.
    counts : EvaluationCounts
        Work done by the solver call.
    final_population : FloatArray
        Population rows after the last update.
    final_population_objectives : FloatArray
        Objective rows of ``final_population``. Zero columns when the budget denied the initial
        population.
    final_population_constraints : ConstraintValues | None
        Residuals of ``final_population``. None when the budget denied the initial population.
    qualification_available : bool
        Whether the final check qualified the archive. False when the budget denied that check
        or the initial population. :attr:`feasible` is then None, unless a failed mapped final
        qualification makes it False.
    initial_feasible_design : FloatArray
        Starting design after the optional feasible-start recovery. Recovery does not certify
        it; read ``feasibility_result``.
    history : tuple[ParetoIteration, ...]
        Retained generation records, in order.
    objective_log, constraint_log : ObjectiveLog | ConstraintLog | None
        Exact callback call history that a workflow wrapper kept; None without logging.
    constraint_violation_feasible : float | None
        Recovery objective at the recovered start: the positive nonlinear inequality residuals
        plus ``FeasibleStartOptions.equality_residual_weight`` times the squared nonlinear
        equality residuals. None when no recovery ran. It describes the start, not the archive.
    constraint_violation : float | None
        Largest raw excess (tolerance zero) over the archive rows: positive inequality and
        absolute equality residuals of the final check, and the bound and integer excess. Every
        returned row passed that check, so with one shared tolerance ``t`` the value is at most
        ``t``. None for an empty archive or when the budget denied the final check.
    feasibility_result, feasibility_options : OptimizationResult | FeasibleStartOptions | None
        Result and options of the feasible-start recovery, as in :class:`OptimizationResult`.
    elapsed_seconds : float | None
        Wall-clock time of the solver call in seconds, at least 0, measured by the accounting
        boundary with ``time.perf_counter``. None when the route did not measure it.
    initial_rng_state : Mapping[str, Any] | None
        RNG state of the Pareto search before its first random draw, with the replay rule of
        :class:`OptimizationResult`. A recovery ``feasibility_result`` records its own state.
    final_hypervolume : float | None
        Hypervolume of the archive after the final check, up to
        ``hypervolume_reference_point``. None without a hypervolume target, when the final check
        was unavailable, or when the value exceeds the float64 range.
    hypervolume_reference_point : FloatArray | None
        Reference point of the hypervolume target, one value per objective. None without a
        target.
    objective_threshold : float | None
        Hypervolume target of the run. None without a target.
    """

    problem: OptimizationProblem
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    status: OptimizationStatus
    solver_status: OptimizationStatus | None = None
    success: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    final_population: FloatArray
    final_population_objectives: FloatArray
    final_population_constraints: ConstraintValues | None
    qualification_available: bool = True
    initial_feasible_design: FloatArray = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    history: tuple[ParetoIteration, ...] = field(default_factory=tuple)
    objective_log: ObjectiveLog | None = None
    constraint_log: ConstraintLog | None = None
    constraint_violation_feasible: float | None = None
    constraint_violation: float | None = None
    feasibility_result: OptimizationResult | None = None
    feasibility_options: FeasibleStartOptions | None = None
    elapsed_seconds: float | None = None
    initial_rng_state: Mapping[str, Any] | None = None
    final_hypervolume: float | None = None
    hypervolume_reference_point: FloatArray | None = None
    objective_threshold: float | None = None

    def __post_init__(self) -> None:
        """Fill an omitted ``solver_status`` with ``status``, then freeze the fields."""
        if self.solver_status is None:
            object.__setattr__(self, "solver_status", self.status)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def budget_exhausted(self) -> bool:
        """True when the iteration or evaluation budget stopped the run."""
        return self.status in (
            OptimizationStatus.MAX_ITERATIONS,
            OptimizationStatus.MAX_EVALUATIONS,
        )

    @property
    def converged(self) -> bool:
        """True for CONVERGED, and for OBJECTIVE_THRESHOLD with ``success``.

        Pareto search reports CONVERGED when the archive stopped changing (the archive stall).
        That test proves neither a complete front nor Pareto stationarity. An archive can hold
        useful feasible designs after a budget stop without convergence.
        """
        return self.status is OptimizationStatus.CONVERGED or (
            self.status is OptimizationStatus.OBJECTIVE_THRESHOLD and self.success
        )

    @property
    def feasible(self) -> bool | None:
        """Whether the result returned a nonempty archive that passed the final check.

        True when the archive has at least one row and the final check qualified it. False for
        an empty archive, and for REJECTED_DESIGN or FINAL_FEASIBILITY_FAILED. The mapped Pareto
        workflow sets those statuses when the model observation of an archive row fails its
        final check; that model evidence overrides the archive check of the solver and an
        unavailable verdict. None when ``qualification_available`` is False.
        """
        if self.status in (
            OptimizationStatus.REJECTED_DESIGN,
            OptimizationStatus.FINAL_FEASIBILITY_FAILED,
        ):
            return False
        if not self.qualification_available:
            return None
        return bool(self.pareto_designs.shape[0])
