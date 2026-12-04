# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Store solver outputs, callback counts, and iteration records in read-only result objects.

The records retain method-specific design transitions and termination evidence for later
inspection. They separate completed work from retained history, so discarding records does not
change reported work.
``EvaluationBudgetExceededError`` carries the same kind of evidence when an evaluation budget stops
a run before a result exists.

Read-only records prevent field reassignment and retain independent numerical array copies.
These copies preserve recorded results when callers later change their input arrays. The protected
fields and numerical copies are immutable snapshots. Supported nested containers are copied
recursively; unsupported objects can remain shared.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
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
    from designoptpy.point.options import FeasibleStartOptions


class _NumberedIteration(Protocol):
    """Read-only iteration number required by history retention.

    The protocol exposes an iteration number for retention decisions.
    The history filter needs this value without depending on a concrete record class. Requiring
    the named property instead of class inheritance is structural typing, expressed by a Protocol.
    """

    @property
    def iteration(self) -> int:
        """Return the completed iteration number.

        The property is the completed iteration identifier.
        Sparse history uses the identifier to distinguish retained records from skipped work.

        No explicit inputs. The implementing record supplies its completed iteration number.

        Returns
        -------
        int
            Completed iteration identifier, independent of history retention stride.
        """
        ...


def _retain_history[T: _NumberedIteration](
    history: list[T], stride: int, limit: int | None = None
) -> None:
    """Retain the first, stride-aligned, and latest appended iteration records.

    The function keeps the first, stride-aligned, and newest record before it applies the optional
    latest-record cap. Completed iteration counts remain with the caller, so thinning history does
    not erase work.

    Parameters
    ----------
    history : list
        Modifiable retained history after appending its newest record.
    stride : int
        Validated positive iteration spacing. The first and latest records
        are retained regardless of this spacing before applying the optional cap.
    limit : int | None
        Optional nonnegative cap retaining the latest selected records. Zero
        clears retained history; callers separately track completed work.

    Returns
    -------
    None
        The function changes ``history`` in place. It removes the previous record unless that
        record is the first one or is stride-aligned. It then applies the latest-record cap. It
        never changes iteration identifiers.
    """
    if len(history) > 1 and history[-2].iteration != 1 and history[-2].iteration % stride:
        del history[-2]
    if limit is not None and len(history) > limit:
        del history[: len(history) - limit]


class OptimizationStatus(StrEnum):
    """Normalized solver termination states and the returned-design selection state.

    The members name convergence, budget, infeasibility, unboundedness, numerical, and
    requested-stop outcomes. A stopping condition and a convergence certificate are distinct
    result states.

    - CONVERGED and OPTIMAL state that the convergence criterion of the method, or the
      optimality certificate of a linear or quadratic program, holds at the returned design.
      They prove neither a global minimum nor, for a stall-type test, stationarity.
    - OBJECTIVE_THRESHOLD states that a feasible design reached the requested objective
      threshold, or a Pareto archive reached its hypervolume target.
    - MAX_ITERATIONS and MAX_EVALUATIONS state that an iteration limit or the callback-row
      budget ended the run. ``budget_exhausted`` is then True. A budget stop is never a success.
    - INFEASIBLE states that the run returned no feasible design. Only the linear and quadratic
      program solvers certify mathematical infeasibility. The other solvers report it, for
      example, when their convergence test passed at an infeasible design.
    - UNBOUNDED states that the objective decreases without bound.
    - NO_FEASIBLE_STEP states that the method found no acceptable step before its stationarity
      test passed. It does not prove that the nonlinear problem is infeasible.
    - NO_REPRESENTABLE_PROGRESS states that an accepted step could not change the design in
      float64 arithmetic.
    - NUMERICAL_ERROR states that a numerical operation failed, for example the step
      subproblem of SQP or MMA.
    - STALLED states that a progress stop rule fired, for example a small objective change, but
      the stationarity check at the returned design failed. The method separates this stop rule
      from its convergence test. A stalled design is not certified.
    - BEST_FEASIBLE_SELECTED states that best-feasible selection returned an earlier design
      instead of the final solver design. That earlier design is not a convergence certificate.
      The result field ``solver_status`` then keeps the termination of the solver run.
    - EVALUATIONS_COMPLETED states that a sampling sweep processed every supplied point. The
      sweep used fewer points than its evaluation cap and did not reach its objective threshold.
      It is not a budget stop.
    - NO_FINITE_CANDIDATE states that no population member had a finite objective, so selection
      could not continue. An example is a barrier that rejected every member. The returned
      incumbent can still hold a finite value that an earlier generation found.
    - FINAL_OBJECTIVE_THRESHOLD_FAILED states that a fresh final observation withdrew an earlier
      threshold success.
    - STOPPED states that the caller's ``stop_callback`` returned true after a completed
      iteration. The request takes priority over the solver's own stop tests of that iteration.
      Therefore STOPPED is not a success, even when a convergence test or an objective threshold
      passed there. The SciPy adapters also report STOPPED for a backend termination code that
      has no other name.

    - MAX_MODEL_FITS states that the model-fit budget of a surrogate-based solver denied a model
      fit (``BayesianOptions.max_model_fits``).
    - MAX_ACQUISITION_ROWS states that the acquisition-row budget of a surrogate-based solver
      denied an acquisition request (``BayesianOptions.max_acquisition_rows``).

    A work budget of the surrogate stopped the run in both cases; it is not a convergence or
    budget success. Both budgets are independent of the evaluation budget, which MAX_EVALUATIONS
    reports.

    EVALUATIONS_COMPLETED, NO_FINITE_CANDIDATE, FINAL_OBJECTIVE_THRESHOLD_FAILED,
    MAX_MODEL_FITS, and MAX_ACQUISITION_ROWS are not successes.

    Two more states name a failed final qualification of the returned design, after the solver
    run.

    - REJECTED_DESIGN states that the model explicitly rejected the observation that qualifies
      the returned design: a raw ``+inf`` response.
    - FINAL_FEASIBILITY_FAILED states that this observation violates a requirement. The
      violation is a positive raw physical deficit, a mapped residual above the final tolerance,
      or a residual of a Bayesian fresh final observation.

    Neither state is a success. INFEASIBLE stays a verdict of the solver run itself. These three
    names keep a solver failure apart from a qualification failure, and a model rejection apart
    from a requirement violation.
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
    UNBOUNDED = "unbounded"
    NUMERICAL_ERROR = "numerical_error"
    NO_FEASIBLE_STEP = "no_feasible_step"
    NO_REPRESENTABLE_PROGRESS = "no_representable_progress"
    STALLED = "stalled"
    STOPPED = "stopped"
    BEST_FEASIBLE_SELECTED = "best_feasible_selected"
    MAX_MODEL_FITS = "max_model_fits"
    MAX_ACQUISITION_ROWS = "max_acquisition_rows"


class EvaluationBudgetExceededError(RuntimeError):
    """Report a callback batch rejected before exceeding its hard row cap.

    The error retains completed counts and the best captured feasible scalar-objective candidate
    when a new batch exceeds its limit. The accounting reserves an entire batch before it invokes
    the callback, so rejected rows do not contribute model work.

    The evaluation budget is a maximum total number of design rows sent to the objective and
    constraint callbacks together. An incumbent is the best feasible design captured so far.
    Many solvers catch this error and return a ``MAX_EVALUATIONS`` result. They are steepest
    descent, conjugate gradient, quasi-Newton, modified Newton, Nelder-Mead, CMA-ES (covariance
    matrix adaptation evolution strategy), differential evolution, the genetic algorithm,
    particle swarm optimization, Bayesian optimization, direct sampling, and Pareto search. The
    constrained methods also catch it: sequential linear programming (SLP), sequential quadratic
    programming (SQP), the method of moving asymptotes (MMA), penalty/barrier, and the augmented
    Lagrangian method. The SciPy adapters ``scipy_minimize`` and ``scipy_differential_evolution``
    catch it as well. The accounting boundary catches it when it denies the final feasibility
    check.

    Attributes
    ----------
    callback_kind : str
        Callback kind, ``objective`` or ``constraints``, whose next batch did not fit the
        remaining total row limit.
    requested_rows : int
        Number of rows in the rejected batch; none of these rows were invoked.
    rows, batches : dict[str, int]
        Actual boundary work already invoked by this accounted solver call.
    status : OptimizationStatus
        Always MAX_EVALUATIONS, a run termination rather than invalid callback data.
    incumbent_point : FloatArray | None
        Best captured feasible scalar-objective point, or None when unavailable.
    incumbent_objective : float | None
        Raw objective at that point, before any solver merit transformation.
    """

    def __init__(
        self,
        callback_kind: str,
        requested_rows: int,
        rows: dict[str, int],
        batches: dict[str, int],
        incumbent: tuple[FloatArray, float] | None = None,
    ) -> None:
        """Capture nonconverged run evidence without invoking another model row.

        Parameters
        ----------
        callback_kind : str
            Callback type whose next batch would exceed the row cap.
        requested_rows : int
            Nonnegative number of rows in the denied batch.
        rows, batches : dict[str, int]
            Completed row and batch counts by callback kind. The constructor copies both
            dictionaries.
        incumbent : tuple[FloatArray, float] | None
            Best captured feasible scalar-objective design and value, or None when unavailable. The
            design has shape (n_variables,).

        Returns
        -------
        None
            The error stores MAX_EVALUATIONS and success=False with copied counts and an optional
            copied incumbent design.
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
    """Counts of evaluations performed by a solver.

    The fields report callback row counts, batch counts, derivative work, and subproblem counts.
    Separate units let callers distinguish batched model work from solver derivative estimates.

    Two sources fill these fields. The accounting boundary of a point solver owns the four row and
    batch fields. This boundary is the ``account_evaluations`` decorator. It counts the design
    rows that reach the user callbacks and replaces any value that the solver reported. The solver
    reports the derivative and subproblem fields, which the boundary keeps unchanged.

    Attributes
    ----------
    objective : int
        Number of design rows passed to the objective callback, including probes.
    constraints : int
        Number of design rows passed to constraint callbacks. Separate inequality
        and equality callbacks count separately; linear coefficient arithmetic is excluded
        in solvers using callback accounting.
    gradient : int | None
        Analytic callback calls or solver-reported gradient evaluations,
        including numerical gradients. None means unavailable; zero means no work.
    hessian : int | None
        Analytic callback calls or solver-reported Hessian evaluations.
        None means unavailable; zero means no work.
    subproblems : int
        Number of solver subproblems reported by the method.
    objective_batches, constraint_batches : int | None
        Actual callback invocations for each callback kind, or None when the solver does not
        provide this evidence.
    """

    objective: int = 0
    constraints: int = 0
    gradient: int | None = 0
    hessian: int | None = 0
    subproblems: int = 0
    objective_batches: int | None = None
    constraint_batches: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ObjectiveEvaluation(ImmutableArrayRecord):
    """Detailed evaluation information for a single point.

    The record retains raw objective columns, the scalarized base objective, constraints, and merit
    contributions for one design. The decomposition explains why the final scalar can differ from
    the raw objective.

    Attributes
    ----------
    point : FloatArray
        Selected design point.
    base_objectives : FloatArray
        Raw objective callback values before scalarization, shape (n_objectives,).
    unconstrained_objective : float
        Scalarized base objective before constraint penalties, barriers, and multiplier terms.
    objective : float
        Final scalar after scalarization and configured constraint terms.
    constraints : ConstraintValues | None
        Evaluated residual matrices for this design, or None when not retained.
    inequality_penalty : float
        Sum of inequality penalty values before penalty-factor scaling. It is the sum of
        ``inequality_penalty_terms`` that enters the merit.
    equality_penalty : float
        Sum of equality penalty values before penalty-factor scaling. It is the sum of
        ``equality_penalty_terms``.
    barrier : float
        Sum of barrier terms before penalty-factor scaling. It is the sum of ``barrier_terms``.
    inequality_penalty_terms : FloatArray
        Inequality penalty value of each inequality residual, shape (n_inequalities,), before
        the division by ``penalty_constant``. All entries are zero when a barrier replaces the
        inequality penalty. Default: an empty vector (no decomposition retained).
    equality_penalty_terms : FloatArray
        Equality penalty value of each equality residual, shape (n_equalities,), before the
        division by ``penalty_constant``. Default: an empty vector.
    barrier_terms : FloatArray
        Barrier value of each inequality residual, shape (n_inequalities,), before the
        multiplication by ``penalty_constant``. All entries are zero unless the barrier replaces
        the inequality penalty. Default: an empty vector.

    Notes
    -----
    The per-constraint terms show which constraint drives a penalty or barrier total. Each term
    is the raw output of its policy function at one residual: the penalty divided by
    ``penalty_constant`` and the barrier multiplied by it enter the merit only through the totals.
    A term can be positive infinity, the saturated value of a barrier or a penalty.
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
    """Merit decomposition of a batch of designs, with one sample row per design.

    The record holds the fields of :class:`ObjectiveEvaluation` for every design of one
    evaluated batch, stacked as sample-major arrays: row ``i`` of every array describes design
    ``i``. This array layout suits batch analysis and plots; :meth:`record` gives the per-design
    record of one row. :meth:`ObjectiveEvaluator.evaluate_batch` returns it.

    Attributes
    ----------
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    base_objectives : FloatArray
        Raw objective callback values before scalarization, shape (n_samples, n_objectives).
    unconstrained_objective : FloatArray
        Scalarized objective of each row before constraint terms, shape (n_samples,).
    objective : FloatArray
        Merit of each row, shape (n_samples,): finite, or positive infinity.
    constraints : ConstraintValues
        Residuals of the linear and nonlinear constraints, one row per design, with the
        tolerances of their sources. Groups without a source have zero columns.
    inequality_penalty, equality_penalty, barrier : FloatArray
        Row sums of the term matrices below, shape (n_samples,), before scaling by
        ``penalty_constant``.
    inequality_penalty_terms : FloatArray
        Inequality penalty values, shape (n_samples, n_inequalities), before the division by
        ``penalty_constant``. Zero when a barrier replaces the inequality penalty.
    equality_penalty_terms : FloatArray
        Equality penalty values, shape (n_samples, n_equalities), before the division by
        ``penalty_constant``.
    barrier_terms : FloatArray
        Barrier values, shape (n_samples, n_inequalities), before the multiplication by
        ``penalty_constant``. Zero unless the barrier replaces the inequality penalty.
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
        """Return the per-design record of one row.

        Parameters
        ----------
        index : int
            Row index, ``0 <= index < n_samples``.

        Returns
        -------
        ObjectiveEvaluation
            New read-only record of the row, equal field by field to the record that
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
    """One objective evaluation made by a line search.

    The record holds one evaluated line point, its trial multiplier, objective value, and working
    interval.
    A trial record can be rejected, so its multiplier is not necessarily the accepted final step.

    Attributes
    ----------
    iteration : int
        Evaluation identifier within the line search.
    search_type : str
        Search phase that produced this evaluation.
    step_size : float
        Trial scalar multiplier used to form this evaluated line point.
    point : FloatArray
        Selected design point.
    objective : float | None
        Evaluated scalar at the trial point, or None when that value is unavailable.
    working_interval : tuple[float, float]
        Current scalar step interval during this evaluation.
    """

    iteration: int
    search_type: str
    step_size: float
    point: FloatArray
    objective: float | None
    working_interval: tuple[float, float]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LineSearchResult(ImmutableArrayRecord):
    """Accepted line-search step, its acceptance evidence, and its evaluation trace.

    The record stores the step for the design update, ordered evaluations, and the acceptance
    flag.
    ``converged`` means that the search accepted its returned step. Golden-section search accepts
    a step when it measured a strictly lower value there than at the start. Backtracking accepts
    a step when it met the Armijo condition there. A rejected search returns ``step_size=0.0``, so
    the design does not move. This no-motion result does not mean that a trial satisfied the
    search criterion.
    The trace preserves rejected trials even when no trial satisfies that criterion.

    The built-in searches fill ``accepted_trial``, ``last_rejected_trial``, and
    ``n_evaluations`` also when their ``retain_history`` option is False and ``iterations`` is
    empty. So the acceptance evidence and the call count never depend on trace retention.

    Attributes
    ----------
    step_size : float
        Multiplier for the design update: the accepted step, or zero after a rejection.
        The ``converged`` field distinguishes an accepted step from the no-motion result.
    iterations : tuple[LineSearchIteration, ...]
        Ordered line-search evaluation records, including bracketing and refinement. The last
        record is the selected trial, accepted or rejected. Empty when the search ran with
        ``retain_history=False``, and for a custom search that keeps no trace.
    converged : bool
        Whether the search accepted its returned step. The local gradient methods keep their
        current design and stop with ``NO_FEASIBLE_STEP`` when it is False.
    accepted_trial : LineSearchIteration | None
        The accepted evaluated trial: the ``"quadratic_interpolation"`` record of golden-section
        search, or the accepted backtracking trial. None after a rejection and for a custom
        search that does not set it.
    last_rejected_trial : LineSearchIteration | None
        Last evaluated trial when the search rejected its step. A rejected golden-section search
        gives its ``"quadratic_interpolation"`` record; a rejected zero-length golden-section line
        (one ``"zero_length"`` record at step zero) gives its start record, because the start is
        the only admissible point; a rejected backtracking search gives its last trial. None when
        the search accepted its step, or when it evaluated no trial for another reason (for
        example backtracking along a non-descent direction). A rejected trial with
        ``step_size == 0`` shows that no evaluated step lowered the objective. A positive
        rejected trial shows only that this search failed. When the field is None, the search
        is rejected, and ``iterations`` is not empty, the record fills it from ``iterations``
        with this rule, so a custom search that returns only a trace keeps this evidence.
    accepted_evaluation : ObjectiveEvaluation | None
        Decomposition record (raw objective, constraint values, merit terms) of the accepted
        design, when the search received an ``ObjectiveEvaluator``; None otherwise and after a
        rejection.
    n_evaluations : int | None
        Objective calls of the search: the start when ``starting_value`` was not supplied, every
        trial, and the finite-difference probes of backtracking without a
        ``directional_derivative``. Independent of trace retention. None for a custom search that
        does not set it.
    """

    step_size: float
    iterations: tuple[LineSearchIteration, ...]
    converged: bool
    accepted_trial: LineSearchIteration | None = None
    last_rejected_trial: LineSearchIteration | None = None
    accepted_evaluation: ObjectiveEvaluation | None = None
    n_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Fill the last rejected trial from the trace when the search did not supply it.

        The method has no explicit inputs. It reads ``converged``, ``iterations``, and
        ``last_rejected_trial`` of this LineSearchResult instance. When the search was rejected,
        ``last_rejected_trial`` is None, and the trace is not empty, it stores the last trace
        record after the start record, or the start record of a ``"zero_length"`` line. Then it
        freezes the stored values.

        Returns
        -------
        None
            The method completes this LineSearchResult instance in place. It returns no value.
        """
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
    """Common point-and-objective trace record.

    The record stores the completed iteration identifier, selected design, scalar value, and
    optional evaluation decomposition. The method defines selection timing, so interpret the
    design with its method-specific transition record.

    Attributes
    ----------
    iteration : int
        Iteration recorded for this iteration.
    point : FloatArray
        Recorded design, shape (n_variables,). Gradient methods store the accepted
        endpoint; population methods store their selected best candidate.
    objective_value : float
        Scalar value corresponding to ``point`` under the method's evaluation policy.
    evaluation : ObjectiveEvaluation | None
        Objective decomposition at ``point``, when supplied by the method.
    """

    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConvergenceState(ImmutableArrayRecord):
    """Read-only state of one completed iteration that a custom stop rule receives.

    The local gradient methods (steepest descent, conjugate gradient, quasi-Newton, modified
    Newton) and the constrained methods SLP, SQP, and MMA call their ``convergence_function``
    after each completed iteration with one state. The state holds both designs and both
    objectives, so a rule can test the objective change, the displacement, or single
    coordinates. A true return value requests a stop. A constrained method stops only when the
    design is also feasible, and a stop then runs the final stationarity check. A gradient method
    then runs its projected-gradient test. A small change detects stagnation; it does not prove
    stationarity.

    The arrays are read-only copies, so a rule cannot change the state of the solver.

    Attributes
    ----------
    iteration : int
        One-based completed iteration.
    point : FloatArray
        Accepted design after the iteration, shape (n_variables,).
    starting_point : FloatArray
        Design before the iteration, shape (n_variables,); equal to ``point`` after a zero step.
    objective_value : float
        Evaluator scalar at ``point``.
    starting_objective_value : float
        Evaluator scalar at ``starting_point``.
    tolerance : float
        The absolute objective-change tolerance of the method: ``LocalOptions.objective_tolerance``
        for the gradient methods, and ``tolerance`` of ``SlpOptions``, ``SqpOptions``, and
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
    """Early-stop callback for the current completed iteration.

    The callback receives each current iteration record and returns a stop decision.
    Callbacks can observe work discarded by sparse or zero-length retained history.

    Every iterative point method calls it once after each completed iteration. The call comes
    after the iteration record is complete and the iterate is accepted. It comes before the
    method's own stop tests of that iteration. A true result therefore ends the run with status
    STOPPED and ``success=False``. This holds even when a convergence test, an objective
    threshold, or a rejected step of the same iteration would also end the run. An iteration
    that the evaluation budget interrupted is not complete and gets no call.
    """

    def __call__(self, iteration: IterationRecord, /) -> bool:
        """Request termination at the current completed iteration.

        The callback returns True to request termination at the supplied iteration.
        The solver records the triggering work according to its history retention settings.

        Parameters
        ----------
        iteration : IterationRecord
            Completed iteration and its retained diagnostic fields.

        Returns
        -------
        bool
            True requests termination; false permits the next iteration. A requested stop does not
            certify convergence.
        """

        ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientIteration(IterationRecord):
    """One transition from ``starting_point`` to the accepted ``point``.

    The record stores the pre-step design and derivative information together with the accepted
    endpoint.
    Separating these states makes a retained transition interpretable without intermediate history.

    The gradient, direction, and method-specific curvature information belong
    to the start of the step. ``point``, ``objective_value``, and ``evaluation``
    describe the accepted endpoint. Retaining ``starting_point`` makes each record
    interpretable even when intermediate iterations are omitted.

    A descent direction ``d`` decreases the scalar to first order: ``d @ gradient < 0``.
    Steepest descent, conjugate gradient, quasi-Newton, modified Newton, and limited-memory
    Broyden-Fletcher-Goldfarb-Shanno (BFGS) project the method direction onto the bounds and then
    check this sign. When the projected
    direction is not a descent direction, they replace it with the projected negative gradient.
    ``descent_fallback`` records this replacement. When the line search rejects its step, the
    record of that last iteration keeps ``point`` equal to ``starting_point`` and ``step_size``
    zero. It also keeps the value and evaluation of the current design. The solver then stops
    with ``NO_FEASIBLE_STEP``.

    Attributes
    ----------
    gradient : FloatArray
        Gradient of the evaluator scalar at ``starting_point``, shape (n_variables,).
    search_direction : FloatArray
        Direction after bound projection and optional normalization, shape (n_variables,).
    step_size : float
        Accepted multiplier of ``search_direction`` in the design update.
    line_search : LineSearchResult | None
        Search evaluations along the direction starting at ``starting_point``.
    starting_point : FloatArray
        Design before the step, shape (n_variables,). Required so every retained
        record describes a complete transition even when history is sparse.
    descent_fallback : bool
        True when the projected method direction was not a descent direction, so the step used
        the projected negative gradient instead. Methods without this projection check, such as
        trust region, keep False.
    gradient_record : DerivativeResult | None
        Finite-difference record of ``gradient``, kept only with the method option
        ``retain_derivative_records=True``; None (default) otherwise. The record holds the
        probe designs that the solver evaluated for this gradient, in call order, their
        objective values, the offsets, the requested steps, and the row count ``evaluations``.
        Its ``values[0, 0]`` equals ``gradient`` when the record keeps that matrix. It is None
        for an analytic ``gradient_function``, for a gradient that the iteration reused from an
        unchanged design (a rejected trust-region trial), and for least-squares iterations,
        whose gradient is ``J.T @ r``. When modified Newton takes the gradient from the Hessian
        sweep, it is the same object as ``hessian_record``.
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
    """Common trace record for a population optimizer.

    The record stores the starting population, updated population, and aligned objective values.
    The pre-update state explains the operators that produced the selected population.

    Attributes
    ----------
    starting_population : FloatArray | None
        Population before this update, independent of history stride.
    population : FloatArray
        Population after selection or movement, shape (n_population, n_variables).
    population_objectives : FloatArray
        Evaluator scalar values aligned with the recorded population.
    population_constraint_excess : FloatArray | None
        Largest tolerance-adjusted constraint excess that selection used for each recorded row,
        shape (n_population,). It explains a survivor with a worse objective. Under
        ``constraint_selection="scalar-merit"`` selection ignores the excess, so it is all zeros.
    population_evaluations : tuple[ObjectiveEvaluation | None, ...] | None
        With ``retain_evaluations=True``: one decomposition record per row of ``population``,
        the record of the observation that supplied the aligned ``population_objectives``
        value, so ``population_evaluations[i].objective == population_objectives[i]``. A row
        whose value comes from an earlier observation (a kept member, a repeated design, or the
        exact-design store) holds the record of that observation. A ``None`` entry marks an
        objective that ``skip_infeasible_objectives`` skipped. None when not retained (the
        default). The inherited ``evaluation`` then holds the record of ``point``.
    """

    starting_population: FloatArray | None = None
    population: FloatArray
    population_objectives: FloatArray
    population_constraint_excess: FloatArray | None = None
    population_evaluations: tuple[ObjectiveEvaluation | None, ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstrainedIteration(IterationRecord):
    """Common constrained-optimizer trace record.

    The record retains actual constraint residuals at the accepted design.
    Constraint evidence supplements the objective trace when judging feasibility.

    Attributes
    ----------
    constraints : ConstraintValues
        Actual nonlinear residuals at the accepted endpoint ``point``.
    """

    constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OptimizationResult(ImmutableArrayRecord):
    """Base result shared by every optimizer and generic plotter.

    The result retains the selected design, objective, termination evidence, completed work
    counts, and optional histories. A returned candidate does not establish global optimality.
    Success follows the selected method stopping rules.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem used by the solve, including callbacks, bounds, and constraint metadata.
    point : FloatArray
        Final selected design, shape (n_variables,).
    objective_value : float
        Scalar value at ``point``. Methods using ObjectiveEvaluator may include
        scalarization and constraint terms; consult the method's evaluation policy.
    status : OptimizationStatus
        State of the returned design: the termination status of the algorithm, or
        BEST_FEASIBLE_SELECTED when best-feasible selection returned an earlier design.
    solver_status : OptimizationStatus | None
        Termination status of the solver run, after the final feasibility check. It equals
        ``status`` except in three cases:

        - Best-feasible selection returned an earlier design.
        - The evaluation budget denied the final feasibility check. Then ``status`` is
          ``MAX_EVALUATIONS``, ``feasible`` is None, and ``solver_status`` keeps the nominal
          termination of the solver.
        - A mapped workflow failed the final qualification of the returned design. Then
          ``status`` is REJECTED_DESIGN, FINAL_FEASIBILITY_FAILED, or
          FINAL_OBJECTIVE_THRESHOLD_FAILED. ``solver_status`` keeps the termination of the
          solver run, for example CONVERGED or MAX_ITERATIONS.

        Construction fills an omitted value with ``status``, so a constructed result never
        holds None.
    success : bool
        Whether the algorithm satisfied its success criterion. A selected earlier design has
        success False.
    message : str
        Human-readable termination explanation.
    n_iterations : int
        Completed algorithm iterations; may exceed the number of retained records.
    counts : EvaluationCounts
        Objective and constraint evaluation counters.
    initial_point : FloatArray
        Starting design or selected initial population member, shape (n_variables,).
    initial_objective_value : float
        Scalar value at ``initial_point`` under the method's evaluation policy.
    history : tuple[IterationRecord, ...]
        Ordered iteration or evaluation records.
    objective_log : ObjectiveLog | None
        Optional exact objective call history retained by a wrapper.
    constraint_log : ConstraintLog | None
        Optional exact constraint call history retained by a wrapper.
    feasibility_result : OptimizationResult | None
        Optional auxiliary violation-minimization result with its termination evidence.
        Its problem uses violation as the objective; its feasible flag does not certify original
        residuals.
    feasibility_options : FeasibleStartOptions | None
        Effective scoped preparation policy retained when feasible-start recovery ran.
    feasible : bool | None
        Final bound and configured constraint feasibility when verified by the
        callback-accounted route. None means the route did not certify it. One cause is that the
        evaluation budget denied the final constraint check. Another cause is that the budget
        denied the initial batch, so that no design was evaluated (NaN ``objective_value``).
    constraint_violation : float | None
        Largest raw excess (tolerance zero) at ``point`` over every requirement that the final
        check reads: positive inequality and absolute equality residuals of the linear and
        nonlinear constraint sources, the bound excess ``max(lower - x, x - upper, 0)``, and
        ``|x - rint(x)|`` of each integer coordinate. It is in residual units, 0.0 for a design
        that meets every requirement exactly, and None when ``feasible`` is None. It comes from
        the same evidence as ``feasible`` (the selected row, the witness, the matching verified
        observations, of which it takes the largest value, or the fresh query). A design is
        feasible exactly when every bound and integer excess is zero and every residual excess
        is within its tolerance, so with one shared tolerance ``t`` a feasible design has
        ``constraint_violation <= t``. When the design lies outside the domain, the boundary
        makes no nonlinear query, so the value is a positive lower bound of the full violation.
        The accounting boundary of a point solver sets it; routes outside that boundary (the
        coefficient-program and least-squares solvers) keep None.
    evaluation_options : EvaluationOptions | None
        Scalarization and constraint-merit policy of the method that produced ``point``.
        :meth:`merit_function` rebuilds the merit from this policy and ``problem``.
        None means that the route did not record a policy.
    backend_result : OptimizeResult | None
        SciPy output retained by the SciPy adapters, including available multipliers,
        derivatives, or populations. Its fields depend on the SciPy method.
    elapsed_seconds : float | None
        Nonnegative wall-clock time of the solver call in seconds, measured with
        ``time.perf_counter``. The accounting boundary of a point solver measures the whole call,
        including its final feasibility check; least-squares solvers measure their own loop.
        A nested solver result keeps its own time. The time includes the user callbacks, so it
        depends on the model cost and on the machine load. None means that the route did not
        measure it.
    initial_rng_state : Mapping[str, Any] | None
        State of the random number generator (RNG) of a stochastic method, copied from
        ``bit_generator.state`` before the first random draw of the method. A bit generator is
        the NumPy object that produces the raw random bits of a ``Generator``. Its state is a
        mapping with the bit-generator name, such as ``"PCG64"``, and its counters. To replay
        the run, create a bit generator of the recorded type, assign
        ``dict(initial_rng_state)`` to its ``state``, and pass
        ``numpy.random.Generator(bit_generator)`` as ``rng`` with the same problem and options.
        This replay is exact only when every draw comes from that bit state. A step that
        spawns a child generator draws from the seed sequence of the generator, which the bit
        state does not record. SciPy quasi-Monte Carlo (QMC) samplers spawn children, for
        example Latin-hypercube sampling or the ``"sobol"`` and ``"halton"`` initial
        populations of SciPy differential evolution. Replay such a run with a full copy of the
        generator made before the solve, ``designoptpy.core.sampling.copy_generator(rng)``, or
        with the same integer seed. None means that the method drew no random values itself,
        or that a custom solver recorded no state. Nested results, such as ``inner_result``,
        ``search_result``, ``refinement_result``, and ``feasibility_result``, record their own
        states. In a ``solve`` workflow whose ``FeasibleStartOptions`` has no ``rng``, integer
        recovery draws first from the generator that it shares with the solver. The
        ``initial_rng_state`` of its ``feasibility_result`` is then the start state of the
        whole run, and the solver result records the later state at which the solver started.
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
        """Fill an omitted solver status with status, then freeze the record fields.

        Without best-feasible selection the returned design is the solver design, so the two
        statuses agree. A policy that replaces the design passes both statuses explicitly.

        No explicit inputs. The initialized fields are documented on :class:`OptimizationResult`.

        Returns
        -------
        None
            The method validates and initializes this OptimizationResult instance in place. It
            returns no value.
        """
        if self.solver_status is None:
            object.__setattr__(self, "solver_status", self.status)
        ImmutableArrayRecord.__post_init__(self)

    def merit_function(self, points: ArrayLike) -> FloatArray:
        """Evaluate the merit of this result's method at design rows.

        A merit value combines the objective columns into one scalar (scalarization) and adds the
        configured constraint terms. This method builds an
        :class:`~designoptpy.point.evaluation.ObjectiveEvaluator` from ``problem`` and
        ``evaluation_options`` and evaluates the supplied rows. Landscape plots use it for their
        backgrounds.

        The merit is rebuilt from the saved policy instead of being stored as a function. Thus the
        result and its policy cannot disagree, and the merit adds no local function to the
        result. For a method that reports its evaluator scalar, ``merit_function(point)`` equals
        ``objective_value``.

        Each call runs the objective and constraint callbacks of ``problem`` again. In a result
        that a point solver or ``solve`` returns, ``problem`` holds the caller's callbacks, not
        the counted callbacks of the run. These evaluations are therefore outside the completed
        optimization counts and the evaluation budget. This also holds for the retained results
        of a ``solve`` workflow: ``search_result``, ``refinement_result``, and a recovery
        ``feasibility_result``, whose objective is the aggregate violation of the caller's
        constraints. The ``inner_result`` records of the augmented Lagrangian and penalty methods
        are an exception. Their subproblems call the counted callbacks of the run, so their merit
        can raise ``EvaluationBudgetExceededError`` after the run used its whole budget.

        Parameters
        ----------
        points : array_like
            Design points with one sample per row, or one design vector, inside the problem
            dimension.

        Returns
        -------
        ndarray of shape (n_samples,)
            Merit value of each design row. Values are finite, or positive infinity where a
            configured barrier rejects a design.

        Raises
        ------
        ValueError
            ``evaluation_options`` is None, so the result records no merit policy, or a callback
            output violates the evaluation rules.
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
        """Whether termination established the method's convergence criterion.

        The property is True for CONVERGED or OPTIMAL termination states.
        Budget and requested-stop states do not establish this convergence property.

        No explicit inputs. The property reads ``status`` from this OptimizationResult instance.

        Returns
        -------
        bool
            Whether the stored termination status certifies this result type's convergence
            criterion.
        """
        return self.status in (OptimizationStatus.CONVERGED, OptimizationStatus.OPTIMAL)

    @property
    def budget_exhausted(self) -> bool:
        """Whether termination reached an iteration or evaluation budget.

        The property is True when termination reached an iteration or callback evaluation cap.
        Budget termination remains separate from mathematical convergence.

        No explicit inputs. The property reads ``status`` from this OptimizationResult instance.

        Returns
        -------
        bool
            True when the stored termination status records an iteration or callback-row cap.
        """
        return self.status in (
            OptimizationStatus.MAX_ITERATIONS,
            OptimizationStatus.MAX_EVALUATIONS,
        )

    @property
    def point_history(self) -> FloatArray:
        """Initial point followed by each retained iteration point.

        The property stacks the initial design with each retained iteration design in record
        order. Sparse retention can omit intermediate movement even when completed work counts
        remain larger.

        No explicit inputs. The property reads ``history`` and ``initial_point`` from this
        OptimizationResult instance.

        Returns
        -------
        ndarray of shape (len(history) + 1, n_dimensions)
            Initial design followed by each retained record's selected design.
        """

        values = [np.asarray(self.initial_point, dtype=np.float64).reshape(-1)]
        values.extend(np.asarray(item.point, dtype=np.float64).reshape(-1) for item in self.history)
        return np.vstack(values)

    @property
    def objective_history(self) -> FloatArray:
        """Initial objective followed by each retained iteration value.

        The property returns the initial scalar objective followed by retained iteration
        objective values. Each value uses the method evaluation policy for its corresponding
        recorded design.

        No explicit inputs. The property reads ``history`` and ``initial_objective_value`` from
        this OptimizationResult instance.

        Returns
        -------
        ndarray of shape (len(history) + 1,)
            Initial objective followed by each retained record's scalar value.
        """

        return np.asarray(
            [self.initial_objective_value, *(item.objective_value for item in self.history)]
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientOptimizationResult(OptimizationResult):
    """Result from a first- or second-order local optimizer.

    The result uses the common result fields for a local method that computes first or second
    derivatives. Its gradient transition history explains movements from pre-step designs to
    accepted endpoints.

    Attributes
    ----------
    projected_gradient_norm : float | None
        Infinity norm of the projected gradient at the returned design ``point``: the gradient
        of the solver scalar with each blocked component set to zero, the quantity of the
        stationarity test. None when the solver did not compute a gradient at exactly that
        design. The solver sets it after every gradient evaluation at its current design and
        clears it when an accepted step moves the design. So CONVERGED and STALLED always have a
        value; MAX_ITERATIONS after a moving last step has none; NO_FEASIBLE_STEP and
        NO_REPRESENTABLE_PROGRESS keep the value of the unchanged design; STOPPED and a budget
        denial keep it only when the design did not move after the last gradient; a denied
        initial evaluation, or ``max_iterations=0``, has none. Limited-memory BFGS evaluates the
        gradient right after each accepted step, so it also reports the norm after
        MAX_ITERATIONS and STOPPED. Trust region does so after an accepted trial unless the stop
        callback ends the run first, so it reports the norm after MAX_ITERATIONS. It does not
        depend on history retention. ``solve(..., return_best_feasible=True)`` sets it to None
        when it returns another design than the solver's.
    """

    projected_gradient_norm: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SequentialOptimizationResult(OptimizationResult):
    """Result of a search phase followed by a local-refinement phase.

    The result retains both the search and refinement results alongside the combined top-level
    result. Separate phase results preserve each phase termination and work evidence. The
    top-level design, objective, and termination fields come from the phase that
    ``returned_phase`` names: the refinement only when its design passed its final check and
    costs no more than a qualified search design. Iterations, counts, histories, and logs cover
    both phases.

    Attributes
    ----------
    search_result : OptimizationResult
        Complete result from the first search phase.
    refinement_result : OptimizationResult
        Complete result from the following local refinement phase.
    returned_phase : {"search", "refinement"}
        Phase whose design, objective, and termination fields the top-level result holds.
    """

    search_result: OptimizationResult
    refinement_result: OptimizationResult
    returned_phase: Literal["search", "refinement"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationOptimizationResult(OptimizationResult):
    """Result from an optimizer that evolves a population.

    The result retains initial and final populations with their objective values.
    Population rows describe several candidates, while the common point field selects one
    incumbent (best candidate so far).

    Attributes
    ----------
    initial_population : FloatArray
        Candidate design rows before population updates.
    initial_population_objectives : FloatArray
        Objective values aligned with the initial population rows.
    final_population : FloatArray
        Candidate design rows after the last population update.
    final_population_objectives : FloatArray
        Objective values aligned with the final population rows.
    final_constraints : ConstraintValues | None
        Constraint values observed together with the objective of ``point`` (its constraint
        witness), one row. Covariance matrix adaptation keeps them with its incumbent, so the
        accounting boundary qualifies exactly the accepted observation. None means that the
        method keeps no witness (differential evolution, the genetic algorithm, and particle
        swarm optimization), or that no design was evaluated.
    reused_design_rows : int | None
        Number of requested design rows that the exact-design store of
        ``reuse_evaluated_designs=True`` served from an earlier observation of the run instead
        of a new evaluation. None means that the run kept no such store (the default).
    initial_population_evaluations : tuple[ObjectiveEvaluation | None, ...] | None
        With ``retain_evaluations=True``: one decomposition record per row of
        ``initial_population`` (covariance matrix adaptation: the one evaluated initial mean),
        aligned with ``initial_population_objectives``. A ``None`` entry marks an objective that
        ``skip_infeasible_objectives`` skipped. None when not retained, and when the evaluation
        budget denied the initial population.
    final_evaluation : ObjectiveEvaluation | None
        With ``retain_evaluations=True``: the decomposition record of the solver observation of
        the returned ``point``, so ``final_evaluation.objective`` equals the solver value of
        ``objective_value``. None when not retained, when no design was evaluated, or when
        ``skip_infeasible_objectives`` skipped the objective of the returned design. This is an
        :class:`ObjectiveEvaluation`, not a mapping ``ResponseRecord``: a mapped workflow that
        replaces ``objective_value`` after its final qualification keeps this field as the
        solver observation.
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
    """Objective gradient and constraint Jacobians of one linearization at one design.

    The record holds the first derivatives that a constrained method or the stationarity check
    used at ``point``. The row order of the Jacobians is the residual order of
    ``OptimizationProblem.evaluate_constraints``: the linear rows first, then the nonlinear
    callbacks. The values come from analytic callbacks or from finite differences.

    Attributes
    ----------
    point : FloatArray
        Design where the derivatives were taken, shape (n_variables,).
    objective_gradient : FloatArray
        Gradient of the evaluator scalar (the scalarized objective without constraint terms),
        shape (n_variables,).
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

    The check linearizes the constraints at one design and solves a linear program (LP) for
    the direction ``d`` of steepest first-order descent inside the linearized feasible cone,
    within ``norm(d, 1) <= radius``. The cone keeps the active inequalities, every equality,
    and the active bounds. The design is stationary when the LP ends OPTIMAL and the descent
    rate ``max(0, -(g @ d)) / radius`` is at most the threshold.

    Theory: by Farkas' lemma, ``g @ d >= 0`` on the linearized feasible cone is the
    Karush-Kuhn-Tucker (KKT) stationarity condition with nonnegative inequality multipliers. The
    1-norm ball is the dual of the infinity norm, so without an active nonlinear constraint the
    LP value is ``-radius * ||pg||_inf``, with the projected gradient pg. The test then equals the
    projected-gradient test of the gradient methods. The evidence is tolerance-limited and
    first-order at one design; it does not prove a local minimum.

    Count rule: a derivative count is 1 when the check computed that derivative, with an
    analytic callback or with finite differences. It is 0 when no derivative was needed (every
    coordinate fixed), when the problem has no residual column (``jacobian_evaluations`` only),
    and when a solver passed derivatives that it already held for the same design. In that
    reuse case ``linearization`` holds the reused derivatives.

    Attributes
    ----------
    stationary : bool
        Verdict of the check.
    measure : float | None
        Descent rate ``max(0, -(g @ d)) / radius`` in objective units per design unit; 0 without
        an LP. None when the LP value is not finite.
    threshold : float
        Acceptance threshold ``tolerance * scale``.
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
        Objective gradients that the check computed, 0 or 1 (see the count rule).
    jacobian_evaluations : int
        Constraint Jacobians that the check computed, 0 or 1 (see the count rule).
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
    """Result with final nonlinear-constraint information.

    The result adds final constraint residuals to the common scalar solver result.
    These residuals let callers inspect the final design feasibility directly.

    Attributes
    ----------
    final_constraints : ConstraintValues | None
        Constraint residuals at the final selected design. None means that the residuals are
        unavailable: the evaluation budget denied the initial evaluation, so no design was
        evaluated (NaN ``objective_value``).
    stationarity_evidence : StationarityEvidence | None
        Evidence of the final first-order stationarity check of SLP, SQP, MMA, and the penalty
        and barrier methods. None when the check did not run (no CONVERGED claim, an infeasible
        design, ``StationarityOptions(verify=False)``, or a method without this check, such as the
        augmented Lagrangian) or did not complete (an evaluation-budget denial). With every
        coordinate fixed, a CONVERGED claim carries the trivial evidence without any evaluation:
        stationary, zero direction, and the threshold ``tolerance``.
    """

    final_constraints: ConstraintValues | None
    stationarity_evidence: StationarityEvidence | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InfeasibilityCandidate(ImmutableArrayRecord):
    """One Phase I multiplier candidate of the simplex infeasibility proof, with its verdict.

    When Phase I of the simplex ends at an optimum with a positive sum of artificial variables,
    the solver builds up to two multiplier candidates from the Phase I dual. A multiplier weights
    one supplied row. The verifier combines the weighted rows into one row ``g @ x <= R`` and
    proves infeasibility when the smallest value of ``g @ x`` over the box exceeds R. This
    excess is the contradiction. The record holds the multipliers that the verifier tested, so
    ``contradiction`` and ``stationarity_residual`` can be recomputed from them alone.

    The plain candidate holds its multipliers rounded to a short binary grid: they are divided by
    the smallest significant magnitude, so they are a positive multiple of the plain dual
    multipliers, and its contradiction is in those rescaled units. The margin candidate holds
    unrounded multipliers in supplied row units.

    Attributes
    ----------
    separation : float
        ``r @ w`` of the scaled Phase I rows r and the unrounded Phase I dual w, in internal
        tableau units. The verifier runs only when it exceeds the simplex tolerance.
    inequality_multipliers : FloatArray
        Nonnegative multipliers of the supplied inequality rows, shape (n_inequalities,). Rows
        that hold finite upper bounds get no multiplier, because bound rows cannot strengthen the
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
    """Verified separating multipliers that prove a linear program infeasible.

    The weighted sum of the supplied rows gives ``g @ x <= R`` for every point that meets the
    rows. The smallest value of ``g @ x`` over the box exceeds R by ``contradiction``, so no
    point of the box meets every row. Exact coefficient signs and compensated sums make the
    proof hold beyond rounding.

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
    """Dual-certificate evidence of an optimal-looking Python simplex tableau.

    The simplex runs this check after its primal-feasibility and reduced-cost checks pass at
    the end of Phase II. It solves for one multiplier w per tableau row from the final basis,
    corrects inequality multiplier signs, and forms the residual costs ``d = c - w @ M`` of the
    design columns. The dual objective ``r @ w + sum(d_j * limit_j)`` over the negative
    residual costs is a lower bound on every feasible objective. The gap between the candidate
    objective and that bound certifies the candidate when ``|gap| <= tolerance * max(1, |primal|,
    |dual|)``.

    All values are internal tableau units: the cost is divided by its largest magnitude, the
    coordinates are scaled by their bound widths and shifted by the lower bounds, and the objective
    constant is excluded. ``LinearProgrammingResult.dual_lower_bound`` holds the same bound in
    caller units.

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
class LinearProgrammingResult(OptimizationResult):
    """Dense simplex result with slacks, phase summaries, and verification evidence.

    The result adds slack values, optional simplex phase statuses, and the evidence that decided
    the status to the common solver result. External linear program adapters can use the same
    record without supplying a simplex pivot trace or evidence; every evidence field then keeps
    its unavailable default.

    A slack value measures the remaining allowance in an inequality or a variable bound.
    Phase I seeks a feasible basis; Phase II minimizes the original linear objective.
    Every linear program solver in this package uses one slack layout, so results from the HiGHS
    adapter and the Python simplex can be compared entry by entry.

    Multiplier convention: stationarity reads
    ``linear + A.T @ inequality_multipliers + E.T @ equality_multipliers - mu_lower + mu_upper
    = 0`` with nonnegative inequality multipliers. Here ``mu_lower`` and ``mu_upper`` are the
    multipliers of the active bounds, which the result does not report. The multipliers cover
    the supplied rows only, as in the DesignOptRs ``ProgramResult``. This layout differs from
    ``QuadraticProgrammingResult.inequality_multipliers``, which appends the upper-bound and
    lower-bound rows.

    Attributes
    ----------
    slack_values : FloatArray
        Slack at the returned design, shape ``(n_inequalities + 2 * n_variables,)``.
        The entries are, in order: ``b - A @ x`` for each inequality row, ``x - lower`` for each
        variable, and ``upper - x`` for each variable. A nonnegative entry means that the row or
        bound holds. An infinite bound gives an infinite slack entry.
    phase_one_status : OptimizationStatus | None
        Termination status of the initial simplex feasibility phase. None means unavailable:
        the solver did not run this phase, or it does not report a separate phase result.
    phase_two_status : OptimizationStatus | None
        Termination status of the objective optimization phase. None means unavailable:
        the solver did not reach this phase, or it does not report a separate phase result.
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
        Evidence of the dual certificate in internal units, also when the certificate failed.
        None when it did not run: the run did not reach an optimal-looking Phase II tableau
        that passed the primal and reduced-cost checks.
    unbounded_ray : FloatArray | None
        Recession direction in supplied coordinates, shape (n_variables,), that passed the check
        on the supplied model. Present only for status UNBOUNDED.
    infeasibility_certificate : InfeasibilityCertificate | None
        Verified separating multipliers. Present only for status INFEASIBLE, and only when the
        simplex proved it. The callback LP wrapper can report INFEASIBLE from its own callback
        check of the returned design; that result carries no certificate.
    infeasibility_candidates : tuple[InfeasibilityCandidate, ...]
        Phase I multiplier candidates in the order the solver built them, zero to two entries.
        Empty unless Phase I ended at an optimum with a positive sum of artificial variables.
        A certificate equals the multipliers and the contradiction of the last candidate.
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
    infeasibility_candidates: tuple[InfeasibilityCandidate, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BayesianOptimizationResult(OptimizationResult):
    """Observation data, best candidate, and fitted Bayesian surrogate of a Bayesian run.

    A surrogate is a model fitted to the observations; here it is a Gaussian process (GP). success
    and converged require a feasible objective-threshold result. useful_completion can also describe
    a finite feasible candidate at a budget or no-new-design stop. Accumulated observations and
    initial_points are independent of acquisition-history thinning. Missing initial or model
    evidence remains None rather than an inferred empty observation. selected_observation_index
    identifies one complete objective/constraint record. Repeated coordinates do not identify
    interchangeable observations.

    This record lives in the common results module, not in the Bayesian method module. The
    accounting boundary checks every result against this type. Thus the accounting module does
    not depend on the Bayesian method module, and the two modules form no import cycle.

    Attributes
    ----------
    useful_completion : bool
        Finite feasible incumbent (best candidate so far) from threshold, iteration-limit,
        no-new-design, or withdrawn-threshold (FINAL_OBJECTIVE_THRESHOLD_FAILED) completion.
        This can be true when success is false at a budget limit.
    success : bool
        Whether a feasible objective threshold was reached and certified.
    converged : bool
        Whether the same feasible objective-threshold certificate was reached.
    evaluated_points : FloatArray
        Accumulated evaluated designs, shape (n_evaluated, n_variables).
    evaluated_objectives : FloatArray
        Observed scalar objectives aligned with all evaluated_points. A mapped workflow keeps
        the finite placeholder objective of a rejected observation here as raw solver evidence.
    evaluated_constraints : ConstraintValues
        Constraint residuals aligned with all evaluated_points.
    selected_observation_index : int | None
        Zero-based row containing the returned design, objective, and constraints.
        Coordinate equality does not replace this observation identity. None means that no
        observation exists, because the evaluation budget denied the initial batch. The result
        then holds the first planned design with a NaN objective and empty observation arrays.
        With status REJECTED_DESIGN, ``objective_value`` is positive infinity instead of the
        finite placeholder objective of this row. A rejected design has no objective value. The
        index and the point still identify the observation exactly.
    selected_constraints : ConstraintValues
        One-row constraint evidence from selected_observation_index, preserving
        each source tolerance, or zero rows when no observation exists. This property does not
        invoke a model callback.
    objective_threshold : float
        Effective objective target used to certify success. A mapped workflow withdraws
        threshold success when its final qualification of the selected observation fails.
    constraint_tolerance : float | None
        Effective global feasibility override. None preserves source tolerances.
    surrogate : object | None
        Objective surrogate fitted to the accumulated observations (the newest
        ``max_training_samples`` of them), excluding a fresh final observation. The solver
        stores a ``GaussianProcess``; plots need only its ``predict`` method. None means that
        the run kept no model (``retain_surrogates=False``), fitted none, or ended after a
        denied refit: the model-fit budget had no fit left for the refit after the last batch,
        so no model describes all observations. The acquisition loop then stops with
        MAX_MODEL_FITS, or with STOPPED when ``stop_callback`` requests a stop at that last
        record (the stop request has priority). A fresh final observation can still change the
        final status (``reevaluate_final_candidate``), so the status does not identify a denied
        refit. The earlier retained models stay available, in ``initial_surrogate`` and in the
        ``surrogate`` of the earlier history records.
    initial_surrogate : object | None
        Objective surrogate fitted to the initial design of experiments, before
        the first acquisition iteration, or None when the run kept no model.
    initial_points : FloatArray | None
        Initial design-of-experiments points, shape (n_initial, n_variables),
        independent of history thinning. None means this evidence is unavailable.
    training_sample_count : int | None
        Number of newest observations used by the last objective model fit, or None when the
        run fitted no model. After a denied refit (see ``surrogate``, with any final status), the
        last fit is the one before the last batch, so the count belongs to a model that
        ``surrogate`` does not hold.
    final_reevaluated : bool | None
        None when no fresh final observation was requested (``reevaluate_final_candidate`` is
        False). True when the returned observation is the fresh final observation, the last
        observation row. False when the evaluation budget denied the requested fresh
        observation; the accounting boundary then reports ``feasible=None``.
    model_fits : int
        Model fits of the run: one call of the built-in fit or of ``model_trainer`` for one
        response column (the objective or one constraint column). Default 0.
    acquisition_rows : int
        Granted acquisition rows of the run: the designs at which the solver evaluated its
        search score (the negative acquisition passed to the optimizer, the analytic
        value-and-gradient call, and the scoring of the candidates). With modeled feasibility,
        the probability of feasibility at the same design belongs to the same row. Default 0.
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
        """Fill the solver status, then validate the selected complete observation.

        The method runs the common result initialization first. That initialization fills an
        omitted ``solver_status`` with ``status`` and freezes the record fields. The
        ``slots=True`` dataclass decorator replaces the class object, so zero-argument
        ``super()`` is unreliable. The method therefore calls the base initializer by name.

        Then the method requires an existing observation row matching the returned design and
        objective. Exact matching checks record identity rather than numerical proximity,
        because repeated noisy observations must remain distinguishable. With status
        REJECTED_DESIGN, the method requires the objective positive infinity instead. The model
        rejected the observation, so its finite placeholder objective is adapter data and not an
        objective value of the design. Without a selected observation, the method requires empty
        observation arrays and a NaN objective.

        No explicit inputs. The initialized fields are documented on
        :class:`BayesianOptimizationResult`.

        Returns
        -------
        None
            The method validates and initializes this BayesianOptimizationResult instance in
            place. It returns no value.

        Raises
        ------
        TypeError
            If ``selected_observation_index`` is not an integer or None.
        ValueError
            If the index does not identify an existing observation that matches the returned
            design and objective.
        """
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
        """Return the selected observation's residuals with their source tolerances.

        The property preserves one-row sample-major inequality and equality groups. Reading
        retained evidence avoids fresh noisy measurements and coordinate matching.

        No explicit inputs. The property reads ``evaluated_constraints`` and
        ``selected_observation_index`` from this BayesianOptimizationResult instance.

        Returns
        -------
        ConstraintValues
            Inequality and equality residuals of shape ``(1, n_group_constraints)`` with the
            tolerances of ``evaluated_constraints``; zero rows when no observation exists.
        """
        return _observation_constraints(self.evaluated_constraints, self.selected_observation_index)

    @property
    def converged(self) -> bool:
        """Return whether a successful feasible objective threshold was reached.

        The property requires success and OBJECTIVE_THRESHOLD status together.
        Budget completion with a useful candidate remains separate from convergence.

        No explicit inputs. The property reads ``status`` and ``success`` from this
        BayesianOptimizationResult instance.

        Returns
        -------
        bool
            True only for a successful OBJECTIVE_THRESHOLD result.
        """
        return self.success and self.status is OptimizationStatus.OBJECTIVE_THRESHOLD


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SamplingResult(OptimizationResult):
    """Direct-sampling result: the selected observation and, optionally, every processed sample.

    With ``SamplingOptions.retain_populations=True`` (the default), the three evaluated arrays
    hold every processed row with its scalar objective and constraint residuals. They include the
    final completed batch before a threshold, callback, or budget stop. With
    ``retain_populations=False`` the three arrays are None, and the result keeps only the selected
    observation, the first observation (``initial_point``), the counts, the status, and the
    batch-incumbent history. Batch history separately records the best candidate observed so far.
    The returned design is one evaluated row, so ``selected_observation_index`` identifies its
    complete observation: the design, its objective, and its constraint residuals. The accounting
    boundary qualifies the returned design from ``selected_constraints`` and spends no extra
    constraint row.

    None marks a value that the result does not keep. Zero rows mark that no row was evaluated:
    a zero ``max_evaluations``, or a budget denial of the first batch.

    This record lives in the common results module, as :class:`BayesianOptimizationResult` does,
    so the accounting boundary can check results against it without an import cycle.

    Attributes
    ----------
    evaluated_points : FloatArray | None
        Evaluated sweep or sampled designs in processing order, shape (n_evaluated,
        n_variables). None when ``retain_populations`` was False.
    evaluated_objectives : FloatArray | None
        Evaluator scalar at each evaluated design, shape (n_evaluated,). None when not retained.
    evaluated_constraints : ConstraintValues | None
        Constraint residual rows aligned with evaluated_points. None when not retained.
    selected_constraints : ConstraintValues
        Constraint residuals of the selected observation, one row, with the tolerances of the
        constraint sources; zero rows when no observation exists. The solver always sets it,
        also when the evaluated arrays are not retained. Reading it invokes no callback.
    selected_observation_index : int | None
        Zero-based position of the selected observation in the processing order. With retained
        arrays it indexes them. None means that no observation exists: ``max_evaluations`` is
        zero, or the evaluation budget denied the first batch. The result then holds a
        placeholder design with a NaN objective (see :func:`sampling_optimization`). A mapped
        workflow can replace ``objective_value`` after its final qualification, for example with
        positive infinity for a rejected design. The index still identifies the selected
        sampling observation.
    """

    evaluated_points: FloatArray | None
    evaluated_objectives: FloatArray | None
    evaluated_constraints: ConstraintValues | None
    selected_constraints: ConstraintValues
    selected_observation_index: int | None

    def __post_init__(self) -> None:
        """Fill the solver status, then validate the selected observation and the arrays.

        The method runs the common result initialization by name, as
        :class:`BayesianOptimizationResult` does. Then it requires that the three evaluated
        arrays are all retained or all None. With retained arrays, the index must identify an
        existing evaluated row, or be None with empty arrays. ``selected_constraints`` must
        hold one row with an index and zero rows without one.

        No explicit inputs. The initialized fields are documented on :class:`SamplingResult`.

        Returns
        -------
        None
            The method validates and initializes this SamplingResult instance in place. It
            returns no value.

        Raises
        ------
        TypeError
            If ``selected_observation_index`` is not an integer or None.
        ValueError
            If only some evaluated arrays are None, the index does not identify an evaluated
            row, None comes with evaluated rows, or ``selected_constraints`` has another row
            count than the index requires.
        """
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
    """Return one observation row of retained constraint residuals with its tolerances.

    Parameters
    ----------
    constraints : ConstraintValues
        Residual rows aligned with the evaluated observations.
    index : int | None
        Zero-based observation row, or None when no observation exists.

    Returns
    -------
    ConstraintValues
        One-row residual groups of the observation with the source tolerances, or
        ``constraints`` itself (zero rows) when ``index`` is None.
    """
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
    """One multiobjective population and its current nondominated archive.

    The record retains the offspring of one generation, the updated population, violation
    values, the feasible nondominated archive, the archive change, and the stall count. A design
    is nondominated when no competitor is no worse in every minimized objective and strictly
    better in at least one objective. Equal values in other objectives do not prevent dominance.

    The archive stores feasible tradeoffs found so far.
    Environmental selection means choosing survivors from the combined parent and offspring
    populations.

    The archive change of a generation measures how far the archive objective set moved. It is
    the Hausdorff distance between the archive objective rows before and after the generation:
    the larger of the two largest nearest-neighbor Euclidean distances, in raw objective units.
    The set distance does not depend on the row order. A size change of the archive, or an
    empty previous archive, gives positive infinity, because a new or removed tradeoff is not a
    small movement. The stall count adds one for each successive generation whose archive change
    is at most ``front_tolerance`` and returns to zero otherwise. The stall test of
    :func:`pareto_search` reads exactly these two values.

    Memory: each retained record also keeps the offspring arrays. ``history_stride`` and
    ``history_limit`` thin them with the other fields.

    Attributes
    ----------
    iteration : int
        Iteration recorded for this iteration.
    offspring : FloatArray
        Children evaluated in this generation after variation and projection, in generation
        order, shape (n_offspring, n_variables).
    offspring_objectives : FloatArray
        Raw objective rows of ``offspring``, shape (n_offspring, n_objectives). Under
        ``skip_infeasible_objectives`` a skipped row is NaN, and the width is zero while the run
        has evaluated no feasible design.
    front_change : float
        Archive change of this generation (see above): nonnegative, ``0.0`` for an unchanged
        archive, and ``inf`` after a size change or an empty previous archive.
    stall_iterations : int
        Successive generations up to this one whose archive change is at most
        ``front_tolerance``; zero when this generation changed the archive by more.
    population : FloatArray
        Designs after environmental selection, shape (n_population, n_variables).
    population_objectives : FloatArray
        Raw minimized objective columns for the selected population.
    population_violations : FloatArray
        Summed overall constraint violation of each selected individual, the measure that
        ranks infeasible members (``ConstraintValues.total_violation``).
    nondominated : BoolArray
        Mask of feasible nondominated members of the selected population.
    pareto_designs : FloatArray
        Feasible nondominated archive after incorporating this generation.
    pareto_objectives : FloatArray
        Objective matrix aligned with pareto_designs, shape (n_archive, n_objectives).
    hypervolume : float | None
        Hypervolume of this archive up to the reference point of the hypervolume target. None
        without a target, or when the measure exceeds the float64 range. Default None.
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


class ParetoStopCallback(Protocol):
    """Early-stop callback for the current Pareto search generation.

    The callback receives each current Pareto generation and returns a stop decision.
    Generation records provide the offspring, archive, and population state needed for a custom
    stopping rule. The record also holds ``front_change`` and ``stall_iterations``, the values
    that the stall test reads after the callback, so a custom rule can use or extend that test.
    The call follows the :class:`StopCallback` rule: once per completed generation, before the
    stall test.
    """

    def __call__(self, iteration: ParetoIteration, /) -> bool:
        """Request termination after the current generation.

        The callback returns True to request termination after the supplied generation.
        History retention controls whether that generation remains stored, not whether the callback
        receives it.

        Parameters
        ----------
        iteration : ParetoIteration
            Completed multiobjective generation and its current archive evidence.

        Returns
        -------
        bool
            True requests termination after this generation; false permits the next generation. A
            stop request does not certify archive convergence.
        """

        ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultiobjectiveOptimizationResult(ImmutableArrayRecord):
    """Nondominated feasible archive returned by a multiobjective solver.

    The result holds a feasible nondominated archive with final population and termination
    evidence.
    Multiple objective tradeoffs do not define one universally best design, so the archive remains
    explicit.

    The archive is a stored set of feasible tradeoffs.
    Nondominated means no competing design is no worse everywhere and strictly better in at
    least one objective.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem used by the solve, including callbacks, bounds, and constraint metadata.
    pareto_designs : FloatArray
        Feasible nondominated design rows in the returned archive.
    pareto_objectives : FloatArray
        Objective columns aligned with the Pareto archive design rows.
    status : OptimizationStatus
        Termination status reported by the algorithm, after the final archive check.
    solver_status : OptimizationStatus | None
        Termination status of the generation loop. It equals ``status`` except in two cases:

        - The evaluation budget denied the final archive check. Then ``status`` is
          ``MAX_EVALUATIONS``, ``qualification_available`` is False, and ``solver_status``
          keeps the nominal termination of the loop.
        - The mapped Pareto workflow failed the final qualification of an archive row. Then
          ``status`` is REJECTED_DESIGN or FINAL_FEASIBILITY_FAILED, ``feasible`` is False, and
          ``solver_status`` keeps the loop termination.

        Construction fills an omitted value with ``status``.
    success : bool
        Whether the algorithm satisfied its success criterion.
    message : str
        Human-readable termination explanation.
    n_iterations : int
        Actual completed iteration count, including work omitted from retained history.
    counts : EvaluationCounts
        Objective and constraint evaluation counters.
    final_population : FloatArray
        Candidate design rows after the last population update.
    final_population_objectives : FloatArray
        Objective values aligned with the final population rows. It has zero columns when the
        evaluation budget denied the initial population, so no objective value is available.
    final_population_constraints : ConstraintValues | None
        Constraint residuals aligned with the final population rows. None means that the
        evaluation budget denied the initial population, so no residuals are available.
    qualification_available : bool
        Whether the final check qualified the returned archive. False when the evaluation
        budget denied that check. Also False when the budget denied the initial population, so
        that no design was evaluated. ``feasible`` is then None, unless a failed mapped final
        qualification sets it False. Default True.
    initial_feasible_design : FloatArray
        Starting candidate after optional feasibility preparation; inspect retained feasibility
        evidence before certification.
    history : tuple[ParetoIteration, ...]
        Ordered iteration or evaluation records.
    objective_log : ObjectiveLog | None
        Optional exact objective call history retained by a wrapper.
    constraint_log : ConstraintLog | None
        Optional exact constraint call history retained by a wrapper.
    constraint_violation_feasible : float | None
        Recovery objective value at the recovered start: positive nonlinear inequality
        residuals plus ``FeasibleStartOptions.equality_residual_weight`` times the squared
        nonlinear equality residuals. None when no recovery ran. It describes the start, not
        the archive; ``constraint_violation`` describes the returned archive.
    constraint_violation : float | None
        Largest raw excess (tolerance zero) over the returned archive rows: positive inequality
        and absolute equality residuals of the final archive check, and the bound and integer
        excess of each row. Every returned row passed that check, so with one shared tolerance
        ``t`` the value is at most ``t``. None for an empty archive or when the evaluation budget
        denied the final check. It differs from ``constraint_violation_feasible``, the recovery
        objective at the recovered start.
    feasibility_result : OptimizationResult | None
        Optional auxiliary violation-minimization result with its termination evidence.
        Its problem uses violation as the objective; its feasible flag does not certify original
        residuals.
    feasibility_options : FeasibleStartOptions | None
        Effective scoped preparation policy retained when feasible-start recovery ran.
    elapsed_seconds : float | None
        Nonnegative wall-clock time of the solver call in seconds, measured with
        ``time.perf_counter`` by the accounting boundary. None means that the route did not
        measure it.
    initial_rng_state : Mapping[str, Any] | None
        State of the random number generator (RNG) of the Pareto search, copied from
        ``bit_generator.state`` before its first random draw. The replay rule and its limits
        are those of :attr:`OptimizationResult.initial_rng_state`. A recovery
        ``feasibility_result`` records its own state.
    final_hypervolume : float | None
        Hypervolume of the returned archive after the final check, up to
        ``hypervolume_reference_point``. None without a hypervolume target, when the final check
        was unavailable, or when the measure exceeds the float64 range.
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
        """Fill an omitted solver status with status, then freeze the record fields.

        Without a denied final archive check, the loop status is the result status. The base
        initializer is called by name, as in :class:`OptimizationResult`.

        No explicit inputs. The initialized fields are documented on
        :class:`MultiobjectiveOptimizationResult`.

        Returns
        -------
        None
            The method validates and initializes this MultiobjectiveOptimizationResult instance
            in place. It returns no value.
        """
        if self.solver_status is None:
            object.__setattr__(self, "solver_status", self.status)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def converged(self) -> bool:
        """Whether the run established its success criterion.

        The property is True for CONVERGED termination, and for a successful OBJECTIVE_THRESHOLD
        termination: the checked archive reaches its hypervolume target. The native Pareto
        search reports CONVERGED for its archive-stall stop, its convergence test. That test
        checks only that the archive stopped changing; it proves neither a complete front nor
        Pareto stationarity. An archive can contain useful feasible designs after a budget stop
        without convergence.

        No explicit inputs. The property reads ``status`` and ``success`` from this
        MultiobjectiveOptimizationResult instance.

        Returns
        -------
        bool
            Whether the stored termination status certifies this result type's success
            criterion.
        """
        return self.status is OptimizationStatus.CONVERGED or (
            self.status is OptimizationStatus.OBJECTIVE_THRESHOLD and self.success
        )

    @property
    def feasible(self) -> bool | None:
        """Whether a nonempty archive of qualified feasible designs was returned.

        The property is True when the result contains at least one archive design and every
        archive design passed the final check. An empty archive provides no feasible returned
        candidate, so the value is False. The property is None when ``qualification_available``
        is False: the evaluation budget denied the final check or the initial population, so
        feasibility is unavailable.

        The property is False when ``status`` is REJECTED_DESIGN or FINAL_FEASIBILITY_FAILED.
        The mapped Pareto workflow sets these statuses when the model observation of at least
        one archive row fails its final check. That observation is model evidence about a
        returned design, so it overrides the solver's archive check and an unavailable verdict.
        The scalar mapped workflow sets ``feasible`` False for the same statuses.

        No explicit inputs. The property reads ``pareto_designs``, ``qualification_available``,
        and ``status`` from this MultiobjectiveOptimizationResult instance.

        Returns
        -------
        bool | None
            True for a nonempty qualified archive, false for an empty or rejected archive, and None
            when qualification is unavailable.
        """
        if self.status in (
            OptimizationStatus.REJECTED_DESIGN,
            OptimizationStatus.FINAL_FEASIBILITY_FAILED,
        ):
            return False
        if not self.qualification_available:
            return None
        return bool(self.pareto_designs.shape[0])
