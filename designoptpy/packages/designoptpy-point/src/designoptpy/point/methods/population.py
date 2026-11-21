# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Provide population initialization, convergence checks, and result construction.

These helpers retain supplied initial designs, sample missing rows, and project the resulting
population to its domain. Default convergence uses the objective range within the current
population. A one-member population instead uses the change of the best objective between two
generations, with tolerance 1e-6. The range of one value is always zero, so the range rule would
claim convergence during a large improving step (a false convergence signal).

Without a custom criterion, ``convergence_options`` configure the default criterion. Its only
option, ``tolerance``, replaces the range tolerance or the 1e-6 change tolerance. A custom
convergence criterion receives one read-only PopulationState record per generation, so it cannot
modify solver state. Result construction checks the best design's constraints before reporting
successful convergence.

Constraint selection. Under the default ``constraint_selection="feasible-first"``, the methods rank
two designs lexicographically by the pair (largest tolerance-adjusted constraint excess, objective).
A feasible design has excess zero, so it ranks before every infeasible design. Feasible pairs
compare the objective. Infeasible pairs compare the excess and then the objective. A comparison of
two values in order needs no penalty factor, which would mix constraint and objective units. A
convergence test, the default one or a supplied ``convergence_function``, stops only a population
without an infeasible member, because agreement among infeasible designs says nothing about the
constrained problem. Under ``"scalar-merit"`` every excess is zero, so the same comparison reads
only the scalar merit, and a test can stop any population. The methods evaluate the constraints
with every objective batch in both modes, so the mode does not change the callback cost of a batch.

Objective skip. Under ``"feasible-first"`` the objective of an infeasible design decides only an
exact excess tie. ``skip_infeasible_objectives=True`` therefore evaluates the constraints of each
batch first and the objective only at the rows with zero excess. A skipped row has the value
positive infinity, which means unavailable, and its positive excess marks it. Two infeasible
designs with equal excess then no longer compare objectives. The supported convergence criteria
(the default, ``population_objective_range``, and ``best_objective_change``) can pass only when
every member is feasible, so they read only evaluated rows. The range of fewer than two evaluated
rows is unavailable (positive infinity), so ``population_objective_range`` is not met for a
one-member population. The options records state the complete list of changed signals.

Exact-design reuse. By default every requested design row is evaluated, also a row that the run
evaluated before. ``reuse_evaluated_designs=True`` keeps one store per run that maps the exact
bits of each evaluated design to its first observation (merit and selection excess). Only the
new distinct rows of a batch reach the callbacks, and the other rows take the stored
observation. Exact repeats occur mostly on integer or mixed-integer domains, where projection
rounds coordinates. The iteration records mark the reused rows and name the generation and the
row of each original observation; the result reports ``reused_design_rows``. The reuse requires
deterministic, row-independent callbacks and a row-independent scalarization policy, because the
callbacks receive smaller batches in another composition. The random stream does not change.

Decomposition records. ``retain_evaluations=True`` (default False) keeps one
:class:`~designoptpy.point.results.ObjectiveEvaluation` per evaluated row: the design, the raw
objective columns, the scalarized objective, the constraint values, and the penalty and barrier
sums that explain its merit. The records come from the same callback batches, so they change no
row count, draw, design, or status; the penalty and barrier policies then also run with
``penalty_constant=0``. Each record travels with the value that it explains: a kept member, a
trial equal to its target, a repeated design, and a row of the exact-design store take the record
of the observation behind their value. So every ``*_evaluations`` entry explains the value at the
same index, and ``evaluation`` of an iteration record explains its ``point``. A ``None`` entry
marks an objective that ``skip_infeasible_objectives`` skipped.

Fixed domain. When every coordinate is fixed, no generation can change a design. The methods then
stop after the initial evaluation with zero generations. The status is CONVERGED, or
NO_FINITE_CANDIDATE when the only design has no finite objective.

Objective threshold. ``objective_threshold`` (default ``-inf``, disabled) stops a run when the
best member, the incumbent of the run, is feasible and has a finite merit at or below the threshold.
Feasible means zero tolerance-adjusted constraint excess, also under ``"scalar-merit"``, where the
selection ignores the excess; population designs always lie in the domain. The merit is the
evaluator scalar of ``evaluation``. The test runs after the initial population (unless the domain is
fixed) and after each completed generation, after the stop callback and before the convergence
test, so a stop request keeps priority.

Result signals. ``status`` names only the reason why the run stopped; ``feasible`` reports whether
the returned design satisfies the constraints. Differential evolution, the genetic algorithm, and
particle swarm optimization use these statuses:

- CONVERGED: the convergence test passed (or the domain is fixed), and the final check of the
  accounting boundary found the returned design feasible.
- OBJECTIVE_THRESHOLD: a feasible best member reached ``objective_threshold``. ``success`` is True
  when the final check of the accounting boundary confirms the feasibility of the returned design.
  A noisy constraint callback can make that check disagree; then ``feasible`` and ``success`` are
  False, and the status stays OBJECTIVE_THRESHOLD, because the boundary replaces only a converged
  status. CONVERGED and OBJECTIVE_THRESHOLD are the only statuses with ``success`` True.
- INFEASIBLE: the convergence test passed (or the domain is fixed), but the final check found the
  returned design infeasible. Under ``"feasible-first"`` this needs a fixed domain or a constraint
  callback that returns another value on the fresh query, because the test then requires a
  population without an infeasible member.
- MAX_ITERATIONS: ``max_iterations`` ended the run. An infeasible design keeps this status, with
  ``feasible`` False.
- MAX_EVALUATIONS: the evaluation budget denied a batch, also the final check. After a denied final
  check, ``feasible`` is None and ``solver_status`` keeps the status of the loop.
- STOPPED: ``stop_callback`` returned true. It runs before the threshold and convergence tests of
  the same generation, so a stop request takes priority over both tests.
- NO_FINITE_CANDIDATE: no member, or no incumbent, has a finite objective (genetic algorithm, or a
  fixed domain).

The convergence test and feasibility are independent conditions, and CONVERGED requires both.
Objective agreement among the members can pass the default test. Agreement shows that the members
found similar values. It proves neither a global minimum nor first-order stationarity (no feasible
direction of first-order objective decrease at the returned design).

When the evaluation budget of the problem denies a callback batch, a population method stops and
returns its best evaluated design with status MAX_EVALUATIONS. A denied initial population leaves
no evaluated design; the result then holds the first planned population row with a NaN objective
and ``feasible=None``. Every objective batch also evaluates the constraints. Under a finite budget
the final check therefore reuses the constraint rows observed with the returned design (its
constraint witness) and needs no new callback row. These methods keep no witness of their own, so
the accounting boundary compares every verified observation of the returned design and uses their
verdict only when they all agree. For a deterministic callback, every observation of one design is
the same evidence.
For a noisy or stateful callback, repeated members can have conflicting verdicts; then the boundary
queries the constraints again, and a denied query gives MAX_EVALUATIONS with ``feasible=None``.

``PopulationState`` and the built-in criteria ``population_objective_range`` and
``best_objective_change`` are public. Differential evolution, the genetic algorithm, and particle
swarm optimization also share the underscore-named helpers of this module.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods._gradient import objective_change_within_tolerance
from designoptpy.point.options import PopulationOptions
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _as_real_scalar
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    ObjectiveEvaluation,
    OptimizationStatus,
    PopulationOptimizationResult,
)

IndexArray = NDArray[np.int64]

# Decomposition records aligned with the rows of a batch or a population. None marks an objective
# that skip_infeasible_objectives skipped.
type EvaluationRecords = list[ObjectiveEvaluation | None]

# Default tolerance of the one-member convergence rule, equal to that of best_objective_change.
_SINGLETON_CHANGE_TOLERANCE = 1e-6


PopulationSampler = Callable[
    [OptimizationProblem, int, Generator, Mapping[str, object]], FloatArray
]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationState(ImmutableArrayRecord):
    """Hold the generation state that a population convergence criterion reads.

    After each generation, a population method builds one record and calls
    ``convergence_function(state, **convergence_options)``. The record copies every array and
    makes the copies read-only, so a criterion cannot change solver state. ``None`` marks an
    unavailable previous state. The built-in methods always supply the previous state; a direct
    caller can pass ``None``, for example before the first generation.

    The record bundles eight design and objective fields and the generation index. One record
    with named fields gives every criterion the same call, independent of how the criterion is
    wrapped.

    Attributes
    ----------
    iteration : int
        One-based generation index.
    optimum_candidate : FloatArray
        Best design that the method reports after this generation, shape (n_variables,).
    optimum_candidate_previous : FloatArray | None
        Best design before this generation, or None when unavailable.
    optimum_objective_value : float
        Evaluator scalar of optimum_candidate.
    optimum_objective_value_previous : float | None
        Evaluator scalar of optimum_candidate_previous, or None when unavailable.
    population : FloatArray
        Current population with one design per row, shape (population_size, n_variables).
    population_previous : FloatArray | None
        Population before this generation, or None when unavailable.
    objective_value_population : FloatArray
        Evaluator scalars of the current population, shape (population_size,).
    objective_value_population_previous : FloatArray | None
        Evaluator scalars of population_previous, or None when unavailable.
    """

    iteration: int
    optimum_candidate: FloatArray
    optimum_candidate_previous: FloatArray | None
    optimum_objective_value: float
    optimum_objective_value_previous: float | None
    population: FloatArray
    population_previous: FloatArray | None
    objective_value_population: FloatArray
    objective_value_population_previous: FloatArray | None


# A criterion is called as criterion(state, **convergence_options) and returns a bool.
PopulationConvergence = Callable[..., bool]


def population_objective_range(
    state: PopulationState,
    *,
    tolerance: float = 1e-5,
) -> bool:
    """Return whether the current population objective range is within tolerance.

    The function compares the largest and smallest current scalar objectives. The difference is
    the objective range of the population. It reads only ``state.objective_value_population``.
    A small range shows agreement between the current candidates, not global optimality.
    The function itself returns True for one value, whose range is zero. With
    ``skip_infeasible_objectives`` the population methods instead treat the range of fewer than
    two evaluated rows as unavailable (positive infinity): they do not call the criterion, and
    the test is not met.

    Parameters
    ----------
    state : PopulationState
        Generation state supplied by the population method.
    tolerance : float
        Maximum permitted range between the largest and smallest current
        population objective values.

    Returns
    -------
    bool
        ``True`` when the current population objective range is no greater
        than ``tolerance``; otherwise ``False``.

    Raises
    ------
    ValueError
        If tolerance is negative or not finite, or the current objective values are empty or
        not finite.
    """

    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    values = as_float_array(
        state.objective_value_population, name="objective_value_population"
    ).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("objective_value_population must contain finite values.")
    return bool(np.all(np.isfinite(values))) and float(np.max(values) - np.min(values)) <= tolerance


def best_objective_change(
    state: PopulationState,
    *,
    tolerance: float = 1e-6,
    relative_tolerance: float = 0.0,
) -> bool:
    """Return whether successive best objective values differ by at most a combined tolerance.

    If either preceding best design or preceding best objective is unavailable, the function
    returns False. Otherwise it returns True when

    ``|f - f_prev| <= tolerance + relative_tolerance * max(|f|, |f_prev|)``,

    with the current best objective ``f`` and the previous best objective ``f_prev``. A NaN or
    infinite best objective gives False. It reads ``state.optimum_objective_value``,
    ``state.optimum_objective_value_previous``, and the presence of
    ``state.optimum_candidate_previous``.

    The decision is that of :func:`~designoptpy.point.objective_change_within_tolerance`, the
    objective-change stop rule of the local methods. Its relative branch divides the change and
    the allowance by ``max(|f|, |f_prev|)``, so values near the float64 limit cannot pass through
    ``inf <= inf``. With ``relative_tolerance=0`` it compares ``abs(f - f_prev) <= tolerance``,
    the absolute rule. A small change of the best objective shows that the search stagnates; it
    proves neither a global minimum nor stationarity.

    Select the relative test with ``convergence_function=best_objective_change`` and
    ``convergence_options={"tolerance": 0.0, "relative_tolerance": 1e-8}``. Pass the options
    through ``convergence_options``: a ``functools.partial`` wrapper loses the identity that
    ``skip_infeasible_objectives`` requires. The default criterion of a one-member population
    keeps its absolute rule; a relative test selects this criterion explicitly.

    Parameters
    ----------
    state : PopulationState
        Generation state supplied by the population method.
    tolerance : float
        Maximum permitted absolute change in the best objective value between successive
        generations; finite and nonnegative, default ``1e-6``.
    relative_tolerance : float
        Maximum change relative to the larger of the two best-objective magnitudes; finite and
        nonnegative, default ``0.0``, which keeps the absolute rule. With ``tolerance=0`` and a
        positive value, a positive rescaling of the objective does not change the decision.

    Returns
    -------
    bool
        ``True`` when a preceding best design and objective are available and the change in
        best objective lies within the combined tolerance; otherwise ``False``.

    Raises
    ------
    TypeError
        If a tolerance or a best objective is not one real number.
    ValueError
        If a tolerance is negative or not finite. The check runs also without a previous best,
        so an invalid value fails in the first generation.
    """

    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    relative_tolerance = _as_real_scalar(relative_tolerance, name="relative_tolerance")
    if relative_tolerance < 0.0 or not np.isfinite(relative_tolerance):
        raise ValueError("relative_tolerance must be finite and nonnegative.")
    if state.optimum_candidate_previous is None or state.optimum_objective_value_previous is None:
        return False
    current = _as_real_scalar(state.optimum_objective_value, name="optimum_objective_value")
    previous = _as_real_scalar(
        state.optimum_objective_value_previous, name="optimum_objective_value_previous"
    )
    return objective_change_within_tolerance(
        previous,
        current,
        absolute_tolerance=tolerance,
        relative_tolerance=relative_tolerance,
    )


def _initialize_population(
    problem: OptimizationProblem,
    population_size: int,
    generator: Generator,
    sampling_function: PopulationSampler | None,
    sampling_options: Mapping[str, object],
) -> FloatArray:
    """Build, project, and validate an initial population within problem bounds.

    The function keeps supplied initial rows and samples only the missing rows, then projects all
    designs to the problem domain. It rejects NaN or infinite bounds or malformed sampled arrays.
    Projection applies
    both box bounds and integer-coordinate restrictions. When rows are missing, a supplied
    sampling_function replaces default uniform sampling. Passing the sampler through an argument
    is dependency injection.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds and at most ``population_size`` initial designs.
    population_size : int
        Positive number of population rows.
    generator : Generator
        Random generator of the default uniform draws, also passed to a custom sampler.
    sampling_function : PopulationSampler | None
        Custom sampler ``(problem, remaining, generator, sampling_options) -> rows``, or None.
    sampling_options : Mapping[str, object]
        Options mapping passed to the custom sampler.

    Returns
    -------
    FloatArray
        Projected population, shape (population_size, n_variables): the supplied designs
        first, then the sampled rows.

    Raises
    ------
    ValueError
        A bound is infinite, the initial designs exceed ``population_size``, or the sampler
        returns another shape or a non-finite value.
    """
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("population optimization requires finite bounds.")
    if problem.initial_design.shape[0] > population_size:
        raise ValueError("the initial population cannot exceed population_size.")
    remaining = population_size - problem.initial_design.shape[0]
    if remaining == 0:
        sampled = np.empty((0, problem.bounds.dimension))
    elif sampling_function is None:
        sampled = generator.uniform(
            problem.bounds.lower, problem.bounds.upper, size=(remaining, problem.bounds.dimension)
        )
    else:
        sampled = as_float_array(
            sampling_function(problem, remaining, generator, sampling_options),
            name="sampling_function",
        )
        if sampled.shape != (remaining, problem.bounds.dimension):
            raise ValueError(
                "sampling_function must return remaining rows and one column per variable."
            )
        if not np.all(np.isfinite(sampled)):
            raise ValueError("sampling_function returned non-finite values.")
    population = np.vstack((problem.initial_design, sampled))
    return problem.project(population)


def _selection_excess(constraints: ConstraintValues, selection: str) -> FloatArray:
    """Return the constraint excess of each row that design comparisons read.

    Parameters
    ----------
    constraints : ConstraintValues
        Constraint values of one batch, one row per design.
    selection : str
        ``"feasible-first"`` or ``"scalar-merit"``, already validated by the options record.

    Returns
    -------
    FloatArray
        Shape (n_samples,). Under ``"feasible-first"``, the largest excess beyond each source
        tolerance: zero exactly for a feasible row. Under ``"scalar-merit"``, zeros, so the
        comparison reads only the merit.
    """
    if selection == "scalar-merit":
        return np.zeros(constraints.sample_count)
    return constraints.violation(None)


def _evaluate_batch(
    evaluator: ObjectiveEvaluator,
    designs: FloatArray,
    *,
    skip_infeasible_objectives: bool,
    retain_evaluations: bool,
) -> tuple[FloatArray, ConstraintValues, EvaluationRecords | None]:
    """Evaluate a batch and return the merits, the constraint values, and optional records.

    By default the evaluator calls the objective and then the constraints of every row. With
    ``skip_infeasible_objectives``, it calls the constraints first and the objective only at
    the feasible rows; an infeasible row then has the unavailable merit positive infinity. With
    ``retain_evaluations``, the same callback batches also give one decomposition record per
    evaluated row, so the records change no callback row count.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the run.
    designs : FloatArray
        Projected design rows, shape (n_rows, n_variables).
    skip_infeasible_objectives : bool
        True evaluates the objective only at the feasible rows.
    retain_evaluations : bool
        True also returns the decomposition records.

    Returns
    -------
    values : FloatArray
        Merit of each row, shape (n_rows,).
    constraints : ConstraintValues
        Constraint values of each row, with source tolerances.
    records : EvaluationRecords | None
        One :class:`ObjectiveEvaluation` per row, with ``records[i].objective == values[i]``,
        and None at a skipped objective. None when ``retain_evaluations`` is False.

    Raises
    ------
    EvaluationBudgetExceededError
        The evaluation budget denied a callback batch.
    ValueError
        The evaluator rejected a callback output or a policy output.
    """
    if skip_infeasible_objectives:
        if not retain_evaluations:
            values, constraints, _ = evaluator.constraints_then_feasible_values(designs)
            return values, constraints, None
        values, constraints, evaluated, record = evaluator.constraints_then_feasible_records(
            designs
        )
        return (
            values,
            constraints,
            [record(row) if evaluated[row] else None for row in range(values.shape[0])],
        )
    if not retain_evaluations:
        values, constraints = evaluator.values_and_constraints(designs)
        return values, constraints, None
    values, constraints, record = evaluator.values_constraints_and_records(designs)
    return values, constraints, [record(row) for row in range(values.shape[0])]


def _values_and_excess(
    evaluator: ObjectiveEvaluator, designs: FloatArray, options: PopulationOptions
) -> tuple[FloatArray, FloatArray, FloatArray, EvaluationRecords | None]:
    """Evaluate a batch and return the merit, the two excesses, and the records of each row.

    The options select the objective skip, the excess rule, and the record retention (see
    :func:`_evaluate_batch`). An infeasible row with a skipped objective has the unavailable
    merit positive infinity and a positive excess. The third array is the tolerance-adjusted
    excess ``violation(None)`` of the same constraint values, in both selection modes, so the
    objective-threshold test can read the feasibility of a member without another callback row.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the run.
    designs : FloatArray
        Projected design rows, shape (n_rows, n_variables).
    options : PopulationOptions
        Options of the run; they select the excess rule, the objective skip, and the records.

    Returns
    -------
    values : FloatArray
        Merit of each row, shape (n_rows,).
    excess : FloatArray
        Selection excess of each row, shape (n_rows,).
    violation : FloatArray
        Largest tolerance-adjusted constraint excess of each row, shape (n_rows,): zero exactly
        for a feasible row. It equals ``excess`` under ``"feasible-first"``.
    records : EvaluationRecords | None
        Decomposition record of each row (None at a skipped objective), or None when
        ``options.retain_evaluations`` is False.

    Raises
    ------
    EvaluationBudgetExceededError
        The evaluation budget denied a callback batch.
    ValueError
        The evaluator rejected a callback output.
    """
    values, constraints, records = _evaluate_batch(
        evaluator,
        designs,
        skip_infeasible_objectives=options.skip_infeasible_objectives,
        retain_evaluations=options.retain_evaluations,
    )
    return (
        values,
        _selection_excess(constraints, options.constraint_selection),
        constraints.violation(None),
        records,
    )


def _objective_threshold_reached(
    value: float, violation: float, options: PopulationOptions
) -> bool:
    """Return whether the best member stops the run at the objective threshold.

    The test passes when ``options.objective_threshold`` is above ``-inf`` (enabled), the best
    member is feasible (zero tolerance-adjusted excess), and its merit is finite and at or below
    the threshold. A threshold of ``+inf`` therefore accepts the first feasible best member with a
    finite merit. The selection mode does not change the test: under ``"scalar-merit"`` the
    selection ignores the excess, but the threshold still requires a feasible member.

    Parameters
    ----------
    value : float
        Merit of the best member (the evaluator scalar of ``options.evaluation``).
    violation : float
        Tolerance-adjusted constraint excess of the best member, ``violation(None)``.
    options : PopulationOptions
        Options of the run.

    Returns
    -------
    bool
        True when the run stops with status OBJECTIVE_THRESHOLD.
    """
    threshold = options.objective_threshold
    return bool(
        threshold > -np.inf and violation == 0.0 and np.isfinite(value) and value <= threshold
    )


def _validate_skipped_objectives(
    options: PopulationOptions, convergence_function: PopulationConvergence | None
) -> None:
    """Reject a convergence criterion that has no definition for skipped objectives.

    With ``skip_infeasible_objectives`` an infeasible member has no objective value. The
    default criterion, :func:`population_objective_range`, and :func:`best_objective_change`
    are defined on the evaluated rows: they can pass only when every member is feasible, so
    every member is evaluated. The range of :func:`population_objective_range` also needs two
    evaluated rows, so a one-member population does not meet it. Another criterion could read
    the unavailable values, so the method rejects it before any evaluation.

    Parameters
    ----------
    options : PopulationOptions
        Options of the run.
    convergence_function : PopulationConvergence | None
        Supplied criterion, or None for the default criterion.

    Returns
    -------
    None
        The function returns nothing when the combination is supported.

    Raises
    ------
    ValueError
        ``skip_infeasible_objectives`` is True and ``convergence_function`` is another
        criterion.
    """
    if options.skip_infeasible_objectives and convergence_function not in (
        None,
        population_objective_range,
        best_objective_change,
    ):
        raise ValueError(
            "skip_infeasible_objectives supports only the default criterion, "
            "population_objective_range, and best_objective_change."
        )


class _DesignObservationStore:
    """Serve the repeated designs of one population run from their first observation.

    The option ``reuse_evaluated_designs`` creates one store per run. The store maps the exact
    bits of each evaluated design to its first observation: the merit, the selection excess, and
    the origin (generation, row) of that observation. Generation 0 is the initial population.
    :meth:`evaluate` splits a batch into known designs and new distinct designs. It sends only
    the new distinct designs, in their first batch order, to the evaluator. It fills every other
    row from the stored observation. This mechanism is exact reuse of an observation at the same
    design, also called memoization.

    The key of a design is ``(design + 0.0).tobytes()``. The addition turns -0.0 into +0.0, so
    the two zeros share a key, as they compare equal. Projected population rows are finite, so
    no NaN key occurs.

    Reuse is valid only for deterministic, row-independent callbacks and a row-independent
    scalarization policy. The evaluator receives smaller batches in another composition, so a
    callback or a scalarizer whose value of one row depends on the other rows of its batch
    returns other values. A denied batch (evaluation budget) leaves the store unchanged. Memory
    grows with the number of distinct evaluated designs. With ``retain_evaluations`` the store
    also keeps the decomposition record of each observation and serves it with the stored merit.

    Attributes
    ----------
    reused_rows : int
        Number of requested rows that the store served from an earlier observation, also
        repeats inside one batch.
    """

    def __init__(self, options: PopulationOptions) -> None:
        """Create an empty store.

        Parameters
        ----------
        options : PopulationOptions
            Options of the run; they set the excess rule and the objective skip of the new
            designs (see :func:`_values_and_excess`).

        Returns
        -------
        None
            The constructor creates an empty store with ``reused_rows`` zero.
        """
        self.options = options
        self.reused_rows = 0
        self._entry_of_design: dict[bytes, int] = {}
        self._values: list[float] = []
        self._excess: list[float] = []
        self._violation: list[float] = []
        self._origins: list[tuple[int, int]] = []
        self._records: EvaluationRecords = []

    def evaluate(
        self,
        evaluator: ObjectiveEvaluator,
        designs: FloatArray,
        generation: int,
        rows: IndexArray | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray, IndexArray, EvaluationRecords | None]:
        """Return the merit and the excesses of each design, evaluating only new distinct designs.

        Parameters
        ----------
        evaluator : ObjectiveEvaluator
            Evaluator of the run; it receives the new distinct designs as one batch.
        designs : FloatArray
            Projected design rows, shape (n_rows, n_variables).
        generation : int
            Nonnegative generation of this batch; 0 is the initial population.
        rows : IndexArray | None
            Row index of each design in the candidate matrix of this generation, shape
            (n_rows,). None means ``0, 1, ..., n_rows - 1``.

        Returns
        -------
        values : FloatArray
            Merit of each design, shape (n_rows,).
        excess : FloatArray
            Selection excess of each design, shape (n_rows,).
        violation : FloatArray
            Tolerance-adjusted constraint excess of each design, shape (n_rows,).
        reused : BoolArray
            True for a design that the store served from an earlier observation, shape (n_rows,).
        origins : IndexArray
            Generation and candidate row of the observation of each design, shape (n_rows, 2).
            A new design names this generation and its own row.
        records : EvaluationRecords | None
            Decomposition record of the observation of each design (the stored record for a
            reused design), or None when ``retain_evaluations`` is False.

        Raises
        ------
        EvaluationBudgetExceededError
            The evaluation budget denied the batch of new designs; the store is unchanged.
        ValueError
            The evaluator rejected a callback output.
        """
        rows = np.arange(designs.shape[0]) if rows is None else rows
        entries = np.empty(designs.shape[0], dtype=np.int64)
        new_entries: dict[bytes, int] = {}
        new_rows: list[int] = []
        # Step 1: Look up each design in the store and in the earlier rows of this batch.
        for index, design in enumerate(designs):
            key = (design + 0.0).tobytes()
            entry = self._entry_of_design.get(key)
            if entry is None:
                entry = new_entries.get(key)
            if entry is None:
                entry = len(self._values) + len(new_rows)
                new_entries[key] = entry
                new_rows.append(index)
            entries[index] = entry
        # Step 2: Evaluate the new distinct designs as one batch and store their observations.
        if new_rows:
            values, excess, violation, records = _values_and_excess(
                evaluator, designs[new_rows], self.options
            )
            self._values.extend(values.tolist())
            self._excess.extend(excess.tolist())
            self._violation.extend(violation.tolist())
            self._origins.extend((generation, int(rows[index])) for index in new_rows)
            if records is not None:
                self._records.extend(records)
            self._entry_of_design.update(new_entries)
        # Step 3: Fill every row from its stored observation.
        reused = np.ones(designs.shape[0], dtype=bool)
        reused[new_rows] = False
        self.reused_rows += int(np.count_nonzero(reused))
        origins = np.array([self._origins[entry] for entry in entries], dtype=np.int64)
        return (
            np.array([self._values[entry] for entry in entries], dtype=np.float64),
            np.array([self._excess[entry] for entry in entries], dtype=np.float64),
            np.array([self._violation[entry] for entry in entries], dtype=np.float64),
            reused,
            origins.reshape(designs.shape[0], 2),
            [self._records[entry] for entry in entries]
            if self.options.retain_evaluations
            else None,
        )


def _ranks_before(
    values: FloatArray | float,
    excess: FloatArray | float,
    other_values: FloatArray | float,
    other_excess: FloatArray | float,
) -> BoolArray:
    """Return where a design strictly ranks before another by the pair (excess, value).

    A smaller excess ranks first, so a feasible design (excess zero) ranks before an infeasible
    one. Equal excesses compare the values, which are the objectives of feasible designs. Equal
    pairs do not rank before each other, so the comparison keeps the strict-improvement rule of
    the methods.

    Parameters
    ----------
    values, other_values : FloatArray | float
        Scalars of the two designs, finite or positive infinity, of broadcastable shapes.
    excess, other_excess : FloatArray | float
        Nonnegative constraint excesses with the same shapes.

    Returns
    -------
    BoolArray
        True where the first design ranks strictly before the second.
    """
    return np.logical_or(
        np.less(excess, other_excess),
        np.logical_and(np.equal(excess, other_excess), np.less(values, other_values)),
    )


def _best_index(values: FloatArray, excess: FloatArray) -> int:
    """Return the first row with the best pair (excess, value).

    Parameters
    ----------
    values : FloatArray
        Scalars of the rows, finite or positive infinity, shape (n_population,).
    excess : FloatArray
        Nonnegative constraint excesses, shape (n_population,).

    Returns
    -------
    int
        Row index. ``numpy.lexsort`` is stable, so a tie keeps the first row, as ``numpy.argmin``
        does when every excess is equal.
    """
    return int(np.lexsort((values, excess))[0])


def _domain_is_fixed(problem: OptimizationProblem) -> bool:
    """Return whether the bounds and integer restrictions leave exactly one design.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds.

    Returns
    -------
    bool
        True when the projections of the lower and the upper bound are the same design.
    """
    return bool(
        np.array_equal(problem.project(problem.bounds.lower), problem.project(problem.bounds.upper))
    )


def _fixed_domain_status(
    problem: OptimizationProblem, best_objective_value: float, *, objective_skipped: bool = False
) -> OptimizationStatus | None:
    """Return the stop status of a fixed domain, or None when generations can change a design.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds.
    best_objective_value : float
        Evaluator scalar of the best initial row.
    objective_skipped : bool
        True when ``skip_infeasible_objectives`` skipped the objective of the best row, which is
        then infeasible and has the unavailable value positive infinity. Default False.

    Returns
    -------
    OptimizationStatus | None
        None for a domain with more than one design. Otherwise CONVERGED, or
        NO_FINITE_CANDIDATE when the only design has an evaluated objective that is not finite.
        A skipped objective gives CONVERGED; the final check then reports the infeasible design.
    """
    if not _domain_is_fixed(problem):
        return None
    if not np.isfinite(best_objective_value) and not objective_skipped:
        return OptimizationStatus.NO_FINITE_CANDIDATE
    return OptimizationStatus.CONVERGED


def _population_converged(values: FloatArray, tolerance: float) -> bool:
    """Check the current population objective range.

    The function returns whether the current objective range is no greater than tolerance. This
    spread measures agreement between current candidates rather than global optimality. A
    positive-infinity value (a barrier-rejected member) makes the range infinite or undefined, so
    the rule then returns False.

    Parameters
    ----------
    values : FloatArray
        Objective values of the current population, finite or positive infinity, shape
        (n_population,).
    tolerance : float
        Nonnegative objective-range tolerance.

    Returns
    -------
    bool
        True when every value is finite and ``max(values) - min(values) <= tolerance``.
    """
    if not np.all(np.isfinite(values)):
        return False
    return float(np.max(values) - np.min(values)) <= tolerance


def _population_has_converged(
    values: FloatArray,
    tolerance: float,
    iteration: int,
    convergence_function: PopulationConvergence | None,
    convergence_options: Mapping[str, object],
    *,
    optimum_candidate: FloatArray,
    optimum_candidate_previous: FloatArray | None,
    optimum_objective_value: float,
    optimum_objective_value_previous: float | None,
    population: FloatArray,
    population_previous: FloatArray | None,
    objective_value_population_previous: FloatArray | None,
    constraint_excess: FloatArray,
    skip_infeasible_objectives: bool = False,
) -> bool:
    """Apply default or custom population convergence.

    The function uses the current objective range with tolerance when no criterion is supplied.
    A one-member
    population has a range of zero in every generation, so the default criterion then compares
    the successive best objectives with the tolerance 1e-6 of :func:`best_objective_change`.
    It returns False when the previous best objective is unavailable or either value is not
    finite. The default criterion also returns False while a member has a positive
    ``constraint_excess``: objective agreement among infeasible designs says nothing about the
    constrained problem. With a supplied criterion, the function builds one read-only
    PopulationState and calls
    ``convergence_function(state, **convergence_options)``. It builds the state only for a
    supplied criterion, so the default route copies no arrays. A true value of a supplied criterion
    also counts only while no member has a positive ``constraint_excess``. Under
    ``"scalar-merit"`` every excess is zero, so this rule has no effect there.

    With ``skip_infeasible_objectives``, an infeasible member has the unavailable value
    positive infinity. The function then returns False without a call while a member has a
    positive excess, so the supported criteria (:func:`_validate_skipped_objectives`) read only
    evaluated rows. It also returns False without a call for :func:`population_objective_range`
    with fewer than two members: the range of fewer than two evaluated rows is unavailable
    (positive infinity), so its test is not met. These criteria have no state, so the skipped
    call changes no later verdict.

    The default criterion also receives ``convergence_options``. Both default rules accept only
    ``tolerance``. It replaces ``tolerance`` (the ``population_tolerance`` option) for two or more
    members and 1e-6 for one member. Another name raises TypeError instead of being ignored.

    Parameters
    ----------
    values : FloatArray
        Objective values of the current population, shape (n_population,).
    tolerance : float
        Nonnegative objective-range tolerance of the default criterion for two or more members.
    iteration : int
        Completed generation number.
    convergence_function : PopulationConvergence | None
        Custom criterion, or None for the default objective-range rule.
    convergence_options : Mapping[str, object]
        Keyword options of the active criterion. The default criterion accepts only
        ``tolerance``, a finite nonnegative real scalar.
    optimum_candidate, optimum_candidate_previous : FloatArray, FloatArray | None
        Best design after and before this generation; None when unavailable.
    optimum_objective_value, optimum_objective_value_previous : float, float | None
        Best objective after and before this generation; None when unavailable.
    population, population_previous : FloatArray, FloatArray | None
        Population after and before this generation; None when unavailable.
    objective_value_population_previous : FloatArray | None
        Objective values of the previous population, or None.
    constraint_excess : FloatArray
        Selection excess of the current population, shape (n_population,). A positive entry
        blocks convergence for the default and for a supplied criterion. The supplied criterion
        still runs in every generation, so a stateful criterion sees each generation.
    skip_infeasible_objectives : bool
        True when infeasible members have no evaluated objective; default False.

    Returns
    -------
    bool
        True when the selected criterion reports convergence and no member has a positive
        excess. The default rule measures population agreement, or best-objective stagnation for
        one member, not optimality.

    Raises
    ------
    TypeError
        The default criterion receives an option other than ``tolerance``.
    ValueError
        The ``tolerance`` option of the default criterion is negative or not finite.
    """
    if convergence_function is None:
        # The options also configure the default criterion.
        unknown = sorted(set(convergence_options) - {"tolerance"})
        if unknown:
            raise TypeError(
                f"the default convergence criterion accepts only 'tolerance', not {unknown}."
            )
        default_tolerance = _SINGLETON_CHANGE_TOLERANCE if values.size == 1 else tolerance
        selected_tolerance = _as_real_scalar(
            convergence_options.get("tolerance", default_tolerance), name="tolerance"
        )
        if selected_tolerance < 0.0 or not np.isfinite(selected_tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if np.any(constraint_excess > 0.0):
            return False
        if values.size == 1:
            # One value has no spread. Stop when the best objective stops changing instead.
            previous = optimum_objective_value_previous
            return (
                previous is not None
                and bool(np.isfinite(previous))
                and bool(np.isfinite(optimum_objective_value))
                and abs(optimum_objective_value - previous) <= selected_tolerance
            )
        return _population_converged(values, selected_tolerance)
    if skip_infeasible_objectives and np.any(constraint_excess > 0.0):
        # The supported criteria are stateless; a skipped member has no objective to read.
        return False
    if (
        skip_infeasible_objectives
        and convergence_function is population_objective_range
        and values.size < 2
    ):
        # Every member is evaluated here, but one evaluated row has no range: unavailable.
        return False
    state = PopulationState(
        iteration=iteration,
        optimum_candidate=optimum_candidate,
        optimum_candidate_previous=optimum_candidate_previous,
        optimum_objective_value=optimum_objective_value,
        optimum_objective_value_previous=optimum_objective_value_previous,
        population=population,
        population_previous=population_previous,
        objective_value_population=values,
        objective_value_population_previous=objective_value_population_previous,
    )
    # A criterion decision about infeasible members says nothing about the constrained problem.
    criterion_passed = bool(convergence_function(state, **convergence_options))
    return criterion_passed and not bool(np.any(constraint_excess > 0.0))


def _population_result(
    problem: OptimizationProblem,
    best_point: FloatArray,
    best_objective_value: float,
    status: OptimizationStatus,
    evaluator: ObjectiveEvaluator,
    initial_point: FloatArray,
    initial_objective_value: float,
    history: Sequence[IterationRecord],
    initial_population: FloatArray,
    initial_values: FloatArray,
    final_population: FloatArray,
    final_values: FloatArray,
    initial_rng_state: Mapping[str, Any],
    reused_design_rows: int | None = None,
    *,
    initial_population_evaluations: EvaluationRecords | None = None,
    final_evaluation: ObjectiveEvaluation | None = None,
) -> PopulationOptimizationResult:
    """Assemble a population result with best-point and generation histories.

    The function returns the best design with initial and final population arrays and retained
    history.
    The accounting decorator checks the feasibility of the best design.
    ``initial_rng_state`` is the bit-generator state of the method's generator before its
    first draw; the result keeps it so that a caller can replay the run.

    Parameters
    ----------
    problem : OptimizationProblem
        Solved problem.
    best_point : FloatArray
        Best observed design, shape (n_variables,).
    best_objective_value : float
        Evaluator scalar at ``best_point``.
    status : OptimizationStatus
        CONVERGED (a satisfied criterion, or a fixed domain), OBJECTIVE_THRESHOLD (a feasible
        best member reached ``objective_threshold``), STOPPED, MAX_ITERATIONS, MAX_EVALUATIONS
        (the evaluation budget denied a batch), or NO_FINITE_CANDIDATE (no member has a finite
        objective). CONVERGED and OBJECTIVE_THRESHOLD give ``success`` True; the accounting
        decorator then withdraws it when the final check finds the design infeasible. It
        replaces only CONVERGED with INFEASIBLE; the module docstring lists the statuses.
    evaluator : ObjectiveEvaluator
        Evaluator whose objective and constraint row counts the result reports; the accounting
        decorator later replaces them with the counts at the callback boundary.
    initial_point : FloatArray
        Best design of the initial population, shape (n_variables,).
    initial_objective_value : float
        Evaluator scalar at ``initial_point``.
    history : Sequence[IterationRecord]
        Retained generation records; the last record sets ``n_iterations``.
    initial_population, final_population : FloatArray
        Population rows, shape (n_population, n_variables).
    initial_values, final_values : FloatArray
        Objective values of these populations, shape (n_population,).
    initial_rng_state : Mapping[str, Any]
        Bit-generator state before the first random draw.
    reused_design_rows : int | None
        Rows served by the exact-design store of ``reuse_evaluated_designs``, or None (default)
        when the run kept no store.
    initial_population_evaluations : EvaluationRecords | None
        Decomposition records of the initial population rows, or None (default) when the run
        retains no records.
    final_evaluation : ObjectiveEvaluation | None
        Decomposition record of the observation of ``best_point``, or None (default).

    Returns
    -------
    PopulationOptimizationResult
        Result before the final feasibility check of the accounting decorator.
    """
    messages = {
        OptimizationStatus.CONVERGED: "All coordinates are fixed, so no generation ran."
        if _domain_is_fixed(problem)
        else "The population convergence criterion was satisfied.",
        OptimizationStatus.OBJECTIVE_THRESHOLD: (
            "A feasible population member reached the objective threshold."
        ),
        OptimizationStatus.STOPPED: "Stopped by callback.",
        OptimizationStatus.MAX_ITERATIONS: "Maximum iterations reached.",
        OptimizationStatus.MAX_EVALUATIONS: (
            "The evaluation budget denied the next callback batch; the result keeps the best "
            "evaluated design."
        ),
        OptimizationStatus.NO_FINITE_CANDIDATE: (
            "No population member has a finite objective value, so selection has no weights."
        ),
    }
    return PopulationOptimizationResult(
        problem=problem,
        point=best_point,
        objective_value=best_objective_value,
        status=status,
        success=status in (OptimizationStatus.CONVERGED, OptimizationStatus.OBJECTIVE_THRESHOLD),
        message=messages[status],
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        initial_population=initial_population,
        initial_population_objectives=initial_values,
        final_population=final_population,
        final_population_objectives=final_values,
        initial_rng_state=initial_rng_state,
        reused_design_rows=reused_design_rows,
        initial_population_evaluations=(
            None
            if initial_population_evaluations is None
            else tuple(initial_population_evaluations)
        ),
        final_evaluation=final_evaluation,
    )


def _denied_initial_population_result(
    problem: OptimizationProblem,
    population: FloatArray,
    error: EvaluationBudgetExceededError,
    evaluator: ObjectiveEvaluator,
    initial_rng_state: Mapping[str, Any],
) -> PopulationOptimizationResult:
    """Return the budget-stop result of a population whose first evaluation was denied.

    The evaluation budget of the problem denied the initial population batch, so no design has
    an objective value. The function returns the first planned population row with a NaN
    objective (not a number, the unavailable value), status MAX_EVALUATIONS, and zero completed
    iterations. The NaN objective tells the accounting boundary that no evaluated design exists, so
    it runs no constraint query and reports ``feasible=None``.

    Parameters
    ----------
    problem : OptimizationProblem
        Solved problem.
    population : FloatArray
        Planned initial population, shape (n_population, n_variables); it was not evaluated.
    error : EvaluationBudgetExceededError
        Budget denial of the initial batch, including the type of the denied callback.
    evaluator : ObjectiveEvaluator
        Evaluator whose row counts the result reports before the accounting decorator replaces
        them.
    initial_rng_state : Mapping[str, Any]
        Bit-generator state before the first random draw.

    Returns
    -------
    PopulationOptimizationResult
        Result with ``success`` False, NaN objective values, and the planned population as both
        the initial and the final population.
    """
    unavailable = np.full(population.shape[0], np.nan)
    return PopulationOptimizationResult(
        problem=problem,
        point=population[0].copy(),
        objective_value=float("nan"),
        status=OptimizationStatus.MAX_EVALUATIONS,
        success=False,
        message=f"The evaluation budget denied the initial {error.callback_kind} batch.",
        n_iterations=0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=population[0].copy(),
        initial_objective_value=float("nan"),
        initial_population=population,
        initial_population_objectives=unavailable,
        final_population=population,
        final_population_objectives=unavailable,
        initial_rng_state=initial_rng_state,
    )
