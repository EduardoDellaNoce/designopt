# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared machinery of the population methods: comparison, convergence, and results.

Differential evolution, the genetic algorithm, and particle swarm optimization keep a population:
several designs (members) that the method changes together. They compare designs only, so they
need no derivatives. The initial population keeps the supplied designs and samples the missing
rows. Every design is projected to the domain: each coordinate is clipped to its bounds, and each
integer coordinate is rounded to an integer inside its bounds.

Comparison of two designs. The constraint excess of a design is its largest constraint residual
beyond the tolerance of its source, so a feasible design has zero excess. Under
``constraint_selection="feasible-first"`` the methods rank designs lexicographically by the pair
(excess, objective). A feasible design therefore ranks
before every infeasible design, feasible pairs compare the objective, and infeasible pairs
compare the excess first. An order of two values needs no penalty factor, which would mix
constraint and objective units. Under ``"scalar-merit"`` every excess is zero, so the comparison
reads only the scalar merit of ``evaluation``. Both modes evaluate the constraints with every
objective batch. :class:`~designoptpy.point.PopulationOptions` describes the options.

Convergence. A convergence criterion reads a read-only :class:`PopulationState` after each
generation. The default criterion is the objective range of the population. The range of one
value is always zero, so a one-member population would report convergence during a large
improving step. For one member, the default criterion is therefore the change of the best
objective (:func:`best_objective_change`). Under ``"feasible-first"`` no criterion can stop a
population with an infeasible member: agreement among infeasible designs says nothing about the
constrained problem. Objective agreement shows that the members found similar values. It proves
neither a global minimum nor first-order stationarity (no feasible direction of first-order
objective decrease at the returned design).

Objective skip. Under ``"feasible-first"`` the objective of an infeasible design decides only an
exact excess tie. ``skip_infeasible_objectives`` therefore evaluates the constraints of a batch
first and the objective only at the feasible rows. A skipped row has the value positive infinity,
which means unavailable, and its positive excess marks it. The supported criteria can pass only
when every member is feasible, so they read only evaluated values.

Exact-design reuse (memoization). ``reuse_evaluated_designs`` keeps one store per run that maps the
exact bits of each evaluated design to its first observation. Only the new distinct rows of a
batch reach the callbacks. Exact repeats occur mostly on integer domains, where projection rounds
coordinates. The reuse assumes deterministic, row-independent callbacks and a row-independent
scalarization, because the callbacks then receive smaller batches in another composition.

Final feasibility check. These methods keep no constraint witness (see
:mod:`designoptpy.point.results`). Under a finite evaluation budget, the accounting boundary
therefore compares every verified observation of the returned design and uses their verdict when
they all agree. For a deterministic callback, every observation of one design is the same
evidence. For a noisy or stateful callback, the observations can disagree; the boundary then
queries the constraints again. Without a finite budget, the boundary always queries them again.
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
    """Generation state that a population convergence criterion reads.

    A population method builds one record after each generation and calls
    ``convergence_function(state, **convergence_options)``. The record holds read-only copies, so a
    criterion cannot change solver state. None marks an unavailable previous state. The built-in
    methods always supply it; a direct caller can pass None, for example before the first
    generation.

    Attributes
    ----------
    iteration : int
        One-based generation index.
    optimum_candidate : FloatArray
        Best design that the method reports after this generation, shape (n_variables,).
    optimum_candidate_previous : FloatArray | None
        Best design before this generation.
    optimum_objective_value : float
        Evaluator scalar of ``optimum_candidate``.
    optimum_objective_value_previous : float | None
        Evaluator scalar of ``optimum_candidate_previous``.
    population : FloatArray
        Current population, one design per row, shape (population_size, n_variables).
    population_previous : FloatArray | None
        Population before this generation.
    objective_value_population : FloatArray
        Evaluator scalars of the current population, shape (population_size,).
    objective_value_population_previous : FloatArray | None
        Evaluator scalars of ``population_previous``.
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
    """Return whether the objective range of the current population is within a tolerance.

    The criterion reads only ``state.objective_value_population`` and returns True for one value,
    whose range is zero. With ``skip_infeasible_objectives`` the population methods do not call it
    for fewer than two members: that range is unavailable, so the test is not met.

    Parameters
    ----------
    state : PopulationState
        Generation state supplied by the population method.
    tolerance : float
        Largest permitted ``max - min`` of the current objective values, finite and at least 0.

    Returns
    -------
    bool
        True when the range is at most ``tolerance``.

    Raises
    ------
    ValueError
        ``tolerance`` is negative or not finite, or the current objective values are empty or not
        finite.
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
    """Return whether the best objective changed by at most a combined tolerance.

    With the current best objective ``f`` and the previous best objective ``f_prev``, the criterion
    returns True when ``|f - f_prev| <= tolerance + relative_tolerance * max(|f|, |f_prev|)``. It
    returns False when the previous best design or objective is unavailable, or when a best
    objective is NaN or infinite. The decision is that of
    :func:`~designoptpy.point.objective_change_within_tolerance`.

    Parameters
    ----------
    state : PopulationState
        Generation state supplied by the population method.
    tolerance : float
        Absolute tolerance, finite and at least 0.
    relative_tolerance : float
        Tolerance relative to ``max(|f|, |f_prev|)``, finite and at least 0. The default 0 keeps the
        absolute rule. With ``tolerance=0`` and a positive value, a positive rescaling of the
        objective does not change the decision.

    Returns
    -------
    bool
        True when both best objectives are available and their change is within the tolerance.

    Raises
    ------
    TypeError
        A tolerance or a best objective is not one real number.
    ValueError
        A tolerance is negative or not finite. The check runs also without a previous best, so an
        invalid value fails in the first generation.

    Notes
    -----
    The relative branch divides the change and the allowance by ``max(|f|, |f_prev|)``, so values
    near the float64 limit cannot pass through ``inf <= inf``.

    The default criterion of a one-member population keeps the absolute rule. Select the relative
    test with ``convergence_function=best_objective_change`` and pass the tolerances through
    ``convergence_options``, for example
    ``convergence_options={"tolerance": 0.0, "relative_tolerance": 1e-8}``. A ``functools.partial``
    wrapper loses the identity that ``skip_infeasible_objectives`` requires.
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
    """Return the supplied designs and sampled missing rows, projected to the domain.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds and at most ``population_size`` initial designs.
    population_size : int
        Number of population rows, at least 1.
    generator : Generator
        Random generator of the default uniform draws, also passed to a custom sampler.
    sampling_function : PopulationSampler | None
        Sampler ``(problem, remaining, generator, sampling_options) -> rows`` of the missing rows.
        None draws uniform rows inside the bounds. Not called when no row is missing.
    sampling_options : Mapping[str, object]
        Options passed to the sampler.

    Returns
    -------
    FloatArray
        Projected population, shape (population_size, n_variables): the supplied designs first,
        then the sampled rows.

    Raises
    ------
    ValueError
        A bound is infinite, the initial designs exceed ``population_size``, or the sampler returns
        another shape or a non-finite value.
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
    """Return the excess that design comparisons read, shape (n_samples,).

    Under ``"feasible-first"`` it is the tolerance-adjusted excess of each row, zero exactly for a
    feasible row. Under ``"scalar-merit"`` it is zero, so the comparison reads only the merit.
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

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the run.
    designs : FloatArray
        Projected design rows, shape (n_rows, n_variables).
    skip_infeasible_objectives : bool
        True calls the constraints first and the objective only at the feasible rows. An infeasible
        row then has the unavailable merit positive infinity.
    retain_evaluations : bool
        True also returns the decomposition records, from the same callback batches.

    Returns
    -------
    values : FloatArray
        Merit of each row, shape (n_rows,).
    constraints : ConstraintValues
        Constraint values of each row, with source tolerances.
    records : EvaluationRecords | None
        One :class:`ObjectiveEvaluation` per row, with ``records[i].objective == values[i]``, and
        None at a skipped objective. None when ``retain_evaluations`` is False.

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

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the run.
    designs : FloatArray
        Projected design rows, shape (n_rows, n_variables).
    options : PopulationOptions
        Options of the run; they select the objective skip, the excess rule, and the records.

    Returns
    -------
    values : FloatArray
        Merit of each row, shape (n_rows,).
    excess : FloatArray
        Selection excess of each row (:func:`_selection_excess`), shape (n_rows,).
    violation : FloatArray
        Tolerance-adjusted excess of each row in both selection modes, shape (n_rows,). The
        objective-threshold test reads it, so it needs no other callback row.
    records : EvaluationRecords | None
        Decomposition record of each row, as :func:`_evaluate_batch` returns them.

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
    """Return whether the best member stops the run with OBJECTIVE_THRESHOLD.

    :attr:`PopulationOptions.objective_threshold` states the test. ``value`` is the merit of the
    best member, and ``violation`` is its tolerance-adjusted excess.
    """
    threshold = options.objective_threshold
    return bool(
        threshold > -np.inf and violation == 0.0 and np.isfinite(value) and value <= threshold
    )


def _validate_skipped_objectives(
    options: PopulationOptions, convergence_function: PopulationConvergence | None
) -> None:
    """Reject a convergence criterion that ``skip_infeasible_objectives`` does not support.

    Only the default criterion, :func:`population_objective_range`, and
    :func:`best_objective_change` read evaluated rows alone. Another criterion could read the
    unavailable values, so the method rejects it before any evaluation.

    Raises
    ------
    ValueError
        ``options.skip_infeasible_objectives`` is True and ``convergence_function`` is another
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

    ``reuse_evaluated_designs`` creates one store per run. The module docstring states the
    assumptions. The key of a design is ``(design + 0.0).tobytes()``: the addition turns -0.0 into
    +0.0, so the two equal zeros share a key. Projected rows are finite, so no NaN key occurs. A
    denied batch leaves the store unchanged. Memory grows with the number of distinct evaluated
    designs.

    Attributes
    ----------
    reused_rows : int
        Number of requested rows that the store served from an earlier observation, repeats inside
        one batch included.
    """

    def __init__(self, options: PopulationOptions) -> None:
        """Create an empty store for the excess rule, objective skip, and records of ``options``."""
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
        """Return the observation of each design and evaluate only the new distinct designs.

        The new distinct designs go to the evaluator as one batch, in their first batch order.

        Parameters
        ----------
        evaluator : ObjectiveEvaluator
            Evaluator of the run.
        designs : FloatArray
            Projected design rows, shape (n_rows, n_variables).
        generation : int
            Generation of this batch, at least 0. Generation 0 is the initial population.
        rows : IndexArray | None
            Row of each design in the candidate matrix of this generation, shape (n_rows,). None
            means ``0, 1, ..., n_rows - 1``.

        Returns
        -------
        values : FloatArray
            Merit of each design, shape (n_rows,).
        excess : FloatArray
            Selection excess of each design, shape (n_rows,).
        violation : FloatArray
            Tolerance-adjusted excess of each design, shape (n_rows,).
        reused : BoolArray
            True for a design served from an earlier observation, shape (n_rows,).
        origins : IndexArray
            Generation and candidate row of the observation of each design, shape (n_rows, 2). A new
            design names this generation and its own row.
        records : EvaluationRecords | None
            Decomposition record of the observation of each design, or None when
            ``retain_evaluations`` is False.

        Raises
        ------
        EvaluationBudgetExceededError
            The evaluation budget denied the batch of new designs.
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
    """Return where a design ranks strictly before another by the pair (excess, value).

    Equal pairs do not rank before each other, so a replacement needs a strict improvement.

    Parameters
    ----------
    values, other_values : FloatArray | float
        Scalars of the two designs, finite or positive infinity, broadcastable shapes.
    excess, other_excess : FloatArray | float
        Nonnegative excesses of the same shapes.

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

    ``numpy.lexsort`` is stable, so a tie keeps the first row, as ``numpy.argmin`` does when every
    excess is equal.
    """
    return int(np.lexsort((values, excess))[0])


def _domain_is_fixed(problem: OptimizationProblem) -> bool:
    """Return whether the bounds and integer restrictions leave exactly one design."""
    return bool(
        np.array_equal(problem.project(problem.bounds.lower), problem.project(problem.bounds.upper))
    )


def _fixed_domain_status(
    problem: OptimizationProblem, best_objective_value: float, *, objective_skipped: bool = False
) -> OptimizationStatus | None:
    """Return the stop status of a fixed domain, or None when a generation can change a design.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds.
    best_objective_value : float
        Evaluator scalar of the best initial row.
    objective_skipped : bool
        True when ``skip_infeasible_objectives`` skipped the objective of the best row.

    Returns
    -------
    OptimizationStatus | None
        None for a domain with more than one design. Otherwise NO_FINITE_CANDIDATE when the
        evaluated objective of the only design is not finite, and CONVERGED in every other case. A
        skipped objective gives CONVERGED; the final check then reports the infeasible design.
    """
    if not _domain_is_fixed(problem):
        return None
    if not np.isfinite(best_objective_value) and not objective_skipped:
        return OptimizationStatus.NO_FINITE_CANDIDATE
    return OptimizationStatus.CONVERGED


def _population_converged(values: FloatArray, tolerance: float) -> bool:
    """Return True when every value is finite and ``max(values) - min(values) <= tolerance``.

    A positive-infinity value (a barrier-rejected member) makes the range infinite or undefined, so
    the rule then returns False.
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
    """Apply the default or the supplied convergence criterion to one generation.

    The default criterion is :func:`_population_converged` for two or more members, and the change
    of the best objective for one member, with tolerance 1e-6 (``_SINGLETON_CHANGE_TOLERANCE``).
    For one member, an unavailable previous best or a best objective that is not finite gives
    False. The state is built only for a supplied
    criterion, so the default route copies no arrays. The module docstring explains why a positive
    excess blocks convergence.

    Parameters
    ----------
    values : FloatArray
        Objective values of the current population, shape (n_population,).
    tolerance : float
        Range tolerance of the default criterion for two or more members, at least 0.
    iteration : int
        Completed generation number.
    convergence_function : PopulationConvergence | None
        Supplied criterion, or None for the default criterion.
    convergence_options : Mapping[str, object]
        Keyword options of the criterion. The default criterion accepts only ``tolerance``, a finite
        real number at least 0, which replaces its tolerance for any population size.
    optimum_candidate, optimum_candidate_previous : FloatArray, FloatArray | None
        Best design after and before this generation.
    optimum_objective_value, optimum_objective_value_previous : float, float | None
        Best objective after and before this generation.
    population, population_previous : FloatArray, FloatArray | None
        Population after and before this generation.
    objective_value_population_previous : FloatArray | None
        Objective values of the previous population.
    constraint_excess : FloatArray
        Selection excess of the current population, shape (n_population,). A positive entry blocks
        convergence. A supplied criterion still runs in every generation, so a stateful criterion
        sees each generation.
    skip_infeasible_objectives : bool
        True when infeasible members have no evaluated objective. A positive excess then returns
        False without a call, and so does :func:`population_objective_range` with fewer than two
        members. The supported criteria have no state, so the skipped call changes no later verdict.

    Returns
    -------
    bool
        True when the criterion passes and no member has a positive excess.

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
    """Assemble a population result before the final feasibility check of the accounting boundary.

    Parameters
    ----------
    problem : OptimizationProblem
        Solved problem.
    best_point : FloatArray
        Best observed design, shape (n_variables,).
    best_objective_value : float
        Evaluator scalar at ``best_point``.
    status : OptimizationStatus
        Stop reason; the module docstring lists the statuses. CONVERGED and OBJECTIVE_THRESHOLD set
        ``success`` True before the final check.
    evaluator : ObjectiveEvaluator
        Evaluator of the run. The accounting boundary later replaces its row counts with the counts
        at the callback boundary.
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
        Bit-generator state before the first random draw, so that a caller can replay the run.
    reused_design_rows : int | None
        Rows served by the exact-design store, or None when the run kept no store.
    initial_population_evaluations : EvaluationRecords | None
        Decomposition records of the initial population, or None.
    final_evaluation : ObjectiveEvaluation | None
        Decomposition record of the observation of ``best_point``, or None.

    Returns
    -------
    PopulationOptimizationResult
        Result before the final feasibility check.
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
        OptimizationStatus.EVALUATIONS_COMPLETED: "Evaluated the only design in the box.",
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
    """Return the MAX_EVALUATIONS result of a run whose initial population batch was denied.

    No design has an objective value. The result holds the first planned row with a NaN objective,
    zero iterations, and the planned population as both initial and final population. The NaN
    objective tells the accounting boundary that no evaluated design exists, so it runs no
    constraint query and reports ``feasible=None``.

    Parameters
    ----------
    problem : OptimizationProblem
        Solved problem.
    population : FloatArray
        Planned initial population, shape (n_population, n_variables); not evaluated.
    error : EvaluationBudgetExceededError
        Budget denial of the initial batch; its callback kind enters the message.
    evaluator : ObjectiveEvaluator
        Evaluator of the run, for the row counts used so far.
    initial_rng_state : Mapping[str, Any]
        Bit-generator state before the first random draw.

    Returns
    -------
    PopulationOptimizationResult
        Result with ``success`` False and NaN objective values.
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
