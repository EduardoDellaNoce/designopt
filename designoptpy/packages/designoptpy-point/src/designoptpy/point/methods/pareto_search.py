# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Approximate a feasible nondominated archive with evolutionary population search.

The function accepts finite bounds and an objective callback returning at least two columns per
design row. It returns feasible archive designs and objectives, final population data, counts,
stopping evidence, and archive history. It minimizes the objective columns directly without
scalarization. It projects initial designs and offspring through the problem's design-domain
rules. The convergence test is the archive stall: the archive changed by at most
``front_tolerance`` for ``max_stall_iterations`` generations. This stop reports CONVERGED, and
success requires a nonempty archive after the final check. The stall test checks only that random
variation found no material archive change. It proves neither a complete front nor Pareto
stationarity (no feasible direction that improves every objective to first order). An optional
hypervolume target adds a second success: the run stops with OBJECTIVE_THRESHOLD when the
hypervolume of its archive reaches the target, and the checked archive must still reach it. An
iteration-budget stop reports MAX_ITERATIONS with success False; a nonempty archive
(``feasible`` True) then still marks usable tradeoffs.

The hypervolume of an archive is the measure of the objective-space region that the archive
dominates up to a reference point. It grows when the archive moves toward smaller objectives or
covers more of the front, so a target on it is a checkable success criterion.
:func:`pareto_hypervolume` computes it exactly.

A design dominates another when it is no worse in every objective and significantly better in at
least one. The function ranks feasible members by Pareto dominance and crowding distance.
Crowding distance favors objective-space coverage within each rank. It ranks infeasible members
after feasible members using the summed overall constraint violation. Tournament selection,
convex crossover, and Gaussian mutation produce offspring. The function ranks combined parents
and offspring to choose survivors. It keeps a separate feasible nondominated archive, optionally
limited by crowding distance. The search stops when the archive hypervolume reaches an optional
target, or after successive archive changes remain within front_tolerance. ParetoIteration
records the evaluated offspring and their raw objectives, the post-selection population, its
(n_population, n_objectives) values, violations, the updated archive, its hypervolume when a
target is set, and the archive change (``front_change``) and stall count
(``stall_iterations``) that the stall test reads.

When the problem ``evaluation_budget`` denies a callback batch, the run returns MAX_EVALUATIONS
with ``success`` False instead of raising. A denied initial population leaves no evaluated design:
the result holds the initial population without objective values or residuals, an empty archive,
and ``feasible`` None. A denied offspring batch keeps the population and archive of the last
completed generation; the interrupted generation has no record. A denied final archive check keeps
the unchecked archive with ``feasible`` None and keeps the loop status in ``solver_status``.

A finite objective span above the largest float raises ``ValueError``; rescale the objectives.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem, pareto_search, ParetoSearchOptions
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: np.column_stack((points[:, 0]**2, (points[:, 0]-1)**2)),
...     initial_design=[[0.0], [0.5], [1.0]], lower=[0.0], upper=[1.0],
... )
>>> result = pareto_search(problem, options=ParetoSearchOptions(
...     population_size=4, max_iterations=2, rng=7,
... ))
>>> from designoptpy.point import nondominated_mask
>>> bool(np.all(nondominated_mask(result.pareto_objectives)))
True
>>> archive_after_first_generation = result.history[0].pareto_designs

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import bisect
import copy
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import _domain_excess, account_evaluations
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import (
    ConstraintValues,
    OptimizationProblem,
    _as_real_scalar,
    _normalize_real_fields,
)
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    MultiobjectiveOptimizationResult,
    OptimizationStatus,
    ParetoIteration,
    ParetoStopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True)
class HypervolumeOptions:
    """Select faster forms of the exact hypervolume computation of :func:`pareto_hypervolume`.

    Both options are off by default, and the default computation (hypervolume by slicing
    objectives) stays bit-identical. Each option computes the same measure in exact arithmetic.
    Its floating-point value can differ in the last bits, because the terms of the sum and their
    order change. A value within rounding of a hypervolume target can therefore reach the target
    with one form and miss it with the other. The forms can also differ in availability (None),
    as each attribute states.

    Attributes
    ----------
    remove_contained_rows : bool
        Default False. True removes, in every cross-section of the slicing at every depth, the
        boxes that another box of the same cross-section contains, and reuses the previous
        cross-section measure when the remaining boxes did not change. A contained box adds no
        measure, and the cross-sections of successive slices are nested, so a contained box adds
        nothing to a later slice either. The recursion drops the last coordinate before each
        cross-section, so rows that are mutually nondominated in all objectives can still be
        contained there. Availability: a contained box no longer contributes a thin slice, so an
        input whose only slice below the normal float64 range comes from a contained box gives a
        value instead of None.
    incremental_three_objective_sweep : bool
        Default False. True replaces the slicing of three objectives (also the last three
        coordinates of the recursion for more objectives) by a dimension sweep: the boxes enter
        the cross-section in the order of their last extent, and the cross-section area is
        updated by the newly covered area of each box instead of a new two-dimensional sweep per
        slice. The cross-section is a staircase, the boxes of the cross-section that no other
        box contains, sorted by their first extent. The sweep makes ``O(n log n)``
        comparisons; each staircase insertion into a Python list moves up to ``n`` references,
        so the worst case is ``O(n**2)`` fast memory moves. Availability: the value is None when
        an area term of the update has positive factors and a product below the normal float64
        range, or when a slice product is below that range.
    """

    remove_contained_rows: bool = False
    incremental_three_objective_sweep: bool = False

    def __post_init__(self) -> None:
        """Validate that both options are booleans.

        The method has no explicit inputs. It reads the fields documented on
        :class:`HypervolumeOptions`.

        Returns
        -------
        None
            The method validates this HypervolumeOptions instance. It returns no value.

        Raises
        ------
        TypeError
            An option is not a boolean.
        """
        for name in ("remove_contained_rows", "incremental_three_objective_sweep"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")


@dataclass(frozen=True, slots=True, eq=False)
class ParetoSearchOptions(ImmutableArrayRecord):
    """Configure feasibility-aware nondominated population search.

    The defaults are 100 members, 100 generations, and the same offspring count as the
    population. The variation defaults are crossover_rate=0.8, per-coordinate mutation_rate=0.2,
    and mutation_scale=0.1 of the bound width. The search stops after ten successive archive
    changes no larger than front_tolerance=1e-6. history_limit and archive_size_limit are absent
    by default. Archive caps select representative points through crowding distance rather than
    certifying a complete front. No hypervolume target is set by default.

    Attributes
    ----------
    history_limit : int | None
        Maximum retained iteration records after stride thinning; None retains all selected records.
        A positive integer when supplied.
    history_stride : int
        The history retains the first and latest iterations and every stride-th iteration; it
        defaults to the full trace. A positive integer.
    archive_size_limit : int | None
        Optional maximum representative nondominated archive size, selected
        by crowding distance. None retains every nondominated point.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    population_size : int
        Number of candidate solutions maintained in the population. An integer of at least two.
    offspring_size : int | None
        Number of offspring generated per iteration, or ``None`` to match
        ``population_size``. A positive integer when supplied.
    crossover_rate : float
        Probability that a pair of parents produces offspring by crossover
        rather than being copied through unchanged.
    mutation_rate : float
        Per-coordinate probability of random mutation applied to offspring.
    mutation_scale : float
        Standard deviation (relative to the search-space extent) used when
        drawing mutation perturbations. Finite and nonnegative.
    max_stall_iterations : int
        Number of consecutive iterations without front improvement allowed
        before the search stops. A positive integer.
    front_tolerance : float
        Strict-dominance margin in each raw objective coordinate, also used as
        the maximum front-change distance counted as an unchanged archive.
        Front change is the larger maximum nearest-neighbor Euclidean distance
        in the two directions between raw objective fronts. Different front sizes
        count as changed. Crowding selection separately normalizes objective spans.
        Scaling an objective changes dominance and stalling; use coherent objective
        scales when choosing this shared tolerance.
    rng : Generator | int | None
        Random generator of the method's draws: a NumPy Generator, a nonnegative integer seed,
        or None for fresh operating-system entropy. The solver converts it with
        ``numpy.random.default_rng``. An integer seed creates a new generator at each solve.
    stop_callback : ParetoStopCallback | None
        Optional callback called after each iteration. A true return value requests termination.
    hypervolume_reference_point : FloatArray | None
        Reference point of the hypervolume target: one finite value per objective, in raw
        objective units. Rows that are not strictly below it in every objective add no
        hypervolume. Give it together with ``hypervolume_target``. Default None (no target).
    hypervolume_target : float | None
        Positive finite hypervolume, in the product of the objective units. After an archive
        update, including the initial archive, an archive hypervolume of at least this value stops
        the run with OBJECTIVE_THRESHOLD. The final hypervolume belongs to the checked archive, and
        success requires that it still reaches the target. Give it together with
        ``hypervolume_reference_point``. Default None (no target).
    hypervolume_options : HypervolumeOptions
        Form of the exact hypervolume computation of the target test. The default keeps the
        slicing computation bit-identical; see :class:`HypervolumeOptions` for the faster forms
        and their rounding and availability tradeoffs.
    skip_infeasible_objectives : bool
        Default False evaluates the objective and then the constraints of every design. True
        evaluates the constraints first and the objective only at the feasible designs, because
        ranking, selection, and the archive read only the violation of an infeasible design. The
        objective rows of infeasible designs are then unavailable (NaN) in
        ``population_objectives`` and ``final_population_objectives``, and ``counts.objective``
        counts only the evaluated rows. Contract: the objective callback must be row-independent,
        that is, the value of a row must not depend on the other rows of the batch, because the
        batch then holds only the feasible rows. With such a callback the designs, the random
        stream, the ranks, the survivors, and the archive stay the same. Other signals change: a
        budget can deny another batch, a non-finite objective at an infeasible design no longer
        raises, the callback order becomes constraints first, and a ``stop_callback`` that reads
        the unavailable objective rows can stop in another generation. Until the first feasible
        design, the objective column count is unknown, so the objective matrices then have zero
        columns. In the mapped Pareto workflow, the objective and the constraints share one
        cached model response, so the option adds model rows there; keep it off.
    offspring_sampling : {'per_child', 'batched'}
        Order of the random draws of the offspring. The default ``'per_child'`` builds one child
        at a time and draws a crossover factor, a tie break, or a mutation step only when the
        child needs it. ``'batched'`` draws the tournaments, tie breaks, crossover decisions and
        factors, mutation masks, and normal steps of all children as arrays, and discards the
        draws that a child does not need. Both give the same offspring distribution; the
        batched form makes about ten array operations per generation instead of about ten
        small calls per child. Tradeoff: the random stream changes, so a seeded run and an
        ``initial_rng_state`` replay give another run than with the default.
    """

    history_stride: int = 1
    history_limit: int | None = None
    archive_size_limit: int | None = None
    max_iterations: int = 100
    population_size: int = 100
    offspring_size: int | None = None
    crossover_rate: float = 0.8
    mutation_rate: float = 0.2
    mutation_scale: float = 0.1
    max_stall_iterations: int = 10
    front_tolerance: float = 1e-6
    rng: Generator | int | None = None
    stop_callback: ParetoStopCallback | None = None
    hypervolume_reference_point: FloatArray | None = None
    hypervolume_target: float | None = None
    hypervolume_options: HypervolumeOptions = HypervolumeOptions()
    skip_infeasible_objectives: bool = False
    offspring_sampling: Literal["per_child", "batched"] = "per_child"

    def __post_init__(self) -> None:
        """Validate population, variation, archive, retention, and hypervolume-target controls.

        The method requires nonnegative finite mutation scale and front tolerance.
        These values define mutation spread, significant dominance, and archive-change stopping.
        The method freezes the validated configuration before the solver generates candidates.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`ParetoSearchOptions`.

        Returns
        -------
        None
            The method validates and initializes this ParetoSearchOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError, ValueError
            A Pareto search control has an unsupported type or value. Only one of the two
            hypervolume-target controls is given, the target is not positive and finite, or the
            reference point is not a finite nonempty vector.
        """
        _normalize_real_fields(self)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if self.archive_size_limit is not None:
            validate_integer(self.archive_size_limit, "archive_size_limit", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.population_size, "population_size", minimum=2)
        if self.offspring_size is not None:
            validate_integer(self.offspring_size, "offspring_size", minimum=1)
        validate_integer(self.max_stall_iterations, "max_stall_iterations", minimum=1)
        for name in ("crossover_rate", "mutation_rate"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1].")
        if self.mutation_scale < 0.0 or not np.isfinite(self.mutation_scale):
            raise ValueError("mutation_scale must be finite and nonnegative.")
        if self.front_tolerance < 0.0 or not np.isfinite(self.front_tolerance):
            raise ValueError("front_tolerance must be finite and nonnegative.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        if (self.hypervolume_reference_point is None) != (self.hypervolume_target is None):
            raise ValueError(
                "hypervolume_reference_point and hypervolume_target must be given together."
            )
        if self.hypervolume_target is not None:
            if not (np.isfinite(self.hypervolume_target) and self.hypervolume_target > 0.0):
                raise ValueError("hypervolume_target must be positive and finite.")
            reference = _exact_float_values(
                self.hypervolume_reference_point, "hypervolume_reference_point"
            )
            if reference.ndim != 1 or reference.size == 0 or not np.all(np.isfinite(reference)):
                raise ValueError("hypervolume_reference_point must be a finite nonempty vector.")
            object.__setattr__(self, "hypervolume_reference_point", reference)
        if not isinstance(self.hypervolume_options, HypervolumeOptions):
            raise TypeError("hypervolume_options must be a HypervolumeOptions record.")
        if not isinstance(self.skip_infeasible_objectives, bool):
            raise TypeError("skip_infeasible_objectives must be a boolean.")
        object.__setattr__(
            self,
            "offspring_sampling",
            parse_choice(
                self.offspring_sampling, ("per_child", "batched"), name="offspring_sampling"
            ),
        )
        ImmutableArrayRecord.__post_init__(self)


@account_evaluations
def pareto_search(
    problem: OptimizationProblem, *, options: ParetoSearchOptions | None = None
) -> MultiobjectiveOptimizationResult:
    """Approximate a bounded feasible Pareto front with evolutionary population comparisons.

    The function requires at least two finite objective columns per evaluated design row. It
    projects supplied and sampled initial designs, ranks them by feasibility and dominance, and
    evolves bounded offspring. It returns the feasible nondominated archive, final population,
    residuals, counts, and generation history. It rechecks the returned archive against bounds,
    integer restrictions, and original residual constraints, and removes rows failing this
    independent final check. Two stops are a success when the checked archive is nonempty: the
    archive stall, the convergence test of this search (CONVERGED), and an optional hypervolume
    target (``options.hypervolume_target``) that the checked archive still reaches
    (OBJECTIVE_THRESHOLD). The stall test checks only that the archive stopped changing. It
    proves neither a complete front nor Pareto stationarity. With a target, a stall before the
    target still reports CONVERGED; a caller that requires the target reads OBJECTIVE_THRESHOLD.
    An iteration-budget stop reports MAX_ITERATIONS; a nonempty archive (``feasible`` True) then
    marks usable tradeoffs without convergence. A batch that the problem ``evaluation_budget``
    denies ends the run with MAX_EVALUATIONS (see the module docstring); this budget stop is
    never a success either.

    A design dominates another when it is no worse in every objective and better in at least one.
    The archive stores feasible tradeoffs found so far.
    Crowding distance measures nearby objective gaps and favors less crowded tradeoffs.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : ParetoSearchOptions | None
        Population size, generation budget, mutation scale, archive
        tolerance, and random generator controls; source constraints retain their tolerances.
        :class:`ParetoSearchOptions` defaults apply when omitted.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Nondominated feasible designs/objectives, final population data,
        termination status, evaluation counts, and generation archive history.
        ``success`` is True only for CONVERGED or OBJECTIVE_THRESHOLD with a nonempty checked
        archive. Status:

        - CONVERGED: the archive changed by at most ``front_tolerance`` for
          ``max_stall_iterations`` generations (the archive stall), and rows passed the final
          check.
        - OBJECTIVE_THRESHOLD: the archive hypervolume reached the target, and the checked
          archive still reaches it.
        - FINAL_OBJECTIVE_THRESHOLD_FAILED: the target was reached, but the final check removed
          rows and the hypervolume of the remaining archive is below the target.
        - INFEASIBLE: the run stalled or reached the target, but the final check removed every
          row.
        - STOPPED, MAX_ITERATIONS, or MAX_EVALUATIONS (the evaluation budget denied a batch).

        With a target, ``final_hypervolume`` holds the hypervolume of the returned archive and
        each history record holds the hypervolume of its archive. After a denied initial
        population, ``final_population_objectives`` has zero columns,
        ``final_population_constraints`` is None, and ``qualification_available`` is False.
        After a denied final archive check, ``qualification_available`` is False and
        ``solver_status`` keeps the loop status.

    Raises
    ------
    ValueError
        The bounds are not finite, there are more initial designs than ``population_size``, the
        objective has fewer than two columns, the hypervolume reference point has another length
        than the objective rows, or the span of an objective column in a ranked front exceeds the
        float64 range (rescale the objectives).
    """

    options = ParetoSearchOptions() if options is None else options
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("pareto_search requires finite bounds.")
    if problem.initial_design.shape[0] > options.population_size:
        raise ValueError("initial designs cannot exceed population_size.")
    # Convert the rng control once and keep the state before the first draw for replay.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    population = _initial_population(problem, options.population_size, generator)
    skip_infeasible = options.skip_infeasible_objectives
    try:
        if skip_infeasible:
            # Constraints first: the objective runs only at the feasible designs.
            constraints = _constraint_values(problem, population)
            objectives = _feasible_objective_values(problem, population, constraints, None)
        else:
            objectives = _objective_values(problem, population)
        # Without a feasible design, a skipped objective has no known column count yet.
        objective_columns: int | None = (
            objectives.shape[1] if not skip_infeasible or np.any(constraints.feasible()) else None
        )
        if objective_columns is not None and objective_columns < 2:
            raise ValueError("pareto_search requires at least two objective columns.")
        if not skip_infeasible:
            constraints = _constraint_values(problem, population)
    except EvaluationBudgetExceededError as error:
        # The initial population has no complete evaluation, so no design can be ranked,
        # archived, or qualified.
        return MultiobjectiveOptimizationResult(
            problem=problem,
            pareto_designs=np.empty((0, problem.bounds.dimension)),
            pareto_objectives=np.empty((0, 0)),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message=(
                f"Evaluation budget denied a {error.callback_kind} batch of {error.requested_rows} "
                "rows of the initial population; no design was evaluated."
            ),
            n_iterations=0,
            counts=EvaluationCounts(),
            final_population=population,
            final_population_objectives=np.empty((population.shape[0], 0)),
            final_population_constraints=None,
            qualification_available=False,
            initial_feasible_design=problem.initial_design.copy(),
            initial_rng_state=initial_rng_state,
        )
    objective_count = (
        int(np.count_nonzero(constraints.feasible())) if skip_infeasible else population.shape[0]
    )
    constraint_count = population.shape[0] if problem.constraints is not None else 0
    archive_designs, archive_objectives = _update_archive(
        np.empty((0, problem.bounds.dimension)),
        np.empty((0, objectives.shape[1])),
        population,
        objectives,
        constraints,
        None,  # Preserve each constraint source's feasibility tolerance.
        options.front_tolerance,
        options.archive_size_limit,
    )
    history: list[ParetoIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    stall_iterations = 0
    offspring_size = (
        options.population_size if options.offspring_size is None else options.offspring_size
    )
    reference_point = options.hypervolume_reference_point
    target = options.hypervolume_target
    if (
        reference_point is not None
        and objective_columns is not None
        and reference_point.shape[0] != objective_columns
    ):
        raise ValueError("hypervolume_reference_point must hold one value per objective column.")

    def archive_hypervolume(archive: FloatArray) -> float | None:
        """Return the hypervolume of archive objective rows, or None without a target.

        Parameters
        ----------
        archive : FloatArray
            Archive objective rows, shape (n_archive, n_objectives).

        Returns
        -------
        float | None
            Hypervolume up to the reference point. None without a target, and None when the
            measure exceeds the float64 range. An empty archive, also one whose objective
            column count is not known yet, has the hypervolume 0.
        """
        if reference_point is None:
            return None
        if archive.shape[0] == 0:
            return 0.0
        return pareto_hypervolume(archive, reference_point, options=options.hypervolume_options)

    def reaches_target(hypervolume: float | None) -> bool:
        """Return whether an available hypervolume reaches the configured target.

        Parameters
        ----------
        hypervolume : float | None
            Archive hypervolume. None is unavailable and never reaches a target.

        Returns
        -------
        bool
            True when a target is set and the hypervolume is at least the target.
        """
        return target is not None and hypervolume is not None and hypervolume >= target

    # The hypervolume is a function of the archive rows, so an unchanged archive reuses it.
    last_hypervolume = archive_hypervolume(archive_objectives)
    if reaches_target(last_hypervolume):
        status = OptimizationStatus.OBJECTIVE_THRESHOLD
        message = "The initial archive reached the hypervolume target."

    try:
        # Ranks and crowding of the current population; the first generation ranks it here.
        ranks: np.ndarray | None = None
        crowding: FloatArray | None = None
        for iteration in range(1, options.max_iterations + 1):
            if status is OptimizationStatus.OBJECTIVE_THRESHOLD:
                break
            if ranks is None or crowding is None:
                ranks, crowding = _constrained_ranking(
                    objectives,
                    constraints,
                    None,  # Preserve source tolerances when ranking feasible members.
                    options.front_tolerance,
                )
            offspring = (
                _offspring if options.offspring_sampling == "per_child" else _batched_offspring
            )(problem, population, ranks, crowding, offspring_size, options, generator)
            if skip_infeasible:
                offspring_constraints = _constraint_values(problem, offspring)
                offspring_objectives = _feasible_objective_values(
                    problem, offspring, offspring_constraints, objective_columns
                )
                objective_count += int(np.count_nonzero(offspring_constraints.feasible()))
            else:
                offspring_objectives = _objective_values(problem, offspring)
                objective_count += offspring.shape[0]
            if objective_columns is None and offspring_objectives.shape[1] > 0:
                # The first feasible design sets the column count. The earlier objective rows
                # are all infeasible, so they become unavailable rows of that width.
                objective_columns = offspring_objectives.shape[1]
                if objective_columns < 2:
                    raise ValueError("pareto_search requires at least two objective columns.")
                if reference_point is not None and reference_point.shape[0] != objective_columns:
                    raise ValueError(
                        "hypervolume_reference_point must hold one value per objective column."
                    )
                objectives = np.full((population.shape[0], objective_columns), np.nan)
                archive_objectives = np.empty((0, objective_columns))
            if offspring_objectives.shape[1] != objectives.shape[1]:
                raise ValueError("objective column count changed between evaluations.")
            if not skip_infeasible:
                offspring_constraints = _constraint_values(problem, offspring)
            constraint_count += offspring.shape[0] if problem.constraints is not None else 0
            combined_population = np.vstack((population, offspring))
            combined_objectives = np.vstack((objectives, offspring_objectives))
            combined_constraints = ConstraintValues(
                np.vstack((constraints.inequality, offspring_constraints.inequality)),
                np.vstack((constraints.equality, offspring_constraints.equality)),
                inequality_tolerance=constraints.inequality_tolerance,
                equality_tolerance=constraints.equality_tolerance,
            )
            combined_ranks, combined_crowding = _constrained_ranking(
                combined_objectives,
                combined_constraints,
                None,
                options.front_tolerance,
            )
            order = np.lexsort((-combined_crowding, combined_ranks))
            selected = order[: options.population_size]
            # Fancy indexing returns new arrays, so these rows are independent of the batch.
            population = combined_population[selected]
            objectives = combined_objectives[selected]
            constraints = ConstraintValues(
                combined_constraints.inequality[selected],
                combined_constraints.equality[selected],
                inequality_tolerance=constraints.inequality_tolerance,
                equality_tolerance=constraints.equality_tolerance,
            )
            # Selection takes complete lower fronts first, and infeasible survivors are a prefix
            # of the sorted violations. Every dominator of a survivor therefore survives, so the
            # survivor ranks equal the combined ranks. The crowding distance depends on the front
            # members, so it is recomputed on the survivors.
            ranks = combined_ranks[selected]
            crowding = _crowding_values(objectives, constraints, ranks, None)
            previous_front = archive_objectives.copy()
            archive_designs, archive_objectives = _update_archive(
                archive_designs,
                archive_objectives,
                offspring,
                offspring_objectives,
                offspring_constraints,
                None,  # Preserve source tolerances when adding observations to the archive.
                options.front_tolerance,
                options.archive_size_limit,
            )
            front_change = _front_change(previous_front, archive_objectives)
            stall_iterations = (
                stall_iterations + 1 if front_change <= options.front_tolerance else 0
            )
            # Rank zero among the feasible survivors is their nondominated mask.
            current_nondominated = constraints.feasible() & (ranks == 0)
            hypervolume = (
                last_hypervolume
                if np.array_equal(previous_front, archive_objectives)
                else archive_hypervolume(archive_objectives)
            )
            last_hypervolume = hypervolume
            history.append(
                ParetoIteration(
                    iteration=iteration,
                    # The record stores its own read-only snapshot of each array.
                    offspring=offspring,
                    offspring_objectives=offspring_objectives,
                    front_change=float(front_change),
                    stall_iterations=stall_iterations,
                    population=population,
                    population_objectives=objectives,
                    population_violations=constraints.total_violation(),
                    nondominated=current_nondominated,
                    pareto_designs=archive_designs,
                    pareto_objectives=archive_objectives,
                    hypervolume=hypervolume,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if reaches_target(hypervolume):
                status = OptimizationStatus.OBJECTIVE_THRESHOLD
                message = "The archive hypervolume reached the target."
                break
            if stall_iterations >= options.max_stall_iterations and archive_designs.shape[0]:
                # The archive stall is the convergence test of this search. It shows only that
                # random variation made no material progress, not that the front is complete.
                status = OptimizationStatus.CONVERGED
                message = "The nondominated archive remained within tolerance (archive stall)."
                break
    except EvaluationBudgetExceededError as error:
        # A budget stop keeps the population and archive of the last completed generation.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = (
            f"Evaluation budget denied a {error.callback_kind} batch of "
            f"{error.requested_rows} rows; "
            "the result keeps the population and archive of the last completed generation."
        )

    # Recheck the returned archive with fresh constraint rows. A denied check leaves the archive
    # unqualified: feasibility is unavailable, and solver_status keeps the loop status.
    loop_status = status
    qualification_available = True
    # Largest raw excess over the returned archive rows; None for an empty or unchecked archive.
    constraint_violation: float | None = None
    if archive_designs.shape[0]:
        try:
            archive_constraints = _constraint_values(problem, archive_designs)
        except EvaluationBudgetExceededError:
            qualification_available = False
            status = OptimizationStatus.MAX_EVALUATIONS
            message += " The evaluation budget denied the final feasibility check of the archive."
        else:
            if problem.constraints is not None:
                constraint_count += archive_designs.shape[0]
            qualified = problem.domain_contains(archive_designs) & archive_constraints.feasible()
            raw_excess = np.maximum(
                archive_constraints.violation(0.0), _domain_excess(problem, archive_designs)
            )
            if not np.all(qualified):
                archive_designs = archive_designs[qualified]
                archive_objectives = archive_objectives[qualified]
                last_hypervolume = archive_hypervolume(archive_objectives)
            if np.any(qualified):
                constraint_violation = float(np.max(raw_excess[qualified]))

    # The archive stall and a hypervolume target that the checked archive still reaches are a
    # success. A budget or callback stop is never a success. A nonempty archive after such a stop
    # remains usable evidence through the feasible property, not through success.
    final_hypervolume = last_hypervolume if qualification_available else None
    if status in (OptimizationStatus.OBJECTIVE_THRESHOLD, OptimizationStatus.CONVERGED):
        if archive_designs.shape[0] == 0:
            status = OptimizationStatus.INFEASIBLE
            message = "No feasible point was found; the Pareto archive is empty."
        elif status is OptimizationStatus.OBJECTIVE_THRESHOLD and not reaches_target(
            final_hypervolume
        ):
            status = OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED
            message = (
                "The final archive check removed rows, and the hypervolume of the remaining "
                "archive is below the target."
            )
    success = archive_designs.shape[0] > 0 and status in (
        OptimizationStatus.CONVERGED,
        OptimizationStatus.OBJECTIVE_THRESHOLD,
    )
    return MultiobjectiveOptimizationResult(
        problem=problem,
        pareto_designs=archive_designs,
        pareto_objectives=archive_objectives,
        status=status,
        solver_status=None if qualification_available else loop_status,
        success=success,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=objective_count,
            constraints=constraint_count,
        ),
        final_population=population,
        final_population_objectives=objectives,
        final_population_constraints=constraints,
        qualification_available=qualification_available,
        initial_feasible_design=problem.initial_design.copy(),
        history=tuple(history),
        constraint_violation=constraint_violation,
        initial_rng_state=initial_rng_state,
        final_hypervolume=final_hypervolume,
        hypervolume_reference_point=reference_point,
        objective_threshold=target,
    )


def nondominated_mask(objectives: ArrayLike, *, tolerance: float = 0.0) -> np.ndarray:
    """Return the minimization nondominance mask for an objective-row matrix.

    The function requires finite rows and a finite nonnegative strict-improvement tolerance.
    A competing row must be exactly no worse in every objective and better beyond
    tolerance in at least one.
    Equal rows stay nondominated.
    Exact weak dominance keeps the comparison relation acyclic while tolerance
    controls significant improvement.

    Weak dominance means no worse in every objective.
    Acyclic means these comparisons cannot return through a chain to the starting row.

    Parameters
    ----------
    objectives : array_like
        Objective values with one sample per row, one objective per column.
    tolerance : float
        Nonnegative margin for strict improvement. Another row must be no
        worse in every objective with exact weak dominance and better by more
        than this margin in at least one objective to dominate a candidate.

    Returns
    -------
    np.ndarray
        One-dimensional Boolean mask with ``True`` for each nondominated input
        row and ``False`` for each dominated row.
    """

    values = as_float_array(objectives, name="objectives")
    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("objectives must be a nonempty sample-major matrix.")
    if not np.all(np.isfinite(values)):
        raise ValueError("objectives must contain only finite values.")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    # A row never dominates itself, so every row can compete with every row, itself included.
    mask: np.ndarray = _dominator_counts(values, values, tolerance) == 0
    return mask


_DOMINANCE_BLOCK_PAIRS = 2**20
"""Largest number of competitor-candidate pairs that one dominance block compares at once."""


def _dominator_counts(
    competitors: FloatArray, candidates: FloatArray, tolerance: float
) -> np.ndarray:
    """Count, for each candidate row, the competitor rows that dominate it.

    A competitor dominates a candidate when it is exactly no worse in every objective (weak
    dominance) and better by more than ``tolerance`` in at least one objective. A row never
    dominates itself, because ``value < value - tolerance`` is false for ``tolerance >= 0``.
    Equal rows therefore do not dominate each other.

    The function builds the pairwise relation one objective column at a time: a weak matrix
    accumulates ``competitor <= candidate`` with a logical and, and a strict matrix accumulates
    ``competitor < candidate - tolerance`` with a logical or. A pair is a dominance when both
    hold. The work is ``O(n_competitors * n_candidates * n_objectives)`` comparisons in
    ``n_objectives`` array passes per block. Blocks of competitor rows keep each pairwise matrix
    at about ``_DOMINANCE_BLOCK_PAIRS`` entries.

    Parameters
    ----------
    competitors : FloatArray
        Objective rows that can dominate, shape (n_competitors, n_objectives).
    candidates : FloatArray
        Objective rows that can be dominated, shape (n_candidates, n_objectives).
    tolerance : float
        Nonnegative margin of strict improvement.

    Returns
    -------
    np.ndarray
        Integer count of dominating competitors per candidate, shape (n_candidates,). Zero
        marks a candidate that no competitor dominates.
    """
    counts = np.zeros(candidates.shape[0], dtype=np.int64)
    if competitors.shape[0] == 0 or candidates.shape[0] == 0:
        return counts
    shifted = candidates - tolerance
    block_size = max(1, _DOMINANCE_BLOCK_PAIRS // candidates.shape[0])
    for start in range(0, competitors.shape[0], block_size):
        block = competitors[start : start + block_size]
        weakly_better = np.ones((block.shape[0], candidates.shape[0]), dtype=bool)
        strictly_better = np.zeros_like(weakly_better)
        for column in range(candidates.shape[1]):
            # Exact weak dominance keeps the relation acyclic. The tolerance only decides
            # whether a strict improvement is large enough.
            weakly_better &= block[:, column, None] <= candidates[None, :, column]
            strictly_better |= block[:, column, None] < shifted[None, :, column]
        counts += np.count_nonzero(weakly_better & strictly_better, axis=0)
    return counts


_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
"""Smallest positive normal float64; a smaller positive value has lost significand bits."""


def pareto_hypervolume(
    objectives: ArrayLike,
    reference_point: ArrayLike,
    *,
    options: HypervolumeOptions | None = None,
) -> float | None:
    """Return the hypervolume that minimized objective rows dominate up to a reference point.

    The hypervolume is the measure (length, area, volume, and so on) of the objective-space region
    of the points ``z`` with ``row <= z <= reference_point`` in every objective, for at least one
    row. A row that is not strictly below the reference point in every objective adds nothing. An
    input without such a row gives 0. The value grows when rows move toward smaller objectives or
    cover more of a front, so it measures the quality of a Pareto archive.

    The computation is exact up to floating-point rounding; it uses no sampling.

    - One objective: the largest distance to the reference point.
    - Two objectives: the rows are sorted by their distance in the last objective, and the
      covered area is a sum of rectangles (a sweep).
    - Three or more objectives: the region is cut into slices along the last objective. The rows
      that reach a slice cover it, and its cross-section is the hypervolume of those rows in the
      other objectives. This method is hypervolume by slicing objectives (HSO). Its work grows
      like ``n**(m-1) log n`` for ``n`` rows and ``m`` objectives, so it suits small archives
      or few objectives.

    :class:`HypervolumeOptions` selects two faster forms of the same measure: removal of
    contained boxes from every cross-section, and an incremental dimension sweep for three
    objectives. Both are off by default.

    Parameters
    ----------
    objectives : array_like of shape (n_rows, n_objectives)
        Finite minimized objective rows. Integer data must have magnitudes of at most ``2**53``,
        so that its float64 conversion is exact.
    reference_point : array_like of shape (n_objectives,)
        Finite reference point, in the units of the objectives, with the same integer rule.
    options : HypervolumeOptions | None
        Form of the computation. None uses the defaults of :class:`HypervolumeOptions`, the
        slicing computation.

    Returns
    -------
    float | None
        Hypervolume in the product of the objective units. None means unavailable: a distance to
        the reference point or the measure exceeds the float64 range, or a scaled distance, a
        partial product, or the measure falls below the normal float64 range, where measure can
        be lost.

    Raises
    ------
    ValueError
        The objectives are not a finite matrix with at least one column, the reference point is
        not a finite vector with one value per objective, or integer data exceeds ``2**53`` in
        magnitude.

    Notes
    -----
    Before the products, the distances to the reference point of each objective are scaled by a
    power of two, so that their largest value lies in [0.5, 1). A power-of-two scaling is exact,
    so it changes no rounding, and the scale factor returns exactly at the end. It keeps a thin
    box from underflowing in an intermediate product: one row at the distances ``2**-600``,
    ``2**-600``, and ``2**500`` from the reference point has the hypervolume ``2**-700``, but
    the unscaled cross-section ``2**-1200`` is below the smallest float64 value. The same
    scaling prevents an intermediate overflow. It cannot help a row whose distance is more than
    about ``2**1021`` times smaller than the largest distance of its objective, or a slice whose
    product falls below the normal float64 range. Such a contribution would be lost or rounded
    without a bound, so the function returns None instead of a value that is too small. Tradeoff:
    a front with one such extreme row gives None, even when that row adds a negligible share.

    Examples
    --------
    >>> pareto_hypervolume([[1.0, 3.0], [2.0, 1.0]], [4.0, 4.0])
    7.0
    """

    values = _exact_float_values(objectives, "objectives")
    reference = _exact_float_values(reference_point, "reference_point")
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("objectives must be a matrix with at least one objective column.")
    if reference.shape != (values.shape[1],):
        raise ValueError("reference_point must hold one value per objective column.")
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(reference))):
        raise ValueError("objectives and reference_point must be finite.")
    covering = np.all(values < reference, axis=1)
    if not np.any(covering):
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        distances = reference[None, :] - values[covering]
    if not np.all(np.isfinite(distances)):
        return None
    # Scale each objective by a power of two, so the scaled products cannot overflow.
    _, exponents = np.frexp(np.max(distances, axis=0))
    with np.errstate(under="ignore"):
        scaled = np.ldexp(distances, -exponents[None, :])
    if np.any(scaled < _SMALLEST_NORMAL):
        return None
    scaled_measure = _dominated_measure(scaled, options or HypervolumeOptions())
    if scaled_measure is None:
        return None
    with np.errstate(over="ignore", under="ignore"):
        measure = float(np.ldexp(scaled_measure, int(np.sum(exponents))))
    if not np.isfinite(measure) or measure < _SMALLEST_NORMAL:
        return None
    return measure


def _exact_float_values(value: ArrayLike | None, name: str) -> FloatArray:
    """Convert real data to float64 and reject integers that the conversion would round.

    Parameters
    ----------
    value : array_like | None
        Real data. Integer data must have magnitudes of at most ``2**53``.
    name : str
        Argument name used in errors.

    Returns
    -------
    FloatArray
        Independent float64 copy with the input shape.

    Raises
    ------
    ValueError
        The data is missing or complex, or integer data exceeds ``2**53`` in magnitude.

    Notes
    -----
    A float64 value has a 53-bit significand. It represents every integer of magnitude at most
    ``2**53`` exactly, and it rounds some larger integers.
    """
    if value is None:
        raise ValueError(f"{name} is required.")
    array = np.asarray(value)
    if array.dtype.kind in "iu" and array.size:
        limit = 2**53
        if np.any(array > limit) or (array.dtype.kind == "i" and np.any(array < -limit)):
            raise ValueError(
                f"{name} holds integers beyond 2**53 in magnitude; their float64 conversion is "
                "inexact."
            )
    return np.array(as_float_array(array, name=name), dtype=np.float64)


def _dominated_measure(extents: FloatArray, options: HypervolumeOptions) -> float | None:
    """Return the measure of the union of the origin-anchored boxes ``[0, extents[i]]``.

    Parameters
    ----------
    extents : FloatArray
        Positive box extents, shape (n_boxes, n_dimensions), with at least one box and one
        dimension.
    options : HypervolumeOptions
        Form of the computation: plain slicing (default), removal of contained boxes from each
        cross-section, or the incremental sweep for three dimensions.

    Returns
    -------
    float | None
        Measure of the union of the boxes. None when a positive slice product falls below the
        normal float64 range, because its contribution can be lost.

    Notes
    -----
    The boxes are sorted by their last extent in descending order. Between the levels ``L[i]``
    and ``L[i+1]`` of the last coordinate, exactly the boxes ``0..i`` reach the slice. The slice
    measure is its thickness times the union measure of those boxes in the other coordinates. In
    two dimensions, that cross-section is the running maximum of the first extent.

    With ``options.remove_contained_rows``, the slice loop keeps only the boxes of the
    cross-section that no other box of the same cross-section contains. Each box enters the
    cross-section before the slice of its level is measured, also when it ties with the next
    level. A new box that a kept box contains changes nothing, and the slice reuses the previous
    cross-section measure. Otherwise the new box removes the kept boxes that it contains. With
    ``options.incremental_three_objective_sweep``, three dimensions use
    :func:`_three_dimension_sweep`.
    """
    if extents.shape[1] == 1:
        return float(np.max(extents[:, 0]))
    if extents.shape[1] == 3 and options.incremental_three_objective_sweep:
        return _three_dimension_sweep(extents)
    ordered = extents[np.argsort(-extents[:, -1], kind="stable")]
    levels = ordered[:, -1]
    thickness = levels - np.append(levels[1:], 0.0)
    if extents.shape[1] == 2:
        with np.errstate(under="ignore"):
            slices = thickness * np.maximum.accumulate(ordered[:, 0])
        if np.any((thickness > 0.0) & (slices < _SMALLEST_NORMAL)):
            return None
        return float(np.sum(slices))
    measure = 0.0
    if not options.remove_contained_rows:
        for index in np.flatnonzero(thickness > 0.0):
            section = _dominated_measure(ordered[: index + 1, :-1], options)
            if section is None:
                return None
            product = float(thickness[index]) * section
            if product < _SMALLEST_NORMAL:
                return None
            measure += product
        return measure
    # The cross-sections are nested: a box that another box contains adds nothing to this
    # slice or to a later one, so only the uncontained boxes enter the recursion.
    kept = np.empty((0, extents.shape[1] - 1), dtype=np.float64)
    kept_section: float | None = None
    changed = False
    for position in range(ordered.shape[0]):
        box = ordered[position, :-1]
        if not np.any(np.all(kept >= box, axis=1)):
            kept = np.vstack((kept[~np.all(kept <= box, axis=1)], box))
            changed = True
        if thickness[position] > 0.0:
            if changed:
                kept_section = _dominated_measure(kept, options)
                changed = False
            if kept_section is None:
                return None
            product = float(thickness[position]) * kept_section
            if product < _SMALLEST_NORMAL:
                return None
            measure += product
    return measure


def _three_dimension_sweep(extents: FloatArray) -> float | None:
    """Return the measure of a union of three-dimensional origin-anchored boxes by a sweep.

    Behavior. The function takes positive box extents of shape (n_boxes, 3). It returns the
    measure of the union of the boxes ``[0, extents[i]]``, or None when a term of the
    computation falls below the normal float64 range, where measure can be lost.

    Theory. This is the dimension-sweep method for three dimensions. The boxes enter in the
    descending order of their last extent. The cross-section of the slice below the level of a
    box is the union of the rectangles ``[0, x] x [0, y]`` of the boxes that entered so far. The
    function keeps this cross-section as a staircase: the rectangles that no other rectangle
    contains, sorted by ascending ``x``, which then have descending ``y``. Its area is the sum
    of ``(x_j - x_previous) * y_j``. A new rectangle ``(a, b)`` that a staircase rectangle
    contains adds no area. Otherwise it covers the new area ``(x_j - x_previous) * (b - y_j)``
    above each staircase rectangle that it contains, plus ``(a - x_last) * (b - y_next)`` up to
    its own ``a``. Here ``x_last`` is the right edge of the last contained rectangle (or of the
    rectangle before them), and ``y_next`` is the height of the next staircase rectangle (0 when
    none). The contained rectangles then leave the staircase. Each slice adds its thickness
    times the current area. The work is ``O(n log n)`` comparisons with binary searches,
    instead of one two-dimensional sweep per slice.

    Availability. An area term whose two factors are positive but whose product is below the
    normal float64 range has lost measure, so the function returns None. A slice product below
    that range also gives None, as in the slicing computation.

    Parameters
    ----------
    extents : FloatArray
        Positive box extents, shape (n_boxes, 3), with at least one box.

    Returns
    -------
    float | None
        Measure of the union of the boxes, or None when a term falls below the normal range.
    """
    ordered = extents[np.argsort(-extents[:, -1], kind="stable")]
    levels = ordered[:, -1]
    thickness = levels - np.append(levels[1:], 0.0)
    # The staircase: ascending x with descending y.
    xs: list[float] = []
    ys: list[float] = []
    area = 0.0
    measure = 0.0
    for index in range(ordered.shape[0]):
        a, b = float(ordered[index, 0]), float(ordered[index, 1])
        first_wider = bisect.bisect_left(xs, a)
        if not (first_wider < len(xs) and ys[first_wider] >= b):
            # The new rectangle contains the staircase rectangles with x <= a and y <= b. They
            # form the index range [first_contained, end), because y descends.
            end = bisect.bisect_right(xs, a)
            first_contained = end
            while first_contained > 0 and ys[first_contained - 1] <= b:
                first_contained -= 1
            left = xs[first_contained - 1] if first_contained > 0 else 0.0
            # Python float products underflow silently, so the test below sees every loss.
            for position in range(first_contained, end):
                width, height = xs[position] - left, b - ys[position]
                if width > 0.0 and height > 0.0 and width * height < _SMALLEST_NORMAL:
                    return None
                area += width * height
                left = xs[position]
            next_height = ys[end] if end < len(ys) else 0.0
            width, height = a - left, b - next_height
            if width > 0.0 and height > 0.0 and width * height < _SMALLEST_NORMAL:
                return None
            area += width * height
            xs[first_contained:end] = [a]
            ys[first_contained:end] = [b]
        if thickness[index] > 0.0:
            product = float(thickness[index]) * area
            if product < _SMALLEST_NORMAL:
                return None
            measure += product
    return measure


def _initial_population(
    problem: OptimizationProblem, population_size: int, generator: Generator
) -> FloatArray:
    """Fill missing initial population rows with bounded uniform samples.

    The function appends samples to the supplied designs, then projects every row through the
    problem's domain rules. It returns population_size rows while preserving valid supplied
    seeds.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds and at most ``population_size`` initial designs.
    population_size : int
        Positive number of population rows.
    generator : Generator
        Random generator of the uniform draws.

    Returns
    -------
    FloatArray
        Projected population, shape (population_size, n_variables): the supplied designs
        first, then the samples. Projection clips to the bounds and rounds integer coordinates.
    """
    remaining = population_size - problem.initial_design.shape[0]
    sampled = generator.uniform(
        problem.bounds.lower,
        problem.bounds.upper,
        size=(remaining, problem.bounds.dimension),
    )
    return problem.project(np.vstack((problem.initial_design, sampled)))


def _objective_values(problem: OptimizationProblem, points: FloatArray) -> FloatArray:
    """Return a finite objective matrix with one row per supplied design.

    For one design, the function normalizes a one-dimensional response to one objective row.
    It rejects other shape mismatches or NaN or infinite values and returns a copy.
    Each column remains a separate minimization objective.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective callback is evaluated.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).

    Returns
    -------
    FloatArray
        Finite objective copy, shape (n_samples, n_objectives).

    Raises
    ------
    ValueError
        The output does not have one row per design or holds NaN or infinity.
    """
    raw = as_float_array(problem.objective(points), name="objective")
    if raw.ndim == 1 and points.shape[0] == 1:
        raw = raw.reshape(1, -1)
    if raw.ndim != 2 or raw.shape[0] != points.shape[0]:
        raise ValueError("multiobjective functions must return one objective row per sample.")
    if not np.all(np.isfinite(raw)):
        raise ValueError("multiobjective function returned non-finite values.")
    return raw.copy()


def _feasible_objective_values(
    problem: OptimizationProblem,
    points: FloatArray,
    constraints: ConstraintValues,
    objective_columns: int | None,
) -> FloatArray:
    """Evaluate the objective only at the feasible designs of a batch.

    The function reads the feasibility of each row from its evaluated constraints, with the
    tolerance of each constraint source, as the ranking does. It sends only the feasible rows to
    the objective callback, in their batch order. The rows of infeasible designs are unavailable
    (NaN). This skip is valid because the ranking, the selection, and the archive read only the
    violation of an infeasible design; it requires a row-independent objective callback.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose objective callback is evaluated.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    constraints : ConstraintValues
        Evaluated residuals of the same rows.
    objective_columns : int | None
        Known objective column count, or None while no feasible design was evaluated.

    Returns
    -------
    FloatArray
        Objective rows, shape (n_samples, n_objectives): finite at feasible designs and NaN at
        infeasible designs. Without a feasible row, the width is ``objective_columns``, or zero
        while the count is unknown.

    Raises
    ------
    ValueError
        The objective output of the feasible rows has another row count or holds NaN or
        infinity.
    """
    feasible = constraints.feasible()
    if not np.any(feasible):
        return np.full((points.shape[0], objective_columns or 0), np.nan)
    values = _objective_values(problem, points[feasible])
    objectives = np.full((points.shape[0], values.shape[1]), np.nan)
    objectives[feasible] = values
    return objectives


def _constraint_values(problem: OptimizationProblem, points: FloatArray) -> ConstraintValues:
    """Return evaluated constraint residuals or empty families for every design row.

    The function evaluates the linear rows and the nonlinear callbacks of the problem. Without
    constraint sources, it returns an empty record with the same sample count. Each residual
    column keeps the
    feasibility tolerance of its source.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose constraint sources are evaluated.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).

    Returns
    -------
    ConstraintValues
        Inequality and equality residuals with n_samples rows and per-column tolerances.
    """
    return problem.evaluate_constraints(points)


def _offspring(
    problem: OptimizationProblem,
    population: FloatArray,
    ranks: np.ndarray,
    crowding: FloatArray,
    offspring_size: int,
    options: ParetoSearchOptions,
    generator: Generator,
) -> FloatArray:
    """Generate projected offspring from rank-and-crowding tournament parents.

    The function applies optional coordinatewise convex crossover and independent Gaussian
    mutation decisions. It scales the mutation deviation by the corresponding design-bound width.
    It projects each completed child to the problem's bounded design domain.

    For each child, two tournaments select parents a and b. With probability
    ``crossover_rate`` the child is ``f * a + (1 - f) * b`` with one uniform factor f in
    ``[0, 1)`` per coordinate; otherwise it is a copy of a. Each coordinate then mutates with
    probability ``mutation_rate`` by a normal draw with standard deviation
    ``mutation_scale * width``.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds.
    population : FloatArray
        Current population, shape (n_population, n_variables).
    ranks : np.ndarray
        Integer rank per member, shape (n_population,); lower is better.
    crowding : FloatArray
        Crowding value per member, shape (n_population,); larger is better within a rank.
    offspring_size : int
        Nonnegative number of children.
    options : ParetoSearchOptions
        Crossover rate, mutation rate, and mutation scale.
    generator : Generator
        Random generator of every draw.

    Returns
    -------
    FloatArray
        Projected children, shape (offspring_size, n_variables).
    """
    children = np.empty((offspring_size, problem.bounds.dimension), dtype=np.float64)
    for index in range(offspring_size):
        first = _tournament(ranks, crowding, generator)
        second = _tournament(ranks, crowding, generator)
        child = population[first].copy()
        if generator.random() < options.crossover_rate:
            factor = generator.random(problem.bounds.dimension)
            child = factor * population[first] + (1.0 - factor) * population[second]
        mutate = generator.random(problem.bounds.dimension) < options.mutation_rate
        if np.any(mutate):
            child[mutate] += generator.normal(
                0.0,
                options.mutation_scale * problem.bounds.width[mutate],
            )
        children[index] = child
    return problem.project(children)


def _batched_offspring(
    problem: OptimizationProblem,
    population: FloatArray,
    ranks: np.ndarray,
    crowding: FloatArray,
    offspring_size: int,
    options: ParetoSearchOptions,
    generator: Generator,
) -> FloatArray:
    """Generate projected offspring with array draws for all children at once.

    The function applies the rules of :func:`_offspring` to every child: two tournaments of
    two members drawn with replacement, the lower rank and then the larger crowding winning, a
    fair tie break; convex crossover with probability ``crossover_rate``; and Gaussian mutation
    of each coordinate with probability ``mutation_rate``. It draws every random value for
    every child in fixed array calls and discards the values that a child does not use, for
    example the crossover factors of a copied child. The offspring distribution is the same as
    with :func:`_offspring`; the random stream is different.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds.
    population : FloatArray
        Current population, shape (n_population, n_variables).
    ranks : np.ndarray
        Integer rank per member, shape (n_population,); lower is better.
    crowding : FloatArray
        Crowding value per member, shape (n_population,); larger is better within a rank.
    offspring_size : int
        Nonnegative number of children.
    options : ParetoSearchOptions
        Crossover rate, mutation rate, and mutation scale.
    generator : Generator
        Random generator of every draw.

    Returns
    -------
    FloatArray
        Projected children, shape (offspring_size, n_variables).
    """
    dimension = problem.bounds.dimension
    # Axis 1 is the tournament (parent a or b), axis 2 the two sampled members.
    candidates = generator.integers(0, ranks.size, size=(offspring_size, 2, 2))
    tie_breaks = generator.random((offspring_size, 2))
    member, rival = candidates[..., 0], candidates[..., 1]
    member_wins = np.where(
        ranks[member] != ranks[rival],
        ranks[member] < ranks[rival],
        np.where(
            crowding[member] != crowding[rival],
            crowding[member] > crowding[rival],
            tie_breaks < 0.5,
        ),
    )
    parents = np.where(member_wins, member, rival)
    first, second = population[parents[:, 0]], population[parents[:, 1]]
    crossover = generator.random(offspring_size) < options.crossover_rate
    factor = generator.random((offspring_size, dimension))
    children = np.where(crossover[:, None], factor * first + (1.0 - factor) * second, first)
    mutate = generator.random((offspring_size, dimension)) < options.mutation_rate
    steps = generator.normal(
        0.0, options.mutation_scale * problem.bounds.width, size=(offspring_size, dimension)
    )
    return problem.project(np.where(mutate, children + steps, children))


def _tournament(ranks: np.ndarray, crowding: FloatArray, generator: Generator) -> int:
    """Choose one of two sampled members by rank and crowding distance.

    The function prefers lower rank, then larger crowding distance.
    If both comparisons tie, it selects either member with equal probability.
    This selection favors dominance while preserving objective-space diversity.
    The two members are drawn with replacement, so they can be the same member.

    Parameters
    ----------
    ranks : np.ndarray
        Integer rank per member, shape (n_population,).
    crowding : FloatArray
        Crowding value per member, shape (n_population,).
    generator : Generator
        Random generator of the draws.

    Returns
    -------
    int
        Index of the selected member, in ``[0, n_population)``.
    """
    candidates = generator.integers(0, ranks.size, size=2)
    first, second = int(candidates[0]), int(candidates[1])
    if ranks[first] != ranks[second]:
        return first if ranks[first] < ranks[second] else second
    if crowding[first] != crowding[second]:
        return first if crowding[first] > crowding[second] else second
    return first if generator.random() < 0.5 else second


def _constrained_ranking(
    objectives: FloatArray,
    constraints: ConstraintValues,
    constraint_tolerance: float | None,
    front_tolerance: float,
) -> tuple[np.ndarray, FloatArray]:
    """Return member ranks and crowding values with feasible members first.

    The function ranks feasible rows by successive nondominated fronts and computes crowding within
    each front. It places infeasible rows after all feasible ranks and orders them by their
    overall constraint violation. Close violation values share a dense rank; their crowding value
    is negative violation.

    The overall violation of this constrained-domination rule is the sum of the positive
    inequality and absolute equality excesses (``ConstraintValues.total_violation``). Every
    violated constraint adds to it, so a member that repairs one of several violations ranks
    better even when the largest violation stays the same.

    Two sorted violations are close when ``numpy.isclose`` accepts them with its default
    tolerances. A dense rank increases by one at each new violation level, without gaps.

    Parameters
    ----------
    objectives : FloatArray
        Finite objective rows, shape (n_population, n_objectives).
    constraints : ConstraintValues
        Residuals of the same rows.
    constraint_tolerance : float | None
        Feasibility tolerance for every column, or None to use the tolerance of each source.
    front_tolerance : float
        Nonnegative strict-improvement margin of the dominance test.

    Returns
    -------
    ranks : np.ndarray
        Integer rank per row, starting at zero. Infeasible rows rank after every feasible row.
    crowding : FloatArray
        Crowding distance of feasible rows (infinite at front boundaries), and the negative
        overall violation of infeasible rows.
    """
    feasible = constraints.feasible(constraint_tolerance)
    violation = constraints.total_violation(constraint_tolerance)
    ranks = np.empty(objectives.shape[0], dtype=np.int64)
    next_rank = 0
    if np.any(feasible):
        feasible_ranks = _nondominated_ranks(objectives[feasible], front_tolerance)
        ranks[feasible] = feasible_ranks
        next_rank = int(np.max(feasible_ranks)) + 1
    infeasible_indices = np.flatnonzero(~feasible)
    if infeasible_indices.size:
        order = infeasible_indices[np.argsort(violation[infeasible_indices], kind="stable")]
        sorted_violation = violation[order]
        # A sorted violation that is not close to its predecessor starts a new dense level.
        new_level = ~np.isclose(sorted_violation[1:], sorted_violation[:-1])
        ranks[order] = next_rank + np.concatenate(([0], np.cumsum(new_level)))
    return ranks, _crowding_values(objectives, constraints, ranks, constraint_tolerance)


def _crowding_values(
    objectives: FloatArray,
    constraints: ConstraintValues,
    ranks: np.ndarray,
    constraint_tolerance: float | None,
) -> FloatArray:
    """Return the crowding value of each member for its rank.

    The function computes the crowding distance of each feasible front, with the front members
    in row order. An infeasible member gets its negative overall violation, so a smaller
    violation is better within a dense violation rank.

    Parameters
    ----------
    objectives : FloatArray
        Objective rows, shape (n_population, n_objectives); finite at feasible rows.
    constraints : ConstraintValues
        Residuals of the same rows.
    ranks : np.ndarray
        Integer rank per row from :func:`_constrained_ranking`, shape (n_population,).
    constraint_tolerance : float | None
        Feasibility tolerance for every column, or None to use the tolerance of each source.

    Returns
    -------
    FloatArray
        Crowding distance of feasible rows (infinite at front boundaries), and the negative
        overall violation of infeasible rows, shape (n_population,).

    Raises
    ------
    ValueError
        The span of an objective column in a front exceeds the float64 range.
    """
    feasible = constraints.feasible(constraint_tolerance)
    crowding = np.zeros(objectives.shape[0], dtype=np.float64)
    feasible_indices = np.flatnonzero(feasible)
    for rank in np.unique(ranks[feasible]):
        members = feasible_indices[ranks[feasible] == rank]
        crowding[members] = _crowding_distance(objectives[members])
    crowding[~feasible] = -constraints.total_violation(constraint_tolerance)[~feasible]
    return crowding


def _nondominated_ranks(objectives: FloatArray, tolerance: float) -> np.ndarray:
    """Assign successive integer Pareto-front ranks to objective rows.

    The function uses finite validated objective rows and a nonnegative strict-improvement
    tolerance. Rank zero holds the rows that no row dominates. Rank ``k`` holds the rows that
    are nondominated once the ranks below ``k`` are removed. This rule is successive removal of
    nondominated fronts (nondominated sorting).

    The function first counts the dominators of every row. The rows with no dominator form
    the first front. After each front, it subtracts from every unranked row the number of its
    dominators in that front; the unranked rows whose count reaches zero form the next front.
    Exact weak dominance makes the relation acyclic, so each step finds a front until every
    row has a rank. The work is ``O(n**2 * m)`` comparisons for ``n`` rows and ``m``
    objectives, in array passes per objective column and one Python step per front. The
    pairwise comparisons run in blocks, so the storage stays bounded; the full quadratic
    dominance graph is never stored.

    Parameters
    ----------
    objectives : FloatArray
        Finite matrix with one design per row and one objective per column.
    tolerance : float
        Validated nonnegative margin for strict improvement in any objective.

    Returns
    -------
    np.ndarray
        Integer front ranks aligned with the original rows, starting at zero.

    Raises
    ------
    FloatingPointError
        Ranking fails to identify a removable front while rows remain unranked.
    """
    ranks = np.full(objectives.shape[0], -1, dtype=np.int64)
    # An overflow of ``value - tolerance`` to -inf correctly makes no strict improvement.
    with np.errstate(over="ignore"):
        dominators = _dominator_counts(objectives, objectives, tolerance)
        front = np.flatnonzero(dominators == 0)
        rank = 0
        while front.size:
            ranks[front] = rank
            unranked = np.flatnonzero(ranks < 0)
            dominators[unranked] -= _dominator_counts(
                objectives[front], objectives[unranked], tolerance
            )
            front = unranked[dominators[unranked] == 0]
            rank += 1
    if np.any(ranks < 0):
        raise FloatingPointError("Pareto ranking failed to produce a removable front.")
    return ranks


def _crowding_distance(objectives: FloatArray) -> FloatArray:
    """Compute objective-space crowding for one nondominated front.

    The function uses the Non-dominated Sorting Genetic Algorithm II (NSGA-II) distance rule. It
    gives boundary members infinite distance and sums normalized neighboring gaps for interior
    members. It includes every positive resolved span, regardless of objective units. For at most
    two members, every member gets infinite distance. Larger distance favors wider
    objective-space coverage within the same rank.

    The span is the plain difference of the largest and smallest column values. Two finite
    objectives of opposite sign near the float64 limit give a span above the largest float, so
    the subtraction overflows to infinity. The numeric-domain policy uses plain formulas and owned
    errors outside ordinary engineering magnitudes. The function therefore raises an error instead
    of rescaling the column.

    Parameters
    ----------
    objectives : FloatArray
        Finite objective-row matrix for one nondominated front.

    Returns
    -------
    FloatArray
        Dimensionless distances aligned with input rows. Boundary rows have
        infinite distance. Constant columns contribute no interior distance.

    Raises
    ------
    ValueError
        The span of an objective column exceeds the float64 range.
    """
    count, objective_count = objectives.shape
    if count <= 2:
        return np.full(count, np.inf, dtype=np.float64)
    distance = np.zeros(count, dtype=np.float64)
    for column in range(objective_count):
        order = np.argsort(objectives[:, column], kind="stable")
        distance[order[[0, -1]]] = np.inf
        values = objectives[order, column]
        with np.errstate(over="ignore"):
            span = values[-1] - values[0]
        if np.isinf(span):
            raise ValueError(
                f"objective span of column {column} exceeds the float64 range; rescale the "
                "objectives."
            )
        if span > 0.0:
            interior = order[1:-1]
            distance[interior] += (values[2:] - values[:-2]) / span
    return distance


def _update_archive(
    archive_designs: FloatArray,
    archive_objectives: FloatArray,
    new_designs: FloatArray,
    new_objectives: FloatArray,
    new_constraints: ConstraintValues,
    constraint_tolerance: float | None,
    front_tolerance: float,
    archive_size_limit: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Merge new feasible observations into the nondominated archive.

    The function ignores infeasible new rows and removes duplicate design and objective pairs. It
    keeps only nondominated rows under front_tolerance. If archive_size_limit is exceeded, it
    retains the highest crowding distances with stable ordering. It returns the archive designs
    and their aligned objectives.

    The update is incremental. The archive rows are mutually nondominated, and whether one row
    dominates another depends on these two rows only. An archive row can therefore lose its place
    only to a new row, and only a pair with a new row needs a test: each archive row competes
    with the new rows, and each new row competes with every row. The result equals a full
    nondominance test of all rows, at ``O((n_archive + n_new) * n_new)`` pair comparisons instead
    of ``O((n_archive + n_new)**2)``.

    Parameters
    ----------
    archive_designs, archive_objectives : FloatArray
        Current archive, shapes (n_archive, n_variables) and (n_archive, n_objectives). The rows
        must be mutually nondominated under ``front_tolerance``, as every earlier call with the
        same tolerance leaves them.
    new_designs, new_objectives : FloatArray
        New observations, shapes (n_new, n_variables) and (n_new, n_objectives).
    new_constraints : ConstraintValues
        Residuals of the new observations.
    constraint_tolerance : float | None
        Feasibility tolerance for every column, or None to use the tolerance of each source.
    front_tolerance : float
        Nonnegative strict-improvement margin of the dominance test.
    archive_size_limit : int | None
        Positive maximum archive size, or None for no limit.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Archive designs and objectives. When no new row is feasible, these are the input
        arrays; otherwise they are new copies with at most ``archive_size_limit`` rows.
    """
    feasible = new_constraints.feasible(constraint_tolerance)
    if not np.any(feasible):
        return archive_designs, archive_objectives
    designs = np.vstack((archive_designs, new_designs[feasible]))
    objectives = np.vstack((archive_objectives, new_objectives[feasible]))
    _, unique_indices = np.unique(np.hstack((designs, objectives)), axis=0, return_index=True)
    unique_indices.sort()
    is_new = unique_indices >= archive_designs.shape[0]
    designs = designs[unique_indices]
    objectives = objectives[unique_indices]
    # Old archive pairs stay nondominated, so only the pairs with a new row are tested.
    keep = np.empty(objectives.shape[0], dtype=bool)
    keep[~is_new] = _dominator_counts(objectives[is_new], objectives[~is_new], front_tolerance) == 0
    keep[is_new] = _dominator_counts(objectives, objectives[is_new], front_tolerance) == 0
    selected = np.flatnonzero(keep)
    if archive_size_limit is not None and selected.size > archive_size_limit:
        spacing = _crowding_distance(objectives[selected])
        selected = selected[np.argsort(-spacing, kind="stable")[:archive_size_limit]]
    return designs[selected], objectives[selected]


def _front_change(previous: FloatArray, current: FloatArray) -> float:
    """Return the symmetric nearest-neighbor distance between two objective fronts.

    If shapes differ or the previous front is empty, the function returns positive infinity.
    Otherwise, it takes the larger maximum nearest-neighbor Euclidean distance in the two
    directions. It uses raw objective coordinates without crowding's per-objective
    normalization.
    This set-distance check detects archive changes without depending on row
    ordering. This set distance is the Hausdorff distance.

    Parameters
    ----------
    previous, current : FloatArray
        Archive objective rows of successive generations, shape (n_archive, n_objectives).

    Returns
    -------
    float
        Nonnegative distance in objective units, or positive infinity when the archive size
        changed or the previous archive is empty.
    """
    if previous.shape != current.shape or previous.size == 0:
        return np.inf
    # Equal rows in equal order are at distance zero; the trees would give the same zero.
    if np.array_equal(previous, current):
        return 0.0
    forward = np.max(cKDTree(current).query(previous)[0])
    reverse = np.max(cKDTree(previous).query(current)[0])
    return float(max(forward, reverse))
