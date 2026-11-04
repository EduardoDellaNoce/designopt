# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Approximate a feasible nondominated archive with evolutionary population search.

The function accepts finite bounds and an objective callback returning at least two columns per
design row. It returns feasible archive designs and objectives, final population data, counts,
stopping evidence, and archive history. It minimizes the objective columns directly without
scalarization. It projects initial designs and offspring through the problem's design-domain
rules. Success requires the archive-stall stop (CONVERGED) and a nonempty feasible archive. An
iteration-budget stop reports MAX_ITERATIONS with success False; a nonempty archive
(``feasible`` True) then still marks usable tradeoffs. Success does not certify that the complete
Pareto front has been found.

A design dominates another when it is no worse in every objective and significantly better in at
least one. The function ranks feasible members by Pareto dominance and crowding distance.
Crowding distance favors objective-space coverage within each rank. It ranks infeasible members
after feasible members using the summed overall constraint violation. Tournament selection,
convex crossover, and Gaussian mutation produce offspring. The function ranks combined parents
and offspring to choose survivors. It keeps a separate feasible nondominated archive, optionally
limited by crowding distance. The search stops after successive archive changes remain within
front_tolerance. ParetoIteration records the post-selection population, its
(n_population, n_objectives) values, violations, and updated archive.

When the problem ``evaluation_budget`` denies a callback batch, the run returns MAX_EVALUATIONS
with ``success`` False instead of raising. A denied initial population leaves no evaluated design:
the result holds the initial population without objective values or residuals, an empty archive,
and ``feasible`` None. A denied offspring batch keeps the population and archive of the last
completed generation; the interrupted generation has no record. A denied final archive check keeps
the unchecked archive with ``feasible`` None and keeps the loop status in ``solver_status``.

Integer coordinates are rounded. A finite objective span above the largest float raises
``ValueError``; rescale the objectives.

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

import copy
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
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


@dataclass(frozen=True, slots=True, eq=False)
class ParetoSearchOptions(ImmutableArrayRecord):
    """Configure feasibility-aware nondominated population search.

    The defaults are 100 members, 100 generations, and the same offspring count as the
    population. The variation defaults are crossover_rate=0.8, per-coordinate mutation_rate=0.2,
    and mutation_scale=0.1 of the bound width. The search stops after ten successive archive
    changes no larger than front_tolerance=1e-6. history_limit and archive_size_limit are absent
    by default. Archive caps select representative points through crowding distance rather than
    certifying a complete front.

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

    def __post_init__(self) -> None:
        """Validate population, variation, archive, and retention controls.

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
            A Pareto search control has an unsupported type or value.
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
    independent final check. Success requires the archive-stall stop and a nonempty archive after
    this check. An iteration-budget stop is never a
    success: it reports MAX_ITERATIONS, and a nonempty archive (``feasible`` True) marks usable
    tradeoffs without convergence. Success does not prove completeness of the front. A batch that
    the problem ``evaluation_budget`` denies ends the run with MAX_EVALUATIONS (see the module
    docstring); this budget stop is never a success either.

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
        ``success`` is True only for CONVERGED with a nonempty archive. Status: CONVERGED,
        INFEASIBLE (the archive stalled, but the final check removed every row), STOPPED,
        MAX_ITERATIONS, or MAX_EVALUATIONS (the evaluation budget denied a batch). After a
        denied initial population, ``final_population_objectives`` has zero columns,
        ``final_population_constraints`` is None, and ``qualification_available`` is False.
        After a denied final archive check, ``qualification_available`` is False and
        ``solver_status`` keeps the loop status.

    Raises
    ------
    ValueError
        The bounds are not finite, there are more initial designs than ``population_size``, the
        objective has fewer than two columns, or the span of an objective column in a ranked
        front exceeds the float64 range (rescale the objectives).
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
    try:
        objectives = _objective_values(problem, population)
        if objectives.shape[1] < 2:
            raise ValueError("pareto_search requires at least two objective columns.")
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
    objective_count = population.shape[0]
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

    try:
        for iteration in range(1, options.max_iterations + 1):
            ranks, crowding = _constrained_ranking(
                objectives,
                constraints,
                None,  # Preserve source tolerances when ranking feasible members.
                options.front_tolerance,
            )
            offspring = _offspring(
                problem,
                population,
                ranks,
                crowding,
                offspring_size,
                options,
                generator,
            )
            offspring_objectives = _objective_values(problem, offspring)
            if offspring_objectives.shape[1] != objectives.shape[1]:
                raise ValueError("objective column count changed between evaluations.")
            offspring_constraints = _constraint_values(problem, offspring)
            objective_count += offspring.shape[0]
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
            population = combined_population[selected].copy()
            objectives = combined_objectives[selected].copy()
            constraints = ConstraintValues(
                combined_constraints.inequality[selected],
                combined_constraints.equality[selected],
                inequality_tolerance=constraints.inequality_tolerance,
                equality_tolerance=constraints.equality_tolerance,
            )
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
            feasible = constraints.feasible()
            current_nondominated = np.zeros(population.shape[0], dtype=bool)
            if np.any(feasible):
                feasible_indices = np.flatnonzero(feasible)
                current_nondominated[feasible_indices] = nondominated_mask(
                    objectives[feasible], tolerance=options.front_tolerance
                )
            history.append(
                ParetoIteration(
                    iteration=iteration,
                    population=population.copy(),
                    population_objectives=objectives.copy(),
                    population_violations=constraints.total_violation(),
                    nondominated=current_nondominated,
                    pareto_designs=archive_designs.copy(),
                    pareto_objectives=archive_objectives.copy(),
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if stall_iterations >= options.max_stall_iterations and archive_designs.shape[0]:
                status = OptimizationStatus.CONVERGED
                message = "The nondominated archive remained within tolerance."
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
            archive_designs = archive_designs[qualified].copy()
            archive_objectives = archive_objectives[qualified].copy()

    # A budget or callback stop is never a success. A nonempty archive after such a stop
    # remains usable evidence through the feasible property, not through success.
    success = archive_designs.shape[0] > 0 and status is OptimizationStatus.CONVERGED
    if archive_designs.shape[0] == 0 and status is OptimizationStatus.CONVERGED:
        status = OptimizationStatus.INFEASIBLE
        message = "No feasible point was found; the Pareto archive is empty."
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
        initial_rng_state=initial_rng_state,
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
    mask = np.ones(values.shape[0], dtype=bool)
    for index, candidate in enumerate(values):
        other = np.arange(values.shape[0]) != index
        # Require exact weak dominance to prevent cycles in the dominance relation.
        # Use tolerance only to decide whether strict improvement is sufficient.
        weakly_better = np.all(values[other] <= candidate, axis=1)
        strictly_better = np.any(values[other] < candidate - tolerance, axis=1)
        if np.any(weakly_better & strictly_better):
            mask[index] = False
    return mask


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
    crowding = np.zeros(objectives.shape[0], dtype=np.float64)
    next_rank = 0
    if np.any(feasible):
        feasible_indices = np.flatnonzero(feasible)
        feasible_ranks = _nondominated_ranks(objectives[feasible], front_tolerance)
        ranks[feasible_indices] = feasible_ranks
        for rank in np.unique(feasible_ranks):
            members = feasible_indices[feasible_ranks == rank]
            crowding[members] = _crowding_distance(objectives[members])
        next_rank = int(np.max(feasible_ranks)) + 1
    infeasible_indices = np.flatnonzero(~feasible)
    if infeasible_indices.size:
        order = infeasible_indices[np.argsort(violation[infeasible_indices], kind="stable")]
        dense_rank = next_rank
        previous = -np.inf
        for index in order:
            if previous > -np.inf and not np.isclose(violation[index], previous):
                dense_rank += 1
            ranks[index] = dense_rank
            crowding[index] = -violation[index]
            previous = violation[index]
    return ranks, crowding


def _nondominated_ranks(objectives: FloatArray, tolerance: float) -> np.ndarray:
    """Assign successive integer Pareto-front ranks to objective rows.

    The function uses finite validated objective rows and a nonnegative strict-improvement
    tolerance. It sorts rows lexicographically, comparing the first objective before later
    objectives. Exact weak dominance places every dominator before the row it dominates.
    At the first differing objective, the dominator has a smaller value.
    A strict-improvement tolerance removes edges without changing this acyclic order.
    A row gets rank zero if no earlier row dominates it. Otherwise, it gets one
    plus the highest dominating predecessor rank.
    This longest-path rule matches successive removal of nondominated fronts.
    The function compares each earlier and later pair once, using quadratic work and linear
    input-sized storage. It does not store a quadratic dominance graph.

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
        Ranking fails to identify a removable rank-zero front for nonempty input.
    """
    ranks = np.empty(objectives.shape[0], dtype=np.int64)
    order = np.lexsort(objectives.T[::-1])
    ordered = objectives[order]
    ordered_ranks = np.empty(objectives.shape[0], dtype=np.int64)
    for position, candidate in enumerate(ordered):
        previous = ordered[:position]
        weakly_better = np.all(previous <= candidate, axis=1)
        with np.errstate(over="ignore"):
            strictly_better = np.any(previous < candidate - tolerance, axis=1)
        dominators = weakly_better & strictly_better
        ordered_ranks[position] = (
            1 + int(np.max(ordered_ranks[:position][dominators])) if np.any(dominators) else 0
        )
    ranks[order] = ordered_ranks
    if ranks.size and not np.any(ranks == 0):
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

    Parameters
    ----------
    archive_designs, archive_objectives : FloatArray
        Current archive, shapes (n_archive, n_variables) and (n_archive, n_objectives).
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
    designs = designs[unique_indices]
    objectives = objectives[unique_indices]
    keep = nondominated_mask(objectives, tolerance=front_tolerance)
    selected = np.flatnonzero(keep)
    if archive_size_limit is not None and selected.size > archive_size_limit:
        spacing = _crowding_distance(objectives[selected])
        selected = selected[np.argsort(-spacing, kind="stable")[:archive_size_limit]]
    return designs[selected].copy(), objectives[selected].copy()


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
    forward = np.max(cKDTree(current).query(previous)[0])
    reverse = np.max(cKDTree(previous).query(current)[0])
    return float(max(forward, reverse))
