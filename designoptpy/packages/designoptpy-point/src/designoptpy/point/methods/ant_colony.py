# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Ant colony optimization for continuous domains (ACOR).

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The archive represents the pheromone that guides the ants. Each archived design
centers one Gaussian distribution. Better ranks give larger mixture weights.

1. Fill the archive from the supplied designs and uniform samples in the box.
   Rank by the largest tolerance-adjusted constraint excess, then by objective.
   This puts feasible designs first among finite observations. Scalar-merit
   selection ranks by merit alone and can retain an infeasible best design.
   In either mode, an unavailable merit (positive infinity) ranks last.
2. Each ant chooses one center for its entire design. For zero-based rank r and
   archive size k, the probability is proportional to exp(-0.5 * (r / (q*k))**2).
3. In each sampling direction, draw an independent normal displacement. Its
   standard deviation is xi times the mean absolute distance from the center
   to the other archive members along that direction.
4. Mirror samples at the box faces. Evaluate the ants together and keep the best
   k rows of the combined archive and samples. Earlier observations win ties.

The search measures distances in fractions of the free bound widths. Rotation
lets the kernels follow correlations such as a narrow diagonal valley. Each ant
selects an archive offset with probability proportional to its length to the
fourth power. Removing its direction from all offsets leaves the orthogonal
subspace for the next draw. Fixed axes apply when the offsets cannot span the
free coordinates. A coordinate shared by every archive member can then stay fixed.

The kernels narrow as the archive contracts. They may concentrate in a local
basin or collapse on repeated designs. This gives no evidence of optimality.

References
----------
K. Socha and M. Dorigo, Ant colony optimization for continuous domains,
European Journal of Operational Research 185 (2008), 1155-1173, sections 3.2-3.3
and Appendix A. https://doi.org/10.1016/j.ejor.2006.06.046

Examples
--------
>>> from designoptpy.point import AntColonyOptions, OptimizationProblem, ant_colony
>>> problem = OptimizationProblem.from_bounds(
...     lambda rows: (rows[:, 0] - 0.3)**2, [0.8], [0.0], [1.0])
>>> result = ant_colony(problem, options=AntColonyOptions(rng=7, max_iterations=20))
>>> result.objective_value < 1e-5
True
>>> result.history[0].center_indices.shape
(20,)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods.population import (
    EvaluationRecords,
    _denied_initial_population_result,
    _evaluate_batch,
    _selection_excess,
)
from designoptpy.point.options import (
    ConstraintSelection,
    _validate_constraint_selection,
    _validate_rng,
)
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    ObjectiveEvaluation,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class AntColonyOptions(ImmutableArrayRecord):
    """Controls for :func:`ant_colony`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    archive_size : int, default=50
        Number k of retained designs, at least 2. A larger archive can maintain
        more diversity but requires more initial evaluations.
    ants : int, default=20
        New designs per generation, at least 1.
    q : float, default=0.1
        Finite positive rank scale. Smaller values favor the best ranks more strongly.
    xi : float, default=0.85
        Finite positive multiplier of the mean distance. Larger values widen the search.
    rotate : bool, default=True
        Choose sampling directions from the archive when its offsets span the
        free coordinates. This requires more archive members than free coordinates.
        Tradeoff: False saves the rotations but can miss progress along narrow valleys.
    max_iterations : int, default=100
        Maximum number of generations after initialization, at least 0.
    max_evaluations : int, default=100000
        Combined objective and nonlinear constraint row limit, at least 0.
        The smaller of this and the problem budget applies.
    history_stride : int, default=1
        Keep the first, latest and every such generation, at least 1.
    history_limit : int | None, default=None
        Keep at most this many recent selected records, at least 1. None keeps all.
    retain_evaluations : bool, default=False
        Keep merit decompositions of the archive and sampled ants.
        Tradeoff: True uses more memory and runs merit policies on every row.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Objective scalarization and optional constraint merit terms.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Archive ranking rule. Only scalar-merit selection accepts constraint merit terms.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative seed, or None for operating-system entropy.
    stop_callback : StopCallback | None, default=None
        Receives every :class:`AntColonyIteration`, including a shortened last generation.
        True stops the search. None disables the callback.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type, value or combination.
    """

    archive_size: int = 50
    ants: int = 20
    q: float = 0.1
    xi: float = 0.85
    rotate: bool = True
    max_iterations: int = 100
    max_evaluations: int = 100_000
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    constraint_selection: ConstraintSelection = "feasible-first"
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the archive, sampling controls and evaluation policy."""
        _normalize_real_fields(self)
        validate_integer(self.archive_size, "archive_size", minimum=2)
        validate_integer(self.ants, "ants", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        for name, value in (("q", self.q), ("xi", self.xi)):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not isinstance(self.rotate, bool):
            raise TypeError("rotate must be a bool.")
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a bool.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        object.__setattr__(
            self,
            "constraint_selection",
            _validate_constraint_selection(self.constraint_selection, self.evaluation),
        )
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AntColonyIteration(PopulationIteration):
    """One generation of ants and the archive after selection.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Both populations are archives in rank order. The generation has m ants,
    k archive members and d free coordinates in increasing variable index order.

    Attributes
    ----------
    rank_probabilities : FloatArray
        Probability of choosing each row of ``starting_population``, shape (k,).
    center_indices : IntArray
        Zero-based row chosen by each ant, shape (m,).
    directions : FloatArray | None
        Sampling directions as rows in normalized free coordinates, shape (m, d, d).
        None when rotation is disabled or d lies outside the range 1 < d < k.
        An identity matrix marks a fallback to fixed axes.
    standard_deviations : FloatArray
        Gaussian widths along the sampling directions before reflection, shape (m, d).
    trials : FloatArray
        Evaluated designs after reflection, shape (m, n_variables).
    trial_objectives, trial_constraint_excess : FloatArray
        Merit and selection excess of each ant, shape (m,).
    trial_evaluations : tuple[ObjectiveEvaluation | None, ...] | None
        Merit decompositions in trial order when retained.
    """

    rank_probabilities: FloatArray
    center_indices: IntArray
    directions: FloatArray | None
    standard_deviations: FloatArray
    trials: FloatArray
    trial_objectives: FloatArray
    trial_constraint_excess: FloatArray
    trial_evaluations: tuple[ObjectiveEvaluation | None, ...] | None


def _sampling_directions(offsets: FloatArray, generator: Generator) -> FloatArray:
    """Build an orthonormal basis by randomized Gram-Schmidt on the archive offsets."""
    count, dimension = offsets.shape
    axes = np.empty((dimension, dimension))
    # Scaling preserves the direction probabilities even for very narrow kernels.
    scale = np.max(np.abs(offsets))
    if scale == 0:
        return np.eye(dimension)
    residuals = offsets / scale
    tolerance = np.finfo(float).eps * dimension
    for i in range(dimension):
        lengths = np.linalg.norm(residuals, axis=1)
        maximum = lengths.max()
        if maximum <= tolerance:
            return np.eye(dimension)
        weights = (lengths / maximum) ** 4
        chosen = generator.choice(count, p=weights / weights.sum())
        direction = residuals[chosen].copy()
        # A second projection keeps the directions orthogonal in a thin valley.
        direction -= (axes[:i] @ direction) @ axes[:i]
        length = np.linalg.norm(direction)
        if length <= tolerance:
            return np.eye(dimension)
        axes[i] = direction / length
        residuals -= np.outer(residuals @ axes[i], axes[i])
    return axes


def ant_colony(
    problem: OptimizationProblem, *, options: AntColonyOptions | None = None
) -> PopulationOptimizationResult:
    """Search a finite box with a ranked mixture of Gaussian kernels.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous variables with finite bounds and widths, optional constraints
        and zero to ``archive_size`` initial rows.
    options : AntColonyOptions | None
        None uses ``AntColonyOptions()``.

    Returns
    -------
    PopulationOptimizationResult
        Best observation with its constraint witness and the ranked archives.
        The row budget may shorten initialization or the last generation. With
        no complete observation, the result holds the first planned row and a NaN
        merit. A fixed box gives EVALUATIONS_COMPLETED after its only evaluation
        if the merit is finite and at least one callback row remains.
        An archive without finite merits gives NO_FINITE_CANDIDATE unless the row
        budget stopped initialization. No stop claims success.

    Raises
    ------
    ValueError
        The problem has integer variables, nonfinite widths or too many initial rows.
    """
    controls = AntColonyOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    return replace(_bounded_ant_colony(capped, options=controls), problem=problem)


@account_evaluations
def _bounded_ant_colony(
    problem: OptimizationProblem, *, options: AntColonyOptions
) -> PopulationOptimizationResult:
    """Update the archive within the joint problem and solver budget."""
    problem.require_continuous("ant_colony")
    lower, upper = problem.bounds.lower, problem.bounds.upper
    with np.errstate(over="ignore"):
        width = problem.bounds.width
    if not np.all(np.isfinite(width)):
        raise ValueError("ant_colony requires finite bounds and widths.")
    if len(problem.initial_design) > options.archive_size:
        raise ValueError("The initial design count cannot exceed archive_size.")
    free = np.flatnonzero(width > 0)
    generator = np.random.default_rng(options.rng)
    initial_state = copy.deepcopy(generator.bit_generator.state)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    rows = 1 if problem.constraints is None else 1 + problem.constraints.callback_count
    remaining = budget.total // rows

    def evaluate(
        designs: FloatArray,
    ) -> tuple[FloatArray, ConstraintValues, EvaluationRecords | None]:
        """Keep all evidence of the same observations together through ranking."""
        return _evaluate_batch(
            evaluator,
            designs,
            skip_infeasible_objectives=False,
            retain_evaluations=options.retain_evaluations,
        )

    # A short initial batch uses the supplied rows first. A fixed box needs one row.
    size = min(options.archive_size, max(1, remaining)) if free.size else 1
    supplied = problem.initial_design[:size]
    sampled = generator.uniform(lower, upper, size=(size - len(supplied), len(lower)))
    initial = np.vstack((supplied, np.clip(sampled, lower, upper)))
    if remaining == 0:
        return PopulationOptimizationResult(
            problem=problem,
            point=initial[0],
            objective_value=float("nan"),
            initial_point=initial[0],
            initial_objective_value=float("nan"),
            initial_population=initial,
            initial_population_objectives=np.array([np.nan]),
            final_population=initial,
            final_population_objectives=np.array([np.nan]),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            n_iterations=0,
            message="The row budget admits no complete observation.",
            counts=EvaluationCounts(),
            initial_rng_state=initial_state,
        )
    try:
        merits, constraints, records = evaluate(initial)
    except EvaluationBudgetExceededError as error:
        return _denied_initial_population_result(problem, initial, error, evaluator, initial_state)
    remaining -= size
    excess = _selection_excess(constraints, options.constraint_selection)
    order = np.lexsort((merits, excess, ~np.isfinite(merits)))
    archive, values, excess = initial[order], merits[order], excess[order]
    witness = constraints.row(int(order[0]))
    if records is not None:
        records = [records[i] for i in order]
    initial_archive, initial_values, initial_records = archive, values, records
    history: list[AntColonyIteration] = []

    # The normalization cancels the common Gaussian factor. Even for a tiny q,
    # the best member has weight one before normalization.
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-0.5 * (np.arange(size) / size / options.q) ** 2)
    probabilities = weights / weights.sum()
    status = OptimizationStatus.MAX_ITERATIONS
    if not remaining and (free.size or size * rows == budget.total):
        status = OptimizationStatus.MAX_EVALUATIONS
    elif not np.isfinite(values[0]):
        status = OptimizationStatus.NO_FINITE_CANDIDATE
    elif not free.size:
        status = OptimizationStatus.EVALUATIONS_COMPLETED
    generations = options.max_iterations if status == OptimizationStatus.MAX_ITERATIONS else 0
    for iteration in range(1, generations + 1):
        # Each ant draws one center and one independent normal per free direction.
        count = min(options.ants, remaining)
        centers = generator.choice(size, size=count, p=probabilities)
        trials = archive[centers].copy()
        starts = trials[:, free]
        offsets = (archive[None, :, free] - starts[:, None, :]) / width[free]
        normals = generator.standard_normal(starts.shape)
        directions = None
        with np.errstate(over="ignore", invalid="ignore"):
            if options.rotate and 1 < free.size < size:
                directions = np.stack([_sampling_directions(delta, generator) for delta in offsets])
                offsets = offsets @ directions.transpose(0, 2, 1)
            # The center contributes zero to the sum and is excluded from the divisor.
            sigma = options.xi * (np.abs(offsets).sum(axis=1) / (size - 1))
            steps = sigma * normals
            if directions is not None:
                steps = np.einsum("ij,ijk->ik", steps, directions)
        if not np.all(np.isfinite(steps)):
            status = OptimizationStatus.NUMERICAL_ERROR
            break
        # Add small displacements directly. Normalizing the center relative to a
        # distant lower bound could lose its low bits even for a zero displacement.
        with np.errstate(over="ignore"):
            moved = starts + steps * width[free]
        inside = (lower[free] <= moved) & (moved <= upper[free])
        folded = ((starts - lower[free]) / width[free] + steps) % 2.0
        folded = np.minimum(folded, 2.0 - folded)
        mirrored = np.clip(lower[free] + width[free] * folded, lower[free], upper[free])
        trials[:, free] = np.where(inside, moved, mirrored)
        try:
            trial_values, constraints, trial_records = evaluate(trials)
        except EvaluationBudgetExceededError:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        remaining -= count
        trial_excess = _selection_excess(constraints, options.constraint_selection)

        # A stable merge preserves the accepted observation on an exact tie.
        previous = archive
        values = np.concatenate((values, trial_values))
        excess = np.concatenate((excess, trial_excess))
        keep = np.lexsort((values, excess, ~np.isfinite(values)))[:size]
        archive = np.vstack((previous, trials))[keep]
        values, excess = values[keep], excess[keep]
        if keep[0] >= size:
            witness = constraints.row(int(keep[0]) - size)
        if records is not None and trial_records is not None:
            combined = records + trial_records
            records = [combined[i] for i in keep]
        history.append(
            AntColonyIteration(
                iteration=iteration,
                point=archive[0],
                objective_value=float(values[0]),
                evaluation=None if records is None else records[0],
                starting_population=previous,
                population=archive,
                population_objectives=values,
                population_constraint_excess=excess,
                population_evaluations=None if records is None else tuple(records),
                rank_probabilities=probabilities,
                center_indices=centers,
                directions=directions,
                standard_deviations=sigma,
                trials=trials,
                trial_objectives=trial_values,
                trial_constraint_excess=trial_excess,
                trial_evaluations=None if trial_records is None else tuple(trial_records),
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if not remaining:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
    messages = {
        OptimizationStatus.MAX_EVALUATIONS: "The row budget ended the search.",
        OptimizationStatus.MAX_ITERATIONS: "The generation limit ended the search.",
        OptimizationStatus.NO_FINITE_CANDIDATE: "No initial design has a finite merit.",
        OptimizationStatus.EVALUATIONS_COMPLETED: "Evaluated the only design in the box.",
        OptimizationStatus.NUMERICAL_ERROR: "The sampled displacement exceeded float64 range.",
        OptimizationStatus.STOPPED: "Stopped by callback.",
    }
    return PopulationOptimizationResult(
        problem=problem,
        point=archive[0],
        objective_value=float(values[0]),
        status=status,
        success=False,
        message=messages[status],
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(),
        initial_point=initial_archive[0],
        initial_objective_value=float(initial_values[0]),
        initial_population=initial_archive,
        initial_population_objectives=initial_values,
        initial_population_evaluations=None if initial_records is None else tuple(initial_records),
        final_population=archive,
        final_population_objectives=values,
        final_evaluation=None if records is None else records[0],
        final_constraints=witness,
        history=tuple(history),
        initial_rng_state=initial_state,
    )
