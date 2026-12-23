# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evolutionary search for a feasible Pareto front of several minimized objectives.

The search minimizes two or more objective columns directly, without scalarization.
:mod:`designoptpy.point.methods.multiobjective` defines dominance and hypervolume.
The search uses ``front_tolerance`` as the margin of strict improvement.

Ranking (constrained domination, as in NSGA-II, the Non-dominated Sorting Genetic Algorithm II):

- Feasible members are ranked by nondominated sorting: rank 0 holds the nondominated members,
  and rank k the members that are nondominated once the lower ranks are removed.
- Infeasible members rank after every feasible member, by their summed constraint violation.
  Every violated constraint adds to the sum, so repairing one of several violations improves the
  rank. Violations that are close share a rank.
- Within a front, the crowding distance favors members in sparse regions of objective space.
  Boundary members get infinite distance; an interior member gets the sum of its normalized
  neighbor gaps over the objectives.

Each generation selects parents by binary tournament (lower rank, then a within-front comparison),
builds children by convex crossover and Gaussian mutation, and projects them to the domain. The
combined parents and children are ranked, and the best ``population_size`` survive (environmental
selection). A separate archive keeps the feasible nondominated designs evaluated so far: the
initial population and every child. A size limit keeps the members with the largest crowding
distance.

By default, the tournament favors larger crowding distances within a feasible front.
When a feasible front does not fit, NSGA-II keeps its least crowded members. With many
objectives, most members can be nondominated and many can lie on a boundary. The alternative
NSGA-III survival rule of Deb and Jain (2014) spreads survivors over reference lines.
It preserves the same tournaments, variation, constraint ranking and archive.

- Normalize all complete fronts and the split front together. The ideal point and the extreme
  points come from these rows. :func:`~designoptpy.point.normalize_by_intercepts` describes
  the hyperplane fit and its fallback for a degenerate front.
- Assign each row to the nearest line through the origin. Rows on the same line or closest
  to it form a niche. Count the members from complete fronts in each niche.
- Pick a least populated niche with remaining candidates at random. For an empty niche,
  take the closest candidate to its line. Otherwise draw a candidate at random.
  Update the count and repeat until the population is full.

Reference-point NSGA-II (R-NSGA-II, Deb, Sundar, Udaya Bhaskara Rao and Chaudhuri,
2006, section IV) focuses the population near desired objective vectors called aspiration
points. It replaces crowding in survival and parent tournaments. The archive still covers
the tradeoffs encountered across all regions.

- Divide objective differences by the spans of the feasible population, including
  offspring during survival. Constant columns do not distinguish members and are omitted.
- Within each feasible front, rank members by increasing Euclidean distance to each
  aspiration point. Equal distances share the first tied position. A member's preference
  rank is its best rank over all points. This gives each point equal priority even when
  some points lie far from the front.
- Epsilon clearing spreads the search around the points. Pick a remaining member at random.
  Clear its remaining neighbors whose sum of absolute normalized differences is at most
  ``epsilon``. Repeat with the unprocessed members. Uncleared members come first, then
  cleared members if needed. Within each group, smaller preference ranks win.
  Survivors carry these preferences into the next tournaments.

Adaptive Geometry Estimation for Multiobjective Evolutionary Algorithms (AGE-MOEA,
Panichella, 2019, sections 3.2 to 3.4, doi:10.1145/3321707.3321839) replaces crowding
in survival and tournaments. It models the first feasible front as a surface of constant
distance to the ideal point. This estimate can be poor on disconnected or asymmetric fronts.

- Translate the ideal point of this front to the origin. Fit a hyperplane through
  the rows with the largest value of each varying objective. Divide by the axis
  intercepts. A singular fit or a nonpositive intercept selects the front spans.
  An objective constant on this front uses the full feasible span for later fronts.
- Find the normalized member closest to the diagonal of the varying objectives.
  Its projection has equal coordinates c. For m such objectives, the unit surface
  through the projection satisfies ``m * c**p = 1``. Thus ``p = -log(m) / log(c)``.
  An extreme alone cannot identify curvature. An extreme as the nearest member
  or a projection outside the open unit interval selects the flat model.
- The L_p length of a vector x is ``sum(abs(x)**p)**(1/p)``.
  Protect the extreme rows. For each remaining member, add its two shortest L_p
  distances to protected or already scored members. Divide by its L_p distance
  to the ideal point. Assign the largest ratio and repeat. Each new neighbor can
  lower the scores of nearby candidates. For p below one, this length is a
  quasi-norm and need not satisfy the triangle inequality.
- Later feasible fronts use inverse distance to the same ideal point. Survivors
  keep their scores in the next parent tournaments.

Within an infeasible front, only violation determines survival and tournament preference.

The convergence test is the archive stall: the archive objective set changed by at most
``front_tolerance`` in ``max_stall_iterations`` successive generations. The change is the
Hausdorff distance between successive archives in raw objective units, and a change of archive
size counts as a change. A stall shows only that random variation found no material change. It
proves neither a complete front nor Pareto stationarity (no feasible direction that improves
every objective to first order). Dominance and the stall use raw objective units, while crowding
normalizes each objective span; give the objectives coherent scales.

After the loop, the returned archive is checked again with new constraint rows, bounds, and
integer restrictions. Rows that fail this final check are removed.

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
>>> spread = pareto_search(problem, options=ParetoSearchOptions(
...     population_size=4, max_iterations=1, survival="reference-directions", rng=7,
... ))
>>> spread.history[0].niche_indices.shape
(4,)
>>> focused = pareto_search(problem, options=ParetoSearchOptions(
...     population_size=4, max_iterations=1, survival="reference-points",
...     aspiration_points=np.array([[0.25, 0.25]]), epsilon=0.01, rng=7,
... ))
>>> focused.history[0].preference_ranks.shape
(4,)
>>> adaptive = pareto_search(problem, options=ParetoSearchOptions(
...     population_size=4, max_iterations=1, survival="adaptive-geometry", rng=7,
... ))
>>> adaptive.history[0].geometry_exponent
0.5
"""

from __future__ import annotations

import copy
from bisect import bisect_left
from dataclasses import dataclass, field
from fractions import Fraction
from math import comb, isqrt
from typing import Literal

import numpy as np
from numpy.random import Generator
from scipy.spatial import cKDTree

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import _domain_excess, account_evaluations
from designoptpy.point.methods.multiobjective import (
    HypervolumeOptions,
    _dominator_counts,
    _exact_float_values,
    normalize_by_intercepts,
    pareto_hypervolume,
    reference_directions,
)
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import (
    ConstraintValues,
    OptimizationProblem,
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
    """Options of :func:`pareto_search`.

    Attributes
    ----------
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th generation record, at least
        1.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 1. None keeps all.
    archive_size_limit : int | None, default=None
        Largest archive size, at least 1. A larger archive keeps the rows with the largest crowding
        distance: representative points, not a complete front. None keeps every
        nondominated row.
    max_iterations : int, default=100
        Largest number of generations, at least 0.
    population_size : int, default=100
        Number of members, at least 2.
    offspring_size : int | None, default=None
        Children per generation, at least 1. None uses ``population_size``.
    crossover_rate : float, default=0.8
        Probability in [0, 1] that a child is a convex combination of its two parents instead of a
        copy of the first parent.
    mutation_rate : float, default=0.2
        Probability in [0, 1] that each coordinate of a child mutates.
    mutation_scale : float, default=0.1
        Standard deviation of a mutation step as a fraction of the bound width, finite and at least
        0.
    max_stall_iterations : int, default=10
        Successive stalled generations that stop the run with CONVERGED, at least 1.
    front_tolerance : float, default=1e-6
        Finite and at least 0, default 1e-6, in raw objective units. It is the margin of a strict
        improvement in the dominance test, and the largest archive change that counts as a stall.
        Scaling an objective therefore changes dominance and stalling.
    rng : Generator | int | None, default=None
        Random generator of the method: a NumPy Generator, a seed (integer at least 0), or None for
        operating-system entropy. An integer seed creates a new generator at each solve.
    stop_callback : ParetoStopCallback | None, default=None
        Called after each generation, before the target and stall tests. A True return stops
        the run with STOPPED.
    hypervolume_reference_point : FloatArray | None, default=None
        Reference point of the hypervolume target, one finite value per objective, in raw objective
        units. A row that is not strictly below it in every objective adds no hypervolume. Give it
        together with ``hypervolume_target``. None sets no target.
    hypervolume_target : float | None, default=None
        Positive finite hypervolume, in the product of the objective units. An archive that reaches
        it after an update, the initial archive included, stops the run with OBJECTIVE_THRESHOLD.
        Give it together with ``hypervolume_reference_point``. None sets no target.
    hypervolume_options : HypervolumeOptions, default=HypervolumeOptions()
        Form of the hypervolume computation of the target test; the default record selects the
        slicing computation.
    skip_infeasible_objectives : bool, default=False
        False evaluates the objective and then the constraints of every design. True
        evaluates the constraints first and the objective only at the feasible designs, because the
        ranking, the selection, and the archive read only the violation of an infeasible design. The
        objective rows of infeasible designs are then NaN (unavailable) in ``population_objectives``
        and ``final_population_objectives``, and ``counts.objective`` counts only the evaluated
        rows. Contract: the value of an objective row must not depend on the other rows of its
        batch. With such a callback the designs, the random stream, the ranks, the survivors, and
        the archive stay the same. Other signals change: a budget can deny another batch, a
        non-finite objective at an infeasible design no longer raises, the callback order becomes
        constraints first, and a ``stop_callback`` that reads the unavailable rows can stop in
        another generation. Until the first feasible design, the objective column count is unknown,
        so the objective matrices have zero columns. In the mapped Pareto workflow the objective and
        the constraints share one cached model response, so the option adds model rows there; keep
        it off.
    offspring_sampling : {"per_child", "batched"}, default="per_child"
        Order of the random draws of the children, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`. ``"per_child"`` builds one child at a time and
        draws a value only when the child needs it. ``"batched"`` draws every value for all children
        as arrays and discards the values that a child does not use. Both give the same offspring
        distribution; the batched form makes about ten array operations per generation instead of
        about ten small calls per child. Tradeoff: the random stream changes, so a seeded run and an
        ``initial_rng_state`` replay give another run than with the default.
    survival : str, default="crowding"
        Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete
        (``"adaptive-geometry"``). This contract can change in DesignOptPy alone.
        ``"crowding"`` uses crowding distance (NSGA-II). ``"reference-directions"``
        uses reference lines (NSGA-III). ``"reference-points"`` uses aspiration points
        (R-NSGA-II). Both reference methods use extra random draws.
        ``"adaptive-geometry"`` fits the first feasible front (AGE-MOEA).
        Both ``"reference-points"`` and ``"adaptive-geometry"`` change tournaments.
    reference_directions : FloatArray | None, default=None
        Only for ``survival="reference-directions"``. Supply one or more distinct nonzero
        directions with finite nonnegative coordinates, one column per objective.
        Lengths do not matter. The first direction wins a distance tie. None uses the
        largest single Das-Dennis lattice from :func:`~designoptpy.point.reference_directions`
        that fits the population. If even the axes exceed that size, it uses all axes.
    aspiration_points : FloatArray | None, default=None
        Required only for ``survival="reference-points"``. Supply one or more rows
        of finite desired objective values in raw units, one column per objective.
        Points can lie outside the attainable range. They set no stopping target.
    epsilon : float | None, default=None
        Only for ``survival="reference-points"``. Finite nonnegative clearing radius
        in normalized Manhattan distance. None uses 0.001. Zero clears only duplicates.
        A larger radius usually spreads survivors over a wider region.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain, only one of the two
        hypervolume-target fields is given, or the reference point is not a finite nonempty vector.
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
    hypervolume_options: HypervolumeOptions = field(default_factory=HypervolumeOptions)
    skip_infeasible_objectives: bool = False
    offspring_sampling: Literal["per_child", "batched"] = "per_child"
    survival: Literal[
        "crowding", "reference-directions", "reference-points", "adaptive-geometry"
    ] = "crowding"
    reference_directions: FloatArray | None = None
    aspiration_points: FloatArray | None = None
    epsilon: float | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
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
        object.__setattr__(
            self,
            "survival",
            parse_choice(
                self.survival,
                ("crowding", "reference-directions", "reference-points", "adaptive-geometry"),
                name="survival",
            ),
        )
        if self.reference_directions is not None:
            if self.survival != "reference-directions":
                raise ValueError('reference_directions requires survival="reference-directions".')
            directions = as_float_array(
                self.reference_directions, name="reference_directions", ndim=2
            )
            if (
                directions.shape[0] == 0
                or directions.shape[1] < 2
                or not np.all(np.isfinite(directions))
                or np.any(directions < 0)
                or np.any(np.max(directions, axis=1) == 0)
            ):
                raise ValueError(
                    "reference_directions must have finite, nonnegative, nonzero rows "
                    "with at least two columns."
                )
            scaled = directions / np.max(directions, axis=1, keepdims=True)
            if np.unique(scaled, axis=0).shape[0] != directions.shape[0]:
                raise ValueError("reference_directions must specify distinct lines.")
            object.__setattr__(self, "reference_directions", directions)
        if self.survival == "reference-points":
            if self.aspiration_points is None:
                raise ValueError('survival="reference-points" requires aspiration_points.')
            points = as_float_array(self.aspiration_points, name="aspiration_points", ndim=2)
            if points.shape[0] == 0 or points.shape[1] < 2 or not np.all(np.isfinite(points)):
                raise ValueError(
                    "aspiration_points must have finite rows with at least two columns."
                )
            object.__setattr__(self, "aspiration_points", points)
            if self.epsilon is None:
                object.__setattr__(self, "epsilon", 0.001)
            elif not np.isfinite(self.epsilon) or self.epsilon < 0:
                raise ValueError("epsilon must be finite and nonnegative.")
        elif self.aspiration_points is not None or self.epsilon is not None:
            raise ValueError('aspiration_points and epsilon require survival="reference-points".')
        ImmutableArrayRecord.__post_init__(self)


@account_evaluations
def pareto_search(
    problem: OptimizationProblem, *, options: ParetoSearchOptions | None = None
) -> MultiobjectiveOptimizationResult:
    """Approximate the feasible Pareto front of a bounded problem with evolutionary search.

    The module docstring explains the method and its limits.

    Parameters
    ----------
    problem : OptimizationProblem
        Objective with at least two finite columns per design row, optional constraints, finite
        bounds, and at most ``population_size`` initial designs. The constraint sources keep their
        tolerances.
    options : ParetoSearchOptions | None
        None uses ``ParetoSearchOptions()``.

    Returns
    -------
    MultiobjectiveOptimizationResult
        The checked archive, the final population, the counts, and the generation records.
        ``success`` is True only for CONVERGED or OBJECTIVE_THRESHOLD with a nonempty checked
        archive. :class:`~designoptpy.point.OptimizationStatus` defines each status. This search
        uses:

        - CONVERGED: the archive stall, with rows left after the final check. With a target, a stall
          before the target also reports CONVERGED; a caller that requires the target reads
          OBJECTIVE_THRESHOLD.
        - OBJECTIVE_THRESHOLD: the archive hypervolume reached the target, and the checked archive
          still reaches it.
        - FINAL_OBJECTIVE_THRESHOLD_FAILED: the target was reached, but the final check removed
          rows, and the remaining archive is below the target.
        - INFEASIBLE: the run stalled or reached the target, but the final check removed every row.
        - STOPPED, MAX_ITERATIONS, or MAX_EVALUATIONS. A nonempty archive (``feasible`` True) then
          still holds usable tradeoffs.

        A denied offspring batch keeps the population and archive of the last completed generation;
        the interrupted generation has no record. A denied initial population gives an empty
        archive, ``final_population_objectives`` with zero columns, and
        ``final_population_constraints=None``. A denied final check keeps the unchecked archive;
        ``qualification_available`` is then False, and ``solver_status`` keeps the loop status. With
        a target, ``final_hypervolume`` and each record hold the hypervolume of their archive.

    Raises
    ------
    ValueError
        The bounds are not finite, there are more initial designs than ``population_size``, the
        objective has fewer than two columns or changes its column count, the reference point,
        directions or aspiration points have the wrong width, or objective spans, normalized
        values, distances or adaptive geometry scores exceed the float64 range.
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
    reference_point = options.hypervolume_reference_point
    directions = options.reference_directions
    points = options.aspiration_points

    def check_reference_widths(columns: int) -> None:
        """Check reference data once the first objective evaluation gives its width."""
        if directions is not None and directions.shape[1] != columns:
            raise ValueError("reference_directions must hold one column per objective.")
        if points is not None and points.shape[1] != columns:
            raise ValueError("aspiration_points must hold one column per objective.")
        if reference_point is not None and reference_point.shape[0] != columns:
            raise ValueError(
                "hypervolume_reference_point must hold one value per objective column."
            )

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
    if objective_columns is not None:
        check_reference_widths(objective_columns)
    target = options.hypervolume_target

    def archive_hypervolume(archive: FloatArray) -> float | None:
        """Return the hypervolume of archive objective rows; 0 for an empty archive.

        None without a target, and None when :func:`pareto_hypervolume` gives None.
        """
        if reference_point is None:
            return None
        if archive.shape[0] == 0:
            return 0.0
        return pareto_hypervolume(archive, reference_point, options=options.hypervolume_options)

    def reaches_target(hypervolume: float | None) -> bool:
        """Return whether a target is set and an available hypervolume reaches it."""
        return target is not None and hypervolume is not None and hypervolume >= target

    # The hypervolume is a function of the archive rows, so an unchanged archive reuses it.
    last_hypervolume = archive_hypervolume(archive_objectives)
    if reaches_target(last_hypervolume):
        status = OptimizationStatus.OBJECTIVE_THRESHOLD
        message = "The initial archive reached the hypervolume target."

    try:
        ranks: IntArray | None = None
        scores: FloatArray | None = None
        for iteration in range(1, options.max_iterations + 1):
            if status is OptimizationStatus.OBJECTIVE_THRESHOLD:
                break
            if ranks is None or scores is None:
                ranks, scores, _, _, _ = _constrained_ranking(
                    objectives, constraints, options, generator
                )
            offspring = (
                _offspring if options.offspring_sampling == "per_child" else _batched_offspring
            )(problem, population, ranks, scores, offspring_size, options, generator)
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
                check_reference_widths(objective_columns)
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
            combined_ranks, combined_scores, preference_ranks, cleared, exponent = (
                _constrained_ranking(combined_objectives, combined_constraints, options, generator)
            )
            order = np.lexsort((-combined_scores, combined_ranks))
            size = options.population_size
            selected = order[:size]
            niche_indices = niche_distances = None
            niche_selection_count = 0
            if (
                options.survival == "reference-directions"
                and combined_ranks[order[size - 1]] == combined_ranks[order[size]]
                and combined_constraints.feasible()[order[size]]
            ):
                if directions is None:
                    m = combined_objectives.shape[1]
                    partitions = 1
                    while comb(partitions + m, m - 1) <= size:
                        partitions += 1
                    directions = reference_directions(m, partitions)
                split_rank = combined_ranks[order[size]]
                accepted = selected[combined_ranks[selected] < split_rank]
                split = np.flatnonzero(combined_ranks == split_rank)
                pool = np.concatenate((accepted, split))
                normalized = normalize_by_intercepts(combined_objectives[pool])
                niches, distances = _associate_directions(normalized, directions)
                keep = _select_niches(niches, distances, accepted.size, size, generator)
                selected = pool[keep]
                niche_indices = niches[keep]
                niche_distances = distances[keep]
                niche_selection_count = size - accepted.size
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
            # survivor ranks equal the combined ranks.
            ranks = combined_ranks[selected]
            if preference_ranks is not None and cleared is not None:
                # Preserve the same random clearing decisions for parent selection.
                scores = combined_scores[selected]
                preference_ranks = preference_ranks[selected]
                cleared = cleared[selected]
            elif options.survival == "adaptive-geometry":
                scores = combined_scores[selected]
            else:
                # A split changes the neighbor gaps used by crowding.
                scores = _crowding_values(objectives, constraints, ranks, None)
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
                    niche_indices=niche_indices,
                    niche_distances=niche_distances,
                    niche_selection_count=niche_selection_count,
                    preference_ranks=preference_ranks,
                    cleared=cleared,
                    geometry_exponent=exponent,
                    survival_scores=scores if options.survival == "adaptive-geometry" else None,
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
    # unqualified: feasibility is unavailable. solver_status always keeps the loop status.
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
        solver_status=loop_status,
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


def _initial_population(
    problem: OptimizationProblem, population_size: int, generator: Generator
) -> FloatArray:
    """Return the supplied designs and uniform samples of the missing rows, projected to the domain.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds and at most ``population_size`` initial designs.
    population_size : int
        Number of population rows, at least 1.
    generator : Generator
        Random generator of the uniform draws.

    Returns
    -------
    FloatArray
        Projected population, shape (population_size, n_variables), supplied designs first.
    """
    remaining = population_size - problem.initial_design.shape[0]
    sampled = generator.uniform(
        problem.bounds.lower,
        problem.bounds.upper,
        size=(remaining, problem.bounds.dimension),
    )
    return problem.project(np.vstack((problem.initial_design, sampled)))


def _objective_values(problem: OptimizationProblem, points: FloatArray) -> FloatArray:
    """Return a finite copy of the objective matrix, one row per design.

    A one-dimensional response for one design becomes one row.

    Raises
    ------
    ValueError
        The output does not have one row per design, or holds NaN or infinity.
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

    Feasibility uses the tolerance of each constraint source, as the ranking does. The feasible rows
    go to the objective callback in their batch order.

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
        Objective rows, shape (n_samples, n_objectives): finite at feasible designs and NaN
        (unavailable) at infeasible designs. Without a feasible row, the width is
        ``objective_columns``, or zero while the count is unknown.

    Raises
    ------
    ValueError
        The objective output of the feasible rows has another row count or holds NaN or infinity.
    """
    feasible = constraints.feasible()
    if not np.any(feasible):
        return np.full((points.shape[0], objective_columns or 0), np.nan)
    values = _objective_values(problem, points[feasible])
    objectives = np.full((points.shape[0], values.shape[1]), np.nan)
    objectives[feasible] = values
    return objectives


def _constraint_values(problem: OptimizationProblem, points: FloatArray) -> ConstraintValues:
    """Return the constraint residuals of every design row, with the tolerance of each source.

    Without constraint sources, the record is empty with the same sample count.
    """
    return problem.evaluate_constraints(points)


def _offspring(
    problem: OptimizationProblem,
    population: FloatArray,
    ranks: np.ndarray,
    scores: FloatArray,
    offspring_size: int,
    options: ParetoSearchOptions,
    generator: Generator,
) -> FloatArray:
    """Generate projected children one at a time from tournament parents.

    For each child, two tournaments select parents a and b. With probability ``crossover_rate`` the
    child is ``f * a + (1 - f) * b`` with one uniform factor f in [0, 1) per coordinate; otherwise
    it is a copy of a. Each coordinate then mutates with probability ``mutation_rate`` by a normal
    step with standard deviation ``mutation_scale * width``.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds.
    population : FloatArray
        Current population, shape (n_population, n_variables).
    ranks : np.ndarray
        Integer rank per member, shape (n_population,); lower is better.
    scores : FloatArray
        Within-front score per member, shape (n_population,). Larger is better.
    offspring_size : int
        Number of children, at least 0.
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
        first = _tournament(ranks, scores, generator)
        second = _tournament(ranks, scores, generator)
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
    scores: FloatArray,
    offspring_size: int,
    options: ParetoSearchOptions,
    generator: Generator,
) -> FloatArray:
    """Generate projected children with array draws for all children at once.

    The rules are those of :func:`_offspring`. Every random value for every child is drawn in fixed
    array calls, and the values that a child does not use are discarded, for example the crossover
    factors of a copied child. The offspring distribution is the same; the random stream is not. The
    parameters and the return value are those of :func:`_offspring`.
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
            scores[member] != scores[rival],
            scores[member] > scores[rival],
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


def _tournament(ranks: np.ndarray, scores: FloatArray, generator: Generator) -> int:
    """Return the index of the better of two members drawn with replacement.

    The lower rank wins, then the larger score. A full tie is broken with probability
    one half. The two draws can give the same member.
    """
    candidates = generator.integers(0, ranks.size, size=2)
    first, second = int(candidates[0]), int(candidates[1])
    if ranks[first] != ranks[second]:
        return first if ranks[first] < ranks[second] else second
    if scores[first] != scores[second]:
        return first if scores[first] > scores[second] else second
    return first if generator.random() < 0.5 else second


def _constrained_ranking(
    objectives: FloatArray,
    constraints: ConstraintValues,
    options: ParetoSearchOptions,
    generator: Generator,
) -> tuple[IntArray, FloatArray, IntArray | None, BoolArray | None, float | None]:
    """Return front ranks, within-front scores and optional survival diagnostics.

    Feasible rows get nondominated-sorting ranks. Infeasible rows rank after
    every feasible row by their summed violation (``ConstraintValues.total_violation``). Sorted
    violations that ``numpy.isclose`` accepts with its default tolerances share a dense rank: the
    rank grows by one at each new violation level, without gaps.

    Parameters
    ----------
    objectives : FloatArray
        Objective rows, shape (n_population, n_objectives); finite at feasible rows.
    constraints : ConstraintValues
        Residuals of the same rows.
    options : ParetoSearchOptions
        Dominance tolerance and preference settings.
    generator : Generator
        Source of the clearing order.

    Returns
    -------
    ranks : IntArray
        Integer rank per row, starting at zero.
    scores : FloatArray
        Larger scores win within a rank.
    preference_ranks, cleared : IntArray | None, BoolArray | None
        As in ParetoIteration, for all rows before selection.
    geometry_exponent : float | None
        As in ParetoIteration.
    """
    feasible = constraints.feasible()
    violation = constraints.total_violation()
    ranks = np.empty(objectives.shape[0], dtype=np.int64)
    next_rank = 0
    if np.any(feasible):
        feasible_ranks = _nondominated_ranks(objectives[feasible], options.front_tolerance)
        ranks[feasible] = feasible_ranks
        next_rank = int(np.max(feasible_ranks)) + 1
    infeasible_indices = np.flatnonzero(~feasible)
    if infeasible_indices.size:
        order = infeasible_indices[np.argsort(violation[infeasible_indices], kind="stable")]
        sorted_violation = violation[order]
        # A sorted violation that is not close to its predecessor starts a new dense level.
        new_level = ~np.isclose(sorted_violation[1:], sorted_violation[:-1])
        ranks[order] = next_rank + np.concatenate(([0], np.cumsum(new_level)))
    if options.survival == "adaptive-geometry":
        scores = -violation
        exponent = None
        if np.any(feasible):
            scores[feasible], exponent = _adaptive_scores(objectives[feasible], ranks[feasible])
        return ranks, scores, None, None, exponent
    if options.aspiration_points is None:
        return ranks, _crowding_values(objectives, constraints, ranks, None), None, None, None

    assert options.epsilon is not None
    preferences = np.zeros(len(ranks), dtype=np.int64)
    cleared = np.zeros(len(ranks), dtype=bool)
    scores = -violation
    if np.any(feasible):
        preferences[feasible], cleared[feasible] = _reference_preferences(
            objectives[feasible],
            ranks[feasible],
            options.aspiration_points,
            options.epsilon,
            generator,
        )
        # A penalty of one population size puts every cleared member after every
        # uncleared member of its front while preserving the order within each group.
        scores[feasible] = -preferences[feasible] - len(ranks) * cleared[feasible]
    return ranks, scores, preferences, cleared, None


def _normalize_geometry(
    objectives: FloatArray, first: BoolArray
) -> tuple[FloatArray, BoolArray, float | None]:
    """Fit the first front and use its origin, intercepts and exponent for all ranks."""
    with np.errstate(over="ignore"):
        shifted = objectives - np.min(objectives[first], axis=0)
    if not np.all(np.isfinite(shifted)):
        raise ValueError("Objective spans exceed the float64 range. Rescale the objectives.")
    spans = np.max(shifted[first], axis=0)
    varying = spans > 0
    scales = np.where(varying, spans, np.max(shifted, axis=0))
    with np.errstate(over="ignore", under="ignore"):
        normalized = np.divide(shifted, scales, out=np.zeros_like(shifted), where=scales > 0)
    if not np.all(np.isfinite(normalized)) or np.any((shifted != 0) & (normalized == 0)):
        raise ValueError("Normalized objectives exceed the float64 range. Rescale the objectives.")

    front = normalized[first][:, varying]
    size, dimensions = front.shape
    extreme = np.zeros(size, dtype=bool)
    if dimensions == 0:
        return normalized, extreme, None
    # Work in units of column spans so objective units cannot bias the rank test.
    axes = np.argmax(front, axis=0)
    extreme[axes] = True
    if dimensions == 1:
        return normalized, extreme, None
    if np.count_nonzero(extreme) == dimensions:
        try:
            coefficients, _, rank, _ = np.linalg.lstsq(front[axes], np.ones(dimensions), rcond=None)
            full_rank = rank == dimensions
        except np.linalg.LinAlgError:
            full_rank = False
        # A coefficient is the reciprocal of the intercept in these units.
        if full_rank and np.all(np.isfinite(coefficients)) and np.all(coefficients > 0):
            with np.errstate(over="ignore", under="ignore"):
                normalized[:, varying] *= coefficients
            if not np.all(np.isfinite(normalized)) or np.any((shifted != 0) & (normalized == 0)):
                raise ValueError("Normalized objectives exceed the float64 range.")
            front = normalized[first][:, varying]

    # The mean gives the coordinate of the orthogonal projection onto the diagonal.
    means = np.mean(front, axis=1)
    distance = np.hypot.reduce(front - means[:, None], axis=1)
    center = int(np.argmin(distance))
    coordinate = means[center]
    if extreme[center] or not 0 < coordinate < 1:
        return normalized, extreme, None
    exponent = -np.log(dimensions) / np.log(coordinate)
    return normalized, extreme, float(exponent)


def _lp_lengths(rows: FloatArray, exponent: float) -> FloatArray:
    """Scale each row before raising it to a power so large exponents stay usable."""
    absolute = np.abs(rows)
    scale = np.max(absolute, axis=1)
    with np.errstate(under="ignore", over="ignore"):
        relative = absolute / np.where(scale > 0, scale, 1)[:, None]
        total = np.sum(relative**exponent, axis=1)
        lengths = scale * total ** (1 / exponent)
        # A small exponent can overflow the power before a tiny scale cancels it.
        overflow = np.isinf(lengths)
        if overflow.any():
            lengths[overflow] = np.exp(np.log(scale[overflow]) + np.log(total[overflow]) / exponent)
    if not np.all(np.isfinite(lengths)):
        raise ValueError("Adaptive geometry distances exceed the float64 range.")
    return lengths


def _adaptive_scores(objectives: FloatArray, ranks: IntArray) -> tuple[FloatArray, float | None]:
    """Assign AGE-MOEA scores to feasible members, one first-front neighbor at a time."""
    first = ranks == 0
    normalized, extreme, estimate = _normalize_geometry(objectives, first)
    exponent = 1.0 if estimate is None else estimate
    proximity = _lp_lengths(normalized, exponent)
    # A tolerance can put the ideal point and nearby rows in the same front.
    priority = np.finfo(float).max
    scores = np.full(len(ranks), priority)
    with np.errstate(over="ignore"):
        scores[~first] = 1 / proximity[~first]

    front = normalized[first]
    radii = proximity[first]
    protected = extreme | (radii == 0)
    assigned = np.full(len(front), priority)
    remaining = np.flatnonzero(~protected)
    nearest = np.full(len(front), np.inf)
    second = np.full(len(front), np.inf)
    neighbors = np.flatnonzero(protected)
    # Only the newest neighbors can improve either minimum. This avoids a full
    # distance matrix and visits each pair of interior members once.
    while remaining.size:
        for neighbor in neighbors:
            distances = _lp_lengths(front[remaining] - front[neighbor], exponent)
            previous = nearest[remaining]
            second[remaining] = np.minimum(second[remaining], np.maximum(previous, distances))
            nearest[remaining] = np.minimum(previous, distances)
        with np.errstate(over="ignore"):
            diversity = nearest[remaining]
            # With a positive tolerance one row can be extreme on every axis.
            if len(front) - remaining.size >= 2:
                diversity += second[remaining]
            values = diversity / radii[remaining]
        winner = int(np.argmax(values))
        chosen = remaining[winner]
        assigned[chosen] = values[winner]
        neighbors = remaining[winner : winner + 1]
        remaining = np.delete(remaining, winner)
    scores[first] = assigned
    if not np.all(np.isfinite(scores)):
        raise ValueError("Adaptive geometry scores exceed the float64 range.")
    return scores, estimate


def _distance_ranks(front: FloatArray, point: FloatArray, spans: FloatArray) -> IntArray:
    """Rank normalized distances, resolving close comparisons before rounding.

    A distant aspiration point can make two different norms round to the same float.
    In that case compare squared distances as exact ratios of the supplied floats.
    """
    with np.errstate(over="ignore"):
        distances = np.hypot.reduce((front - point) / spans, axis=1)
    if not np.all(np.isfinite(distances)):
        raise ValueError("Normalized distances to aspiration_points exceed the float64 range.")
    order = np.argsort(distances)
    ordered = distances[order]
    # Subtraction, division and the accumulated norm each contribute rounding error.
    # This guard selects the comparison method. It never declares two rows tied.
    margin = (len(point) + 4) * np.finfo(float).eps * ordered[1:]
    close = np.flatnonzero(np.diff(ordered) <= margin)
    if close.size and np.any(front[order[close]] != front[order[close + 1]]):
        target = [Fraction(float(x)) for x in point]
        widths = [Fraction(float(x)) for x in spans]
        squared = [
            sum(
                ((Fraction(float(x)) - y) / width) ** 2
                for x, y, width in zip(row, target, widths, strict=True)
            )
            for row in front
        ]
        sorted_squared = sorted(squared)
        return np.array([bisect_left(sorted_squared, d) + 1 for d in squared], dtype=np.int64)
    return np.asarray(np.searchsorted(ordered, distances), dtype=np.int64) + 1


def _reference_preferences(
    objectives: FloatArray,
    ranks: IntArray,
    points: FloatArray,
    epsilon: float,
    generator: Generator,
) -> tuple[IntArray, BoolArray]:
    """Rank and clear each feasible front using common feasible population spans."""
    with np.errstate(over="ignore"):
        spans = np.ptp(objectives, axis=0)
    if not np.all(np.isfinite(spans)):
        raise ValueError("Objective spans exceed the float64 range. Rescale the objectives.")
    varying = spans > 0
    spans = spans[varying]
    values = objectives[:, varying]
    points = points[:, varying]
    preferences = np.full(len(ranks), len(ranks), dtype=np.int64)
    cleared = np.zeros(len(ranks), dtype=bool)
    for rank in np.unique(ranks):
        members = np.flatnonzero(ranks == rank)
        if members.size == 1:
            preferences[members] = 1
            continue
        front = values[members]
        for point in points:
            positions = _distance_ranks(front, point, spans)
            preferences[members] = np.minimum(preferences[members], positions)

        # A random permutation lets us skip cleared members without redrawing.
        order = generator.permutation(members)
        for position, center in enumerate(order):
            if cleared[center]:
                continue
            remaining = order[position + 1 :]
            gaps = np.abs(values[remaining] - values[center])
            if epsilon == 0:
                # Compare before scaling so underflow cannot create duplicates.
                cleared[remaining] |= np.all(gaps == 0, axis=1)
            else:
                cleared[remaining] |= np.sum(gaps / spans, axis=1) <= epsilon
    return preferences, cleared


def _crowding_values(
    objectives: FloatArray,
    constraints: ConstraintValues,
    ranks: np.ndarray,
    constraint_tolerance: float | None,
) -> FloatArray:
    """Return the crowding value of each member within its rank.

    Parameters
    ----------
    objectives : FloatArray
        Objective rows, shape (n_population, n_objectives); finite at feasible rows.
    constraints : ConstraintValues
        Residuals of the same rows.
    ranks : np.ndarray
        Integer rank per row from :func:`_constrained_ranking`, shape (n_population,).
    constraint_tolerance : float | None
        Feasibility tolerance of every column, or None for the tolerance of each source.

    Returns
    -------
    FloatArray
        Crowding distance of each feasible row within its front (infinite at the front boundaries),
        and the negative summed violation of each infeasible row, so that a smaller violation is
        better within its rank. Shape (n_population,).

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
    """Return the nondominated-sorting rank of each objective row, starting at zero.

    The function counts the dominators of every row. The rows without a dominator form the first
    front. After each front, it subtracts from every unranked row its dominators in that front; the
    rows whose count reaches zero form the next front. The relation is acyclic, so each step finds a
    front. The work is ``O(n**2 * m)`` comparisons for n rows and m objectives, in blocks, so the
    full quadratic dominance graph is never stored.

    Parameters
    ----------
    objectives : FloatArray
        Finite objective rows, shape (n_rows, n_objectives).
    tolerance : float
        Margin of a strict improvement, at least 0.

    Returns
    -------
    np.ndarray
        Integer rank of each row, shape (n_rows,).

    Raises
    ------
    FloatingPointError
        No front was found while rows remain unranked.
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


def _nearest_line_exact(row: FloatArray, directions: FloatArray) -> tuple[int, float]:
    """Recover the nearest line when scaling would erase a small coordinate.

    Maximizing the squared projection minimizes the squared perpendicular distance.
    Subtract the best squared projection from the squared length in exact arithmetic.
    """
    values = [Fraction(float(x)) for x in row]
    best = Fraction(-1)
    best_index = 0
    for index, direction in enumerate(directions):
        line = [Fraction(float(x)) for x in direction]
        dot = sum((x * y for x, y in zip(values, line, strict=True)), Fraction())
        weight = dot / sum((y * y for y in line), Fraction())
        if dot * weight > best:
            best = dot * weight
            best_index = index
    squared = sum((x * x for x in values), Fraction()) - best
    if not squared:
        return best_index, 0.0

    # Round the length once. Even a rounded intermediate norm can put a distance
    # on the wrong side of half the smallest subnormal unit.
    exponent = squared.numerator.bit_length() - squared.denominator.bit_length()
    if squared < Fraction(2) ** exponent:
        exponent -= 1
    # Binary64 has 52 stored fraction bits. Subnormal spacing is 2**-1074.
    unit = Fraction(2) ** max(exponent // 2 - 52, -1074)
    units_squared = squared / (unit * unit)
    lower = isqrt(int(units_squared))
    # Compare against the squared midpoint. An exact tie goes to the even neighbor.
    midpoint_squared = Fraction((2 * lower + 1) ** 2, 4)
    if units_squared > midpoint_squared or (units_squared == midpoint_squared and lower % 2):
        lower += 1
    if lower == 0:
        raise ValueError("Reference line distance is too small for float64.")
    try:
        distance = float(lower * unit)
    except OverflowError as error:
        raise ValueError("Reference line distances exceed the float64 range.") from error
    return best_index, distance


def _associate_directions(
    normalized: FloatArray, directions: FloatArray
) -> tuple[IntArray, FloatArray]:
    """Return each normalized row's nearest line index and perpendicular distance.

    Both matrices have one column per objective. Scale by each row's largest
    coordinate to bound dot products. The projection residual keeps small distances
    that subtraction of squared lengths could lose.
    """
    lines = directions / np.max(directions, axis=1, keepdims=True)
    tiny = np.finfo(float).tiny
    extreme_lines = np.any((directions != 0) & (lines < tiny))
    squared_lengths = np.sum(lines**2, axis=1)
    indices = np.empty(len(normalized), dtype=np.int64)
    distances = np.empty(len(normalized))
    # Limit the size of the pairwise distance matrix when many lines are supplied.
    block_size = max(1, 262144 // len(lines))
    for start in range(0, len(normalized), block_size):
        block = slice(start, start + block_size)
        rows = normalized[block]
        scales = np.max(rows, axis=1)
        scaled = rows / np.where(scales > 0, scales, 1.0)[:, None]
        projection = np.einsum("ij,kj->ik", scaled, lines) / squared_lengths
        perpendicular = np.zeros_like(projection)
        for axis in range(rows.shape[1]):
            residual = scaled[:, axis, None] - projection * lines[:, axis]
            np.hypot(perpendicular, residual, out=perpendicular)
        indices[block] = np.argmin(perpendicular, axis=1)
        with np.errstate(over="ignore"):
            distances[block] = perpendicular[np.arange(len(rows)), indices[block]] * scales
        extreme_rows = np.any((rows != 0) & (scaled < tiny), axis=1)
        for offset in np.flatnonzero(extreme_rows | extreme_lines):
            indices[start + offset], distances[start + offset] = _nearest_line_exact(
                rows[offset], directions
            )
    if not np.all(np.isfinite(distances)):
        raise ValueError("Reference line distances exceed the float64 range.")
    return indices, distances


def _select_niches(
    niches: IntArray,
    distances: FloatArray,
    accepted: int,
    size: int,
    generator: Generator,
) -> IntArray:
    """Keep the accepted prefix and fill the remaining places from the split front.

    The line indices and distances share the row order of the selection pool.
    Return indices into that pool in selection order.
    """
    counts = np.bincount(niches[:accepted], minlength=int(niches.max()) + 1)
    candidates: list[list[int]] = [[] for _ in range(len(counts))]
    for row in range(accepted, len(niches)):
        candidates[niches[row]].append(row)

    # Exhausted niches cannot compete, even if they have the smallest count.
    available = np.flatnonzero([len(group) for group in candidates])
    keep = np.arange(size, dtype=np.int64)
    for position in range(accepted, size):
        occupancy = counts[available]
        least = available[occupancy == occupancy.min()]
        niche = least[generator.integers(len(least))]
        group = candidates[niche]
        if counts[niche] == 0:
            choice = int(np.argmin(distances[group]))
        else:
            choice = int(generator.integers(len(group)))
        keep[position] = group.pop(choice)
        counts[niche] += 1
        if not group:
            available = available[available != niche]
    return keep


def _crowding_distance(objectives: FloatArray) -> FloatArray:
    """Return the NSGA-II crowding distance of each row of one front.

    Boundary rows get infinite distance. An interior row gets the sum over the objectives of the gap
    between its two neighbors, divided by the span of the objective. A constant objective adds
    nothing. For at most two rows, every row gets infinite distance.

    Parameters
    ----------
    objectives : FloatArray
        Finite objective rows of one front, shape (n_rows, n_objectives).

    Returns
    -------
    FloatArray
        Dimensionless distances, shape (n_rows,).

    Raises
    ------
    ValueError
        The span of an objective column exceeds the float64 range. The function does not rescale the
        column; the caller must rescale the objectives.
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
    """Merge the feasible new rows into the nondominated archive.

    Duplicate (design, objective) pairs are removed. Only rows that no other row dominates stay. The
    archive rows are mutually nondominated, and dominance between two rows depends only on these two
    rows, so only the pairs with a new row need a test. The result equals a full test, at
    ``O((n_archive + n_new) * n_new)`` pair comparisons instead of ``O((n_archive + n_new)**2)``.

    Parameters
    ----------
    archive_designs, archive_objectives : FloatArray
        Current archive, shapes (n_archive, n_variables) and (n_archive, n_objectives). The rows
        must be mutually nondominated under ``front_tolerance``.
    new_designs, new_objectives : FloatArray
        New observations, shapes (n_new, n_variables) and (n_new, n_objectives).
    new_constraints : ConstraintValues
        Residuals of the new observations.
    constraint_tolerance : float | None
        Feasibility tolerance of every column, or None for the tolerance of each source.
    front_tolerance : float
        Margin of a strict improvement in the dominance test, at least 0.
    archive_size_limit : int | None
        Largest archive size, at least 1; the rows with the largest crowding distance stay, in
        stable order. None for no limit.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Archive designs and objectives. Without a feasible new row, these are the input arrays;
        otherwise they are new arrays.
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
    """Return the Hausdorff distance between two archive objective sets, in raw objective units.

    The distance is the larger of the two largest nearest-neighbor Euclidean distances, one in each
    direction, so it does not depend on the row order.

    Returns
    -------
    float
        Distance at least 0, or positive infinity when the archive size changed or the previous
        archive is empty.
    """
    if previous.shape != current.shape or previous.size == 0:
        return np.inf
    # Equal rows in equal order are at distance zero; the trees would give the same zero.
    if np.array_equal(previous, current):
        return 0.0
    forward = np.max(cKDTree(current).query(previous)[0])
    reverse = np.max(cKDTree(previous).query(current)[0])
    return float(max(forward, reverse))
