# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Multistart search in a finite continuous box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Different starts can lead a local solver to different basins of attraction.
A basin contains the starts from which that solver reaches the same solution.
The first batch includes the supplied designs. Uniform draws fill the remaining
rows. Starting at every usable sample gives the most coverage of that batch.

Multi-level single linkage (MLSL, Rinnooy Kan and Timmer, 1987) screens the
accumulated samples. For N samples in a box of free dimension n and volume V,
the critical ball has volume V sigma log(N) / N. A strictly better sample
within that ball blocks a start. A blocked sample can become eligible later
as the radius shrinks. Distances use physical coordinates, so units matter.

Scatter search maintains a reference set of low-merit and widely separated
designs. It starts at the best initial trial. Later batches interpolate and
extrapolate between reference points, clip to bounds and add uniform draws.
The filters follow Ugray et al. (2007).
The merit threshold tracks accepted trial values and rises after repeated
rejections. The distance filter models each feasible basin as a ball. Its
radius scales with the longest observed trip from a start to that candidate.
These approximations can exclude a better basin.

Samples and freshly evaluated local endpoints compete under the same outer
policy. The comparisons follow :mod:`designoptpy.point.methods.population`.
Scatter screening adds a fixed multiple of the sum of absolute constraint
violations to the outer merit. This penalty requires no local multipliers
and need not be exact. Local solvers use their own evaluation policies.

The optional posterior mean (Boender and Rinnooy Kan, 1987) assumes independent
uniform starts, deterministic convergence to isolated minima, a flat prior
on their count and uniform prior basin proportions. If s runs find w distinct
minima, the estimated total is w (s - 1) / (s - w - 2). A local stop test
cannot verify these assumptions. A candidate may even be a saddle point.
Neither the estimate nor the search certifies global optimality.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0]**2 - 1)**2, [[-0.8], [0.8]], [-2], [2])
>>> options = MultistartOptions(batch_size=2, max_iterations=1)
>>> result = multistart(problem, options=options)
>>> sorted(round(float(run.result.point[0])) for run in result.candidates)
[-1, 1]
>>> result.success
False
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._local_run import (
    LocalRunRecord,
    _run_local,
    _validate_local_solver,
)
from designoptpy.point.methods.population import (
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
    IterationRecord,
    ObjectiveEvaluation,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)
from designoptpy.point.workflow_dispatch import SolverOptions


@dataclass(frozen=True, slots=True, eq=False)
class MultistartOptions(ImmutableArrayRecord):
    """Controls for :func:`multistart`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    start_selection : {"all", "mlsl", "scatter-search"}, default="all"
        Start at every finite sample, use multi-level single linkage, or filter
        scatter-search trials. Tradeoff: screening saves runs but can miss a basin.
    local_solver : str, default="nelder-mead"
        Name of a registered local scalar solver.
    local_options : SolverOptions | None, default=None
        Options of that solver, including its evaluation policy and random seed.
        None uses its defaults.
    batch_size : int, default=8
        Samples per batch, at least the number of initial rows and at least one.
        Scatter search requires at least two. The reference set holds up to
        ``max(2, floor(sqrt(batch_size)))`` designs.
    max_iterations : int, default=4
        Maximum number of batches, at least one. Each batch includes its local runs.
    max_evaluations : int, default=100000
        Combined objective and nonlinear constraint rows, at least zero.
        Each local run leaves room for one fresh outer observation of its endpoint.
    sigma : float, default=4.0
        Finite positive MLSL volume factor. Tradeoff: larger balls block more starts.
    penalty_weight : float, default=1000.0
        Finite positive penalty per unit violation for scatter screening.
    distance_factor : float, default=0.75
        Finite positive scatter basin radius factor. Tradeoff: larger radii can
        exclude nearby solutions.
    wait_cycle : int, default=20
        Consecutive merit rejections before raising the scatter threshold, at least one.
    threshold_factor : float, default=0.2
        Finite positive threshold increase as a fraction of one plus its magnitude.
    candidate_tolerance : float, default=1e-6
        Finite nonnegative Euclidean distance for merging endpoints in design units.
    estimate_unseen : bool, default=False
        Estimate the remaining number of minima. Requires ``start_selection="all"``.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Compare tolerance-adjusted constraint excess before merit, or compare merit alone.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Outer scalarization and merit. Constraint terms require ``"scalar-merit"``.
    rng : Generator | int | None, default=None
        Generator, nonnegative integer seed or None for operating-system entropy.
    history_stride : int, default=1
        Keep the first, latest and every such iteration. At least one.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least one. None keeps all retained records.
    retain_evaluations : bool, default=False
        Retain incumbent merit decompositions in history. This evaluates penalty and
        barrier functions even at zero weight.
    stop_callback : StopCallback | None, default=None
        Called after each batch, before the next draw. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        An option has the wrong type or violates a domain or combination above.
    """

    start_selection: Literal["all", "mlsl", "scatter-search"] = "all"
    local_solver: str = "nelder-mead"
    local_options: SolverOptions | None = None
    batch_size: int = 8
    max_iterations: int = 4
    max_evaluations: int = 100_000
    sigma: float = 4.0
    penalty_weight: float = 1000.0
    distance_factor: float = 0.75
    wait_cycle: int = 20
    threshold_factor: float = 0.2
    candidate_tolerance: float = 1e-6
    estimate_unseen: bool = False
    constraint_selection: ConstraintSelection = "feasible-first"
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate selection, local options and the sampling schedule before evaluation."""
        _normalize_real_fields(self)
        selection = parse_choice(
            self.start_selection, ("all", "mlsl", "scatter-search"), name="start_selection"
        )
        object.__setattr__(self, "start_selection", selection)
        name = _validate_local_solver(self.local_solver, self.local_options)
        object.__setattr__(self, "local_solver", name)
        validate_integer(
            self.batch_size, "batch_size", minimum=2 if selection == "scatter-search" else 1
        )
        validate_integer(self.max_iterations, "max_iterations", minimum=1)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.wait_cycle, "wait_cycle", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        for key in ("sigma", "penalty_weight", "distance_factor", "threshold_factor"):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{key} must be finite and positive.")
        if not math.isfinite(self.candidate_tolerance) or self.candidate_tolerance < 0:
            raise ValueError("candidate_tolerance must be finite and nonnegative.")
        for flag in ("estimate_unseen", "retain_evaluations"):
            if not isinstance(getattr(self, flag), bool):
                raise TypeError(f"{flag} must be a boolean.")
        if self.estimate_unseen and selection != "all":
            raise ValueError("estimate_unseen requires start_selection='all'.")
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
class MultistartIteration(IterationRecord):
    """A completed batch and the best outer observation so far.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    samples : FloatArray
        Newly evaluated trials, shape (batch_size, n_variables).
    sample_objectives : FloatArray
        Outer merits in sample order.
    starts : FloatArray
        Local starts in call order, one row per run. MLSL can select older samples.
    critical_distance : float | None
        Current MLSL radius in design units, or None for other policies.
    merit_threshold : float | None
        Scatter threshold after this batch, or None if unavailable or unused.
    """

    samples: FloatArray
    sample_objectives: FloatArray
    starts: FloatArray
    critical_distance: float | None
    merit_threshold: float | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultistartResult(OptimizationResult):
    """Best outer observation and the local evidence of a multistart search.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    final_constraints : ConstraintValues | None
        Residuals from the accepted observation, or None if no observation fit.
    local_runs : tuple[LocalRunRecord, ...]
        All attempted runs, including interrupted and unsuccessful solves.
    candidate_indices : tuple[int, ...]
        Indices in ``local_runs`` of finite endpoints with a finite outer observation.
        In order of increasing outer rank, keep each endpoint farther than
        ``candidate_tolerance`` from all previously retained ones.
    candidates : tuple[LocalRunRecord, ...]
        Runs identified by ``candidate_indices``. Local results keep their own merits.
    estimated_unseen_minima : float | None
        Posterior mean of the number of unseen minima. Only uniform draws count.
        None if disabled, a draw lacks a feasible converged result, or the mean
        does not exist. This diagnostic is not an optimality certificate.
    """

    final_constraints: ConstraintValues | None
    local_runs: tuple[LocalRunRecord, ...]
    candidate_indices: tuple[int, ...]
    estimated_unseen_minima: float | None

    @property
    def candidates(self) -> tuple[LocalRunRecord, ...]:
        """Return the representative runs with their local evidence."""
        return tuple(self.local_runs[index] for index in self.candidate_indices)


@dataclass(slots=True)
class _Sample:
    """One outer observation and its eligibility for later starts."""

    point: FloatArray
    rank: tuple[float, float]
    merit: float
    row: int
    started: bool = False
    nearest_better: float = math.inf


def _critical_distance(width: FloatArray, count: int, sigma: float) -> float:
    """Compute the MLSL radius in log space to avoid overflowing the box volume."""
    free = width[width > 0]
    n = len(free)
    if n == 0 or count == 1:
        return 0.0
    log_volume = math.fsum(math.log(side) for side in free)
    log_ball = log_volume + math.log(sigma) + math.log(math.log(count)) - math.log(count)
    radius_log = (log_ball + math.lgamma(1 + n / 2)) / n - math.log(math.pi) / 2
    if radius_log > math.log(np.finfo(float).max):
        raise ValueError("MLSL critical distance exceeds float64. Rescale the bounds or sigma.")
    return math.exp(radius_log)


def _scatter_distance(a: FloatArray, b: FloatArray, scale: float) -> float:
    """Compare distances in common units when the box diagonal exceeds float64."""
    if scale == 1.0:
        return math.dist(a, b)
    return math.hypot(*((a - b) * scale))


def _reference_set(pool: list[_Sample], size: int, scale: float) -> list[_Sample]:
    """Keep the best half by merit, then maximize distance to the chosen set."""
    distinct: dict[tuple[float, ...], _Sample] = {}
    for sample in sorted(pool, key=lambda sample: sample.merit):
        distinct.setdefault(tuple(sample.point), sample)
    ranked = list(distinct.values())
    elite = (size + 1) // 2
    reference = ranked[:elite]
    remaining = ranked[elite:]
    while remaining and len(reference) < size:
        distances = [
            min(_scatter_distance(row.point, member.point, scale) for member in reference)
            for row in remaining
        ]
        index = int(np.argmax(distances))
        if distances[index] == 0:
            break
        reference.append(remaining.pop(index))
    return reference


@dataclass(slots=True)
class _ScatterFilter:
    """Track the adaptive threshold and observed feasible basin radii."""

    options: MultistartOptions
    scale: float
    threshold: float | None = None
    rejected: int = 0
    basins: list[tuple[FloatArray, float]] = field(default_factory=list)

    def accepts(self, trial: _Sample) -> bool:
        """Update the merit threshold even if the distance test rejects the trial."""
        if self.threshold is not None and trial.merit > self.threshold:
            self.rejected += 1
            if self.rejected == self.options.wait_cycle:
                self.threshold += self.options.threshold_factor * (1 + abs(self.threshold))
                self.threshold = min(self.threshold, float(np.finfo(float).max))
                self.rejected = 0
            return False
        self.rejected = 0
        self.threshold = trial.merit
        return all(
            _scatter_distance(trial.point, center, self.scale)
            >= self.options.distance_factor * radius
            for center, radius in self.basins
        )

    def add_basin(self, start: FloatArray, endpoint: FloatArray) -> None:
        """Merge repeated endpoints and retain the largest start-to-endpoint distance."""
        distance = _scatter_distance(start, endpoint, self.scale)
        for index, (center, radius) in enumerate(self.basins):
            if math.dist(endpoint, center) <= self.options.candidate_tolerance:
                self.basins[index] = center, max(radius, distance)
                return
        self.basins.append((endpoint, distance))


def _distinct(runs: list[LocalRunRecord], indices: list[int], tolerance: float) -> tuple[int, ...]:
    """Keep the first representative of each neighborhood in the given order."""
    kept: list[int] = []
    for index in indices:
        point = runs[index].result.point
        if all(math.dist(point, runs[other].result.point) > tolerance for other in kept):
            kept.append(index)
    return tuple(kept)


def multistart(
    problem: OptimizationProblem, *, options: MultistartOptions | None = None
) -> MultistartResult:
    """Search a finite box by starting a local solver at selected samples.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous variables with finite bounds and widths. The first batch includes
        all supplied designs. Constraints and callbacks must suit the local solver
        at the selected starts, which may be infeasible.
    options : MultistartOptions | None
        None uses ``MultistartOptions()``.

    Returns
    -------
    MultistartResult
        Best sampled or rescored observation. A short budget admits a prefix
        of the samples. If none fit, the returned objective is NaN.

    Raises
    ------
    TypeError, ValueError
        The problem, local solver or callbacks violate their contracts.
    """
    controls = MultistartOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    result = _search(capped, options=controls, caller_problem=problem)
    return replace(result, problem=problem)


@account_evaluations
def _search(
    problem: OptimizationProblem, *, options: MultistartOptions, caller_problem: OptimizationProblem
) -> MultistartResult:
    """Select starts and compare complete observations inside one accounting boundary."""
    problem.require_continuous("multistart")
    bounds = problem.bounds
    with np.errstate(over="ignore"):
        width = bounds.width
    if not np.all(np.isfinite(width)):
        raise ValueError("multistart requires finite bounds and widths.")
    supplied = len(problem.initial_design)
    if supplied > options.batch_size:
        raise ValueError("batch_size cannot be smaller than the number of initial designs.")
    generator = np.random.default_rng(options.rng)
    initial_state = copy.deepcopy(generator.bit_generator.state)
    initial = problem.initial_design[0] if supplied else bounds.lower
    initial_value = math.nan
    best_point = initial
    best_rank = (math.inf, math.nan)
    witness: ConstraintValues | None = None
    evaluation: ObjectiveEvaluation | None = None
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    remaining = budget.total
    cost = 1 if problem.constraints is None else 1 + problem.constraints.callback_count
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    # Each coordinate difference fits, even when their Euclidean norm does not.
    # A common power of two preserves the shape of the box and avoids overflow.
    scale = 1.0 if math.isfinite(math.hypot(*width)) else 2.0 ** -(len(width).bit_length() // 2 + 1)
    scatter = _ScatterFilter(options, scale)
    reference: list[_Sample] = []
    archive: list[_Sample] = []
    radius: float | None = None
    history: list[MultistartIteration] = []
    runs: list[LocalRunRecord] = []
    ranks: dict[int, tuple[float, float]] = {}
    uniform_runs: list[int] = []
    uniform_draws = 0
    status = OptimizationStatus.MAX_ITERATIONS

    def observe(points: FloatArray) -> tuple[FloatArray, ConstraintValues, list[_Sample]]:
        """Compare every finite observation and keep the witness of the accepted row."""
        nonlocal best_point, best_rank, witness, evaluation, remaining
        values, constraints, records = _evaluate_batch(
            evaluator,
            points,
            skip_infeasible_objectives=False,
            retain_evaluations=options.retain_evaluations,
        )
        remaining -= len(points) * cost
        excess = _selection_excess(constraints, options.constraint_selection)
        merits = values
        if options.start_selection == "scatter-search":
            with np.errstate(over="ignore"):
                merits = values + options.penalty_weight * constraints.total_violation()
        samples: list[_Sample] = []
        for i, point in enumerate(points):
            rank = (float(excess[i]), float(values[i]))
            if witness is None or (
                math.isfinite(rank[1]) and (not math.isfinite(best_rank[1]) or rank < best_rank)
            ):
                best_point, best_rank = point, rank
                witness = constraints.row(i)
                evaluation = None if records is None else records[i]
            if math.isfinite(rank[1]):
                samples.append(_Sample(point, rank, float(merits[i]), i))
        return values, constraints, samples

    for iteration in range(1, options.max_iterations + 1):
        count = min(options.batch_size, remaining // cost)
        if count == 0:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        # Scatter combinations interpolate and extrapolate along reference lines.
        # Uniform draws keep the search from collapsing onto a lower-dimensional span.
        n_given = min(count, supplied) if iteration == 1 else 0
        points = np.empty((count, bounds.dimension))
        points[:n_given] = problem.initial_design[:n_given]
        combined = count // 2 if len(reference) >= 2 else 0
        for i in range(combined):
            left, right = generator.choice(len(reference), size=2, replace=False)
            a, b = reference[left].point, reference[right].point
            with np.errstate(over="ignore"):
                trial = a + generator.uniform(-0.5, 1.5) * (b - a)
            points[i] = np.clip(trial, bounds.lower, bounds.upper)
        draw = n_given + combined
        points[draw:] = generator.uniform(
            bounds.lower, bounds.upper, (count - draw, bounds.dimension)
        )
        uniform_draws += count - draw
        try:
            values, _, samples = observe(points)
        except EvaluationBudgetExceededError:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        if iteration == 1:
            initial, initial_value = points[0], float(values[0])
        if count < options.batch_size:
            status = OptimizationStatus.MAX_EVALUATIONS
            break

        if options.start_selection == "mlsl":
            radius = _critical_distance(width, iteration * count, options.sigma)
            # Compare each pair once. An old sample can gain a closer blocker,
            # or become eligible when the new radius falls below its old distance.
            for sample in samples:
                for other in archive:
                    if sample.rank == other.rank:
                        continue
                    worse = sample if sample.rank > other.rank else other
                    if not worse.started:
                        distance = math.dist(sample.point, other.point)
                        worse.nearest_better = min(worse.nearest_better, distance)
                archive.append(sample)
            trials = [s for s in archive if not s.started and s.nearest_better > radius]
            trials.sort(key=lambda sample: sample.rank)
        elif options.start_selection == "scatter-search":
            trials = [sample for sample in samples if math.isfinite(sample.merit)]
            reference = _reference_set(reference + trials, max(2, math.isqrt(count)), scale)
            if iteration == 1:
                trials = reference[:1]
        else:
            trials = samples

        before = len(runs)
        for trial in trials:
            if options.start_selection == "scatter-search" and not scatter.accepts(trial):
                continue

            # Reserve the outer observation. A local merit can use another scalarizer.
            if remaining < 2 * cost:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            trial.started = True
            allowance = remaining - cost
            run = _run_local(
                with_row_cap(problem, allowance),
                trial.point,
                solver=options.local_solver,
                options=options.local_options,
                caller_problem=caller_problem,
            )
            runs.append(run)
            remaining -= run.counts.objective + run.counts.constraints
            local = run.result
            if (
                math.isnan(local.objective_value)
                and local.status == OptimizationStatus.MAX_EVALUATIONS
            ):
                # A stricter per-solve cap can deny even the first observation.
                local_cap = getattr(options.local_options, "max_evaluations", None)
                if local_cap is not None and local_cap < allowance:
                    continue
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if (
                not math.isfinite(local.objective_value)
                or not problem.domain_contains(local.point)[0]
            ):
                continue
            try:
                _, constraints, endpoint = observe(local.point[None, :])
            except EvaluationBudgetExceededError:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if not endpoint:
                continue
            ranks[len(runs) - 1] = endpoint[0].rank
            if constraints.feasible()[0]:
                if options.start_selection == "scatter-search":
                    scatter.add_basin(trial.point, local.point)
                if (
                    options.estimate_unseen
                    and local.converged
                    and local.feasible
                    and trial.row >= n_given
                ):
                    uniform_runs.append(len(runs) - 1)
        if status == OptimizationStatus.MAX_EVALUATIONS:
            break

        history.append(
            MultistartIteration(
                iteration=iteration,
                point=best_point,
                objective_value=best_rank[1],
                evaluation=evaluation,
                samples=points,
                sample_objectives=values,
                starts=np.array([run.start for run in runs[before:]]).reshape(-1, bounds.dimension),
                critical_distance=radius,
                merit_threshold=scatter.threshold,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if remaining == 0:
            status = OptimizationStatus.MAX_EVALUATIONS
            break

    if status == OptimizationStatus.MAX_ITERATIONS and not math.isfinite(best_rank[1]):
        status = OptimizationStatus.NO_FINITE_CANDIDATE
    estimate = None
    if options.estimate_unseen and len(uniform_runs) == uniform_draws:
        w = len(_distinct(runs, uniform_runs, options.candidate_tolerance))
        if uniform_draws > w + 2:
            estimate = w * (w + 1) / (uniform_draws - w - 2)
    counts = [run.counts for run in runs]
    messages = {
        OptimizationStatus.MAX_ITERATIONS: "Reached the batch limit.",
        OptimizationStatus.MAX_EVALUATIONS: "The evaluation budget interrupted the search.",
        OptimizationStatus.STOPPED: "The stop callback requested termination.",
        OptimizationStatus.NO_FINITE_CANDIDATE: "No sample had a finite outer merit.",
    }
    return MultistartResult(
        problem=problem,
        point=best_point,
        objective_value=best_rank[1],
        final_constraints=witness,
        initial_point=initial,
        initial_objective_value=initial_value,
        status=status,
        success=False,
        message=messages[status],
        n_iterations=history[-1].iteration if history else 0,
        history=tuple(history),
        counts=EvaluationCounts(
            gradient=None
            if any(c.gradient is None for c in counts)
            else sum(c.gradient or 0 for c in counts),
            hessian=None
            if any(c.hessian is None for c in counts)
            else sum(c.hessian or 0 for c in counts),
            hessian_vector_products=sum(c.hessian_vector_products for c in counts),
            subproblems=sum(1 + c.subproblems for c in counts),
        ),
        initial_rng_state=initial_state,
        local_runs=tuple(runs),
        candidate_indices=_distinct(
            runs, sorted(ranks, key=ranks.__getitem__), options.candidate_tolerance
        ),
        estimated_unseen_minima=estimate,
    )
