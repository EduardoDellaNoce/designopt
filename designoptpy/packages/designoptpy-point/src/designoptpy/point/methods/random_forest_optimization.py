# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Sequential model-based optimization with a random forest.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

This method follows Sequential Model-based Algorithm Configuration (SMAC,
Hutter, Hoos and Leyton-Brown, 2011) for a bounded numerical design space.
It models the scalar merit, including any constraint terms selected in
``evaluation``. The lowest observed merit determines the incumbent. A small
merit alone cannot establish feasibility.

The forest fits regression trees to bootstrap samples of the finite observations.
For each candidate, the mean and variance across trees define an approximate
normal distribution for the merit. Expected improvement is the expected positive
decrease from the incumbent under that distribution. Tree disagreement can
vanish even in unobserved regions. Periodic uniform draws explore these regions
independently of the model.

The trees give constant predictions within a leaf. A local search therefore
compares finite steps instead of using derivatives. Starting at the best observed
designs, it tries both directions of a randomly chosen free coordinate. It moves to
a higher score or halves the step fraction. The best score among all probes
and a uniform pool selects the next design. A design with a finite observation
can repeat if every candidate already has one. The solver projects all draws
and probes onto the box and rounds integer variables before scoring them.
Neither the search nor its stopping rule certifies optimality.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 2)**2, [0], [0], [4], integer_variables=[0])
>>> options = RandomForestOptions(initial_evaluations=2, max_evaluations=8, rng=3)
>>> result = random_forest_optimization(problem, options=options)
>>> result.point.tolist()
[2.0]
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, NamedTuple

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods._regression_forest import fit_regression_forest
from designoptpy.point.methods._sequential_model import SequentialModelResult, SequentialSearch
from designoptpy.point.methods.bayesian_optimization import _normal_improvement
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    IterationRecord,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class RandomForestOptions(ImmutableArrayRecord):
    """Controls for :func:`random_forest_optimization`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_evaluations : int, default=10
        Initial observation count, at least 1 and enough for all supplied designs.
        Uniform draws fill the remaining rows.
    n_trees : int, default=16
        Bootstrap trees per fit, at least 2. Tradeoff: fewer trees reduce fit time
        but give less stable estimates of disagreement.
    random_candidates : int, default=128
        Uniform candidates per model search, at least 1. Tradeoff: a smaller pool
        costs less to score but can miss a promising region.
    local_starts : int, default=5
        Maximum number of distinct local starts per fit, at least 1.
        Tradeoff: fewer starts save probes but explore fewer neighborhoods.
    local_steps : int, default=8
        Pairs of probes per start, at least 1. Tradeoff: fewer pairs cost less
        but can stop the search before it reaches a better leaf.
    random_interval : int, default=5
        Draw a design without fitting a forest every such iteration, at least 2.
        The first iteration follows initialization.
    max_iterations : int, default=100
        Maximum number of observations after initialization, at least 0.
    max_evaluations : int, default=100
        Maximum combined objective and nonlinear constraint callback rows, at least 0.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint terms. The default merit ignores constraints.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative integer seed, or None for fresh entropy.
    history_stride : int, default=1
        Keep the first, latest and every such iteration, at least 1.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least 1. None keeps all retained records.
    stop_callback : StopCallback | None, default=None
        Receives every completed iteration. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        An option has the wrong type or lies outside its domain.
    """

    initial_evaluations: int = 10
    n_trees: int = 16
    random_candidates: int = 128
    local_starts: int = 5
    local_steps: int = 8
    random_interval: int = 5
    max_iterations: int = 100
    max_evaluations: int = 100
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check the forest, acquisition search and run limits."""
        _normalize_real_fields(self)
        validate_integer(self.initial_evaluations, "initial_evaluations", minimum=1)
        validate_integer(self.n_trees, "n_trees", minimum=2)
        validate_integer(self.random_candidates, "random_candidates", minimum=1)
        validate_integer(self.local_starts, "local_starts", minimum=1)
        validate_integer(self.local_steps, "local_steps", minimum=1)
        validate_integer(self.random_interval, "random_interval", minimum=2)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RandomForestIteration(IterationRecord):
    """One trial and the incumbent after its evaluation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    trial_point : FloatArray
        Evaluated design, shape (n_variables,).
    trial_value : float
        Observed merit of the trial.
    source : {"pool", "local", "random"}
        Winner of the model search from the uniform pool or local probes,
        or a random draw without a model.
    predicted_mean, predicted_standard_deviation, expected_improvement : float | None
        Forest prediction, tree spread and score at the trial in merit units.
        A random draw has None for each.
    acquisition_rows : int
        Designs scored in this iteration, including local starts and repeated probes.
    """

    trial_point: FloatArray
    trial_value: float
    source: Literal["pool", "local", "random"]
    predicted_mean: float | None
    predicted_standard_deviation: float | None
    expected_improvement: float | None
    acquisition_rows: int


class _Trial(NamedTuple):
    """A proposed observation and its pre-evaluation diagnostics."""

    point: FloatArray
    source: Literal["pool", "local", "random"]
    predicted_mean: float | None = None
    predicted_standard_deviation: float | None = None
    expected_improvement: float | None = None
    acquisition_rows: int = 0


def _maximize_improvement(
    problem: OptimizationProblem, search: SequentialSearch, options: RandomForestOptions
) -> _Trial:
    """Compare local probes and random candidates under the same fitted forest."""
    forest = fit_regression_forest(
        search.points, search.values, rng=search.rng, n_trees=options.n_trees
    )

    def score(points: FloatArray) -> FloatArray:
        mean, deviation = forest.predict_mean_std(points)
        # A finite incumbent and prediction of opposite signs can overflow on subtraction.
        # Halving both inputs halves expected improvement. Keep other queries in merit units.
        with np.errstate(over="ignore"):
            delta = search.value - mean
        overflow = np.isneginf(delta)
        delta[overflow] = search.value / 2 - mean[overflow] / 2
        deviation[overflow] /= 2
        gains = _normal_improvement(delta, deviation)
        gains[overflow] *= 2
        return gains

    bounds = problem.bounds
    pool = problem.project(
        search.rng.uniform(
            bounds.lower, bounds.upper, size=(options.random_candidates, bounds.dimension)
        )
    )
    candidates = [pool]
    scores = [score(pool)]

    ordered = search.points[np.argsort(search.values, kind="stable")]
    _, first = np.unique(ordered, axis=0, return_index=True)
    centers = ordered[np.sort(first)[: options.local_starts]]
    center_scores = score(centers)
    rows = np.arange(len(centers))
    fraction = np.full(len(centers), 0.25)
    widths = bounds.width
    minimum_step = np.zeros(bounds.dimension)
    if problem.has_integer_variables:
        indices = problem.integer_variables
        widths[indices] = np.floor(bounds.upper[indices]) - np.ceil(bounds.lower[indices])
        minimum_step[indices] = 1.0
    free = np.flatnonzero(widths)

    for _ in range(options.local_steps):
        if not len(free):
            break
        coordinates = search.rng.choice(free, size=len(centers))
        step = np.maximum(widths[coordinates] * fraction, minimum_step[coordinates])
        probes = np.repeat(centers, 2, axis=0)
        with np.errstate(over="ignore"):
            probes[2 * rows, coordinates] -= step
            probes[2 * rows + 1, coordinates] += step
        probes = problem.project(np.clip(probes, bounds.lower, bounds.upper))
        gains = score(probes)
        candidates.append(probes)
        scores.append(gains)

        best = 2 * rows + np.argmax(gains.reshape(-1, 2), axis=1)
        move = gains[best] > center_scores
        centers[move] = probes[best[move]]
        center_scores[move] = gains[best[move]]
        fraction[~move] *= 0.5

    # A whole leaf can tie an observed design. Prefer a new design when possible.
    points = np.vstack(candidates)
    improvements = np.concatenate(scores)
    order = np.argsort(-improvements, kind="stable")
    seen = {tuple(point) for point in search.points}
    winner = next((i for i in order if tuple(points[i]) not in seen), order[0])
    mean, deviation = forest.predict_mean_std(points[winner : winner + 1])
    return _Trial(
        point=points[winner],
        source="pool" if winner < len(pool) else "local",
        predicted_mean=float(mean[0]),
        predicted_standard_deviation=float(deviation[0]),
        expected_improvement=float(improvements[winner]),
        acquisition_rows=len(centers) + len(points),
    )


def random_forest_optimization(
    problem: OptimizationProblem, *, options: RandomForestOptions | None = None
) -> SequentialModelResult:
    """Minimize a scalar merit with a random forest and expected improvement.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Finite box with finite widths. Integer variables and constraints are optional.
        Each callback returns one output row per design.
    options : RandomForestOptions | None
        None uses ``RandomForestOptions()``.

    Returns
    -------
    SequentialModelResult
        Best observation, its constraint witness and the retained forest decisions.
        The search needs at least one finite initial merit to fit a forest.

    Raises
    ------
    ValueError
        A bound or width is nonfinite, there are too many supplied designs,
        or an evaluation violates its contract.
    """
    controls = RandomForestOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    return replace(_forest_search(capped, options=controls), problem=problem)


@account_evaluations
def _forest_search(
    problem: OptimizationProblem, *, options: RandomForestOptions
) -> SequentialModelResult:
    """Alternate model-guided and random evaluations within the callback row cap."""
    search = SequentialSearch(
        problem,
        initial_evaluations=options.initial_evaluations,
        rng=options.rng,
        evaluation=options.evaluation,
    )
    history: list[RandomForestIteration] = []
    model_fits = acquisition_rows = 0
    for iteration in range(1, options.max_iterations + 1):
        if search.status is not None:
            break
        if iteration % options.random_interval == 0:
            draw = search.rng.uniform(problem.bounds.lower, problem.bounds.upper)
            trial = _Trial(point=problem.project(draw)[0], source="random")
        else:
            trial = _maximize_improvement(problem, search, options)
            model_fits += 1
            acquisition_rows += trial.acquisition_rows
        observed = search.observe(trial.point)
        if observed is None:
            break
        history.append(
            RandomForestIteration(
                iteration=iteration,
                point=search.point,
                objective_value=search.value,
                trial_point=trial.point,
                trial_value=observed,
                source=trial.source,
                predicted_mean=trial.predicted_mean,
                predicted_standard_deviation=trial.predicted_standard_deviation,
                expected_improvement=trial.expected_improvement,
                acquisition_rows=trial.acquisition_rows,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            search.status = OptimizationStatus.STOPPED
            break
    return search.result(history, model_fits=model_fits, acquisition_rows=acquisition_rows)
