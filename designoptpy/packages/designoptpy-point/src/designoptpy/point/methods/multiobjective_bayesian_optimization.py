# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select expensive observations by expected improvement of a scalar score or Pareto volume.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Pareto efficient global optimization (ParEGO, Knowles, 2006) draws weights
uniformly on the unit simplex at each step. Each objective spans its observed
range from zero to one. Constant columns contribute zero. The augmented
Chebyshev score adds a fraction of the sum of weighted objectives to their
maximum. Changing weights explores different tradeoffs. A Gaussian process
(GP) models the new score of every observation. Expected improvement measures
the expected decrease below the best feasible score, or the best observed
score until a feasible design exists.

Expected hypervolume improvement (EHVI, Emmerich, Giannakoglou and Naujoks,
2006) uses independent GPs for the minimized objectives. The gain is the
volume between a new objective row and a fixed reference that the feasible
archive does not already dominate. In the plane the front divides the free
region into vertical strips. Independence makes each expected area the
product of an expected width and height. In higher dimensions Monte Carlo
sampling estimates this gain from predicted objective rows and uniform
points within their boxes. Shared random draws aid comparisons.

Both methods use latent predictions for deterministic responses. They
maximize the acquisition over a finite trial set in the projected box.
Constraints filter the archive and the improvement baseline. They do not
restrict trials, so the objective must accept infeasible designs. A narrow
feasible region can be missed. The archive establishes nondominance only
among feasible observations.

Examples
--------
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: np.column_stack((x, 1 - x)), [[0], [1]], [0], [1])
>>> options = MultiobjectiveBayesianOptions(
...     acquisition="ehvi", initial_evaluations=2, max_iterations=1, rng=3)
>>> result = multiobjective_bayesian_optimization(problem, options=options)
>>> result.counts.objective, result.model_fits, len(result.pareto_designs)
(3, 2, 3)
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.random import Generator
from scipy.special import erfcx, log_ndtr, logsumexp

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import _domain_excess, account_evaluations, with_row_cap
from designoptpy.point.methods.bayesian_optimization import (
    GaussianProcess,
    _normal_improvement,
    expected_improvement,
)
from designoptpy.point.methods.multiobjective import (
    _exact_float_values,
    achievement_scalarizing_function,
    nondominated_mask,
    pareto_hypervolume,
)
from designoptpy.point.methods.pareto_search import (
    _front_change,
    _initial_population,
    _objective_values,
)
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    MultiobjectiveOptimizationResult,
    OptimizationStatus,
    ParetoIteration,
    _retain_history,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultiobjectiveBayesianIteration(ParetoIteration):
    """One acquisition search and its new observation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Population rows include all observations through this step. The models
    use the preceding observations. A stall means zero archive movement.

    Attributes
    ----------
    acquisition : {"parego", "ehvi"}
        Score used to select the new row.
    weights : FloatArray | None
        ParEGO multipliers in objective order, or None for EHVI.
    trial_points : FloatArray
        Distinct new candidates, one design per row.
    predicted_improvement : FloatArray
        Acquisition value of each trial, in scalar score or volume units.
    surrogates : tuple[GaussianProcess, ...]
        ParEGO score model or EHVI models in objective order. Empty without retention.
    log_marginal_likelihoods : FloatArray
        Fit likelihoods in model order, also available without model retention.
    training_sample_count : int
        Number of observations per fitted model.
    hypervolume : float | None
        Archive volume after this step. None outside the supported numerical range.
    counts : EvaluationCounts
        Cumulative callback counts and completed acquisition searches.
    elapsed_seconds : float
        Time from initialization through this step in seconds.
    """

    acquisition: Literal["parego", "ehvi"]
    weights: FloatArray | None
    trial_points: FloatArray
    predicted_improvement: FloatArray
    surrogates: tuple[GaussianProcess, ...]
    log_marginal_likelihoods: FloatArray
    training_sample_count: int
    counts: EvaluationCounts
    elapsed_seconds: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultiobjectiveBayesianResult(MultiobjectiveOptimizationResult):
    """Feasible archive and total Gaussian process work.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    model_fits : int
        Completed fits, including those before a denied observation.
    acquisition_rows : int
        Designs scored across all searches, including a search before a denied observation.
    history : tuple[MultiobjectiveBayesianIteration, ...]
        Retained acquisition steps.
    hypervolume_reference_point : FloatArray | None
        Fixed reference in objective units. None if unavailable.
    final_hypervolume : float | None
        Volume of the checked archive. None when qualification or geometry is unavailable.
    """

    model_fits: int
    acquisition_rows: int
    history: tuple[MultiobjectiveBayesianIteration, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class MultiobjectiveBayesianOptions(ImmutableArrayRecord):
    """Controls for :func:`multiobjective_bayesian_optimization`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    acquisition : {"parego", "ehvi"}, default="parego"
        Expected decrease of the scalar score or expected hypervolume gain.
    initial_evaluations : int, default=10
        Initial batch size before duplicate removal, at least 1.
        Uniform samples supplement the supplied starts.
    trial_batch_size : int, default=256
        Trials per search before removing repeated designs, at least 1.
        With at least three trials, the last two are the lower and upper bounds.
        The other trials are uniform. Tradeoff: fewer trials reduce work but can miss peaks.
    max_iterations : int, default=30
        Maximum new observations after initialization, at least 0.
    max_evaluations : int | None, default=None
        Additional cap on objective and nonlinear constraint rows, at least 0.
        None uses only the problem budget.
    augmentation : float, default=0.05
        Positive finite multiplier of the weighted sum for ParEGO.
    hypervolume_reference_point : FloatArray | None, default=None
        Fixed finite vector in objective units. Only rows strictly below it add volume.
        None adds 10% of each initial range to its maximum, including infeasible rows.
        Constant columns use 10% of their magnitude, or one for zero.
    monte_carlo_samples : int | None, default=None
        Positive samples per trial, required only for EHVI with more than two objectives.
        None keeps exact two-objective integration. Archive volumes always use exact geometry.
        Tradeoff: fewer samples reduce work but increase ranking errors.
    fit_hyperparameters : bool, default=True
        Fit GP covariance parameters by maximum likelihood.
        Tradeoff: False uses the starting values and can reduce prediction accuracy.
    retain_surrogates : bool, default=True
        Keep fitted models in each retained iteration.
    rng : Generator | int | None, default=None
        Generator, nonnegative seed, or None for fresh entropy.
    history_stride : int, default=1
        Keep the first, latest and every nth step, with n at least 1.
    history_limit : int | None, default=None
        Maximum retained records, at least 1. None keeps all selected steps.
    stop_callback : Callable[[MultiobjectiveBayesianIteration], bool] | None, default=None
        Return True after an observation to stop. None disables the callback.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, shape, value or combination.
    """

    acquisition: Literal["parego", "ehvi"] = "parego"
    initial_evaluations: int = 10
    trial_batch_size: int = 256
    max_iterations: int = 30
    max_evaluations: int | None = None
    augmentation: float = 0.05
    hypervolume_reference_point: FloatArray | None = None
    monte_carlo_samples: int | None = None
    fit_hyperparameters: bool = True
    retain_surrogates: bool = True
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: Callable[[MultiobjectiveBayesianIteration], bool] | None = None

    def __post_init__(self) -> None:
        """Validate acquisition settings and freeze the reference point."""
        _normalize_real_fields(self)
        object.__setattr__(
            self,
            "acquisition",
            parse_choice(self.acquisition, ("parego", "ehvi"), name="acquisition"),
        )
        validate_integer(self.initial_evaluations, "initial_evaluations", minimum=1)
        validate_integer(self.trial_batch_size, "trial_batch_size", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not np.isfinite(self.augmentation) or self.augmentation <= 0:
            raise ValueError("augmentation must be finite and positive.")
        if self.acquisition == "ehvi" and self.augmentation != 0.05:
            raise ValueError("Only acquisition='parego' accepts a custom augmentation.")
        if self.monte_carlo_samples is not None:
            validate_integer(self.monte_carlo_samples, "monte_carlo_samples", minimum=1)
            if self.acquisition != "ehvi":
                raise ValueError("monte_carlo_samples requires acquisition='ehvi'.")
        if self.hypervolume_reference_point is not None:
            point = _exact_float_values(
                self.hypervolume_reference_point, "hypervolume_reference_point"
            )
            if point.ndim != 1 or point.size < 2 or not np.all(np.isfinite(point)):
                raise ValueError("hypervolume_reference_point must be a finite objective vector.")
            object.__setattr__(self, "hypervolume_reference_point", point)
        for name in ("fit_hyperparameters", "retain_surrogates"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


def _initial_reference(values: FloatArray) -> FloatArray | None:
    """Choose one reference strictly above every initial observation, if representable."""
    low, high = values.min(axis=0), values.max(axis=0)
    # Scale before subtraction to handle ranges wider than the largest float.
    margin = np.where(
        low == high, np.where(high == 0, 1, 0.1 * np.abs(high)), 0.1 * high - 0.1 * low
    )
    with np.errstate(over="ignore", under="ignore"):
        reference = high + margin
        nearest = np.nextafter(high, np.inf)
    reference = np.where((reference > high) & np.isfinite(reference), reference, nearest)
    return reference if np.all(np.isfinite(reference)) else None


def _parego_scores(values: FloatArray, weights: FloatArray, augmentation: float) -> FloatArray:
    """Normalize each objective by its observed range before Chebyshev scalarization."""
    # Subtract first to preserve small differences on a large common offset.
    # A range that overflows fits after halving both endpoints.
    with np.errstate(over="ignore"):
        ranges = np.ptp(values, axis=0)
    wide = np.isinf(ranges)
    if np.any(wide):
        values = values.copy()
        values[:, wide] *= 0.5
        ranges[wide] = np.ptp(values[:, wide], axis=0)
    normalized = (values - values.min(axis=0)) / np.where(ranges == 0, 1, ranges)
    # The shared scalarizing function divides by its weights. ParEGO multiplies.
    return achievement_scalarizing_function(
        normalized, np.zeros(len(weights)), 1.0 / weights, augmentation=augmentation
    )


def _ehvi_exponents(
    means: FloatArray, deviations: FloatArray, inside: FloatArray, reference: FloatArray
) -> IntArray:
    """Choose a binary unit for each objective of each trial independently."""
    # Leave room for subtraction and normal draws. A shared unit across
    # trials could erase a small deviation next to a distant prediction.
    bounds = np.max(np.abs(np.vstack((inside, reference))), axis=0)
    magnitudes = np.maximum(bounds, np.maximum(np.abs(means), deviations))
    return np.asarray(np.frexp(magnitudes)[1], dtype=np.int64)


def _log_expected_length(gain: FloatArray, deviation: FloatArray) -> FloatArray:
    """Keep normal tail lengths in log units until both sides of the strip contribute."""
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        result = np.log(_normal_improvement(gain, deviation))
        # For a shortfall of t standard deviations, factor out the normal density.
        # The scaled complementary error function gives Phi(-t) / phi(t) without
        # first rounding either small probability to zero.
        tail = (deviation > 0) & (gain < -6 * deviation)
        t = -gain[tail] / deviation[tail]
        # Beyond 60 deviations even a product with two maximal float scales vanishes.
        ratio = np.sqrt(np.pi / 2) * erfcx(np.minimum(t, 60) / np.sqrt(2))
        result[tail] = (
            np.log(deviation[tail])
            - 0.5 * (t**2 + np.log(2 * np.pi))
            + np.log1p(-np.minimum(t, 60) * ratio)
        )
    return result


def _exact_ehvi(
    means: FloatArray, deviations: FloatArray, front: FloatArray, reference: FloatArray
) -> FloatArray:
    """Integrate over the strips left uncovered by a nondominated planar front."""
    inside = front[np.all(front < reference, axis=1)]
    exponents = _ehvi_exponents(means, deviations, inside, reference)
    exponent = exponents.sum(axis=1)
    ordered = inside[np.argsort(inside[:, 0])]
    # From left to right, each step lowers the ceiling of the next strip.
    right = np.append(ordered[:, 0], reference[0])
    ceiling = np.insert(ordered[:, 1], 0, reference[1])
    thresholds = np.column_stack((right, ceiling))
    with np.errstate(under="raise"):
        scaled = np.ldexp(thresholds[None, :, :], -exponents[:, None, :])
        gain = scaled - np.ldexp(means, -exponents)[:, None, :]
        deviations = np.ldexp(deviations, -exponents)
    lengths = _log_expected_length(gain, np.broadcast_to(deviations[:, None, :], gain.shape))
    # The first strip extends to minus infinity. For later strips subtract
    # the integral at the left edge from the one at the right edge.
    widths = lengths[:, :, 0].copy()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        delta = np.diff(widths, axis=1)
        widths[:, 1:] += np.log(-np.expm1(-delta))
        # Close integrals lose their difference. Over a narrow strip the
        # mean inclusion probability is the normal CDF at its midpoint.
        narrow = (delta < 1e-7) & np.isfinite(delta)
        if narrow.any():
            span = np.diff(scaled[:, :, 0], axis=1)
            mid = gain[:, 1:, 0] - 0.5 * span
            sigma = deviations[:, :1]
            log_probability = np.where(
                sigma > 0, log_ndtr(mid / sigma), np.where(mid > 0, 0.0, -np.inf)
            )
            widths[:, 1:][narrow] = (log_probability + np.log(span))[narrow]
        widths[np.isneginf(lengths[:, :, 0])] = -np.inf
    log_area = logsumexp(widths + lengths[:, :, 1], axis=1) / np.log(2.0) + exponent
    with np.errstate(under="ignore", over="raise", invalid="raise"):
        scores = np.exp2(log_area)
    if not np.any(scores) and np.any(np.isfinite(log_area)):
        raise FloatingPointError("All positive expected areas fall below the float64 range.")
    return np.asarray(scores, dtype=np.float64)


def _sampled_ehvi(
    means: FloatArray,
    deviations: FloatArray,
    front: FloatArray,
    reference: FloatArray,
    samples: int,
    rng: Generator,
) -> FloatArray:
    """Estimate uncovered volume with shared posterior draws and uniform box probes."""
    inside = front[np.all(front < reference, axis=1)]
    exponents = _ehvi_exponents(means, deviations, inside, reference)
    exponent = exponents.sum(axis=1)
    with np.errstate(under="raise"):
        reference_rows = np.ldexp(reference, -exponents)
        gain = reference_rows - np.ldexp(means, -exponents)
        deviations = np.ldexp(deviations, -exponents)
    total = np.zeros(len(means))
    units = np.zeros(len(means), dtype=np.int64)
    # Limit temporary storage to a block of draws, independent of the requested count.
    for start in range(0, samples, 128):
        shape = (min(128, samples - start), 1, len(reference))
        # Sample distances from the reference. Adding small changes to the
        # original means could erase every draw on a translated objective.
        widths = np.maximum(gain - deviations * rng.standard_normal(shape), 0.0)
        distances = widths * rng.random(shape)
        # Combine binary exponents per box. A distant trial in the same batch
        # must not shrink a finite volume to zero before we restore its units.
        factors, powers = np.frexp(widths)
        with np.errstate(under="raise", over="raise", invalid="raise"):
            volumes = np.prod(factors, axis=2)
        for row in inside:
            reach = reference_rows - np.ldexp(row, -exponents)
            volumes[np.all(distances <= reach, axis=2)] = 0.0
        # Keep one running sum in binary units per trial. Rounding each
        # block to objective units can erase a representable final mean.
        power = powers.sum(axis=2)
        peak = np.max(power, where=volumes > 0, initial=int(power.min()), axis=0)
        peak = np.where(volumes.any(axis=0), peak, units)
        peak = np.where(total > 0, np.maximum(units, peak), peak)
        with np.errstate(under="ignore"):
            total = np.ldexp(total, units - peak) + np.sum(np.ldexp(volumes, power - peak), axis=0)
        units = peak
    with np.errstate(under="ignore", over="raise", invalid="raise"):
        return np.asarray(np.ldexp(total / samples, units + exponent), dtype=np.float64)


def _trials(
    problem: OptimizationProblem, observed: FloatArray, size: int, rng: Generator
) -> FloatArray:
    """Draw a projected trial set and remove repeats in order of first appearance."""
    lower, upper = problem.bounds.lower, problem.bounds.upper
    trials = rng.uniform(lower, upper, size=(size, observed.shape[1]))
    if size >= 3:
        trials[-2:] = lower, upper
    combined = np.vstack((observed, problem.project(trials)))
    _, first = np.unique(combined, axis=0, return_index=True)
    return combined[np.sort(first[first >= len(observed)])]


def multiobjective_bayesian_optimization(
    problem: OptimizationProblem, *, options: MultiobjectiveBayesianOptions | None = None
) -> MultiobjectiveBayesianResult:
    """Search for feasible tradeoffs with one new design per acquisition.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Minimize at least two finite objectives over finite bounds with finite widths.
        Integer coordinates and constraints are optional. All starts must fit the initial batch.
    options : MultiobjectiveBayesianOptions | None
        None uses the default controls.

    Returns
    -------
    MultiobjectiveBayesianResult
        Observations and checked archive. The search makes no convergence claim.
        NO_FEASIBLE_STEP means the trial set contained no new design.
        NUMERICAL_ERROR means the reference, fit or acquisition was unavailable.

    Raises
    ------
    ValueError
        Bounds, initial count, objective rows, reference width or sampling policy are invalid.
    """
    options = MultiobjectiveBayesianOptions() if options is None else options
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(problem.bounds.width)):
            raise ValueError(
                "multiobjective_bayesian_optimization requires finite bounds and widths."
            )
    if len(problem.initial_design) > options.initial_evaluations:
        raise ValueError("initial designs cannot exceed initial_evaluations.")
    if options.max_evaluations is None:
        return _optimize(problem, options=options)
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_optimize(capped, options=options), problem=problem)


@account_evaluations
def _optimize(
    problem: OptimizationProblem, *, options: MultiobjectiveBayesianOptions
) -> MultiobjectiveBayesianResult:
    """Evaluate the initial batch, acquire observations and qualify the feasible archive."""
    start = perf_counter()
    rng = np.random.default_rng(options.rng)
    initial_state = deepcopy(rng.bit_generator.state)
    initial = _initial_population(problem, options.initial_evaluations, rng)
    _, first = np.unique(initial, axis=0, return_index=True)
    points = initial[np.sort(first)]
    reference = options.hypervolume_reference_point
    samples = options.monte_carlo_samples
    try:
        values = _objective_values(problem, points)
        width = values.shape[1]
        if width < 2:
            raise ValueError(
                "Multiobjective Bayesian optimization requires at least two objectives."
            )
        if reference is not None and reference.size != width:
            raise ValueError("hypervolume_reference_point requires one value per objective.")
        if options.acquisition == "ehvi" and (width > 2) != (samples is not None):
            raise ValueError(
                "EHVI accepts and requires monte_carlo_samples only above two objectives."
            )
        constraints = problem.evaluate_constraints(points)
    except EvaluationBudgetExceededError as error:
        return MultiobjectiveBayesianResult(
            problem=problem,
            pareto_designs=np.empty((0, problem.bounds.dimension)),
            pareto_objectives=np.empty((0, 0)),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message=f"The budget denied the initial {error.callback_kind} batch.",
            n_iterations=0,
            counts=EvaluationCounts(),
            final_population=points,
            final_population_objectives=np.empty((len(points), 0)),
            final_population_constraints=None,
            qualification_available=False,
            initial_feasible_design=problem.initial_design,
            initial_rng_state=initial_state,
            model_fits=0,
            acquisition_rows=0,
        )

    if reference is None:
        reference = _initial_reference(values)
    mask = constraints.feasible()
    mask[mask] = nondominated_mask(values[mask])
    front = values[mask]
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum acquisition iterations reached."
    if reference is None:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = "No finite reference exceeds every initial objective."
    callbacks = problem.constraints.callback_count if problem.constraints is not None else 0
    budget = problem.evaluation_budget
    history: list[MultiobjectiveBayesianIteration] = []
    model_fits = acquisition_rows = searches = stall = 0
    for iteration in range(1, options.max_iterations + 1):
        if reference is None:
            break
        if (
            budget is not None
            and budget.total is not None
            and len(points) * (1 + callbacks) >= budget.total
        ):
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "No evaluation rows remain for a new design."
            break
        trials = _trials(problem, points, options.trial_batch_size, rng)
        if not len(trials):
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "The projected trial set contained no new design."
            break

        # Refit on every observation. ParEGO changes the response at each step.
        models: list[GaussianProcess] = []
        weights = None
        try:
            if options.acquisition == "parego":
                weights = rng.dirichlet(np.ones(width))
                responses = _parego_scores(values, weights, options.augmentation)[:, None]
            else:
                responses = values
            for column in responses.T:
                models.append(
                    GaussianProcess.fit(
                        points, column, optimize_hyperparameters=options.fit_hyperparameters
                    )
                )
                model_fits += 1

            if options.acquisition == "parego":
                best = float(np.min(responses[mask] if len(front) else responses))
                scores = expected_improvement(trials, models[0], best)
            else:
                predictions = [model.predict(trials, uncertainty_kind="latent") for model in models]
                means = np.column_stack([pred.mean for pred in predictions])
                deviations = np.column_stack([pred.standard_deviation for pred in predictions])
                if samples is None:
                    scores = _exact_ehvi(means, deviations, front, reference)
                else:
                    scores = _sampled_ehvi(means, deviations, front, reference, samples, rng)
            acquisition_rows += len(trials)
            if not np.all(np.isfinite(scores)):
                raise FloatingPointError("The acquisition exceeds the supported numerical range.")
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError, ValueError) as error:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = f"Acquisition search failed. {error}"
            break

        searches += 1
        candidate = trials[[np.argmax(scores)]]
        try:
            observed = _objective_values(problem, candidate)
            if observed.shape[1] != width:
                raise ValueError("objective column count changed between evaluations.")
            residuals = problem.evaluate_constraints(candidate)
        except EvaluationBudgetExceededError as error:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = f"The budget denied the candidate's {error.callback_kind} evaluation."
            break

        points = np.vstack((points, candidate))
        values = np.vstack((values, observed))
        constraints = ConstraintValues(
            np.vstack((constraints.inequality, residuals.inequality)),
            np.vstack((constraints.equality, residuals.equality)),
            constraints.inequality_tolerance,
            constraints.equality_tolerance,
        )
        previous = front
        mask = constraints.feasible()
        mask[mask] = nondominated_mask(values[mask])
        front = values[mask]
        change = _front_change(previous, front)
        stall = stall + 1 if change == 0 else 0
        history.append(
            MultiobjectiveBayesianIteration(
                iteration=iteration,
                offspring=candidate,
                offspring_objectives=observed,
                front_change=change,
                stall_iterations=stall,
                population=points,
                population_objectives=values,
                population_violations=constraints.total_violation(None),
                nondominated=mask,
                pareto_designs=points[mask],
                pareto_objectives=front,
                hypervolume=pareto_hypervolume(front, reference),
                acquisition=options.acquisition,
                weights=weights,
                trial_points=trials,
                predicted_improvement=scores,
                surrogates=tuple(models) if options.retain_surrogates else (),
                log_marginal_likelihoods=np.array(
                    [model.log_marginal_likelihood() for model in models]
                ),
                training_sample_count=len(points) - 1,
                counts=EvaluationCounts(
                    objective=len(points),
                    constraints=len(points) * callbacks,
                    objective_batches=1 + iteration,
                    constraint_batches=(1 + iteration) * callbacks,
                    subproblems=searches,
                ),
                elapsed_seconds=perf_counter() - start,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break

    solver_status = status
    qualified = True
    violation = None
    designs = points[mask]
    if len(designs):
        try:
            check = problem.evaluate_constraints(designs)
        except EvaluationBudgetExceededError:
            qualified = False
            status = OptimizationStatus.MAX_EVALUATIONS
            message += " The budget denied the final archive check."
        else:
            valid = check.feasible() & problem.domain_contains(designs)
            if np.any(valid):
                raw = np.maximum(check.violation(), _domain_excess(problem, designs))
                violation = float(raw[valid].max())
            designs, front = designs[valid], front[valid]

    return MultiobjectiveBayesianResult(
        problem=problem,
        pareto_designs=designs,
        pareto_objectives=front,
        status=status,
        solver_status=solver_status,
        success=False,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(subproblems=searches),
        final_population=points,
        final_population_objectives=values,
        final_population_constraints=constraints,
        qualification_available=qualified,
        initial_feasible_design=problem.initial_design,
        history=tuple(history),
        constraint_violation=violation,
        initial_rng_state=initial_state,
        hypervolume_reference_point=reference,
        final_hypervolume=pareto_hypervolume(front, reference)
        if qualified and reference is not None
        else None,
        model_fits=model_fits,
        acquisition_rows=acquisition_rows,
    )
