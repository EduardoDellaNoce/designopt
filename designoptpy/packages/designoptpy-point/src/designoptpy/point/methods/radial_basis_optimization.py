# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Stochastic radial basis optimization of an expensive scalar merit in a finite box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The method of Regis and Shoemaker (2007) balances two reasons to evaluate a design.
The model may predict a low merit there, or nearby observations may be scarce.
Each iteration fits a cubic radial basis function with an affine tail to the finite
merits. Scaling each free coordinate by its bound width makes distances independent
of the units. The fit assumes a deterministic response. It uses the first finite
merit at each distinct scaled design. Constraints enter through the evaluation merit.

Uniform samples explore the box. Gaussian steps from the best observation search
nearby and stop at the bounds. Dynamic coordinate search (DYCORS, Regis and
Shoemaker, 2013) selects fewer coordinates for these steps as evaluations accumulate.
This keeps local moves small even in many dimensions.

The score combines the predicted merit and the negative distance to the nearest
training design. Each term scales to the unit interval over the candidate set.
Cycling the prediction weight changes the balance between improvement and exploration.
Only the candidate with the lowest score needs an evaluation. A singular fit or
nonfinite prediction leaves distance as the only guide. Leave-one-out errors show
how well the model predicts omitted observations. They cannot certify an optimum.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 0.3)**2, [0.8], [0.0], [1.0])
>>> options = RadialBasisOptions(candidates="dycors", max_evaluations=24, rng=3)
>>> result = radial_basis_optimization(problem, options=options)
>>> bool(abs(result.point[0] - 0.3) < 0.01)
True
>>> result.counts.objective
24
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.random import Generator
from scipy.spatial.distance import cdist

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods._radial_basis import fit_radial_basis
from designoptpy.point.methods._sequential_model import SequentialModelResult, SequentialSearch
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    IterationRecord,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class RadialBasisOptions(ImmutableArrayRecord):
    """Controls for :func:`radial_basis_optimization`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    candidates : {"global-local", "dycors"}, default="global-local"
        Gaussian steps use all free coordinates or a random subset, respectively.
        Both policies also draw uniform candidates.
    initial_evaluations : int, default=10
        Target number of starting observations, at least 1 and at least the number of
        supplied designs. Supplied designs come first.
        An affine tail needs at least one more distinct design than free coordinates.
    candidate_count : int, default=256
        Candidates per trial, at least 2. Half, rounded down, use Gaussian steps.
        Tradeoff: a smaller set costs less to score but can miss a good trial.
    perturbation_scale : float, default=0.2
        Gaussian standard deviation in fractions of the bound width, in (0, 1].
    max_iterations : int, default=100
        Maximum trials after the initial sample, at least 0.
    max_evaluations : int, default=100
        Maximum objective and nonlinear constraint rows together, at least 0.
    rng : Generator | int | None, default=None
        Generator, nonnegative seed, or None for operating-system entropy.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint terms. The default merit ignores constraints.
    history_stride : int, default=1
        Keep the first, the latest and every such iteration, at least 1.
    history_limit : int | None, default=None
        Maximum retained records, at least 1. None keeps all selected records.
    stop_callback : StopCallback | None, default=None
        Called after each completed iteration. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has the wrong type or lies outside its domain.
    """

    candidates: Literal["global-local", "dycors"] = "global-local"
    initial_evaluations: int = 10
    candidate_count: int = 256
    perturbation_scale: float = 0.2
    max_iterations: int = 100
    max_evaluations: int = 100
    rng: Generator | int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the sampling policy and run controls before consuming a random draw."""
        _normalize_real_fields(self)
        validate_integer(self.initial_evaluations, "initial_evaluations", minimum=1)
        validate_integer(self.candidate_count, "candidate_count", minimum=2)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not 0.0 < self.perturbation_scale <= 1.0:
            raise ValueError("perturbation_scale must lie in (0, 1].")
        policy = parse_choice(self.candidates, ("global-local", "dycors"), name="candidates")
        object.__setattr__(self, "candidates", policy)
        _validate_rng(self.rng)
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RadialBasisIteration(IterationRecord):
    """One evaluated trial and the evidence used to choose it.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    trial_point : FloatArray
        Evaluated design, shape (n_variables,). The inherited point holds the best design.
    trial_value : float
        Observed merit of the trial.
    loo_errors : FloatArray
        Signed leave-one-out errors, one per distinct finite training design before the trial,
        in observation order. Each error is observed merit minus the prediction without that
        design. Positive infinity marks an unavailable prediction.
    prediction_weight : float
        Weight of the scaled prediction. Cycles through 0.3, 0.5, 0.8 and 0.95.
        Zero indicates distance-only exploration.
    perturbation_probability : float
        Probability of selecting a free coordinate for a Gaussian step.
        An empty selection adds one random coordinate when any are free.
    """

    trial_point: FloatArray
    trial_value: float
    loo_errors: FloatArray
    prediction_weight: float
    perturbation_probability: float


def _scale(values: FloatArray) -> FloatArray:
    """Map finite scores to [0, 1] without overflowing a difference of opposite signs."""
    low, high = float(np.min(values)), float(np.max(values))
    if low == high:
        return np.zeros_like(values)
    if not math.isfinite(high - low):
        values, low, high = values / 2, low / 2, high / 2
    return (values - low) / (high - low)


def _candidates(
    best: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    probability: float,
    options: RadialBasisOptions,
    rng: Generator,
) -> FloatArray:
    """Draw uniform and local candidates in the original free coordinates."""
    dimension = len(best)
    local_count = options.candidate_count // 2
    uniform = rng.uniform(lower, upper, (options.candidate_count - local_count, dimension))
    steps = rng.normal(0.0, options.perturbation_scale, (local_count, dimension))
    if probability < 1 and dimension:
        selected = rng.random(steps.shape) < probability
        empty = np.flatnonzero(~selected.any(axis=1))
        selected[empty, rng.integers(dimension, size=len(empty))] = True
        steps[~selected] = 0.0
    with np.errstate(over="ignore"):
        local = best + steps * (upper - lower)
    return np.clip(np.vstack((uniform, local)), lower, upper)


def radial_basis_optimization(
    problem: OptimizationProblem, *, options: RadialBasisOptions | None = None
) -> SequentialModelResult:
    """Minimize a scalar merit by stochastic radial basis optimization.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous designs in a finite box with finite widths. Each callback returns
        one output row per design.
    options : RadialBasisOptions | None
        None uses ``RadialBasisOptions()``.

    Returns
    -------
    SequentialModelResult
        Best observation at a budget limit or a callback stop. The search needs a finite
        initial merit to start. No stop proves optimality.

    Raises
    ------
    TypeError, ValueError
        The problem or an evaluation violates its contract.
    """
    controls = RadialBasisOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    return replace(_run(capped, options=controls), problem=problem)


@account_evaluations
def _run(problem: OptimizationProblem, *, options: RadialBasisOptions) -> SequentialModelResult:
    """Fit, score and observe one candidate at a time under the shared row budget."""
    problem.require_continuous("radial_basis_optimization")
    search = SequentialSearch(
        problem,
        initial_evaluations=options.initial_evaluations,
        rng=options.rng,
        evaluation=options.evaluation,
    )
    free = problem.bounds.width > 0
    lower, upper = problem.bounds.lower[free], problem.bounds.upper[free]
    widths = upper - lower
    dimension = len(widths)
    trials = min(search.remaining, options.max_iterations)
    weights = (0.3, 0.5, 0.8, 0.95)
    history: list[RadialBasisIteration] = []
    model_fits = acquisition_rows = 0
    for iteration in range(1, options.max_iterations + 1):
        if search.status is not None:
            break
        scaled = (search.points[:, free] - lower) / widths
        _, first = np.unique(scaled, axis=0, return_index=True)
        first.sort()
        centers = scaled[first]
        model = None
        if dimension:
            model = fit_radial_basis(centers, search.values[first])
            model_fits += 1
        errors = np.full(len(centers), np.inf) if model is None else model.loo_errors

        # One iteration spends one observation. DYCORS reduces the expected number
        # of selected coordinates logarithmically over the affordable observations.
        probability = 1.0 if dimension else 0.0
        if options.candidates == "dycors" and dimension:
            probability = min(1.0, 20.0 / dimension)
            if trials > 1:
                probability *= 1.0 - math.log(iteration) / math.log(trials)
        candidates = _candidates(search.point[free], lower, upper, probability, options, search.rng)
        queries = (candidates - lower) / widths
        acquisition_rows += len(queries)
        weight = 0.0
        distances = cdist(queries, centers).min(axis=1)
        score = _scale(-distances)
        if model is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                predictions = model.predict(queries)
            if np.isfinite(predictions).all():
                weight = weights[(iteration - 1) % len(weights)]
                score = weight * _scale(predictions) + (1.0 - weight) * score
        # A clipped step can coincide with an old observation at the boundary.
        if np.any(distances > 0):
            score[distances == 0] = np.inf
        chosen = int(np.argmin(score))

        trial = search.point.copy()
        trial[free] = candidates[chosen]
        observed = search.observe(trial)
        if observed is None:
            break
        history.append(
            RadialBasisIteration(
                iteration=iteration,
                point=search.point,
                objective_value=search.value,
                trial_point=trial,
                trial_value=observed,
                loo_errors=errors,
                prediction_weight=weight,
                perturbation_probability=probability,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            search.status = OptimizationStatus.STOPPED
            break
    return search.result(history, model_fits=model_fits, acquisition_rows=acquisition_rows)
