# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Active learning of regression surrogates: choose a design, evaluate it, and refit.

A surrogate is a fitted approximation of an expensive response calculation. Active learning
chooses each new training design from the current predictions, so that expensive
evaluations go where the model is uncertain or near a response limit, instead of fixing all
training designs in advance. An acquisition function scores designs for the next
evaluation; here a larger score has priority. Acquisition uses latent uncertainty when the
model provides it (see :mod:`designoptpy.surrogate.model_protocols`). The round rules that
all trainers share (responses, evaluation ledger, budget, stop reasons) are in
:mod:`designoptpy.surrogate.learning_boundaries`.

The module has two trainers:

- :func:`train_active` draws a candidate pool each round, scores it, evaluates the best
  novel candidate, and fits a fresh model to all observations.
- :func:`train_bayesian_uncertainty` maximizes the predictive standard deviation of each
  output with a local optimizer from several starts. It evaluates one novel design per
  output and updates the model. The default model is a Gaussian process (GP): it treats the
  unknown response as a random function, and the covariance between designs gives the
  predictive standard deviation. An observation at the largest deviation reduces the model
  uncertainty where it is largest.

The default acquisition of :func:`train_active` is the straddle heuristic. For one output,
let mu be the predicted mean, sigma the predictive standard deviation, and d the distance
from mu to the nearest finite response limit. The score ``k*sigma - d`` is positive when the
band ``mu +- k*sigma`` reaches across that limit: the band straddles the limit. Designs near
the boundary between satisfied and violated limits score highest. The score ranks
candidates; it is not a misclassification probability, and its sign does not tell whether
the mean satisfies the limits. The exploration factor k trades closeness to the boundary
against uncertainty.

Both trainers write live progress records to the logger
``designoptpy.surrogate.active_learning``:

- INFO ``Initial model fitted: new evaluations N; evaluation T s, fitting T s`` after the
  initial evaluation and fit.
- INFO ``Starting iteration N...`` when a round starts.
- WARNING ``No new points to evaluate found in iteration N. Stopping.`` for a round without
  a novel design.
- INFO ``Done with iteration N: new evaluations N; proposal T s, evaluation T s, fitting
  T s`` at the end of each round, also of a round without a novel design.
- INFO ``Completed N rounds; <stop reason>`` once at the end.

Each ``T`` is a stage time in wall-clock seconds (:func:`time.perf_counter`); a skipped
stage reports 0. The library adds no log handler, so the application decides what is
displayed. Without a handler, Python writes WARNING records to standard error through
:data:`logging.lastResort`. ``logging.basicConfig(level=logging.INFO)`` displays every
record, and ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides
the INFO progress. The records change no result, count, or random draw.
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast

import numpy as np
from scipy.optimize import minimize

from designoptpy.core import BottomUpMapping
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.surrogate.acquisition import (
    _SCIPY_MINIMIZE_METHOD_NAMES,
    AcquisitionOptimizationResult,
    _batched_gradient_step,
    _forward_difference_rows,
    accepted_optimizer_designs,
)
from designoptpy.surrogate.gaussian_process import GaussianProcessSurrogate
from designoptpy.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    LearningRunOptions,
    LearningStopReason,
    _budget_stop_reason,
    _canonical_measure_choice,
    _chosen_measure,
    _draw_box_sample,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _evaluate_measure,
    _existing_rows,
    _initial_evaluation_count,
    _initial_sample,
    _is_final_round,
    _learning_run_options,
    _model_training_data,
    _remaining_evaluations,
    _rows_to_evaluate,
    _stable_unique_rows,
    _use_performance,
    _validate_box_sample,
)
from designoptpy.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    _resolve_snapshot_policy,
    _RoundHistory,
)
from designoptpy.surrogate.model_protocols import (
    Prediction,
    SurrogateModel,
    _acquisition_prediction,
    _real_numeric_array,
    validate_prediction_batch,
)

_LOGGER = logging.getLogger(__name__)

MeasureFunction = Callable[[FloatArray], FloatArray]
AcquisitionFunction = Callable[[Prediction, FloatArray, FloatArray, float], FloatArray]
SamplingFunction = Callable[
    [FloatArray, FloatArray, int, np.random.Generator],
    FloatArray,
]


class ModelFactory(Protocol):
    """Callable that creates a new unfitted surrogate from keyword options."""

    def __call__(self, **options: object) -> SurrogateModel:
        """Create a new unfitted surrogate.

        Parameters
        ----------
        **options : object
            Constructor settings of the model implementation.

        Returns
        -------
        SurrogateModel
            New model, ready for ``fit``.
        """
        ...


def _gaussian_process_model_factory(**options: object) -> SurrogateModel:
    """Create an unfitted :class:`GaussianProcessSurrogate` from its keyword options.

    No options give the defaults of :class:`GaussianProcessSurrogate`.
    """

    return GaussianProcessSurrogate(**cast(dict[str, Any], options))


class UncertaintyOptimizer(Protocol):
    """Callable that refines a batch of starts to maximize a scalar acquisition.

    Each start begins a separate local search, which can reach a different local maximum.
    """

    def __call__(
        self,
        acquisition: Callable[[FloatArray], FloatArray],
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
        **options: object,
    ) -> AcquisitionOptimizationResult | FloatArray:
        """Refine each start to maximize the acquisition inside the box.

        Parameters
        ----------
        acquisition : callable
            Function of a design matrix (one row per design) that returns one score per design.
        design_space : Box
            Finite optimization bounds.
        starts : ndarray of shape (n_starts, n_dimensions)
            Start designs of independent searches.
        rng : numpy.random.Generator
            Random source for stochastic search decisions.
        **options : object
            Optimizer settings.

        Returns
        -------
        AcquisitionOptimizationResult or ndarray
            Refined designs, one per start, with optional convergence evidence. A custom optimizer
            can fill ``trials`` with one single-design record per start, in start order, so that
            the round record keeps the evidence of each start.
        """
        ...


def uniform_design_box_sampler(
    design_space: Box,
    number_samples: int,
    rng: np.random.Generator,
    **options: object,
) -> FloatArray:
    """Draw designs uniformly from ``design_space``.

    It is the default box sampler of the Bayesian, classification, and top-down trainers.

    Parameters
    ----------
    design_space : Box
        Axis-aligned bounds of every design coordinate.
    number_samples : int
        Number of rows, at least 1.
    rng : numpy.random.Generator
        Random source of the draws.
    **options : object
        Part of the :class:`~designoptpy.surrogate.learning_boundaries.BoxSamplingFunction`
        interface. This sampler has no options and rejects every one.

    Returns
    -------
    ndarray of shape (number_samples, design_space.dimension)
        Designs; each coordinate lies in its closed box interval.

    Raises
    ------
    TypeError
        If any option is supplied.
    ValueError
        If ``number_samples`` is not positive.
    """

    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"uniform_design_box_sampler got unsupported options: {names}")

    return uniform_box_sampler(
        design_space.lower,
        design_space.upper,
        number_samples,
        rng,
    )


def scipy_uncertainty_optimizer(
    acquisition: Callable[[FloatArray], FloatArray],
    design_space: Box,
    starts: FloatArray,
    rng: np.random.Generator,
    **options: object,
) -> AcquisitionOptimizationResult:
    """Maximize an acquisition with SciPy ``minimize``, independently from every start.

    The function minimizes the negated acquisition with bounds. Each start runs one plain local
    solve, with no feasibility repair before it and no replacement of its endpoint. The
    convergence flag, the status, and the work counts therefore describe the returned design.
    Several independent starts make the search robust. Convergence means that SciPy met its
    numerical criteria; a finite bounded result can be useful without it.

    Parameters
    ----------
    acquisition : callable
        Vectorized function of a design matrix (one row per design) that returns one finite
        score per design.
    design_space : Box
        Bounds of every local optimization.
    starts : ndarray of shape (n_starts, design_space.dimension)
        Start designs inside the box.
    rng : numpy.random.Generator
        Part of the :class:`UncertaintyOptimizer` interface. This optimizer is deterministic
        and does not use or advance it.
    **options : object
        ``method`` (SciPy method name, default ``"L-BFGS-B"``), ``tol`` (number), ``options``
        (mapping for SciPy), and ``batched_gradient`` (bool, default False). True predicts
        each forward-difference gradient in one acquisition call; it requires L-BFGS-B or
        SLSQP. Any other key is rejected.

    Returns
    -------
    AcquisitionOptimizationResult
        Bounded designs, objective values, work counts, and convergence status; the caller
        applies its nonconvergence policy. ``optimizer_iterations`` is None if any start
        reports no iteration count, and ``status_codes`` omits starts without a status. SciPy
        reports neither on a fixed box (equal lower and upper bounds), where it returns the
        start; a missing count is unavailable, not zero and not a failure. ``trials`` holds one
        record per start, in start order, with its endpoint, objective, convergence flag and
        token, acquisition rows, iteration count (None if unavailable), and status code (empty
        tuple if unavailable). The trial rows sum to ``predictor_rows``, and the concatenated
        trial codes equal ``status_codes``.

    Raises
    ------
    TypeError
        If an unknown option is supplied, ``options`` is not a mapping, ``tol`` is not
        numeric, or ``batched_gradient`` is not bool.
    ValueError
        If ``starts`` leaves the box, the acquisition returns a nonfinite value, the optimizer
        returns nonfinite or out-of-box designs, or ``batched_gradient`` is True with a method
        other than L-BFGS-B or SLSQP or with an ``eps`` step that does not fit the design
        dimension.

    Notes
    -----
    Without a gradient function, SciPy estimates each gradient by forward differences: one
    one-row acquisition call at the point and one per moved coordinate. Every call pays the
    fixed cost of one model prediction. With ``batched_gradient=True``, the point and its
    moved rows (SciPy's step rule: absolute step ``eps`` and the same bound handling) go into
    one call. Let ``n_free`` count the coordinates with unequal bounds. L-BFGS-B requests the
    value and the gradient together, so the calls per gradient fall from ``1 + n_free`` to 1
    with the same rows. SLSQP also requests values alone in its line search; those keep the
    one-row call, and each gradient call has ``1 + n_free`` rows, one more than SciPy's
    difference. ``predictor_rows`` counts every predicted row. The iteration counts, the status
    codes, and the convergence flags still come from SciPy.

    Tradeoff: the option is off by default because it can change results in the last digits.
    A prediction of several rows can round differently from a prediction of one row, and the
    difference quotient amplifies that rounding. The iterates, the designs, the iteration
    counts, and a marginal convergence flag can differ. With bit-identical batched values,
    L-BFGS-B gives the same result as without the option. SLSQP keeps a fixed coordinate with
    derivative zero, while SciPy's own difference removes it, so its iterates can differ within
    the solver tolerance. With L-BFGS-B, SciPy counts one function evaluation per batched call,
    so ``maxfun`` then counts calls. In a measurement with a fitted Gaussian process and 10
    starts (L-BFGS-B), the option reduced the time of one call from 0.17 s to 0.07 s (40
    training rows, 3 design variables) and from 0.66 s to 0.14 s (80 training rows, 6 design
    variables).
    """

    del rng
    starts = _validate_box_sample(starts, design_space)
    method = parse_choice(
        options.get("method", "L-BFGS-B"), _SCIPY_MINIMIZE_METHOD_NAMES, name="optimizer method"
    )
    minimize_options = options.get("options")
    if minimize_options is not None and not isinstance(minimize_options, Mapping):
        raise TypeError("optimizer option 'options' must be a mapping")
    unexpected = set(options) - {"batched_gradient", "method", "options", "tol"}
    if unexpected:
        names = ", ".join(sorted(unexpected))
        raise TypeError(f"scipy_uncertainty_optimizer got unsupported options: {names}")
    tolerance = options.get("tol")
    if tolerance is not None and not isinstance(tolerance, (int, float)):
        raise TypeError("optimizer option 'tol' must be numeric")
    batched_gradient = options.get("batched_gradient", False)
    if not isinstance(batched_gradient, bool):
        raise TypeError("optimizer option 'batched_gradient' must be bool")
    step = (
        _batched_gradient_step(method, minimize_options, design_space.dimension)
        if batched_gradient
        else None
    )
    optimized = np.empty_like(starts)
    objective_values = np.empty(starts.shape[0])
    converged = True
    predictor_rows = 0
    optimizer_iterations: int | None = 0
    status_codes: list[int] = []
    bounds = list(zip(design_space.lower, design_space.upper, strict=True))
    trials: list[AcquisitionOptimizationResult] = []
    for index, start in enumerate(starts):

        def objective(point: FloatArray) -> float:
            """Return the negated acquisition of one design, for SciPy minimization.

            Raises
            ------
            ValueError
                If the acquisition does not return one finite value.
            """
            nonlocal predictor_rows
            predictor_rows += 1
            value = _real_numeric_array(acquisition(point[None, :]), "acquisition").reshape(-1)
            if value.shape != (1,) or not np.isfinite(value[0]):
                raise ValueError("acquisition must return one finite value per design")
            return -float(value[0])

        def objective_and_gradient(point: FloatArray) -> tuple[float, FloatArray]:
            """Return the negated acquisition and its forward-difference gradient from one call.

            The rows and the steps follow SciPy's rule (see ``_forward_difference_rows``). A fixed
            coordinate has derivative zero.

            Raises
            ------
            ValueError
                If the acquisition does not return one finite value per row.
            """
            nonlocal predictor_rows
            assert step is not None  # Built only when the batched gradient is on.
            rows, free, steps = _forward_difference_rows(point, design_space, step)
            predictor_rows += rows.shape[0]
            values = -_real_numeric_array(acquisition(rows), "acquisition").reshape(-1)
            if values.shape != (rows.shape[0],) or not np.all(np.isfinite(values)):
                raise ValueError("acquisition must return one finite value per design")
            gradient = np.zeros(design_space.dimension)
            gradient[free] = (values[1:] - values[0]) / steps
            return float(values[0]), gradient

        # L-BFGS-B always asks for the value and the gradient together, so one call serves
        # both (jac=True). SLSQP also asks for values alone in its line search; these keep the
        # one-row objective, and only its gradient requests use the batched rows.
        function: Callable[[FloatArray], float | tuple[float, FloatArray]] = objective
        gradient_function: Callable[[FloatArray], FloatArray] | bool | None = None
        if step is not None and method.casefold() == "l-bfgs-b":
            function, gradient_function = objective_and_gradient, True
        elif step is not None:
            gradient_function = lambda point: objective_and_gradient(point)[1]  # noqa: E731
        rows_before_start = predictor_rows
        result = minimize(
            function,
            start,
            method=method,
            jac=gradient_function,
            bounds=bounds,
            tol=None if tolerance is None else float(tolerance),
            options=None if minimize_options is None else dict(minimize_options),
        )
        optimized[index] = _real_numeric_array(result.x, "optimizer designs")
        objective_values[index] = float(result.fun)
        converged = converged and bool(result.success)
        # A fixed box has no free coordinate; SciPy then omits ``nit`` and ``status``.
        iterations = getattr(result, "nit", None)
        optimizer_iterations = (
            None
            if optimizer_iterations is None or iterations is None
            else optimizer_iterations + int(iterations)
        )
        status = getattr(result, "status", None)
        if status is not None:
            status_codes.append(int(status))
        # The evidence of this start alone: its endpoint, its own flag, and its own work.
        trials.append(
            AcquisitionOptimizationResult(
                optimized[index][None, :],
                np.array([objective_values[index]]),
                bool(result.success),
                "converged" if result.success else "nonconvergence",
                predictor_rows - rows_before_start,
                None if iterations is None else int(iterations),
                () if status is None else (int(status),),
            )
        )
    result = AcquisitionOptimizationResult(
        optimized,
        objective_values,
        converged,
        "converged" if converged else "nonconvergence",
        predictor_rows,
        optimizer_iterations,
        tuple(status_codes),
        trials=tuple(trials),
    )
    accepted_optimizer_designs(result, design_space)
    return result


def uniform_box_sampler(
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    number_samples: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw designs uniformly from box bounds.

    It is the default ``sampling_function`` of :func:`train_active`.

    Parameters
    ----------
    lower_bounds, upper_bounds : ndarray of shape (n_dimensions,)
        Finite bounds with ``lower_bounds <= upper_bounds``. The length of ``lower_bounds``
        sets the output width.
    number_samples : int
        Number of rows, at least 1.
    rng : numpy.random.Generator
        Random source of the draws.

    Returns
    -------
    ndarray of shape (number_samples, lower_bounds.size)
        Designs; each coordinate is drawn independently from its interval.

    Raises
    ------
    ValueError
        If ``number_samples`` is a Boolean or not positive.
    """

    if isinstance(number_samples, bool) or number_samples <= 0:
        raise ValueError("number_samples must be a positive integer")
    return rng.uniform(lower_bounds, upper_bounds, size=(number_samples, lower_bounds.size))


def _gaussian_limits_and_deviation(
    prediction: Prediction,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
    uncertainty_kind: object,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate the limits and the deviation that the straddle score needs.

    Parameters
    ----------
    prediction : Prediction
        Means and standard deviations.
    lower_limits, upper_limits : array_like
        One ordered limit per prediction column. An infinite value marks an absent limit.
    uncertainty_kind : str or None
        Required uncertainty kind of the prediction. None accepts any kind.

    Returns
    -------
    tuple of ndarray
        Lower limits, upper limits, and the predictive standard deviation.

    Raises
    ------
    ValueError
        If the limits are misaligned, NaN, or reversed, the deviation is unavailable, or the
        prediction names another uncertainty kind.
    """
    lower = _real_numeric_array(lower_limits, "lower_limits").reshape(-1)
    upper = _real_numeric_array(upper_limits, "upper_limits").reshape(-1)
    if lower.shape != (prediction.mean.shape[1],) or upper.shape != lower.shape:
        raise ValueError("limits must contain one value per predicted measure")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
        raise ValueError("lower limits must not exceed upper limits")
    deviation = prediction.standard_deviation
    if deviation is None:
        raise ValueError("Gaussian acquisition requires prediction uncertainty")
    if uncertainty_kind is not None and uncertainty_kind != prediction.uncertainty_kind:
        raise ValueError("uncertainty_kind must match the prediction's named uncertainty")
    return lower, upper, deviation


def gaussian_straddle_acquisition(
    prediction: Prediction,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
    exploration_factor: float = 0.0,
    *,
    uncertainty_kind: object = None,
    **options: object,
) -> FloatArray:
    """Return the straddle score of each design: the largest over its outputs.

    The straddle heuristic is explained in the module docstring. For a finite exploration
    factor k, each output scores ``k*sigma - d``, where d is the distance from the mean to the
    nearest finite limit, on either side. An output without a finite limit scores
    ``k*sigma``, so at ``k = 0`` its zero can dominate the negative scores of bounded outputs
    and tie the ranking. ``k = inf`` returns the largest predictive standard deviation.

    Parameters
    ----------
    prediction : Prediction
        Means and standard deviations, one row per design.
    lower_limits, upper_limits : ndarray of shape (n_outputs,)
        Ordered limits, one per output. An infinite value marks an absent one-sided limit.
        NaN is rejected.
    exploration_factor : float, default=0.0
        The factor k, at least 0. ``inf`` selects the largest deviation alone.
    uncertainty_kind : {"response", "latent"} or None, default=None
        Required uncertainty kind of the prediction. None accepts any kind.
    **options : object
        Part of the acquisition interface. This function has no options and rejects every
        one.

    Returns
    -------
    ndarray of shape (n_samples,)
        One real score per design. A larger score marks a more promising limit crossing.

    Raises
    ------
    TypeError
        If any option is supplied.
    ValueError
        If the prediction has no standard deviation or names another uncertainty kind, the
        limits are misaligned, NaN, or reversed, or ``exploration_factor`` is negative or NaN.

    Examples
    --------
    A design inside the limits [0, 1] and a design above them, with k = 1:

    >>> import numpy as np
    >>> from designoptpy.surrogate.model_protocols import Prediction
    >>> prediction = Prediction(np.array([[0.5], [2.0]]), np.array([[0.25], [0.25]]))
    >>> gaussian_straddle_acquisition(prediction, np.array([0.0]), np.array([1.0]), 1.0)
    array([-0.25, -0.75])
    """
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"gaussian_straddle_acquisition got unsupported options: {names}")
    if uncertainty_kind is not None:
        uncertainty_kind = parse_choice(
            uncertainty_kind, ("response", "latent"), name="uncertainty_kind"
        )
    if exploration_factor < 0 or np.isnan(exploration_factor):
        raise ValueError("exploration_factor must be nonnegative or positive infinity")
    lower, upper, deviation = _gaussian_limits_and_deviation(
        prediction, lower_limits, upper_limits, uncertainty_kind
    )
    if exploration_factor == np.inf:
        return np.max(deviation, axis=1)
    mean = prediction.mean
    expanded_lower = lower[None, :]
    expanded_upper = upper[None, :]
    uncertainty = exploration_factor * deviation
    below = mean < expanded_lower
    above = mean > expanded_upper
    inside_score = np.maximum(
        mean + uncertainty - expanded_upper,
        expanded_lower - (mean - uncertainty),
    )
    scores = np.where(
        below,
        mean + uncertainty - expanded_lower,
        np.where(above, expanded_upper - (mean - uncertainty), inside_score),
    )
    no_limit = ~np.isfinite(lower) & ~np.isfinite(upper)
    scores[:, no_limit] = exploration_factor * deviation[:, no_limit]
    return np.max(scores, axis=1)


@dataclass(frozen=True, slots=True, eq=False)
class ActiveLearningIteration(ImmutableArrayRecord):
    """Record of one :func:`train_active` round: the selected design and the pool scores.

    Parameters
    ----------
    iteration : int
        One-based round number. A round with an all-known pool makes no record.
    selected_design : ndarray of shape (n_dimensions,)
        Evaluated design.
    selected_measure : ndarray of shape (n_outputs,)
        Measured response of ``selected_design``. A signed infinite value marks a rejected
        design, which the refit leaves out.
    acquisition : float
        Acquisition score of ``selected_design``.
    candidate_acquisition : ndarray of shape (candidate_count,) or None, default=None
        Scores of the whole pool with ``save_candidate_acquisition=True``, else None. Without
        repeats, known candidates hold -inf, so they cannot be selected.
    repeated_evaluations : int, default=0
        1 if ``selected_design`` was already in the evaluation ledger, else 0. Only a run that
        allows repeated evaluations can report 1.
    """

    iteration: int
    selected_design: FloatArray
    selected_measure: FloatArray
    acquisition: float
    candidate_acquisition: FloatArray | None = None
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class ActiveLearningResult(ImmutableArrayRecord):
    """Result of :func:`train_active`: final model, observations, and round records.

    The counts and ``elapsed_seconds`` are available also when the records are not retained.

    Parameters
    ----------
    model : SurrogateModel or None
        Final fitted model. :func:`train_active` always fits one. None occurs only in a record
        that a caller built directly.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Initial and selected designs in evaluation order, the input of every refit.
    measures : ndarray of shape (n_samples, n_outputs)
        Measured responses paired with ``design_samples``. A row with a signed infinite
        response is a rejected design; each refit leaves it out.
    iterations : tuple of ActiveLearningIteration
        Records of the completed rounds. Empty with ``retain_trace=False``.
    evaluated_rows : int, default=0
        New expensive evaluations, including initialization.
    stop_reason : LearningStopReason, default=LearningStopReason.ITERATIONS_COMPLETED
        Rule that stopped the run.
    model_fits : int, default=0
        Initial fit and refits.
    effective_options : LearningRunOptions or None, default=None
        Effective shared stop controls.
    proposal_rounds : int, default=0
        Candidate pools drawn. An all-known pool counts here only, and stops the run.
    completed_rounds : int, default=0
        Rounds that evaluated a selected design and refitted the model.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None, default=None
        Distinct coordinates of every design evaluated in this run.
    elapsed_seconds : float or None, default=None
        Wall-clock time of the whole call, including initialization. None occurs only in a
        record that a caller built directly.
    """

    model: SurrogateModel | None
    design_samples: FloatArray
    measures: FloatArray
    iterations: tuple[ActiveLearningIteration, ...]
    evaluated_rows: int = 0
    stop_reason: LearningStopReason = LearningStopReason.ITERATIONS_COMPLETED
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    proposal_rounds: int = 0
    completed_rounds: int = 0
    evaluation_ledger: FloatArray | None = None
    elapsed_seconds: float | None = None


def train_active(
    model_factory: ModelFactory,
    measure_function: MeasureFunction,
    initial_designs: FloatArray,
    *,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
    iterations: int,
    candidate_count: int = 1_000,
    rng: np.random.Generator | int | None = None,
    save_candidate_acquisition: bool = False,
    sampling_function: SamplingFunction = uniform_box_sampler,
    acquisition_function: AcquisitionFunction = gaussian_straddle_acquisition,
    exploration_factor: float = 0.0,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
    retain_trace: bool = True,
    trace_sink: Callable[[ActiveLearningIteration], None] | None = None,
) -> ActiveLearningResult:
    """Train a surrogate by evaluating the candidate with the largest acquisition score each round.

    Each round draws a candidate pool, predicts it with the current model, and evaluates the
    novel candidate with the largest score. It appends the response and fits a fresh model to
    all observations. The run stops at the iteration count, at the evaluation budget, or at the
    first all-known pool (``no-novel-designs``); see
    :class:`~designoptpy.surrogate.learning_boundaries.LearningStopReason`. A rejected design,
    with an infinite response, is evaluated, counted, and recorded, and each fit leaves it out.

    Parameters
    ----------
    model_factory : ModelFactory
        Called without options to create a fresh unfitted surrogate for every fit.
    measure_function : callable
        Vectorized evaluator that returns one measure row per design; a vector becomes one
        output column. NaN raises ``ValueError``. Signed infinity marks a rejected design.
    initial_designs : array_like
        Finite starting designs inside the bounds, at least one row.
    lower_bounds, upper_bounds : array_like
        Finite ordered bounds, one per design column, passed to ``sampling_function``.
    lower_limits, upper_limits : array_like
        Response limits passed to ``acquisition_function``.
    iterations : int
        Number of select-evaluate-refit rounds, at least 0.
    candidate_count : int, default=1000
        Candidates per round, at least 1.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the sampling function. An integer or None creates a generator with
        ``numpy.random.default_rng``.
    save_candidate_acquisition : bool, default=False
        True keeps the scores of every pool in the round records.
    sampling_function : callable, default=uniform_box_sampler
        Called as ``sampling_function(lower_bounds, upper_bounds, candidate_count, rng)``; it
        returns an in-bounds candidate matrix.
    acquisition_function : callable, default=gaussian_straddle_acquisition
        Called as ``acquisition_function(prediction, lower_limits, upper_limits,
        exploration_factor)``; it returns one finite score per candidate. The prediction has
        latent uncertainty when the model provides it.
    exploration_factor : float, default=0.0
        Passed unchanged to ``acquisition_function``. For the default acquisition, see
        :func:`gaussian_straddle_acquisition`.
    allow_repeated_evaluations : bool, default=False
        False skips designs already observed, also duplicate initial rows. True collects
        repeated observations of a noisy function.
    max_evaluations : int or None, default=None
        Budget of new expensive evaluations, including the initial rows. None means no
        budget.
    retain_trace : bool, default=True
        True stores every round record in the result. With ``save_candidate_acquisition``,
        the records hold about ``8 * iterations * candidate_count`` bytes of scores.
    trace_sink : callable or None, default=None
        Receives every round record as it completes. Use ``retain_trace=False`` to stream the
        records without storing them.

    Returns
    -------
    ActiveLearningResult
        Final model, observations, and round records.

    Raises
    ------
    ValueError
        If the designs, bounds, limits, counts, or callback outputs are invalid, a measure
        holds NaN, or no observed row is finite.
    TypeError
        If ``retain_trace`` is not bool.

    Notes
    -----
    An all-known pool stops the run because the next pool would come from the same sampler and
    the same model, so it is unlikely to hold a novel design.

    Progress records are listed in the module docstring. The proposal stage covers the
    sampling, the scoring, and the novelty filter. The evaluation stage covers the measure
    call and its checks, and the fitting stage covers the fresh fit.
    """
    started = time.perf_counter()
    for name, value, minimum in (
        ("iterations", iterations, 0),
        ("candidate_count", candidate_count, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            qualifier = "nonnegative" if minimum == 0 else "positive"
            raise ValueError(f"{name} must be a {qualifier} integer")
    generator = np.random.default_rng(rng)
    effective = _learning_run_options(
        iterations,
        candidate_count,
        max_evaluations=max_evaluations,
        allow_repeated_evaluations=allow_repeated_evaluations,
        retain_trace=retain_trace,
        initial_rng_state=copy.deepcopy(generator.bit_generator.state),
    )
    x = _real_numeric_array(initial_designs, name="initial_designs")
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("initial_designs must be a nonempty sample matrix")
    lower = _real_numeric_array(lower_bounds, name="lower_bounds").reshape(-1)
    upper = _real_numeric_array(upper_bounds, name="upper_bounds").reshape(-1)
    if (
        lower.shape != (x.shape[1],)
        or upper.shape != lower.shape
        or np.any(lower > upper)
        or np.any(~np.isfinite(lower))
        or np.any(~np.isfinite(upper))
    ):
        raise ValueError("bounds must match the design dimension and be ordered")
    if np.any(~np.isfinite(x)) or np.any(x < lower) or np.any(x > upper):
        raise ValueError("initial_designs must be finite and in bounds")
    design_space = Box(lower, upper)

    # Initialize: evaluate the distinct initial rows within the evaluation budget and fit.
    # The run starts without known designs, so at least one initial row remains.
    x = _eligible_evaluation_rows(
        x, np.empty((0, design_space.dimension), dtype=np.float64), allow_repeated_evaluations
    )
    x = x[: _initial_evaluation_count(effective, x.shape[0])]
    evaluation_started = time.perf_counter()
    y = _evaluate_measure(measure_function, x)
    evaluation_seconds = time.perf_counter() - evaluation_started
    known = _stable_unique_rows(x)
    fitting_started = time.perf_counter()
    model = model_factory().fit(x, y)
    evaluated_rows, fits = x.shape[0], 1
    _LOGGER.info(
        "Initial model fitted: new evaluations %d; evaluation %.3g s, fitting %.3g s",
        evaluated_rows,
        evaluation_seconds,
        time.perf_counter() - fitting_started,
    )

    history = _RoundHistory[ActiveLearningIteration](retain_trace, trace_sink)
    proposal_rounds = 0
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows)
        if budget_stop is not None:
            stop_reason = budget_stop
            break
        _LOGGER.info("Starting iteration %d...", iteration)
        proposal_started = time.perf_counter()

        # Score a fresh candidate pool with the current model.
        proposal_rounds += 1
        candidates = _validate_box_sample(
            sampling_function(lower, upper, candidate_count, generator), design_space
        )
        acquisition = (
            _real_numeric_array(
                acquisition_function(
                    _acquisition_prediction(model, candidates),
                    lower_limits,
                    upper_limits,
                    exploration_factor,
                ),
                "acquisition_function",
            )
            .reshape(-1)
            .copy()
        )
        if acquisition.shape != (candidates.shape[0],) or np.any(~np.isfinite(acquisition)):
            raise ValueError("acquisition_function returned invalid scores")

        # Exclude known candidates. An all-known pool stops the run.
        if not allow_repeated_evaluations:
            existing = _existing_rows(candidates, known)
            if np.all(existing):
                proposal_seconds = time.perf_counter() - proposal_started
                _LOGGER.warning(
                    "No new points to evaluate found in iteration %d. %s.", iteration, "Stopping"
                )
                _LOGGER.info(
                    "Done with iteration %d: new evaluations %d; proposal %.3g s, "
                    "evaluation %.3g s, fitting %.3g s",
                    iteration,
                    0,
                    proposal_seconds,
                    0.0,
                    0.0,
                )
                stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
                break
            acquisition[existing] = -np.inf

        # Evaluate the largest score, record the round, and refit a fresh model.
        selected_index = int(np.argmax(acquisition))
        selected = candidates[selected_index : selected_index + 1]
        proposal_seconds = time.perf_counter() - proposal_started
        evaluation_started = time.perf_counter()
        measured = _evaluate_measure(measure_function, selected, y.shape[1])
        evaluation_seconds = time.perf_counter() - evaluation_started
        history.add(
            ActiveLearningIteration(
                iteration=iteration,
                selected_design=selected[0],
                selected_measure=measured[0],
                acquisition=float(acquisition[selected_index]),
                candidate_acquisition=acquisition if save_candidate_acquisition else None,
                repeated_evaluations=int(np.count_nonzero(_existing_rows(selected, known))),
            ),
            evaluated=True,
        )
        x = np.vstack((x, selected))
        known = _stable_unique_rows(np.vstack((known, selected)))
        y = np.vstack((y, measured))
        fitting_started = time.perf_counter()
        model = model_factory().fit(x, y)
        fitting_seconds = time.perf_counter() - fitting_started
        evaluated_rows += selected.shape[0]
        fits += 1
        _LOGGER.info(
            "Done with iteration %d: new evaluations %d; proposal %.3g s, evaluation %.3g s, "
            "fitting %.3g s",
            iteration,
            selected.shape[0],
            proposal_seconds,
            evaluation_seconds,
            fitting_seconds,
        )
    _LOGGER.info("Completed %d rounds; %s", history.completed_rounds, stop_reason.value)
    return ActiveLearningResult(
        model,
        x,
        y,
        tuple(history.records),
        evaluated_rows,
        stop_reason,
        fits,
        effective,
        proposal_rounds,
        history.completed_rounds,
        known,
        elapsed_seconds=time.perf_counter() - started,
    )


@dataclass(frozen=True, slots=True)
class BayesianUncertaintyOptions:
    """Validated configuration of :func:`train_bayesian_uncertainty`, kept in its result.

    Parameters
    ----------
    iterations : int, default=30
        Number of uncertainty-selection rounds, at least 0.
    number_initial_evaluations : int, default=10
        Initial batch size without an initial model, at least 1.
    measure_choice : str or int, default="performance"
        Measure selector of the model (see :mod:`designoptpy.surrogate.learning_boundaries`):
        ``"performance"`` (or ``1``) or ``"physical-feasibility"`` (or ``2``). Stored in
        canonical form.
    initial_region_growth : float, default=0.1
        Finite fraction by which a supplied initial region grows, at least 0.
    batch_size : int, default=10
        Optimization starts per output and round, at least 1.
    snapshot_policy : ActiveLearningSnapshotPolicy, default=ActiveLearningSnapshotPolicy()
        Which pre-update model states the round records keep.

    Raises
    ------
    ValueError
        If an integer field has the wrong type or sign, ``initial_region_growth`` is negative
        or not finite, or ``measure_choice`` selects neither measure.
    TypeError
        If ``snapshot_policy`` is not an :class:`ActiveLearningSnapshotPolicy`.
    """

    iterations: int = 30
    number_initial_evaluations: int = 10
    measure_choice: str | int = "performance"
    initial_region_growth: float = 0.1
    batch_size: int = 10
    snapshot_policy: ActiveLearningSnapshotPolicy = field(
        default_factory=ActiveLearningSnapshotPolicy
    )

    def __post_init__(self) -> None:
        """Validate the fields and store the canonical ``measure_choice`` and snapshot policy."""
        for name, value, allow_zero in (
            ("iterations", self.iterations, True),
            ("number_initial_evaluations", self.number_initial_evaluations, False),
            ("batch_size", self.batch_size, False),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < int(not allow_zero):
                qualifier = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{name} must be a {qualifier} integer")
        if not np.isfinite(self.initial_region_growth) or self.initial_region_growth < 0:
            raise ValueError("initial_region_growth must be nonnegative and finite")
        object.__setattr__(self, "snapshot_policy", _resolve_snapshot_policy(self.snapshot_policy))
        object.__setattr__(self, "measure_choice", _canonical_measure_choice(self.measure_choice))


@dataclass(frozen=True, slots=True, eq=False)
class BayesianMeasureSelection(ImmutableArrayRecord):
    """Optimization starts and selected design of one output in one Bayesian round.

    Parameters
    ----------
    measure_index : int
        Zero-based output column.
    starts : ndarray of shape (batch_size, n_dimensions)
        Optimization starts drawn by the sampling function.
    optimized_designs : ndarray of shape (batch_size, n_dimensions)
        Accepted optimizer designs, one per start.
    acquisition : ndarray of shape (batch_size,)
        Predictive standard deviation of this output at each optimized design.
    selected_design : ndarray of shape (n_dimensions,) or (0, n_dimensions)
        Eligible optimized design with the largest deviation. The empty matrix means that
        every optimized design was already known.
    optimizer_result : AcquisitionOptimizationResult or None, default=None
        Optimizer evidence. None if the optimizer returned a plain design matrix.
        ``optimizer_result.trials`` holds the evidence of every start, or None if the optimizer
        gave no per-start records. A final round without a novel design keeps it too, because
        it shows why nothing was proposed.
    """

    measure_index: int
    starts: FloatArray
    optimized_designs: FloatArray
    acquisition: FloatArray
    selected_design: FloatArray
    optimizer_result: AcquisitionOptimizationResult | None = None


@dataclass(frozen=True, slots=True, eq=False)
class BayesianUncertaintyIteration(ImmutableArrayRecord):
    """Record of one Bayesian uncertainty round, also of a round that evaluated nothing.

    Parameters
    ----------
    iteration : int
        One-based round number.
    model_before_update : SurrogateModel or None
        Deep copy of the pre-update model if the snapshot policy keeps this update. None in a
        round without an update.
    selections : tuple of BayesianMeasureSelection
        One selection per output, in output order.
    evaluated_designs : ndarray of shape (n_evaluated, n_dimensions)
        Proposals evaluated in this round, after novelty filtering and budget truncation.
    performance, physical_feasibility : ndarray or None
        Measures of the evaluated designs, as the mapping returned them. A signed infinite
        value in the selected measures marks a rejected design, which the update left out.
        None if the mapping did not return the measures or the round evaluated nothing.
    response_metadata : object or None
        Response metadata of the evaluation.
    model_parameters_before_update : object or None, default=None
        Pre-update parameter snapshot if the snapshot policy keeps this update. None in a
        round without an update.
    skipped_repeated_evaluations : int, default=0
        Distinct proposals that the evaluation ledger already contained and that the round
        skipped. 0 when repeats are allowed.
    repeated_evaluations : int, default=0
        Evaluated designs that the evaluation ledger already contained. 0 when repeats are not
        allowed.
    """

    iteration: int
    model_before_update: SurrogateModel | None
    selections: tuple[BayesianMeasureSelection, ...]
    evaluated_designs: FloatArray
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    response_metadata: object | None
    model_parameters_before_update: object | None = None
    skipped_repeated_evaluations: int = 0
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class BayesianUncertaintyResult(ImmutableArrayRecord):
    """Result of :func:`train_bayesian_uncertainty`: final model and a reproducible round trace.

    The counts and ``elapsed_seconds`` are available also when the records are not retained.

    Parameters
    ----------
    model : SurrogateModel or None
        Final model. :func:`train_bayesian_uncertainty` always returns one. None occurs only in
        a record that a caller built directly.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Training designs of the final model. A rejected design is in the records and the
        ledger, not here.
    measures : ndarray of shape (n_samples, n_outputs)
        Finite training responses of the final model.
    initial_designs : ndarray of shape (n_initial, n_dimensions)
        Designs evaluated by initialization. Empty after a resumed model.
    initial_performance, initial_physical_feasibility : ndarray or None
        Measures of the initial designs. None after a resumed model or if the mapping did not
        return the measures.
    design_space : Box
        Proposal domain.
    options : BayesianUncertaintyOptions
        Validated configuration.
    initial_rng_state : mapping
        Random-generator state before the first draw.
    iterations : tuple of BayesianUncertaintyIteration
        Round records. Empty with ``retain_trace=False``.
    evaluated_rows : int, default=0
        New expensive evaluations, including initialization.
    stop_reason : LearningStopReason, default=LearningStopReason.ITERATIONS_COMPLETED
        Rule that stopped the run.
    model_fits : int, default=0
        Initial fit and model updates in this run.
    effective_options : LearningRunOptions or None, default=None
        Effective shared stop controls and route options.
    completed_rounds : int, default=0
        Rounds that evaluated at least one design and updated the model.
    proposal_rounds : int, default=0
        Rounds that drew starts and optimized the acquisition of every output, also a final
        round without a novel design. A round that the budget prevents does not count. With
        ``retain_trace=True`` it equals ``len(iterations)``. ``proposal_rounds -
        completed_rounds`` is 1 after a stop without a novel design, else 0.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None, default=None
        Distinct known coordinates: the training designs and every design evaluated in this
        run.
    final_checkpoint : BayesianUncertaintyIteration or None, default=None
        Record of the final model update with its pre-update state, if the snapshot policy
        retains the final state (as the default policy does). It is also kept when the records
        are streamed. None with metrics-only mode, ``retain_final=False``, or no update. If a
        round without a novel design follows the final update, a sparse policy keeps the
        pending state of that update here; the record in ``iterations`` and the streamed
        record keep the cadence decision.
    elapsed_seconds : float or None, default=None
        Wall-clock time of the whole call, including initialization. None occurs only in a
        record that a caller built directly.
    """

    model: SurrogateModel | None
    design_samples: FloatArray
    measures: FloatArray
    initial_designs: FloatArray
    initial_performance: FloatArray | None
    initial_physical_feasibility: FloatArray | None
    design_space: Box
    options: BayesianUncertaintyOptions
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[BayesianUncertaintyIteration, ...]
    evaluated_rows: int = 0
    stop_reason: LearningStopReason = LearningStopReason.ITERATIONS_COMPLETED
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    completed_rounds: int = 0
    proposal_rounds: int = 0
    evaluation_ledger: FloatArray | None = None
    final_checkpoint: BayesianUncertaintyIteration | None = None
    elapsed_seconds: float | None = None


def train_bayesian_uncertainty(
    bottom_up_mapping: BottomUpMapping | Callable[[FloatArray], object],
    design_space: Box,
    *,
    iterations: int = 30,
    number_initial_evaluations: int = 10,
    measure_choice: str | int = "performance",
    initial_model: SurrogateModel | None = None,
    model_factory: ModelFactory = _gaussian_process_model_factory,
    model_options: Mapping[str, object] | None = None,
    initial_region: Box | None = None,
    initial_region_growth: float = 0.1,
    batch_size: int = 10,
    initial_sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    initial_sampling_options: Mapping[str, object] | None = None,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    optimizer: UncertaintyOptimizer = scipy_uncertainty_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    rng: np.random.Generator | int | None = None,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
    retain_trace: bool = True,
    trace_sink: Callable[[BayesianUncertaintyIteration], None] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
) -> BayesianUncertaintyResult:
    """Train one surrogate for all outputs by evaluating where its predictive deviation is largest.

    Each round draws ``batch_size`` starts per output, maximizes the predictive standard
    deviation of that output with ``optimizer``, and proposes the novel optimized design with
    the largest deviation. It evaluates the proposals within the budget and updates the model
    with the selected measures. The first round without a novel proposal stops the run
    (``no-novel-designs``). A rejected design, with an infinite selected response, is
    evaluated, counted, and recorded, and the update leaves it out.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluator that returns performance and physical feasibility measures of a design
        matrix (see :mod:`designoptpy.surrogate.learning_boundaries` for infinity and NaN).
        The unselected measures do not enter the model and stay unchanged in the records.
    design_space : Box
        Inclusive domain of the initial samples, the starts, and the selected designs.
    iterations : int, default=30
        Number of rounds, at least 0.
    number_initial_evaluations : int, default=10
        Initial batch size without ``initial_model``, at least 1.
    measure_choice : str or int, default="performance"
        Measure selector of the model (see :mod:`designoptpy.surrogate.learning_boundaries`):
        ``"performance"`` (or ``1``) or ``"physical-feasibility"`` (or ``2``).
    initial_model : SurrogateModel or None, default=None
        Fitted model to resume with its training data. No initial designs are then sampled or
        evaluated. Its observations can lie outside ``design_space``. None fits a new model.
    model_factory : ModelFactory, optional
        Factory of the new model; unused with ``initial_model``. The default creates a
        :class:`GaussianProcessSurrogate`.
    model_options : mapping or None, default=None
        Keyword arguments for ``model_factory``.
    initial_region : Box or None, default=None
        Region of the initial samples, with the dimension of ``design_space``. It is grown and
        clipped to ``design_space``. None samples all of ``design_space``.
    initial_region_growth : float, default=0.1
        Fraction by which ``initial_region`` grows, at least 0.
    batch_size : int, default=10
        Optimization starts per output and round, at least 1.
    initial_sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Sampler of the initial designs.
    sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Sampler of the optimization starts.
    initial_sampling_options, sampling_options : mapping or None, default=None
        Keyword arguments for the corresponding sampler.
    optimizer : UncertaintyOptimizer, default=scipy_uncertainty_optimizer
        Refines each start batch against the predictive standard deviation of one output.
    optimizer_options : mapping or None, default=None
        Keyword arguments for ``optimizer``. For the default optimizer,
        ``{"batched_gradient": True}`` is faster; see :func:`scipy_uncertainty_optimizer` for
        its rounding tradeoff.
    snapshot_policy : ActiveLearningSnapshotPolicy or None, default=None
        Which pre-update model states the records keep. None keeps every pre-update model.
        Only a round with an update keeps a snapshot. :class:`ActiveLearningSnapshotPolicy`
        states the memory and run-time cost of each mode.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the samplers and the optimizer. An integer or None creates a
        generator with ``numpy.random.default_rng``. The result keeps its initial state.
    allow_repeated_evaluations : bool, default=False
        False skips designs already known, also duplicate initial rows. True collects repeated
        observations of a noisy function. A resumed run starts its evaluation ledger from the
        training rows of the model only.
    max_evaluations : int or None, default=None
        Budget of new expensive evaluations, including the initial rows. Observations of a
        resumed model do not count. None means no budget.
    retain_trace : bool, default=True
        True stores every round record in the result. The records hold about
        ``8 * n_outputs * batch_size * (2 * n_dimensions + 1)`` bytes per round, plus the
        evaluated responses and the kept snapshots.
    trace_sink : callable or None, default=None
        Receives every round record as it completes. Use ``retain_trace=False`` to stream the
        records without storing them.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        "use_candidate" accepts finite bounded designs after a reported nonconvergence;
        "error" raises. Configuration and callback errors propagate in either mode.

    Returns
    -------
    BayesianUncertaintyResult
        Final model, training data, initialization outputs, random state, and round records.

    Raises
    ------
    ValueError
        If the configuration, designs, predictions, or mapping outputs are invalid, or a fit or
        update batch has no finite selected row.
    RuntimeError
        If ``nonconvergence="error"`` and the optimizer reports nonconvergence.
    TypeError
        If ``snapshot_policy`` or ``retain_trace`` has the wrong type.

    Notes
    -----
    The trainer decides before the update whether the round is the final one (see
    :mod:`designoptpy.surrogate.learning_boundaries`), so that the snapshot policy can keep the
    final pre-update state.

    Progress records are listed in the module docstring. This trainer also writes INFO
    ``Performing initial sampling...`` before the initial draw. A resumed ``initial_model``
    writes neither initial record. The proposal stage covers the start sampling, the
    optimization, the novelty filter, and the budget truncation. The evaluation stage covers
    the mapping call and its checks, and the fitting stage covers the update. No stage includes
    the snapshot copy.
    """

    started = time.perf_counter()
    nonconvergence = parse_choice(nonconvergence, ("use_candidate", "error"), name="nonconvergence")
    resolved_snapshot_policy = _resolve_snapshot_policy(snapshot_policy)
    options = BayesianUncertaintyOptions(
        iterations,
        number_initial_evaluations,
        measure_choice,
        initial_region_growth,
        batch_size,
        resolved_snapshot_policy,
    )
    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    use_performance = _use_performance(measure_choice)
    model_settings = dict(model_options or {})
    sampler_settings = dict(sampling_options or {})
    optimizer_settings = dict(optimizer_options or {})
    effective = _learning_run_options(
        iterations,
        batch_size,
        max_evaluations=max_evaluations,
        allow_repeated_evaluations=allow_repeated_evaluations,
        retain_trace=retain_trace,
        initial_rng_state=initial_rng_state,
        route_options={
            "model_options": model_settings,
            "sampling_options": sampler_settings,
            "optimizer_options": optimizer_settings,
            "snapshot_policy": resolved_snapshot_policy,
        },
    )
    if initial_region is not None:
        if initial_region.dimension != design_space.dimension:
            raise ValueError("initial_region and design_space dimensions must match")
        region = initial_region.grown(design_space, initial_region_growth)
    else:
        region = design_space

    # Initialize: fit a new model to distinct initial samples, or resume a fitted model.
    initial_designs = np.empty((0, design_space.dimension), dtype=float)
    initial_evaluation = BottomUpEvaluation(None, None)
    evaluated_rows, fits = 0, 0
    if initial_model is None:
        initial_count = _initial_evaluation_count(effective, number_initial_evaluations)
        _LOGGER.info("Performing initial sampling...")
        initial_designs = _initial_sample(
            initial_sampling_function,
            region,
            initial_count,
            generator,
            initial_sampling_options,
            allow_repeated_evaluations,
        )
        # Signed infinity marks a rejected design; the fit leaves that row out.
        evaluation_started = time.perf_counter()
        initial_evaluation = _evaluate_bottom_up(
            bottom_up_mapping, initial_designs, allow_infinite=True
        )
        measures = _chosen_measure(initial_evaluation, use_performance)
        fitting_started = time.perf_counter()
        model = model_factory(**model_settings).fit(initial_designs, measures)
        evaluated_rows, fits = initial_designs.shape[0], 1
        _LOGGER.info(
            "Initial model fitted: new evaluations %d; evaluation %.3g s, fitting %.3g s",
            evaluated_rows,
            fitting_started - evaluation_started,
            time.perf_counter() - fitting_started,
        )
    else:
        model = initial_model
    # The result training data are the rows that the model fitted.
    designs, measures = _model_training_data(model, "model")
    if designs.shape[1] != design_space.dimension:
        raise ValueError("initial_model design dimension does not match design_space")
    # In-run ledger: the training rows and every evaluated row. A rejected initial
    # design is in the ledger, although the fit left it out.
    known = _stable_unique_rows(np.vstack((designs, initial_designs)))

    history = _RoundHistory[BayesianUncertaintyIteration](
        retain_trace, trace_sink, resolved_snapshot_policy.retain_final
    )
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    proposal_rounds = 0
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows)
        if budget_stop is not None:
            stop_reason = budget_stop
            break
        # The round passed the budget check, so it requests proposals and counts, also when
        # it ends without a novel design.
        proposal_rounds += 1
        _LOGGER.info("Starting iteration %d...", iteration)
        proposal_started = time.perf_counter()

        # Propose one design per output: the novel optimized design with the largest deviation.
        selections: list[BayesianMeasureSelection] = []
        proposals: list[FloatArray] = []
        for measure_index in range(measures.shape[1]):
            starts = _draw_box_sample(
                sampling_function, design_space, batch_size, generator, sampler_settings
            )

            def acquisition(
                candidates: FloatArray,
                index: int = measure_index,
                current_model: SurrogateModel = model,
                output_count: int = measures.shape[1],
            ) -> FloatArray:
                """Return the predictive standard deviation of output ``index`` at the candidates.

                The defaults capture the current output, model, and output count. A model with
                ``predict_latent_selected`` predicts only output ``index``, so a round predicts each
                output once per call instead of every output.

                Raises
                ------
                ValueError
                    If the prediction is misaligned or has no standard deviation.
                """
                if getattr(current_model, "predict_latent_selected", None) is not None:
                    prediction = validate_prediction_batch(
                        _acquisition_prediction(current_model, candidates, index),
                        candidates.shape[0],
                        1,
                    )
                    column = 0
                else:
                    prediction = validate_prediction_batch(
                        _acquisition_prediction(current_model, candidates),
                        candidates.shape[0],
                        output_count,
                    )
                    column = index
                if prediction.standard_deviation is None:
                    raise ValueError("Bayesian uncertainty training requires model uncertainty")
                return prediction.standard_deviation[:, column]

            optimizer_result = optimizer(
                acquisition, design_space, starts, generator, **optimizer_settings
            )
            optimized = accepted_optimizer_designs(
                optimizer_result, design_space, nonconvergence=nonconvergence
            )
            if optimized.shape[0] != batch_size:
                raise ValueError("optimizer designs must match batch_size")
            acquisition_values = _real_numeric_array(acquisition(optimized), "acquisition").reshape(
                -1
            )
            if acquisition_values.shape != (batch_size,) or np.any(
                ~np.isfinite(acquisition_values)
            ):
                raise ValueError("optimizer produced invalid acquisition values")
            eligible = (
                np.ones(optimized.shape[0], dtype=bool)
                if allow_repeated_evaluations
                else ~_existing_rows(optimized, known)
            )
            if np.any(eligible):
                eligible_indices = np.flatnonzero(eligible)
                selected_index = int(eligible_indices[np.argmax(acquisition_values[eligible])])
                selected_design = optimized[selected_index]
                proposals.append(selected_design)
            else:
                selected_design = np.empty((0, design_space.dimension))
            selections.append(
                BayesianMeasureSelection(
                    measure_index,
                    starts,
                    optimized,
                    acquisition_values,
                    selected_design,
                    optimizer_result
                    if isinstance(optimizer_result, AcquisitionOptimizationResult)
                    else None,
                )
            )

        # Evaluate novel proposals within the budget; decide finality before the update.
        proposed = np.vstack(proposals) if proposals else np.empty((0, design_space.dimension))
        rows, known_count = _rows_to_evaluate(
            proposed,
            known,
            allow_repeated_evaluations,
            _remaining_evaluations(effective, evaluated_rows),
        )
        proposed = proposed[rows]
        proposal_seconds = time.perf_counter() - proposal_started
        is_final = _is_final_round(
            effective, iteration, evaluated_rows, proposed.shape[0], stop_without_progress=True
        )
        parameters_before: object | None = None
        model_before: SurrogateModel | None = None
        evaluation_seconds = fitting_seconds = 0.0
        if proposed.shape[0]:
            # A row with an infinite selected response stays in the record; the update
            # leaves it out of the fit and raises only when no new row is finite.
            evaluation_started = time.perf_counter()
            evaluation = _evaluate_bottom_up(bottom_up_mapping, proposed, allow_infinite=True)
            evaluated_measure = _chosen_measure(evaluation, use_performance)
            evaluation_seconds = time.perf_counter() - evaluation_started
            known = _stable_unique_rows(np.vstack((known, proposed)))
            # Only an update keeps a snapshot: the cadence counts completed updates.
            # With retain_final, the history also holds the state of an update that the
            # cadence skips, in case an empty round ends the run.
            parameters_before, model_before = history.snapshot_before_update(
                resolved_snapshot_policy, model, iterations, actual_final=is_final
            )
            fitting_started = time.perf_counter()
            model = model.update(proposed, evaluated_measure)
            fitting_seconds = time.perf_counter() - fitting_started
            evaluated_rows += proposed.shape[0]
            fits += 1
        else:
            # The round keeps its record, and the run stops after it (see below).
            _LOGGER.warning(
                "No new points to evaluate found in iteration %d. %s.", iteration, "Stopping"
            )
            evaluation = BottomUpEvaluation(None, None)
        designs, measures = _model_training_data(model, "model")
        history.add(
            BayesianUncertaintyIteration(
                iteration,
                model_before,
                tuple(selections),
                proposed,
                evaluation.performance,
                evaluation.physical_feasibility,
                evaluation.metadata,
                parameters_before,
                0 if allow_repeated_evaluations else known_count,
                known_count if allow_repeated_evaluations else 0,
            ),
            evaluated=bool(proposed.shape[0]),
            has_snapshot=model_before is not None or parameters_before is not None,
        )
        _LOGGER.info(
            "Done with iteration %d: new evaluations %d; proposal %.3g s, evaluation %.3g s, "
            "fitting %.3g s",
            iteration,
            proposed.shape[0],
            proposal_seconds,
            evaluation_seconds,
            fitting_seconds,
        )
        # The first round without a novel proposal stops the run.
        if not proposed.shape[0]:
            stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
            break

    _LOGGER.info("Completed %d rounds; %s", history.completed_rounds, stop_reason.value)
    return BayesianUncertaintyResult(
        model,
        designs,
        measures,
        initial_designs,
        initial_evaluation.performance,
        initial_evaluation.physical_feasibility,
        design_space,
        options,
        initial_rng_state,
        tuple(history.records),
        evaluated_rows,
        stop_reason,
        fits,
        effective,
        completed_rounds=history.completed_rounds,
        proposal_rounds=proposal_rounds,
        evaluation_ledger=known,
        final_checkpoint=history.final_checkpoint,
        elapsed_seconds=time.perf_counter() - started,
    )
