"""Train regression surrogates by selecting and evaluating new designs.

Use predicted boundary risk or predictive deviation to rank candidates.
Evaluate eligible designs, append observations, and refit the model after each accepted batch.
Sampling, optimization, fitting, and history retention use explicit callbacks and budgets.

A surrogate is a fitted approximation of an expensive response calculation.
Choosing new observations from current predictions is active learning. This directs
expensive evaluations toward uncertain designs instead of fixing all training inputs
in advance.
An acquisition score ranks designs for the next evaluation; larger scores receive
priority here.
A callback is a function supplied by the caller and called during training.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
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
from scipy.special import ndtr

from designopt.core import BottomUpMapping
from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.surrogate.acquisition import (
    AcquisitionOptimizationResult,
    accepted_optimizer_designs,
)
from designopt.surrogate.gaussian_process import GaussianProcessSurrogate
from designopt.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    LearningRunOptions,
    LearningStopReason,
    _budget_stop_reason,
    _chosen_measure,
    _draw_box_sample,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _evaluate_measure,
    _existing_rows,
    _initial_evaluation_count,
    _initial_novel_sample,
    _is_final_round,
    _learning_run_options,
    _model_training_data,
    _remaining_evaluations,
    _rows_to_evaluate,
    _stable_unique_rows,
    _use_performance,
    _validate_box_sample,
    _validated_evaluation_ledger,
)
from designopt.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    _capture_model_snapshot,
    _resolve_snapshot_policy,
    _RoundHistory,
)
from designopt.surrogate.logging_options import ProgressLog
from designopt.surrogate.logging_options import logging_level as _logging_level
from designopt.surrogate.model_protocols import (
    Prediction,
    SurrogateModel,
    _acquisition_prediction,
    _real_numeric_array,
    validate_prediction_batch,
)

MeasureFunction = Callable[[FloatArray], FloatArray]
AcquisitionFunction = Callable[[Prediction, FloatArray, FloatArray, float], FloatArray]
SamplingFunction = Callable[
    [FloatArray, FloatArray, int, np.random.Generator],
    FloatArray,
]


class ModelFactory(Protocol):
    """Construct a surrogate model from built-in keyword options.

    A factory is a function or callable object that creates a new model.
    This Python Protocol specifies its call interface without requiring inheritance.
    Matching that interface by available methods is called structural typing.
    """

    def __call__(self, **options: object) -> SurrogateModel:
        """Construct a new unfitted surrogate from the supplied options.

        Parameters
        ----------
        **options : object
            Named constructor settings accepted by the model implementation.

        Returns
        -------
        SurrogateModel
            New model ready for fitting. A factory separates construction from fitting.
        """
        ...


def _gaussian_process_model_factory(**options: object) -> SurrogateModel:
    """Build the built-in Gaussian-process default from forwarded options.

    Parameters
    ----------
    **options : object
        Keyword arguments for :class:`GaussianProcessSurrogate`. No options give the
        documented Gaussian-process defaults.

    Returns
    -------
    SurrogateModel
        New unfitted :class:`GaussianProcessSurrogate`.

    Notes
    -----
    A Gaussian process predicts a response using covariance between observed and queried
    designs. The factory creates an unfitted model; keyword options are named
    constructor arguments.
    """

    return GaussianProcessSurrogate(**cast(dict[str, Any], options))


class UncertaintyOptimizer(Protocol):
    """Refine batch starts to maximize a scalar acquisition function.

    Acquisition is a scalar score that ranks proposed designs for evaluation.
    Each starting design begins a separate local search, which can reach a different
    maximum.
    This Python Protocol specifies the required call interface without requiring
    inheritance. Matching it by available methods is structural typing.
    """

    def __call__(
        self,
        acquisition: Callable[[FloatArray], FloatArray],
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
        **options: object,
    ) -> AcquisitionOptimizationResult | FloatArray:
        """Refine each start to maximize its scalar acquisition inside the box.

        Parameters
        ----------
        acquisition : callable
            Sample-major query callback returning one gain per design.
        design_space : Box
            Finite optimization bounds.
        starts : ndarray of shape (n_starts, n_dimensions)
            Designs initiating independent searches.
        rng : numpy.random.Generator
            Random source for stochastic search decisions.
        **options : object
            Named optimizer settings.

        Returns
        -------
        AcquisitionOptimizationResult or ndarray
            Refined coordinates with optional convergence evidence. Independent starts
            can reach different local maxima of the acquisition score.
        """
        ...


def uniform_design_box_sampler(
    design_space: Box,
    number_samples: int,
    rng: np.random.Generator,
    **options: object,
) -> FloatArray:
    """Draw uniformly distributed designs from ``design_space``.

    This is the default initial and candidate sampler of the Bayesian, classifier, and
    top-down trainers, including the pools of ``LimitCandidateStrategy`` and
    ``ExplorationCandidateStrategy``.

    Parameters
    ----------
    design_space : Box
        Axis-aligned bounds defining every design coordinate.
    number_samples : int
        Positive number of sample rows to generate.
    rng : numpy.random.Generator
        Generator used for all uniform draws.
    **options : object
        Reserved protocol options. This implementation rejects every supplied option.

    Returns
    -------
    numpy.ndarray
        Uniform sample matrix with shape ``(number_samples, design_space.dimension)``.
        Each coordinate lies in its closed box interval.

    Raises
    ------
    TypeError
        If any option is supplied.
    ValueError
        If ``number_samples`` is not positive.

    Notes
    -----
    Broadcast bound vectors to the requested sample shape and use the supplied generator
    for uniform draws.

    The bounds form a box with sides parallel to the coordinate axes.
    NumPy broadcasting repeats the bound vectors across rows without requiring
    caller-created copies.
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
    """Maximize an acquisition independently from every supplied start.

    Parameters
    ----------
    acquisition : callable
        Vectorized function returning one finite scalar per design. It receives a
        sample-major matrix: one row per design.
    design_space : Box
        Bound constraints used for every local optimization.
    starts : numpy.ndarray
        Starting designs with shape ``(n_starts, design_space.dimension)``, inside the
        box.
    rng : numpy.random.Generator
        Accepted for the optimizer protocol. This implementation is deterministic
        (reproducible for the same inputs) and does not advance it.
    **options : object
        SciPy ``minimize`` controls ``method``, ``tol``, and nested ``options``.
        Any other key is rejected.

    Returns
    -------
    AcquisitionOptimizationResult
        Finite bounded optimizer coordinates, objective values, actual work, and
        independent convergence status. The caller selects nonconvergence policy.
        ``optimizer_iterations`` is None when any start reports no iteration count, and
        ``status_codes`` omits starts that report no status. SciPy reports neither on a
        fixed box, whose lower and upper bounds are equal.

    Raises
    ------
    TypeError
        If an option other than ``method``, ``tol``, or ``options`` is supplied, ``options``
        is not a mapping, or ``tol`` is not numeric.
    ValueError
        If ``starts`` leaves the box, the acquisition returns a non-finite value, or
        the optimizer returns non-finite or out-of-box designs.

    Notes
    -----
    Negate acquisition so SciPy minimization maximizes it. Run bounded local
    optimization independently from each start and keep convergence information separate
    from usable coordinates.
    On a fixed box SciPy skips the optimization and returns the start. A missing count
    is reported as unavailable, not as zero and not as a failure.

    Acquisition is the score used to rank proposed designs. A vectorized function
    accepts several designs in one call.
    Convergence means the optimizer met its numerical convergence criteria. An iteration
    limit alone does not establish convergence. A finite bounded result can remain useful
    without convergence.
    """

    del rng
    starts = _validate_box_sample(starts, design_space)
    method = str(options.get("method", "L-BFGS-B"))
    minimize_options = options.get("options")
    if minimize_options is not None and not isinstance(minimize_options, Mapping):
        raise TypeError("optimizer option 'options' must be a mapping")
    unexpected = set(options) - {"method", "options", "tol"}
    if unexpected:
        names = ", ".join(sorted(unexpected))
        raise TypeError(f"scipy_uncertainty_optimizer got unsupported options: {names}")
    tolerance = options.get("tol")
    if tolerance is not None and not isinstance(tolerance, (int, float)):
        raise TypeError("optimizer option 'tol' must be numeric")
    optimized = np.empty_like(starts)
    objective_values = np.empty(starts.shape[0])
    converged = True
    predictor_rows = 0
    optimizer_iterations: int | None = 0
    status_codes: list[int] = []
    bounds = list(zip(design_space.lower, design_space.upper, strict=True))
    for index, start in enumerate(starts):

        def objective(point: FloatArray) -> float:
            """Negate one acquisition value for SciPy minimization.

            Parameters
            ----------
            point : numpy.ndarray
                One design vector supplied by the local optimizer.

            Returns
            -------
            float
                Negative finite acquisition value for ``point``.

            Raises
            ------
            ValueError
                If the acquisition does not return one finite value.

            Notes
            -----
            Negating the score lets a minimization algorithm search for the largest
            acquisition value.
            """
            nonlocal predictor_rows
            predictor_rows += 1
            value = _real_numeric_array(acquisition(point[None, :]), "acquisition").reshape(-1)
            if value.shape != (1,) or not np.isfinite(value[0]):
                raise ValueError("acquisition must return one finite value per design")
            return -float(value[0])

        result = minimize(
            objective,
            start,
            method=method,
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
    result = AcquisitionOptimizationResult(
        optimized,
        objective_values,
        converged,
        "converged" if converged else "nonconvergence",
        predictor_rows,
        optimizer_iterations,
        tuple(status_codes),
    )
    accepted_optimizer_designs(result, design_space)
    return result


def uniform_box_sampler(
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    number_samples: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw uniformly distributed sample-major points from box bounds.

    Parameters
    ----------
    lower_bounds, upper_bounds : numpy.ndarray
        Finite bound vectors with ``lower_bounds <= upper_bounds`` in every entry,
        passed to :meth:`numpy.random.Generator.uniform`. The lower-bound length
        determines the output width.
    number_samples : int
        Positive number of sample rows.
    rng : numpy.random.Generator
        Generator used for the uniform draws.

    Returns
    -------
    numpy.ndarray
        Matrix with shape ``(number_samples, lower_bounds.size)``.

    Raises
    ------
    ValueError
        If ``number_samples`` is a Boolean or not positive.

    Notes
    -----
    NumPy broadcasts the lower and upper vectors over sample rows. Each coordinate is
    drawn independently from its corresponding interval.

    Sample-major means one row per design and one column per coordinate.
    Broadcasting repeats each bound vector across the requested sample rows.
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
    """Validate the inputs that both Gaussian limit scores need.

    Parameters
    ----------
    prediction : Prediction
        Sample-major means and standard deviations.
    lower_limits, upper_limits : array_like
        One ordered limit per prediction column. Infinite values mark absent limits.
    uncertainty_kind : str or None
        Required uncertainty name of the prediction, or None to accept any name.

    Returns
    -------
    tuple of ndarray
        Lower limits, upper limits, and the predictive standard deviation.

    Raises
    ------
    ValueError
        If the limits are misaligned, NaN, or reversed, if the deviation is unavailable,
        or if the prediction names another uncertainty quantity.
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


def gaussian_misclassification_acquisition(
    prediction: Prediction,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
    exploration_factor: float = 0.0,
    *,
    uncertainty_kind: object = None,
    **options: object,
) -> FloatArray:
    """Return the largest signed Gaussian limit-crossing margin.

    Parameters
    ----------
    prediction : Prediction
        Sample-major means and aligned standard deviations: one row per design.
    lower_limits, upper_limits : numpy.ndarray
        One ordered lower and upper limit per prediction column. Infinite values
        represent absent one-sided limits. NaN is rejected.
    exploration_factor : float, default=0.0
        Nonnegative multiplier expanding the standard-deviation band. Positive
        infinity selects pure maximum predictive deviation.
    uncertainty_kind : {"response", "latent"}, optional
        Require the prediction metadata to identify this uncertainty quantity.
        Response uncertainty includes observation noise; latent uncertainty
        describes the fitted noise-free function.
    **options : object
        Reserved acquisition options. This implementation rejects every supplied option.

    Returns
    -------
    numpy.ndarray
        One real score per prediction row. Larger values indicate a more promising
        limit crossing.

    Raises
    ------
    TypeError
        If any option is supplied.
    ValueError
        If the prediction has no standard deviation, names another uncertainty kind, the
        limits are misaligned, NaN, or reversed, or ``exploration_factor`` is negative
        or NaN.

    Notes
    -----
    At factor zero, each bounded output scores the negative distance to its nearest
    boundary, on either side. An unbounded output contributes zero and can dominate
    negative scores. Positive infinity requests pure uncertainty.

    For a finite exploration factor k, each output score is ``k*sigma - d``.
    Here sigma is its predictive standard deviation. Distance d is the absolute distance
    from its predicted mean to the nearest finite response boundary.
    If an output has no finite boundary, its score is ``k*sigma``.
    Return the largest output score for each design. With k equal to positive infinity,
    return the largest predictive standard deviation instead.

    Increasing k expands the uncertainty band around the mean.
    For a bounded output, a positive margin means this band reaches across the nearest
    boundary. The margin sign does not indicate whether the mean satisfies the response
    limits.
    The Gaussian assumption models each uncertain response with a normal distribution.
    This acquisition ranks candidates; it is not a misclassification probability.
    ``gaussian_misclassification_probability`` calculates that separate probability quantity.
    """
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"gaussian_misclassification_acquisition got unsupported options: {names}")
    if uncertainty_kind is not None and (
        not isinstance(uncertainty_kind, str) or uncertainty_kind not in {"response", "latent"}
    ):
        raise ValueError("uncertainty_kind must be response, latent, or None")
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


def gaussian_misclassification_probability(
    prediction: Prediction,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
    *,
    uncertainty_kind: str | None = None,
) -> FloatArray:
    """Return the probability that any Gaussian prediction is misclassified.

    Parameters
    ----------
    prediction : Prediction
        Sample-major surrogate prediction (one row per design) with nonnegative
        standard deviations.
    lower_limits : FloatArray
        One lower limit per predicted measure. Negative infinity marks an absent limit.
    upper_limits : FloatArray
        One upper limit per predicted measure, not below the lower limit. Positive
        infinity marks an absent limit.
    uncertainty_kind : {"response", "latent"}, optional
        Require this named uncertainty quantity in the prediction metadata.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        Probability in ``[0, 1]`` that Gaussian responses reverse the design's
        mean-based inside-or-outside classification. Assume independent output
        responses. An output with zero deviation keeps its mean-based label with
        certainty.

    Raises
    ------
    ValueError
        If the prediction has no standard deviation, names another uncertainty kind, or
        the limits are misaligned, NaN, or reversed.

    Notes
    -----
    Classify the design as inside only when every output mean satisfies its limits.
    For an inside mean prediction, return the probability of any output violation.
    For an outside mean prediction, return the probability that every output is inside.
    Combine output probabilities under the independent-Gaussian assumption.
    Stable tail and complement formulas preserve small representable probabilities.
    The standardized distance ``(limit - mean) / deviation`` uses the deviation as given,
    also when it is subnormal (positive but below the smallest normal float64). Raising
    such a deviation to a larger floor would shrink the distance and change the
    probability. A distance that overflows becomes infinite, which is its limit.

    Misclassification means the uncertain response can have a different
    inside-or-outside label from its predicted mean.
    The Gaussian assumption models each uncertain response with a normal distribution.
    Multiplying output probabilities requires the stated independence assumption.
    """

    lower, upper, deviation = _gaussian_limits_and_deviation(
        prediction, lower_limits, upper_limits, uncertainty_kind
    )
    mean = prediction.mean
    # Divide by every positive deviation, including subnormal ones. Only zero deviations
    # get the placeholder 1; the deviation == 0 branches below replace their results.
    safe_deviation = np.where(deviation > 0.0, deviation, 1.0)
    with np.errstate(over="ignore"):
        lower_z = (lower[None, :] - mean) / safe_deviation
        upper_z = (upper[None, :] - mean) / safe_deviation
    probability_inside = np.where(
        lower_z >= 0, ndtr(-lower_z) - ndtr(-upper_z), ndtr(upper_z) - ndtr(lower_z)
    )
    probability_inside = np.where(
        deviation == 0.0, (mean >= lower) & (mean <= upper), probability_inside
    )
    probability_outside = ndtr(lower_z) + ndtr(-upper_z)
    probability_outside = np.where(
        deviation == 0.0, (mean < lower) | (mean > upper), probability_outside
    )
    predicted_inside = np.all((mean >= lower) & (mean <= upper), axis=1)
    with np.errstate(divide="ignore"):
        log_all_inside = np.sum(np.log(probability_inside), axis=1)
        log_complement = np.sum(np.log1p(-probability_outside), axis=1)
    all_inside_probability = np.exp(log_all_inside)
    return np.where(predicted_inside, -np.expm1(log_complement), all_inside_probability)


@dataclass(frozen=True, slots=True, eq=False)
class ActiveLearningIteration(ImmutableArrayRecord):
    """One selected design and the candidate-pool acquisition values.

    Parameters
    ----------
    iteration : int
        One-based round number. A round with an all-known pool makes no record, so
        retained numbers can skip values.
    selected_design : ndarray of shape (n_dimensions,)
        Evaluated design.
    selected_measure : ndarray of shape (n_outputs,)
        Finite measured response of ``selected_design``.
    acquisition : float
        Acquisition score of ``selected_design``.
    candidate_acquisition : ndarray of shape (candidate_count,) or None
        Scores of the whole pool when ``save_candidate_acquisition`` is true; None
        otherwise. Without repeats, known candidates hold negative infinity, so they
        cannot be selected.
    repeated_evaluations : int, default=0
        1 when ``selected_design`` was already in the evaluation ledger, otherwise 0.
        Only a run with repeated evaluations allowed can report 1.

    Notes
    -----
    Acquisition values are scores used to rank proposed designs for the next expensive
    evaluation.
    """

    iteration: int
    selected_design: FloatArray
    selected_measure: FloatArray
    acquisition: float
    candidate_acquisition: FloatArray | None = None
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class ActiveLearningResult(ImmutableArrayRecord):
    """Final model, accumulated training data, and complete selection trace.

    Parameters
    ----------
    model : SurrogateModel or None
        Final fitted model. None when initialization had no novel design.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Initial and selected designs in evaluation order.
    measures : ndarray of shape (n_samples, n_outputs)
        Measured responses paired with ``design_samples``. Shape ``(0, 0)`` when
        initialization had no novel design.
    iterations : tuple of ActiveLearningIteration
        Retained round records. Empty when ``retain_trace`` is false.
    evaluated_rows : int, default=0
        New expensive evaluations, including initialization.
    stop_reason : LearningStopReason
        The rule that stopped the run.
    model_fits : int, default=0
        Initial and refit model fits.
    effective_options : LearningRunOptions or None
        Effective shared stop controls.
    proposal_rounds : int, default=0
        Candidate pools drawn.
    completed_rounds : int, default=0
        Rounds that evaluated a selected design and refitted the model.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None
        Distinct known coordinates: the supplied ledger and every evaluated design.
    elapsed_seconds : float or None
        Wall-clock time of the whole call.

    Notes
    -----
    The selection trace is the sequence of saved records for completed training rounds.
    ``proposal_rounds`` counts every candidate pool drawn. ``completed_rounds`` counts
    rounds that evaluated a selected design and refitted the model. An all-known pool
    counts only as a proposal round. Both counts remain available when the trace is not
    retained. ``stop_reason`` names the rule that stopped the run. ``elapsed_seconds`` is
    the wall-clock time of the whole call, including initialization; it is None only in a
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
    acquisition_function: AcquisitionFunction = gaussian_misclassification_acquisition,
    exploration_factor: float = 0.0,
    allow_repeated_evaluations: bool = False,
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    maximum_no_progress_rounds: int = 1,
    retain_trace: bool = True,
    trace_sink: Callable[[Any], None] | None = None,
) -> ActiveLearningResult:
    """Train by selecting, evaluating, and refitting the largest acquisition score.

    Parameters
    ----------
    model_factory : ModelFactory
        Zero-option factory creating a fresh unfitted surrogate for every fit.
    measure_function : callable
        Vectorized evaluator returning one finite measure row per supplied design;
        vectors are promoted to one output column.
    initial_designs : array_like
        Nonempty finite sample-major (one row per sample) starting design matrix inside
        the bounds.
    lower_bounds, upper_bounds : array_like
        Finite ordered vectors with one entry per design column, passed to the sampling
        function.
    lower_limits, upper_limits : array_like
        Measure limits forwarded to ``acquisition_function``.
    iterations : int
        Nonnegative number of select-evaluate-refit rounds.
    candidate_count : int, default=1000
        Positive number of candidates requested in every round.
    rng : numpy.random.Generator | int | None
        Random source passed to the sampling function; a new default generator
        is created when omitted.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    save_candidate_acquisition : bool, default=False
        Retain every round's complete candidate-score vector when true;
        otherwise iteration records store ``None`` for that field.
    sampling_function : callable, optional
        Function receiving bounds, candidate count, and generator and returning
        an in-bounds sample-major candidate matrix.
    acquisition_function : callable, optional
        Function converting model predictions, measure limits, and the
        exploration factor into one finite score per candidate.
    exploration_factor : float, default=0.0
        Value forwarded unchanged to ``acquisition_function``. The default acquisition
        uses zero to score bounded outputs by negative distance to a response boundary.
        A positive factor adds predictive deviation; positive infinity requests only
        maximum deviation.
    allow_repeated_evaluations : bool, default=False
        Exclude already observed designs, including duplicate initial rows.
        Set True to collect repeated observations of noisy functions.
    initial_evaluation_ledger : ndarray, optional
        Prior evaluation coordinates, without responses. Exclude known rows before
        initialization and return model=None with no_novel_designs when exhausted.
    max_evaluations : int, optional
        Limit new expensive evaluations, including initialization rows. Do not count
        resumed observations. Truncate the final batch to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.
    maximum_no_progress_rounds : int, default=1
        Consecutive all-known candidate pools that stop the run with
        ``no_novel_designs``. A larger value permits retries with new pools.
    retain_trace : bool, default=True
        Store every completed ActiveLearningIteration in the result. Each record
        holds two vectors of the design width and output width. With
        ``save_candidate_acquisition=True`` it also holds ``candidate_count`` scores,
        so the trace stores about ``8 * iterations * candidate_count`` bytes.
    trace_sink : callable, optional
        Receives every completed ActiveLearningIteration as it completes. Set
        ``retain_trace=False`` to stream records without storing them.

    Returns
    -------
    ActiveLearningResult
        Final refitted model, accumulated designs and measures, and one trace
        record per completed round when trace retention is enabled. Each round
        selects the maximum eligible acquisition score. Effective options,
        round counts, and the elapsed wall-clock time ``elapsed_seconds`` remain
        available independently of retained history.

    Raises
    ------
    ValueError
        If designs, limits, callback output batches or initialization controls are invalid.
    TypeError
        If ``retain_trace`` is not bool.

    Notes
    -----
    Predict candidates with the current model and select the largest eligible
    acquisition score. Evaluate that design, append the observed response, and create a
    fresh fitted model. The iteration count, the evaluation budget, the fit budget, and
    the no-progress allowance can each stop the run. ``stop_reason`` names the first
    of them that applies.

    The default acquisition subtracts nearest-boundary distance from exploration-scaled
    predictive deviation, then takes the largest score across outputs. On bounded outputs,
    factor zero favors means nearest a boundary, including means outside the response limits.
    An output without finite limits contributes exploration-scaled deviation. At factor zero,
    its zero score can dominate negative bounded-output scores and produce tied design rankings.
    This score ranks evaluations; it does not give a misclassification probability.

    A model factory creates a fresh model. Acquisition assigns each candidate a score
    for the next evaluation.
    A mapping of options stores option names as keys and their settings as values.
    The trace is the sequence of completed-round records. A trace sink receives each
    record as it completes.
    All-known pools consume proposal rounds and the consecutive no-progress allowance.
    They produce no selected-design record or model fit. A novel selection resets
    the allowance. This preserves the basic trainer's accepted-design trace meaning.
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
        maximum_model_fits=maximum_model_fits,
        allow_repeated_evaluations=allow_repeated_evaluations,
        maximum_no_progress_rounds=maximum_no_progress_rounds,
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
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)

    # Initialize: evaluate the novel initial rows within the evaluation budget and fit.
    x = _eligible_evaluation_rows(x, known, allow_repeated_evaluations)
    x = x[: _initial_evaluation_count(effective, x.shape[0])]
    if not x.shape[0]:
        return ActiveLearningResult(
            None,
            x,
            np.empty((0, 0)),
            (),
            stop_reason=LearningStopReason.NO_NOVEL_DESIGNS,
            effective_options=effective,
            evaluation_ledger=known,
            elapsed_seconds=time.perf_counter() - started,
        )
    y = _evaluate_measure(measure_function, x)
    known = _stable_unique_rows(np.vstack((known, x)))
    model = model_factory().fit(x, y)
    evaluated_rows, fits = x.shape[0], 1

    history = _RoundHistory[ActiveLearningIteration](retain_trace, trace_sink)
    proposal_rounds = 0
    no_progress = 0
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows, fits)
        if budget_stop is not None:
            stop_reason = budget_stop
            break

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

        # Exclude known candidates. An all-known pool is a proposal round without progress.
        if not allow_repeated_evaluations:
            existing = _existing_rows(candidates, known)
            if np.all(existing):
                no_progress += 1
                if no_progress >= maximum_no_progress_rounds:
                    stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
                    break
                continue
            acquisition[existing] = -np.inf
        no_progress = 0

        # Evaluate the largest score, record the round, and refit a fresh model.
        selected_index = int(np.argmax(acquisition))
        selected = candidates[selected_index : selected_index + 1]
        measured = _evaluate_measure(measure_function, selected, y.shape[1])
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
        model = model_factory().fit(x, y)
        evaluated_rows += selected.shape[0]
        fits += 1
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
    """Configuration retained with a Bayesian active-learning result.

    Parameters
    ----------
    iterations : int, default=30
        Nonnegative number of uncertainty-selection rounds.
    number_initial_evaluations : int, default=10
        Positive initial batch size without an initial model.
    measure_choice : str or int, default="performance"
        Response group that the model fits: ``"performance"`` (or ``1``) or
        ``"physical-feasibility"`` (or ``2``).
    initial_region_growth : float, default=0.1
        Nonnegative finite fraction used to grow a supplied initial region.
    batch_size : int, default=10
        Positive number of optimization starts per output and round.
    snapshot_policy : ActiveLearningSnapshotPolicy
        Retention policy for pre-update model state.

    Raises
    ------
    ValueError
        If an integer control has the wrong type or sign, ``initial_region_growth`` is
        negative or not finite, or ``measure_choice`` names no response group.
    TypeError
        If ``snapshot_policy`` is not an :class:`ActiveLearningSnapshotPolicy`.

    Notes
    -----
    Bayesian learning uses a probability model for unknown responses. The saved options
    describe the requested training rounds.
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
        _use_performance(self.measure_choice)


@dataclass(frozen=True, slots=True, eq=False)
class BayesianMeasureSelection(ImmutableArrayRecord):
    """Optimization starts and final selection for one output measure.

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
        Eligible optimized design with the largest deviation. The empty
        ``(0, n_dimensions)`` matrix means every optimized design was already known.
    optimizer_result : AcquisitionOptimizationResult or None
        Optimizer evidence. None when the optimizer returned a plain design matrix.

    Notes
    -----
    Each starting design begins a local search. The largest eligible predicted standard
    deviation selects the new design.
    """

    measure_index: int
    starts: FloatArray
    optimized_designs: FloatArray
    acquisition: FloatArray
    selected_design: FloatArray
    optimizer_result: AcquisitionOptimizationResult | None = None


@dataclass(frozen=True, slots=True, eq=False)
class BayesianUncertaintyIteration(ImmutableArrayRecord):
    """One multi-output Bayesian uncertainty-training iteration.

    Parameters
    ----------
    iteration : int
        One-based round number.
    model_before_update : SurrogateModel or None
        Deep copy of the pre-update model when the snapshot policy keeps it.
    selections : tuple of BayesianMeasureSelection
        One selection per output, in output order.
    evaluated_designs : ndarray of shape (n_evaluated, n_dimensions)
        Proposals evaluated in this round, after novelty filtering and budget
        truncation.
    performance, physical_feasibility : ndarray or None
        Bottom-up response groups of the evaluated designs. None when the mapping did
        not return the group or the round evaluated nothing.
    mapping_metadata : object or None
        Bottom-up mapping metadata of the evaluation.
    model_parameters_before_update : object or None
        Pre-update parameter snapshot when the snapshot policy keeps it.
    skipped_repeated_evaluations : int, default=0
        Distinct proposals that the evaluation ledger already contained and that the
        round skipped. Zero when repeats are allowed.
    repeated_evaluations : int, default=0
        Evaluated designs that the evaluation ledger already contained. Zero when
        repeats are not allowed.

    Notes
    -----
    Bayesian learning uses a probability model for unknown responses. This record stores
    one training round, also a round that evaluated nothing.
    """

    iteration: int
    model_before_update: SurrogateModel | None
    selections: tuple[BayesianMeasureSelection, ...]
    evaluated_designs: FloatArray
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    mapping_metadata: object | None
    model_parameters_before_update: object | None = None
    skipped_repeated_evaluations: int = 0
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class BayesianUncertaintyResult(ImmutableArrayRecord):
    """Final Gaussian-process model and a reproducible training trace.

    Parameters
    ----------
    model : SurrogateModel or None
        Final model. None when initialization found no eligible design.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Training designs retained by the final model.
    measures : ndarray of shape (n_samples, n_outputs)
        Training responses retained by the final model. Shape ``(0, 0)`` when
        initialization found no eligible design.
    initial_designs : ndarray of shape (n_initial, n_dimensions)
        Designs evaluated by initialization. Empty after a resumed model.
    initial_performance, initial_physical_feasibility : ndarray or None
        Response groups of the initial designs. None after a resumed model or when the
        mapping did not return the group.
    design_space : Box
        Proposal domain.
    options : BayesianUncertaintyOptions
        Validated configuration.
    initial_rng_state : mapping
        Random-generator state before the first draw.
    iterations : tuple of BayesianUncertaintyIteration
        Retained round records. Empty when ``retain_trace`` is false.
    evaluated_rows : int, default=0
        New expensive evaluations, including initialization.
    stop_reason : LearningStopReason
        The rule that stopped the run.
    model_fits : int, default=0
        Initial fit and model updates in this run.
    effective_options : LearningRunOptions or None
        Effective shared stop controls and route options.
    completed_rounds : int, default=0
        Rounds that evaluated at least one design and updated the model.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None
        Distinct known coordinates: the supplied ledger, the training designs, and every
        evaluated design.
    final_checkpoint : BayesianUncertaintyIteration or None
        Record of the final round with its pre-update state.
    elapsed_seconds : float or None
        Wall-clock time of the whole call.

    Notes
    -----
    A Gaussian process predicts responses from covariance between observed and queried
    designs. The trace stores training-round records, and the saved generator state
    describes the random source before training. ``completed_rounds`` counts rounds
    that evaluated at least one design and updated the model, also when the trace is not
    retained. A round without a novel proposal keeps its record but does not count.
    ``final_checkpoint`` holds the record of the final round, with its pre-update state,
    when final state retention is enabled. It remains available when iteration history
    is streamed. Metrics-only mode, ``retain_final=False``, or a run without learning
    rounds leaves it None.
    ``stop_reason`` names the rule that stopped the run. ``elapsed_seconds`` is the
    wall-clock time of the whole call, including initialization; it is None only in a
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
    logging_level: int | str | None = "info",
    logger: logging.Logger | None = None,
    rng: np.random.Generator | int | None = None,
    allow_repeated_evaluations: bool = False,
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    maximum_no_progress_rounds: int = 1,
    retain_trace: bool = True,
    trace_sink: Callable[[Any], None] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
) -> BayesianUncertaintyResult:
    """Train one uncertainty-seeking Gaussian-process model for all measures.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluator returning finite performance and/or physical-feasibility measures for
        sample-major (one row per sample) designs.
    design_space : Box
        Inclusive domain for initial samples, optimization starts, and selected
        designs.
    iterations : int, default=30
        Nonnegative number of uncertainty-selection rounds.
    number_initial_evaluations : int, default=10
        Positive initial batch size when ``initial_model`` is omitted.
    measure_choice : str or int, default="performance"
        Select performance/solution measures (``1``) or physical-feasibility
        measures (``2``) from the bottom-up evaluation.
    initial_model : SurrogateModel, optional
        Fitted model used with its retained training data. When supplied, no
        initial designs are sampled or evaluated. Historical observations can lie
        outside the current proposal bounds.
    model_factory : ModelFactory, optional
        Factory used only when an initial model is not supplied.
    model_options : mapping, optional
        Keyword arguments forwarded to ``model_factory``.
    initial_region : Box, optional
        Equal-dimensional region grown and clipped within ``design_space`` for
        initial sampling.
    initial_region_growth : float, default=0.1
        Nonnegative fraction used to grow ``initial_region``.
    batch_size : int, default=10
        Positive number of optimization starts generated separately for each
        output measure and iteration.
    initial_sampling_function, sampling_function : BoxSamplingFunction, optional
        Initial-design and per-output start generators, respectively.
    initial_sampling_options, sampling_options : mapping, optional
        Keyword arguments forwarded to the corresponding sampling function.
    optimizer : UncertaintyOptimizer, optional
        Refines each start batch against one output's predictive standard
        deviation.
    optimizer_options : mapping, optional
        Keyword arguments forwarded to ``optimizer``.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Policy for metrics only, parameters, periodic checkpoints, or full models. The default
        stores metrics without model parameters or full pre-update models.
        ``ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS)`` keeps every pre-update model.
        :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost of each mode.
    logging_level : int, str, or None, default="info"
        Standard logging level, ``"off"``, or ``None``.
    logger : logging.Logger, optional
        Destination logger; defaults to a module-level logger.
    rng : numpy.random.Generator | int | None
        Random source for sampling. A new generator is created when omitted and
        its pre-training state is retained in the result.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    allow_repeated_evaluations : bool, default=False
        Exclude already observed designs, including duplicate initial rows.
        Set True to collect repeated observations of noisy functions.
    initial_evaluation_ledger : ndarray, optional
        Prior evaluation coordinates, independent of retained training rows.
        Historical rows can lie outside the current proposal bounds.
        Three exhausted initial proposals return model=None with no_novel_designs.
    max_evaluations : int, optional
        Limit new expensive evaluations, including initialization rows. Do not count
        resumed observations. Truncate the final batch to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.
    maximum_no_progress_rounds : int, default=1
        Consecutive rounds without a novel proposal that stop the run with
        ``no_novel_designs``.
    retain_trace : bool, default=True
        Store every completed BayesianUncertaintyIteration in the result. Each record
        holds ``batch_size`` starts, optimized designs, and scores for every output,
        about ``8 * n_outputs * batch_size * (2 * n_dimensions + 1)`` bytes, plus the
        evaluated responses and the selected snapshot.
    trace_sink : callable, optional
        Receives every completed BayesianUncertaintyIteration as it completes. Set
        ``retain_trace=False`` to stream records without storing them.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Accept useful finite bounded coordinates after reported nonconvergence,
        or raise. Configuration and callback errors propagate in either mode.

    Returns
    -------
    BayesianUncertaintyResult
        Final updated model, retained training data, initialization outputs,
        reproducibility state, per-output optimization traces, the stop reason, and the
        elapsed wall-clock time. Duplicate proposals are evaluated once unless repeated
        evaluations are enabled.

    Raises
    ------
    ValueError
        If configuration, designs, predictions or mapping outputs are invalid.
    RuntimeError
        If nonconvergence="error" rejects a reported optimizer outcome.
    TypeError
        If ``snapshot_policy`` or ``retain_trace`` has the wrong type.

    Notes
    -----
    One independently optimized design is proposed per model output on every
    iteration. The callables and keyword mappings of this function configure each step.

    Optimize predictive standard deviation separately for each output, then choose
    eligible bounded proposals. Evaluate the selected bottom-up response group and
    update the model with actual observations. Retain round counts even when model
    snapshots or iteration records are omitted. A round is final when the iteration
    count, the evaluation budget, the fit budget, or the no-progress allowance forbids
    the next round. The snapshot policy uses this decision to keep the final
    pre-update state.

    A Gaussian process models unknown responses using covariance between observed and
    queried designs.
    A model factory creates a new model. A mapping stores option names and their values.
    A snapshot is a saved independent copy of model state. A checkpoint saves that state
    at selected rounds.
    The trace is the sequence of completed-round records; a trace sink receives each
    record as it completes.
    """

    started = time.perf_counter()
    if nonconvergence not in {"use_candidate", "error"}:
        raise ValueError("nonconvergence must be use_candidate or error")
    resolved_snapshot_policy = _resolve_snapshot_policy(snapshot_policy)
    options = BayesianUncertaintyOptions(
        iterations,
        number_initial_evaluations,
        measure_choice,
        initial_region_growth,
        batch_size,
        resolved_snapshot_policy,
    )
    progress = ProgressLog(
        logging.getLogger(__name__) if logger is None else logger, _logging_level(logging_level)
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
        maximum_model_fits=maximum_model_fits,
        allow_repeated_evaluations=allow_repeated_evaluations,
        maximum_no_progress_rounds=maximum_no_progress_rounds,
        retain_trace=retain_trace,
        initial_rng_state=initial_rng_state,
        route_options={
            "model_options": model_settings,
            "sampling_options": sampler_settings,
            "optimizer_options": optimizer_settings,
            "snapshot_policy": resolved_snapshot_policy,
        },
    )
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)
    if initial_region is not None:
        if initial_region.dimension != design_space.dimension:
            raise ValueError("initial_region and design_space dimensions must match")
        region = initial_region.grown(design_space, initial_region_growth)
    else:
        region = design_space

    # Initialize: fit a new model to novel initial samples, or resume a fitted model.
    initial_designs = np.empty((0, design_space.dimension), dtype=float)
    initial_evaluation = BottomUpEvaluation(None, None)
    evaluated_rows, fits = 0, 0
    if initial_model is None:
        initial_count = _initial_evaluation_count(effective, number_initial_evaluations)
        progress.report("Performing initial random sampling...")
        initial_designs = _initial_novel_sample(
            initial_sampling_function,
            region,
            initial_count,
            generator,
            initial_sampling_options,
            known,
            allow_repeated_evaluations,
        )
        if not initial_designs.shape[0]:
            return BayesianUncertaintyResult(
                None,
                initial_designs,
                np.empty((0, 0)),
                initial_designs,
                None,
                None,
                design_space,
                options,
                initial_rng_state,
                (),
                stop_reason=LearningStopReason.NO_NOVEL_DESIGNS,
                effective_options=effective,
                evaluation_ledger=known,
                elapsed_seconds=time.perf_counter() - started,
            )
        initial_evaluation = _evaluate_bottom_up(bottom_up_mapping, initial_designs)
        measures = _chosen_measure(initial_evaluation, use_performance)
        model = model_factory(**model_settings).fit(initial_designs, measures)
        designs = initial_designs.copy()
        evaluated_rows, fits = initial_designs.shape[0], 1
    else:
        model = initial_model
        designs, measures = _model_training_data(model)
        if designs.shape[1] != design_space.dimension:
            raise ValueError("initial_model design dimension does not match design_space")
    known = _stable_unique_rows(np.vstack((known, designs)))

    history = _RoundHistory[BayesianUncertaintyIteration](
        retain_trace, trace_sink, resolved_snapshot_policy.retain_final
    )
    no_progress = 0
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows, fits)
        if budget_stop is not None:
            stop_reason = budget_stop
            break
        progress.report("Starting iteration %d...", iteration)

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
                """Select one output column of predictive standard deviation.

                Parameters
                ----------
                candidates : numpy.ndarray
                    Sample-major (one row per sample) designs evaluated by the optimizer.
                index : int, optional
                    Captured zero-based output column for the current selection.
                current_model : SurrogateModel, optional
                    Captured fitted model used for this iteration.
                output_count : int, optional
                    Captured number of model outputs; the prediction must have this width.

                Returns
                -------
                numpy.ndarray
                    Nonnegative predictive standard deviation for ``index`` at every
                    candidate row.

                Raises
                ------
                ValueError
                    If the prediction is misaligned or has no standard deviation.

                Notes
                -----
                The first output index is zero. Greater standard deviation indicates
                more uncertainty under the fitted model. A model that provides
                ``predict_latent`` returns latent uncertainty, which excludes modeled
                observation noise.
                """
                prediction = validate_prediction_batch(
                    _acquisition_prediction(current_model, candidates),
                    candidates.shape[0],
                    output_count,
                )
                if prediction.standard_deviation is None:
                    raise ValueError("Bayesian uncertainty training requires model uncertainty")
                return prediction.standard_deviation[:, index]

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
        no_progress = no_progress + 1 if not proposed.shape[0] else 0
        is_final = _is_final_round(
            effective, iteration, no_progress, evaluated_rows, fits, proposed.shape[0]
        )
        if proposed.shape[0]:
            evaluation = _evaluate_bottom_up(bottom_up_mapping, proposed)
            evaluated_measure = _chosen_measure(evaluation, use_performance)
            known = _stable_unique_rows(np.vstack((known, proposed)))
        else:
            evaluation = BottomUpEvaluation(None, None)
        parameters_before, model_before = _capture_model_snapshot(
            resolved_snapshot_policy, model, iteration, iterations, actual_final=is_final
        )
        if proposed.shape[0]:
            model = model.update(proposed, evaluated_measure)
            evaluated_rows += proposed.shape[0]
            fits += 1
        designs, measures = _model_training_data(model)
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
        progress.report("Done with iteration %d!", iteration)
        if no_progress >= maximum_no_progress_rounds:
            stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
            break

    progress.report("Completed %d rounds; %s", history.completed_rounds, stop_reason)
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
        history.completed_rounds,
        known,
        final_checkpoint=history.final_checkpoint,
        elapsed_seconds=time.perf_counter() - started,
    )
