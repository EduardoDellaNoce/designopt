"""Train regression surrogates by selecting and evaluating new designs.

Use predicted boundary risk or predictive deviation to rank candidates.
Evaluate eligible designs, append observations, and refit the model after each accepted batch.
Sampling, optimization, fitting, and history retention use explicit callback and work controls.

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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, cast

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from designopt.core import BottomUpMapping
from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.acquisition import (
    AcquisitionOptimizationResult,
    accepted_optimizer_designs,
)
from designopt.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    _chosen_measure,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _evaluation_limit,
    _existing_rows,
    _initial_novel_sample,
    _model_training_data,
    _stable_unique_rows,
    _use_performance,
    _validate_box_sample,
    _validated_evaluation_ledger,
)
from designopt.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    SnapshotMode,
    _capture_model_snapshot,
    _resolve_snapshot_policy,
)
from designopt.surrogate.learning_work import (
    CountedPredictionModel,
    LearningBudgetExceededError,
    LearningLedger,
    LearningRunOptions,
    LearningWorkEvidence,
    LearningWorkPolicy,
    effective_work_policy,
)
from designopt.surrogate.logging_options import logging_level as _logging_level
from designopt.surrogate.model_protocols import _real_numeric_array, validate_prediction_batch
from designopt.surrogate.models import (
    GaussianProcessSurrogate,
    Prediction,
    SurrogateModel,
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
        options : object
            Named constructor settings accepted by the model implementation.

        Returns
        -------
        SurrogateModel
            New model ready for fitting. A factory separates construction from fitting.
        """
        ...


def _gaussian_process_model_factory(**options: object) -> SurrogateModel:
    """Build the built-in Gaussian-process default from forwarded options.

    A Gaussian process predicts a response using covariance between observed and queried
    designs.
    The factory creates an unfitted model; keyword options are named constructor
    arguments.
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
        options : object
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

    Parameters
    ----------
    design_space : Box
        Axis-aligned bounds defining every design coordinate.
    number_samples : int
        Positive number of sample rows to generate.
    rng : numpy.random.Generator
        Generator used for all uniform draws.
    **options : object
        Reserved protocol options. This implementation rejects every supplied
        option.

    Returns
    -------
    numpy.ndarray
        Uniform sample matrix with shape
        ``(number_samples, design_space.dimension)``.

    Notes
    -----
    Broadcast bound vectors to the requested sample shape and use the supplied generator
    for uniform draws.

    The bounds form a box with sides parallel to the coordinate axes.
    NumPy broadcasting repeats the bound vectors across rows without requiring caller-
    created copies.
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
        Vectorized function returning one finite scalar per sample-major (one row per sample)
        design.
    design_space : Box
        Bound constraints used for every local optimization.
    starts : numpy.ndarray
        Starting designs with shape ``(n_starts, design_space.dimension)``.
    rng : numpy.random.Generator
        Accepted for the optimizer protocol; this deterministic (reproducible for the same inputs)
        implementation
        does not advance it.
    **options : object
        SciPy ``minimize`` controls ``method``, ``tol``, and nested ``options``.
        Any other key is rejected.

    Returns
    -------
    AcquisitionOptimizationResult
        Finite bounded optimizer coordinates, objective values, actual work, and
        independent convergence status. The caller selects nonconvergence policy.

    Notes
    -----
    Negate acquisition so SciPy minimization maximizes it. Run bounded local
    optimization independently from each start and keep convergence information separate
    from usable coordinates.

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
    optimizer_iterations = 0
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
        optimizer_iterations += int(result.nit)
        status_codes.append(int(result.status))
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
        Bound vectors passed to :meth:`numpy.random.Generator.uniform`. The
        lower-bound length determines the output width.
    number_samples : int
        Positive number of sample rows.
    rng : numpy.random.Generator
        Generator used for the uniform draws.

    Returns
    -------
    numpy.ndarray
        Matrix with shape ``(number_samples, lower_bounds.size)``.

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
        Sample-major means and optional aligned standard deviations.
    lower_limits, upper_limits : numpy.ndarray
        One ordered lower and upper limit per prediction column. Infinite values
        represent absent one-sided limits.
    exploration_factor : float, default=0.0
        Nonnegative multiplier expanding the standard-deviation band. Positive
        infinity selects pure maximum predictive deviation.
    **options : object
        Reserved acquisition options. This implementation rejects every
        supplied option.

    uncertainty_kind : {"response", "latent"}, optional
        Require the prediction metadata to identify this uncertainty quantity.
        Response uncertainty includes observation noise; latent uncertainty
        describes the fitted noise-free function. Missing deviation is an error.
    Returns
    -------
    numpy.ndarray
        One score per prediction row. Larger values indicate a more promising
        limit crossing. Unavailable uncertainty raises ValueError.

    At factor zero, each bounded output scores the negative distance to its nearest boundary.
    This applies on either side. An unbounded output contributes zero and can dominate negative
    scores.
    Positive infinity requests pure uncertainty.

    Notes
    -----
    For a finite exploration factor k, each output score is ``k*sigma - d``.
    Here sigma is its predictive standard deviation. Distance d is the absolute distance
    from its predicted mean to the nearest finite response boundary.
    If an output has no finite boundary, its score is ``k*sigma``.
    Return the largest output score for each design. With k equal to positive infinity,
    return the largest predictive standard deviation instead.

    Increasing k expands the uncertainty band around the mean.
    For a bounded output, a positive margin means this band reaches across the nearest boundary.
    The margin sign does not indicate whether the mean satisfies the response limits.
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
    mean = prediction.mean
    deviation = prediction.standard_deviation
    lower = _real_numeric_array(lower_limits, "lower_limits").reshape(-1)
    upper = _real_numeric_array(upper_limits, "upper_limits").reshape(-1)
    if lower.shape != (mean.shape[1],) or upper.shape != lower.shape:
        raise ValueError("limits must contain one value per predicted measure")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
        raise ValueError("lower limits must not exceed upper limits")
    if exploration_factor < 0 or np.isnan(exploration_factor):
        raise ValueError("exploration_factor must be nonnegative or positive infinity")
    if deviation is None:
        raise ValueError("Gaussian acquisition requires prediction uncertainty")
    if uncertainty_kind is not None and uncertainty_kind != prediction.uncertainty_kind:
        raise ValueError("uncertainty_kind must match the prediction's named uncertainty")
    if exploration_factor == np.inf:
        return np.max(deviation, axis=1)
    if not np.isfinite(exploration_factor) or exploration_factor < 0:
        raise ValueError("exploration_factor must be nonnegative or positive infinity")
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
        Sample-major (one row per sample) surrogate prediction being transformed or scored.
    lower_limits : FloatArray
        One lower limit per predicted measure.
    upper_limits : FloatArray
        One upper limit per predicted measure.

    uncertainty_kind : {"response", "latent"}, optional
        Require this named uncertainty quantity in the prediction metadata.
        Missing deviation is an error.
    Returns
    -------
    numpy.ndarray
        Probability that Gaussian responses reverse the design's mean-based
        inside-or-outside classification. Assume independent output responses.
        If uncertainty is unavailable, raise ValueError.

    Notes
    -----
    Classify the design as inside only when every output mean satisfies its limits.
    For an inside mean prediction, return the probability of any output violation.
    For an outside mean prediction, return the probability that every output is inside.
    Combine output probabilities under the independent-Gaussian assumption.
    Stable tail and complement formulas preserve small representable probabilities.

    Misclassification means the uncertain response can have a different inside-or-
    outside label from its predicted mean.
    The Gaussian assumption models each uncertain response with a normal distribution.
    Multiplying output probabilities requires the stated independence assumption.
    """

    mean = prediction.mean
    deviation = prediction.standard_deviation
    lower = _real_numeric_array(lower_limits, "lower_limits").reshape(-1)
    upper = _real_numeric_array(upper_limits, "upper_limits").reshape(-1)
    if lower.shape != (mean.shape[1],) or upper.shape != lower.shape:
        raise ValueError("limits must contain one value per predicted measure")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
        raise ValueError("lower limits must not exceed upper limits")
    if deviation is None:
        raise ValueError("Gaussian acquisition requires prediction uncertainty")
    if uncertainty_kind is not None and uncertainty_kind != prediction.uncertainty_kind:
        raise ValueError("uncertainty_kind must match the prediction's named uncertainty")
    safe_deviation = np.maximum(deviation, np.finfo(float).tiny)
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

    The selection trace is the sequence of saved records for completed training rounds.
    """

    model: SurrogateModel | None
    design_samples: FloatArray
    measures: FloatArray
    iterations: tuple[ActiveLearningIteration, ...]
    evaluated_rows: int = 0
    stop_reason: str = "iterations_completed"
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    work: LearningWorkEvidence = field(default_factory=LearningWorkEvidence)
    evaluation_ledger: FloatArray | None = None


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
    rng: np.random.Generator | None = None,
    save_candidate_acquisition: bool = False,
    sampling_function: SamplingFunction = uniform_box_sampler,
    acquisition_function: AcquisitionFunction = gaussian_misclassification_acquisition,
    exploration_factor: float = 0.0,
    allow_repeated_evaluations: bool = False,
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    work_policy: LearningWorkPolicy | None = None,
    trace_sink: Callable[[Any], None] | None = None,
) -> ActiveLearningResult:
    """Train by selecting, evaluating, and refitting the largest acquisition score.

    Parameters
    ----------
    model_factory : ModelFactory
        Zero-option factory creating a fresh unfitted surrogate for every fit.
    measure_function : callable
        Vectorized evaluator returning one finite measure row per
        supplied design; vectors are promoted to one output column.
    initial_designs : array_like
        Nonempty sample-major (one row per sample) starting design matrix.
    lower_bounds, upper_bounds : array_like
        Ordered vectors with one entry per design column, passed to the sampling
        function.
    lower_limits, upper_limits : array_like
        Measure limits forwarded to ``acquisition_function``.
    iterations : int
        Nonnegative number of select-evaluate-refit rounds.
    candidate_count : int, default=1000
        Positive number of candidates requested in every round.
    rng : numpy.random.Generator, optional
        Random source passed to the sampling function; a new default generator
        is created when omitted.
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
        uses zero to score bounded outputs by negative distance to a response boundary. A positive
        factor
        adds predictive deviation; positive infinity requests only maximum deviation.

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
    resource_policy : ResourceBudgetPolicy, optional
        Limit known candidate counts and estimated arrays. If explicitly supplied,
        also limit expensive evaluations. Exclude custom implementation workspace.
    work_policy : LearningWorkPolicy, optional
        Operation-wide predictor/round/training/trace limits and no-progress
        stopping. Omission uses default controls and a resource-derived byte cap.
    trace_sink : callable, optional
        Receives every completed ActiveLearningIteration. Set retain_trace=False
        in work_policy to stream without retaining iteration records.

    Returns
    -------
    ActiveLearningResult
        Final refitted model, accumulated designs and measures, and one trace
        record per completed round when trace retention is enabled. Each round
        selects the maximum eligible acquisition score. Effective options and
        work counts remain available independently of retained history.

    Raises
    ------
    ValueError
        If designs, limits, callback output batches or initialization controls are invalid.
    OverflowError
        If a declared allocation, retained-training or evidence cap is exceeded.

    Notes
    -----
    Predict candidates with the current model and select the largest eligible
    acquisition score. Evaluate that design, append the observed response, and create a
    fresh fitted model. Work limits can stop proposals, fits, predictions, or evaluation
    rows independently.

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
    for name, value, minimum in (
        ("iterations", iterations, 0),
        ("candidate_count", candidate_count, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            qualifier = "nonnegative" if minimum == 0 else "positive"
            raise ValueError(f"{name} must be a {qualifier} integer")
    policy = resource_policy or ResourceBudgetPolicy()
    ledger = LearningLedger(effective_work_policy(work_policy, policy))
    policy.require_at_most(candidate_count, "maximum_samples", "active-learning candidate pool")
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
    known = _validated_evaluation_ledger(initial_evaluation_ledger, Box(lower, upper))
    policy.estimate_allocation(
        candidate_count, 4 * x.shape[1] + 8, operation="active-learning candidates"
    )
    limit = _evaluation_limit(max_evaluations)
    if resource_policy is not None:
        limit = min(limit, policy.maximum_evaluations)
    fit_limit = _evaluation_limit(maximum_model_fits, name="maximum_model_fits")
    x = _eligible_evaluation_rows(x, known, allow_repeated_evaluations)
    if np.isfinite(limit):
        x = x[: int(limit)]
    policy.require_at_most(x.shape[0], "maximum_samples", "initial training")
    policy.estimate_allocation(x.shape[0], x.shape[1], copies=3, operation="initial designs")
    ledger.require_training(x.shape[0])
    if fit_limit == 0 or limit == 0:
        raise ValueError("initialization requires an evaluation and model fit")
    generator = rng if rng is not None else np.random.default_rng()
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    if not x.shape[0]:
        effective = LearningRunOptions(
            iterations,
            candidate_count,
            None if np.isinf(limit) else int(limit),
            None if np.isinf(fit_limit) else int(fit_limit),
            allow_repeated_evaluations,
            policy,
            ledger.policy,
            initial_rng_state,
        )
        return ActiveLearningResult(
            None,
            x,
            np.empty((0, 0)),
            (),
            stop_reason="no_novel_designs",
            effective_options=effective,
            work=ledger.evidence(),
            evaluation_ledger=known,
        )
    y = _real_numeric_array(measure_function(x), name="measure_function")
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or y.shape[0] != x.shape[0] or np.any(~np.isfinite(y)):
        raise ValueError("measure_function returned an invalid number of rows")
    known = _stable_unique_rows(np.vstack((known, x)))
    policy.estimate_allocation(
        candidate_count,
        x.shape[1] + y.shape[1] + 2,
        copies=3,
        operation="active-learning candidates",
    )
    ledger.require_retention(
        iterations * (candidate_count if save_candidate_acquisition else 0) * 8
    )
    records: list[ActiveLearningIteration] = []
    model = model_factory().fit(x, y)
    ledger.fit_completed(model)
    evaluated_rows, fits = x.shape[0], 1
    stop_reason = "iterations_completed"
    no_progress = 0
    for iteration in range(1, iterations + 1):
        if evaluated_rows >= limit:
            stop_reason = "evaluation_budget"
            break
        if fits >= fit_limit:
            stop_reason = "fit_budget"
            break
        if not ledger.begin_round():
            stop_reason = "proposal_round_budget"
            break
        candidates = _real_numeric_array(
            sampling_function(lower, upper, candidate_count, generator), name="sampling designs"
        )
        if (
            candidates.ndim != 2
            or candidates.shape[1] != x.shape[1]
            or candidates.shape[0] == 0
            or np.any(~np.isfinite(candidates))
            or np.any(candidates < lower)
            or np.any(candidates > upper)
        ):
            raise ValueError("sampling_function returned invalid or out-of-bounds candidates")
        if candidates.ndim == 2:
            policy.require_at_most(
                candidates.shape[0], "maximum_samples", "returned candidate pool"
            )
            policy.estimate_allocation(
                candidates.shape[0],
                x.shape[1] + y.shape[1] + 2,
                copies=3,
                operation="returned candidates",
            )
        try:
            acquisition = (
                _real_numeric_array(
                    acquisition_function(
                        CountedPredictionModel(model, ledger).predict(candidates),
                        lower_limits,
                        upper_limits,
                        exploration_factor,
                    ),
                    "acquisition_function",
                )
                .reshape(-1)
                .copy()
            )
        except LearningBudgetExceededError:
            stop_reason = "predictor_row_budget"
            break
        if acquisition.shape != (candidates.shape[0],) or np.any(~np.isfinite(acquisition)):
            raise ValueError("acquisition_function returned invalid scores")
        if not allow_repeated_evaluations:
            existing = _existing_rows(candidates, known)
            if np.all(existing):
                no_progress += 1
                if no_progress >= ledger.policy.maximum_no_progress_rounds:
                    stop_reason = "no_novel_designs"
                    break
                continue
            acquisition[existing] = -np.inf
        no_progress = 0
        selected_index = int(np.argmax(acquisition))
        selected = candidates[selected_index : selected_index + 1]
        ledger.require_training(x.shape[0] + selected.shape[0])
        measured = _real_numeric_array(measure_function(selected), name="measure_function")
        if measured.ndim == 1:
            measured = measured[:, None]
        if measured.shape != (1, y.shape[1]) or np.any(~np.isfinite(measured)):
            raise ValueError("measure_function returned an invalid selected measure")
        record = ActiveLearningIteration(
            iteration=iteration,
            selected_design=selected[0],
            selected_measure=measured[0],
            acquisition=float(acquisition[selected_index]),
            candidate_acquisition=acquisition if save_candidate_acquisition else None,
            repeated_evaluations=int(np.count_nonzero(_existing_rows(selected, known))),
        )
        ledger.completed_rounds += 1
        if ledger.policy.retain_trace:
            ledger.retain(record)
            records.append(record)
        if trace_sink is not None:
            trace_sink(record)
        x = np.vstack((x, selected))
        known = _stable_unique_rows(np.vstack((known, selected)))
        y = np.vstack((y, measured))
        model = model_factory().fit(x, y)
        ledger.fit_completed(model)
        evaluated_rows += selected.shape[0]
        fits += 1
    effective = LearningRunOptions(
        iterations,
        candidate_count,
        None if np.isinf(limit) else int(limit),
        None if np.isinf(fit_limit) else int(fit_limit),
        allow_repeated_evaluations,
        policy,
        ledger.policy,
        initial_rng_state,
    )
    return ActiveLearningResult(
        model,
        x,
        y,
        tuple(records),
        evaluated_rows,
        stop_reason,
        fits,
        effective,
        ledger.evidence(),
        known,
    )


@dataclass(frozen=True, slots=True)
class BayesianUncertaintyOptions:
    """Configuration retained with a Bayesian active-learning result.

    Bayesian learning uses a probability model for unknown responses. The saved options
    describe the requested training rounds.
    """

    iterations: int = 30
    number_initial_evaluations: int = 10
    measure_choice: str | int = "performance"
    initial_region_growth: float = 0.1
    batch_size: int = 10
    save_models: bool = False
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
        policy = _resolve_snapshot_policy(self.save_models, self.snapshot_policy)
        object.__setattr__(self, "save_models", policy.mode is SnapshotMode.FULL_MODELS)
        object.__setattr__(self, "snapshot_policy", policy)
        _use_performance(self.measure_choice)


@dataclass(frozen=True, slots=True, eq=False)
class BayesianMeasureSelection(ImmutableArrayRecord):
    """Optimization starts and final selection for one output measure.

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

    Bayesian learning uses a probability model for unknown responses. This record stores
    one completed training round.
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

    A Gaussian process predicts responses from covariance between observed and queried
    designs.
    The trace stores training-round records, and the saved generator state describes the
    random source before training.
    final_checkpoint holds the actual final pre-update record when final state
    retention is enabled. It remains available when iteration history is streamed.
    Metrics-only mode and retain_final=False leave it unavailable. A predictor
    budget can discover finality after the last live event; that event is not replayed.
    It is also None when no learning round completes.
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
    stop_reason: str = "iterations_completed"
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    work: LearningWorkEvidence = field(default_factory=LearningWorkEvidence)
    evaluation_ledger: FloatArray | None = None
    final_checkpoint: BayesianUncertaintyIteration | None = None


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
    save_models: bool = False,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    logging_level: int | str | None = "info",
    logger: logging.Logger | None = None,
    rng: np.random.Generator | None = None,
    allow_repeated_evaluations: bool = False,
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    work_policy: LearningWorkPolicy | None = None,
    trace_sink: Callable[[Any], None] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
) -> BayesianUncertaintyResult:
    """Train one uncertainty-seeking Gaussian-process model for all measures.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluator returning performance and/or physical-feasibility measures for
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
    save_models : bool, default=False
        Request full-model snapshots on every iteration. If true,
        it takes precedence over ``snapshot_policy``.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Policy for metrics only, parameters, periodic checkpoints, or full models. The default
        stores metrics without model parameters or full pre-update models.
    logging_level : int, str, or None, default="info"
        Standard logging level, ``"off"``, or ``None``.
    logger : logging.Logger, optional
        Destination logger; defaults to a module-level logger.
    rng : numpy.random.Generator, optional
        Random source for sampling. A new generator is created when omitted and
        its pre-training state is retained in the result.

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
    resource_policy : ResourceBudgetPolicy, optional
        Limit known candidate counts and estimated arrays. If explicitly supplied,
        also limit expensive evaluations. Exclude custom implementation workspace.
    work_policy : LearningWorkPolicy, optional
        Operation-wide predictor/round/training/trace limits and no-progress
        stopping. Optimizer calls are charged to the same predictor-row cap.
    trace_sink : callable, optional
        Receives every completed BayesianUncertaintyIteration. Set retain_trace=False
        in work_policy to stream without retaining iteration records.
        Finality discovered on the next proposal does not replay a live event.
        Retrieve the actual final pre-update state from result.final_checkpoint.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Accept useful finite bounded coordinates after reported nonconvergence,
        or raise. Configuration and callback errors propagate in either mode.

    Returns
    -------
    BayesianUncertaintyResult
        Final updated model, retained training data, initialization outputs,
        reproducibility state, and per-output optimization traces. Duplicate
        proposals are evaluated once unless repeated evaluations are enabled.

    Raises
    ------
    ValueError
        If configuration, designs, predictions or mapping outputs are invalid.
    OverflowError
        If allocation, retained-training or evidence caps are exceeded.
    RuntimeError
        If nonconvergence="error" rejects a reported optimizer outcome.

    One independently optimized design is proposed per model output on every
    iteration. Callbacks and options are built-in Python callables and keyword
    mappings.

    Notes
    -----
    Optimize predictive standard deviation separately for each output, then choose
    eligible bounded proposals. Evaluate the selected bottom-up response group and
    update the model with actual observations. Retain work information even when model
    snapshots or iteration records are omitted.

    A Gaussian process models unknown responses using covariance between observed and
    queried designs.
    A model factory creates a new model. A mapping stores option names and their values.
    A snapshot is a saved independent copy of model state. A checkpoint saves that state
    at selected rounds.
    The trace is the sequence of completed-round records; a trace sink receives each
    record as it completes.
    """

    if nonconvergence not in {"use_candidate", "error"}:
        raise ValueError("nonconvergence must be use_candidate or error")
    no_progress = 0
    resolved_snapshot_policy = _resolve_snapshot_policy(save_models, snapshot_policy)
    options = BayesianUncertaintyOptions(
        iterations,
        number_initial_evaluations,
        measure_choice,
        initial_region_growth,
        batch_size,
        resolved_snapshot_policy.mode is SnapshotMode.FULL_MODELS,
        resolved_snapshot_policy,
    )
    level = _logging_level(logging_level)
    output_logger = logging.getLogger(__name__) if logger is None else logger
    generator = np.random.default_rng() if rng is None else rng
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    use_performance = _use_performance(measure_choice)
    limit = _evaluation_limit(max_evaluations)
    resource = resource_policy or ResourceBudgetPolicy()
    ledger = LearningLedger(effective_work_policy(work_policy, resource))
    if resource_policy is not None:
        limit = min(limit, resource.maximum_evaluations)
    resource.require_at_most(batch_size, "maximum_samples", "Bayesian starts")
    resource.estimate_allocation(
        batch_size, design_space.dimension + 2, copies=3, operation="Bayesian starts"
    )
    fit_limit = _evaluation_limit(maximum_model_fits, name="maximum_model_fits")
    evaluated_rows, fits = 0, 0
    stop_reason = "iterations_completed"
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)
    effective = LearningRunOptions(
        iterations,
        batch_size,
        None if np.isinf(limit) else int(limit),
        None if np.isinf(fit_limit) else int(fit_limit),
        allow_repeated_evaluations,
        resource,
        ledger.policy,
        initial_rng_state,
        {
            "model_options": dict(model_options or {}),
            "sampling_options": dict(sampling_options or {}),
            "optimizer_options": dict(optimizer_options or {}),
            "snapshot_policy": resolved_snapshot_policy,
        },
    )
    if initial_region is not None:
        if initial_region.dimension != design_space.dimension:
            raise ValueError("initial_region and design_space dimensions must match")
        region = initial_region.grown(design_space, initial_region_growth)
    else:
        region = design_space

    initial_designs = np.empty((0, design_space.dimension), dtype=float)
    initial_evaluation = BottomUpEvaluation(None, None)
    if initial_model is None:
        initial_count = min(number_initial_evaluations, limit)
        resource.require_at_most(int(initial_count), "maximum_samples", "Bayesian initialization")
        resource.estimate_allocation(
            int(initial_count),
            design_space.dimension,
            copies=3,
            operation="Bayesian initialization",
        )
        ledger.require_training(int(initial_count))
        if initial_count == 0 or fit_limit == 0:
            raise ValueError("initialization requires an evaluation and model fit")
        if level is not None:
            output_logger.log(level, "Performing initial random sampling...")
        initial_designs = _initial_novel_sample(
            initial_sampling_function,
            region,
            int(initial_count),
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
                stop_reason="no_novel_designs",
                effective_options=effective,
                work=ledger.evidence(),
                evaluation_ledger=known,
            )
        initial_evaluation = _evaluate_bottom_up(bottom_up_mapping, initial_designs)
        measures = _chosen_measure(initial_evaluation, use_performance)
        model = model_factory(**dict(model_options or {})).fit(initial_designs, measures)
        designs = initial_designs.copy()
        evaluated_rows, fits = initial_designs.shape[0], 1
        ledger.fit_completed(model)
    else:
        model = initial_model
        designs, measures = _model_training_data(model)
        if designs.shape[1] != design_space.dimension:
            raise ValueError("initial_model design dimension does not match design_space")
    known = _stable_unique_rows(np.vstack((known, designs)))

    ledger.require_training(designs.shape[0])
    ledger.preflight_history(
        model,
        iterations,
        measures.shape[1] * batch_size * (2 * design_space.dimension + 1) * 8,
        measures.shape[1],
        resolved_snapshot_policy,
    )
    records: list[BayesianUncertaintyIteration] = []
    pending_checkpoint: BayesianUncertaintyIteration | None = None
    pending_charged = False
    pending_final_needed = (
        resolved_snapshot_policy.retain_final
        and resolved_snapshot_policy.mode in {SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS}
        and ledger.policy.maximum_predictor_rows is not None
    )
    for iteration in range(1, iterations + 1):
        if evaluated_rows >= limit:
            stop_reason = "evaluation_budget"
            break
        if fits >= fit_limit:
            stop_reason = "fit_budget"
            break
        if not ledger.begin_round():
            stop_reason = "proposal_round_budget"
            break
        if level is not None:
            output_logger.log(level, "Starting iteration %d...", iteration)
        selections: list[BayesianMeasureSelection] = []
        proposals: list[FloatArray] = []
        try:
            for measure_index in range(measures.shape[1]):
                starts = _validate_box_sample(
                    sampling_function(
                        design_space,
                        batch_size,
                        generator,
                        **dict(sampling_options or {}),
                    ),
                    design_space,
                    expected_rows=batch_size,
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

                    Returns
                    -------
                    numpy.ndarray
                        Predictive standard deviation for ``index`` at every
                        candidate row.

                    Notes
                    -----
                    The first output index is zero. Greater standard deviation indicates
                    more uncertainty under the fitted model.
                    """
                    prediction = validate_prediction_batch(
                        CountedPredictionModel(current_model, ledger).predict(candidates),
                        candidates.shape[0],
                        output_count,
                    )
                    if prediction.standard_deviation is None:
                        raise ValueError("Bayesian uncertainty training requires model uncertainty")
                    return prediction.standard_deviation[:, index]

                optimizer_result = optimizer(
                    acquisition, design_space, starts, generator, **dict(optimizer_options or {})
                )
                optimized = accepted_optimizer_designs(
                    optimizer_result, design_space, nonconvergence=nonconvergence
                )
                if optimized.shape[0] != batch_size:
                    raise ValueError("optimizer designs must match batch_size")
                acquisition_values = _real_numeric_array(
                    acquisition(optimized), "acquisition"
                ).reshape(-1)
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
                    selected_design = optimized[selected_index].copy()
                    proposals.append(selected_design)
                else:
                    selected_design = np.empty((0, design_space.dimension))
                selections.append(
                    BayesianMeasureSelection(
                        measure_index,
                        starts.copy(),
                        optimized.copy(),
                        acquisition_values.copy(),
                        selected_design,
                        optimizer_result
                        if isinstance(optimizer_result, AcquisitionOptimizationResult)
                        else None,
                    )
                )
        except LearningBudgetExceededError:
            stop_reason = "predictor_row_budget"
            break
        proposed = np.vstack(proposals) if proposals else np.empty((0, design_space.dimension))
        if not allow_repeated_evaluations:
            proposed = _stable_unique_rows(proposed)
        existing = _existing_rows(proposed, known)
        repeated = int(np.count_nonzero(existing))
        if not allow_repeated_evaluations:
            proposed = proposed[~existing]
        proposed = proposed[: int(limit - evaluated_rows)] if np.isfinite(limit) else proposed
        ledger.require_training(designs.shape[0] + proposed.shape[0])
        no_progress = no_progress + 1 if not proposed.shape[0] else 0
        actual_final = (
            evaluated_rows + proposed.shape[0] >= limit
            or fits + int(bool(proposed.shape[0])) >= fit_limit
            or no_progress >= ledger.policy.maximum_no_progress_rounds
            or iteration == iterations
            or ledger.proposal_rounds == ledger.policy.maximum_proposal_rounds
            or (
                ledger.policy.maximum_predictor_rows is not None
                and ledger.requested_predictor_rows + batch_size * measures.shape[1]
                > ledger.policy.maximum_predictor_rows
            )
        )
        if proposed.shape[0]:
            evaluation = _evaluate_bottom_up(bottom_up_mapping, proposed)
            evaluated_measure = _chosen_measure(evaluation, use_performance)
            known = _stable_unique_rows(np.vstack((known, proposed)))
        else:
            evaluation = BottomUpEvaluation(None, None)
            evaluated_measure = np.empty((0, measures.shape[1]))
        model_parameters_before, model_before = _capture_model_snapshot(
            resolved_snapshot_policy,
            model,
            iteration,
            iterations,
            actual_final=actual_final or pending_final_needed,
        )
        if proposed.shape[0]:
            model = model.update(proposed, evaluated_measure)
            evaluated_rows += proposed.shape[0]
            fits += 1
            ledger.fit_completed(model)
        designs, measures = _model_training_data(model)
        record = BayesianUncertaintyIteration(
            iteration,
            model_before,
            tuple(selections),
            proposed.copy(),
            evaluation.performance,
            evaluation.physical_feasibility,
            evaluation.metadata,
            model_parameters_before,
            0 if allow_repeated_evaluations else repeated,
            repeated if allow_repeated_evaluations else 0,
        )
        emitted = record
        if not resolved_snapshot_policy.retains_iteration(
            iteration, iterations, actual_final=actual_final
        ) and (model_before is not None or model_parameters_before is not None):
            emitted = replace(record, model_before_update=None, model_parameters_before_update=None)
        if pending_charged:
            ledger.replace_retained(pending_checkpoint, None)
        pending_checkpoint, pending_charged = None, False
        ledger.completed_rounds += 1
        if ledger.policy.retain_trace:
            ledger.retain(emitted)
            records.append(emitted)
        if resolved_snapshot_policy.retain_final and (
            model_before is not None or model_parameters_before is not None
        ):
            pending_checkpoint = record
            if not ledger.policy.retain_trace or record is not emitted:
                ledger.retain(record)
                pending_charged = True
        if trace_sink is not None:
            trace_sink(emitted)
        if level is not None:
            output_logger.log(level, "Done with iteration %d!", iteration)
        if no_progress >= ledger.policy.maximum_no_progress_rounds:
            stop_reason = "no_novel_designs"
            break

    if (
        pending_checkpoint is not None
        and ledger.policy.retain_trace
        and records
        and records[-1] is not pending_checkpoint
    ):
        if pending_charged:
            ledger.replace_retained(pending_checkpoint, None)
        ledger.replace_retained(records[-1], pending_checkpoint)
        records[-1] = pending_checkpoint
    if level is not None:
        output_logger.log(level, "Completed %d rounds; %s", ledger.completed_rounds, stop_reason)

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
        tuple(records),
        evaluated_rows,
        stop_reason,
        fits,
        LearningRunOptions(
            iterations,
            batch_size,
            None if np.isinf(limit) else int(limit),
            None if np.isinf(fit_limit) else int(fit_limit),
            allow_repeated_evaluations,
            resource,
            ledger.policy,
            initial_rng_state,
            {
                "model_options": dict(model_options or {}),
                "sampling_options": dict(sampling_options or {}),
                "optimizer_options": dict(optimizer_options or {}),
                "snapshot_policy": resolved_snapshot_policy,
            },
        ),
        ledger.evidence(),
        known,
        final_checkpoint=pending_checkpoint,
    )
