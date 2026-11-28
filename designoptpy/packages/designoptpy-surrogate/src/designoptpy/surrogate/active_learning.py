# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Train regression surrogates by selecting and evaluating new designs.

The trainers use predicted boundary risk or predictive deviation to rank candidates.
They evaluate eligible designs, append observations, and refit the model after each
accepted batch.
Sampling, optimization, fitting, and history retention use explicit callbacks and budgets.

A surrogate is a fitted approximation of an expensive response calculation.
Choosing new observations from current predictions is active learning. This directs
expensive evaluations toward uncertain designs instead of fixing all training inputs
in advance.
An acquisition score ranks designs for the next evaluation; larger scores receive
priority here.
A callback is a function supplied by the caller and called during training.

The Bayesian uncertainty trainer keeps the optimizer evidence of every measure in every round
record, also in a final round without a novel design: ``optimizer_result.trials`` of each
:class:`BayesianMeasureSelection` holds the evidence of every start. It is ``None`` for an
optimizer that returned coordinates only or no per-start records.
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
            can reach different local maxima of the acquisition score. A custom optimizer
            may fill ``trials`` with one single-design record per start, in start order,
            so the round record keeps the evidence of each start.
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
    The function broadcasts bound vectors to the requested sample shape and uses the
    supplied generator for uniform draws.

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

    DesignOptRs uses a native algorithm in this role: bounded coordinate pattern search,
    ``optimize_acquisition`` of ``designopt-surrogate``, the default search of its
    ``BayesianUncertaintyStrategy``.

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
        SciPy ``minimize`` controls ``method`` (default ``"L-BFGS-B"``), ``tol``, and
        nested ``options``, and the Boolean ``batched_gradient`` (default False). With
        ``batched_gradient=True``, one acquisition call gives each forward-difference
        gradient (see Notes); the method must then be L-BFGS-B or SLSQP. Any other key
        is rejected.

    Returns
    -------
    AcquisitionOptimizationResult
        Finite bounded optimizer coordinates, objective values, actual work, and
        independent convergence status. The caller selects nonconvergence policy.
        ``optimizer_iterations`` is None when any start reports no iteration count, and
        ``status_codes`` omits starts that report no status. SciPy reports neither on a
        fixed box, whose lower and upper bounds are equal. ``trials`` holds one record per
        start, in start order: its endpoint and objective, its own convergence flag and
        token, the acquisition rows of that start, its iteration count (``None`` when SciPy
        reports none), and its status code (an empty tuple without one). The trial rows sum
        to ``predictor_rows``, and the concatenated trial codes equal ``status_codes``.

    Raises
    ------
    TypeError
        If an option other than ``method``, ``tol``, ``options``, or
        ``batched_gradient`` is supplied. If ``options`` is not a mapping. If ``tol`` is
        not numeric. If ``batched_gradient`` is not Boolean.
    ValueError
        If ``starts`` leaves the box. If the acquisition returns a non-finite value. If
        the optimizer returns non-finite or out-of-box designs. If ``batched_gradient``
        is True with a method other than L-BFGS-B or SLSQP, or with an ``eps`` step that
        does not fit the design dimension.

    Notes
    -----
    The function negates the acquisition so that SciPy minimization maximizes it. It
    runs bounded local optimization independently from each start and keeps convergence
    information separate from usable coordinates.
    On a fixed box SciPy skips the optimization and returns the start. A missing count
    is reported as unavailable, not as zero and not as a failure.

    Each start runs one plain bounded local solve. No feasibility repair runs before it,
    and no best-feasible point replaces its endpoint. The convergence flag, status, and
    work counts therefore describe the returned design; a replacement point would carry
    the evidence of another point. Several independent starts keep the search robust.

    Acquisition is the score used to rank proposed designs. A vectorized function
    accepts several designs in one call.
    Convergence means the optimizer met its numerical convergence criteria. An iteration
    limit alone does not establish convergence. A finite bounded result can remain useful
    without convergence.

    Without a gradient function, SciPy estimates each gradient by a forward difference: it
    calls the objective once at the point and once per moved coordinate, each time on one
    row. Every call pays the fixed cost of one model prediction (input checks, prediction
    records, and for a Gaussian process the standardization of the training rows). With
    ``batched_gradient=True``, the optimizer builds the point and its moved rows with
    SciPy's step rule (the absolute step ``eps`` of the method and the same bound
    handling) and predicts all of them in one acquisition call. Here ``n_free`` counts
    the coordinates with unequal bounds. L-BFGS-B asks for the value and the gradient
    together at every point, so it receives both from that call (``jac=True``): the model
    calls per gradient fall from ``1 + n_free`` to one, and the rows stay the same. SLSQP
    also asks for values alone in its line search. These requests keep the one-row
    objective, and each gradient request is one call of ``1 + n_free`` rows, one row
    more than SciPy's difference, which reuses the value at the point.
    ``predictor_rows`` counts every predicted row. ``optimizer_iterations``,
    ``status_codes``, and ``converged`` still come from SciPy.

    The batched gradient is off by default because it can change results in the last
    digits. A prediction of several rows can round differently from a prediction of one
    row, and the difference quotient amplifies that rounding. The iterates, the returned
    designs, the iteration counts, and a marginal convergence flag can therefore differ.
    For an acquisition whose batched values equal its one-row values bit for bit, L-BFGS-B
    gives the same result as without the option. SLSQP keeps a fixed coordinate in the
    problem with derivative zero, while SciPy's own difference removes it, so its iterates
    can then differ within the solver tolerance. With L-BFGS-B, SciPy counts one function
    evaluation per batched call instead of one per row, so its limit ``maxfun`` then
    counts calls.

    In a measurement with a fitted Gaussian process and 10 starts (L-BFGS-B), the option
    reduced the time of one call from 0.17 s to 0.07 s (40 training rows, 3 design
    variables) and from 0.66 s to 0.14 s (80 training rows, 6 design variables).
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

        def objective_and_gradient(point: FloatArray) -> tuple[float, FloatArray]:
            """Negate the acquisition and its forward-difference gradient in one call.

            Parameters
            ----------
            point : numpy.ndarray
                One design vector supplied by the local optimizer.

            Returns
            -------
            value : float
                Negative finite acquisition value for ``point``.
            gradient : numpy.ndarray
                Forward-difference gradient of the negative acquisition, with shape
                ``(design_space.dimension,)``. A fixed coordinate has derivative zero.

            Raises
            ------
            ValueError
                If the acquisition does not return one finite value per row.

            Notes
            -----
            The rows and the steps follow SciPy's forward-difference rule; see
            ``_forward_difference_rows``.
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
    """Validate the inputs that the Gaussian limit score needs.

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


def gaussian_straddle_acquisition(
    prediction: Prediction,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
    exploration_factor: float = 0.0,
    *,
    uncertainty_kind: object = None,
    **options: object,
) -> FloatArray:
    """Return the largest Gaussian straddle score near a response limit.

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
        If the prediction has no standard deviation or names another uncertainty kind.
        If the limits are misaligned, NaN, or reversed. If ``exploration_factor`` is
        negative or NaN.

    Notes
    -----
    At factor zero, each bounded output scores the negative distance to its nearest
    boundary, on either side. An unbounded output contributes zero and can dominate
    negative scores. Positive infinity requests pure uncertainty.

    For a finite exploration factor k, each output score is ``k*sigma - d``.
    Here sigma is its predictive standard deviation. Distance d is the absolute distance
    from its predicted mean to the nearest finite response boundary.
    If an output has no finite boundary, its score is ``k*sigma``.
    The function returns the largest output score for each design. With k equal to
    positive infinity, it returns the largest predictive standard deviation instead.

    Increasing k expands the uncertainty band around the mean.
    For a bounded output, a positive margin means this band reaches across the nearest
    boundary. This is the straddle heuristic: the band straddles a response limit.
    The margin sign does not indicate whether the mean satisfies the response
    limits.
    The Gaussian assumption models each uncertain response with a normal distribution.
    This acquisition ranks candidates; it is not a misclassification probability.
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
    """One selected design and the candidate-pool acquisition values.

    Parameters
    ----------
    iteration : int
        One-based round number. A round with an all-known pool makes no record, so
        retained numbers can skip values.
    selected_design : ndarray of shape (n_dimensions,)
        Evaluated design.
    selected_measure : ndarray of shape (n_outputs,)
        Measured response of ``selected_design``. A signed infinite value marks a
        rejected design, which the refit leaves out.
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
        Final fitted model. :func:`train_active` always fits one, because its nonempty
        initial designs always hold a distinct row. None only in a record that a caller
        built directly.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Initial and selected designs in evaluation order, the input of every refit.
    measures : ndarray of shape (n_samples, n_outputs)
        Measured responses paired with ``design_samples``. A row with a signed infinite
        response is a rejected design; each refit leaves it out.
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
        Distinct coordinates of every design evaluated in this run.
    elapsed_seconds : float or None
        Wall-clock time of the whole call.

    Notes
    -----
    The selection trace is the sequence of saved records for completed training rounds.
    ``proposal_rounds`` counts every candidate pool drawn. ``completed_rounds`` counts
    rounds that evaluated a selected design and refitted the model. An all-known pool
    counts only as a proposal round and stops the run. Both counts remain available when
    the trace is not retained. ``stop_reason`` names the rule that stopped the run.
    ``elapsed_seconds`` is the wall-clock time of the whole call, including
    initialization. It is None only in a record that a caller built directly.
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
    """Train by selecting, evaluating, and refitting the largest acquisition score.

    Parameters
    ----------
    model_factory : ModelFactory
        Zero-option factory creating a fresh unfitted surrogate for every fit.
    measure_function : callable
        Vectorized evaluator returning one measure row per supplied design; vectors are
        promoted to one output column. NaN raises ``ValueError``. Signed infinity marks
        a rejected design: the record keeps it, and the model fit leaves that row out.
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
        By default the run excludes already observed designs, including duplicate
        initial rows. Set True to collect repeated observations of noisy functions.
    max_evaluations : int, optional
        Limit on new expensive evaluations, including initialization rows. Resumed
        observations do not count. The run truncates the final batch to the remaining
        budget.
    retain_trace : bool, default=True
        True stores every completed ActiveLearningIteration in the result. Each record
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
        If designs, limits, callback output batches or initialization controls are
        invalid. If a measure holds NaN. If no accumulated row is finite.
    TypeError
        If ``retain_trace`` is not bool.

    Notes
    -----
    Each round predicts candidates with the current model and selects the largest
    eligible acquisition score. It evaluates that design, appends the observed response,
    and creates a fresh fitted model. The iteration count, the evaluation budget, and
    the first all-known candidate pool can each stop the run. ``stop_reason`` names the
    first of them that applies. A selected design whose response is infinite is a
    rejected design: it is evaluated, counted, and recorded, and each refit leaves it
    out through the complete-row filter of the model.

    The default acquisition subtracts nearest-boundary distance from exploration-scaled
    predictive deviation, then takes the largest score across outputs. On bounded
    outputs, factor zero favors means nearest a boundary, including means outside the
    response limits. An output without finite limits contributes exploration-scaled
    deviation. At factor zero, its zero score can dominate negative bounded-output
    scores and produce tied design rankings. This score ranks evaluations; it does not
    give a misclassification probability.

    A model factory creates a fresh model. Acquisition assigns each candidate a score
    for the next evaluation.
    A mapping of options stores option names as keys and their settings as values.
    The trace is the sequence of completed-round records. A trace sink receives each
    record as it completes.
    An all-known pool consumes a proposal round, produces no selected-design record or
    model fit, and stops the run with ``no-novel-designs``. The next pool would come from
    the same sampler and the same model, so it is unlikely to hold a novel design. This
    preserves the basic trainer's accepted-design trace meaning.

    Progress records. The run writes live records to the logger
    ``designoptpy.surrogate.active_learning`` while it works:

    - INFO ``Initial model fitted: new evaluations N; evaluation T s, fitting T s`` after
      the initial evaluation and fit.
    - INFO ``Starting iteration N...`` when a round starts.
    - WARNING ``No new points to evaluate found in iteration N. Stopping.`` for an
      all-known candidate pool.
    - INFO ``Done with iteration N: new evaluations N; proposal T s, evaluation T s,
      fitting T s`` at the end of each round, also of the all-known round.
    - INFO ``Completed N rounds; <stop reason>`` once at the end.

    Each ``T`` is a stage time in wall-clock seconds (:func:`time.perf_counter`). The
    proposal stage covers the candidate sampling, the scoring, and the novelty filter.
    The evaluation stage covers the measure call and its output checks, and the fitting
    stage covers the fresh model fit. A skipped stage reports 0. The library adds no log
    handler, so the application decides what is displayed. Python writes WARNING records
    to standard error through :data:`logging.lastResort` when no handler exists.
    ``logging.basicConfig(level=logging.INFO)`` displays every record, and
    ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides the
    INFO progress. The records change no result, count, or random draw.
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
    """Configuration retained with a Bayesian active-learning result.

    Parameters
    ----------
    iterations : int, default=30
        Nonnegative number of uncertainty-selection rounds.
    number_initial_evaluations : int, default=10
        Positive initial batch size without an initial model.
    measure_choice : str or int, default="performance"
        Selected measures that the model fits: ``"performance"`` (or ``1``) or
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
        If an integer control has the wrong type or sign. If ``initial_region_growth`` is
        negative or not finite. If ``measure_choice`` selects neither performance nor
        physical feasibility measures.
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
        """Validate active-learning budgets and normalize snapshot retention.

        No call-time inputs.

        The method reads ``iterations``, ``number_initial_evaluations``, ``batch_size``,
        ``initial_region_growth``, ``snapshot_policy``, and ``measure_choice``.
        Iterations are nonnegative; initial and batch counts are positive non-Boolean
        integers. Growth is finite and nonnegative. The method normalizes snapshot
        retention, validates the selected measures, and stores the canonical
        ``measure_choice``. Configuration checks do not fit or evaluate a model.

        Returns
        -------
        None
            No return value.
        """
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
        ``optimizer_result.trials`` holds the evidence of every start; it is ``None`` for an
        optimizer that returned coordinates only or no per-start records. The final round
        without a novel design keeps it too, because it shows why nothing was proposed.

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
        Deep copy of the pre-update model when the snapshot policy keeps the update of
        this round. None in a round without an update.
    selections : tuple of BayesianMeasureSelection
        One selection per output, in output order.
    evaluated_designs : ndarray of shape (n_evaluated, n_dimensions)
        Proposals evaluated in this round, after novelty filtering and budget
        truncation.
    performance, physical_feasibility : ndarray or None
        Bottom-up performance and physical feasibility measures of the evaluated
        designs, as the mapping returned them. A signed infinite value in the selected
        group marks a rejected design, which the model update left out. None when the
        mapping did not return the group or the round evaluated nothing.
    response_metadata : object or None
        Response metadata of the evaluation.
    model_parameters_before_update : object or None
        Pre-update parameter snapshot when the snapshot policy keeps the update of this
        round. None in a round without an update.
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
    response_metadata: object | None
    model_parameters_before_update: object | None = None
    skipped_repeated_evaluations: int = 0
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class BayesianUncertaintyResult(ImmutableArrayRecord):
    """Final Gaussian-process model and a reproducible training trace.

    Parameters
    ----------
    model : SurrogateModel or None
        Final model. :func:`train_bayesian_uncertainty` always returns one; None only in
        a record that a caller built directly.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Training designs retained by the final model. A rejected design, whose selected
        response is infinite, is in the records and the ledger, not here.
    measures : ndarray of shape (n_samples, n_outputs)
        Finite training responses retained by the final model.
    initial_designs : ndarray of shape (n_initial, n_dimensions)
        Designs evaluated by initialization. Empty after a resumed model.
    initial_performance, initial_physical_feasibility : ndarray or None
        Performance and physical feasibility measures of the initial designs. None after
        a resumed model or when the mapping did not return the group.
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
    proposal_rounds : int, default=0
        Rounds that requested proposals: each drew starts and optimized the acquisition of
        every measure.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None
        Distinct known coordinates: the training designs and every design evaluated in
        this run.
    final_checkpoint : BayesianUncertaintyIteration or None
        Record of the final model update with its pre-update state.
    elapsed_seconds : float or None
        Wall-clock time of the whole call.

    Notes
    -----
    A Gaussian process predicts responses from covariance between observed and queried
    designs. The trace stores training-round records, and the saved generator state
    describes the random source before training. ``completed_rounds`` counts rounds
    that evaluated at least one design and updated the model, also when the trace is not
    retained. A round without a novel proposal keeps its record without a snapshot, does
    not count, and stops the run.

    ``proposal_rounds`` counts the rounds that requested proposals, also a final round
    without a novel design and also when the trace is not retained; with
    ``retain_trace=True`` it equals ``len(iterations)``. A round that the evaluation budget
    prevents requests nothing and does not count. ``proposal_rounds - completed_rounds`` is
    therefore 1 after a stop without a novel design and 0 otherwise.

    ``final_checkpoint`` holds the record of the final model update, with its pre-update
    state, when final state retention is enabled, as in the default full-model policy.
    It remains available when iteration history is streamed. Metrics-only mode,
    ``retain_final=False``, or a run without model updates leaves it None. A round
    without a novel proposal can follow the final update. A sparse policy then keeps the
    pending pre-update state of that update, and ``final_checkpoint`` is a copy of its
    record with that state. The record in ``iterations`` and the streamed event keep the
    cadence decision.

    ``stop_reason`` names the rule that stopped the run. ``elapsed_seconds`` is the
    wall-clock time of the whole call, including initialization. It is None only in a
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
    """Train one uncertainty-seeking Gaussian-process model for all measures.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluator returning performance and/or physical feasibility measures for
        sample-major (one row per sample) designs. Signed infinity in the selected group
        marks a rejected design: it stays in the records and the ledger, and the model
        fit or update leaves that row out. The other group can hold signed infinite
        requirement signals; it does not enter the model and stays unchanged in the
        records. NaN is always an error.
    design_space : Box
        Inclusive domain for initial samples, optimization starts, and selected
        designs.
    iterations : int, default=30
        Nonnegative number of uncertainty-selection rounds.
    number_initial_evaluations : int, default=10
        Positive initial batch size when ``initial_model`` is omitted.
    measure_choice : str or int, default="performance"
        ``1`` selects performance/solution measures and ``2`` selects physical
        feasibility measures from the bottom-up evaluation.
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
        Keyword arguments forwarded to ``optimizer``. For the default optimizer,
        ``{"batched_gradient": True}`` predicts each forward-difference gradient in one
        call; see :func:`scipy_uncertainty_optimizer` for its rounding tradeoff.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Policy for metrics only, parameters, periodic checkpoints, or full models. The
        default keeps every pre-update model. The cadence counts completed model updates,
        and a round without an update keeps no snapshot.
        ``ActiveLearningSnapshotPolicy(SnapshotMode.METRICS_ONLY)`` keeps no model copy.
        :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost of
        each mode.
    rng : numpy.random.Generator | int | None
        Random source for sampling. A new generator is created when omitted and
        its pre-training state is retained in the result.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    allow_repeated_evaluations : bool, default=False
        By default the run excludes already observed designs, including duplicate
        initial rows. Set True to collect repeated observations of noisy functions. The
        run keeps a ledger of the training designs and every evaluated design. A resumed
        run starts the ledger from the model's retained training rows only.
    max_evaluations : int, optional
        Limit on new expensive evaluations, including initialization rows. Resumed
        observations do not count. The run truncates the final batch to the remaining
        budget.
    retain_trace : bool, default=True
        True stores every completed BayesianUncertaintyIteration in the result. Each
        record holds ``batch_size`` starts, optimized designs, and scores for every
        output. That is about ``8 * n_outputs * batch_size * (2 * n_dimensions + 1)``
        bytes, plus the evaluated responses and the selected snapshot.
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
        If configuration, designs, predictions or mapping outputs are invalid. If a fit
        or an update batch has no finite selected row.
    RuntimeError
        If nonconvergence="error" rejects a reported optimizer outcome.
    TypeError
        If ``snapshot_policy`` or ``retain_trace`` has the wrong type.

    Notes
    -----
    Every iteration proposes one independently optimized design per model output. The
    callables and keyword mappings of this function configure each step.

    Each round optimizes predictive standard deviation separately for each output, then
    chooses eligible bounded proposals. It evaluates the selected bottom-up measures and
    updates the model with actual observations. The run retains round counts even when
    model snapshots or iteration records are omitted. The first round without a novel
    proposal stops the run with ``no-novel-designs``. An update is final when the
    iteration count or the evaluation budget forbids the next round. The snapshot
    policy uses this decision to keep the final pre-update state.
    A rejected design, whose selected response is infinite, gives no regression
    information. The round evaluates, counts, and records it, and the model fit or
    update leaves it out.

    Progress records. The run writes live records to the logger
    ``designoptpy.surrogate.active_learning`` while it works:

    - INFO ``Performing initial sampling...`` before it draws the initial designs, and
      INFO ``Initial model fitted: new evaluations N; evaluation T s, fitting T s`` after
      the initial fit. A resumed ``initial_model`` writes neither record.
    - INFO ``Starting iteration N...`` when a round starts.
    - WARNING ``No new points to evaluate found in iteration N. Stopping.`` for a round
      without a novel proposal.
    - INFO ``Done with iteration N: new evaluations N; proposal T s, evaluation T s,
      fitting T s`` at the end of each round, also of the empty last round.
    - INFO ``Completed N rounds; <stop reason>`` once at the end.

    Each ``T`` is a stage time in wall-clock seconds (:func:`time.perf_counter`). The
    proposal stage covers the start sampling, the uncertainty optimization, the novelty
    filter, and the budget truncation. The evaluation stage covers the bottom-up mapping
    call and its output checks, and the fitting stage covers the model fit or update.
    No stage includes the snapshot copy. A skipped stage reports 0. The library
    adds no log handler, so the application decides what is displayed.
    ``logging.basicConfig(level=logging.INFO)`` displays the records, and
    ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides the
    INFO progress. The records change no result, count, or random draw.

    A Gaussian process models unknown responses using covariance between observed and
    queried designs.
    A model factory creates a new model. A mapping stores option names and their values.
    A snapshot is a saved independent copy of model state. A checkpoint saves that state
    at selected rounds.
    The trace is the sequence of completed-round records; a trace sink receives each
    record as it completes.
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
                    Captured number of model outputs. A full prediction must have this
                    width; a selected prediction must have one column.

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
                observation noise. A model that provides ``predict_latent_selected``
                computes only output ``index``, so a round over all outputs predicts
                each output once per call instead of every output.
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
