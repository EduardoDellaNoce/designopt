"""Dependency-light active learning for regression surrogates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, cast

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from designopt.core import BottomUpMapping, MappingResult
from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.logging_options import logging_level as _logging_level
from designopt.surrogate.model_protocols import _real_numeric_array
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


class BoxSamplingFunction(Protocol):
    """Generate sample-major points in an axis-aligned design box."""

    def __call__(
        self,
        design_space: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: object,
    ) -> FloatArray: ...


class ModelFactory(Protocol):
    """Construct a surrogate model from native keyword options."""

    def __call__(self, **options: object) -> SurrogateModel: ...


class ModelParameterSnapshotter(Protocol):
    """Extract a bounded, replay-relevant parameter snapshot from a model."""

    def __call__(self, model: SurrogateModel) -> object:
        """Return lightweight parameters describing ``model`` before update.

        Parameters
        ----------
        model : SurrogateModel
            Fitted pre-update model selected by the snapshot policy.

        Returns
        -------
        object
            Parameter or state payload to retain in the iteration record. The
            active-learning workflow deep-copies the payload before storing it.
        """
        ...


class SnapshotMode(StrEnum):
    """Available active-learning history retention modes."""

    METRICS_ONLY = "metrics-only"
    PARAMETERS = "parameters"
    CHECKPOINTS = "checkpoints"
    FULL_MODELS = "full-models"


@dataclass(frozen=True, slots=True)
class ActiveLearningSnapshotPolicy:
    """Deterministic retention policy for pre-update active-learning state.

    ``METRICS_ONLY`` retains no extra model state and is the memory-safe
    default. ``PARAMETERS`` calls ``parameter_snapshotter`` only at retained
    iterations. ``CHECKPOINTS`` deep-copies full models at its cadence, while
    ``FULL_MODELS`` preserves the legacy every-iteration behavior.

    Parameters
    ----------
    mode : SnapshotMode, default=SnapshotMode.METRICS_ONLY
        Kind of snapshot retained in iteration records.
    cadence : int, default=1
        Positive one-based interval for parameter and checkpoint snapshots.
    retain_final : bool, default=True
        Also retain the final iteration when it is off cadence. The final
        post-update model is always present in the result independently.
    parameter_snapshotter : ModelParameterSnapshotter, optional
        Required only for ``PARAMETERS`` mode and rejected for other modes.
    """

    mode: SnapshotMode = SnapshotMode.METRICS_ONLY
    cadence: int = 1
    retain_final: bool = True
    parameter_snapshotter: ModelParameterSnapshotter | None = field(
        default=None,
        repr=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.mode, SnapshotMode):
            raise TypeError("mode must be SnapshotMode")
        if isinstance(self.cadence, bool) or not isinstance(self.cadence, int):
            raise TypeError("cadence must be an integer")
        if self.cadence <= 0:
            raise ValueError("cadence must be positive")
        if not isinstance(self.retain_final, bool):
            raise TypeError("retain_final must be bool")
        if self.mode is SnapshotMode.PARAMETERS:
            if self.parameter_snapshotter is None:
                raise ValueError("parameter snapshots require parameter_snapshotter")
        elif self.parameter_snapshotter is not None:
            raise ValueError("parameter_snapshotter is only valid for parameter snapshots")
        if self.mode is SnapshotMode.FULL_MODELS and (self.cadence != 1 or not self.retain_final):
            raise ValueError("full-model snapshots retain every iteration")

    def retains_iteration(self, iteration: int, total_iterations: int) -> bool:
        """Return whether a one-based iteration retains additional state.

        Parameters
        ----------
        iteration : int
            One-based iteration being recorded.
        total_iterations : int
            Nonnegative total number of requested iterations.

        Returns
        -------
        bool
            ``True`` when the configured policy retains this iteration.
        """

        if (
            isinstance(iteration, bool)
            or not isinstance(iteration, int)
            or isinstance(total_iterations, bool)
            or not isinstance(total_iterations, int)
            or total_iterations < 0
            or iteration < 1
            or iteration > total_iterations
        ):
            raise ValueError("iteration must lie within the requested iteration count")
        if self.mode is SnapshotMode.METRICS_ONLY:
            return False
        if self.mode is SnapshotMode.FULL_MODELS:
            return True
        return iteration % self.cadence == 0 or (
            self.retain_final and iteration == total_iterations
        )


def _resolve_snapshot_policy(
    save_models: bool,
    snapshot_policy: ActiveLearningSnapshotPolicy | None,
) -> ActiveLearningSnapshotPolicy:
    """Normalize the legacy Boolean and typed policy to one retention contract."""

    if not isinstance(save_models, bool):
        raise TypeError("save_models must be bool")
    if snapshot_policy is not None and not isinstance(
        snapshot_policy, ActiveLearningSnapshotPolicy
    ):
        raise TypeError("snapshot_policy must be ActiveLearningSnapshotPolicy or None")
    if save_models:
        return ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS)
    return ActiveLearningSnapshotPolicy() if snapshot_policy is None else snapshot_policy


def _capture_model_snapshot(
    policy: ActiveLearningSnapshotPolicy,
    model: SurrogateModel,
    iteration: int,
    total_iterations: int,
) -> tuple[object | None, SurrogateModel | None]:
    """Capture the policy-selected parameter payload or complete model."""

    if not policy.retains_iteration(iteration, total_iterations):
        return None, None
    if policy.mode is SnapshotMode.PARAMETERS:
        snapshotter = policy.parameter_snapshotter
        assert snapshotter is not None
        return copy.deepcopy(snapshotter(model)), None
    return None, copy.deepcopy(model)


def _gaussian_process_model_factory(**options: object) -> SurrogateModel:
    """Build the native Gaussian-process default from forwarded options."""

    return GaussianProcessSurrogate(**cast(dict[str, Any], options))


class UncertaintyOptimizer(Protocol):
    """Refine batch starts to maximize a scalar acquisition function."""

    def __call__(
        self,
        acquisition: Callable[[FloatArray], FloatArray],
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
        **options: object,
    ) -> FloatArray: ...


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
) -> FloatArray:
    """Maximize an acquisition independently from every supplied start.

    Parameters
    ----------
    acquisition : callable
        Vectorized function returning one finite scalar per sample-major design.
    design_space : Box
        Bound constraints used for every local optimization.
    starts : numpy.ndarray
        Starting designs with shape ``(n_starts, design_space.dimension)``.
    rng : numpy.random.Generator
        Accepted for the optimizer protocol; this deterministic implementation
        does not advance it.
    **options : object
        SciPy ``minimize`` controls ``method``, ``tol``, and nested ``options``.
        Any other key is rejected.

    Returns
    -------
    numpy.ndarray
        Optimizer result for each start, preserving the shape and dtype of
        ``starts``. SciPy convergence status does not suppress a returned point.
    """

    del rng
    optimized = np.empty_like(starts)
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
            """
            value = np.asarray(acquisition(point[None, :]), dtype=float).reshape(-1)
            if value.shape != (1,) or not np.isfinite(value[0]):
                raise ValueError("acquisition must return one finite value per design")
            return -float(value[0])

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
        result = minimize(
            objective,
            start,
            method=method,
            bounds=bounds,
            tol=None if tolerance is None else float(tolerance),
            options=None if minimize_options is None else dict(minimize_options),
        )
        optimized[index] = np.asarray(result.x, dtype=float)
    return optimized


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

    In this acquisition definition, values nearest zero are on
    the predicted boundary, and an increasing exploration factor expands the
    uncertainty band. Positive infinity requests pure uncertainty.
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
    lower = np.asarray(lower_limits, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper_limits, dtype=np.float64).reshape(-1)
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
        Sample-major surrogate prediction being transformed or scored.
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
        Probability that at least one output is on the opposite side of its
        limits from the mean-based classification, assuming independent Gaussian
        outputs. Unavailable prediction uncertainty raises ValueError.
    """

    mean = prediction.mean
    deviation = prediction.standard_deviation
    lower = np.asarray(lower_limits, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper_limits, dtype=np.float64).reshape(-1)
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
    probability_inside = ndtr(upper_z) - ndtr(lower_z)
    probability_inside = np.where(
        deviation == 0.0, (mean >= lower) & (mean <= upper), probability_inside
    )
    predicted_inside = np.all((mean >= lower) & (mean <= upper), axis=1)
    all_inside_probability = np.prod(probability_inside, axis=1)
    return np.where(predicted_inside, 1 - all_inside_probability, all_inside_probability)


@dataclass(frozen=True, slots=True)
class ActiveLearningIteration(ImmutableArrayRecord):
    """One selected design and the candidate-pool acquisition values."""

    iteration: int
    selected_design: FloatArray
    selected_measure: FloatArray
    acquisition: float
    candidate_acquisition: FloatArray | None = None
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True)
class ActiveLearningResult(ImmutableArrayRecord):
    """Final model, accumulated training data, and complete selection trace."""

    model: SurrogateModel
    design_samples: FloatArray
    measures: FloatArray
    iterations: tuple[ActiveLearningIteration, ...]
    evaluated_rows: int = 0
    stop_reason: str = "iterations_completed"
    model_fits: int = 0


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
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> ActiveLearningResult:
    """Train by repeatedly sampling the most uncertain requirement boundary.

    Parameters
    ----------
    model_factory : ModelFactory
        Zero-option factory creating a fresh unfitted surrogate for every fit.
    measure_function : callable
        Vectorized evaluator returning one finite-compatible measure row per
        supplied design; vectors are promoted to one output column.
    initial_designs : array_like
        Nonempty sample-major starting design matrix.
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
        Value forwarded unchanged to ``acquisition_function``.

    allow_repeated_evaluations : bool, default=False
        Suppress existing designs, including duplicate initialization rows.
        Set True to evaluate noisy repeat observations deliberately.
    max_evaluations : int, optional
        Hard cap on new expensive rows including initialization; resumed rows
        are uncharged. The final batch is truncated to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds known candidate counts/estimated arrays and, when explicitly
        supplied, expensive evaluations. Custom backend workspace is excluded.
    Returns
    -------
    ActiveLearningResult
        Final refitted model, accumulated designs and measures, and one trace
        record per iteration. Each round selects the maximum acquisition score.
    """
    if iterations < 0 or candidate_count < 1:
        raise ValueError("iterations must be nonnegative and candidate_count positive")
    policy = resource_policy or ResourceBudgetPolicy()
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
    limit = _evaluation_limit(max_evaluations)
    if resource_policy is not None:
        limit = min(limit, policy.maximum_evaluations)
    fit_limit = _evaluation_limit(maximum_model_fits, name="maximum_model_fits")
    if not allow_repeated_evaluations:
        x = _stable_unique_rows(x)
    if np.isfinite(limit):
        x = x[: int(limit)]
    if x.shape[0] == 0 or fit_limit == 0:
        raise ValueError("initialization requires an evaluation and model fit")
    y = _real_numeric_array(measure_function(x), name="measure_function")
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or y.shape[0] != x.shape[0] or np.any(~np.isfinite(y)):
        raise ValueError("measure_function returned an invalid number of rows")
    generator = rng if rng is not None else np.random.default_rng()
    policy.estimate_allocation(
        candidate_count,
        x.shape[1] + y.shape[1] + 2,
        copies=3,
        operation="active-learning candidates",
    )
    records: list[ActiveLearningIteration] = []
    model = model_factory().fit(x, y)
    evaluated_rows, fits = x.shape[0], 1
    stop_reason = "iterations_completed"
    for iteration in range(1, iterations + 1):
        if evaluated_rows >= limit:
            stop_reason = "evaluation_budget"
            break
        if fits >= fit_limit:
            stop_reason = "fit_budget"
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
        acquisition = np.asarray(
            acquisition_function(
                model.predict(candidates), lower_limits, upper_limits, exploration_factor
            ),
            dtype=np.float64,
        ).reshape(-1)
        if acquisition.shape != (candidates.shape[0],) or np.any(~np.isfinite(acquisition)):
            raise ValueError("acquisition_function returned invalid scores")
        if not allow_repeated_evaluations:
            existing = _existing_rows(candidates, x)
            if np.all(existing):
                stop_reason = "no_novel_designs"
                break
            acquisition[existing] = -np.inf
        selected_index = int(np.argmax(acquisition))
        selected = candidates[selected_index : selected_index + 1]
        measured = _real_numeric_array(measure_function(selected), name="measure_function")
        if measured.ndim == 1:
            measured = measured[:, None]
        if measured.shape != (1, y.shape[1]) or np.any(~np.isfinite(measured)):
            raise ValueError("measure_function returned an invalid selected measure")
        records.append(
            ActiveLearningIteration(
                iteration=iteration,
                selected_design=selected[0],
                selected_measure=measured[0],
                acquisition=float(acquisition[selected_index]),
                candidate_acquisition=acquisition if save_candidate_acquisition else None,
                repeated_evaluations=int(np.count_nonzero(_existing_rows(selected, x))),
            )
        )
        x = np.vstack((x, selected))
        y = np.vstack((y, measured))
        model = model_factory().fit(x, y)
        evaluated_rows += selected.shape[0]
        fits += 1
    return ActiveLearningResult(model, x, y, tuple(records), evaluated_rows, stop_reason, fits)


@dataclass(frozen=True, slots=True)
class BottomUpEvaluation(ImmutableArrayRecord):
    """Validated outputs from one bottom-up mapping evaluation."""

    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    metadata: object | None = None


@dataclass(frozen=True, slots=True)
class BayesianUncertaintyOptions:
    """Configuration retained with a Bayesian active-learning result."""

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


@dataclass(frozen=True, slots=True)
class BayesianMeasureSelection(ImmutableArrayRecord):
    """Optimization starts and final selection for one output measure."""

    measure_index: int
    starts: FloatArray
    optimized_designs: FloatArray
    acquisition: FloatArray
    selected_design: FloatArray


@dataclass(frozen=True, slots=True)
class BayesianUncertaintyIteration(ImmutableArrayRecord):
    """One multi-output Bayesian uncertainty-training iteration."""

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


@dataclass(frozen=True, slots=True)
class BayesianUncertaintyResult(ImmutableArrayRecord):
    """Final Gaussian-process model and a reproducible training trace."""

    model: SurrogateModel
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


def _use_performance(measure_choice: str | int) -> bool:
    """Resolve a measure selector: True selects performance, False physical feasibility."""

    if isinstance(measure_choice, bool):
        raise ValueError("measure_choice must select performance or physical feasibility")
    if isinstance(measure_choice, (int, np.integer)):
        if int(measure_choice) not in (1, 2):
            raise ValueError("numeric measure_choice must be one or two")
        return int(measure_choice) == 1
    normalized = str(measure_choice).casefold().replace("-", "").replace("_", "")
    if normalized in {"performance", "solution"}:
        return True
    if normalized == "physicalfeasibility":
        return False
    raise ValueError("measure_choice must be 'performance' or 'physical-feasibility'")


def _as_optional_measure(value: object, rows: int, name: str) -> FloatArray | None:
    """Normalize an optional measure matrix while retaining ``None`` as unavailable."""
    if value is None:
        return None
    array = _real_numeric_array(value, name=name)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] != rows or np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must be a finite sample-major matrix")
    return array


def _evaluate_bottom_up(
    mapping: BottomUpMapping | Callable[[FloatArray], object],
    designs: FloatArray,
) -> BottomUpEvaluation:
    """Normalize native mapping objects and lightweight callable fixtures."""

    raw = mapping.response(designs) if hasattr(mapping, "response") else mapping(designs)
    performance_value: object
    physical_value: object
    metadata: object
    if isinstance(raw, MappingResult):
        performance_value = raw.performance
        physical_value = raw.physical_feasibility
        metadata = raw.metadata
    elif isinstance(raw, tuple):
        if len(raw) not in (2, 3):
            raise ValueError("bottom-up mapping tuples must contain two or three values")
        performance_value, physical_value = raw[:2]
        metadata = raw[2] if len(raw) == 3 else None
    else:
        performance_value, physical_value, metadata = raw, None, None
    return BottomUpEvaluation(
        _as_optional_measure(performance_value, designs.shape[0], "performance"),
        _as_optional_measure(physical_value, designs.shape[0], "physical_feasibility"),
        metadata,
    )


def _chosen_measure(evaluation: BottomUpEvaluation, use_performance: bool) -> FloatArray:
    """Select the requested performance or physical response matrix from a bottom-up evaluation."""
    chosen = evaluation.performance if use_performance else evaluation.physical_feasibility
    if chosen is None:
        name = "performance" if use_performance else "physical-feasibility"
        raise ValueError(f"bottom-up mapping did not return the selected {name} measures")
    return chosen


def _validate_box_sample(
    sample: object,
    design_space: Box,
    *,
    expected_rows: int | None = None,
) -> FloatArray:
    """Validate a finite sample-major batch against a Box and expected row count."""
    designs = _real_numeric_array(sample, name="sampling designs")
    if (
        designs.ndim != 2
        or designs.shape[1] != design_space.dimension
        or designs.shape[0] == 0
        or (expected_rows is not None and designs.shape[0] != expected_rows)
        or np.any(~np.isfinite(designs))
        or not np.all(design_space.classify(designs)[0])
    ):
        raise ValueError("sampling function returned invalid or out-of-bounds designs")
    return designs


def _existing_rows(proposed: FloatArray, existing: FloatArray) -> np.ndarray:
    """Mark exact repeated designs without allocating an all-pairs comparison."""
    known = {tuple(row) for row in existing}
    return np.asarray([tuple(row) in known for row in proposed], dtype=np.bool_)


def _stable_unique_rows(values: FloatArray) -> FloatArray:
    """Keep first occurrences of exactly duplicated sample rows in their original order."""
    _, indices = np.unique(values, axis=0, return_index=True)
    return values[np.sort(indices)]


def _evaluation_limit(value: int | None, *, name: str = "max_evaluations") -> int | float:
    """Validate a hard current-run row or fit budget; None is unlimited."""
    if value is None:
        return np.inf
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer or None")
    return value


def _model_training_data(model: SurrogateModel) -> tuple[FloatArray, FloatArray]:
    """Read and validate retained sample-major training arrays from a fitted surrogate."""
    designs = model.design_samples
    measures = model.measures
    if designs is None or measures is None:
        raise ValueError("initial_model must contain fitted training data")
    x = np.asarray(designs, dtype=float)
    y = np.asarray(measures, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if (
        x.ndim != 2
        or x.shape[0] == 0
        or y.ndim != 2
        or y.shape[0] != x.shape[0]
        or np.any(~np.isfinite(x))
        or np.any(~np.isfinite(y))
    ):
        raise ValueError("initial_model training data must be finite aligned matrices")
    return x.copy(), y.copy()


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
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> BayesianUncertaintyResult:
    """Train one uncertainty-seeking Gaussian-process model for all measures.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluator returning performance and/or physical-feasibility measures for
        sample-major designs.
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
        initial designs are sampled or evaluated.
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
        Legacy alias for full-model snapshots on every iteration. When true,
        it takes precedence over ``snapshot_policy``.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Typed metrics-only, parameter, cadence-checkpoint, or full-model
        retention contract. The default metrics-only policy stores neither
        model parameters nor full pre-update models.
    logging_level : int, str, or None, default="info"
        Standard logging level, ``"off"``, or ``None``.
    logger : logging.Logger, optional
        Destination logger; defaults to a module-level logger.
    rng : numpy.random.Generator, optional
        Random source for sampling. A new generator is created when omitted and
        its pre-training state is retained in the result.

    allow_repeated_evaluations : bool, default=False
        Suppress existing designs, including duplicate initialization rows.
        Set True to evaluate noisy repeat observations deliberately.
    max_evaluations : int, optional
        Hard cap on new expensive rows including initialization; resumed rows
        are uncharged. The final batch is truncated to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds known candidate counts/estimated arrays and, when explicitly
        supplied, expensive evaluations. Custom backend workspace is excluded.
    Returns
    -------
    BayesianUncertaintyResult
        Final updated model, retained training data, initialization outputs,
        reproducibility state, and per-output optimization traces. Duplicate
        proposals within an iteration are evaluated only once.

    One independently optimized design is proposed per model output on every
    iteration. Callbacks and options are native Python callables and keyword
    mappings.
    """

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
    if resource_policy is not None:
        limit = min(limit, resource.maximum_evaluations)
    resource.require_at_most(batch_size, "maximum_samples", "Bayesian starts")
    resource.estimate_allocation(
        batch_size, design_space.dimension + 2, copies=3, operation="Bayesian starts"
    )
    fit_limit = _evaluation_limit(maximum_model_fits, name="maximum_model_fits")
    evaluated_rows, fits = 0, 0
    stop_reason = "iterations_completed"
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
        if initial_count == 0 or fit_limit == 0:
            raise ValueError("initialization requires an evaluation and model fit")
        if level is not None:
            output_logger.log(level, "Performing initial random sampling...")
        initial_designs = _validate_box_sample(
            initial_sampling_function(
                region,
                int(initial_count),
                generator,
                **dict(initial_sampling_options or {}),
            ),
            region,
            expected_rows=int(initial_count),
        )
        if not allow_repeated_evaluations:
            initial_designs = _stable_unique_rows(initial_designs)
        initial_evaluation = _evaluate_bottom_up(bottom_up_mapping, initial_designs)
        measures = _chosen_measure(initial_evaluation, use_performance)
        model = model_factory(**dict(model_options or {})).fit(initial_designs, measures)
        designs = initial_designs.copy()
        evaluated_rows, fits = initial_designs.shape[0], 1
    else:
        model = initial_model
        designs, measures = _model_training_data(model)
        if designs.shape[1] != design_space.dimension:
            raise ValueError("initial_model design dimension does not match design_space")

    records: list[BayesianUncertaintyIteration] = []
    for iteration in range(1, iterations + 1):
        if evaluated_rows >= limit:
            stop_reason = "evaluation_budget"
            break
        if fits >= fit_limit:
            stop_reason = "fit_budget"
            break
        if level is not None:
            output_logger.log(level, "Starting iteration %d...", iteration)
        selections: list[BayesianMeasureSelection] = []
        proposed = np.empty((measures.shape[1], design_space.dimension), dtype=float)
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
            ) -> FloatArray:
                """Select one output column of predictive standard deviation.

                Parameters
                ----------
                candidates : numpy.ndarray
                    Sample-major designs evaluated by the optimizer.
                index : int, optional
                    Captured zero-based output column for the current selection.
                current_model : SurrogateModel, optional
                    Captured fitted model used for this iteration.

                Returns
                -------
                numpy.ndarray
                    Predictive standard deviation for ``index`` at every
                    candidate row.
                """
                prediction = current_model.predict(candidates)
                if prediction.standard_deviation is None:
                    raise ValueError("Bayesian uncertainty training requires model uncertainty")
                return prediction.standard_deviation[:, index]

            optimized = _validate_box_sample(
                optimizer(
                    acquisition,
                    design_space,
                    starts,
                    generator,
                    **dict(optimizer_options or {}),
                ),
                design_space,
                expected_rows=batch_size,
            )
            acquisition_values = np.asarray(acquisition(optimized), dtype=float).reshape(-1)
            if acquisition_values.shape != (batch_size,) or np.any(
                ~np.isfinite(acquisition_values)
            ):
                raise ValueError("optimizer produced invalid acquisition values")
            selected_index = int(np.argmax(acquisition_values))
            proposed[measure_index] = optimized[selected_index]
            selections.append(
                BayesianMeasureSelection(
                    measure_index,
                    starts.copy(),
                    optimized.copy(),
                    acquisition_values.copy(),
                    optimized[selected_index].copy(),
                )
            )
        proposed = _stable_unique_rows(proposed)
        existing = _existing_rows(proposed, designs)
        repeated = int(np.count_nonzero(existing))
        if not allow_repeated_evaluations:
            proposed = proposed[~existing]
        proposed = proposed[: int(limit - evaluated_rows)] if np.isfinite(limit) else proposed
        if proposed.shape[0]:
            evaluation = _evaluate_bottom_up(bottom_up_mapping, proposed)
            evaluated_measure = _chosen_measure(evaluation, use_performance)
        else:
            evaluation = BottomUpEvaluation(None, None)
            evaluated_measure = np.empty((0, measures.shape[1]))
        model_parameters_before, model_before = _capture_model_snapshot(
            resolved_snapshot_policy,
            model,
            iteration,
            iterations,
        )
        if proposed.shape[0]:
            model = model.update(proposed, evaluated_measure)
            evaluated_rows += proposed.shape[0]
            fits += 1
        designs, measures = _model_training_data(model)
        records.append(
            BayesianUncertaintyIteration(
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
        )
        if level is not None:
            output_logger.log(level, "Done with iteration %d!", iteration)
        if not proposed.shape[0]:
            stop_reason = "no_novel_designs"
            break

    if level is not None:
        output_logger.log(level, "Done in %d iterations!", iterations)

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
    )
