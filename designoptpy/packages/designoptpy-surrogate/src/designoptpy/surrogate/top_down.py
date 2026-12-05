# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Train a surrogate top-down: evaluate new designs near response limits and in response regions.

Top-down active learning trains a surrogate of the measures that an expensive function,
such as a bottom-up mapping, computes. The trainer fits a model to initial designs. Then
each round runs these steps:

1. Candidate strategies propose designs from the current model.
2. The trainer removes the designs that the evaluation ledger already holds, unless
   repeats are allowed, and truncates the batch to the evaluation budget.
3. It evaluates the remaining designs, records them, and updates the model.

Terms:

- A candidate strategy is a function or object that selects designs for a
  :class:`CandidateRequest`.
- An acquisition assigns each proposed design a score for the next expensive evaluation.
  Larger scores rank first.
- A cadence is an iteration interval: round ``k`` runs a request kind when ``k`` is a
  multiple of the cadence.

Limit requests. A response limit separates good designs from bad designs. The surrogate
must therefore be accurate where the predicted response crosses a limit. A limit request
asks for designs near that crossing. A combined-limit request gives the strategy both
limits of one output. A split-limit request gives it one finite limit alone, and a
split-limit round requests the upper limits before the lower limits.

Exploration requests. An exploration request asks for designs whose predicted response of
one output lies in a region: the closed interval between two limits or the open exterior
beyond one limit. The module docstring of :mod:`designoptpy.surrogate.sampling` states the
membership rule ("Region membership"). An exploration round requests, for every output,
the interval and the exterior of each finite limit.
Observations on both sides of a limit help the surrogate tell acceptable responses from
rejected responses. Membership uses predictions, which new evaluations can contradict.
When no eligible candidate is predicted in the region, a strategy uses its fallback and
reports it in ``CandidateSelection.used_region_fallback``.

Latent uncertainty. The strategies see the model through :class:`AcquisitionModel`. Its
predictions carry latent uncertainty when the model provides it: the uncertainty of the
modeled function, without observation noise. Response uncertainty also includes that
noise. A new evaluation reduces the latent uncertainty but not the noise, so acquisitions
use the latent uncertainty.

Evaluation ledger. The ledger holds the distinct coordinates known to the run: the
training designs and every design that the run evaluated. By default the trainer
evaluates only novel designs, which are not in the ledger. The built-in strategies remove
ledger rows before they rank, because a known winner can otherwise hide a novel candidate
and leave the round with nothing to evaluate. A round that requests proposals but finds
no novel design keeps its record. Later rounds draw new pools and can use other
strategies, so one empty round does not show that later rounds are empty.

Rejected designs. A measure function returns signed infinity for a design that it
rejects, for example after a failed analysis. The rejection is an expected result, not
malformed data. The round evaluates, counts, and records the design and adds it to the
ledger. The model fit or update leaves the row out, so one rejected design does not end
the run. NaN is malformed data and raises an error.

Weighted fits. A good or bad label depends only on where the predicted response crosses a
limit. An ordinary least-squares fit gives every row the same weight. When the model
cannot follow the response everywhere, rows far from the limits can then move the
predicted limit crossing away from the true one. Weights that are large near a limit
make the rows near the limit dominate the fit. This is weighted least squares, here a
local fit near the limits. The trainer computes the weights again at every fit, because
each update adds rows. The weights use evaluated measures, not predictions, so they do
not depend on the current model. Weights cannot repair a model that is too simple near
the limits. A narrow weight profile leaves fewer effective rows, which can make the fit
rank deficient.

For example, with one measure, this rule gives the weight ``exp(-1)`` to a row at the
distance ``0.3`` (in measure units) from its nearest limit. A missing limit gives an
infinite distance, so the other limit decides. ``np.fmin`` ignores the NaN distance that
``inf - inf`` gives for a rejected design on the side of a missing limit::

    lambda m, lo, up: np.exp(
        -np.sum(np.fmin(np.abs(m - lo), np.abs(m - up)) ** 2, axis=1) / 0.3**2
    )

NumPy warns about ``inf - inf``. Run the rule inside ``np.errstate(invalid="ignore")`` to
silence the warning. The trainer gives that row the weight zero in every case.

Progress records. The trainers write live records to the logger
``designoptpy.surrogate.top_down`` while they work:

- INFO ``Performing initial sampling...`` before :func:`train_top_down_mapping` draws the
  initial designs.
- INFO ``Initial model fitted: new evaluations N; evaluation T s, fitting T s`` after
  the initial evaluation and fit.
- INFO ``Starting iteration N...`` when a round that requests proposals starts.
- WARNING ``No candidate request scheduled. Skipping iteration N.`` for a skipped round.
- WARNING ``No new points to evaluate found in iteration N. Stopping.`` for a requesting
  round without a novel design, or ``Continuing.`` when the run goes on.
- INFO ``Done with iteration N: new evaluations N; proposal T s, evaluation T s,
  fitting T s`` at the end of each requesting round, also of an empty one.
- INFO ``Completed N rounds; <stop reason>`` once at the end.

A resumed model writes no initial-sampling or initial-fit record. An empty initial matrix
returns before the first record. Each ``T`` is a stage time in wall-clock seconds
(:func:`time.perf_counter`). The proposal stage covers the candidate strategies, the
novelty filter, and the budget truncation, but not the snapshot copy. The evaluation
stage covers the measure call and its output checks. The fitting stage covers the model
fit or update. A skipped stage reports 0. The library adds no log handler.
``logging.basicConfig(level=logging.INFO)`` displays the records, and
``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides the INFO
records. The records change no result, count, or random draw.

Snapshots and checkpoints of model state are defined in
:mod:`designoptpy.surrogate.learning_snapshots`.

Examples
--------
>>> import numpy as np
>>> from designoptpy.core.geometry import Box
>>> from designoptpy.surrogate import GaussianProcessSurrogate, train_top_down
>>> result = train_top_down(
...     lambda: GaussianProcessSurrogate(kernel_candidates=None, basis_candidates=None),
...     lambda x: np.sin(6.0 * x),
...     np.linspace(0.0, 1.0, 5).reshape(-1, 1),
...     Box(np.zeros(1), np.ones(1)),
...     upper_limits=0.5,
...     iterations=3,
...     rng=0,
... )
>>> result.evaluated_rows, result.completed_rounds, result.stop_reason.value
(8, 3, 'iterations-completed')
"""

from __future__ import annotations

import copy
import functools
import inspect
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

from designoptpy.core import BottomUpMapping
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.surrogate.acquisition import (
    AcquisitionOptimizationResult,
    CandidateSelection,
    accepted_optimizer_designs,
)
from designoptpy.surrogate.active_learning import (
    gaussian_straddle_acquisition,
    uniform_design_box_sampler,
)
from designoptpy.surrogate.cascade_models import CascadeForwardSurrogate
from designoptpy.surrogate.gaussian_process import GaussianProcessSurrogate
from designoptpy.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    LearningRunOptions,
    LearningStopReason,
    _budget_stop_reason,
    _canonical_measure_choice,
    _chosen_measure,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _evaluate_measure,
    _existing_rows,
    _first_occurrence_mask,
    _initial_evaluation_count,
    _initial_sample,
    _is_final_round,
    _learning_run_options,
    _model_training_data,
    _optional_budget,
    _remaining_evaluations,
    _response_limits,
    _rows_to_evaluate,
    _stable_unique_rows,
    _use_performance,
    _validate_box_sample,
    _validated_evaluation_ledger,
)
from designoptpy.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    _resolve_snapshot_policy,
    _RoundHistory,
)
from designoptpy.surrogate.model_protocols import (
    MeasureSelection,
    Prediction,
    RetainedPredictionModel,
    SurrogateModel,
    _acquisition_prediction,
    _real_numeric_array,
    _selected_mean,
    _training_matrices,
    predict_measures,
    validate_prediction_batch,
)
from designoptpy.surrogate.sampling import (
    _candidate_count,
    _region_membership_and_margin,
    default_candidate_count,
    sample_exploration_optimal_acquisition,
    sample_exploration_random,
    sample_limit_optimal_acquisition,
    sample_limit_random,
)

_LOGGER = logging.getLogger(__name__)

type MeasureFunction = Callable[[FloatArray], FloatArray]
type ModelFactory = Callable[[], SurrogateModel]
type AcquisitionFunction = Callable[[FloatArray], FloatArray]
type LimitAcquisitionFunction = Callable[[Prediction, FloatArray, FloatArray, float], FloatArray]
type ConfigurableModelFactory = Callable[..., SurrogateModel]
type ConfigurableRegionalSamplingFunction = Callable[..., CandidateSelection | FloatArray]
# The canonical names of the two model families of train_top_down_mapping.
type TopDownModelType = Literal["gaussian", "point-prediction"]
# Called as function(measures, lower_limits, upper_limits) before every top-down fit.
type TrainingWeightFunction = Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]

_MAX_PAIRWISE_DISTANCE_VALUES = 1_000_000


def _require_sample_weight_support(model: SurrogateModel) -> None:
    """Raise ``TypeError`` if ``model.fit`` has no parameter named ``sample_weight``.

    Notes
    -----
    The check reads only the signature, so it runs before any expensive evaluation. A
    ``fit`` that forwards the weights to a collaborator, such as the estimator of
    ``SklearnRegressorSurrogate``, can still reject them later, inside the fit.
    """
    if "sample_weight" not in inspect.signature(model.fit).parameters:
        raise TypeError(
            "training_weight_function requires a model whose fit accepts sample_weight; "
            f"{type(model).__name__} does not"
        )


def _training_weights(
    function: TrainingWeightFunction,
    measures: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Compute the observation weights of one top-down fit.

    Parameters
    ----------
    function : TrainingWeightFunction
        Caller weight rule, called as ``function(measures, lower, upper)`` with copies.
    measures : ndarray of shape (n_rows, n_measures)
        Selected measures of the fit rows, in fit order. Signed infinity marks a rejected
        design.
    lower, upper : ndarray of shape (n_measures,)
        Normalized limits: a missing lower limit is ``-inf``, a missing upper limit is
        ``+inf``.

    Returns
    -------
    ndarray of shape (n_rows,)
        One float64 weight per fit row. A row with a nonfinite measure has the weight 0.
        The model checks the other values.

    Raises
    ------
    ValueError
        If the result is not real numeric, or does not hold one weight per fit row.

    Notes
    -----
    The fit leaves a rejected row out, so its weight has no effect. The weight is set to 0
    anyway, because a rule need not handle infinite measures (``inf - inf`` is NaN) and
    some models check every supplied weight.
    """
    weights = _real_numeric_array(
        function(measures.copy(), lower.copy(), upper.copy()), "training_weight_function"
    )
    n_rows = measures.shape[0]
    if weights.shape not in {(n_rows,), (n_rows, 1)}:
        raise ValueError("training_weight_function must return one weight per fit row")
    weights = weights.reshape(n_rows).copy()
    weights[~np.all(np.isfinite(measures), axis=1)] = 0.0
    return weights


def _minimum_scaled_distance(
    designs: FloatArray,
    training: FloatArray,
    scale: FloatArray,
) -> FloatArray:
    """Return the exact nearest-neighbor distances, computed in bounded pairwise blocks.

    Parameters
    ----------
    designs : ndarray of shape (n_designs, n_dimensions)
        Candidate designs.
    training : ndarray of shape (n_training, n_dimensions)
        Retained training designs, with ``n_training >= 1``.
    scale : ndarray of shape (n_dimensions,)
        Positive coordinate divisors.

    Returns
    -------
    ndarray of shape (n_designs,)
        Euclidean distance from each design to its nearest training design, after both
        are divided by ``scale``.

    Notes
    -----
    The blocks limit the temporary distance matrix to about one million values. They
    change only the memory use, not the minima.
    """

    scaled_designs = designs / scale
    scaled_training = training / scale
    minima = np.full(designs.shape[0], np.inf, dtype=np.float64)
    candidate_block_size = min(designs.shape[0], 1_024)
    for candidate_start in range(0, designs.shape[0], candidate_block_size):
        candidate_stop = min(candidate_start + candidate_block_size, designs.shape[0])
        candidate_block = scaled_designs[candidate_start:candidate_stop]
        training_block_size = max(
            1,
            _MAX_PAIRWISE_DISTANCE_VALUES // candidate_block.shape[0],
        )
        candidate_minima = np.full(candidate_block.shape[0], np.inf, dtype=np.float64)
        for training_start in range(0, training.shape[0], training_block_size):
            distances = cdist(
                candidate_block,
                scaled_training[training_start : training_start + training_block_size],
            )
            candidate_minima = np.minimum(candidate_minima, np.min(distances, axis=1))
        minima[candidate_start:candidate_stop] = candidate_minima
    return minima


@dataclass(frozen=True, slots=True)
class AcquisitionModel:
    """Model view for candidate strategies, with latent uncertainty where available.

    :func:`train_top_down` passes this wrapper as ``request.model``. A custom strategy that
    calls ``request.model.predict`` therefore sees the same uncertainty as the built-in
    strategies. The module docstring defines latent uncertainty.

    Attributes
    ----------
    model : RetainedPredictionModel
        Fitted predictor with readable training arrays.
    """

    model: RetainedPredictionModel

    @property
    def design_samples(self) -> FloatArray | None:
        """Training designs of the wrapped model, unchanged; None before fitting."""
        return self.model.design_samples

    @property
    def measures(self) -> FloatArray | None:
        """Training responses of the wrapped model, unchanged; None before fitting."""
        return self.model.measures

    def predict(self, designs: FloatArray) -> Prediction:
        """Predict with latent uncertainty when the model supports it.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Query designs, one row per design.

        Returns
        -------
        Prediction
            Prediction of every output. A model with ``predict_latent`` gives latent standard
            deviations; another model gives its ordinary prediction. ``uncertainty_kind`` names
            the quantity.

        Raises
        ------
        ValueError
            If the wrapped model returns a malformed batch.
        """
        return _acquisition_prediction(self.model, designs)

    def predict_mean(
        self, designs: FloatArray, measure_index: MeasureSelection = None
    ) -> Prediction:
        """Predict the means of all or selected outputs for a caller that reads only means.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Query designs, one row per design.
        measure_index : int, sequence of int, Boolean vector, or None, default=None
            Zero-based output selection with the rules of ``select_prediction``. None selects
            every output.

        Returns
        -------
        Prediction
            Prediction of the selected outputs. With a wrapped ``predict_mean``, its result,
            whose standard deviations are None. Otherwise a prediction whose standard
            deviations, if any, the caller ignores.

        Raises
        ------
        ValueError
            If the wrapped model returns a malformed batch or the selection is invalid.
        IndexError
            If ``measure_index`` names an unavailable output.

        Notes
        -----
        The wrapper forwards the mean-only capability and the selection, so a Gaussian process
        skips its variance step and every model skips the outputs that the caller does not read.
        A model without ``predict_mean`` uses the route of :meth:`predict_selected`. A model
        that also has no latent capability uses its own ``predict_selected`` when present.
        """
        model = self.model
        predict_mean = getattr(model, "predict_mean", None)
        if predict_mean is not None:
            forwarded: Prediction = (
                predict_mean(designs)
                if measure_index is None
                else predict_mean(designs, measure_index)
            )
            return forwarded
        has_latent = (
            getattr(model, "predict_latent", None) is not None
            or getattr(model, "predict_latent_selected", None) is not None
        )
        if measure_index is not None and not has_latent:
            return predict_measures(model, designs, measure_index)
        return _acquisition_prediction(model, designs, measure_index)

    def predict_latent_selected(
        self, designs: FloatArray, measure_index: MeasureSelection
    ) -> Prediction:
        """Predict only the selected outputs, with latent uncertainty when supported.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Query designs, one row per design.
        measure_index : int, sequence of int, Boolean vector, or None
            Zero-based output selection with the rules of ``select_prediction``.

        Returns
        -------
        Prediction
            Prediction of the selected outputs, with the uncertainty kind of :meth:`predict`.

        Raises
        ------
        ValueError
            If the wrapped model returns a malformed batch or the selection is invalid.
        IndexError
            If ``measure_index`` names an unavailable output.

        Notes
        -----
        A wrapped model with ``predict_latent_selected`` computes only the selected outputs.
        Another model predicts every output, and this method selects the columns.
        """
        return _acquisition_prediction(self.model, designs, measure_index)

    def predict_selected(self, designs: FloatArray, measure_index: MeasureSelection) -> Prediction:
        """Predict only the selected outputs, as :meth:`predict` would select them.

        This is the selected-output capability that ``predict_measures`` uses. It returns the
        prediction of :meth:`predict_latent_selected`, because :meth:`predict` of this wrapper
        already uses latent uncertainty.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Query designs, one row per design.
        measure_index : int, sequence of int, Boolean vector, or None
            Zero-based output selection with the rules of ``select_prediction``.

        Returns
        -------
        Prediction
            Prediction of the selected outputs.

        Raises
        ------
        ValueError
            If the wrapped model returns a malformed batch or the selection is invalid.
        IndexError
            If ``measure_index`` names an unavailable output.
        """
        return _acquisition_prediction(self.model, designs, measure_index)


class CandidateMode(StrEnum):
    """Kind of a candidate request: near a response limit, or in an exploration region."""

    LIMIT = "limit"
    EXPLORATION = "exploration"


class CandidateSampler(Protocol):
    """Draw a pool of candidate designs inside a box.

    The built-in strategies pass the three arguments by position, so a sampler can name its
    parameters freely. The default sampler is ``uniform_design_box_sampler``.
    """

    def __call__(
        self,
        design_space: Box,
        number_candidates: int,
        rng: np.random.Generator,
        /,
    ) -> FloatArray:
        """Draw candidate designs inside the box.

        Parameters
        ----------
        design_space : Box
            Candidate domain.
        number_candidates : int
            Positive pool size.
        rng : numpy.random.Generator
            Random source of the draws.

        Returns
        -------
        ndarray of shape (n_candidates, n_dimensions)
            Finite designs inside ``design_space``, one row per design.
        """
        ...


class CandidateOptimizer(Protocol):
    """Refine starting designs to maximize an acquisition inside a box."""

    def __call__(
        self,
        acquisition: AcquisitionFunction,
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
    ) -> AcquisitionOptimizationResult | FloatArray:
        """Refine the starts without leaving the box.

        Parameters
        ----------
        acquisition : callable
            Acquisition to maximize. It maps designs, one row per design, to one score each.
        design_space : Box
            Finite coordinate bounds.
        starts : ndarray of shape (n_starts, n_dimensions)
            Starting designs of independent searches.
        rng : numpy.random.Generator
            Random source of the search decisions.

        Returns
        -------
        AcquisitionOptimizationResult or ndarray
            Refined designs, with optional convergence evidence in the result type.
        """
        ...


type DirectionSampler = Callable[
    [int, int, np.random.Generator],
    FloatArray,
]


@dataclass(frozen=True, slots=True, eq=False)
class CandidateRequest(ImmutableArrayRecord):
    """Context that the trainer passes to a candidate strategy.

    A request carries no acquisition settings. Each strategy or sampler owns its settings,
    such as a candidate count or an exploration factor. The module docstring describes limit
    requests, exploration requests, and the region rule.

    Attributes
    ----------
    model : RetainedPredictionModel
        Current fitted model. :func:`train_top_down` passes an :class:`AcquisitionModel`.
    design_space : Box
        Proposal box. Every selected design must lie inside it.
    lower_limits, upper_limits : ndarray of shape (n_outputs,)
        Response limits of this request, one per output. An infinite entry leaves its side
        unbounded. A split-limit request keeps only one finite limit.
    iteration : int
        One-based round number.
    mode : CandidateMode
        ``LIMIT`` or ``EXPLORATION``.
    rng : numpy.random.Generator
        Shared random source of the run.
    measure_index : int or None, default=None
        Zero-based output of this request. None means every output.
    region_lower, region_upper : float or None, default=None
        Region limits of the selected output. None marks an absent side.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None, default=None
        Coordinates evaluated before this request, validated and stored read-only. It holds
        no responses, so it cannot replace the training data of the model.
    allow_repeated_evaluations : bool, default=True
        False asks the strategy to exclude ledger coordinates. The trainers pass their own
        policy.

    Raises
    ------
    ValueError
        If ``allow_repeated_evaluations`` is not bool or the ledger is malformed.
    """

    model: RetainedPredictionModel
    design_space: Box
    lower_limits: FloatArray
    upper_limits: FloatArray
    iteration: int
    mode: CandidateMode
    rng: np.random.Generator
    measure_index: int | None = None
    region_lower: float | None = None
    region_upper: float | None = None
    evaluation_ledger: FloatArray | None = None
    allow_repeated_evaluations: bool = True

    def __post_init__(self) -> None:
        """Validate the repetition policy and store the ledger read-only."""
        if not isinstance(self.allow_repeated_evaluations, bool):
            raise ValueError("allow_repeated_evaluations must be bool")
        if self.evaluation_ledger is not None:
            object.__setattr__(
                self,
                "evaluation_ledger",
                _validated_evaluation_ledger(self.evaluation_ledger, self.design_space),
            )
        ImmutableArrayRecord.__post_init__(self)


class CandidateStrategy(Protocol):
    """Select active-learning candidates for a request."""

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Select designs from the current model and the request context.

        Parameters
        ----------
        request : CandidateRequest
            Model, box, response limits, random source, and evaluation ledger.

        Returns
        -------
        CandidateSelection
            Selected designs inside ``request.design_space``, with optional evidence. The
            trainer validates and evaluates the designs.
        """
        ...


class RegionalSamplingFunction(Protocol):
    """Select designs for one output near its limits or in a predicted response region.

    Limit sampling targets the limit boundaries. Exploration sampling targets the region rule
    of the module docstring. The trainer passes no acquisition settings. A sampler owns its
    settings, such as the ``acquisition_parameters`` of the built-in samplers in
    :mod:`designoptpy.surrogate.sampling`, and the caller binds them as keyword options.
    Each built-in sampler states its fallback when no candidate is predicted in the region.
    """

    def __call__(
        self,
        model: RetainedPredictionModel,
        design_space: Box,
        measure_index: int,
        lower_limit: float | None,
        upper_limit: float | None,
        *,
        rng: np.random.Generator | None = None,
        evaluation_ledger: FloatArray | None = None,
        allow_repeated_evaluations: bool = True,
    ) -> CandidateSelection | FloatArray:
        """Select designs for the requested output and region.

        Parameters
        ----------
        model : RetainedPredictionModel
            Current predictor with its retained observations.
        design_space : Box
            Proposal box.
        measure_index : int
            Zero-based selected output.
        lower_limit, upper_limit : float or None
            Limits of the selected output. None marks an absent side.
        rng : numpy.random.Generator or None, default=None
            Random source of the sampling.
        evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None, default=None
            Coordinates evaluated before this request. The trainer always passes it.
        allow_repeated_evaluations : bool, default=True
            False asks the sampler to exclude ledger coordinates before it ranks candidates.

        Returns
        -------
        CandidateSelection or ndarray of shape (n_candidates, n_dimensions)
            Designs inside ``design_space``, with their evidence. A bare design matrix reports
            no evidence, so every evidence field of its selection is None.
        """
        ...


@dataclass(frozen=True, slots=True)
class RegionalCandidateStrategy:
    """Adapt a :class:`RegionalSamplingFunction` to the :class:`CandidateStrategy` interface.

    Bind the sampler options, such as ``acquisition_parameters``, with
    ``functools.partial`` or a closure. The request supplies the model, the region, the
    generator, the evaluation ledger, and the repetition policy.

    Attributes
    ----------
    sampling_function : RegionalSamplingFunction
        Regional sampler with its options already bound.
    """

    sampling_function: RegionalSamplingFunction

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Call the regional sampler and return its selection.

        Parameters
        ----------
        request : CandidateRequest
            Request with ``measure_index`` set.

        Returns
        -------
        CandidateSelection
            The sampler's selection, unchanged. A bare design matrix becomes a selection whose
            evidence fields are None.

        Raises
        ------
        ValueError
            If ``request.measure_index`` is None, or the sampler returns designs of the wrong
            width or outside the box.

        Notes
        -----
        The adapter does not fill missing evidence with neutral values. A zero gain or a false
        fallback flag would claim facts that the sampler did not report.
        """
        if request.measure_index is None:
            raise ValueError("regional sampling requires a measure_index")
        sample = self.sampling_function(
            request.model,
            request.design_space,
            request.measure_index,
            request.region_lower,
            request.region_upper,
            rng=request.rng,
            evaluation_ledger=request.evaluation_ledger,
            allow_repeated_evaluations=request.allow_repeated_evaluations,
        )
        selection = (
            sample
            if isinstance(sample, CandidateSelection)
            else CandidateSelection(_real_numeric_array(sample, "sampling_function"))
        )
        designs = selection.designs
        if designs.shape[1] != request.design_space.dimension or (
            designs.shape[0] > 0 and not np.all(request.design_space.classify(designs)[0])
        ):
            raise ValueError("regional sampling returned invalid designs")
        return selection


def normal_direction_sampler(
    number_directions: int,
    dimension: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw isotropic nonzero line-search directions.

    Independent standard-normal components give directions with no preferred orientation.
    The function redraws any all-zero row.

    Parameters
    ----------
    number_directions : int
        Number of direction rows.
    dimension : int
        Components per direction.
    rng : numpy.random.Generator
        Random source of the standard-normal draws.

    Returns
    -------
    ndarray of shape (number_directions, dimension)
        Nonzero direction rows, not normalized.
    """

    directions = rng.normal(size=(number_directions, dimension))
    zero = np.linalg.norm(directions, axis=1) == 0.0
    while np.any(zero):
        directions[zero] = rng.normal(size=(int(np.sum(zero)), dimension))
        zero = np.linalg.norm(directions, axis=1) == 0.0
    return _real_numeric_array(directions, "directions")


@dataclass(frozen=True, slots=True)
class DirectionalLineOptimizer:
    """Refine acquisition starts by bounded line searches along random directions.

    Each direction, normalized with ``vector_norm``, defines a line through the start, cut
    to the box. A bounded scalar search maximizes the acquisition on that segment. A start
    is replaced only by a point with a strictly larger acquisition, so the result never
    scores below its start. The counts bound the work; they do not ensure that a sampled
    direction crosses a response boundary.

    Attributes
    ----------
    number_directions : int, default=1
        Positive number of directions searched from each start.
    maximum_iterations : int, default=100
        Positive iteration limit of each bounded scalar search.
    vector_norm : float, default=2.0
        Norm order that normalizes each direction, finite and at least 1.
    direction_sampler : DirectionSampler, default=normal_direction_sampler
        Called as ``direction_sampler(number_directions, dimension, rng)``.

    Raises
    ------
    ValueError
        If a count is not a positive integer, or ``vector_norm`` is below 1 or not finite.
    """

    number_directions: int = 1
    maximum_iterations: int = 100
    vector_norm: float = 2.0
    direction_sampler: DirectionSampler = normal_direction_sampler

    def __post_init__(self) -> None:
        """Validate the counts and the norm order."""
        for name, value in (
            ("number_directions", self.number_directions),
            ("maximum_iterations", self.maximum_iterations),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(self.vector_norm) or self.vector_norm < 1:
            raise ValueError("vector_norm must be finite and at least one")

    def __call__(
        self,
        acquisition: AcquisitionFunction,
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
    ) -> AcquisitionOptimizationResult:
        """Maximize the acquisition along bounded lines through each start.

        Parameters
        ----------
        acquisition : callable
            Acquisition that returns one finite score per design row.
        design_space : Box
            Box that cuts each line.
        starts : ndarray of shape (n_starts, n_dimensions)
            Starting designs inside the box.
        rng : numpy.random.Generator
            Random source passed to the direction sampler.

        Returns
        -------
        AcquisitionOptimizationResult
            Refined starts. ``converged`` is True only when every scalar search reported
            success. The result also counts the predictor rows and the optimizer iterations.

        Raises
        ------
        ValueError
            If the starts, the direction rows, or the acquisition scores are invalid.

        Notes
        -----
        The method divides a copy of each direction by its largest magnitude before it takes
        the norm. Thus a very large or very small finite direction cannot overflow or underflow,
        and the sampler's arrays do not change.
        """
        points = _validate_box_sample(starts, design_space, source="optimizer starts")
        output = points.copy()
        converged = True
        predictor_rows = 0
        optimizer_iterations = 0
        status_codes: list[int] = []
        for index, start in enumerate(points):
            best = start.copy()
            predictor_rows += 1
            start_value = _real_numeric_array(acquisition(best[None, :]), "acquisition").reshape(-1)
            if start_value.shape != (1,) or not np.isfinite(start_value[0]):
                raise ValueError("acquisition must return one finite value per design")
            best_score = float(start_value[0])
            directions = _real_numeric_array(
                self.direction_sampler(
                    self.number_directions,
                    design_space.dimension,
                    rng,
                ),
                "direction_sampler",
            ).copy()
            if directions.shape != (self.number_directions, design_space.dimension):
                raise ValueError("direction_sampler returned an invalid matrix")
            magnitude = np.max(np.abs(directions), axis=1)
            if np.any(~np.isfinite(directions)) or np.any(magnitude <= 0):
                raise ValueError("direction_sampler returned invalid directions")
            # Scale first so a finite ray cannot overflow or underflow in its norm.
            directions /= magnitude[:, None]
            norms = np.linalg.norm(directions, ord=self.vector_norm, axis=1)
            directions /= norms[:, None]
            for direction in directions:
                lower_step = -np.inf
                upper_step = np.inf
                for coordinate, direction_value in enumerate(direction):
                    if direction_value == 0.0:
                        continue
                    first = (design_space.lower[coordinate] - start[coordinate]) / direction_value
                    second = (design_space.upper[coordinate] - start[coordinate]) / direction_value
                    lower_step = max(lower_step, min(first, second))
                    upper_step = min(upper_step, max(first, second))
                if not lower_step < upper_step:
                    continue

                def objective(
                    step: float,
                    current_start: FloatArray = start,
                    current_direction: FloatArray = direction,
                ) -> float:
                    """Return the negative acquisition at ``step`` along the current line."""
                    nonlocal predictor_rows
                    predictor_rows += 1
                    design = current_start + step * current_direction
                    value = _real_numeric_array(
                        acquisition(design[None, :]), "acquisition"
                    ).reshape(-1)
                    if value.shape != (1,) or not np.isfinite(value[0]):
                        raise ValueError("acquisition must return one finite value per design")
                    return -float(value[0])

                result = minimize_scalar(
                    objective,
                    method="bounded",
                    bounds=(lower_step, upper_step),
                    options={"maxiter": self.maximum_iterations},
                )
                converged = converged and bool(result.success)
                optimizer_iterations += int(result.nit)
                status_codes.append(int(result.status))
                candidate = start + float(result.x) * direction
                score = -float(result.fun)
                if score > best_score:
                    best, best_score = candidate, score
            output[index] = best
        return AcquisitionOptimizationResult(
            output,
            converged=converged,
            termination_reason="converged" if converged else "nonconvergence",
            predictor_rows=predictor_rows,
            optimizer_iterations=optimizer_iterations,
            status_codes=tuple(status_codes),
        )


def _select_candidates(
    request: CandidateRequest,
    candidates: FloatArray,
    objective: AcquisitionFunction,
    number_selected: int,
    optimizer: CandidateOptimizer | None,
    save_candidates: bool,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
    region_membership: Callable[[FloatArray], BoolArray] | None = None,
) -> CandidateSelection:
    """Rank the eligible candidates, optionally refine the best, and return the selection.

    Parameters
    ----------
    request : CandidateRequest
        Request context, including the ledger and the repetition policy.
    candidates : ndarray of shape (n_candidates, n_dimensions)
        Validated sampled pool.
    objective : callable
        Acquisition to maximize; one finite score per row.
    number_selected : int
        Positive maximum number of selected rows and of optimizer starts.
    optimizer : CandidateOptimizer or None
        Refinement of the best eligible rows. None refines nothing.
    save_candidates : bool
        True stores the whole pool and its scores in the selection.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Policy for a reported optimizer nonconvergence.
    region_membership : callable or None, default=None
        Region classifier of pool rows. None applies no region.

    Returns
    -------
    CandidateSelection
        Up to ``number_selected`` eligible rows in decreasing score order (ties keep pool
        order), with their scores, the optional pool, the optimizer result, the membership
        labels, and ``used_region_fallback``.

    Raises
    ------
    ValueError
        If a score is not finite or misaligned, or the optimizer returns invalid designs.
    RuntimeError
        If ``nonconvergence="error"`` rejects a reported nonconvergence.

    Notes
    -----
    Without repeats, known coordinates are removed before the optimizer starts and the
    final ranking are chosen, so a known winner cannot hide a lower-scoring novel candidate.
    The saved pool keeps every score. With ``region_membership``, the function prefers
    eligible members of the combined sampled and refined pool. It falls back to the
    ordinary ranking only when that pool has no eligible member.
    """

    def eligible_rows(designs: FloatArray) -> IntArray:
        """Return the increasing indices of selectable rows.

        Without repeats, these are the first copy of each distinct row that is not in the
        ledger. Otherwise every row is selectable.
        """
        if request.allow_repeated_evaluations:
            return np.arange(designs.shape[0])
        # The first copy of a ledger row is removed with all its copies, so taking
        # first copies before the ledger test keeps the same rows.
        eligible = _first_occurrence_mask(designs)
        if request.evaluation_ledger is not None:
            eligible[eligible] = ~_existing_rows(designs[eligible], request.evaluation_ledger)
        return np.flatnonzero(eligible)

    scores = _real_numeric_array(objective(candidates), "objective").reshape(-1)
    if scores.shape != (candidates.shape[0],) or np.any(~np.isfinite(scores)):
        raise ValueError("acquisition must return one finite value per candidate")
    ranked = eligible_rows(candidates)
    optimizer_result = None
    if optimizer is not None and ranked.size:
        # Refine the best eligible rows, then rank the sampled and refined rows together.
        starts = candidates[ranked[np.argsort(-scores[ranked], kind="stable")[:number_selected]]]
        outcome = optimizer(objective, request.design_space, starts, request.rng)
        optimizer_result = outcome if isinstance(outcome, AcquisitionOptimizationResult) else None
        refined = _validate_box_sample(
            accepted_optimizer_designs(
                outcome, request.design_space, nonconvergence=nonconvergence
            ),
            request.design_space,
            source="candidate optimizer",
        )
        refined_scores = _real_numeric_array(objective(refined), "objective").reshape(-1)
        if refined_scores.shape != (refined.shape[0],) or np.any(~np.isfinite(refined_scores)):
            raise ValueError("acquisition returned invalid refined scores")
        candidates = np.vstack((candidates, refined))
        scores = np.concatenate((scores, refined_scores))
        ranked = eligible_rows(candidates)
    membership = None
    used_region_fallback = False
    if region_membership is not None and ranked.size:
        membership = region_membership(candidates)
        used_region_fallback = not bool(np.any(membership[ranked]))
        if not used_region_fallback:
            ranked = ranked[membership[ranked]]
    order = ranked[np.argsort(-scores[ranked], kind="stable")[:number_selected]]
    return CandidateSelection(
        candidates[order],
        scores[order],
        candidates if save_candidates else None,
        scores if save_candidates else None,
        optimizer_result=optimizer_result,
        is_in_requested_region=None if membership is None else membership[order],
        used_region_fallback=used_region_fallback,
    )


def _validate_strategy_options(
    number_candidates: int,
    number_selected: int,
    exploration_factor: float,
    nonconvergence: str,
) -> str:
    """Validate the pool and selection counts, the exploration factor, and the policy.

    Parameters
    ----------
    number_candidates, number_selected : int
        Pool size and selection size; both positive integers.
    exploration_factor : float
        Nonnegative factor; positive infinity is valid.
    nonconvergence : str
        ``"use_candidate"`` or ``"error"``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Returns
    -------
    str
        The canonical nonconvergence policy.

    Raises
    ------
    ValueError
        If a value lies outside its domain.
    """
    for name, value in (
        ("number_candidates", number_candidates),
        ("number_selected", number_selected),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if exploration_factor < 0 or np.isnan(exploration_factor):
        raise ValueError("exploration_factor must be nonnegative or positive infinity")
    return parse_choice(nonconvergence, ("use_candidate", "error"), name="nonconvergence")


@dataclass(frozen=True, slots=True)
class LimitCandidateStrategy:
    """Select the designs with the largest limit-acquisition score.

    The default score, :func:`gaussian_straddle_acquisition`, is a margin. It is positive
    when the band of ``exploration_factor`` predictive standard deviations around the
    predicted mean reaches across the nearer limit. It is not a misclassification
    probability. The strategy takes the largest score over the requested outputs.

    Attributes
    ----------
    sampler : CandidateSampler, default=uniform_design_box_sampler
        Sampler of the candidate pool.
    optimizer : CandidateOptimizer or None, default=None
        Refinement of the best eligible candidates. None refines nothing.
    number_candidates : int, default=1000
        Positive pool size.
    number_selected : int, default=1
        Positive number of selected designs.
    save_candidates : bool, default=False
        True stores the pool and its scores in each selection.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Policy for a reported optimizer nonconvergence: keep the refined candidate, or
        raise ``RuntimeError``.
    acquisition_function : callable, default=gaussian_straddle_acquisition
        Called as ``acquisition_function(prediction, lower, upper, exploration_factor)``. A
        custom function defines its own ranking.
    exploration_factor : float, default=0.0
        Nonnegative weight of the predictive deviation; positive infinity is valid. 0
        favors predicted means nearest a limit, on either side. A positive factor adds
        uncertainty, and infinity selects the largest predictive deviation. An output
        without a finite limit scores the scaled deviation alone. At 0 its zero score can
        dominate the negative scores of bounded outputs and tie the ranking.

    Raises
    ------
    ValueError
        If a count, the exploration factor, or the nonconvergence policy is invalid.
    """

    sampler: CandidateSampler = uniform_design_box_sampler
    optimizer: CandidateOptimizer | None = None
    number_candidates: int = 1_000
    number_selected: int = 1
    save_candidates: bool = False
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate"
    acquisition_function: LimitAcquisitionFunction = gaussian_straddle_acquisition
    exploration_factor: float = 0.0

    def __post_init__(self) -> None:
        """Validate the options and store the canonical nonconvergence policy."""
        object.__setattr__(
            self,
            "nonconvergence",
            _validate_strategy_options(
                self.number_candidates,
                self.number_selected,
                self.exploration_factor,
                self.nonconvergence,
            ),
        )

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Rank the eligible candidates by the limit-acquisition score.

        Parameters
        ----------
        request : CandidateRequest
            Current model, box, response limits, and evaluation ledger.

        Returns
        -------
        CandidateSelection
            Up to ``number_selected`` eligible designs, including optimizer refinements, in
            decreasing score order, with their scores.

        Raises
        ------
        ValueError
            If the sampler, the prediction, the acquisition, or the optimizer returns invalid
            data.
        RuntimeError
            If ``nonconvergence="error"`` rejects a reported nonconvergence.
        """
        candidates = _validate_box_sample(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
            source="candidate sampler",
        )

        def acquisition(designs: FloatArray) -> FloatArray:
            """Return the limit-acquisition score of each design for the requested outputs."""
            lower = request.lower_limits
            upper = request.upper_limits
            if request.measure_index is None:
                prediction = validate_prediction_batch(
                    _acquisition_prediction(request.model, designs),
                    designs.shape[0],
                    request.lower_limits.size,
                )
            else:
                # Predict only the requested output when the model supports it.
                index = request.measure_index
                prediction = validate_prediction_batch(
                    _acquisition_prediction(request.model, designs, index), designs.shape[0], 1
                )
                lower = lower[index : index + 1]
                upper = upper[index : index + 1]
            return self.acquisition_function(
                prediction,
                lower,
                upper,
                self.exploration_factor,
            )

        return _select_candidates(
            request,
            candidates,
            acquisition,
            self.number_selected,
            self.optimizer,
            self.save_candidates,
            self.nonconvergence,
        )


@dataclass(frozen=True, slots=True)
class ExplorationCandidateStrategy:
    """Select the designs with the largest predictive deviation, or the largest maximin distance.

    A model with standard deviations ranks by the largest deviation over the requested
    outputs. A point-prediction model returns means without uncertainty. It ranks by
    maximin distance: the distance from a candidate to its nearest training design, with
    each coordinate divided by the box length (1 for a zero-length side). Without
    uncertainty and without training designs, every candidate scores 1.

    With ``measure_index`` set, the strategy prefers eligible candidates predicted in the
    request region, across the combined sampled and refined pool. If eligible candidates
    exist but none is in the region, it ranks them by the ordinary scores and records
    ``used_region_fallback=True`` and false membership labels. If no eligible candidate
    remains, it returns an empty selection without fallback.

    Attributes
    ----------
    sampler : CandidateSampler, default=uniform_design_box_sampler
        Sampler of the candidate pool.
    optimizer : CandidateOptimizer or None, default=None
        Refinement of the best eligible candidates. None refines nothing.
    number_candidates : int, default=1000
        Positive pool size.
    number_selected : int, default=1
        Positive number of selected designs.
    save_candidates : bool, default=False
        True stores the pool and its scores in each selection.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Policy for a reported optimizer nonconvergence: keep the refined candidate, or
        raise ``RuntimeError``.

    Raises
    ------
    ValueError
        If a count or the nonconvergence policy is invalid.
    """

    sampler: CandidateSampler = uniform_design_box_sampler
    optimizer: CandidateOptimizer | None = None
    number_candidates: int = 1_000
    number_selected: int = 1
    save_candidates: bool = False
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate"

    def __post_init__(self) -> None:
        """Validate the options and store the canonical nonconvergence policy."""
        object.__setattr__(
            self,
            "nonconvergence",
            _validate_strategy_options(
                self.number_candidates, self.number_selected, 0.0, self.nonconvergence
            ),
        )

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Rank the eligible candidates by uncertainty or maximin distance.

        Parameters
        ----------
        request : CandidateRequest
            Current model, box, optional output and region, and evaluation ledger.

        Returns
        -------
        CandidateSelection
            Up to ``number_selected`` eligible designs in decreasing score order. With
            ``measure_index`` set, the selection also holds the membership labels and
            ``used_region_fallback``.

        Raises
        ------
        ValueError
            If ``measure_index`` is set but both region limits are None, or ``region_lower``
            exceeds ``region_upper``. If the sampler, the prediction, or the optimizer returns
            invalid data.
        RuntimeError
            If ``nonconvergence="error"`` rejects a reported nonconvergence.
        """
        candidates = _validate_box_sample(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
            source="candidate sampler",
        )

        def acquisition(designs: FloatArray) -> FloatArray:
            """Return the predictive deviation, or the maximin distance, of each design."""
            if request.measure_index is None:
                prediction = validate_prediction_batch(
                    _acquisition_prediction(request.model, designs),
                    designs.shape[0],
                    request.lower_limits.size,
                )
            else:
                # Predict only the requested output when the model supports it.
                prediction = validate_prediction_batch(
                    _acquisition_prediction(request.model, designs, request.measure_index),
                    designs.shape[0],
                    1,
                )
            if prediction.standard_deviation is not None:
                if request.measure_index is None:
                    scores = np.max(prediction.standard_deviation, axis=1)
                else:
                    scores = prediction.standard_deviation[:, 0].copy()
            else:
                training = request.model.design_samples
                if training is None or training.shape[0] == 0:
                    scores = np.ones(designs.shape[0])
                else:
                    # Fixed design-space lengths set the distance scale here; core
                    # select_max_distance rescales by the pooled-point bounding box, and using it
                    # would change the candidates that this route selects.
                    scale = np.where(
                        request.design_space.lengths > 0, request.design_space.lengths, 1.0
                    )
                    scores = _minimum_scaled_distance(designs, training, scale)
            if request.measure_index is not None:
                valid, _ = _region_membership_and_margin(
                    prediction.mean[:, 0],
                    request.region_lower,
                    request.region_upper,
                )
                # The penalty can change scores only when the rows mix members and
                # nonmembers, so the ledger test runs only then (never for one row).
                if np.any(valid) and not np.all(valid):
                    eligible = np.ones(designs.shape[0], dtype=bool)
                    if (
                        not request.allow_repeated_evaluations
                        and request.evaluation_ledger is not None
                    ):
                        eligible = ~_existing_rows(designs, request.evaluation_ledger)
                    if np.any(valid & eligible):
                        scores[~valid] = -np.finfo(float).max
            return scores

        def region_membership(designs: FloatArray) -> BoolArray:
            """Return True where the predicted selected mean lies in the request region.

            The selector classifies the whole combined pool, so separate refinement batches cannot
            cause a false fallback.
            """
            assert request.measure_index is not None
            # Predict only the mean of the selected output, as fast as the model allows.
            mean = _selected_mean(request.model, designs, request.measure_index)
            membership, _ = _region_membership_and_margin(
                mean, request.region_lower, request.region_upper
            )
            return membership

        return _select_candidates(
            request,
            candidates,
            acquisition,
            self.number_selected,
            self.optimizer,
            self.save_candidates,
            self.nonconvergence,
            region_membership if request.measure_index is not None else None,
        )


@dataclass(frozen=True, slots=True, eq=False)
class TopDownIteration(ImmutableArrayRecord):
    """Record of one round that requested proposals.

    Attributes
    ----------
    iteration : int
        One-based round number.
    mode : CandidateMode
        ``EXPLORATION`` when the round made exploration requests, otherwise ``LIMIT``.
    selected_designs : ndarray of shape (n_evaluated, n_dimensions)
        Designs evaluated in this round, after the novelty filter and the budget
        truncation.
    selected_measures : ndarray of shape (n_evaluated, n_measures)
        Responses of ``selected_designs``, as the measure function returned them. Signed
        infinity marks a rejected design, which the model update left out.
    acquisition : ndarray of shape (n_evaluated,)
        Acquisition value of each evaluated design. NaN marks a design whose strategy
        computed no value, such as a distance ranking. NaN, not 0, marks it, because 0 is a
        valid acquisition value.
    candidate_selections : tuple of CandidateSelection
        Every strategy selection of the round, in request order, with its evidence.
    model_before_update : SurrogateModel or None, default=None
        Deep copy of the model before this round's update, when the snapshot policy keeps
        it. None in a round without an update.
    performance, physical_feasibility : ndarray or None, default=None
        Bottom-up performance and physical feasibility measures of the evaluated designs.
        Only :func:`train_top_down_mapping` sets them, in a round that evaluated designs.
    response_metadata : object, default=None
        Response metadata of the evaluation, set as ``performance`` is.
    model_parameters_before_update : object or None, default=None
        Parameter snapshot before this round's update, when the snapshot policy keeps it.
        None in a round without an update.
    skipped_repeated_evaluations : int, default=0
        Distinct proposals that the ledger already held and that the round skipped. 0
        when repeats are allowed.
    repeated_evaluations : int, default=0
        Evaluated designs that the ledger already held. 0 when repeats are not allowed.
    """

    iteration: int
    mode: CandidateMode
    selected_designs: FloatArray
    selected_measures: FloatArray
    acquisition: FloatArray
    candidate_selections: tuple[CandidateSelection, ...]
    model_before_update: SurrogateModel | None = None
    performance: FloatArray | None = None
    physical_feasibility: FloatArray | None = None
    response_metadata: object = None
    model_parameters_before_update: object | None = None
    skipped_repeated_evaluations: int = 0
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class TopDownActiveLearningResult(ImmutableArrayRecord):
    """Result of :func:`train_top_down` and :func:`train_top_down_mapping`.

    Attributes
    ----------
    model : SurrogateModel or None
        Final model. None when :func:`train_top_down` received an empty initial design
        matrix.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Training designs of the final model: the initial or resumed rows, then the
        evaluated rows of each round. A rejected design is in the records and the ledger,
        not here.
    measures : ndarray of shape (n_samples, n_outputs)
        Finite responses paired with ``design_samples``.
    lower_limits, upper_limits : ndarray of shape (n_outputs,)
        Normalized response limits. An omitted lower limit is ``-inf``, an omitted upper
        limit is ``+inf``, and NaN becomes the infinite absent limit.
    initial_rng_state : mapping
        Random-generator state before the first draw.
    iterations : tuple of TopDownIteration
        Records of the rounds that requested proposals, including rounds that evaluated
        nothing. Empty when ``retain_trace`` is False.
    design_space : Box or None, default=None
        Proposal box.
    initial_designs : ndarray or None, default=None
        Initial training designs. :func:`train_top_down` reports the evaluated initial rows
        or the training designs of a resumed model. :func:`train_top_down_mapping` reports
        an empty matrix after a resumed model.
    initial_performance, initial_physical_feasibility : ndarray or None, default=None
        Initial bottom-up performance and physical feasibility measures. Only
        :func:`train_top_down_mapping` sets them; None after a resumed model.
    initial_response_metadata : object, default=None
        Initial response metadata. Only :func:`train_top_down_mapping` sets it.
    measure_choice : str, int, or None, default=None
        Canonical measure choice of :func:`train_top_down_mapping`, such as
        ``"physical-feasibility"``. None in a :func:`train_top_down` result.
    model_type : {"gaussian", "point-prediction"} or None, default=None
        Model type of :func:`train_top_down_mapping`. None in a :func:`train_top_down`
        result.
    snapshot_policy : ActiveLearningSnapshotPolicy, default=ActiveLearningSnapshotPolicy()
        Effective retention policy.
    evaluated_rows : int, default=0
        New expensive evaluations, including initialization. Resumed observations do not
        count.
    stop_reason : LearningStopReason, default=LearningStopReason.ITERATIONS_COMPLETED
        The rule that stopped the run. :class:`LearningStopReason` states each meaning.
    model_fits : int, default=0
        Initial fit plus model updates in this run.
    effective_options : LearningRunOptions or None, default=None
        Effective shared stop controls and route options.
    completed_rounds : int, default=0
        Rounds that evaluated at least one design and updated the model, counted also
        without a retained trace.
    proposal_rounds : int, default=0
        Rounds that called at least one candidate strategy, counted also without a retained
        trace. The count includes rounds that evaluated nothing and excludes skipped rounds,
        which call no strategy and make no record. With ``retain_trace=True`` it equals
        ``len(iterations)``, and ``proposal_rounds - completed_rounds`` counts the requesting
        rounds without a novel design.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None, default=None
        Distinct known coordinates: the training designs and every design evaluated in this
        run, including rejected designs.
    final_checkpoint : TopDownIteration or None, default=None
        Record of the final model update with its pre-update state, also without a
        retained trace. It is set when the snapshot policy requests final retention, as the
        default full-model policy does. It is None in metrics-only mode, with
        ``retain_final=False``, or when no update runs. Rounds without a novel design can
        follow the final update. A sparse policy then keeps its pending pre-update state,
        and this field is a copy of the final update's record with that state. The record
        in ``iterations`` and the streamed record keep the cadence decision.
    elapsed_seconds : float or None, default=None
        Wall-clock time of the whole call, including initialization and, for
        :func:`train_top_down_mapping`, the initial sampling. None only in a record that a
        caller built directly.
    """

    model: SurrogateModel | None
    design_samples: FloatArray
    measures: FloatArray
    lower_limits: FloatArray
    upper_limits: FloatArray
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[TopDownIteration, ...]
    design_space: Box | None = None
    initial_designs: FloatArray | None = None
    initial_performance: FloatArray | None = None
    initial_physical_feasibility: FloatArray | None = None
    initial_response_metadata: object = None
    measure_choice: str | int | None = None
    model_type: TopDownModelType | None = None
    snapshot_policy: ActiveLearningSnapshotPolicy = field(
        default_factory=ActiveLearningSnapshotPolicy
    )
    evaluated_rows: int = 0
    stop_reason: LearningStopReason = LearningStopReason.ITERATIONS_COMPLETED
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    completed_rounds: int = 0
    proposal_rounds: int = 0
    evaluation_ledger: FloatArray | None = None
    final_checkpoint: TopDownIteration | None = None
    elapsed_seconds: float | None = None


def train_top_down(
    model_factory: ModelFactory,
    measure_function: MeasureFunction,
    initial_designs: FloatArray,
    design_space: Box,
    *,
    lower_limits: ArrayLike | None = None,
    upper_limits: ArrayLike | None = None,
    iterations: int = 30,
    limit_strategy: CandidateStrategy | None = None,
    exploration_strategy: CandidateStrategy | None = None,
    individual_limit_cadence: int | float | None = 3,
    pure_exploration_cadence: int | float | None = None,
    initial_model: SurrogateModel | None = None,
    training_weight_function: TrainingWeightFunction | None = None,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    rng: np.random.Generator | int | None = None,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
    stop_without_progress: bool = False,
    retain_trace: bool = True,
    trace_sink: Callable[[TopDownIteration], None] | None = None,
    _record_enricher: Callable[[TopDownIteration], TopDownIteration] | None = None,
) -> TopDownActiveLearningResult:
    """Train a surrogate by alternating limit and exploration requests.

    The function evaluates the novel initial designs, fits a model, and runs ``iterations``
    rounds. The module docstring describes the rounds, the evaluation ledger, rejected
    designs, weighted fits, and the progress records. By default only the iteration count
    and the evaluation budget stop the run.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory of an unfitted surrogate. A new run calls it after the
        novelty filter and before the initial evaluation. Thus a factory error or an
        unsupported weighted model costs no expensive evaluation.
    measure_function : callable
        Maps designs of shape ``(n_samples, n_dimensions)`` to measures of shape
        ``(n_samples, n_measures)``. NaN raises ``ValueError``. Signed infinity marks a
        rejected design.
    initial_designs : ndarray of shape (n_initial, n_dimensions)
        Initial designs inside ``design_space``. Ignored when ``initial_model`` is
        supplied. An empty ``(0, n_dimensions)`` matrix returns model None with the stop
        reason ``no-novel-designs``.
    design_space : Box
        Box of the initial and the proposed designs.
    lower_limits, upper_limits : array_like or None, default=None
        Scalar or per-measure response limits. None or NaN leaves its side unbounded.
        Without any finite limit, limit rounds request nothing, so with the default
        cadences the run evaluates only the initial designs.
    iterations : int, default=30
        Number of rounds, at least 0.
    limit_strategy, exploration_strategy : CandidateStrategy or None, default=None
        Candidate strategies. None selects :class:`LimitCandidateStrategy` and
        :class:`ExplorationCandidateStrategy` with their defaults.
    individual_limit_cadence : int, inf, or None, default=3
        Positive cadence of the split-limit rounds. The other rounds make combined-limit
        requests. Infinity keeps only combined-limit rounds. None disables all limit
        requests.
    pure_exploration_cadence : int, inf, or None, default=None
        Positive cadence of the exploration requests, which supplement the limit requests.
        Infinity or None disables them. A round for which neither cadence schedules a
        request is skipped with a warning and makes no record.
    initial_model : SurrogateModel or None, default=None
        Fitted model to resume. Its training data replace ``initial_designs`` and can lie
        outside ``design_space``. It keeps its fit until the first update.
    training_weight_function : callable or None, default=None
        Rule for the observation weights of every fit. None fits and updates without
        weights. The trainer calls
        ``training_weight_function(measures, lower_limits, upper_limits)`` before each fit
        and passes the result to the model's ``fit`` as ``sample_weight``:

        - ``measures`` is a new float64 array of shape ``(n_rows, n_measures)`` with the
          selected measures of the fit rows, in fit order. At the initial fit, the rows are
          the evaluated initial rows in evaluation order. At each update, the rows are the
          model's training rows in their stored order, followed by the rows evaluated in
          this round.
        - ``lower_limits`` and ``upper_limits`` are copies of the normalized limits of the
          result.
        - The function returns one weight per fit row, with shape ``(n_rows,)`` or
          ``(n_rows, 1)``. The trainer sets the weight of a rejected design to 0. The model
          checks the other weights; ``PolynomialSurrogate`` requires finite nonnegative
          weights with at least one positive weight.

        The model's ``fit`` must accept the keyword ``sample_weight``.
        ``PolynomialSurrogate``, ``LinearSurrogate``, and ``SklearnRegressorSurrogate``
        accept it; ``GaussianProcessSurrogate``, ``CascadeForwardSurrogate``, and
        ``NonlinearSurrogate`` do not. The trainer checks the signature of a resumed model
        before any work and of a new model before the initial evaluation.
        ``SklearnRegressorSurrogate`` forwards the weights to its estimator, so an estimator
        without ``sample_weight`` raises inside the initial fit, after the initial
        evaluation. Each weighted update is a complete refit through ``fit``, so a model
        option that saves work between updates, such as
        ``SklearnRegressorSurrogate.search_interval``, does not apply.
    snapshot_policy : ActiveLearningSnapshotPolicy or None, default=None
        Retention policy of model state. None keeps the model before every update.
        ``ActiveLearningSnapshotPolicy(SnapshotMode.METRICS_ONLY)`` keeps no model copy.
        The policy cadence counts completed updates, and a round without an update keeps no
        snapshot. The update of the last round that requests proposals is the final update.
        :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost of each
        mode.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the strategies. An int seeds ``numpy.random.default_rng``.
    allow_repeated_evaluations : bool, default=False
        False evaluates only designs that are not in the ledger, also among the initial
        rows. True collects repeated observations, for example of a noisy function. A
        resumed run starts the ledger from the model's training rows only, so it can
        evaluate a design again whose earlier response was not retained.
    max_evaluations : int or None, default=None
        Limit of new expensive evaluations, at least 0, including initialization. Resumed
        observations do not count. The run truncates the last batch to the remaining
        budget. None sets no limit. A new run with 0 raises ``ValueError``, because the
        initial fit needs an evaluation.
    stop_without_progress : bool, default=False
        True stops the run after a round that requested proposals but found no novel
        design, with the stop reason ``no-novel-designs``. A round without a scheduled
        request never triggers the stop. Tradeoff: the stop saves the work of later rounds,
        but they draw new pools and can use other strategies. An early stop can therefore
        miss designs and leave a less accurate model.
    retain_trace : bool, default=True
        True stores every :class:`TopDownIteration` in the result. With
        ``save_candidates=True``, a built-in strategy also stores its pool and scores,
        about ``8 * number_candidates * (n_dimensions + 1)`` bytes per request.
    trace_sink : callable or None, default=None
        Called with the record of each round that requested proposals, as the round ends.
        Set ``retain_trace=False`` to stream records without storing them.
    _record_enricher : callable or None, default=None
        Internal hook of :func:`train_top_down_mapping` that adds the bottom-up measures to
        each record before retention and streaming.

    Returns
    -------
    TopDownActiveLearningResult
        Final model, training data, normalized limits, counts, stop reason, and the
        retained records.

    Raises
    ------
    ValueError
        If a control, a sampled or predicted batch, or an evaluated measure is invalid. If a
        measure holds NaN. If a fit or an update batch has no finite row. If
        ``training_weight_function`` does not return one real weight per fit row, or the
        model rejects the weights.
    TypeError
        If ``snapshot_policy``, ``retain_trace``, or ``stop_without_progress`` has the
        wrong type. If ``training_weight_function`` is neither callable nor None, or the
        model's ``fit`` accepts no ``sample_weight``.
    """

    started = time.perf_counter()
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if not isinstance(stop_without_progress, bool):
        raise TypeError("stop_without_progress must be bool")
    if training_weight_function is not None and not callable(training_weight_function):
        raise TypeError("training_weight_function must be callable or None")
    if training_weight_function is not None and initial_model is not None:
        _require_sample_weight_support(initial_model)
    resolved_snapshot_policy = _resolve_snapshot_policy(snapshot_policy)
    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    effective = _learning_run_options(
        iterations,
        0,
        max_evaluations=max_evaluations,
        allow_repeated_evaluations=allow_repeated_evaluations,
        retain_trace=retain_trace,
        initial_rng_state=initial_rng_state,
        route_options={
            "snapshot_policy": resolved_snapshot_policy,
            "individual_limit_cadence": individual_limit_cadence,
            "pure_exploration_cadence": pure_exploration_cadence,
            "stop_without_progress": stop_without_progress,
            "training_weight_function": training_weight_function,
        },
    )
    for name, cadence in (
        ("individual_limit_cadence", individual_limit_cadence),
        ("pure_exploration_cadence", pure_exploration_cadence),
    ):
        if cadence is not None and (
            isinstance(cadence, bool)
            or np.isnan(cadence)
            or cadence <= 0
            or (np.isfinite(cadence) and int(cadence) != cadence)
        ):
            raise ValueError(f"{name} must be positive or None")
    limit_selector = LimitCandidateStrategy() if limit_strategy is None else limit_strategy
    exploration_selector = (
        ExplorationCandidateStrategy() if exploration_strategy is None else exploration_strategy
    )

    # Initialize: evaluate the distinct initial rows and fit, or resume a fitted model.
    evaluated_rows, fits = 0, 0
    if initial_model is None:
        supplied = _real_numeric_array(initial_designs, "initial_designs")
        designs = (
            supplied
            if supplied.shape == (0, design_space.dimension)
            else _validate_box_sample(supplied, design_space, source="initial_designs")
        )
        designs = _eligible_evaluation_rows(
            designs,
            np.empty((0, design_space.dimension), dtype=np.float64),
            allow_repeated_evaluations,
        )
        designs = designs[: _initial_evaluation_count(effective, designs.shape[0])]
        if not designs.shape[0]:
            # An empty initial matrix leaves nothing to fit: no novel design exists.
            lower, upper = _response_limits(lower_limits, upper_limits)
            return TopDownActiveLearningResult(
                None,
                designs,
                np.empty((0, lower.size)),
                lower,
                upper,
                initial_rng_state,
                (),
                design_space,
                designs,
                stop_reason=LearningStopReason.NO_NOVEL_DESIGNS,
                effective_options=effective,
                evaluation_ledger=designs,
                elapsed_seconds=time.perf_counter() - started,
            )
        # Create and check the model before the expensive evaluation, so a factory error
        # or a model without weight support costs no evaluation.
        model = model_factory()
        if training_weight_function is not None:
            _require_sample_weight_support(model)
        evaluation_started = time.perf_counter()
        measures = _evaluate_measure(measure_function, designs)
        lower, upper = _response_limits(lower_limits, upper_limits, measures.shape[1])
        fitting_started = time.perf_counter()
        # The fit leaves out a row whose response is infinite (a rejected design).
        if training_weight_function is None:
            model = model.fit(designs, measures)
        else:
            # _require_sample_weight_support checked that fit accepts this keyword. The
            # SurrogateModel protocol does not declare it, so a mapping passes it.
            weighted: dict[str, object] = {
                "sample_weight": _training_weights(training_weight_function, measures, lower, upper)
            }
            model = model.fit(designs, measures, **weighted)
        evaluated_rows, fits = designs.shape[0], 1
        _LOGGER.info(
            "Initial model fitted: new evaluations %d; evaluation %.3g s, fitting %.3g s",
            evaluated_rows,
            fitting_started - evaluation_started,
            time.perf_counter() - fitting_started,
        )
    else:
        designs, measures = _model_training_data(initial_model)
        if designs.shape[1] != design_space.dimension:
            raise ValueError("initial_model design dimension does not match design_space")
        lower, upper = _response_limits(lower_limits, upper_limits, measures.shape[1])
        # A resumed model keeps its fit until the first update.
        model = initial_model
    # In-run ledger: the training rows and every evaluated row.
    known = _stable_unique_rows(designs)
    initial_design_data = designs
    # The result training data are the rows that the model fitted, so a rejected design
    # stays in the ledger and in the records but not in the training data.
    designs, measures = _model_training_data(model, "model")

    def requests_proposals(round_number: int) -> bool:
        """Return True when the cadences schedule at least one candidate request in a round.

        Split-limit and combined-limit rounds both request every output with a finite limit.
        An exploration round requests at least the interval of every output.
        """
        limit_round = individual_limit_cadence is not None and bool(
            np.any(np.isfinite(lower)) or np.any(np.isfinite(upper))
        )
        exploration_round = (
            pure_exploration_cadence is not None
            and round_number % pure_exploration_cadence == 0
            and measures.shape[1] > 0
        )
        return limit_round or exploration_round

    # The last requesting round is the final round when no other stop rule ends the run
    # earlier, so its update keeps the final snapshot. Search downward: the scan stops at
    # the first match, usually the last iteration.
    last_requesting_round = next(
        (number for number in range(iterations, 0, -1) if requests_proposals(number)), 0
    )

    history = _RoundHistory[TopDownIteration](
        retain_trace, trace_sink, resolved_snapshot_policy.retain_final
    )
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    # Rounds that call a strategy, counted also without a retained trace.
    proposal_rounds = 0
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows)
        if budget_stop is not None:
            stop_reason = budget_stop
            break
        # A round without a scheduled request is skipped with a warning:
        # no strategy was asked for a design, so the round makes no record.
        if not requests_proposals(iteration):
            _LOGGER.warning("No candidate request scheduled. Skipping iteration %d.", iteration)
            continue
        _LOGGER.info("Starting iteration %d...", iteration)
        proposal_started = time.perf_counter()
        proposal_rounds += 1
        # Every request of this round shares the model and the ledger.
        request = functools.partial(
            CandidateRequest,
            model=AcquisitionModel(model),
            design_space=design_space,
            iteration=iteration,
            rng=generator,
            evaluation_ledger=known,
            allow_repeated_evaluations=allow_repeated_evaluations,
        )

        # Select limit candidates. A split-limit round requests each finite limit alone;
        # another limit round requests every bounded output with both of its limits.
        selections: list[CandidateSelection] = []
        if individual_limit_cadence is not None and iteration % individual_limit_cadence == 0:
            # Sample finite upper limits before finite lower limits.
            for measure_index in range(measures.shape[1]):
                if np.isfinite(upper[measure_index]):
                    request_upper = np.full_like(upper, np.inf)
                    request_upper[measure_index] = upper[measure_index]
                    selections.append(
                        limit_selector(
                            request(
                                mode=CandidateMode.LIMIT,
                                lower_limits=np.full_like(lower, -np.inf),
                                upper_limits=request_upper,
                                measure_index=measure_index,
                                region_upper=float(upper[measure_index]),
                            )
                        )
                    )
            for measure_index in range(measures.shape[1]):
                if np.isfinite(lower[measure_index]):
                    request_lower = np.full_like(lower, -np.inf)
                    request_lower[measure_index] = lower[measure_index]
                    selections.append(
                        limit_selector(
                            request(
                                mode=CandidateMode.LIMIT,
                                lower_limits=request_lower,
                                upper_limits=np.full_like(upper, np.inf),
                                measure_index=measure_index,
                                region_lower=float(lower[measure_index]),
                            )
                        )
                    )
        elif individual_limit_cadence is not None:
            for measure_index in range(measures.shape[1]):
                if np.isfinite(lower[measure_index]) or np.isfinite(upper[measure_index]):
                    selections.append(
                        limit_selector(
                            request(
                                mode=CandidateMode.LIMIT,
                                lower_limits=lower,
                                upper_limits=upper,
                                measure_index=measure_index,
                                region_lower=float(lower[measure_index]),
                                region_upper=float(upper[measure_index]),
                            )
                        )
                    )

        # Supplemental exploration requests the interval and each one-sided exterior.
        do_exploration = (
            pure_exploration_cadence is not None and iteration % pure_exploration_cadence == 0
        )
        if do_exploration:
            for measure_index in range(measures.shape[1]):
                regions: list[tuple[float | None, float | None]] = [
                    (float(lower[measure_index]), float(upper[measure_index]))
                ]
                if np.isfinite(upper[measure_index]):
                    regions.append((None, float(upper[measure_index])))
                if np.isfinite(lower[measure_index]):
                    regions.append((float(lower[measure_index]), None))
                for region_lower, region_upper in regions:
                    selections.append(
                        exploration_selector(
                            request(
                                mode=CandidateMode.EXPLORATION,
                                lower_limits=lower,
                                upper_limits=upper,
                                measure_index=measure_index,
                                region_lower=region_lower,
                                region_upper=region_upper,
                            )
                        )
                    )
        for selection in selections:
            if selection.designs.shape[1] != design_space.dimension or not np.all(
                design_space.classify(selection.designs)[0]
            ):
                raise ValueError("candidate strategy returned out-of-bounds or wrong-width designs")

        # Evaluate novel proposals within the budget; decide finality before the update.
        proposed = (
            np.vstack([selection.designs for selection in selections])
            if selections
            else np.empty((0, design_space.dimension))
        )
        # NaN marks a design whose strategy computed no acquisition value.
        acquisition = (
            np.concatenate(
                [
                    np.full(selection.designs.shape[0], np.nan)
                    if selection.acquisition is None
                    else selection.acquisition
                    for selection in selections
                ]
            )
            if selections
            else np.empty(0)
        )
        rows, known_count = _rows_to_evaluate(
            proposed,
            known,
            allow_repeated_evaluations,
            _remaining_evaluations(effective, evaluated_rows),
        )
        proposed, acquisition = proposed[rows], acquisition[rows]
        proposal_seconds = time.perf_counter() - proposal_started
        is_final = (
            _is_final_round(
                effective,
                iteration,
                evaluated_rows,
                proposed.shape[0],
                stop_without_progress=stop_without_progress,
            )
            or iteration == last_requesting_round
        )
        parameters_before: object | None = None
        model_before: SurrogateModel | None = None
        evaluation_seconds = fitting_seconds = 0.0
        if proposed.shape[0]:
            # Only an update keeps a snapshot: the cadence counts completed updates.
            # With retain_final, the history also holds the state of an update that the
            # cadence skips, in case empty rounds end the run.
            parameters_before, model_before = history.snapshot_before_update(
                resolved_snapshot_policy, model, iterations, actual_final=is_final
            )
            # A row with an infinite response stays in the record; the update leaves it
            # out of the fit and raises only when no new row is finite.
            evaluation_started = time.perf_counter()
            selected_measures = _evaluate_measure(measure_function, proposed, measures.shape[1])
            evaluation_seconds = time.perf_counter() - evaluation_started
            known = _stable_unique_rows(np.vstack((known, proposed)))
            fitting_started = time.perf_counter()
            if training_weight_function is None:
                model = model.update(proposed, selected_measures)
            else:
                # A weighted update refits the retained rows followed by the new rows, so
                # every weight follows the fit order. As in update, the new batch needs a
                # finite row.
                _training_matrices(proposed, selected_measures)
                fit_designs = np.vstack((designs, proposed))
                fit_measures = np.vstack((measures, selected_measures))
                weighted = {
                    "sample_weight": _training_weights(
                        training_weight_function, fit_measures, lower, upper
                    )
                }
                model = model.fit(fit_designs, fit_measures, **weighted)
            fitting_seconds = time.perf_counter() - fitting_started
            designs, measures = _model_training_data(model, "model")
            evaluated_rows += proposed.shape[0]
            fits += 1
        else:
            # Keep the record. By default the run continues, because a later round can use
            # another sampler; stop_without_progress stops after this record instead.
            _LOGGER.warning(
                "No new points to evaluate found in iteration %d. %s.",
                iteration,
                "Stopping" if stop_without_progress else "Continuing",
            )
            selected_measures = np.empty((0, measures.shape[1]), dtype=float)
        record = TopDownIteration(
            iteration,
            CandidateMode.EXPLORATION if do_exploration else CandidateMode.LIMIT,
            proposed,
            selected_measures,
            acquisition,
            tuple(selections),
            model_before,
            model_parameters_before_update=parameters_before,
            skipped_repeated_evaluations=0 if allow_repeated_evaluations else known_count,
            repeated_evaluations=known_count if allow_repeated_evaluations else 0,
        )
        if _record_enricher is not None:
            record = _record_enricher(record)
        history.add(
            record,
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
        if stop_without_progress and not proposed.shape[0]:
            stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
            break
    _LOGGER.info("Completed %d rounds; %s", history.completed_rounds, stop_reason.value)
    return TopDownActiveLearningResult(
        model,
        designs,
        measures,
        lower,
        upper,
        initial_rng_state,
        tuple(history.records),
        design_space,
        initial_design_data,
        snapshot_policy=resolved_snapshot_policy,
        evaluated_rows=evaluated_rows,
        stop_reason=stop_reason,
        model_fits=fits,
        effective_options=effective,
        completed_rounds=history.completed_rounds,
        proposal_rounds=proposal_rounds,
        evaluation_ledger=known,
        final_checkpoint=history.final_checkpoint,
        elapsed_seconds=time.perf_counter() - started,
    )


def _configured_regional_strategy(
    function: ConfigurableRegionalSamplingFunction,
    common_options: Mapping[str, object],
    route_options: Mapping[str, object],
) -> RegionalCandidateStrategy:
    """Bind the merged sampling options to a regional sampler and adapt it to a strategy.

    Parameters
    ----------
    function : ConfigurableRegionalSamplingFunction
        Regional sampler with the call interface of :class:`RegionalSamplingFunction`, plus
        the options that the strategy binds.
    common_options, route_options : mapping
        Keyword options for every route and for this route only.

    Returns
    -------
    RegionalCandidateStrategy
        Strategy that calls ``function`` with the request arguments and the merged options.

    Notes
    -----
    Route options replace common options of the same name. The merged dictionary is a
    shallow copy: nested values stay shared with the caller. An option that repeats a
    request keyword raises ``TypeError`` at the call.
    """
    options = {**common_options, **route_options}

    def sample(*arguments: object, **keywords: object) -> CandidateSelection | FloatArray:
        """Call the sampler with the request arguments, bound options, and request keywords."""
        return function(*arguments, **options, **keywords)

    return RegionalCandidateStrategy(sample)


def _initial_region(value: Box | FloatArray | None, design_space: Box) -> Box:
    """Resolve the initial sampling box inside the design space.

    Parameters
    ----------
    value : Box, ndarray of shape (2, n_dimensions), or None
        Initial region; an array holds the lower and the upper bounds. None selects the
        design space.
    design_space : Box
        Permitted design domain.

    Returns
    -------
    Box
        Validated initial region, not grown. The caller applies the growth.

    Raises
    ------
    ValueError
        If ``new_model_initial_region`` has the wrong shape, nonfinite bounds, or bounds
        outside the design space.
    """
    if value is None:
        return design_space
    if isinstance(value, Box):
        region = value
    else:
        array = _real_numeric_array(value, "value")
        if array.shape != (2, design_space.dimension) or np.any(~np.isfinite(array)):
            raise ValueError("new_model_initial_region must have shape (2, dimension)")
        region = Box(array[0], array[1])
    if (
        region.dimension != design_space.dimension
        or np.any(region.lower < design_space.lower)
        or np.any(region.upper > design_space.upper)
    ):
        raise ValueError("new_model_initial_region must lie inside the design space")
    return region


def train_top_down_mapping(
    bottom_up_mapping: BottomUpMapping | Callable[[FloatArray], object],
    design_space_lower: FloatArray,
    design_space_upper: FloatArray,
    lower_limits: ArrayLike | None = None,
    upper_limits: ArrayLike | None = None,
    *,
    model_type: TopDownModelType = "gaussian",
    point_candidate_count: int | None = None,
    initial_model: SurrogateModel | None = None,
    model_factory: ConfigurableModelFactory | None = None,
    model_options: Mapping[str, object] | None = None,
    training_weight_function: TrainingWeightFunction | None = None,
    new_model_initial_region: Box | FloatArray | None = None,
    new_model_initial_region_growth: float = 0.1,
    iterations: int = 30,
    number_initial_evaluations: int = 10,
    measure_choice: str | int = "performance",
    individual_limit_cadence: int | float | None = 3,
    pure_exploration_cadence: int | float | None = np.inf,
    sampling_common_options: Mapping[str, object] | None = None,
    sampling_limits_function: ConfigurableRegionalSamplingFunction | None = None,
    sampling_limits_options: Mapping[str, object] | None = None,
    sampling_exploration_function: ConfigurableRegionalSamplingFunction | None = None,
    sampling_exploration_options: Mapping[str, object] | None = None,
    initial_sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    initial_sampling_options: Mapping[str, object] | None = None,
    limit_strategy: CandidateStrategy | None = None,
    exploration_strategy: CandidateStrategy | None = None,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    rng: np.random.Generator | int | None = None,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
    stop_without_progress: bool = False,
    retain_trace: bool = True,
    trace_sink: Callable[[TopDownIteration], None] | None = None,
) -> TopDownActiveLearningResult:
    """Train a surrogate top-down from a bottom-up mapping and design bounds.

    This is the high-level workflow. It draws the initial designs, selects the measures,
    builds the default model and regional strategies of ``model_type``, and runs
    :func:`train_top_down`. Call :func:`train_top_down` directly to supply a measure
    function, initial designs, and candidate strategies.

    The ``model_type`` routes:

    - ``"gaussian"``: ``GaussianProcessSurrogate``, with
      ``sample_limit_optimal_acquisition`` for limit sampling and
      ``sample_exploration_optimal_acquisition`` for exploration. Both optimize the
      acquisition locally from sampled starts. The limit score is the margin of
      :class:`LimitCandidateStrategy` with the exploration factor of that sampler.
      Exploration maximizes the predictive uncertainty inside the predicted region.
    - ``"point-prediction"``: ``CascadeForwardSurrogate``, a nonlinear cascade-forward
      neural network, with ``sample_limit_random`` and ``sample_exploration_random``. Both
      rank random candidates by maximin distance. Limit sampling first keeps the candidates
      near a limit; exploration first prefers the region. These routes compute no
      acquisition value, so their rows store NaN in ``TopDownIteration.acquisition``.

    A supplied model factory, sampler, or strategy replaces its default. ``model_type``
    still selects the others, so choose replacements that work with them.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Maps designs, one row per design, to performance and physical feasibility
        measures. NaN raises ``ValueError``. Signed infinity in the selected group marks a
        rejected design. The other group can hold signed infinite requirement signals; it
        does not enter the model and stays unchanged in the records.
    design_space_lower, design_space_upper : ndarray of shape (n_dimensions,)
        Finite design bounds.
    lower_limits, upper_limits : array_like or None, default=None
        Limits of the selected measures, as in :func:`train_top_down`. Pass
        ``upper_limits=0`` to learn the zero boundary.
    model_type : {"gaussian", "point-prediction"}, default="gaussian"
        Family of the default model and regional samplers. The name follows the
        choice-name rule of :mod:`designoptpy.core.choices`, so ``"Point_Prediction"``
        names ``"point-prediction"``; short forms are not accepted.
    point_candidate_count : int or None, default=None
        Positive pool size per route of ``sample_limit_random`` and
        ``sample_exploration_random``. None uses
        :func:`~designoptpy.surrogate.sampling.default_candidate_count`, up to one million
        candidates. Tradeoff: that default is a thorough search that resolves the predicted
        boundary finely. Each route then stores about ``8 * count * (4 * n_dimensions + 8)``
        bytes while it ranks its pool, up to about 546 MiB. A smaller count is cheaper and
        coarser. An ``acquisition_parameters`` entry in the sampling options takes
        precedence.
    initial_model : SurrogateModel or None, default=None
        Fitted model to resume. No initial sampling runs.
    model_factory : callable or None, default=None
        Model factory that replaces the default of ``model_type``.
    model_options : mapping or None, default=None
        Keyword arguments of the model factory.
    training_weight_function : callable or None, default=None
        Weight rule of :func:`train_top_down`. None fits without weights. The default
        models of both ``model_type`` values do not accept weights, so pass a
        ``model_factory`` such as ``PolynomialSurrogate`` or ``LinearSurrogate``. An
        unsupported new model raises ``TypeError`` after the initial sampling and before
        the initial evaluation.
    new_model_initial_region : Box, ndarray of shape (2, n_dimensions), or None, default=None
        Box of the initial sampling, inside the design space. An array holds the lower and
        the upper bounds. None selects the design space.
    new_model_initial_region_growth : float, default=0.1
        Outward move of each face of the initial region, as a fraction of the design-space
        side length, finite and at least 0. :func:`~designoptpy.core.geometry.grow_box`
        clips the grown region to the design bounds.
    iterations : int, default=30
        Number of rounds, at least 0.
    number_initial_evaluations : int, default=10
        Positive number of initial designs. The evaluation budget can lower it.
    measure_choice : str or int, default="performance"
        Selects the performance or the physical feasibility measures of the model.
        :mod:`designoptpy.surrogate.learning_boundaries` lists the accepted values. The result
        stores the canonical form.
    individual_limit_cadence : int, inf, or None, default=3
        Cadence of the split-limit rounds, as in :func:`train_top_down`.
    pure_exploration_cadence : int, inf, or None, default=inf
        Cadence of the exploration requests, as in :func:`train_top_down`. The default
        disables exploration.
    sampling_common_options : mapping or None, default=None
        Keyword options of both regional samplers. Route options replace common options of
        the same name. The merged options must not repeat a keyword that the workflow
        passes: ``rng``, ``evaluation_ledger``, or ``allow_repeated_evaluations``. Bind a
        setting of one sampler in its route options. For example,
        ``sampling_limits_options={"acquisition_parameters": {"ExplorationFactor": 0.8}}``
        sets the factor of ``sample_limit_optimal_acquisition``, and
        ``sampling_limits_options={"acquisition_parameters": 5000}`` sets the pool size of
        ``sample_limit_random``.
    sampling_limits_function : callable or None, default=None
        Limit sampler that replaces the default of ``model_type``. It follows
        :class:`RegionalSamplingFunction`.
    sampling_limits_options : mapping or None, default=None
        Options of the limit sampler.
    sampling_exploration_function : callable or None, default=None
        Exploration sampler that replaces the default of ``model_type``. It follows
        :class:`RegionalSamplingFunction`.
    sampling_exploration_options : mapping or None, default=None
        Options of the exploration sampler.
    initial_sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Sampler of the initial designs. Unused with ``initial_model``.
    initial_sampling_options : mapping or None, default=None
        Keyword arguments of ``initial_sampling_function``.
    limit_strategy, exploration_strategy : CandidateStrategy or None, default=None
        Strategies that replace the regional sampling routes.
    snapshot_policy : ActiveLearningSnapshotPolicy or None, default=None
        Retention policy of model state, as in :func:`train_top_down`.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of every stochastic stage. An int seeds
        ``numpy.random.default_rng``.
    allow_repeated_evaluations : bool, default=False
        Repetition policy, as in :func:`train_top_down`.
    max_evaluations : int or None, default=None
        Evaluation budget, as in :func:`train_top_down`. The initial sample shrinks to fit
        the budget.
    stop_without_progress : bool, default=False
        Stop rule, with the tradeoff stated in :func:`train_top_down`.
    retain_trace : bool, default=True
        True stores every :class:`TopDownIteration`, with its bottom-up measures and
        response metadata.
    trace_sink : callable or None, default=None
        Receives each record with its bottom-up measures and response metadata, also with
        ``retain_trace=False``.

    Returns
    -------
    TopDownActiveLearningResult
        Result of :func:`train_top_down`, with the bottom-up measures in its records and
        initial fields, the effective route options, and the elapsed time of the whole
        call, including the initial sampling.

    Raises
    ------
    ValueError
        If a control or a collaborator output is invalid. If ``model_type`` is a string
        other than ``"gaussian"`` or ``"point-prediction"``. If ``max_evaluations=0``
        without ``initial_model``. If ``training_weight_function`` does not return one real
        weight per fit row, or the model rejects the weights.
    TypeError
        If the merged sampling options repeat a workflow keyword, or a control has the
        wrong type. If ``model_type`` is not a string. If ``training_weight_function`` is
        neither callable nor None, or the model's ``fit`` accepts no ``sample_weight``.
    """

    started = time.perf_counter()
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if (
        isinstance(number_initial_evaluations, bool)
        or not isinstance(number_initial_evaluations, int)
        or number_initial_evaluations <= 0
    ):
        raise ValueError("number_initial_evaluations must be a positive integer")
    if not np.isfinite(new_model_initial_region_growth) or new_model_initial_region_growth < 0:
        raise ValueError("new_model_initial_region_growth must be nonnegative and finite")
    design_space = Box(design_space_lower, design_space_upper)
    evaluation_budget = _optional_budget(max_evaluations, "max_evaluations")
    if point_candidate_count is not None and (
        isinstance(point_candidate_count, bool)
        or not isinstance(point_candidate_count, int)
        or point_candidate_count < 1
    ):
        raise ValueError("point_candidate_count must be a positive integer or None")
    # The initial designs are drawn before train_top_down runs, so check the callable here.
    if training_weight_function is not None and not callable(training_weight_function):
        raise TypeError("training_weight_function must be callable or None")
    model_type = parse_choice(model_type, ("gaussian", "point-prediction"), name="model_type")
    default_limit: ConfigurableRegionalSamplingFunction
    default_exploration: ConfigurableRegionalSamplingFunction
    if model_type == "gaussian":
        default_factory: ConfigurableModelFactory = GaussianProcessSurrogate
        default_limit = sample_limit_optimal_acquisition
        default_exploration = sample_exploration_optimal_acquisition
    else:
        default_factory = CascadeForwardSurrogate
        default_limit = sample_limit_random
        default_exploration = sample_exploration_random
    limit_function = default_limit if sampling_limits_function is None else sampling_limits_function
    exploration_function = (
        default_exploration
        if sampling_exploration_function is None
        else sampling_exploration_function
    )

    # The random samplers own their pool size. Bind point_candidate_count to them below the
    # caller's common and route options, so the caller's options take precedence.
    common_options = {} if sampling_common_options is None else dict(sampling_common_options)
    limit_options = dict(sampling_limits_options or {})
    exploration_options = dict(sampling_exploration_options or {})
    point_options: dict[str, object] = (
        {} if point_candidate_count is None else {"acquisition_parameters": point_candidate_count}
    )
    limit_common = {
        **(point_options if limit_function is sample_limit_random else {}),
        **common_options,
    }
    exploration_common = {
        **(point_options if exploration_function is sample_exploration_random else {}),
        **common_options,
    }
    random_limit = (
        limit_strategy is None
        and individual_limit_cadence is not None
        and limit_function is sample_limit_random
    )
    random_exploration = (
        exploration_strategy is None
        and pure_exploration_cadence is not None
        and np.isfinite(pure_exploration_cadence)
        and exploration_function is sample_exploration_random
    )
    # Reject an invalid random-route candidate count before physical initialization.
    route_counts = [
        _candidate_count({**common, **route}.get("acquisition_parameters"), design_space.dimension)
        for active, common, route in (
            (random_limit, limit_common, limit_options),
            (random_exploration, exploration_common, exploration_options),
        )
        if active
    ]
    effective_candidate_count = route_counts[0] if route_counts else 0

    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    options = {} if model_options is None else dict(model_options)
    configured_factory = functools.partial(
        default_factory if model_factory is None else model_factory, **options
    )

    initial_evaluation_data: BottomUpEvaluation | None = None
    latest_evaluation: BottomUpEvaluation | None = None
    use_performance = _use_performance(measure_choice)

    def evaluate(designs: FloatArray) -> FloatArray:
        """Evaluate the mapping, keep the evaluation, and return the selected measures.

        Raises
        ------
        ValueError
            If the selected group is unavailable, or any group holds NaN.
        """
        nonlocal initial_evaluation_data, latest_evaluation
        evaluation = _evaluate_bottom_up(bottom_up_mapping, designs, allow_infinite=True)
        latest_evaluation = evaluation
        if initial_model is None and initial_evaluation_data is None:
            initial_evaluation_data = evaluation
        return _chosen_measure(evaluation, use_performance)

    def enrich_record(record: TopDownIteration) -> TopDownIteration:
        """Attach the latest bottom-up measures to a record that evaluated designs."""
        if record.selected_designs.shape[0] and latest_evaluation is not None:
            record = replace(
                record,
                performance=latest_evaluation.performance,
                physical_feasibility=latest_evaluation.physical_feasibility,
                response_metadata=latest_evaluation.metadata,
            )
        return record

    if initial_model is None:
        if evaluation_budget is not None:
            number_initial_evaluations = min(number_initial_evaluations, evaluation_budget)
        if number_initial_evaluations == 0:
            raise ValueError("initialization requires an evaluation")
        region = _initial_region(new_model_initial_region, design_space).grown(
            design_space, new_model_initial_region_growth
        )
        initial_options = {} if initial_sampling_options is None else dict(initial_sampling_options)
        _LOGGER.info("Performing initial sampling...")
        initial_designs = _initial_sample(
            initial_sampling_function,
            region,
            number_initial_evaluations,
            generator,
            initial_options,
            allow_repeated_evaluations,
        )
    else:
        initial_designs = np.empty((0, design_space.dimension), dtype=np.float64)

    if limit_strategy is None:
        limit_selector: CandidateStrategy = _configured_regional_strategy(
            limit_function, limit_common, limit_options
        )
    else:
        limit_selector = limit_strategy
    if exploration_strategy is None:
        exploration_selector: CandidateStrategy = _configured_regional_strategy(
            exploration_function, exploration_common, exploration_options
        )
    else:
        exploration_selector = exploration_strategy

    result = train_top_down(
        configured_factory,
        evaluate,
        initial_designs,
        design_space,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        iterations=iterations,
        limit_strategy=limit_selector,
        exploration_strategy=exploration_selector,
        individual_limit_cadence=individual_limit_cadence,
        allow_repeated_evaluations=allow_repeated_evaluations,
        max_evaluations=max_evaluations,
        stop_without_progress=stop_without_progress,
        retain_trace=retain_trace,
        trace_sink=trace_sink,
        _record_enricher=enrich_record,
        pure_exploration_cadence=pure_exploration_cadence,
        initial_model=initial_model,
        training_weight_function=training_weight_function,
        snapshot_policy=snapshot_policy,
        rng=generator,
    )

    initial_evaluation = initial_evaluation_data if initial_model is None else None
    assert result.effective_options is not None
    effective = replace(
        result.effective_options,
        candidate_count=effective_candidate_count,
        initial_rng_state=initial_rng_state,
        route_options={
            **dict(result.effective_options.route_options or {}),
            "model_type": model_type,
            "point_candidate_count": (
                default_candidate_count(design_space.dimension)
                if point_candidate_count is None
                else point_candidate_count
            ),
            "model_options": options,
            "sampling_common_options": common_options,
            "sampling_limits_options": limit_options,
            "sampling_exploration_options": exploration_options,
        },
    )
    return replace(
        result,
        effective_options=effective,
        initial_rng_state=initial_rng_state,
        initial_designs=(result.initial_designs if initial_model is None else initial_designs),
        initial_performance=(
            None if initial_evaluation is None else initial_evaluation.performance
        ),
        initial_physical_feasibility=(
            None if initial_evaluation is None else initial_evaluation.physical_feasibility
        ),
        initial_response_metadata=(
            None if initial_evaluation is None else initial_evaluation.metadata
        ),
        measure_choice=_canonical_measure_choice(measure_choice),
        model_type=model_type,
        # Time the whole facade call: initial sampling runs before train_top_down starts.
        elapsed_seconds=time.perf_counter() - started,
    )
