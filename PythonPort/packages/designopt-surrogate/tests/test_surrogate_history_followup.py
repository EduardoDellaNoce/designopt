"""Verify surrogate boundary repairs with controlled collaborators and analytic limits.

Learning callbacks expose known candidates, immutable arrays, and evaluation budgets.
Kernel checks use the zero-covariance and large-shape analytic limits.
These tests observe public predictions, returned history, and rejected configuration.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import BoolArray, FloatArray
from designopt.core.geometry import Box
from designopt.surrogate.active_learning import (
    BayesianUncertaintyIteration,
    BayesianUncertaintyResult,
    train_active,
    train_bayesian_uncertainty,
)
from designopt.surrogate.classification import (
    ClassificationPrediction,
    SvmActiveLearningIteration,
    SvmActiveLearningResult,
    train_svm_active,
)
from designopt.surrogate.gaussian_process import GaussianProcessSurrogate
from designopt.surrogate.learning_snapshots import ActiveLearningSnapshotPolicy, SnapshotMode
from designopt.surrogate.models import LinearSurrogate, Prediction
from designopt.surrogate.sampling import (
    sample_exploration_line_search,
    sample_exploration_optimal_acquisition,
    sample_exploration_random,
    sample_limit_line_search,
    sample_limit_optimal_acquisition,
    sample_limit_random,
)
from designopt.surrogate.top_down import (
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    DirectionalLineOptimizer,
    ExplorationCandidateStrategy,
    LimitCandidateStrategy,
    TopDownActiveLearningResult,
    TopDownIteration,
    train_top_down,
    train_top_down_mapping,
)
from designopt.surrogate.validation import cross_validate


class _ResponseModel:
    """Retain observations and predict the analytic response y=x with unit uncertainty."""

    def __init__(self) -> None:
        """Start without observations; fit supplies sample-major training matrices."""
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> _ResponseModel:
        """Own the fitted observations so later updates can change model state."""
        self.design_samples = designs.copy()
        self.measures = measures.copy()
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> _ResponseModel:
        """Append newly evaluated rows and refit the retained state."""
        if self.design_samples is None or self.measures is None:
            raise RuntimeError("fit required")
        return self.fit(
            np.vstack((self.design_samples, designs)), np.vstack((self.measures, measures))
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the analytic mean x in every fitted output column with unit uncertainty."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.repeat(designs[:, :1], columns, axis=1)
        return Prediction(mean, np.ones_like(mean))


class _NoCopyResponseModel(_ResponseModel):
    """Represent a valid predictor that cannot provide full-state snapshots."""

    def __deepcopy__(self, _: object) -> _NoCopyResponseModel:
        """Reject state copies so modes without snapshots must remain usable."""
        raise TypeError("model state cannot be copied")


@dataclass
class _BoundaryClassifier:
    """Retain labels and predict the analytic decision score x-0.5."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return finite decision scores and their predicted binary labels."""
        score = designs[:, 0] - 0.5
        return ClassificationPrediction(score >= 0, score)


class _NoCopyBoundaryClassifier(_BoundaryClassifier):
    """Represent a valid classifier whose complete state cannot be copied."""

    def __deepcopy__(self, _: object) -> _NoCopyBoundaryClassifier:
        """Reject full-state copying outside modes that explicitly request it."""
        raise TypeError("classifier state cannot be copied")


def _response(designs: FloatArray) -> FloatArray:
    """Evaluate the controlled analytic response y=x for every proposed row."""
    return designs[:, :1]


_INITIAL_DESIGNS = np.array([[0.0]])
_ROUND_DESIGNS = (np.array([[0.3], [0.2]]), np.array([[0.6], [0.7]]))


def _two_responses(designs: FloatArray) -> FloatArray:
    """Evaluate the analytic response y=x in two identical output columns."""
    return np.hstack((designs[:, :1], designs[:, :1]))


def _uneven_budget_run(
    route: str,
    policy: ActiveLearningSnapshotPolicy,
    events: list[TopDownIteration | BayesianUncertaintyIteration | SvmActiveLearningIteration],
    *,
    retain_trace: bool = True,
    copyable: bool = True,
) -> TopDownActiveLearningResult | BayesianUncertaintyResult | SvmActiveLearningResult:
    """Run two-design rounds under a budget of three new evaluations.

    Every route resumes from one observation at x=0 and proposes the same two novel
    designs in each round. Top-down uses one controlled strategy call per round.
    Bayesian learning proposes one design for each of two outputs. The classifier
    selects two designs per round. The learning decisions stay inside each real trainer.
    """
    rounds = iter(_ROUND_DESIGNS)
    if route == "top_down":
        model_type = _ResponseModel if copyable else _NoCopyResponseModel

        def strategy(request: CandidateRequest) -> CandidateSelection:
            """Propose the next controlled pair of novel designs."""
            designs = next(rounds)
            return CandidateSelection(designs, np.ones(designs.shape[0]))

        return train_top_down(
            model_type,
            _response,
            np.empty((0, 1)),
            Box([0], [1]),
            upper_limits=1,
            initial_model=model_type().fit(_INITIAL_DESIGNS, np.array([[0.0]])),
            iterations=4,
            individual_limit_cadence=np.inf,
            limit_strategy=strategy,
            max_evaluations=3,
            snapshot_policy=policy,
            retain_trace=retain_trace,
            trace_sink=events.append,
        )
    if route == "bayesian":
        model_type = _ResponseModel if copyable else _NoCopyResponseModel
        choices = iter(np.vstack(_ROUND_DESIGNS))

        def optimizer(acquisition: Callable[[FloatArray], FloatArray], *_: object) -> FloatArray:
            """Return the next controlled design for one output."""
            return next(choices)[None, :]

        return train_bayesian_uncertainty(
            _two_responses,
            Box([0], [1]),
            initial_model=model_type().fit(_INITIAL_DESIGNS, np.array([[0.0, 0.0]])),
            iterations=4,
            batch_size=1,
            sampling_function=lambda *_: np.array([[0.5]]),
            optimizer=optimizer,
            max_evaluations=3,
            snapshot_policy=policy,
            retain_trace=retain_trace,
            trace_sink=events.append,
            logging_level=None,
        )
    classifier_type = _BoundaryClassifier if copyable else _NoCopyBoundaryClassifier
    return train_svm_active(
        _response,
        Box([0], [1]),
        upper_limits=0.5,
        initial_model=classifier_type(_INITIAL_DESIGNS.copy(), np.array([True])),
        classifier_trainer=lambda designs, labels, *_: classifier_type(
            designs.copy(), labels.copy()
        ),
        iterations=4,
        candidate_count=2,
        number_new_samples_per_iteration=2,
        sampling_function=lambda *_: next(rounds),
        max_evaluations=3,
        snapshot_policy=policy,
        retain_trace=retain_trace,
        trace_sink=events.append,
        logging_level=None,
    )


def _snapshot_designs(
    record: TopDownIteration | BayesianUncertaintyIteration | SvmActiveLearningIteration,
) -> FloatArray | None:
    """Return the retained pre-update training designs of a record, or None."""
    if record.model_parameters_before_update is not None:
        return np.asarray(record.model_parameters_before_update)
    if record.model_before_update is not None:
        return np.asarray(record.model_before_update.design_samples)
    return None


class _LatentAwareModel(_ResponseModel):
    """Predict y=x with latent deviation 0.1 and response deviation 0.5."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the response deviation, which includes observation noise."""
        mean = designs[:, :1]
        return Prediction(mean, np.full_like(mean, 0.5), "response")

    def predict_latent(self, designs: FloatArray) -> Prediction:
        """Return the latent deviation, which excludes observation noise."""
        mean = designs[:, :1]
        return Prediction(mean, np.full_like(mean, 0.1), "latent")


def test_custom_strategy_sees_latent_acquisition_uncertainty() -> None:
    """A custom strategy that calls request.model.predict receives latent uncertainty.

    The model adds noise variance 0.5**2 - 0.1**2 = 0.24 only to response uncertainty,
    so latent deviation 0.1 identifies the acquisition quantity.
    """
    seen: list[tuple[Prediction, FloatArray | None]] = []

    def strategy(request: CandidateRequest) -> CandidateSelection:
        """Record the strategy view of the model, then propose one novel design."""
        seen.append(
            (request.model.predict(np.array([[0.25], [0.75]])), request.model.design_samples)
        )
        return CandidateSelection(np.array([[0.5]]), np.ones(1))

    train_top_down(
        _LatentAwareModel,
        _response,
        np.array([[0.0]]),
        Box([0], [1]),
        upper_limits=1,
        iterations=1,
        individual_limit_cadence=np.inf,
        limit_strategy=strategy,
    )
    prediction, designs = seen[0]
    assert prediction.uncertainty_kind == "latent"
    assert_allclose(prediction.standard_deviation, [[0.1], [0.1]], atol=1e-12)
    assert_allclose(prediction.mean, [[0.25], [0.75]], atol=1e-12)
    assert_allclose(designs, [[0.0]], atol=1e-12)


@pytest.mark.parametrize("strategy_type", [LimitCandidateStrategy, ExplorationCandidateStrategy])
@pytest.mark.parametrize("refine_to_known", [False, True])
def test_builtin_strategy_ranks_novel_rows_before_truncation(
    strategy_type: type[LimitCandidateStrategy] | type[ExplorationCandidateStrategy],
    refine_to_known: bool,
) -> None:
    """Known winners and known refinements cannot hide an available novel design."""

    def refine(*_: object) -> FloatArray:
        """Return the known best response-limit coordinate as an optimizer outcome."""
        return np.array([[0.5]])

    strategy = strategy_type(
        number_candidates=2,
        sampler=lambda *_: np.array([[0.5], [0.25]]),
        optimizer=refine if refine_to_known else None,
    )
    result = train_top_down(
        _ResponseModel,
        _response,
        np.array([[0.5]]),
        Box([0], [1]),
        upper_limits=0.5,
        iterations=1,
        limit_strategy=strategy,
        exploration_strategy=strategy,
        pure_exploration_cadence=1 if strategy_type is ExplorationCandidateStrategy else None,
    )
    assert_allclose(result.design_samples, [[0.5], [0.25]], atol=1e-12)
    assert result.evaluated_rows == 2


def test_candidate_pool_duplicates_do_not_hide_another_novel_row() -> None:
    """A two-design selection contains two distinct novel coordinates before evaluation."""
    strategy = LimitCandidateStrategy(
        number_candidates=3,
        number_selected=2,
        sampler=lambda *_: np.array([[0.25], [0.25], [0.75]]),
    )
    result = train_top_down(
        _ResponseModel,
        _response,
        np.array([[0.5]]),
        Box([0], [1]),
        upper_limits=0.5,
        iterations=1,
        limit_strategy=strategy,
    )
    assert_allclose(np.sort(result.design_samples[:, 0]), [0.25, 0.5, 0.75], atol=1e-12)


def test_standalone_candidate_request_keeps_repeat_selection_default() -> None:
    """An explicit repetition policy retains the known highest-scoring limit candidate."""
    model = _ResponseModel().fit(np.array([[0.5]]), np.array([[0.5]]))
    request = CandidateRequest(
        model,
        Box([0], [1]),
        np.array([-np.inf]),
        np.array([0.5]),
        1,
        CandidateMode.LIMIT,
        np.random.default_rng(1),
        evaluation_ledger=np.array([[0.5]]),
    )
    selection = LimitCandidateStrategy(
        number_candidates=2, sampler=lambda *_: np.array([[0.5], [0.25]])
    )(request)
    assert_allclose(selection.designs, [[0.5]], atol=1e-12)


@pytest.mark.parametrize("read_only", [False, True])
def test_acquisition_buffer_is_accepted_without_mutation(read_only: bool) -> None:
    """Masking known scores uses owned storage and preserves the callback's buffer."""
    scores = np.array([10.0, 1.0])
    scores.flags.writeable = not read_only
    result = train_active(
        _ResponseModel,
        _response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=1,
        candidate_count=2,
        sampling_function=lambda *_: np.array([[0.0], [0.25]]),
        acquisition_function=lambda *_: scores,
    )
    assert_allclose(result.design_samples, [[0.0], [0.25]], atol=1e-12)
    assert_allclose(scores, [10.0, 1.0], atol=1e-12)


def test_prediction_view_is_a_valid_acquisition_result() -> None:
    """A natural immutable prediction view can rank novel designs for basic learning."""
    result = train_active(
        _ResponseModel,
        _response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=1,
        candidate_count=2,
        sampling_function=lambda *_: np.array([[0.0], [0.25]]),
        acquisition_function=lambda prediction, *_: prediction.mean[:, 0],
    )
    assert_allclose(result.design_samples, [[0.0], [0.25]], atol=1e-12)


@pytest.mark.parametrize("magnitude", [1.0, 1e308, 1e-308])
@pytest.mark.parametrize("read_only", [False, True])
def test_direction_scaling_preserves_the_bounded_maximum_and_buffer(
    magnitude: float,
    read_only: bool,
) -> None:
    """Finite direction scaling changes neither the bounded optimum nor caller storage."""
    directions = np.array([[magnitude]])
    directions.flags.writeable = not read_only
    result = DirectionalLineOptimizer(direction_sampler=lambda *_: directions)(
        lambda designs: designs[:, 0],
        Box([0], [1]),
        np.array([[0.25]]),
        np.random.default_rng(1),
    )
    assert result.converged
    assert_allclose(result.designs, [[1.0]], atol=1e-5)
    assert_allclose(directions / magnitude, [[1.0]], atol=1e-12)


@pytest.mark.parametrize("kernel", ["matern32", "matern52"])
@pytest.mark.parametrize("length_scale", [1.0, 1e-100])
def test_matern_far_finite_query_reaches_the_prior_limit(kernel: str, length_scale: float) -> None:
    """Vanishing far covariance gives a finite prior mean and uncertainty."""
    model = GaussianProcessSurrogate(
        kernel=kernel,
        length_scale=length_scale,
        optimize_hyperparameters=False,
    ).fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    prediction = model.predict(np.array([[1e200]]))
    assert_allclose(prediction.mean, [[0.5]], atol=1e-12)
    assert_allclose(prediction.standard_deviation, [[0.5]], atol=1e-7)


@pytest.mark.parametrize("alpha", [1e20, 1e308])
def test_rational_quadratic_large_shape_has_the_squared_exponential_limit(alpha: float) -> None:
    """Large positive shape retains ordinary distances and the analytic limit predictions."""
    model = GaussianProcessSurrogate(
        kernel="rational_quadratic",
        rational_quadratic_alpha=alpha,
        standardize=False,
        basis="zero",
        noise=0.1,
        optimize_hyperparameters=False,
    ).fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    prediction = model.predict(np.array([[0.0], [1.0], [2.0]]))
    assert_allclose(
        prediction.mean[:, 0],
        [0.07202420762133577, 0.8693773725783194, 0.6947921184514325],
        rtol=1e-10,
        atol=1e-12,
    )


def test_rational_quadratic_extreme_distance_preserves_the_heavy_tail() -> None:
    """A small shape can retain covariance even when squared distance cannot be stored."""
    model = GaussianProcessSurrogate(
        kernel="rational_quadratic",
        rational_quadratic_alpha=1e-6,
        standardize=False,
        basis="zero",
        length_scale=1.0,
        noise=0.1,
        optimize_hyperparameters=False,
    ).fit(np.array([[0.0], [1.0]]), np.array([[1.0], [1.0]]))
    prediction = model.predict(np.array([[1e200]]))
    # The closed-form mean is 2*k_far/(1.1+k_between_observations).
    assert_allclose(prediction.mean, [[0.9514976406633994]], rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(prediction.standard_deviation))


@pytest.mark.parametrize(
    "kernel", ["squared_exponential", "exponential", "matern32", "matern52", "rational_quadratic"]
)
def test_tiny_length_scale_preserves_coincident_covariance(kernel: str) -> None:
    """Uncorrelated observations retain unit self covariance despite scaled-coordinate overflow."""
    model = GaussianProcessSurrogate(
        kernel=kernel,
        standardize=False,
        basis="zero",
        length_scale=1e-320,
        noise=0.1,
        optimize_hyperparameters=False,
    ).fit(np.array([[1.0], [2.0]]), np.array([[0.0], [1.0]]))
    prediction = model.predict(np.array([[1.0], [2.0]]))
    assert_allclose(prediction.mean, [[0.0], [0.9090909090909091]], rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(prediction.standard_deviation))


def test_basic_learning_retries_known_pools_within_the_allowance() -> None:
    """The second proposal can supply a novel row without fitting an empty first round."""
    pools = iter([np.array([[0.0]]), np.array([[0.25]])])
    result = train_active(
        _ResponseModel,
        _response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=2,
        candidate_count=1,
        sampling_function=lambda *_: next(pools),
        maximum_no_progress_rounds=2,
    )
    assert_allclose(result.design_samples, [[0.0], [0.25]], atol=1e-12)
    assert result.proposal_rounds == 2
    assert result.model_fits == 2
    assert result.completed_rounds == 1


def test_basic_no_progress_allowance_stops_an_all_known_sampler() -> None:
    """Rejected pools consume proposals but no new evaluations or accepted-design trace."""
    result = train_active(
        _ResponseModel,
        _response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=5,
        candidate_count=1,
        sampling_function=lambda *_: np.array([[0.0]]),
        maximum_no_progress_rounds=2,
    )
    assert result.stop_reason == "no_novel_designs"
    assert result.proposal_rounds == 2
    assert result.evaluated_rows == 1
    assert result.completed_rounds == 0


@pytest.mark.parametrize("value", [1.5, True, None])
@pytest.mark.parametrize("control", ["iterations", "candidate_count"])
def test_basic_integer_controls_are_rejected_before_evaluation(control: str, value: object) -> None:
    """Invalid required integer settings cannot reach an expensive measurement callback."""

    def forbidden(_: FloatArray) -> FloatArray:
        """Fail if invalid controls reach a physical evaluator."""
        pytest.fail("invalid controls reached evaluation")

    with pytest.raises(ValueError, match=control):
        train_active(
            _ResponseModel,
            forbidden,
            np.array([[0.0]]),
            lower_bounds=np.array([0]),
            upper_bounds=np.array([1]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([1]),
            **{"iterations": 1, "candidate_count": 2, control: value},
        )


@pytest.mark.parametrize("value", [1.5, True, None])
def test_top_down_iterations_are_rejected_before_initial_sampling(value: object) -> None:
    """The mapping facade rejects invalid iterations before sampling or evaluation."""

    def forbidden(*_: object, **__: object) -> FloatArray:
        """Fail if invalid controls invoke an initialization collaborator."""
        pytest.fail("invalid iterations reached initialization")

    with pytest.raises(ValueError, match="iterations"):
        train_top_down_mapping(
            forbidden,
            np.array([0]),
            np.array([1]),
            iterations=value,
            initial_sampling_function=forbidden,
            logging_level=None,
        )


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("value", [None, 0, -1, 1.5, True])
def test_no_progress_control_requires_a_positive_integer(route: str, value: object) -> None:
    """A required retry allowance cannot use the optional-budget None convention."""
    with pytest.raises(ValueError, match="maximum_no_progress_rounds"):
        if route == "top_down":
            train_top_down(
                _ResponseModel,
                _response,
                np.array([[0.0]]),
                Box([0], [1]),
                maximum_no_progress_rounds=value,  # type: ignore[arg-type]
            )
        elif route == "bayesian":
            train_bayesian_uncertainty(
                _response,
                Box([0], [1]),
                maximum_no_progress_rounds=value,  # type: ignore[arg-type]
                logging_level=None,
            )
        else:
            train_svm_active(
                _response,
                Box([0], [1]),
                maximum_no_progress_rounds=value,  # type: ignore[arg-type]
                logging_level=None,
            )


def test_basic_no_progress_control_requires_a_positive_integer() -> None:
    """The basic trainer rejects a zero allowance before evaluating its initial designs."""

    def forbidden(_: FloatArray) -> FloatArray:
        """Fail if an invalid allowance reaches a physical evaluator."""
        pytest.fail("invalid allowance reached evaluation")

    with pytest.raises(ValueError, match="maximum_no_progress_rounds"):
        train_active(
            _ResponseModel,
            forbidden,
            np.array([[0.0]]),
            lower_bounds=np.array([0]),
            upper_bounds=np.array([1]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([1]),
            iterations=1,
            maximum_no_progress_rounds=0,
        )


@pytest.mark.parametrize("value", [1, None, "yes"])
def test_retain_trace_control_requires_a_bool(value: object) -> None:
    """Only an exact bool selects whether completed records are stored."""
    with pytest.raises(TypeError, match="retain_trace"):
        train_top_down(
            _ResponseModel,
            _response,
            np.array([[0.0]]),
            Box([0], [1]),
            retain_trace=value,  # type: ignore[arg-type]
        )


def test_cross_validation_checks_every_diagnostic_fold_before_model_creation() -> None:
    """A predictable zero-mass held-out fold fails before any factory or fitting work."""

    def forbidden() -> LinearSurrogate:
        """Fail if an invalid diagnostic fold reaches model creation."""
        pytest.fail("invalid diagnostic weights reached model factory")

    with pytest.raises(ValueError, match=r"diagnostic_weights.*fold"):
        cross_validate(
            forbidden,
            np.arange(4.0)[:, None],
            np.arange(4.0),
            data_validation_partition=[1, 2, 2, 1],
            diagnostic_weights=np.array([1.0, 0.0, 0.0, 1.0]),
        )


def test_cross_validation_keeps_zero_entries_when_each_fold_has_positive_mass() -> None:
    """Per-observation zeros remain valid when both held-out folds can report metrics."""
    result = cross_validate(
        LinearSurrogate,
        np.arange(4.0)[:, None],
        np.array([1.0, 2.0, 3.0, 4.0]),
        data_validation_partition=[1, 2, 2, 1],
        diagnostic_weights=np.array([1.0, 0.0, 2.0, 0.0]),
    )
    assert_allclose(result.predictions[:, 0], [1, 2, 3, 4], atol=1e-12)
    assert_allclose(result.metrics.rmse, [0], atol=1e-12)


def _mapping_run(
    retain_trace: bool,
    sink: Callable[[TopDownIteration], None] | None = None,
) -> TopDownActiveLearningResult:
    """Evaluate one novel mapping row with a wide unselected response channel."""

    def mapping(designs: FloatArray) -> tuple[FloatArray, FloatArray, dict[str, FloatArray]]:
        """Return analytic performance, physical responses, and measurable array metadata."""
        return designs[:, :1], np.ones((designs.shape[0], 1_000)), {"array": np.ones(5)}

    return train_top_down_mapping(
        mapping,
        np.array([0]),
        np.array([1]),
        upper_limits=0.5,
        model_factory=lambda **_: _ResponseModel(),
        number_initial_evaluations=1,
        iterations=1,
        initial_sampling_function=lambda *_: np.array([[0.0]]),
        limit_strategy=lambda _: CandidateSelection(np.array([[0.5]]), np.ones(1)),
        retain_trace=retain_trace,
        trace_sink=sink,
        logging_level=None,
    )


def test_mapping_streaming_does_not_accumulate_wide_response_channels() -> None:
    """Metrics-only streaming keeps complete live channels without retained trace storage."""
    seen: list[TopDownIteration] = []
    result = _mapping_run(False, seen.append)
    assert result.iterations == ()
    assert result.completed_rounds == 1
    assert_allclose(seen[0].performance, [[0.5]], atol=1e-12)
    assert_allclose(seen[0].physical_feasibility, np.ones((1, 1_000)), atol=1e-12)
    assert result.final_checkpoint is None


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize(
    "mode", [SnapshotMode.METRICS_ONLY, SnapshotMode.CHECKPOINTS, SnapshotMode.PARAMETERS]
)
def test_modes_without_final_retention_accept_noncopyable_models(
    route: str, mode: SnapshotMode
) -> None:
    """Metrics and off-cadence retain_final=False modes copy no model state, also when final."""

    def forbidden(_: object) -> object:
        """Reject an unnecessary parameter snapshot outside its requested cadence."""
        pytest.fail("off-cadence parameter snapshot was requested")

    policy = ActiveLearningSnapshotPolicy(
        mode,
        cadence=10,
        retain_final=False,
        parameter_snapshotter=forbidden if mode is SnapshotMode.PARAMETERS else None,
    )
    events: list[TopDownIteration | BayesianUncertaintyIteration | SvmActiveLearningIteration] = []
    result = _uneven_budget_run(route, policy, events, retain_trace=False, copyable=False)
    assert result.stop_reason == "evaluation_budget"
    assert result.final_checkpoint is None
    assert [event.iteration for event in events] == [1, 2]
    assert_allclose(result.design_samples, [[0.0], [0.3], [0.2], [0.6]], atol=1e-12)


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("mode", [SnapshotMode.CHECKPOINTS, SnapshotMode.PARAMETERS])
@pytest.mark.parametrize("retain_trace", [False, True])
def test_uneven_evaluation_budget_ends_with_a_short_final_round_that_keeps_its_snapshot(
    route: str, mode: SnapshotMode, retain_trace: bool
) -> None:
    """Two-design rounds under a three-design budget end after a final one-design round.

    The budget is not a multiple of the batch size. Truncating the second batch spends
    the budget exactly and never exceeds it. All three trainers apply the same stop rule
    before the update, so the live event of the final round already carries its
    pre-update snapshot, and final_checkpoint holds that same round.
    """
    policy = ActiveLearningSnapshotPolicy(
        mode,
        cadence=10,
        parameter_snapshotter=(lambda model: model.design_samples)
        if mode is SnapshotMode.PARAMETERS
        else None,
    )
    events: list[TopDownIteration | BayesianUncertaintyIteration | SvmActiveLearningIteration] = []
    result = _uneven_budget_run(route, policy, events, retain_trace=retain_trace)
    assert result.stop_reason == "evaluation_budget"
    # Round one evaluates two designs and round two one design: 2 + 1 = 3 = budget.
    assert result.evaluated_rows == 3
    assert result.completed_rounds == 2
    assert_allclose(result.design_samples, [[0.0], [0.3], [0.2], [0.6]], atol=1e-12)
    assert [event.iteration for event in events] == [1, 2]
    # Round one is off cadence and not final, so it keeps no snapshot.
    assert _snapshot_designs(events[0]) is None
    # The final round keeps the model fitted before its update: x = 0, 0.3, and 0.2.
    assert_allclose(_snapshot_designs(events[1]), [[0.0], [0.3], [0.2]], atol=1e-12)
    checkpoint = result.final_checkpoint
    assert checkpoint is not None
    assert checkpoint.iteration == 2
    assert_allclose(_snapshot_designs(checkpoint), [[0.0], [0.3], [0.2]], atol=1e-12)
    assert len(result.iterations) == (2 if retain_trace else 0)


@pytest.mark.parametrize("sampler", [sample_limit_random, sample_exploration_random])
def test_regional_random_sampling_filters_known_rows_before_region_ranking(
    sampler: Callable[..., FloatArray],
) -> None:
    """A known boundary candidate cannot hide the available novel regional candidate."""
    model = _ResponseModel().fit(np.array([[0.5]]), np.array([[0.5]]))
    selected = sampler(
        model,
        Box([0], [1]),
        0,
        0.0,
        0.5,
        2,
        region_growth_rate=1.0,
        sampling_function=lambda *_: np.array([[0.5], [0.25]]),
        evaluation_ledger=np.array([[0.5]]),
        allow_repeated_evaluations=False,
    )
    assert_allclose(selected, [[0.25]], atol=1e-12)


@pytest.mark.parametrize(
    "sampler", [sample_limit_optimal_acquisition, sample_exploration_optimal_acquisition]
)
def test_regional_optimized_known_rows_leave_novel_starts_available(
    sampler: Callable[..., FloatArray],
) -> None:
    """When refinement collapses onto a known point, a novel original start remains eligible."""

    def optimizer(*_: object, **__: object) -> tuple[FloatArray, float]:
        """Return a known coordinate with a high reported optimizer gain."""
        return np.array([0.5]), -10.0

    model = _ResponseModel().fit(np.array([[0.5]]), np.array([[0.5]]))
    selected = sampler(
        model,
        Box([0], [1]),
        0,
        0.0,
        1.0,
        0.0,
        batch_trial_size=2,
        optimizer=optimizer,
        sampling_function=lambda *_: np.array([[0.25], [0.75]]),
        evaluation_ledger=np.array([[0.5]]),
        allow_repeated_evaluations=False,
    )
    assert selected.shape == (1, 1)
    assert min(abs(selected[0, 0] - 0.25), abs(selected[0, 0] - 0.75)) <= 1e-12


@pytest.mark.parametrize("known_refinement", [False, True])
def test_regional_refinement_fallback_keeps_query_batches_within_the_trial_cap(
    known_refinement: bool,
) -> None:
    """Novel optimized rows and per-trial start fallbacks stay within the trial batch size."""

    class LimitedModel(_ResponseModel):
        """Accept prediction batches within the two-row trial batch."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Reject oversized consumer queries and otherwise return analytic predictions."""
            if designs.shape[0] > 2:
                raise AssertionError("prediction query exceeded the trial batch")
            return super().predict(designs)

    outcomes = iter([0.5, 0.5] if known_refinement else [0.1, 0.9])

    def optimizer(*_: object, **__: object) -> tuple[FloatArray, float]:
        """Return known or novel refined points without hidden prediction work."""
        return np.array([next(outcomes)]), -1.0

    selected = sample_exploration_optimal_acquisition(
        LimitedModel().fit(np.array([[0.5]]), np.array([[0.5]])),
        Box([0], [1]),
        0,
        0.0,
        1.0,
        batch_trial_size=2,
        sampling_function=lambda *_: np.array([[0.25], [0.75]]),
        optimizer=optimizer,
        evaluation_ledger=np.array([[0.5]]),
        allow_repeated_evaluations=False,
    )
    assert selected.shape == (1, 1)
    assert np.all(Box([0], [1]).classify(selected)[0])
    assert abs(selected[0, 0] - 0.5) > 0.1


@pytest.mark.parametrize("refined", [0.25, 0.9])
def test_exploration_prefers_regional_members_across_sampled_and_refined_pools(
    refined: float,
) -> None:
    """A separate optimizer batch cannot trigger fallback when a novel regional member exists."""

    class IncreasingUncertainty(_ResponseModel):
        """Give larger coordinates greater uncertainty while keeping mean y=x."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the analytic response and deviation x for regional-ranking tests."""
            return Prediction(designs[:, :1], designs[:, :1])

    candidates = np.array([[0.25], [0.75]]) if refined > 0.5 else np.array([[0.6], [0.75]])
    model = IncreasingUncertainty().fit(np.array([[0.5]]), np.array([[0.5]]))
    selection = ExplorationCandidateStrategy(
        number_candidates=2,
        sampler=lambda *_: candidates,
        optimizer=lambda *_: np.array([[refined]]),
    )(
        CandidateRequest(
            model,
            Box([0], [1]),
            np.array([0.0]),
            np.array([0.5]),
            1,
            CandidateMode.EXPLORATION,
            np.random.default_rng(1),
            measure_index=0,
            region_lower=0.0,
            region_upper=0.5,
            evaluation_ledger=np.array([[0.5]]),
            allow_repeated_evaluations=False,
        )
    )
    assert_allclose(selection.designs, [[0.25]], atol=1e-12)
    assert np.all(selection.is_in_requested_region)
    assert not selection.used_region_fallback


@pytest.mark.parametrize("sampler", [sample_limit_line_search, sample_exploration_line_search])
@pytest.mark.parametrize("allow_repeats", [False, True])
def test_regional_line_sampling_signals_exhaustion_and_preserves_repeat_mode(
    sampler: Callable[..., FloatArray], allow_repeats: bool
) -> None:
    """A point domain is empty under novelty suppression and remains selectable in repeat mode."""
    selected = sampler(
        _ResponseModel().fit(np.array([[0.5]]), np.array([[0.5]])),
        Box([0.5], [0.5]),
        0,
        0.0,
        1.0,
        1,
        initial_point_selector=lambda *_: np.array([0]),
        direction_sampling_function=lambda *_: np.ones((1, 1)),
        evaluation_ledger=np.array([[0.5]]),
        allow_repeated_evaluations=allow_repeats,
    )
    if allow_repeats:
        assert_allclose(selected, [[0.5]], atol=1e-12)
    else:
        assert selected.shape == (0, 1)
