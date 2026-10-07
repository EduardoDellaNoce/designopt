"""Test surrogate input handling, fitting metadata, uncertainty, and learning work limits.

Controlled models and callbacks give formula-based predictions and selected designs.
Separate observed evidence, retained state, and optimizer convergence to check each public result.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Self

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import OptimizeResult
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from designopt.core import DeficitConversionPolicy, DeficitScoringPolicy
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate import (
    AcquisitionOptimizationResult,
    ActiveLearningSnapshotPolicy,
    BayesianUncertaintyResult,
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    DirectionalLineOptimizer,
    ExplorationCandidateStrategy,
    FitMetadataPolicy,
    GaussianProcessSurrogate,
    LearningWorkPolicy,
    LimitCandidateStrategy,
    LinearSurrogate,
    ModelSelectionPolicy,
    NonlinearSurrogate,
    Prediction,
    SklearnRegressorSurrogate,
    SnapshotMode,
    cascade_forward_network_surrogate,
    cross_validate,
    find_uncertainty_score,
    gaussian_misclassification_probability,
    predict_measures,
    train_active,
    train_bayesian_uncertainty,
    train_svm_active,
    train_svm_classifier,
    train_top_down,
    train_top_down_mapping,
    validate_uncertainty_threshold,
)
from designopt.surrogate.acquisition import accepted_optimizer_designs
from designopt.surrogate.active_learning import scipy_uncertainty_optimizer
from designopt.surrogate.classification import (
    ClassificationPrediction,
    validate_classification_batch,
)
from designopt.surrogate.learning_boundaries import _validate_box_sample
from designopt.surrogate.learning_snapshots import _capture_model_snapshot
from designopt.surrogate.learning_work import LearningLedger
from designopt.surrogate.model_protocols import validate_prediction_batch
from designopt.surrogate.plotting_geometry import _marching_tetrahedra
from designopt.surrogate.polynomial_models import polynomial_features
from designopt.surrogate.sampling import (
    sample_exploration_optimal_acquisition,
    sample_limit_optimal_acquisition,
    scipy_internal_acquisition_optimizer,
)


class CoordinateSurrogate:
    """Formula-based coordinate predictor with higher uncertainty at smaller designs."""

    def __init__(self) -> None:
        self.design_samples: np.ndarray | None = None
        self.measures: np.ndarray | None = None

    def fit(self, designs: np.ndarray, measures: np.ndarray) -> Self:
        """Retain paired observations without inferring the formula-based prediction."""
        self.design_samples = np.array(designs, dtype=float)
        self.measures = np.array(measures, dtype=float).reshape(designs.shape[0], -1)
        return self

    def update(self, designs: np.ndarray, measures: np.ndarray) -> Self:
        """Append accepted rows to the observable training evidence."""
        return self.fit(
            np.vstack((self.design_samples, designs)), np.vstack((self.measures, measures))
        )

    def predict(self, designs: np.ndarray) -> Prediction:
        """Return x as mean and 1-x as named latent standard deviation."""
        return Prediction(designs[:, :1], 1.0 - designs[:, :1], "latent")


class WrongRowsRegressor(RegressorMixin, BaseEstimator):
    """Estimator with copyable settings and deliberately wrong prediction row counts."""

    def __init__(self, delta: int = -1) -> None:
        self.delta = delta

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        """Accept observations; prediction deliberately violates row alignment."""
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return too few or too many rows under the test-controlled delta."""
        return np.zeros(max(0, x.shape[0] + self.delta))


class OffsetRegressor(RegressorMixin, BaseEstimator):
    """Estimate the mean of responses adjusted by aligned fitting metadata."""

    def fit(self, x: np.ndarray, y: np.ndarray, offset: np.ndarray) -> Self:
        """Fit a scalar adjusted mean with one offset per accepted observation."""
        self.mean = float(np.mean(y + offset))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the fitted adjusted mean at every requested design."""
        return np.full(x.shape[0], self.mean)


class CoordinateClassifier:
    """Retain Boolean data and expose controlled coordinate boundary distances."""

    def __init__(self, designs: np.ndarray, labels: np.ndarray) -> None:
        self.design_samples = np.array(designs, dtype=float)
        self.labels = np.array(labels, dtype=bool)

    def predict(self, designs: np.ndarray) -> ClassificationPrediction:
        """Return one positive-label coordinate distance per query design."""
        return ClassificationPrediction(np.ones(designs.shape[0], dtype=bool), designs[:, 0])


def coordinate_classifier_trainer(
    designs: np.ndarray, labels: np.ndarray, two_class: object, one_class: object
) -> CoordinateClassifier:
    """Fit the controlled classifier without requiring another training implementation."""
    return CoordinateClassifier(designs, labels)


def forbidden(*args: object, **kwargs: object) -> object:
    """Fail if a collaborator is invoked after a required boundary rejection."""
    raise AssertionError("unexpected collaborator work")


def paired_sampler(box: Box, count: int, rng: np.random.Generator, **options: object) -> np.ndarray:
    """Return a controlled two-point pool with its best row already observed."""
    return np.resize(np.array([[0.25], [0.75]]), (count, 1))


def identity_optimizer(
    acquisition: Callable, box: Box, starts: np.ndarray, rng: np.random.Generator, **options: object
) -> np.ndarray:
    """Return controlled starts so observable selection has a formula-based answer."""
    return starts.copy()


@pytest.mark.parametrize("delta", [-1, 1])
def test_estimator_predictions_reject_wrong_query_rows(delta: int) -> None:
    """Per-output implementations cannot truncate or enlarge a query batch."""
    model = SklearnRegressorSurrogate(WrongRowsRegressor(delta)).fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="prediction_batch"):
        model.predict(np.array([[0.0], [0.5], [1.0]]))


def test_prediction_only_boundary_rejects_shape_before_selection() -> None:
    """A predictor-only collaborator is accepted and malformed rows are rejected."""

    class Predictor:
        def predict(self, designs: np.ndarray) -> Prediction:
            """Return the test-controlled undersized response."""
            return Prediction([[1.0, 2.0]])

    with pytest.raises(ValueError, match="prediction_batch"):
        predict_measures(Predictor(), np.zeros((2, 1)), [1])
    with pytest.raises(ValueError, match="prediction_batch"):
        validate_prediction_batch(Prediction(np.empty((0, 2))), 0, 1)
    with pytest.raises(ValueError, match="classification_batch"):
        validate_classification_batch(ClassificationPrediction([True], [0.0]), 2)


@pytest.mark.parametrize("operation", ["fit", "update", "predict"])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_wrapped_regression_rejects_complex_without_losing_fit(
    operation: str, imaginary: float
) -> None:
    """Complex observations are rejected before conversion and fitted state survives."""
    model = SklearnRegressorSurrogate(LinearRegression()).fit([[0.0], [1.0]], [1.0, 3.0])
    designs = np.array([[0.5 + imaginary * 1j]])
    with pytest.raises(ValueError, match="real numeric"):
        if operation == "predict":
            model.predict(designs)
        else:
            getattr(model, operation)(designs, [2.0])
    assert_allclose(model.predict([[0.5]]).mean, [[2.0]], atol=1e-12)


def test_nonlinear_update_and_custom_response_reject_complex() -> None:
    """Nonlinear updates and fitted prediction functions require real inputs and results."""
    x = np.array([[-1.0], [0.0], [1.0]])
    model = NonlinearSurrogate().fit(x, [1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="real numeric"):
        model.update([[0.5 + 1j]], [0.25])
    assert_allclose(model.predict([[0.5]]).mean, [[0.25]], atol=1e-8)
    response_state = {"complex": False}

    def controlled_response(parameters: np.ndarray, designs: np.ndarray) -> np.ndarray:
        """Return a formula-based quadratic using the numeric storage type selected by the test."""
        values = parameters[0] + parameters[1] * designs[:, 0] ** 2
        return values.astype(complex) if response_state["complex"] else values

    model = NonlinearSurrogate(
        model_function=controlled_response, initial_parameters=np.array([0.0, 1.0])
    ).fit(x, [1.0, 0.0, 1.0])
    response_state["complex"] = True
    with pytest.raises(ValueError, match="real numeric"):
        model.predict([[0.5]])
    with pytest.raises(ValueError, match="exponents"):
        polynomial_features([[2.0]], np.array([[1.0 + 0j]]))


def test_wrapped_models_return_known_width_empty_predictions() -> None:
    """Fitted regression/support-vector machine (SVM) wrappers bypass implementations for valid
    empty
    queries.

    Support vectors are selected training points that define the fitted support-vector
    machine boundary.
    """
    regression = SklearnRegressorSurrogate(LinearRegression()).fit(
        [[0.0], [1.0]], [[1.0, 2.0], [3.0, 4.0]]
    )
    assert regression.predict(np.empty((0, 1))).mean.shape == (0, 2)
    classifier = train_svm_classifier([[0.0], [1.0]], [False, True])
    assert classifier.predict(np.empty((0, 1))).labels.shape == (0,)
    with pytest.raises(ValueError):
        regression.predict(np.empty((0, 2)))
    with pytest.raises(RuntimeError):
        SklearnRegressorSurrogate(LinearRegression()).predict(np.empty((0, 1)))


def test_weighted_estimator_filter_and_append_preserve_observation_weights() -> None:
    """Filtered rows and appended observations share a manually calculated weighted mean."""
    model = SklearnRegressorSurrogate(LinearRegression()).fit(
        [[0.0], [0.0], [np.nan]], [0.0, 4.0, 100.0], sample_weight=np.array([1.0, 3.0, 8.0])
    )
    assert_allclose(model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    model.update([[0.0]], [0.0], sample_weight=np.array([3.0]))
    assert_allclose(model.predict([[0.0]]).mean, [[12.0 / 7.0]], atol=1e-12)
    model.update([[0.0]], [4.0])
    assert_allclose(model.predict([[0.0]]).mean, [[2.0]], atol=1e-12)


def test_pipeline_weights_and_svm_weights_change_fitted_predictions() -> None:
    """Explicit final-step routing and weighted classifier fitting are observable."""
    pipeline = SklearnRegressorSurrogate(make_pipeline(StandardScaler(), LinearRegression()))
    pipeline.fit([[0.0], [0.0]], [0.0, 4.0], sample_weight=np.array([1.0, 3.0]))
    assert_allclose(pipeline.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    classifier = train_svm_classifier(
        [[0.0], [0.0]],
        [False, True],
        sample_weight=np.array([1.0, 10.0]),
        two_class_options={"kernel": "linear", "class_weight": None},
    )
    assert_array_equal(classifier.predict([[0.0]]).labels, [True])


@pytest.mark.parametrize("covariance", [False, True])
def test_weighted_cv_subsets_training_and_diagnostic_weights(covariance: bool) -> None:
    """Each fold, final fit, and report preserve original-row weight association."""
    weights = np.array([1.0, 3.0, 1.0, 3.0])
    result = cross_validate(
        LinearSurrogate,
        np.zeros((4, 1)),
        [0.0, 4.0, 4.0, 0.0],
        data_validation_partition=[1, 1, 2, 2],
        training_weights=np.diag(weights) if covariance else weights,
        diagnostic_weights=np.array([1.0, 0.0, 3.0, 0.0]),
    )
    assert_allclose(result.predictions, [[1.0], [1.0], [3.0], [3.0]], atol=1e-12)
    assert_allclose(result.model.predict([[0.0]]).mean, [[2.0]], atol=1e-12)
    assert_allclose(result.metrics.mse, [1.0], atol=1e-12)
    assert result.work.completed_predictor_rows == 4


def test_fit_metadata_subsets_and_appends_actual_row_payloads() -> None:
    """Row metadata remains aligned through selection and immutable (cannot be changed)
    concatenation.
    """
    policy = FitMetadataPolicy(row_metadata={"offset": np.array([10.0, 20.0, 30.0])})
    selected = policy.subset(np.array([2, 0]), 3)
    appended = selected.appended(FitMetadataPolicy(row_metadata={"offset": np.array([40.0])}))
    assert_allclose(appended.row_metadata["offset"], [30.0, 10.0, 40.0], rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="row"):
        policy.subset(np.array([0]), 2)
    with pytest.raises(ValueError, match="keys"):
        selected.appended(FitMetadataPolicy())


def test_estimator_metadata_filters_and_appends_adjusted_responses() -> None:
    """Fitting outcomes reflect metadata from the same filtered/appended rows."""
    model = SklearnRegressorSurrogate(OffsetRegressor()).fit(
        [[0.0], [np.nan], [0.0]],
        [1.0, 100.0, 1.0],
        fit_metadata=FitMetadataPolicy(row_metadata={"offset": [0.0, 100.0, 4.0]}),
    )
    assert_allclose(model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    model.update(
        [[0.0]],
        [1.0],
        fit_metadata=FitMetadataPolicy(row_metadata={"offset": [2.0]}),
    )
    assert_allclose(model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    with pytest.raises(ValueError, match="keys"):
        model.update([[0.0]], [1.0])


def test_cv_fit_adapter_receives_aligned_metadata_and_covariance() -> None:
    """A generic fit adapter yields the literal weighted adjusted-mean solution."""

    def adapter(
        model: LinearSurrogate,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        metadata: FitMetadataPolicy,
    ) -> LinearSurrogate:
        """Fit adjusted observations using the already-subset covariance matrix."""
        adjusted = y + np.asarray(metadata.row_metadata["offset"])[:, None]
        return model.fit(x, adjusted, sample_weights=weights)

    result = cross_validate(
        LinearSurrogate,
        np.zeros((4, 1)),
        np.ones(4),
        data_validation_partition=[1, 1, 2, 2],
        training_weights=np.diag([1.0, 3.0, 1.0, 3.0]),
        fit_metadata=FitMetadataPolicy(row_metadata={"offset": [0.0, 4.0, 4.0, 0.0]}),
        fit_adapter=adapter,
    )
    assert_allclose(result.predictions, [[2.0], [2.0], [4.0], [4.0]], atol=1e-12)
    assert_allclose(result.model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)


@pytest.mark.parametrize("scoring_weight, expected", [(1.0, 0.75), (2.0, 1.5)])
def test_uncertainty_threshold_encloses_every_observed_error(
    scoring_weight: float, expected: float
) -> None:
    """Unequal error margins use the conservative maximum on one shared score scale."""
    model = LinearSurrogate().fit([[0.0], [1.0]], [0.25, -0.75])
    result = validate_uncertainty_threshold(
        model,
        [[0.0], [1.0]],
        [-1.0, 1.0],
        upper_limits=0.0,
        scoring_policy=DeficitScoringPolicy(deficit_weight=scoring_weight, score_good="max"),
    )
    assert result.threshold == pytest.approx(expected)
    assert np.all(np.abs(result.predicted_score[result.is_misclassified]) <= result.threshold)


def test_observed_normalization_is_frozen_across_predictions_and_evaluations() -> None:
    """The observed range of two provides one common divisor for both sources."""
    model = LinearSurrogate().fit([[0.0], [1.0]], [0.25, -0.75])
    result = validate_uncertainty_threshold(
        model,
        [[0.0], [1.0]],
        [-1.0, 1.0],
        conversion_policy=DeficitConversionPolicy(upper_limit=0.0, normalize_with_measure=True),
    )
    assert_allclose(result.predicted_score, [0.125, -0.375], atol=1e-12)
    assert_allclose(result.evaluated_score, [-0.5, 0.5], atol=1e-12)
    assert result.threshold == pytest.approx(0.375)


def test_uncertainty_search_checks_box_before_expensive_work() -> None:
    """Malformed sampler rows are rejected against the actual sampling domain."""
    model = CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    with pytest.raises(ValueError, match="out-of-bounds"):
        find_uncertainty_score(
            forbidden,
            model,
            -np.inf,
            0.0,
            number_candidate_samples=1,
            sampling_function=lambda box, count, rng: np.array([[3.0]]),
        )
    accepted = _validate_box_sample(np.array([[0.0], [1.0]]), Box([0.0], [1.0]), expected_rows=2)
    assert_allclose(accepted, [[0.0], [1.0]], rtol=0.0, atol=1e-12)


def test_no_observed_errors_keeps_conservative_unavailable_threshold() -> None:
    """A correct finite validation batch cannot certify unsampled designs."""
    model = LinearSurrogate().fit([[0.0], [1.0]], [-1.0, 1.0])
    result = validate_uncertainty_threshold(model, [[0.0], [1.0]], [-1.0, 1.0], upper_limits=0.0)
    assert result.threshold is None
    assert result.status == "NoErrorsObserved"
    assert result.tested_rows == 2
    assert result.error_count == 0


def test_score_search_encloses_unequal_errors_across_separate_batches() -> None:
    """Search uses the training reference and the furthest error across batches."""
    model = LinearSurrogate().fit([[0.0], [1.0]], [-1.0, 1.0])
    result = find_uncertainty_score(
        lambda x: 1.0 - 2.0 * x,
        model,
        -np.inf,
        0.0,
        number_candidate_samples=4,
        evaluation_batch_size=1,
        sampling_function=lambda box, count, rng: np.array([[0.125], [0.375], [0.625], [0.875]]),
        conversion_policy=DeficitConversionPolicy(upper_limit=0.0, normalize_with_measure=True),
    )
    assert result.threshold == pytest.approx(0.375)
    assert_allclose(np.abs(result.predicted_score), [0.125, 0.125, 0.375, 0.375], atol=1e-12)
    assert_allclose(result.evaluated_score, -result.predicted_score, atol=1e-12)
    assert result.work.completed_predictor_rows == 4
    assert result.work.completed_rounds == 4


@pytest.mark.parametrize("workflow", ["bayesian", "svm", "top_down", "active"])
def test_initialization_resource_cap_precedes_sampler_and_evaluator(workflow: str) -> None:
    """A small declared sample cap rejects oversized initialization immediately."""
    resource = ResourceBudgetPolicy(maximum_samples=2)
    with pytest.raises(OverflowError, match="maximum_samples"):
        if workflow == "bayesian":
            train_bayesian_uncertainty(
                forbidden,
                Box([0.0], [1.0]),
                iterations=0,
                number_initial_evaluations=5,
                batch_size=1,
                initial_sampling_function=forbidden,
                resource_policy=resource,
            )
        elif workflow == "svm":
            train_svm_active(
                forbidden,
                Box([0.0], [1.0]),
                iterations=0,
                number_initial_evaluations=5,
                candidate_count=1,
                initial_sampling_function=forbidden,
                resource_policy=resource,
            )
        elif workflow == "top_down":
            train_top_down_mapping(
                forbidden,
                [0.0],
                [1.0],
                iterations=0,
                number_initial_evaluations=5,
                initial_sampling_function=forbidden,
                resource_policy=resource,
            )
        else:
            train_active(
                CoordinateSurrogate,
                forbidden,
                np.linspace(0, 1, 5)[:, None],
                lower_bounds=[0.0],
                upper_bounds=[1.0],
                lower_limits=[-np.inf],
                upper_limits=[0.0],
                iterations=0,
                candidate_count=1,
                resource_policy=resource,
            )


@pytest.mark.parametrize("count", [1, 3])
def test_top_down_initializer_requires_requested_rows(count: int) -> None:
    """Too few and too many initial rows fail before expensive evaluation."""
    with pytest.raises(ValueError, match="sampling"):
        train_top_down_mapping(
            forbidden,
            [0.0],
            [1.0],
            iterations=0,
            number_initial_evaluations=2,
            initial_sampling_function=lambda box, requested, rng: np.zeros((count, 1)),
        )


@pytest.mark.parametrize("allow_repeats, expected", [(False, 0.75), (True, 0.25)])
def test_bayesian_ranks_eligible_candidates_before_selecting(
    allow_repeats: bool, expected: float
) -> None:
    """Verify a known maximum does not exclude the next eligible new optimized design."""
    model = CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]]))
    result = train_bayesian_uncertainty(
        lambda x: x,
        Box([0.0], [1.0]),
        initial_model=model,
        iterations=1,
        batch_size=2,
        sampling_function=paired_sampler,
        optimizer=identity_optimizer,
        allow_repeated_evaluations=allow_repeats,
        logging_level="off",
    )
    assert_allclose(result.iterations[0].evaluated_designs, [[expected]], atol=1e-12)


@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
@pytest.mark.parametrize("retain_final", [False, True])
def test_off_cadence_budget_stop_retains_actual_preupdate_state(
    mode: SnapshotMode, retain_final: bool
) -> None:
    """Snapshot retention follows the completed budget-limited final round.

    A snapshot is an independent saved copy of model state.
    """
    policy = ActiveLearningSnapshotPolicy(
        mode,
        cadence=3,
        retain_final=retain_final,
        parameter_snapshotter=(lambda model: model.design_samples.copy())
        if mode is SnapshotMode.PARAMETERS
        else None,
    )
    model = CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]]))
    result = train_bayesian_uncertainty(
        lambda x: x,
        Box([0.0], [1.0]),
        initial_model=model,
        iterations=4,
        batch_size=2,
        sampling_function=paired_sampler,
        optimizer=identity_optimizer,
        max_evaluations=1,
        snapshot_policy=policy,
        logging_level="off",
    )
    assert result.stop_reason == "evaluation_budget"
    record = result.iterations[-1]
    value = (
        record.model_parameters_before_update
        if mode is SnapshotMode.PARAMETERS
        else (
            None
            if record.model_before_update is None
            else record.model_before_update.design_samples
        )
    )
    if retain_final:
        assert_allclose(value, [[0.25]], atol=1e-12)
    else:
        assert value is None


def test_direct_snapshot_helper_preserves_preupdate_final_state() -> None:
    """The snapshot helper retains independent pre-update data at actual finality.

    A snapshot is an independent saved copy of model state. Recursively copying its
    nested data is deep copying. Later model changes, called mutations, must leave
    the saved values unchanged.
    """
    model = CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]]))
    policy = ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=3)
    parameters, snapshot = _capture_model_snapshot(policy, model, 1, 4, actual_final=True)
    model.update(np.array([[0.75]]), np.array([[0.75]]))
    assert parameters is None
    assert_allclose(snapshot.design_samples, [[0.25]], atol=1e-12)


def test_direct_geometry_helper_constructs_planar_isosurface() -> None:
    """Extracted marching tetrahedra preserve a formula-based plane's coordinate."""
    x, y, z = np.meshgrid([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], indexing="ij")
    faces = _marching_tetrahedra(x, y, z, x, 0.25)
    assert faces
    assert_allclose(np.vstack(faces)[:, 0], 0.25, atol=1e-12)


def test_predictor_and_round_budgets_preserve_work_units() -> None:
    """Predictor-row exhaustion is independent of expensive-row and round limits."""
    model = CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]]))
    result = train_bayesian_uncertainty(
        forbidden,
        Box([0.0], [1.0]),
        initial_model=model,
        iterations=4,
        batch_size=2,
        sampling_function=paired_sampler,
        optimizer=identity_optimizer,
        work_policy=LearningWorkPolicy(maximum_predictor_rows=1),
        logging_level="off",
    )
    assert result.stop_reason == "predictor_row_budget"
    assert result.evaluated_rows == 0
    assert result.work.completed_predictor_rows == 0
    assert result.effective_options.work_policy.maximum_predictor_rows == 1
    ledger = LearningLedger(LearningWorkPolicy(maximum_proposal_rounds=1, maximum_training_rows=2))
    assert ledger.begin_round()
    assert not ledger.begin_round()
    with pytest.raises(OverflowError, match="maximum_training_rows"):
        ledger.require_training(3)


def test_streamed_learning_matches_retained_learning_outcomes() -> None:
    """No-retained-trace mode preserves selected designs and completed work."""
    streamed: list = []

    def run(policy: LearningWorkPolicy, sink: Callable | None = None) -> BayesianUncertaintyResult:
        """Run the same formula-based candidate problem with either evidence mode."""
        return train_bayesian_uncertainty(
            lambda x: x,
            Box([0.0], [1.0]),
            initial_model=CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]])),
            iterations=1,
            batch_size=2,
            sampling_function=paired_sampler,
            optimizer=identity_optimizer,
            work_policy=policy,
            trace_sink=sink,
            logging_level="off",
        )

    retained = run(LearningWorkPolicy())
    streamed_result = run(LearningWorkPolicy(retain_trace=False), streamed.append)
    assert_allclose(streamed_result.design_samples, retained.design_samples, rtol=0.0, atol=1e-12)
    assert streamed_result.iterations == ()
    assert_allclose(streamed[0].evaluated_designs, [[0.75]], atol=1e-12)
    assert streamed_result.work.completed_rounds == retained.work.completed_rounds
    assert streamed_result.work.retained_bytes == 0


@pytest.mark.parametrize("stop", ["fit_budget", "no_novel_designs"])
@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
def test_actual_final_snapshot_covers_fit_and_no_novel_counterparts(
    stop: str, mode: SnapshotMode
) -> None:
    """Both regression orchestrators preserve the actual final pre-update data."""
    policy = ActiveLearningSnapshotPolicy(
        mode,
        cadence=3,
        parameter_snapshotter=(lambda model: model.design_samples.copy())
        if mode is SnapshotMode.PARAMETERS
        else None,
    )
    for route in ("bayesian", "top_down"):
        model = CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]]))
        if route == "bayesian":
            result = train_bayesian_uncertainty(
                lambda x: x,
                Box([0.0], [1.0]),
                initial_model=model,
                iterations=4,
                batch_size=2,
                sampling_function=paired_sampler
                if stop == "fit_budget"
                else (lambda box, count, rng: np.full((count, 1), 0.25)),
                optimizer=identity_optimizer,
                maximum_model_fits=1 if stop == "fit_budget" else None,
                snapshot_policy=policy,
                logging_level="off",
            )
        else:
            candidate = 0.75 if stop == "fit_budget" else 0.25
            result = train_top_down(
                CoordinateSurrogate,
                lambda x: x,
                np.empty((0, 1)),
                Box([0.0], [1.0]),
                initial_model=model,
                upper_limits=0.5,
                iterations=4,
                individual_limit_cadence=np.inf,
                limit_strategy=lambda request, point=candidate: CandidateSelection(
                    [[point]], [1.0]
                ),
                maximum_model_fits=1 if stop == "fit_budget" else None,
                snapshot_policy=policy,
            )
        assert result.stop_reason == stop
        record = result.iterations[-1]
        data = (
            record.model_parameters_before_update
            if mode is SnapshotMode.PARAMETERS
            else record.model_before_update.design_samples
        )
        assert_allclose(data, [[0.25]], atol=1e-12)


def test_resumed_training_limit_is_independent_of_new_evaluation_budget() -> None:
    """Stored observations are uncharged expensive rows but obey retention limits."""
    model = CoordinateSurrogate().fit(np.array([[0.25], [0.75]]), np.array([[0.25], [0.75]]))
    with pytest.raises(OverflowError, match="maximum_training_rows"):
        train_bayesian_uncertainty(
            forbidden,
            Box([0.0], [1.0]),
            initial_model=model,
            iterations=0,
            work_policy=LearningWorkPolicy(maximum_training_rows=1),
            max_evaluations=0,
        )


def test_top_down_selected_output_preserves_named_latent_uncertainty() -> None:
    """Selected output metadata remains usable by a quantity-sensitive acquisition.

    Acquisition is a score used to choose the next expensive evaluation.
    """
    strategy = LimitCandidateStrategy(
        number_candidates=2,
        sampler=lambda box, count, rng: np.array([[0.25], [0.75]]),
        acquisition_function=lambda prediction, lower, upper, factor: (
            gaussian_misclassification_probability(
                prediction, lower, upper, uncertainty_kind="latent"
            )
        ),
    )
    model = CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    result = strategy(
        CandidateRequest(
            model,
            Box([0.0], [1.0]),
            np.array([-np.inf]),
            np.array([0.5]),
            1,
            CandidateMode.LIMIT,
            np.random.default_rng(1),
            measure_index=0,
        )
    )
    assert_allclose(result.designs, [[0.25]], atol=1e-12)


def test_tail_interval_probability_preserves_representable_mass() -> None:
    """Positive and negative Gaussian tail intervals retain the same tiny weight."""
    prediction = Prediction([[0.0]], [[1.0]])
    positive = gaussian_misclassification_probability(prediction, np.array([9.0]), np.array([10.0]))
    negative = gaussian_misclassification_probability(
        prediction, np.array([-10.0]), np.array([-9.0])
    )
    assert positive[0] > 1e-20
    assert_allclose(positive, negative, rtol=1e-12, atol=0.0)


def test_nonconvergence_policy_separates_useful_candidates_and_status() -> None:
    """Iteration-limit results remain usable under a deliberate selection policy."""
    result = AcquisitionOptimizationResult([[0.75]], [0.0], False, "iteration_limit", 2, 1)
    assert_allclose(accepted_optimizer_designs(result, Box([0.0], [1.0])), [[0.75]], atol=1e-12)
    with pytest.raises(RuntimeError, match="acquisition_nonconvergence"):
        accepted_optimizer_designs(result, Box([0.0], [1.0]), nonconvergence="error")
    with pytest.raises(ValueError, match="bounds"):
        accepted_optimizer_designs(AcquisitionOptimizationResult([[2.0]]), Box([0.0], [1.0]))


def test_model_selection_groups_and_weighted_loss_have_independent_expectations() -> None:
    """Keep groups together. Check weighted multi-output mean squared error (MSE).

    Check the error against a literal expected value.
    """
    policy = ModelSelectionPolicy(
        partition=[4, 4, 9, 9],
        sample_weights=np.array([1.0, 0.0, 3.0, 0.0]),
        output_weights=np.array([0.0, 1.0]),
    )
    x = np.arange(4.0)[:, None]
    y = np.zeros((4, 2))
    for training, validation in policy.splits(x, y, 2):
        assert not set(training) & set(validation)
        assert set(validation) in ({0, 1}, {2, 3})
    assert policy.score(
        y, np.array([[100.0, 1.0], [0.0, 9.0], [100.0, 3.0], [0.0, 9.0]])
    ) == pytest.approx(7.0)
    model = GaussianProcessSurrogate(
        basis_candidates=("zero", "linear"),
        model_selection_policy=ModelSelectionPolicy(partition=[1, 1, 2, 2]),
        optimize_hyperparameters=False,
        standardize=False,
        noise=0.1,
    ).fit(x, 1.0 + 2.0 * x)
    assert model.selected_basis == "linear"
    assert_allclose(model.predict([[1.5]]).mean, [[4.0]], atol=1e-8)
    assert model.model_selection_fit_count == 4


def test_gp_output_weight_policy_changes_selected_basis_for_competing_outputs() -> None:
    """Weighted selection targets the formula-based linear output over a larger noisy one."""
    x = np.array([[-1.0], [-0.5], [0.5], [1.0]])
    y = np.column_stack((2.0 + x[:, 0], [10.0, -10.0, 10.0, -10.0]))
    options = dict(
        basis_candidates=("zero", "linear"),
        length_scale=1.0,
        optimize_hyperparameters=False,
        standardize=False,
        noise=0.1,
        model_selection_folds=2,
    )
    default = GaussianProcessSurrogate(**options).fit(x, y)
    targeted = GaussianProcessSurrogate(
        **options, model_selection_policy=ModelSelectionPolicy(output_weights=np.array([1.0, 0.0]))
    ).fit(x, y)
    assert default.selected_basis == "zero"
    assert targeted.selected_basis == "linear"
    assert_allclose(targeted.predict([[0.25]]).mean[:, 0], [2.25], atol=1e-8)


def test_point_mapping_retains_practical_default_and_paired_initial_evidence() -> None:
    """Effective controls expose 1000 candidates and only actually evaluated rows."""
    result = train_top_down_mapping(
        lambda x: x,
        [0.0],
        [1.0],
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=3,
        iterations=0,
        initial_sampling_function=lambda box, count, rng: np.array([[0.25], [0.25], [0.75]]),
        logging_level="off",
    )
    assert result.effective_options.candidate_count == 1000
    assert_allclose(result.initial_designs, [[0.25], [0.75]], atol=1e-12)
    assert_allclose(result.initial_performance, [[0.25], [0.75]], atol=1e-12)


def test_point_mapping_retains_effective_acquisition_candidate_override() -> None:
    """The effective candidate count reflects the selected acquisition state.

    Acquisition is a score used to choose the next expensive evaluation.
    """
    result = train_top_down_mapping(
        lambda x: x,
        [0.0],
        [1.0],
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=2,
        iterations=0,
        acquisition_parameters_initial={"NumberOfCandidates": 7},
        logging_level="off",
    )
    assert result.effective_options.candidate_count == 7


def test_array_prediction_equality_has_scalar_value_semantics() -> None:
    """Independent equal predictions compare by value without ambiguous arrays."""
    assert Prediction([[1.0], [2.0]], [[0.1], [0.2]], "latent") == Prediction(
        [[1.0], [2.0]], [[0.1], [0.2]], "latent"
    )
    assert Prediction([[1.0]], [[0.1]], "latent") != Prediction([[1.0]], [[0.1]], "response")


@pytest.mark.parametrize("retry", [False, True])
def test_classifier_query_boundary_precedes_expensive_evaluation(retry: bool) -> None:
    """Both standard and retry prediction batches reject missing result rows."""

    class MalformedClassifier(CoordinateClassifier):
        def predict(self, designs: np.ndarray) -> ClassificationPrediction:
            """Violate the selected query batch while keeping the other valid."""
            rows = designs.shape[0]
            if not retry or rows > 2:
                rows -= 1
            return ClassificationPrediction(np.ones(rows, dtype=bool), np.zeros(rows))

    model = MalformedClassifier(np.array([[0.25]]), np.array([True]))
    with pytest.raises(ValueError, match="classification_batch"):
        train_svm_active(
            forbidden,
            Box([0.0], [1.0]),
            initial_model=model,
            iterations=1,
            candidate_count=2,
            duplicate_retry_multiplier=2,
            sampling_function=lambda box, count, rng: np.full((count, 1), 0.25),
            logging_level="off",
        )


def test_uncertainty_search_query_boundary_precedes_expensive_evaluation() -> None:
    """A malformed uncertainty scan fails before score ranking or evaluation."""

    class MalformedPredictor(CoordinateSurrogate):
        def predict(self, designs: np.ndarray) -> Prediction:
            """Return a deliberately undersized finite prediction matrix."""
            return Prediction([[0.25]])

    model = MalformedPredictor().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    with pytest.raises(ValueError, match="prediction_batch"):
        find_uncertainty_score(
            forbidden,
            model,
            -np.inf,
            0.0,
            number_candidate_samples=2,
            sampling_function=paired_sampler,
        )


@pytest.mark.parametrize(
    "stop", ["evaluation_budget", "fit_budget", "no_novel_designs", "predictor_row_budget"]
)
@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
def test_classifier_sparse_final_snapshot_follows_actual_stop(
    stop: str, mode: SnapshotMode
) -> None:
    """Sparse classifier snapshots retain the actual final pre-update data.

    Snapshots are independent saved copies of model state.
    """
    policy = ActiveLearningSnapshotPolicy(
        mode,
        cadence=3,
        parameter_snapshotter=(lambda model: model.design_samples.copy())
        if mode is SnapshotMode.PARAMETERS
        else None,
    )
    result = train_svm_active(
        lambda x: x,
        Box([0.0], [1.0]),
        initial_model=CoordinateClassifier(np.array([[0.25]]), np.array([True])),
        classifier_trainer=coordinate_classifier_trainer,
        iterations=4,
        candidate_count=2,
        sampling_function=(lambda box, count, rng: np.full((count, 1), 0.25))
        if stop == "no_novel_designs"
        else paired_sampler,
        max_evaluations=1 if stop == "evaluation_budget" else None,
        maximum_model_fits=1 if stop == "fit_budget" else None,
        work_policy=LearningWorkPolicy(maximum_predictor_rows=2)
        if stop == "predictor_row_budget"
        else None,
        snapshot_policy=policy,
        logging_level="off",
    )
    assert result.stop_reason == stop
    record = result.iterations[-1]
    state = (
        record.model_parameters_before_update
        if mode is SnapshotMode.PARAMETERS
        else record.model_before_update.design_samples
    )
    assert_allclose(state, [[0.25]], atol=1e-12)


def test_completion_log_reports_actual_budget_limited_round(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Completion evidence includes an actual round count and stable stop token."""
    caplog.set_level(logging.INFO, logger="designopt.surrogate.classification")
    result = train_svm_active(
        lambda x: x,
        Box([0.0], [1.0]),
        initial_model=CoordinateClassifier(np.array([[0.25]]), np.array([True])),
        classifier_trainer=coordinate_classifier_trainer,
        iterations=4,
        candidate_count=2,
        sampling_function=paired_sampler,
        max_evaluations=1,
    )
    assert result.work.completed_rounds == 1
    assert result.effective_options.maximum_evaluations == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any("evaluation_budget" in message and "1" in message for message in messages)


def test_trace_preflight_rejects_retention_before_candidate_generation() -> None:
    """A known candidate history exceeding its byte cap starts no proposal work."""
    with pytest.raises(OverflowError, match="maximum_retained_bytes"):
        train_bayesian_uncertainty(
            forbidden,
            Box([0.0], [1.0]),
            initial_model=CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]])),
            iterations=4,
            batch_size=2,
            sampling_function=forbidden,
            work_policy=LearningWorkPolicy(maximum_retained_bytes=1),
            logging_level="off",
        )


def test_retained_byte_cap_includes_ordinary_mapping_array_evidence() -> None:
    """Retained arrays inside mapping metadata count toward the maximum retained bytes."""
    ledger = LearningLedger(LearningWorkPolicy(maximum_retained_bytes=16))
    with pytest.raises(OverflowError, match="maximum_retained_bytes"):
        ledger.retain({"observed": np.array([1.0, 2.0, 3.0])})


@pytest.mark.parametrize("cap", ["maximum_predictor_rows", "maximum_proposal_rounds"])
def test_cross_validation_preflights_known_total_before_fitting(cap: str) -> None:
    """Known fold and held-out query totals fail before a model is constructed."""
    with pytest.raises(OverflowError, match=cap):
        cross_validate(
            forbidden,
            np.arange(4.0)[:, None],
            np.arange(4.0),
            n_folds=2,
            work_policy=LearningWorkPolicy(**{cap: 1}),
        )


def test_gaussian_inside_complement_retains_multioutput_far_tail_mass() -> None:
    """The probability of a rare violation survives a nearly unit inside mass."""
    result = gaussian_misclassification_probability(
        Prediction([[0.0, 0.0]], [[1.0, 1.0]]), np.array([-9.0, -9.0]), np.array([np.inf, np.inf])
    )
    assert_allclose(result, [2.257176811907665e-19], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("route", ["limit", "exploration"])
def test_standalone_gp_acquisition_uses_named_latent_uncertainty(route: str) -> None:
    """Direct samplers consume latent Gaussian process (GP) deviations despite the public response
    default.
    """
    model = GaussianProcessSurrogate(
        noise=0.25, optimize_hyperparameters=False, standardize=False
    ).fit([[0.0], [1.0]], [0.0, 2.0])
    starts = np.array([[0.3], [0.7]])
    captured: list[Prediction] = []

    def acquisition(
        prediction: Prediction, lower: np.ndarray, upper: np.ndarray, factor: float
    ) -> np.ndarray:
        """Record the consumed uncertainty quantity and return its deviations."""
        captured.append(prediction)
        return prediction.standard_deviation[:, 0]

    def optimize(
        acquisition: Callable,
        box: Box,
        start: np.ndarray,
        constraint: object,
        rng: np.random.Generator,
    ) -> AcquisitionOptimizationResult:
        """Evaluate the start and preserve its usable bounded coordinates."""
        score = acquisition(start[None, :])
        return AcquisitionOptimizationResult(start[None, :], -score, True, "converged", 1, 0)

    sampler = (
        sample_limit_optimal_acquisition
        if route == "limit"
        else sample_exploration_optimal_acquisition
    )
    result = sampler(
        model,
        Box([0.0], [1.0]),
        0,
        -np.inf,
        1.0,
        0.0,
        sampling_function=lambda box, count, rng: starts,
        batch_trial_size=2,
        acquisition_function=acquisition,
        optimizer=optimize,
        rng=np.random.default_rng(1),
    )
    assert np.all(Box([0.0], [1.0]).classify(result)[0])
    assert all(prediction.uncertainty_kind == "latent" for prediction in captured)
    deviations = np.vstack([prediction.standard_deviation for prediction in captured])
    assert_allclose(
        model.predict(starts).standard_deviation ** 2 - deviations**2, [[0.25], [0.25]], atol=1e-12
    )


def test_direct_candidate_strategies_request_latent_gp_acquisition_quantity() -> None:
    """Match direct strategy requests to latent Gaussian process (GP) uncertainty formulas."""
    model = GaussianProcessSurrogate(
        noise=0.25, optimize_hyperparameters=False, standardize=False
    ).fit([[0.0], [1.0]], [0.0, 2.0])
    starts = np.array([[0.3], [0.7]])

    def pool_sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Return the controlled finite acquisition batch.

        Acquisition is a score used to choose the next expensive evaluation.
        """
        return starts

    exploration = ExplorationCandidateStrategy(
        sampler=pool_sampler, number_candidates=2, save_candidates=True
    )
    request = CandidateRequest(
        model,
        Box([0.0], [1.0]),
        np.array([-np.inf]),
        np.array([1.0]),
        1,
        CandidateMode.EXPLORATION,
        np.random.default_rng(1),
    )
    selection = exploration(request)
    assert_allclose(
        selection.candidate_acquisition,
        model.predict(starts, uncertainty_kind="latent").standard_deviation[:, 0],
        atol=1e-12,
    )
    limit = LimitCandidateStrategy(
        sampler=pool_sampler,
        number_candidates=2,
        acquisition_function=lambda prediction, lower, upper, factor: (
            gaussian_misclassification_probability(
                prediction, lower, upper, uncertainty_kind="latent"
            )
        ),
    )
    assert np.all(request.design_space.classify(limit(request).designs)[0])


def test_top_down_stream_preserves_all_evaluated_mapping_channels() -> None:
    """Streaming without trace retention still emits complete paired bottom-up outputs."""
    records: list = []
    result = train_top_down_mapping(
        lambda x: (x, 2.0 * x, {"sensor": "controlled"}),
        [0.0],
        [1.0],
        initial_model=CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]])),
        iterations=1,
        limit_strategy=lambda request: CandidateSelection([[0.75]], [1.0]),
        pure_exploration_cadence=None,
        individual_limit_cadence=np.inf,
        work_policy=LearningWorkPolicy(retain_trace=False),
        trace_sink=records.append,
        logging_level="off",
    )
    assert result.iterations == ()
    assert_allclose(records[0].performance, [[0.75]], atol=1e-12)
    assert_allclose(records[0].physical_feasibility, [[1.5]], atol=1e-12)
    assert records[0].mapping_metadata["sensor"] == "controlled"


def test_top_down_empty_round_final_checkpoint_preserves_proposal_stop_reason() -> None:
    """A proposal-capped empty route retains final state without claiming no-progress exhaustion."""
    result = train_top_down(
        CoordinateSurrogate,
        forbidden,
        np.empty((0, 1)),
        Box([0.0], [1.0]),
        initial_model=CoordinateSurrogate().fit(np.array([[0.25]]), np.array([[0.25]])),
        iterations=4,
        individual_limit_cadence=None,
        pure_exploration_cadence=None,
        work_policy=LearningWorkPolicy(maximum_proposal_rounds=1, maximum_no_progress_rounds=3),
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=3),
    )
    assert result.stop_reason == "proposal_round_budget"
    assert_allclose(result.iterations[-1].model_before_update.design_samples, [[0.25]], atol=1e-12)


@pytest.mark.parametrize("backend", ["uncertainty", "internal", "directional"])
def test_builtin_optimizers_report_useful_iteration_limited_candidates(backend: str) -> None:
    """Every maintained optimizer separates bounded output and convergence evidence."""
    box = Box([0.0], [1.0])
    starts = np.array([[0.1]])
    rng = np.random.default_rng(1)

    def acquisition(designs: np.ndarray) -> np.ndarray:
        """Return a smooth acquisition whose optimum is away from the start.

        Acquisition is a score used to choose the next expensive evaluation.
        """
        return np.sin(8.0 * designs[:, 0])

    if backend == "uncertainty":
        result = scipy_uncertainty_optimizer(acquisition, box, starts, rng, options={"maxiter": 0})
    elif backend == "internal":
        result = scipy_internal_acquisition_optimizer(
            acquisition, box, starts[0], None, rng, options={"maxiter": 1}
        )
    else:
        result = DirectionalLineOptimizer(maximum_iterations=1)(acquisition, box, starts, rng)
    assert result.converged is False
    assert result.status_codes
    assert result.predictor_rows > 0
    assert np.all(box.classify(accepted_optimizer_designs(result, box))[0])


def test_requested_unsupported_fitting_metadata_raises_at_backend() -> None:
    """Unsupported explicit metadata is rejected instead of silently ignored."""
    model = SklearnRegressorSurrogate(LinearRegression())
    with pytest.raises(TypeError, match="unsupported_payload"):
        model.fit(
            [[0.0], [1.0]],
            [1.0, 3.0],
            fit_metadata=FitMetadataPolicy(static_options={"unsupported_payload": True}),
        )


def test_selection_weight_scaling_and_zero_exclusion_preserve_literal_loss() -> None:
    """Finite large weights normalize safely and zero-weight outliers are excluded."""
    policy = ModelSelectionPolicy(
        sample_weights=np.array([1e308, 1e308, 0.0]), output_weights=np.array([1e308, 0.0])
    )
    loss = policy.score(np.zeros((3, 2)), np.array([[1.0, 1e308], [3.0, -1e308], [1e308, 1e308]]))
    assert loss == pytest.approx(5.0)


def test_cascade_factory_exposes_optimizer_and_scoped_controls() -> None:
    """The convenience factory can fit through a configured injected optimizer."""

    def optimizer(objective: Callable, initial: np.ndarray, **options: object) -> OptimizeResult:
        """Select the all-zero formula-based network using the explicit caller control."""
        if options["options"]["zero_parameters"] is not True:
            raise ValueError("zero_parameters")
        parameters = np.zeros_like(initial)
        return OptimizeResult(x=parameters, fun=objective(parameters)[0], success=True)

    model = cascade_forward_network_surrogate(
        hidden_layer_sizes=(2,), optimizer=optimizer, optimizer_options={"zero_parameters": True}
    ).fit([[0.0], [1.0]], [1.0, 1.0])
    assert_allclose(model.predict([[0.25], [0.75]]).mean, [[1.0], [1.0]], atol=1e-12)
