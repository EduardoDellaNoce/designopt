# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Export surrogate models, validation metrics, and active-learning entry points.

Surrogate models predict expensive response measures from evaluated designs.
Active learning selects new designs from model uncertainty or requirement boundaries.

Importing this package imports every listed name directly. This is an eager import.
It does not import Matplotlib. scikit-learn loads when a function first needs one of its models.
Import plots from ``designoptpy.surrogate.plotting``, ``designoptpy.surrogate.classifier_plotting``,
and ``designoptpy.surrogate.boundary_plotting``.
"""

from designoptpy.surrogate.acquisition import AcquisitionOptimizationResult, CandidateSelection
from designoptpy.surrogate.active_learning import (
    ActiveLearningResult,
    BayesianMeasureSelection,
    BayesianUncertaintyOptions,
    BayesianUncertaintyResult,
    gaussian_straddle_acquisition,
    scipy_uncertainty_optimizer,
    train_active,
    train_bayesian_uncertainty,
    uniform_box_sampler,
    uniform_design_box_sampler,
)
from designoptpy.surrogate.boundary_band import BoundaryBandSelection, select_boundary_band
from designoptpy.surrogate.cascade_models import CascadeForwardSurrogate
from designoptpy.surrogate.classification import (
    ClassificationPredicate,
    ClassificationPrediction,
    PeriodicSearchSvmTrainer,
    SklearnSvmClassifier,
    SvmActiveLearningOptions,
    SvmActiveLearningResult,
    SvmHoldoutValidation,
    SvmKFoldValidation,
    SvmPartitionValidation,
    classify_designs,
    train_svm_active,
    train_svm_classifier,
)
from designoptpy.surrogate.fitting import FitMetadataPolicy
from designoptpy.surrogate.gaussian_process import GaussianProcessSurrogate
from designoptpy.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    LearningRunOptions,
    LearningStopReason,
)
from designoptpy.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    MissingModelSnapshotWarning,
    ModelParameterSnapshotter,
    SnapshotMode,
)
from designoptpy.surrogate.linear_models import LinearSurrogate
from designoptpy.surrogate.metrics import RegressionMetrics, regression_metrics
from designoptpy.surrogate.model_protocols import (
    Prediction,
    SurrogateModel,
    predict_measures,
    select_prediction,
    validate_prediction_batch,
)
from designoptpy.surrogate.model_selection import ModelSelectionPolicy
from designoptpy.surrogate.nonlinear_models import NonlinearSurrogate, quadratic_response
from designoptpy.surrogate.polynomial_models import PolynomialSurrogate
from designoptpy.surrogate.sampling import (
    default_candidate_count,
    random_initial_point_selector,
    sample_exploration_line_search,
    sample_exploration_optimal_acquisition,
    sample_exploration_random,
    sample_limit_line_search,
    sample_limit_optimal_acquisition,
    sample_limit_random,
    scipy_internal_acquisition_optimizer,
    uniform_direction_sampler,
)
from designoptpy.surrogate.sklearn_models import (
    SklearnRegressorSurrogate,
    ensemble_tree_surrogate,
    hyperparameter_search_surrogate,
    kernel_surrogate,
    neural_network_surrogate,
    regression_tree_surrogate,
    stepwise_linear_surrogate,
    svm_regression_surrogate,
)
from designoptpy.surrogate.top_down import (
    CandidateMode,
    CandidateRequest,
    DirectionalLineOptimizer,
    ExplorationCandidateStrategy,
    LimitCandidateStrategy,
    RegionalCandidateStrategy,
    TopDownActiveLearningResult,
    normal_direction_sampler,
    train_top_down,
    train_top_down_mapping,
)
from designoptpy.surrogate.validation import (
    CrossValidationFold,
    CrossValidationResult,
    UncertaintyScoreSearchResult,
    UncertaintyThresholdResult,
    cross_validate,
    find_uncertainty_score,
    validate_uncertainty_threshold,
)

__all__: list[str] = [
    "AcquisitionOptimizationResult",
    "ActiveLearningResult",
    "ActiveLearningSnapshotPolicy",
    "BayesianMeasureSelection",
    "BayesianUncertaintyOptions",
    "BayesianUncertaintyResult",
    "BottomUpEvaluation",
    "BoundaryBandSelection",
    "CandidateMode",
    "CandidateRequest",
    "CandidateSelection",
    "CascadeForwardSurrogate",
    "ClassificationPredicate",
    "ClassificationPrediction",
    "CrossValidationFold",
    "CrossValidationResult",
    "DirectionalLineOptimizer",
    "ExplorationCandidateStrategy",
    "FitMetadataPolicy",
    "GaussianProcessSurrogate",
    "LearningRunOptions",
    "LearningStopReason",
    "LimitCandidateStrategy",
    "LinearSurrogate",
    "MissingModelSnapshotWarning",
    "ModelParameterSnapshotter",
    "ModelSelectionPolicy",
    "NonlinearSurrogate",
    "PeriodicSearchSvmTrainer",
    "PolynomialSurrogate",
    "Prediction",
    "RegionalCandidateStrategy",
    "RegressionMetrics",
    "SklearnRegressorSurrogate",
    "SklearnSvmClassifier",
    "SnapshotMode",
    "SurrogateModel",
    "SvmActiveLearningOptions",
    "SvmActiveLearningResult",
    "SvmHoldoutValidation",
    "SvmKFoldValidation",
    "SvmPartitionValidation",
    "TopDownActiveLearningResult",
    "UncertaintyScoreSearchResult",
    "UncertaintyThresholdResult",
    "classify_designs",
    "cross_validate",
    "default_candidate_count",
    "ensemble_tree_surrogate",
    "find_uncertainty_score",
    "gaussian_straddle_acquisition",
    "hyperparameter_search_surrogate",
    "kernel_surrogate",
    "neural_network_surrogate",
    "normal_direction_sampler",
    "predict_measures",
    "quadratic_response",
    "random_initial_point_selector",
    "regression_metrics",
    "regression_tree_surrogate",
    "sample_exploration_line_search",
    "sample_exploration_optimal_acquisition",
    "sample_exploration_random",
    "sample_limit_line_search",
    "sample_limit_optimal_acquisition",
    "sample_limit_random",
    "scipy_internal_acquisition_optimizer",
    "scipy_uncertainty_optimizer",
    "select_boundary_band",
    "select_prediction",
    "stepwise_linear_surrogate",
    "svm_regression_surrogate",
    "train_active",
    "train_bayesian_uncertainty",
    "train_svm_active",
    "train_svm_classifier",
    "train_top_down",
    "train_top_down_mapping",
    "uniform_box_sampler",
    "uniform_design_box_sampler",
    "uniform_direction_sampler",
    "validate_prediction_batch",
    "validate_uncertainty_threshold",
]
