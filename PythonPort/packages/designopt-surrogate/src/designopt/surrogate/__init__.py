"""Export surrogate models, validation metrics, and active-learning entry points.

Surrogate models predict expensive response measures from evaluated designs.
Active learning selects new designs from model uncertainty or requirement boundaries.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.surrogate.acquisition import AcquisitionOptimizationResult
from designopt.surrogate.active_learning import (
    ActiveLearningResult,
    BayesianMeasureSelection,
    BayesianUncertaintyOptions,
    BayesianUncertaintyResult,
    gaussian_misclassification_acquisition,
    gaussian_misclassification_probability,
    scipy_uncertainty_optimizer,
    train_active,
    train_bayesian_uncertainty,
    uniform_box_sampler,
    uniform_design_box_sampler,
)
from designopt.surrogate.boundary_plotting import plot_surrogate_boundary
from designopt.surrogate.classification import (
    ClassificationPrediction,
    SklearnSvmClassifier,
    SvmActiveLearningOptions,
    SvmActiveLearningResult,
    classify_designs,
    train_svm_active,
    train_svm_classifier,
)
from designopt.surrogate.classifier_plotting import (
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
    plot_classifier_training_data_2d,
    plot_classifier_training_data_3d,
)
from designopt.surrogate.fitting import FitMetadataPolicy
from designopt.surrogate.learning_boundaries import BottomUpEvaluation
from designopt.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    ModelParameterSnapshotter,
    SnapshotMode,
)
from designopt.surrogate.learning_work import (
    LearningRunOptions,
    LearningWorkEvidence,
    LearningWorkPolicy,
)
from designopt.surrogate.metrics import RegressionMetrics, regression_metrics
from designopt.surrogate.model_protocols import validate_prediction_batch
from designopt.surrogate.model_selection import ModelSelectionPolicy
from designopt.surrogate.models import (
    CascadeForwardSurrogate,
    GaussianProcessSurrogate,
    LinearSurrogate,
    NonlinearSurrogate,
    PolynomialSurrogate,
    Prediction,
    SurrogateModel,
    gaussian_process_search_surrogate,
    predict_measures,
    quadratic_response,
    select_prediction,
)
from designopt.surrogate.plotting import (
    plot_cross_validation_predictions,
    plot_data_scatter_full,
    plot_surrogate_sections,
    plot_top_down_iteration_progress,
)
from designopt.surrogate.sampling import (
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
from designopt.surrogate.sklearn_models import (
    SklearnRegressorSurrogate,
    cascade_forward_network_surrogate,
    ensemble_tree_surrogate,
    hyperparameter_search_surrogate,
    kernel_surrogate,
    neural_network_surrogate,
    regression_tree_surrogate,
    stepwise_linear_surrogate,
    svm_regression_surrogate,
)
from designopt.surrogate.top_down import (
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    DirectionalLineOptimizer,
    ExplorationCandidateStrategy,
    LimitCandidateStrategy,
    RegionalCandidateStrategy,
    TopDownActiveLearningResult,
    normal_direction_sampler,
    train_top_down,
    train_top_down_mapping,
    uniform_candidate_sampler,
)
from designopt.surrogate.validation import (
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
    "CandidateMode",
    "CandidateRequest",
    "CandidateSelection",
    "CascadeForwardSurrogate",
    "ClassificationPrediction",
    "CrossValidationFold",
    "CrossValidationResult",
    "DirectionalLineOptimizer",
    "ExplorationCandidateStrategy",
    "FitMetadataPolicy",
    "GaussianProcessSurrogate",
    "LearningRunOptions",
    "LearningWorkEvidence",
    "LearningWorkPolicy",
    "LimitCandidateStrategy",
    "LinearSurrogate",
    "ModelParameterSnapshotter",
    "ModelSelectionPolicy",
    "NonlinearSurrogate",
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
    "TopDownActiveLearningResult",
    "UncertaintyScoreSearchResult",
    "UncertaintyThresholdResult",
    "cascade_forward_network_surrogate",
    "classify_designs",
    "cross_validate",
    "ensemble_tree_surrogate",
    "find_uncertainty_score",
    "gaussian_misclassification_acquisition",
    "gaussian_misclassification_probability",
    "gaussian_process_search_surrogate",
    "hyperparameter_search_surrogate",
    "kernel_surrogate",
    "neural_network_surrogate",
    "normal_direction_sampler",
    "plot_classifier_decision_boundary_2d",
    "plot_classifier_decision_boundary_3d",
    "plot_classifier_training_data_2d",
    "plot_classifier_training_data_3d",
    "plot_cross_validation_predictions",
    "plot_data_scatter_full",
    "plot_surrogate_boundary",
    "plot_surrogate_sections",
    "plot_top_down_iteration_progress",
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
    "uniform_candidate_sampler",
    "uniform_design_box_sampler",
    "uniform_direction_sampler",
    "validate_prediction_batch",
    "validate_uncertainty_threshold",
]
