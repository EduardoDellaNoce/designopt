"""Export surrogate models, validation metrics, and active-learning entry points.

Surrogate models predict expensive response measures from evaluated designs.
Active learning selects new designs from model uncertainty or requirement boundaries.

Importing this package imports every listed name directly. This is an eager import.
It does not import Matplotlib. scikit-learn loads when a function first needs one of its models.
Import plots from ``designopt.surrogate.plotting``, ``designopt.surrogate.classifier_plotting``,
and ``designopt.surrogate.boundary_plotting``.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.surrogate.acquisition import AcquisitionOptimizationResult, CandidateSelection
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
from designopt.surrogate.cascade_models import CascadeForwardSurrogate
from designopt.surrogate.classification import (
    ClassificationPrediction,
    SklearnSvmClassifier,
    SvmActiveLearningOptions,
    SvmActiveLearningResult,
    classify_designs,
    train_svm_active,
    train_svm_classifier,
)
from designopt.surrogate.fitting import FitMetadataPolicy
from designopt.surrogate.gaussian_process import (
    GaussianProcessSurrogate,
    gaussian_process_search_surrogate,
)
from designopt.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    LearningRunOptions,
    LearningStopReason,
)
from designopt.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    ModelParameterSnapshotter,
    SnapshotMode,
)
from designopt.surrogate.linear_models import LinearSurrogate
from designopt.surrogate.metrics import RegressionMetrics, regression_metrics
from designopt.surrogate.model_protocols import (
    Prediction,
    SurrogateModel,
    predict_measures,
    select_prediction,
    validate_prediction_batch,
)
from designopt.surrogate.model_selection import ModelSelectionPolicy
from designopt.surrogate.nonlinear_models import NonlinearSurrogate, quadratic_response
from designopt.surrogate.polynomial_models import PolynomialSurrogate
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
    DirectionalLineOptimizer,
    ExplorationCandidateStrategy,
    LimitCandidateStrategy,
    RegionalCandidateStrategy,
    TopDownActiveLearningResult,
    normal_direction_sampler,
    train_top_down,
    train_top_down_mapping,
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
    "LearningStopReason",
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
    "uniform_design_box_sampler",
    "uniform_direction_sampler",
    "validate_prediction_batch",
    "validate_uncertainty_threshold",
]
