"""Surrogate models, metrics, cross-validation, and active learning.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.surrogates.active_learning import (
    ActiveLearningIteration,
    ActiveLearningResult,
    gaussian_misclassification_acquisition,
    train_active,
)
from designopt.surrogates.classification import (
    ClassificationModel,
    ClassificationPrediction,
    SklearnSvmClassifier,
    train_svm_classifier,
)
from designopt.surrogates.metrics import RegressionMetrics, regression_metrics
from designopt.surrogates.models import (
    GaussianProcessSurrogate,
    LinearSurrogate,
    PolynomialSurrogate,
    Prediction,
    SurrogateModel,
)
from designopt.surrogates.sklearn_models import SklearnRegressorSurrogate
from designopt.surrogates.top_down import (
    CandidateMode,
    CandidateOptimizer,
    CandidateRequest,
    CandidateSampler,
    CandidateSelection,
    CandidateStrategy,
    ExplorationCandidateStrategy,
    LimitCandidateStrategy,
    TopDownActiveLearningResult,
    TopDownIteration,
    train_top_down,
    uniform_candidate_sampler,
)
from designopt.surrogates.validation import (
    CrossValidationResult,
    UncertaintyThresholdResult,
    cross_validate,
    validate_uncertainty_threshold,
)

__all__: list[str] = [
    "ActiveLearningIteration",
    "ActiveLearningResult",
    "CandidateMode",
    "CandidateOptimizer",
    "CandidateRequest",
    "CandidateSampler",
    "CandidateSelection",
    "CandidateStrategy",
    "ClassificationModel",
    "ClassificationPrediction",
    "CrossValidationResult",
    "ExplorationCandidateStrategy",
    "GaussianProcessSurrogate",
    "LimitCandidateStrategy",
    "LinearSurrogate",
    "PolynomialSurrogate",
    "Prediction",
    "RegressionMetrics",
    "SklearnRegressorSurrogate",
    "SklearnSvmClassifier",
    "SurrogateModel",
    "TopDownActiveLearningResult",
    "TopDownIteration",
    "UncertaintyThresholdResult",
    "cross_validate",
    "gaussian_misclassification_acquisition",
    "regression_metrics",
    "train_active",
    "train_svm_classifier",
    "train_top_down",
    "uniform_candidate_sampler",
    "validate_uncertainty_threshold",
]
