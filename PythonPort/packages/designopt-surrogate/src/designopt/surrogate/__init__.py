"""Export surrogate models, validation metrics, and active-learning entry points.

Surrogate models predict expensive response measures from evaluated designs.
Active learning selects new designs from model uncertainty or requirement boundaries.

Public names load their owning modules only when requested.
This is lazy loading. Importing a schema or protocol does not load unrelated plots.
Required dependencies remain required; their errors can occur at first export use.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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

_EXPORT_MODULES: dict[str, str] = {
    "AcquisitionOptimizationResult": "designopt.surrogate.acquisition",
    "ActiveLearningResult": "designopt.surrogate.active_learning",
    "ActiveLearningSnapshotPolicy": "designopt.surrogate.learning_snapshots",
    "BayesianMeasureSelection": "designopt.surrogate.active_learning",
    "BayesianUncertaintyOptions": "designopt.surrogate.active_learning",
    "BayesianUncertaintyResult": "designopt.surrogate.active_learning",
    "BottomUpEvaluation": "designopt.surrogate.learning_boundaries",
    "CandidateMode": "designopt.surrogate.top_down",
    "CandidateRequest": "designopt.surrogate.top_down",
    "CandidateSelection": "designopt.surrogate.top_down",
    "CascadeForwardSurrogate": "designopt.surrogate.models",
    "ClassificationPrediction": "designopt.surrogate.classification",
    "CrossValidationFold": "designopt.surrogate.validation",
    "CrossValidationResult": "designopt.surrogate.validation",
    "DirectionalLineOptimizer": "designopt.surrogate.top_down",
    "ExplorationCandidateStrategy": "designopt.surrogate.top_down",
    "FitMetadataPolicy": "designopt.surrogate.fitting",
    "GaussianProcessSurrogate": "designopt.surrogate.models",
    "LearningRunOptions": "designopt.surrogate.learning_work",
    "LearningWorkEvidence": "designopt.surrogate.learning_work",
    "LearningWorkPolicy": "designopt.surrogate.learning_work",
    "LimitCandidateStrategy": "designopt.surrogate.top_down",
    "LinearSurrogate": "designopt.surrogate.models",
    "ModelParameterSnapshotter": "designopt.surrogate.learning_snapshots",
    "ModelSelectionPolicy": "designopt.surrogate.model_selection",
    "NonlinearSurrogate": "designopt.surrogate.models",
    "PolynomialSurrogate": "designopt.surrogate.models",
    "Prediction": "designopt.surrogate.model_protocols",
    "RegionalCandidateStrategy": "designopt.surrogate.top_down",
    "RegressionMetrics": "designopt.surrogate.metrics",
    "SklearnRegressorSurrogate": "designopt.surrogate.sklearn_models",
    "SklearnSvmClassifier": "designopt.surrogate.classification",
    "SnapshotMode": "designopt.surrogate.learning_snapshots",
    "SurrogateModel": "designopt.surrogate.model_protocols",
    "SvmActiveLearningOptions": "designopt.surrogate.classification",
    "SvmActiveLearningResult": "designopt.surrogate.classification",
    "TopDownActiveLearningResult": "designopt.surrogate.top_down",
    "UncertaintyScoreSearchResult": "designopt.surrogate.validation",
    "UncertaintyThresholdResult": "designopt.surrogate.validation",
    "cascade_forward_network_surrogate": "designopt.surrogate.sklearn_models",
    "classify_designs": "designopt.surrogate.classification",
    "cross_validate": "designopt.surrogate.validation",
    "ensemble_tree_surrogate": "designopt.surrogate.sklearn_models",
    "find_uncertainty_score": "designopt.surrogate.validation",
    "gaussian_misclassification_acquisition": "designopt.surrogate.active_learning",
    "gaussian_misclassification_probability": "designopt.surrogate.active_learning",
    "gaussian_process_search_surrogate": "designopt.surrogate.models",
    "hyperparameter_search_surrogate": "designopt.surrogate.sklearn_models",
    "kernel_surrogate": "designopt.surrogate.sklearn_models",
    "neural_network_surrogate": "designopt.surrogate.sklearn_models",
    "normal_direction_sampler": "designopt.surrogate.top_down",
    "plot_classifier_decision_boundary_2d": "designopt.surrogate.classifier_plotting",
    "plot_classifier_decision_boundary_3d": "designopt.surrogate.classifier_plotting",
    "plot_classifier_training_data_2d": "designopt.surrogate.classifier_plotting",
    "plot_classifier_training_data_3d": "designopt.surrogate.classifier_plotting",
    "plot_cross_validation_predictions": "designopt.surrogate.plotting",
    "plot_data_scatter_full": "designopt.surrogate.plotting",
    "plot_surrogate_boundary": "designopt.surrogate.boundary_plotting",
    "plot_surrogate_sections": "designopt.surrogate.plotting",
    "plot_top_down_iteration_progress": "designopt.surrogate.plotting",
    "predict_measures": "designopt.surrogate.model_protocols",
    "quadratic_response": "designopt.surrogate.models",
    "random_initial_point_selector": "designopt.surrogate.sampling",
    "regression_metrics": "designopt.surrogate.metrics",
    "regression_tree_surrogate": "designopt.surrogate.sklearn_models",
    "sample_exploration_line_search": "designopt.surrogate.sampling",
    "sample_exploration_optimal_acquisition": "designopt.surrogate.sampling",
    "sample_exploration_random": "designopt.surrogate.sampling",
    "sample_limit_line_search": "designopt.surrogate.sampling",
    "sample_limit_optimal_acquisition": "designopt.surrogate.sampling",
    "sample_limit_random": "designopt.surrogate.sampling",
    "scipy_internal_acquisition_optimizer": "designopt.surrogate.sampling",
    "scipy_uncertainty_optimizer": "designopt.surrogate.active_learning",
    "select_prediction": "designopt.surrogate.model_protocols",
    "stepwise_linear_surrogate": "designopt.surrogate.sklearn_models",
    "svm_regression_surrogate": "designopt.surrogate.sklearn_models",
    "train_active": "designopt.surrogate.active_learning",
    "train_bayesian_uncertainty": "designopt.surrogate.active_learning",
    "train_svm_active": "designopt.surrogate.classification",
    "train_svm_classifier": "designopt.surrogate.classification",
    "train_top_down": "designopt.surrogate.top_down",
    "train_top_down_mapping": "designopt.surrogate.top_down",
    "uniform_box_sampler": "designopt.surrogate.active_learning",
    "uniform_candidate_sampler": "designopt.surrogate.top_down",
    "uniform_design_box_sampler": "designopt.surrogate.active_learning",
    "uniform_direction_sampler": "designopt.surrogate.sampling",
    "validate_prediction_batch": "designopt.surrogate.model_protocols",
    "validate_uncertainty_threshold": "designopt.surrogate.validation",
}


def __getattr__(name: str) -> object:
    """Load the owner of a requested public export and retain its binding.

    Parameters
    ----------
    name : str
        Public function, class, or policy requested from this package.

    Returns
    -------
    object
        The owning module's exported value. Later requests reuse this binding.

    Raises
    ------
    AttributeError
        If the name is not a public export.

    Notes
    -----
    Import each owner only when its export is requested. This is lazy loading.
    It keeps unrelated solvers and plotting modules out of narrow imports.
    Dependency errors can therefore occur when an export is first requested.
    """
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List public exports before their owning modules are loaded.

    Returns
    -------
    list of str
        Available package bindings and deferred public exports.

    Notes
    -----
    Listing names does not request their values or import their owners.
    This preserves interactive discovery, such as completion and Python dir().
    """
    return sorted(set(globals()) | set(_EXPORT_MODULES))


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
