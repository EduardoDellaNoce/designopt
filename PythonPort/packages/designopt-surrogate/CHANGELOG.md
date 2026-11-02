# Changelog

## Unreleased

First-release summary. No version of `designopt-surrogate` has been released yet.
This distribution provides surrogate models, classifiers, validation metrics, plots, and active learning.
A surrogate predicts expensive response measures from evaluated designs. Import it through `designopt.surrogate`.

- Learning stop reasons are `iterations-completed`, `evaluation-budget`, and `no-novel-designs`.
- `optimize_hyperparameters` of `GaussianProcessSurrogate` selects `length_scale`, `signal`, `noise`, and `shape`, compared exactly.
  The aliases `kernelscale` and `sigma` and the normalization of case and separators are removed.
- Novelty filtering with `allow_repeated_evaluations=False` also removes repeats inside one proposal batch.
  A proposal batch can therefore hold fewer rows than before, and each row is a new expensive design.
- `neural_network_surrogate` defaults to 10 hyperbolic-tangent units, `alpha=0`, L-BFGS, and 1000 iterations, with standardized inputs and outputs.
  An untuned comparison on four smooth responses favored this base in 10 of 12 cases. Tradeoff: a smaller full-batch fit costs less and has less capacity than the previous 100 Adam units, so fitted values move.
- `gaussian_straddle_acquisition` replaces `gaussian_misclassification_acquisition`.
  The score is an uncertainty bonus minus the distance to a response limit, rather than a probability.
- Learning records name mapping diagnostics `response_metadata`; the top-down result uses `initial_response_metadata`.
  `ModelSelectionPolicy` names custom scorer keyword options `score_options` instead of `scoring_options`.

- Regression models: `LinearSurrogate`, `PolynomialSurrogate`, `NonlinearSurrogate`, `GaussianProcessSurrogate`, and `CascadeForwardSurrogate`.
  `SklearnRegressorSurrogate` and its factories (`kernel_surrogate`, `regression_tree_surrogate`, `ensemble_tree_surrogate`,
  `svm_regression_surrogate`, and `neural_network_surrogate`) adapt scikit-learn estimators.
  The factories tune their estimators by default; `parameter_space=None` fits once without a search.
- Predictions: `predict_measures` and `select_prediction` select outputs by index or Boolean mask.
  A prediction keeps its uncertainty when the model provides one; otherwise the uncertainty is `None`.
- Classification: `classify_designs` labels designs against inclusive limits.
  `train_svm_classifier` fits a two-class or one-class support-vector machine (SVM).
- Active learning: `train_active`, `train_bayesian_uncertainty`, `train_top_down`, `train_top_down_mapping`, and `train_svm_active`
  select new designs by their own rules. Iteration and evaluation budgets stop each run, and the result states the stop reason.
- Validation: `cross_validate`, `regression_metrics`, and observed classification-uncertainty thresholds.
  `FitMetadataPolicy` and `ModelSelectionPolicy` keep observation weights and row metadata with their rows.
- Plots: `designopt.surrogate.plotting`, `designopt.surrogate.classifier_plotting`, and `designopt.surrogate.boundary_plotting`.
  The package root does not import Matplotlib.
- Requirements: Python 3.12 to 3.14, `designopt-core`, NumPy, SciPy 1.12 or later, Matplotlib 3.11 or later, and scikit-learn.
  scikit-learn loads when a function first needs one of its models. The distribution has no optional extras.
- Limits: with the default randomized search, a tuned factory costs about 251 estimator fits per output for every fit and update.
  An unavailable uncertainty threshold does not imply trust in a prediction.

The [README](README.md) states the models, the active-learning rules, the budgets, and the supported numeric domain.
