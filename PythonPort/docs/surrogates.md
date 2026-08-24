# Surrogate models API

The `designopt.surrogate` namespace provides surrogate model families,
regression metrics, cross-validation, active-learning classifier and
regressor training, and top-down region-guided sampling.

## Model families

Every surrogate implements the same `SurrogateModel` protocol: fit on
sample-major design/measure arrays and predict a `Prediction` (mean, and
uncertainty where the model provides one). Native implementations are
`LinearSurrogate`, `PolynomialSurrogate`, `CascadeForwardSurrogate`, and
`GaussianProcessSurrogate`; `predict_measures` and `select_prediction` are
shared helpers for evaluating and unwrapping predictions. `NonlinearSurrogate`
wraps an arbitrary parametric `NonlinearModelFunction` with least-squares
fitting; `quadratic_response` is a ready-made one.

`designopt.surrogate.sklearn_models` provides scikit-learn-backed surrogates
behind the same protocol: `kernel_surrogate` (kernel ridge),
`ensemble_tree_surrogate`, `regression_tree_surrogate`,
`neural_network_surrogate`, `cascade_forward_network_surrogate`,
`stepwise_linear_surrogate`, and `svm_regression_surrogate`, all returning a
`SklearnRegressorSurrogate`.

`gaussian_process_search_surrogate` performs deterministic cross-validated
selection across native GP kernel and basis families, then retains the chosen
families and candidate scores. Each scikit-learn factory accepts
`parameter_space`, `search_method`, and `search_options` for grid or randomized
cross-validation; fitted search objects and their `best_params_`/`cv_results_`
are available through `SklearnRegressorSurrogate.fitted_models`.

scikit-learn is a required dependency of the `designopt` distribution, not an
optional extra. Imports are local to their owning factories and classifiers to
avoid eager import cost, but a missing installation is not a supported
capability mode and never selects a different model silently.

## Fit failure and fallback policy

Invalid optimizer method names and malformed options are configuration errors
and raise before fitting. `CascadeForwardSurrogate` also raises when its
optimizer does not converge or returns nonfinite state. `NonlinearSurrogate`
and `GaussianProcessSurrogate` expose the explicit
`fit_failure_action="fallback" | "error"` policy. Under `"error"`, the fit
raises and a failed refit leaves the previously fitted model unchanged. Under
`"fallback"`, a runtime failure in the protected fit route may use the simpler
fallback model; optimizer non-convergence is tagged `"convergence"` and other
caught fit failures are tagged `"numerical"`. Callers can inspect `used_fallback`,
`fit_failures`, and `fit_failure_kinds` per output. A successful return without
those diagnostics never implies that a failed optimizer was silently accepted.

## Classification

`train_svm_classifier` fits an SVM decision boundary from labeled design
samples; `classify_designs` applies it to new samples through the
`ClassificationModel`/`ClassificationTrainer` protocols.
`train_svm_active` (`SvmActiveLearningOptions` /
`SvmActiveLearningResult`) actively selects training points near the
predicted decision boundary rather than sampling uniformly, recording one
`SvmActiveLearningIteration` per round. `plot_classifier_decision_boundary_2d`/
`_3d` and `plot_classifier_training_data_2d`/`_3d` visualize a fitted
classifier; support vectors are plotted in the space the classifier was
fitted in, so a caller who standardizes design variables inside a
scikit-learn `Pipeline` before fitting should pass the inner estimator's
`support_vectors_` explicitly.

## Active learning

`train_active` (`BottomUpEvaluation`, `ActiveLearningResult`) trains a
regression surrogate by iteratively selecting new samples where the model is
most uncertain, using an injected `BoxSamplingFunction`/`SamplingFunction`
and `UncertaintyOptimizer` (`scipy_uncertainty_optimizer` by default).
`train_bayesian_uncertainty` (`BayesianUncertaintyOptions`/`Result`) drives
the same loop with an explicit `BayesianMeasureSelection` acquisition policy;
`gaussian_misclassification_acquisition` and
`gaussian_misclassification_probability` are the built-in Bayesian
misclassification-risk acquisition functions. `uniform_box_sampler` and
`uniform_design_box_sampler` are the default initial-sample generators.

Bayesian uncertainty and top-down histories retain selected designs,
evaluations, acquisition data, and the final model by default. Their shared
`ActiveLearningSnapshotPolicy` makes additional retention explicit:

- `SnapshotMode.METRICS_ONLY` is the default and retains neither model
  parameters nor pre-update models.
- `SnapshotMode.PARAMETERS` invokes a caller-supplied
  `parameter_snapshotter` at the configured cadence, retaining the final
  pre-update parameter state by default.
- `SnapshotMode.CHECKPOINTS` deep-copies models only at the configured cadence
  and, by default, at the final iteration.
- `SnapshotMode.FULL_MODELS` deep-copies every pre-update model. The
  compatibility `save_models=True` switch selects this mode and takes precedence
  over a supplied policy.

The final post-update model always remains available as `result.model`, so
`retain_final=False` only suppresses an off-cadence pre-update snapshot.
Checkpoint and full-model snapshots support progress plotting; full histories
can require quadratic memory for Gaussian-process training histories.

For example, `ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS,
cadence=5)` keeps pre-update models at iterations 5, 10, and so on, plus the
last requested iteration. Parameter mode uses the same cadence rule but
requires a `parameter_snapshotter(model)` callback returning only the bounded
configuration or fitted state needed for later inspection.

## Top-down region-guided sampling

`designopt.surrogate.top_down` trains a surrogate while sampling toward the
requirement boundary from both inside and outside a design region, rather
than uniformly: `train_top_down` (model-factory form) and
`train_top_down_mapping` (bottom-up-mapping form) both return a
`TopDownActiveLearningResult` with one `TopDownIteration` per round.
`CandidateStrategy` implementations (`ExplorationCandidateStrategy`,
`LimitCandidateStrategy`, `RegionalCandidateStrategy`) select where the next
batch of candidates comes from; `CandidateSampler`, `DirectionSampler`, and
`CandidateOptimizer` are the injectable primitives each strategy composes,
with `normal_direction_sampler` and `uniform_candidate_sampler` as the
built-in defaults. `plot_top_down_iteration_progress` visualizes the
per-iteration training and evaluated samples against the model's boundary in
two dimensions; the three-dimensional view currently omits the boundary
surface.

## Validation

`cross_validate` (`CrossValidationFold`/`CrossValidationResult`) k-folds a
model factory against a fixed design/measure set; the fold partition falls
back to a documented fixed seed (`CROSS_VALIDATION_PARTITION_SEED`) when no
generator is supplied, so reported fold metrics stay reproducible without a
caller-managed seed. `find_uncertainty_score` and
`validate_uncertainty_threshold` search for and check an uncertainty
threshold that separates confidently-good designs from designs a model
cannot yet classify reliably, returning `UncertaintyScoreSearchResult` and
`UncertaintyThresholdResult`. `regression_metrics` (`RegressionMetrics`)
reports the standard error measures shared by every model family, and
`plot_cross_validation_predictions`, `plot_data_scatter_full`, and
`plot_surrogate_sections` visualize fitted-vs-actual accuracy and the
surrogate's response surface.

## Extension points

`ModelFactory`, `MeasureFunction`, `SamplingFunction`, `CandidateOptimizer`,
and every other `Protocol` type in this package accepts a plain callable with
a matching signature; `functools.partial` is the preferred way to bind extra
configuration onto one before passing it to a training function. A custom
surrogate only needs to satisfy `SurrogateModel` (`fit`/`predict`) to work
everywhere a native or scikit-learn-backed model does, including active
learning, top-down sampling, and cross-validation.
