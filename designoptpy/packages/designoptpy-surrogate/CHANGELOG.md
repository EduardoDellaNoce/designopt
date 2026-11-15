# Changelog

## Unreleased

First-release summary. No version of `designoptpy-surrogate` has been released yet.
This distribution provides surrogate models, classifiers, validation metrics, plots, and active learning.
A surrogate predicts expensive response measures from evaluated designs. Import it through `designoptpy.surrogate`.

- **Breaking:** the distribution is `designoptpy-surrogate` and the import namespace is `designoptpy.surrogate`. Before, they were
  `designopt-surrogate` and `designopt.surrogate`. No alias keeps the old names.
- Learning stop reasons are `iterations-completed`, `evaluation-budget`, and `no-novel-designs`.
- `sample_limit_line_search` and `sample_exploration_line_search` clip their candidates to `design_space`. A ray point at the
  box-boundary step could round one unit in the last place past a face, for example to `-6.000000000000001` for the bound `-6`,
  and `train_top_down_mapping` then stopped with "regional sampling returned invalid designs". The Rust samplers already clip.
- `sample_exploration_line_search` interpolates a chord point as `(1 - t) * first + t * second`. The former
  `first + t * (second - first)` overflowed when the chord width exceeded the float64 range: on `[-1e308, 1e308]` it gave an
  infinite point, which the clip turned into the face `-1e308` instead of about `-2.74e307`. A chord point that is still not
  finite now raises `ValueError`. The Rust sampler uses the same form. Chord points change by rounding
  only (at most 1.6e-14 relative in a check of 200 seeded cases), so seeded runs can change in their last digits.
- `scipy_internal_acquisition_optimizer` moves a finite endpoint outside the box to its nearest box point and evaluates the
  acquisition there. Before, it raised `ValueError`, so a failed constrained solve, for example
  COBYLA stopping at `x = 1.5` on `[0, 1]`, stopped the sampler instead of giving a nonconverged candidate. The convergence flag
  and the status still describe the solve. `predictor_rows` includes the extra acquisition query.
- `train_top_down` and `train_top_down_mapping` option `stop_without_progress` (default `False`).
  With `True`, the run stops after a round that requested proposals but found no novel design, keeps that record, and reports
  `no-novel-designs`. A round without a scheduled request never triggers the stop. `effective_options.route_options` records the value.
  Tradeoff: the stop saves the acquisition work of the later rounds, but those rounds draw new starts or pools and can use other
  samplers, so it can miss designs and leave a less accurate model. The default keeps the continuation to `iterations` or
  `max_evaluations`. Rust `LearningWorkflowOptions.stop_without_progress` has the same meaning.
- `optimize_hyperparameters` of `GaussianProcessSurrogate` selects `length_scale`, `signal`, `noise`, and `shape`, compared exactly.
  The aliases `kernelscale` and `sigma` and the normalization of case and separators are removed.
- Novelty filtering with `allow_repeated_evaluations=False` also removes repeats inside one proposal batch.
  A proposal batch can therefore hold fewer rows than before, and each row is a new expensive design.
- `CascadeForwardSurrogate` starts from the Glorot uniform rule for weights and biases, with `initial_weight_scale` default 1.0 as its multiplier. The former small Gaussian start with zero biases fitted smooth responses 2 to 5 times worse over 10 seeds in the Rust port, which uses the same rule now. Fitted values change.
- `neural_network_surrogate` defaults to 10 hyperbolic-tangent units, `alpha=0`, L-BFGS, and 1000 iterations, with standardized inputs and outputs.
  An untuned comparison on four smooth responses favored this base in 10 of 12 cases. Tradeoff: a smaller full-batch fit costs less and has less capacity than the previous 100 Adam units, so fitted values move.
- `gaussian_straddle_acquisition` replaces `gaussian_misclassification_acquisition`.
  The score is an uncertainty bonus minus the distance to a response limit, rather than a probability.
- Learning records name mapping diagnostics `response_metadata`; the top-down result uses `initial_response_metadata`.
  `ModelSelectionPolicy` names custom scorer keyword options `score_options` instead of `scoring_options`.

- Regression models: `LinearSurrogate`, `PolynomialSurrogate`, `NonlinearSurrogate`, `GaussianProcessSurrogate`, and `CascadeForwardSurrogate`.
  `PolynomialSurrogate.fit` and `update` accept `sample_weight` (weighted least squares with rows scaled by `sqrt(w) / max(sqrt(w))`),
  so cross-validation can pass vector training weights to it. Equal weights reproduce the unweighted fit bit for bit.
  Result-signal change: a polynomial fit whose coefficients overflow now raises `ValueError` at training instead of at prediction.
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
- Plots: `designoptpy.surrogate.plotting`, `designoptpy.surrogate.classifier_plotting`, and `designoptpy.surrogate.boundary_plotting`.
  The package root does not import Matplotlib.
- Requirements: Python 3.12 to 3.14, `designoptpy-core`, NumPy, SciPy 1.12 or later, Matplotlib 3.11 or later, and scikit-learn.
  scikit-learn loads when a function first needs one of its models. The distribution has no optional extras.
- Limits: with the default randomized search, a tuned factory costs about 251 estimator fits per output for every fit and update.
  An unavailable uncertainty threshold does not imply trust in a prediction.

The [README](README.md) states the models, the active-learning rules, the budgets, and the supported numeric domain.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- `GaussianProcessSurrogate.predict_mean(design_samples, measure_index=None)` is new.
  It returns the means of `predict` bit for bit, with `standard_deviation=None`, and skips the variance step.
  Old behavior: every caller that reads only the means called `predict` and paid the Cholesky solve of the variance,
  about `2 * n_query * n_train**2` operations per output.
  New behavior: the pool and line-search samplers, `find_uncertainty_score`, `validate_uncertainty_threshold`, `cross_validate`,
  the region checks of `train_top_down`, the plots, and the GP family selection call `predict_mean` when the model provides it.
  `AcquisitionModel` forwards the capability. Results, statuses, and random streams do not change.
  Reason: 100,000 query rows with 2 outputs predicted 1.4 times faster with 100 training rows and 2.0 times faster with 400.
  `SurrogateMapping` keeps its full `predict` call; pass `performance_model=model.predict_mean` to use the mean-only route there.
  Limit: the mean-only route does not evaluate the prior diagonal of a callable kernel, so it does not check that kernel's
  symmetry on the query designs.
- `GaussianProcessSurrogate` has two new update options and one new diagnostic.
  `family_selection_interval` (default 1) sets the number of `update` calls per kernel and basis family selection;
  `None` selects in no update. `update_warm_start` (default False) starts the continuous fit of an unchanged kernel and
  basis at the previous fitted settings. `model_selection_rows` records the training rows of the last selection.
  Old behavior: every update repeated the full selection, 101 single-output fits per output with the defaults.
  New behavior with the options on: an update between selections runs one fit per output, records
  `model_selection_fit_count` 0, and keeps the scores and the row count of the last selection.
  Reason: one update of a 40-row, 3-variable, 2-output model took 13.3 s and takes 0.10 s with `family_selection_interval=None`
  (0.08 s with the warm start). Tradeoff: a kept family can be worse than a new selection, and a warm start can end in
  another local optimum, so predictions and the designs of a learning loop can change. The defaults keep the full selection.
  `train_active` fits a new model in every round, so the options do not reach it.
- `SklearnRegressorSurrogate` and its search factories (`hyperparameter_search_surrogate`, `regression_tree_surrogate`,
  `ensemble_tree_surrogate`, `kernel_surrogate`, `svm_regression_surrogate`, `neural_network_surrogate`) accept
  `search_interval` (default 1): the number of `update` calls per hyperparameter search; `None` searches in no update.
  Old behavior: every update repeated the search, about 251 estimator fits per output with the default randomized search.
  New behavior with the option on: an update between searches refits a clone of each output's `best_estimator_` on all rows.
  `fitted_models` then holds these refitted estimators; the new `last_search_models` and `search_rows` keep the last search
  and its row count. Reason: one update of an 81-row, 3-variable, 2-output model took 1.16 s (tree) and 3.23 s (kernel)
  and takes 0.002 s and 0.043 s without the search. Tradeoff: the reused settings belong to the earlier rows, so predictions
  and the designs of a learning loop can change. The default keeps the full search. `train_active` fits a new model in every
  round, so the option does not reach it.
- `stepwise_linear_surrogate` and its estimator accept `screening` (default `"refit"`, present behavior) with the alternative
  `"projection"`. Projection screening scores each sweep from a thin QR factorization of the current weighted design:
  an addition by the squared projection of the residual on the candidate's normalized orthogonal part, a removal by
  `beta_j**2 / [(X'X)^-1]_jj`. It refits only the chosen move by least squares, and the refit p-value decides the step.
  A candidate whose orthogonal part is at most `sqrt(eps)` times its norm, and every sweep of a rank-deficient model, get
  least-squares refits. Each fitted estimator now reports `least_squares_fits_` and `screening_projections_`.
  Reason: on 2,000 rows with 12 variables, a fit made 102 least-squares fits and takes 11 with projection screening
  (29 -> 17 ms). Tradeoff: screened p-values differ by rounding, so a near tie can select another term and change
  `selected_terms_` and `steps_`. The refit default now forms each weighted term column once; its results are bit-identical.
- `GaussianProcessSurrogate` accepts `model_selection_workers` (default 1): the number of threads that fit the candidate
  pairs of the kernel and basis selection. The folds of a pair stay in order, and the calling thread scores the pairs in
  kernel-then-basis order, so results, fit counts, and errors equal the serial run. Callable kernels or bases, a custom
  optimizer, and a Generator `rng` with `optimizer_starts > 1` keep the serial path. Reason: a 400-row, 4-variable fit
  took 43.7 s serially and 22.9 s with 4 threads; a 150-row fit 10.5 s and 7.5 s. A 40-row fit is slower on threads
  (4.0 s and 5.4 s), because interpreter-bound Python code dominates small fits. The outputs and the optimizer starts
  still run in sequence.
- `GaussianProcessSurrogate` accepts `skip_unused_gradient` (default False). Old and default behavior: every likelihood
  evaluation of a native kernel computes the analytic gradient, also for a gradient-free optimizer method that never
  reads it, and rejects a setting whose gradient is not finite. New behavior with the option on: a gradient-free method
  (`"Nelder-Mead"`, `"Powell"`, `"COBYLA"`, `"COBYQA"`) gets value-only evaluations. Reason: a Nelder-Mead fit of 60 rows
  took 0.48 s with the gradient and 0.19 s without it; for 200 rows, 3.34 s and 0.89 s. Tradeoff: without the gradient, a setting with a
  finite likelihood and a nonfinite gradient is no longer rejected, so in extreme settings the search path, the fitted
  settings, and the convergence result can change.
