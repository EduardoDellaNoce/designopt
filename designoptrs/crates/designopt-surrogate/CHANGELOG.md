# Changelog

## Unreleased

### One matching rule for choice names

- `TopDownModelType::from_name` matches under the choice-name rule of `designopt_core::choice_names`: a user-supplied
  name matches a valid name when both are equal after the ASCII letters `A` to `Z` are lowered and `_` is read as
  `-`; nothing else changes. Before, it compared exactly. Result signal: none. Every name that was accepted before
  selects the same choice and gives the same result; the rule only accepts more spellings.

### Proposal rounds of the classifier trainers and per-start evidence of the Bayesian uncertainty trainer (P60)

- Add `ClassifierActiveLearningResult::proposal_rounds`: the loop rounds that requested proposals, counted once per
  round that passed the evaluation-budget check, also the final round without a novel candidate, and also without a
  retained history. The retry pool belongs to its round, so `candidate_pools` keeps its meaning. `train_svm_active`
  and `train_classifier_active` report it. DesignOptPy `SvmActiveLearningResult.proposal_rounds` and
  `ActiveLearningResult::proposal_rounds` have the same meaning. **Breaking:** a struct literal of the result needs the
  field (the crate builds the result itself). Result signal: none; no other count changes.
- Add `AcquisitionOptimizationResult::trials: Vec<SamplingOptimizationTrial>`: one record per start, in start order,
  with the final row, the negative final score, `converged` (`None` for an unrefined start), the snake-case termination
  token (`"step_tolerance"`, `"iteration_limit"`, `"fixed_domain"`, `"not_refined"`), the rows of the start (one row of
  the start-scoring call plus its poll rows), and its iterations. The records sum to `predictor_rows` and
  `optimizer_iterations`; the combined fields do not change. `BayesianUncertaintyStrategy::select` appends the records
  of every output, so a round record of `train_bayesian_uncertainty` keeps `outputs * starts_per_output` records in
  output-major order. Reported, not changed: `terminations` serializes in kebab case while the records use snake-case
  tokens, and the workflow route reports `Some(0)` rows for an unrefined start where this route reports `Some(1)`.
  DesignOptPy `AcquisitionOptimizationResult.trials` holds the same evidence. Result signal: none.

### Progress records

- `cross_validate` and `cross_validate_parallel` write `Info` progress records through the `log` crate facade
  (new dependency `log` 0.4, target `designopt_surrogate::validation`): `Training cross-validation fold K/N` before
  each fold fit and `Training the final model on all R rows` before the final fit. The texts equal the DesignOptPy records.
  The crate installs no logger, and `CrossValidationOptions` gains no field. Results, counts, and errors do not change.
- The three native learning loops write progress records through the `log` facade, with the targets
  `designopt_surrogate::learning` (`train_active` and the functions that call it, and `train_from_observations`),
  `designopt_surrogate::learning_controls` (`train_learning_workflow`, `train_mapping_workflow`, `train_classifier_workflow`),
  and `designopt_surrogate::classifier_learning` (`train_classifier_active`, `train_svm_active`). The texts equal the DesignOptPy
  learner records: `Info` `Performing initial sampling...` (sampled initialization only),
  `Info` `Initial model fitted: new evaluations N; evaluation T s, fitting T s`, `Info` `Starting iteration K...`,
  `Warn` `No candidate request scheduled. Skipping iteration K.` (workflow loop),
  `Info` `No new unique samples to evaluate in iteration K. Trying a candidate pool of N rows...` (classifier retry),
  `Warn` `No new points to evaluate found in iteration K. Stopping.` (or `Continuing.`),
  `Info` `Done with iteration K: new evaluations N; proposal T s, evaluation T s, fitting T s`, and
  `Info` `Completed N rounds; REASON`. The stage times are wall-clock seconds in `format_general(seconds, 3)`.
  Add `LearningStopReason::as_str` with the names `iterations-completed`, `evaluation-budget`, and `no-novel-designs`.
  The records change no result, count, or random draw, and no options or result field changes.
  The run logger of the `designopt-examples` lessons has the default threshold `Warn`, so it shows the two `Warn` records
  in the console and in `Console Output.txt`. The only lesson that trains a learner, `learning_response_boundary`,
  writes the empty-round warning only when a candidate pool holds no novel design.

### Active learning and hyperparameter search (P14)

- Add the top-down model-type presets `TopDownModelType` (`Gaussian`, the default, and `PointPrediction`), with the exact names `"gaussian"` and `"point-prediction"` in `as_str` and `from_name`, the DesignOptPy `train_top_down_mapping(model_type=...)` values. `default_model` returns a `TopDownModel`: `GaussianProcessSurrogate::default()` or `NeuralNetworkSurrogate::cascade_forward(None)`. `default_selector` returns a `TopDownSelector`: `Optimal` runs `sample_limit_optimal_acquisition` and `sample_exploration_optimal_acquisition` (10 starts), and `RegionalPool` runs `sample_limit_random` and `sample_exploration_random` (dimension-rule pool unless set). The caller installs the selectors in `ScheduledTopDownStrategy` and returns the model from the workflow factory. `TopDownModel` forwards every model method to its variant and is `Clone`. `TopDownSelector` implements `ScheduledRegionalSelector` and records the complete sampler diagnostics as `LearningSamplingEvidence`. Existing defaults do not change.
- Result signal: the optimal-acquisition samplers follow the DesignOptPy start replacement rule. A refinement that repeats an earlier refinement of the same call now also falls back to its start, and a start that repeats an earlier start is no longer a replacement. When two trials of one call end at the same design, or two starts are equal, `used_start_fallback`, the trial pool (`novel_candidates`, `regional_candidates`, retained `candidates`, `candidate_acquisition`, `candidate_membership`), `acquisition_calls`, `predictor_calls`, `predictor_rows`, and the selected design can change. Calls with pairwise distinct endpoints and pairwise distinct starts are unchanged. `OptimalSamplingDiagnostics::used_start_fallback` now documents the rule.
- Add training weights to the configurable top-down route, the native form of the DesignOptPy `training_weight_function` of `train_top_down`. `TrainingWeightFitter::new(limits, function)` is a `LearningModelFitter` for the fitter slot of `train_learning_workflow`. Before every fit it calls the new `TrainingWeightFunction` (closures `FnMut(ArrayView2<f64>, &ResponseLimits) -> Result<Array1<f64>>` implement it) with the selected responses of the fit rows and the limits, and fits with `fit_weighted`. The initial fit passes the evaluated rows in evaluation order. An append stage refits the retained rows of the model followed by the new batch, so every weight follows the fit order and the model's own update rule does not apply. A row with a nonfinite response gets the weight zero; a weight count other than the row count is `InvalidInput("training weights must hold one weight per fit row")`. The fit reproduces the DesignOptPy weighted fits of reference vector `G136-weighted-top-down-fits.json`. Tradeoff: weights near a limit make the fit local there, so they help only a model that can follow the response near the limits, and a narrow weight profile can make the fit rank deficient.
- Add `TrainableModel::supports_sample_weights` (default `false`). It is `true` for every model whose `fit_weighted` applies weights: `LinearSurrogate`, `PolynomialSurrogate`, `KernelRidgeSurrogate`, `NeuralNetworkSurrogate`, `NonlinearSurrogate`, `RadialBasisSurrogate`, `RandomFeatureKernelSurrogate`, `RegressionFactorySurrogate`, `StepwiseLinearSurrogate`, `SupportVectorSurrogate`, `RegressionTreeSurrogate`, `EnsembleTreeSurrogate`, and `ClassifierWorkflowModel`. `Box<T>` and `TopDownModel` forward it, so the `gaussian` preset model reports `false` and the `point-prediction` preset model `true`. DesignOptPy rejects weights for both default models, so a point-prediction preset run with weights works only in DesignOptRs.
- Add `LearningModelFitter::validate_model` (default: accept every model). `train_learning_workflow` calls it for a resumed model before any other work, for each new model before its evaluation and fit, and before each `FreshFit` replacement fit. `TrainingWeightFitter` rejects a model without weight support with `InvalidInput("training weights require a model that supports sample weights")`, so such a model costs no evaluation. `train_mapping_workflow` now passes the caller's fitter by reborrow instead of a closure proxy, so the runner reaches this check; without a fitter, the runner's default dispatch is unchanged.
- `train_learning_workflow` now creates the model with `factory()` after the novelty filter and before the initial evaluation of the `Designs` and `Sample` routes, instead of after it. Results and counts do not change; a factory error now occurs before the initial evaluation and costs no evaluation.
- Add `SvmClassifierOptions::search_validation` (`SvmSearchValidation`, default `KFold { fold_count: 5, repartition: false }`, no change), the DesignOptPy `search_validation` of `train_svm_classifier`. `KFold` deals `min(fold_count, rows)` stratified folds, `Holdout { fraction, repartition }` validates `min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)` shuffled rows of each label and scores only these rows, and `Partition { folds }` uses the caller's zero-based fold of each row. `repartition: true` draws a new partition for every trial, in trial order after the trial pairs. A search fits at most `F * trials + 1` times for `F` folds of one partition (one for holdout). Tradeoff: holdout is the cheapest choice, but each score rests on fewer rows; repartition makes the selection robust to the luck of one partition, but each score is noisier, so it needs more trials. `validate_options` rejects `fold_count < 2` and a `fraction` outside `(0, 1)`; a search checks a supplied partition before any fit (one fold per row, folds numbered from zero without gaps, at least two folds, both labels in every training part), with the DesignOptPy messages. `SvmFitDiagnostics::folds` holds `0` and `1` for the validation and training-only rows of a static holdout, and `None` with repartition. With repartition, the search keeps the pooled weights and the largest score of each partition, and stops only when no later trial can score higher. Default searches are bit-identical, also with weights and several workers. `svm_stratified_folds` keeps its five folds.
- `train_svm_active` checks `options.classifier.search_validation` at entry, before any draw or evaluation, and rejects a supplied partition with `InvalidInput("the active SVM route needs k-fold or holdout search validation; a supplied partition fits one training set")`, because each update changes the row count.
- Result signal: before any fit, the SVM search now checks every drawn partition: the training part of every fold and the validated rows must give both labels a positive total weight, else `InvalidInput("each label class needs a positive total sample weight")`. This check ran before in the preparation of a fold, so it raised only when a trial reached that fold. Successful fits do not change. An input that fails anyway can now report this error before a fold-fit error (for example required convergence).

### Per-output nonlinear starts and Gaussian-process callback candidates (P15, breaking)

- Change `NonlinearOptions::initial_parameters` from `Vec<f64>` to the new enum `NonlinearInitialParameters` (breaking): `Automatic` (the default, replaces the empty vector), `Shared(Vec<f64>)` (replaces a nonempty vector), and `PerOutput(Vec<Vec<f64>>)`. With `PerOutput`, output `j` starts from vector `j`, so each output of a formula with several local minima can start in the basin of its own solution. `fit_weighted` rejects a `PerOutput` count that differs from the measure column count with `InvalidInput("initial_parameters must hold one vector per output")` before any callback call, and `with_response` rejects an empty list. `parameter_bounds` stays one pair for every output, so per-output vectors of different lengths need no bounds. `Automatic` with a custom response now fails at fit time with the construction message "custom nonlinear models require initial_parameters". Fits with an automatic or a shared start are unchanged.
- Add `GaussianKernelCandidate` and `GaussianBasisCandidate` (variants `Builtin` and `Callback { name, .. }`, constructor `callback(name, function)`) and the builders `GaussianProcessSurrogate::with_kernel_candidates` and `with_basis_candidates`. Several named covariance or trend callbacks, mixed with built-in families, now compete per output in the family search: each output scores the kernel-then-basis pairs and keeps its own winner, also a callback, for its fit, prediction, and diagnostics. A list replaces `options.kernel_candidates` and `options.kernel` (or the basis pair). An empty list, an empty callback name, and a repeated callback name are input errors. `with_covariance` and `with_trend` keep their meaning and act as one-entry callback lists; the later of a fixed callback and a list of the same axis wins, and `use_builtin_covariance` and `use_builtin_trend` remove both. An append update that reuses the family keeps the selected candidate, including its callback. Result signal: two refit-policy paths change when the covariance or trend callback changes between a fit and an append update. A reused family (`family_search_interval > 1`) now fits the previously selected candidate again, as it already did for built-in families, instead of the callback installed after the fit. Warm-start eligibility now compares the kernel and basis by variant and callback name, so the search no longer warm-starts from the fit of another callback or of a built-in kernel. Without candidate lists and without callback changes between fits, fits are unchanged.

### Training-row records, neural validation stopping, and uncertainty search evidence (P15, breaking)

- `SurrogateModel::update` and the update overrides of `GaussianProcessSurrogate`, `NeuralNetworkSurrogate`, and `RegressionFactorySurrogate` now fit `[retained rows; new rows as passed]` and let the fit drop the nonfinite new rows, as `update_weighted` already did. Fitted values, predictions, counters, and errors do not change. Result signal: after an update that drops new rows, `TrainingData::accepted_rows` and `discarded_rows` use the coordinates of the combined matrix (for example `[0, 1, 2, 4]` and 2 instead of `[0, 1, 2, 3]` and 0), and the copies of `discarded_rows` in `GaussianProcessFitDiagnostics`, `RegressionFitDiagnostics`, `RadialBasisFitDiagnostics`, `RandomFeatureKernelDiagnostics`, `StepwiseLinearDiagnostics`, and `RegressionFactoryDiagnostics` report the dropped count instead of 0. An update of an unfitted model reports the coordinates of the rows passed to it. `GaussianProcessOptions::model_selection_weights` of an update now needs one entry per row of `[retained rows; new rows as passed]`, nonfinite new rows included. DesignOptPy reports the same records. The internal helper that filtered the new rows first is removed.
- Change `UncertaintyScoreSearchOptions::evaluation_budget` from `usize` to `Option<usize>` (breaking; default `Some(500)`, no change). `None` checks every candidate, and `Some(0)` stays an input error. Add the options `measure_choice` (`LearningResponseChoice`, default `Performance`) and `deficit_weight` (default `None`, equal weights; one positive finite scalar or one value per requirement, checked before any sampling).
- Add `find_uncertainty_score_with`, the full uncertainty score search. Its evaluator returns a `LearningEvaluation` with both measure groups and optional metadata, and `measure_choice` selects the compared group; a missing selected group is an `Evaluation` error. `region: None` samples the relaxed bounding box of the training designs labeled good (all training designs when none is good). `UncertaintyScoreSearchCallbacks` holds an optional `UncertaintyCandidateSampler`, whose result is checked for shape, finiteness, and containment before any prediction, and optional custom `score_good` and `score_bad` scorers (`DeficitScore`). Weights and scorers change the scores and the sort order, never the labels. `find_uncertainty_score` keeps its signature (now with `R: 'static`), delegates, and puts its evaluator matrix into the selected group. A NaN or misaligned evaluator matrix now gives the `Evaluation` message of `LearningEvaluation::validate`.
- `UncertaintyScoreSearchResult<D = ()>` gains `checked_indices`, `nearest_error_score`, `score_strata` (the absolute predicted-score range that each check represents), `initial_rng_state` (a `ChaCha8Rng` copy before the first draw for replay, `None` for another generator type), `candidate_count`, `evaluation_budget`, `evaluation_batch_size`, `scoring_policy`, `deficit_weight`, `custom_score_good`, and `custom_score_bad`. `UncertaintyValidationIteration<D = ()>` gains `iteration` (one-based), `performance`, `physical_feasibility`, `response_metadata` (skipped by serialization), and `predicted_deficit`, and keeps `evaluated_measures` (the selected group). Existing values do not change.
- Add `NeuralNetworkOptions::validation_fraction` (default 0, no change) and `validation_patience` (default 6) for validation early stopping in both connection modes. A positive fraction holds out `max(1, floor(f n + 0.5))` of the `n` accepted rows, drawn from the seeded generator before the Glorot start, and trains on the other rows (the output least-squares start too); standardization still uses every accepted row. The search records the validation loss `0.5 * sum(w_i * r_i^2)` (renormalized validation weights, standardized responses, no penalty) of the start and of each accepted step. A finite loss strictly lower than the best resets the failure count, and every other loss adds one; `validation_patience` failures in a row end training with the new termination `NeuralTrainingTermination::ValidationPatience` (`"validation-patience"`), which counts as converged but claims no stationary point. The fit returns the parameters of the lowest validation loss, whatever ended training. `NeuralFitDiagnostics` gains `validation_rows`, `validation_losses`, `best_validation_iteration`, `best_validation_loss`, and `validation_stopped` (`None` without validation). A fraction outside `[0, 1)`, a zero patience, a division without a training row, and zero weight mass on one side are input errors before training. Tradeoff: the held-out rows do not train the weights, and the result depends on the random division. Seeded default fits do not change.

### Boundary-band refit (P36)

- Add `select_boundary_band(deficits, &BoundaryBandOptions)` with the options record `BoundaryBandOptions` (`band`,
  default 0.1; `minimum_count`, default 20) and the result record `BoundaryBandSelection`, the native form of the
  DesignOptPy `select_boundary_band` and `BoundaryBandSelection`. The function selects the evaluated training designs
  whose absolute deficit (the absolute value of the largest deficit of each row) is at most `band`, an inclusive band.
  When fewer than `minimum_count` designs lie in the band, it selects the `min(minimum_count, n)` designs nearest to a
  limit instead, in a stable order, and sets `is_widened`. The record keeps the band, the minimum count, the absolute
  deficits, the selection mask, the number of selected designs, and the largest selected absolute deficit (`None`
  without a selected design), so the evidence of a two-stage refit can be inspected. `BoundaryBandOptions::validate`
  runs first and rejects a band that is not positive and finite and a zero minimum count; then zero requirement
  columns and NaN or infinite deficits are input errors, with the DesignOptPy texts. A refit on the selection, resumed
  with `LearningWorkflowInitialization::Model`, is a local fit near the limits; the lesson `tutorial_03_surrogate_model`
  teaches it. The test `boundary_band.rs` reproduces the DesignOptPy reference vector
  `G207-boundary-band-selection.json`. No existing result changes.

### Portable toolchain instructions (documentation)

- The local qualification section of the README no longer refers to a shared build directory, because `PORTING.md`
  no longer names one. Cargo builds into its default folder `designoptrs/target`. Code and results do not change.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Add `ScheduledTopDownStrategy::share_round_pool` (default `false`). When it is `true`, every default request of a scheduled round ranks one shared pool, drawn, filtered, and predicted once. This reduces search independence: requests can select the same row, and seeded runs draw other random numbers than the default and DesignOptPy. On a 12-request round with a 20,000-row pool (GP, 200 rows, 10 inputs, 3 outputs), the round takes about a quarter of the time of the per-request default.
- Add `PredictionModel::predict_mean_selected` and `predict_latent_mean_selected`. They return only the means of selected outputs. The Gaussian process skips every variance solve and keeps the mean bits. Ray, regional-pool, and optimal-sampling constraint and membership predictions use them. Result signal: a deviation or posterior-variance error no longer stops these mean-only queries. A regional pool of 20,000 rows (GP, 200 rows, 10 inputs, 3 outputs) now takes about a sixth of its former time, and a 500-ray limit search about a fifth.
- Add `PredictionModel::predict_latent_selected`. The Gaussian process conditions only the requested outputs. Scheduled default selection, Bayesian uncertainty searches, and optimal-sampling acquisition now predict only the output they rank. Result signal: prediction failures and callback calls of the other outputs no longer occur in these loops. A scheduled round with three outputs now takes about a third of its former time.
- Add `GaussianProcessOptions::refit_policy` (`GaussianRefitPolicy`, default: search on every update, no warm start). `family_search_interval = k` lets append updates keep each output's previous kernel and trend for `k - 1` updates. `warm_start` starts the hyperparameter search at the previous fitted values. Both reduce search thoroughness: a reused family can become stale and a warm start can keep a local optimum. Add `reused_family` and `warm_started` to `GaussianOutputFitDiagnostics`. With interval 5 and warm start, 10 updates of a 40-row fit took about a quarter of the default time.
- Skip pattern-search poll rows that the box clamp puts back onto the incumbent, in `optimize_acquisition` and the native sampling optimizer. They cannot pass the strict improvement test. Selected designs and scores are unchanged for deterministic row-wise acquisitions. Result signal: `predictor_rows` and `reported_query_rows` decrease (4,570 to 4,178 rows on a 10-start GP search).
- Compute built-in Gaussian-process training distances as a direct sum of squared scaled differences when every square is a normal float. Subnormal or huge differences keep the stable `hypot` distance. The training covariance now uses the prediction guard. Result signal: covariance entries change by rounding, so fitted hyperparameters, likelihood evaluation counts, and objective histories can change slightly.
- Reuse the training-pair distances of the covariance build in the Gaussian-process likelihood gradient, and visit each symmetric pair once. Result signal: the gradient summation order changes, so BFGS iteration counts and histories can change at ties.
- Form the Gaussian-process likelihood gradient only when the optimizer requests it. Native BFGS requests it only for a trial that passes the Armijo test. Normal fits are bit-identical. Result signal: for a trial with a finite likelihood but a nonfinite analytic gradient, `objective_history` keeps the finite value, and a custom optimizer receives that value with the nonfinite gradient instead of positive infinity.
- Reuse the acquisition prediction of a batch for the predicted-region constraint of the same batch in constrained exploration sampling. Result signal: `predictor_calls` and `predictor_rows` count model calls and are about halved; `acquisition_calls` and `constraint_calls` are unchanged. The reuse needs equal latent and ordinary means, so it runs only for a model whose new `PredictionModel::latent_mean_equals_mean` returns true (default false; true for the Gaussian process and the learning acquisition view). Other models predict the constraint batch again, as before.
- Stop the nearest-training scan of a maximin candidate once it cannot exceed the best distance. The selected design is unchanged. Result signal: a distance error on an unvisited training row is no longer raised. An exploration pool of 200,000 rows now takes about 1/27 of its former time.
- Allocate the scaled difference buffer of scheduled mean-only exploration distances once per call. Results are bit-identical.
- Reuse the cached profiled fit when a native BFGS start returns its last evaluated point, instead of factoring it again. Results are bit-identical. Result signal: `likelihood_evaluations` decreases by one per such start.
- Form the inverse covariance of the likelihood gradient from the Cholesky factor with triangular structure: forward substitution from each diagonal row and a lower-triangle product. The inverse now takes about half of its former time (0.53 at 150 rows, 0.60 at 300) and is exactly symmetric. Result signal: the gradient rounding changes, so optimizer iteration counts and histories can change slightly.
- Document the prediction cost of the two-ray samplers: up to `2 * (2 * maximum_line_search_iterations + 2)` predicted rows per ray plus the final candidates, 86 per ray with the defaults.
- Use an all-novel candidate pool directly instead of copying it through an identity selection. Results are bit-identical.
- Build each two-ray query batch in one pass over the selected rays. Results are bit-identical.
- Hash design keys from one flat buffer with reserved capacity in `novel_rows`. Results are bit-identical. Filtering a pool of 1,000,000 rows now takes about 0.4 times its former time.
- Skip the unused pool prediction of distance exploration without a predicted region. Result signal: prediction work counts decrease, and a model prediction error no longer stops such a selection.
- Build the training and validation arrays of each regression-factory fold once per fit, not once per candidate and fold. A row mask replaces the quadratic index scan. Results are bit-identical.
- Add `SvmActiveLearningOptions::reuse_search_fits`. The default 0 keeps a hyperparameter search at every fit. With `k > 0`, the `k` fits after each search refit with its selected `(C, gamma)`. Those fits report `search_trials = 0`, no `search_score`, and `estimator_fits = 1`. Tradeoff: a reused fit runs one dual solve instead of the full search, but it does not test other pairs on the new labels, so the boundary can be less accurate. On a default 3-variable run of 30 rounds, `k = 4` took 0.22 s instead of 0.56 s.
- Reuse the Cholesky factor of the positive-semidefinite radial kernel-ridge certificate in the checked-inverse certificate, instead of factoring the same matrix again. Results are bit-identical.
- Add `NeuralNetworkOptions::warm_start_updates` (default false) and `NeuralNetworkSurrogate::warm_started`. With the option, `update` starts training from the previous parameters, mapped exactly to the new standardization of all rows, when the layer layout and activation are unchanged. `fit`, `fit_weighted`, and `update_weighted` keep the seeded start. Tradeoff: the loss is not convex, so a warm-started network can stay in the basin of its earlier fit and depends on its update history. Seeded parameters, `iterations`, and `objective_evaluations` differ from a cold start. On 10 single-row updates of a default network (200x4 rows), the updates took 0.38 s instead of 1.88 s.
- Read kernel rows instead of columns in the two-class and one-class SVM dual updates, and keep the kernel diagonal in one vector in the SVM and SVR solvers. The training kernels are exactly symmetric, so results are bit-identical. A fixed 1500-row SVM fit took 0.41 to 0.54 times its former time, together with the symmetric kernel fill.
- Prepare each SVM search fold once, at the first trial that reaches it: rows, class prior, standardization, and the gamma-independent kernel inputs (squared distances or dot products). Later trials finish each kernel entry with the same expression for their gamma. The inputs are kept when all folds need at most 128 MiB. Results are bit-identical.
- Sort regression-tree rows once per feature and partition the sorted lists in place at each split when `maximum_features` is not set. Each child keeps the sorted order of a fresh sort, so trees and forests are bit-identical. A 20000-row tree took 0.31 times its former time, and the default 100-tree forest on 1000 rows took 0.45 times.
- Keep the Jacobian and the gradient of the current point after a rejected Levenberg-Marquardt step in `NonlinearSurrogate`. A rejected step now costs one response call. Result signal: `response_evaluations` is smaller by two calls per free parameter for each rejected step with finite differences, and a supplied Jacobian callback is called once fewer. Parameters, losses, iterations, and terminations are unchanged for deterministic callbacks.
- Evaluate network layers with contiguous weight-row loops and reuse the per-row buffers of the objective, the gradient, and prediction. Each unit keeps its summation order, so results are bit-identical. The default network fit took 0.63 times its former time, and a network with two 100-unit layers 0.58 times.
- Compute radial-basis distances as a direct sum of squared differences when every difference is zero or in `[2^-500, 2^500]`, and keep the scaled `hypot` norm otherwise. Fill the training matrix by symmetry. Result signal: distances, coefficients, and predictions change by rounding (largest relative prediction change 1e-13 on 110 checked fits, with unchanged `system_rank`). A 20000-row prediction took 0.30 times its former time.
- Compute the weighted design column of every stepwise candidate term once per fit, when all of them need at most 128 MiB, and copy cached columns into each trial design. Results are bit-identical.
- Form the generalized-least-squares weight root by scaling eigenvector rows instead of multiplying by a dense diagonal matrix. Values are equal; only the sign of an exact zero can differ. A 600-row fit took 0.90 times its former time.
- Skip the propagation of network derivatives onto the original inputs, which the loss does not use. Results are bit-identical.
- Predict the random-feature kernel model in row blocks of at most 64 MiB of features, and write the frequency product directly into the feature array. Peak prediction memory no longer grows with the query count beyond the result. Predicted means were bit-identical in checks with blocks of 3 to 5000 rows.
- Stop the SVM hyperparameter search when the best pooled score equals the largest possible score. Stop a trial before a fold when, even with correct labels on every row it has not validated yet, it cannot beat the best score. The selected pair and `search_score` do not change. Result signal: `estimator_fits` and `search_trials` now count the fits and trials that ran, for example 115 of 251 fits for a default search on 100 rows. An error that a skipped fit would raise no longer occurs.
- Fit the default quadratic `NonlinearSurrogate` response with its exact constant Jacobian instead of central differences. Result signal: `response_evaluations` falls from `2(1 + 2d) + 1` to 1 per iteration (259 to 7 on a 500x10 fit, which took 0.45 times its former time). The exact Jacobian differs from the central-difference estimate, and that difference has no general small bound, because the differences of the response can cancel. Iterates, iteration counts and terminations can therefore change, including between `LossTolerance` and `LinearFallback`. When the recovery decision changes, the whole output model is replaced, so the fitted response and its loss can change materially, not only in the last digits: in a comparison of 80 random default fits with two outputs each, 56 of 160 outputs changed their termination or iteration count, the largest relative change of the squared error was 0.76, and 17 outputs moved between a quadratic fit and the linear recovery.
- Evaluate only the objective in the Armijo trials of `LogisticClassifier`. The objective adds the same terms in the same order, so results are bit-identical. A 4000-row fit took 0.78 times its former time.
- Multiply only the factors with a nonzero power in `polynomial_features`. A factor of one does not change a product, so features are bit-identical. A degree-2 basis on 100000x10 rows took 0.24 times its former time.
- Fill the training kernels of support-vector classification, support-vector regression, and kernel ridge from one triangle. Every kernel family is exactly symmetric, so the matrices are bit-identical and need half the kernel evaluations.

- `sample_exploration_line_search` returns a numerical error for a chord point that is not finite, before it clips the
  point to the box. The clip turned an infinite point into a box face. The weighted sum `(1 - t) * first + t * second`
  has no overflowing difference, and no case near the largest double overflowed in 2,000,000 trials, so seeded results
  do not change. DesignOptPy raises for such a point too.

- Make `BayesianUncertaintyStrategy` evaluate the novel refined maximum of each output, in output order,
  as DesignOptPy `train_bayesian_uncertainty` and `train_bayesian_workflow` do. It ranked the per-output maxima
  by raw deviation across outputs, which can have different scales, and kept only `batch_size` of them (default 1).
  Add `CandidateStrategy::evaluates_all_proposals`. When it returns true, only the evaluation budget caps a round.
  Runs with several outputs now evaluate up to one row per output in each round.

- `BayesianWorkflowOptions::learning_options` no longer copies `starts_per_output` into `run.batch_size`.
  The start count is not a physical batch, and all-proposal batching does not read `batch_size`.
  The reported `run.batch_size` is now the default, 1.

- Start network weights and biases from the Glorot uniform rule, as scikit-learn `MLPRegressor` does:
  uniform on `[-b, b]` with `b = initial_weight_scale * sqrt(6 / (fan_in + fan_out))`. The output layer then
  starts at its least-squares solution, as before. `initial_weight_scale` now multiplies this bound (default 1).
  It was the standard deviation of a Gaussian start with zero biases (default 0.1).
  Reason: that start made every unit an almost linear, odd function, and 1000 L-BFGS iterations did not leave it.
  The optimizer was not the cause: with the old start, SciPy L-BFGS-B was as poor. Fitted networks change.
  On the benchmark `network_fit_base` (200 rows, 8 variables), the 5-seed median test RMSE fell from 0.198 to 0.076.
  The 10-seed median on two 4-variable responses fell 3 to 9 times. Tradeoff: on 40 rows with 4 variables,
  the median rose from about 0.094 to 0.11.
  The cascade-forward network uses the same start. On five 4- and 8-variable responses (40 to 200 rows),
  its 10-seed median test RMSE fell 1.7 to 5 times. On a 20-row sine, the old start failed the line search on 9 of 10 seeds.

- Solve support-vector regression with LIBSVM's algorithm: sequential minimal optimization with second-order
  working-set selection (Fan, Chen, and Lin 2005) and an incremental gradient. Each update costs O(n), not O(n^2).
  It stops when the maximal violating pair gap is at most `SupportVectorRegressionOptions.tolerance`, default 1e-6.
  This replaces `objective_tolerance`, the bound on the largest exhaustive pair improvement.
  Diagnostics rename `maximum_pair_improvement` to `maximum_violation` and `improvement_history` to `violation_history`.
  The default `maximum_iterations` rises from 10000 to 10 million updates, as in LIBSVM, because one update is cheaper.
  On 54 random problems, the 1e-6 default never left a larger dual objective than the old rule.
  The old solver hit its limit on 6 of 60 problems (C = 100), which the default made an error. The new solver converged on all.
  Fitted coefficients change within the stopping tolerances. On `svr_fit_500`, test RMSE moved from 0.15173497 to 0.15173469.
  The release benchmark became about 2000 to 4000 times faster.
  The gradient update uses the stored coefficient changes, as LIBSVM does, not the requested step.
  Before it stops, the solver recomputes the gradient from the stored coefficients and selects again.
  `converged` then requires the certificate of the next entry.
  Reason: with C = 1e16 and two designs 1e-8 apart, rounded updates certified a gap of 4.3e-7 while the
  equality residual was 0.89 and the fit missed its data by 1.2. That fit now reports nonconvergence.
  On 61 problems, the median objective gap to scikit-learn at tolerance 1e-10 stayed 4.6e-12 and all converged.
  Iteration counts changed on 24 problems, by rounding, for a 0.2% larger total. `svr_fit_500` keeps 2247 updates,
  its test RMSE moved by 4e-16, and its release time did not change measurably.

- Certify the convergence of the support-vector duals (`SupportVectorSurrogate`, two-class and one-class
  `SvmClassifier`) with one shared check. A review found four inputs with false convergence certificates:
  1. SVR, three zero designs, linear kernel, weights `[1e16, 1e16, 1]`: converged with intercept 0 and residual 1;
     the unique optimal constant response is -1. The allowance `2 K_max r` was zero, because `K_max = 0`.
  2. SVR, zero designs, radial kernel, weights `[1e16, 1, 1e16]`: coefficients `[1e16, -1, -1e16]` with exact sum -1
     reported residual 0, because ordinary summation erased it.
  3. Two-class, zero designs, weights `[1e16, 1, 1e16, 2]`, `C = 5e15`: converged with offset 0 and a reported residual
     of 2 (exact 1); the unique optimal offset is +1.
  4. One-class, three equal designs, `nu = 1`, tolerance 1e-20: converged with residual 0, although the gradient
     rounds at about 1e-16 and three bounds of `fl(1/3)` cannot meet `sum(alpha) = 1`.
  5. One-class, linear kernel, fifteen rows `sqrt(7 eta)` and one zero row (`eta = 2^-1074`), `nu = 0.5`, tolerance `eta`:
     every kernel product underflowed to zero, so the allowance was zero, and the solver converged after zero updates.
     The exact gap is `6.5625 eta`.

  The check now uses an exact equality residual (error-free partials, correctly rounded as Python `math.fsum` does),
  a gradient recomputed with compensated row sums, and a rounding allowance `2 E_G + 2 K_max r` with
  `E_G = u (max|score| + 4 K_max sum(alpha)) + (n + 2) eta` for `n` dual variables and `K_max` the largest kernel entry.
  The term `(n + 2) eta` bounds the absolute error of products that underflow, where the relative bound `u` fails. The residual must be absorbable: free coefficients with enough room keep the
  stored point. Otherwise a bounded coefficient whose score keeps the gap moves off its bound for real (a feasibility
  repair), and the intercept follows the repaired point. A repair must reduce the residual, so repairs cannot cycle.
  A failed certificate reports nonconvergence; the error reports the gap, the residual, the allowance, and the
  tolerance. Inputs 1 and 3 now converge with intercept -1 and offset +1; inputs 2, 4, and 5 report nonconvergence.
  The classifier updates use the stored coefficient changes, as the regression updates do, and the classifier solvers
  now recompute and continue at each candidate stop instead of once after the loop.
  The one-class equality now requires the exact sum of the prior weights, which the start `alpha = weights` meets.
  Results: on the 61 SVR problems, iteration counts are identical, and predictions moved by at most 8.9e-16.
  On 40 fixed two-class fits, 26 iteration counts changed, decisions moved by at most 5.7e-6, and no label changed.
  On 40 one-class fits, 11 iteration counts changed, and decisions moved by at most 1.1e-6.
  The offset (and the one-class `rho`, and the SVR intercept) follows one rule. Free coefficients, strictly inside their
  boxes as in LIBSVM and in the certificate, give the mean of their scores. The classifiers used a `1e-10` margin before.
  Without free coefficients, the variable that the certificate names gives the offset. The middle of the interval that the
  bounded coefficients allow, as in LIBSVM, is used only when the equality residual is exactly zero; then every offset in
  that interval is optimal. A failed certificate reports nonconvergence.
  Tradeoff: when every coefficient ends at a bound with a nonzero residual, the offset is now the exact optimum's, often
  one end of that interval, chosen by the sign of a residual that can be pure rounding. Before, it was the middle of that
  interval, or an end when rounding left one coefficient a unit below its bound. Such fits arise in search trials with
  small `C` or wide kernels. On 39 searches with 8 trials, against the previous release, 7 selected pairs and 5 search
  scores changed, and the test accuracy changed on 4 problems (0.56 to 0.035, 0.985 to 0.015, 0.15 to 0.85, 0.065 to
  0.935); the mean moved from 0.696 to 0.698. The strict free set, the underflow term, and the correct rounding left
  all 120 sweep fits bit-identical.
  `svr_fit_500` keeps 2247 updates and converged status, its RMSE moved by 1e-16, and its release median time changed by
  a factor of 1.02 (120 interleaved runs each), within noise. The compensated gradient runs only at candidate stops.

- Compute the radial-basis distance of `kernel_matrix` as a direct sum of squared differences when every square is a
  normal float. Subnormal or huge differences keep the scaled `hypot` norm. Kernel values change by rounding only.
  The 500-row kernel now takes about a quarter of its former time (ratio 0.23).

- Condition Gaussian-process queries one row at a time with one forward substitution: `prior - ||L^-1 k||^2`.
  Built-in kernels sum squared scaled differences directly when every square is a normal float.
  Remove the guarded blocked predictor. Its mean-roundoff admission bound rejected `gp_predict_4096` (bound 1.1e-10
  against a budget of 4.4e-11), and when it was admitted it was not faster than this loop.
  A query now gets the same bits alone or in a batch, so acquisition ties need no runtime ordering check.
  Predictions change by rounding only: on `gp_predict_4096`, the RMSE moved by 1e-16 and the mean deviation by 4e-16.
  The release benchmark `gp_predict_4096` now takes about a third of its former time (ratio 0.34).
  The removed bound limited only the roundoff of the blocked sums against `k'alpha` with the stored `alpha`.
  The error of the fitted `alpha` dominates on ill-conditioned fits, and both predictors share it.
  Against a 50-digit reference on 30 rows with noise deviations 1e-2 to 1e-8, the largest mean errors of both
  predictors agreed (for example 5.3e-10 at 1e-4). The squared norm `||L^-1 k||^2` uses compensated summation.
  On the 192-row `gp_predict_4096` fit, a plain sum had a median variance error of 3.0e-16, three times
  the 1.0e-16 of the old scalar predictor. Compensated summation reduces it to 5.4e-17 (largest 5.5e-16, old 7.3e-16).
  On `gp_predict_4096`, it moved the mean latent deviation by 3e-16 and did not change the release time measurably.

- Skip the rational-quadratic logarithm terms of the likelihood gradient for other kernels. They were computed and not used.
  Results are bit-identical. The release benchmark `gp_fit_optimized` now takes 0.77 times its former time.

- Raise the `NeuralNetworkOptions` default iteration limit to 1000. The base stays 10 hidden hyperbolic-tangent units, zero L2,
  L-BFGS, and standardized inputs and outputs, now in DesignOptPy and DesignOptRs, because a comparison on smooth responses favored it.
  The cascade network keeps its limit of 500 iterations.

- Add the `Svm` family to `RegressionFactoryFamily`, with the `svm` search space of DesignOptPy.
  `RegressionFactoryParameters::Svm` reports the drawn C, gamma, and epsilon. Automatic search draws them in that order.
  The base `SupportVectorRegressionOptions` keep all other controls, including the iteration limit.
- Added `RegressionFactoryOptions::search_interval` (default 1, a search in every fit). With k > 1, append updates and learning-loop replacement fits search only in every k-th fit of a sequence. The other fits refit each output's earlier selected setting once. New evidence field `RegressionFactoryOutputDiagnostics::reused_selection`. Tradeoff: the kept setting can lag behind the data.
- Added `SurrogateModel::carry_selection_from(&mut self, previous: &Self)` (requires `Self: Sized`; default does nothing). The FreshFit branches of `train_active`/`train_with_initial_sampling`/`train_learning_workflow` call it with the current model before each replacement fit.
- `RegressionFactorySurrogate` now overrides `update` and `update_weighted`. With the default interval they behave as before.
- Added `AcquisitionOptimizerOptions::refined_starts: Option<usize>` (default None, refine every start). With Some(k), `optimize_acquisition` and `native_bayesian_batch_optimizer` run the pattern search only from the k best-scored starts. Ranking puts the largest score first, and the first start wins a tie. The Bayesian optimizer first scores all starts in one batched call. Other rows keep their start and score with the new termination `AcquisitionTermination::NotRefined` (batch trials: `not_refined`). `converged` describes the refined starts only. Optimal sampling rejects the option. Tradeoff: a low-scored start can lead to the largest maximum.
- Kernel-ridge, radial-basis and polynomial predictions now run in row blocks of at most 16,384 query rows. Peak temporary memory for large pools falls from gigabytes to tens of megabytes. Every predicted value keeps its bits, and kernel ridge keeps its batch-wide fast-path decisions. Result signal: `PolynomialOptions::maximum_feature_bytes` now applies per prediction block, so large pools that exceeded the budget in one call now succeed. Fits still check the budget for all rows.
- Added `CrossValidationOptions::refit_all_rows` (default true). With false, `cross_validate` skips the final all-rows fit: `model` is None and `model_fits` counts the folds only. The predictions and metrics keep their values. The adjusted R-squared then uses the fold models' common predictor count, and is unavailable when the counts differ. Interface change: `CrossValidationResult::model` is now `Option<M>`. `select_model` rejects `validation.refit_all_rows = false` with an input error.
- Added `Prediction::validate(&self)`, which applies the checks of `Prediction::new` in place. Held-out and acquisition checks no longer copy the prediction arrays. Results and error messages are unchanged.
- Added `PredictionModel::predict_mean`. The default is `predict(..).mean`. The Gaussian-process override skips every posterior-variance solve and keeps the mean bits. It raises no variance error and calls a custom covariance only for cross covariances.
- Added `GaussianProcessOptions::covariance_callback_rows` (default 1, one query row per call). With b > 1, prediction sends up to b query rows per custom-covariance cross call and per prior call. The prior call returns b x b values, of which only the diagonal is used. A row-independent callback gives the same predictions with about 2q/b instead of 2q calls. Tradeoff: a callback that depends on the call shape or count can give other values, errors or admitted variances.
- Clones of a fitted `GaussianProcessSurrogate` now share the fitted factors and retained training rows through `Rc`, instead of copying `outputs * n^2` values. A fit still replaces that state as a whole. Results are unchanged.
- Added `GaussianProcessOptions::workers` (default `WorkerCount::ONE`, the serial loops). With more workers, the kernel and trend candidates of the family search fit their folds on scoped threads, and their scoring fits run their starts serially. Scores, fit counts, selection-loss calls, the selected family, and errors are the same for every worker count; only elapsed times change. A custom covariance, trend, or optimizer keeps the search serial. A selection loss runs on the calling thread in candidate order.
- `GaussianProcessOptions::workers` also splits the query rows of a built-in-covariance prediction into chunks on scoped threads, when each chunk holds at least about 0.3 to 1 ms of work. Each row keeps its bits, and the first error in row order is returned. Every positive worker count is valid; a prediction uses at most one thread per query row. Prediction reads the current options. Custom covariance callbacks still run on the calling thread in row order.
- With `GaussianProcessOptions::workers` above one and `optimizer_starts > 1`, the starts of a hyperparameter search run on scoped threads when the native optimizer and a built-in covariance and trend are used. All start points are drawn before the first start, from the same seeded stream, so the points, trials, counters, history, and winner are the same for every worker count. A custom optimizer always receives its starts one after the other on the calling thread.
- Gaussian-process and kernel-ridge Cholesky factorizations use a tiled left-looking factorization in safe Rust. It keeps a 4 by 4 tile in registers and keeps the per-entry subtraction order of `Cholesky::new`, so the factor, its failures, and every fit keep their bits. In a release measurement it was about 1.4 to 2.3 times as fast from 40 to 1200 rows, and equally fast from 12 to 20 rows.
- Added `CrossValidationOptions::workers` (default `WorkerCount::ONE`), `cross_validate_parallel`, `select_model_parallel`, and `ParallelModelCandidate`. The parallel forms take factories that several threads can call (`Fn + Sync`) and fit the folds, candidates, and final model on `workers` threads. Their predictions, scores, selection, `model_fits`, and first errors equal those of the serial forms. The custom selection loss still runs on the calling thread, but after all held-out fits. `cross_validate` and `select_model` keep their `FnMut` factories and return an input error for more than one worker.
- Added `SvmClassifierOptions::workers` (default `WorkerCount::ONE`). The hyperparameter search prepares its folds and runs its trials on several threads. The selected pair, the search score, `search_trials`, `estimator_fits`, and the first error do not depend on the worker count. A running trial cannot use the scores of trials that are still running to skip folds, so extra fold fits can run. They are not counted. The fold cache is now built before the first trial, with no change to values or error order. designopt-bridge: the SVM classifier options accept `workers`. designoptrs (Python): `Classifier('svm', options={'workers': n})`.
- Added `RegressionFactoryOptions::workers` (default `WorkerCount::ONE`). Several candidates fit their validation folds at the same time. Losses, selections, `validation_fits`, `model_fits`, and the first error do not depend on the worker count. Set workers at one level only: an ensemble candidate with its own workers multiplies the thread count. designopt-bridge and designoptrs (Python): the regression-factory options accept `workers`.
- Added `EnsembleTreeOptions::workers` (default `WorkerCount::ONE`) and `EnsembleTreeOptions::streams` with `ForestStreams::Shared` (default, unchanged forest) and `ForestStreams::PerTree`. Trees of each output build on several threads, and the forest does not depend on the worker count. With the shared stream, several workers draw all bootstrap weights first and need `maximum_features = None`; with feature subsampling they return an input error. `PerTree` (random stream option) gives each tree its own `item_stream`. It allows subsampling on several workers but gives another forest than the shared stream for the same seed, with the same sampling distribution. designopt-bridge and designoptrs (Python): ensemble-tree options accept `workers` and `streams` ('shared' or 'per-tree').
- Added `StepwiseLinearOptions::workers` (default `WorkerCount::ONE`). The trial fits of one step run on several threads. Selected terms, coefficients, `least_squares_fits`, history, and the first error do not depend on the worker count. A trial fit is one small least-squares solve, so several workers pay only for many rows or many candidate terms; small problems are slower with several workers. designopt-bridge and designoptrs (Python): stepwise-linear options accept `workers`.
- Result signal: an omitted `ray_count` of `sample_limit_line_search`, `sample_exploration_line_search`, and a scheduled `line-search` selector now resolves to the new `default_ray_count(d, mode)` = `max(1, floor(default_candidate_count(d) / r))`, with `r = LIMIT_RAY_PREDICTION_ROWS = 85` for limit sampling and `r = EXPLORATION_RAY_PREDICTION_ROWS = 84` for exploration, the largest number of rows that one ray predicts with the default options. That is 11,764 and 11,904 rays for d <= 15 instead of 1,000,000. A default call now predicts about as many rows as one default random pool instead of up to 86 million rows (2.9 s instead of 279 s in a measurement with a 30-row Gaussian process in two variables). Seeded selections, ray evidence, and predictor counts of default calls change. Explicit ray counts are unchanged. `default_candidate_count` is now documented as the random-pool count only.
- (designopt-python / designoptrs package) `sample_limit_line_search`, `sample_exploration_line_search`, and `ScheduledSelector('line-search')` use these default ray counts when `ray_count` is omitted.
- Result signal: the two-ray samplers predict each distinct ray start once and give its membership to both directions. `predictor_calls` falls by one per call, and `predictor_rows` falls by `2 * ray_count - distinct_starts` (2.8% of the rows of a default call in a measurement). The retained ray history now has one `Initial` entry: the first entry of the positive history, with one row per distinct start, indexed by its first ray. The negative history starts with its first probe. The box steps of both directions are checked before the first prediction. Selections stay the same for a model whose row predictions do not depend on the other rows of the batch.
- The two-ray samplers group ray starts by their clamped start coordinates, bit for bit, not by training index: rays from equal training rows, or from rows that clamp to the same point, share one start prediction.
- Result signal: kernel ridge with a linear kernel, or a polynomial kernel with `coefficient >= 0`, and `alpha` in `[1e-50, 1e50]`, now first tries a checked Cholesky solve with the checked-inverse certificate. It falls back to the SVD when the certificate fails. A pivot screen skips the certificate for clearly ill-conditioned systems. `numerical_rank` stays `n` on the certified route. Coefficients and predictions change by rounding (about 1e-13 in a measurement). Sigmoid kernels keep the SVD. A degree-3 polynomial fit of 800 rows in 8 variables took 0.42 s instead of 1.02 s.
- Result signal: radial-basis models with a Gaussian or inverse multiquadric basis and no tail now first try a checked Cholesky solve. It is certified by a checked inverse and screened by the Cholesky pivots, and the fit falls back to the SVD otherwise. `system_rank` and the singular-system error stay those of the SVD. Coefficients and predictions change by rounding (at most about 1e-11 in a measurement). Systems with a polynomial tail always use the SVD. Well-conditioned systems of 200 to 800 centers fit 5 to 7 times faster. An ill-conditioned two-variable system of 100 centers takes about 13 percent longer for the extra factorization.
- Add `StepwiseLinearOptions::screening` (`StepwiseScreening`, default `Refit`: every trial model is fit by SVD, as before; bit-identical). `Projection` keeps a thin QR basis of the current weighted design. It scores an addition by the squared projection of the residual on the normalized part of the candidate column orthogonal to the basis, and a removal by the downdate `beta_j^2 / [(X'X)^-1]_jj`. It then refits the best scored candidate by SVD, and that refit p-value decides the move on either side of `p_enter` or `p_remove`. A candidate whose orthogonal part is at most `sqrt(EPSILON)` times its column norm, a nonfinite score, or a current design without a full-rank basis falls back to an SVD fit. The option works with `workers`. Tradeoff: screened p-values differ from refit p-values by rounding. A near tie at a threshold, or a model that already fits the response to rounding, can therefore select other terms than `Refit`. Accepted coefficients, ranks, squared errors and history p-values still come from SVD fits. On 500 rows of 20 variables with interactions and two outputs, a fit took 0.24 s instead of 7.9 s, with the same terms, coefficients and history. On 2,000 rows it took 0.72 s instead of 18.6 s.
- Add `screening_projections` to `StepwiseOutputDiagnostics` and `StepwiseLinearDiagnostics`. It counts the candidates scored from the QR basis (0 with `Refit`). `least_squares_fits` keeps counting SVD fits. Result signal with `Projection`: `least_squares_fits` counts only the intercept fit, the fallback fits, and one refit per step (73 instead of 7,675 in the example above).
- `StepwiseScreening::Projection`: when the SVD refit of the best scored candidate is untestable (a much larger new column raises the SVD rank cutoff, so the rank of the expanded model does not grow), the step refits the next ranked candidate instead of ending the additions. Result signal: such a fit can now select more terms, and `least_squares_fits` counts each extra refit. `Refit` is unchanged, and Projection results without an untestable refit are unchanged.

### Audit remediation (surrogate)

- Default `UncertaintyScoreSearchOptions` to 100000 candidates, 500 checked rows, and batches of 64, as DesignOptPy does.
  The previous defaults (1000, 100, 10) gave a weaker `NoErrorsObserved` statement.
- Freeze `reject_positive_infinity` in the uncertainty-validation conversion policy instead of overwriting deficit column 0.
  The returned `frozen_conversion_policy` now reproduces every reported score.
- Merge the validation weight routes. `CrossValidationOptions` carries `training_weights` and `diagnostic_weights`.
  Remove `ValidationWeightOptions`, `cross_validate_with_weights`, `select_model_with_weights`, `select_model_with_policy`,
  `CrossValidationOptions.sample_weights`, and `fit_with_sample_weights`.
  `select_model(candidates, samples, measures, options, loss)` takes the explicit fold plan from `ModelSelectionOptions.plan`.
  A fold without diagnostic weight reports no metrics on every route.
- Reject `output_weights` or `diagnostic_weights` beside a custom selection loss, because the loss owns its weighting.
- Remove the Rust-only limits `maximum_model_fits`, `maximum_matrix_entries`, and `NeuralNetworkOptions.maximum_parameters`.
  DesignOptPy sets no such caps. A quadratic matrix is already allocated by the caller.
- Default `NeuralNetworkOptions.l2_regularization` to zero, as DesignOptPy does. The objective is then the unpenalized mean squared error.
- Draw the automatic network penalty from `[1e-5, 1e5] / n`, with `n` the row count, as DesignOptPy draws `alpha`.
  The previous range was `n` times too strong.
- Default support-vector regression `gamma` to scikit-learn's `"scale"` rule.
- Accept a zero-decrease tree split when `minimum_impurity_decrease` is zero, and call a node pure at machine-epsilon error, as scikit-learn does.
- Replace the quadratic scan in `novel_rows` with a hash set of coordinate bit patterns.
- Select the first largest value in Bayesian uncertainty ties.
- Validate `initial_evaluations` only in entry points that sample the initial batch.
- Change `OptimalSamplingOptions.exploration_factor` to `Option<f64>`. Exploration rejects `Some`.
- Remove `StepwiseTermination` and the `termination` field, which never varied.
- Return `Numerical` errors instead of panics for missing Gaussian process deviations.
- Remove a stale README sentence about retried initial sampling.

- Rename `gaussian_misclassification_acquisition` to `gaussian_straddle_acquisition` without an alias.
  Keep the same response-unit margin, uncertainty checks, and acquisition defaults.

### Gaussian processes

- Fit independent outputs with default five-kernel/four-trend, five-fold family selection and a 256-fit cap per output.
  Profile trend coefficients for each covariance candidate.
- Replace variance and log-bound controls with original-unit signal/noise standard deviations and unconstrained log coordinates.
  Use native BFGS and complete reduced-family recovery. Remove retired interfaces without aliases.
- Retain per-output provenance, rank, primary failures, recovery, actual likelihood work, and independent optimizer validation.
  Keep nonunit signal amplitudes on the checked scalar prediction route.
- Require strict likelihood decrease in native BFGS line searches.
  Only a full accepted step can satisfy step convergence; backtracking alone cannot establish convergence.
- Check the likelihood gradient at every accepted iterate, including the last permitted iterate.
- Use a posterior-variance roundoff allowance in squared response units without an absolute unit floor.
- Score Gaussian-process families from conditional means without unused posterior-variance work or variance errors.
- Reuse observed start likelihoods for line-search acceptance without duplicate start history entries.
- Classify returned optimizer settings outside the positive finite range as convergence failure.
  Preserve numerical factorization failures as a separate failure kind.
- Restore readable ASCII likelihood formulas and document native iteration limits and the dual gradient/full-step tolerance.
- Count zero likelihood reevaluations for an undecodable provider result.
  Recovery work and attempted candidate validation retain separate counts.
- A stalled strict-decrease search can request up to 60 backtracking likelihood trials.
  Uncached representable trials factor covariance and solve the profiled trend. This runtime cost is unmeasured.
- Keep the amplitude-aware prediction extension disabled. Nonunit signals retain checked scalar prediction.

### Other regression models

- Replace feature-count cross-validation selection with hierarchical weighted partial F-tests and selected-term evidence.
- Add Gaussian random-feature epsilon-insensitive regression and automatic per-output regression factories.
  Keep squared-loss kernel ridge as a separate model.
- Add polynomial feature-byte admission and immediate initial-parameter validation for custom nonlinear responses.
- Admit generalized-weight roundoff asymmetry through the symmetric part.
  Preserve representable scaled metrics and documented infinite error signals.
- Round uncertainty-search rank endpoints half away from zero and retain the actual sampling box.
  Default omitted cascade-forward L2 regularization to zero.

### Classification and sequential learning

- Default SVM classification to 50 stratified search trials with fold-local weighted preprocessing and actual internal-fit counts.
  Require matching classification predicates when resuming fitted models.
- Remove obsolete fit/no-progress caps and mutable acquisition-state controls.
  Separate productive updates from proposal rounds; preserve route-specific empty-round behavior and accepted-row ownership.
- Default snapshots to independent pre-update full models.
  Use dimension-derived omitted regional counts while preserving explicit 1,000-row classifier defaults and bounded retry work.
- Remove Gaussian misclassification probability. Keep the signed margin and post-check strict one-sided optimized exploration.

## Performance continuation

- Reuse symmetric Gaussian training work and the existing solve. Admit bounded radial fits through an ideal-Gaussian perturbation bound, retaining original rank, residual, and fallback checks.

## 0.1.0 — 2026-10-22

- Add native sample-major prediction, fitting, and update traits.
- Add object-safe generalized training weights with boxed-model forwarding and the existing linear quadratic-weight solver.
  Apply the supplied matrix directly in `r^T W r`. Unsupported models return an explicit error and preserve their fitted state.
- Add named mutable native Gaussian covariance optimizers with controlled logarithmic objectives, typed coordinates/bounds/starts,
  recomputed accepted likelihoods, actual versus reported work, complete trial evidence, and explicit optimizer termination signals.
  Preserve the native default pattern search and distinguish callback errors from policy-controlled nonconvergence and numerical recovery.
- Add per-output Bayesian start/optimizer collaborators, source run-policy builders, grown initial regions,
  recomputed uncertainty ranking, and typed optional optimizer evidence without silent start replacement.
- Add complete optional physical response channels and typed metadata to native learning, including enriched live events,
  missing-history-aware aggregates, and empty-final checkpoint evidence without invented physical evaluations.
- Add shared-runner classifier snapshot controls, explicit fitted-model reuse, bounded sampler callbacks,
  source tenfold duplicate retry, and one-class bootstrap while retaining signed-infinite raw responses.
- Preserve final pre-update checkpoints independently of empty-round history and trace retention, including after an earlier productive snapshot.
- Add validated explicit model-selection fold plans and mutable scalar loss callbacks while preserving grouped weighted-MSE defaults.
  Reconstruct held-out predictions in original observation order and preserve candidate fit-failure evidence.
- Add independent fitting and diagnostic weights for cross-validation and model selection, with observation-vector or direct quadratic-matrix fitting.
  Filter both matrix axes, retain exact fold training rows, bound matrix entries and planned fits, and count actual attempted fits.
  Reject ambiguous legacy options and unsupported matrix fitting. Preserve ordinary defaults, custom-loss errors, and numerical candidate-failure evidence.
- Expose the existing three-attempt uniform initialization trainer for caller-supplied and dynamically dispatched candidate strategies.
- Preserve finite historical observations and evaluation-ledger coordinates outside narrowed learning proposal bounds.
- Add an additive native learning workflow with fitted-model reuse, supplied observations, and custom three-attempt initialization.
  Preserve separate physical, fit, proposal, sampling, and request-model prediction counts.
- Add typed acquisition-state updates and per-output top-down scheduling with combined limits, upper-first split limits,
  interval exploration, strict exterior exploration, source-order requests, and the full 1000-candidate default.
- Add explicit fresh-fit/append-update and batch policies, native sampling evidence, live traces, and independent snapshot providers.
  Support parameter, checkpoint, and full-model modes with cadence and final pre-update retention without universal Clone or Send bounds.
- Reject finite regional response-margin overflow before fallback ranking in ray, pool, and constrained sampling.
  Preserve legitimate infinite margins caused by explicitly configured infinite limits.
- Add native two-ray limit sampling and regional chord exploration with mutable start/direction callbacks,
  exact prediction counts, novelty filtering, checked distance metrics, optional ray/query evidence, and explicit fallback signals.
- Add source regional random-pool samplers with grown observed boxes, mutable bounded samplers,
  cutoff/maximin and strict regional ranking, effective-option evidence, and actual proposal/prediction counts.
- Add multistart limit and constrained uncertainty sampling with native coordinate pattern search,
  replaceable acquisition/optimizer callbacks, novel-start recovery, closed regional constraints,
  optional search histories, actual predictor counts, and preserved unknown callback convergence/work.
- Preserve exact constant positive-weight targets in stepwise fitting and validation R-squared scoring.
  Ignore zero-weight rows when detecting constants. Apply exact perfect/imperfect finite scores without an epsilon threshold.
- Add named native Gaussian covariance and trend callbacks, fitted/configured provenance, custom prior diagonals,
  explicit callback serialization limits, strict validation, and transactional replacement-fit behavior.
- Add independent per-output raw-feature stepwise linear regression with forward/backward cross-validation selection,
  count/fraction/automatic targets, weighted R-squared scoring, bounded fit work, and optional candidate histories.
- Add weighted linear and polynomial least squares with finite-row filtering and fit diagnostics.
- Add Gaussian-process regression with five covariance kernels, fixed trends, bounded likelihood search,
  response/latent uncertainty, and explicit numerical recovery evidence.
- Add six radial basis families with polynomial tails and weighted smoothing.
- Add weighted regression metrics, grouped cross-validation, and heterogeneous native model selection.
- Add Gaussian boundary acquisitions, improvement acquisitions, and bounded acquisition optimization.
- Add active, top-down, and Bayesian uncertainty learning with exact evaluation ledgers,
  scientific budgets, optional round histories, and optional training snapshots.
- Add inclusive response classification and native weighted logistic classification.
- Preserve prior successful model state after failed replacement fitting.
- Add custom nonlinear response callbacks, analytic or finite-difference Jacobians,
  bounded damped least squares, and per-output linear recovery evidence.
- Add weighted kernel ridge regression, independent regression trees, and bootstrap forests.
- Add native two-class and one-class support-vector classifiers with dual optimality diagnostics.
- Add epsilon-insensitive support-vector regression with exact pairwise dual minimization.
- Add native feed-forward and cascade-forward neural networks with analytic gradients,
  regularized output initialization, and limited-memory quasi-Newton training.
- Add finite-sample classification-error thresholds and score-stratified physical validation budgets.
- Count Gaussian-process likelihood work across primary and reduced fitting attempts.
- Exclude model-selection candidates after numerical prediction-validation or scoring failures, with retained failure evidence.
- Preserve the rational-quadratic large-alpha covariance limit and scaled distances for extreme finite coordinates.
- Preserve the stated absolute weighted ridge objective when normalizing vector or generalized observation weights.
- Freeze direct uncertainty-validation normalization from observed responses, matching the Python contract.
- Recompute final classifier optimality gaps and neural/logistic gradients at the accepted final parameters.
- Add classifier active learning with native one-class SVM initialization, novelty filtering before margin ranking,
  bounded candidate validation, resumed observations, independent scientific budgets, and actual work counts.
- Leave adjusted R-squared unavailable for model families without a declared finite linear-basis predictor count.

- Add checked radial kernel-ridge Cholesky fitting and guarded native radial prediction products, with original SVD/kernel fallbacks.
  Retain numerical-rank checks, absolute observation-weight scale, failed-fit state, and the shared support-vector kernel.
- Add bounded squared-exponential Gaussian prediction panels and blocked forward solves.
  Preserve scalar/custom prediction paths and check covariance roundoff in uncertainty admission.
  Floating-point values can differ within validated numerical tolerances; search policies remain unchanged.
